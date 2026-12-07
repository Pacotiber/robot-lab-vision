#!/usr/bin/env python
"""
Robot Lab -> SO-101 bridge.

The Apple Vision Pro app streams the tracked hands on the local network (UDP, JSON). This program runs on
the PC wired to a real SO-101 follower arm and makes the arm follow one hand: the gripper tip follows the
palm centre, the gripper takes the orientation of the palm frame (pitch and roll: the arm has 5 axes), and
pinching thumb and index closes the gripper.

Run it with the Python of a LeRobot 0.4.x environment (pip install "lerobot[feetech]==0.4.1"):

    python so101_bridge.py --port COM8 --align     once: record where the joint zeros are
    python so101_bridge.py --port COM8 --check     optional: move each joint a little to check directions
    python so101_bridge.py --port COM8             teleoperation
    python so101_bridge.py --dry-run               no robot: only prints what it would do

Stop with Ctrl+C: the arm goes back to where it was at start, then the motors are released.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import so101_kinematics as kin

PROTOCOL_VERSION = 1
DEFAULT_UDP_PORT = 8765
TICKS_PER_RAD = 4096 / (2 * math.pi)  # STS3215: 4096 steps per turn
def alignment_path(robot_id: str) -> Path:
    """One alignment file per calibrated arm, next to this program."""
    return Path(__file__).with_name(f"so101_alignment_{robot_id}.json")
MOTORS = kin.ALL_JOINTS
STATUS_BITS = {0: "tension hors limites", 1: "capteur d'angle", 2: "surchauffe", 3: "surintensité", 5: "surcharge"}


class BridgeError(Exception):
    """A problem to show to the user as is (no traceback)."""


# --------------------------------------------------------------------------------------------------------
# Small rotation helpers
# --------------------------------------------------------------------------------------------------------
def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rotation_vector(rot: np.ndarray) -> np.ndarray:
    """Rotation matrix -> axis * angle."""
    angle = math.acos(max(-1.0, min(1.0, (np.trace(rot) - 1) / 2)))
    if angle < 1e-7:
        return np.zeros(3)
    axis = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-6:  # angle close to pi: take the axis from the diagonal
        axis = np.sqrt(np.maximum(np.diag(rot) + 1, 0) / 2)
        return axis / max(np.linalg.norm(axis), 1e-9) * angle
    return axis / norm * angle


def rotation_from_vector(vec: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(vec)
    if angle < 1e-9:
        return np.eye(3)
    x, y, z = vec / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def wrap_angle(angle: float) -> float:
    """Same angle in [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def clip_norm(vec: np.ndarray, limit: float) -> np.ndarray:
    norm = np.linalg.norm(vec)
    return vec * (limit / norm) if norm > limit else vec


# --------------------------------------------------------------------------------------------------------
# Packets sent by the Vision Pro app (see RealRobotLink in VisionApp/RobotLabModel.swift)
# --------------------------------------------------------------------------------------------------------
@dataclass
class Hand:
    position: np.ndarray  # metres, frame of the app workshop: x forward, y left, z up
    rotation: np.ndarray  # 3x3, same frame
    grip: float | None  # 0 = pinched .. 1 = open; None when the fingertips are not seen
    closed: bool | None


@dataclass
class Packet:
    seq: int
    epoch: int  # changes each time the app asks for a new hand reference ("Recaler", pause...)
    home: bool  # the app asked the arm to go back to its start pose
    scale: float
    hands: dict[str, Hand]  # only the hands that are tracked and allowed to drive


def parse_packet(data: bytes) -> Packet | None:
    """Decode one datagram. Anything malformed gives None: a bad packet must never move the arm."""
    try:
        msg = json.loads(data)
        if msg.get("v") != PROTOCOL_VERSION:
            return None
        hands = {}
        for h in msg.get("hands", []):
            if not h.get("active") or h.get("side") not in ("left", "right"):
                continue
            p, q = np.array(h["p"], float), np.array(h["q"], float)  # q = (x, y, z, w)
            if p.shape != (3,) or q.shape != (4,) or not (np.isfinite(p).all() and np.isfinite(q).all()):
                continue
            if abs(np.linalg.norm(q) - 1) > 0.05:
                continue
            grip = h.get("grip")
            grip = min(1.0, max(0.0, float(grip))) if grip is not None and math.isfinite(grip) else None
            closed = bool(h["closed"]) if h.get("closed") is not None else None
            hands[h["side"]] = Hand(p, kin.quat_to_matrix((q[3], q[0], q[1], q[2])), grip, closed)
        scale = float(msg.get("scale", 1.0))
        scale = scale if math.isfinite(scale) and 0.1 <= scale <= 3 else 1.0
        return Packet(int(msg.get("seq", 0)), int(msg.get("epoch", 0)), bool(msg.get("home", False)), scale, hands)
    except (ValueError, KeyError, TypeError):
        return None


# --------------------------------------------------------------------------------------------------------
# Joint angles of the model <-> motor steps of this arm
# --------------------------------------------------------------------------------------------------------
class Alignment:
    """Where the model zero of each joint is, in motor steps, for one calibrated arm."""

    def __init__(self, zero: dict[str, float], sign: dict[str, int], gripper_closed: int, gripper_open: int,
                 ranges: dict[str, tuple[int, int]], signature: dict | None = None):
        self.zero, self.sign = zero, sign
        self.gripper_closed, self.gripper_open = gripper_closed, gripper_open
        self.ranges, self.signature = ranges, signature
        margin = math.radians(3)  # stay a little inside what was reached during the calibration
        limits = []
        for i, name in enumerate(kin.ARM_JOINTS):
            a, b = sorted(self.angle(name, t) for t in ranges[name])
            lo, hi = max(a + margin, kin.LIMITS[i, 0]), min(b - margin, kin.LIMITS[i, 1])
            if hi - lo < math.radians(10):
                raise BridgeError(
                    f"{name} : il ne reste que {math.degrees(hi - lo):.0f}° utilisables. La calibration ou "
                    "l'alignement de cette articulation est à refaire."
                )
            limits.append((lo, hi))
        self.limits = np.array(limits)

    @classmethod
    def nominal(cls) -> "Alignment":
        """A perfect arm, for --dry-run: zeros at mid-turn and the full range of the model."""
        zero = {n: 2048.0 for n in kin.ARM_JOINTS}
        ranges = {n: tuple(int(round(2048 + a * TICKS_PER_RAD)) for a in kin.LIMITS[i]) for i, n in enumerate(kin.ARM_JOINTS)}
        ranges[kin.GRIPPER] = (2048, 3100)
        return cls(zero, {n: 1 for n in kin.ARM_JOINTS}, 2048, 3100, ranges)

    @classmethod
    def load(cls, calibration: dict, path: Path) -> "Alignment":
        if not path.is_file():
            raise BridgeError(
                "Alignement manquant. Lance d'abord :  python so101_bridge.py --port <COM> --align\n"
                "(2 minutes, une seule fois : il indique au programme où sont les zéros des articulations)."
            )
        data = json.loads(path.read_text())
        signature = calibration_signature(calibration)
        if data.get("calibration") != signature:
            raise BridgeError(
                "La calibration du bras a changé depuis l'alignement. Relance :  python so101_bridge.py "
                "--port <COM> --align"
            )
        ranges = {n: (c.range_min, c.range_max) for n, c in calibration.items()}
        return cls(data["zero_ticks"], data["sign"], data["gripper_closed"], data["gripper_open"], ranges, signature)

    def save(self, path: Path) -> None:
        data = {
            "zero_ticks": self.zero, "sign": self.sign,
            "gripper_closed": self.gripper_closed, "gripper_open": self.gripper_open,
            "calibration": self.signature, "created": time.strftime("%Y-%m-%d %H:%M"),
        }
        path.write_text(json.dumps(data, indent=1))

    def angle(self, name: str, tick: float) -> float:
        return self.sign[name] * (tick - self.zero[name]) / TICKS_PER_RAD

    def to_ticks(self, q: np.ndarray, grip: float) -> dict[str, int]:
        ticks = {}
        for i, name in enumerate(kin.ARM_JOINTS):
            lo, hi = self.ranges[name]
            ticks[name] = int(min(hi, max(lo, round(self.zero[name] + self.sign[name] * q[i] * TICKS_PER_RAD))))
        lo, hi = self.ranges[kin.GRIPPER]
        tick = self.gripper_closed + grip * (self.gripper_open - self.gripper_closed)
        ticks[kin.GRIPPER] = int(min(hi, max(lo, round(tick))))
        return ticks

    def from_ticks(self, ticks: dict[str, int]) -> tuple[np.ndarray, float]:
        q = np.array([self.angle(n, ticks[n]) for n in kin.ARM_JOINTS])
        span = self.gripper_open - self.gripper_closed
        grip = (ticks[kin.GRIPPER] - self.gripper_closed) / span if span else 0.0
        return q, min(1.0, max(0.0, grip))


def calibration_signature(calibration: dict) -> dict:
    return {n: [c.homing_offset, c.range_min, c.range_max] for n, c in calibration.items()}


# --------------------------------------------------------------------------------------------------------
# The arm: real (LeRobot bus) or simulated (--dry-run)
# --------------------------------------------------------------------------------------------------------
class RealArm:
    def __init__(self, port: str, robot_id: str):
        try:
            from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
        except ImportError as e:
            raise BridgeError(
                "LeRobot est introuvable. Lance ce programme avec le Python de l'environnement LeRobot "
                "(installation :  pip install \"lerobot[feetech]==0.4.1\", voir le README)."
            ) from e
        self.device = SO101Follower(SO101FollowerConfig(port=port, id=robot_id))
        self.bus = self.device.bus
        self.port = port

    @property
    def calibration(self) -> dict:
        return self.device.calibration

    def connect(self) -> None:
        try:
            self.bus.connect()  # handshake: the 6 motors must answer
        except Exception as e:
            try:  # a failed handshake leaves the port open
                self.bus.port_handler.closePort()
            except Exception:
                pass
            raise BridgeError(
                f"Connexion impossible sur {self.port} : {e}\n"
                "Vérifie le câble USB, l'alimentation 5 V, et qu'aucun autre programme n'utilise ce port."
            ) from e
        if set(self.calibration or {}) != set(MOTORS):
            raise BridgeError(
                f"Pas de calibration enregistrée pour ce bras ({self.device.calibration_fpath}).\n"
                "Calibre-le d'abord :  python calibration_studio.py  (même identifiant que --id)."
            )
        if not self.bus.is_calibrated:
            raise BridgeError(
                f"Les moteurs ne correspondent pas au fichier de calibration ({self.device.calibration_fpath}) : "
                "refais la calibration (calibration_studio.py ou lerobot-calibrate)."
            )
        print(f"Calibration : {self.device.calibration_fpath}")

    def read(self) -> dict[str, int]:
        return {n: int(v) for n, v in self.bus.sync_read("Present_Position", normalize=False, num_retry=2).items()}

    def prepare(self) -> None:
        """Same motor settings as SO101Follower.configure(), but torque stays off: configure() switches it
        back on, and each joint would jump to whatever old goal it still holds."""
        self.bus.disable_torque(num_retry=3)
        for name in MOTORS:
            self.bus.write("Return_Delay_Time", name, 0, num_retry=3)  # answer at once
            self.bus.write("Maximum_Acceleration", name, 254, num_retry=3)
            self.bus.write("Acceleration", name, 100, num_retry=3)  # soft starts: lower current peaks
            self.bus.write("Operating_Mode", name, 0, num_retry=3)  # position control
            # 32 (factory value) rather than LeRobot's 16: the effort is P x error, and with 16 the shoulder lags
            # 10-15 deg behind its goal when it lifts the arm, so the real gripper sits lower than the model's.
            self.bus.write("P_Coefficient", name, 16 if name == kin.GRIPPER else 32, num_retry=3)
            self.bus.write("I_Coefficient", name, 0, num_retry=3)
            self.bus.write("D_Coefficient", name, 32, num_retry=3)
            self.bus.write("Goal_Velocity", name, 0, normalize=False, num_retry=3)  # no extra speed cap
            if name == kin.GRIPPER:  # protect the gripper motor when it squeezes an object
                self.bus.write("Max_Torque_Limit", name, 500, num_retry=3)
                self.bus.write("Protection_Current", name, 250, num_retry=3)
                self.bus.write("Overload_Torque", name, 25, num_retry=3)

    def hold(self) -> dict[str, int]:
        """Switch torque on with every goal set to the present position: nothing moves."""
        ticks = self.read()
        # The motors clamp every goal to their calibrated limits: a joint outside them would jump to the limit.
        outside = [
            f"{n} (position {ticks[n]}, plage {c.range_min}…{c.range_max})"
            for n, c in self.calibration.items()
            if not c.range_min - 30 <= ticks[n] <= c.range_max + 30
        ]
        if outside:
            raise BridgeError(
                "Hors de la plage calibrée : " + ", ".join(outside) + ".\nLe moteur sauterait jusqu'à sa butée. "
                "Pose le bras dans sa position de repos ; si ça persiste, la calibration est à refaire."
            )
        for name in MOTORS:
            self.bus.write("Goal_Position", name, ticks[name], normalize=False, num_retry=3)
            self.bus.write("Torque_Limit", name, 1000 if name != kin.GRIPPER else 500, normalize=False, num_retry=3)
            self.bus.enable_torque(name, num_retry=3)
        return ticks

    def write(self, ticks: dict[str, int]) -> None:
        self.bus.sync_write("Goal_Position", ticks, normalize=False)

    def problems(self) -> list[str]:
        """Motors reporting an error (overload, voltage...)."""
        status = self.bus.sync_read("Status", normalize=False, num_retry=1)
        found = []
        for name, value in status.items():
            errors = [text for bit, text in STATUS_BITS.items() if int(value) & (1 << bit)]
            if errors:
                found.append(f"{name} : {', '.join(errors)}")
        return found

    def release(self) -> None:
        self.bus.disable_torque(num_retry=5)

    def close(self) -> None:
        try:
            self.bus.port_handler.closePort()
        except Exception:
            pass


class DryArm:
    """No hardware: remembers the last goals, as if the arm followed perfectly."""

    calibration = None

    def __init__(self, alignment: Alignment):
        self.ticks = alignment.to_ticks(np.radians([0.0, -95.0, 92.0, 70.0, 0.0]), 0.0)  # folded rest pose

    def connect(self) -> None: ...
    def prepare(self) -> None: ...
    def release(self) -> None: ...
    def close(self) -> None: ...

    def read(self) -> dict[str, int]:
        return dict(self.ticks)

    def hold(self) -> dict[str, int]:
        return dict(self.ticks)

    def write(self, ticks: dict[str, int]) -> None:
        self.ticks = dict(ticks)

    def problems(self) -> list[str]:
        return []


# --------------------------------------------------------------------------------------------------------
# Teleoperation logic (no hardware, no network: tested in test_so101.py)
# --------------------------------------------------------------------------------------------------------
@dataclass
class Settings:
    hand: str = "right"
    scale: float = 1.0  # robot motion / hand motion, multiplied by the "Amplitude" slider of the app
    yaw: float = 0.0  # rad: turn the hand motion about the vertical, when you do not sit behind the arm
    min_z: float = 0.02  # m: lowest height of the gripper tip above the table
    min_radius: float = 0.09  # m: keep the gripper tip away from the base axis
    joint_speed: float = math.radians(90)  # rad/s, each arm joint
    home_speed: float = math.radians(35)  # rad/s, moves to the start pose
    gripper_time: float = 0.35  # s for a full open/close
    lead: float = 0.06  # m: the target never runs further than this ahead of the gripper
    smoothing: float = 0.05  # s: low-pass on the hand, removes tracking jitter
    jump: float = 0.15  # m: a hand "teleporting" further than this in one packet is a tracking glitch
    timeout: float = 0.3  # s without packet -> the arm holds its pose
    rotation: str = "absolute"  # absolute: the gripper takes the orientation of the palm frame; relative: it copies its turns
    offset: float = 0.0  # m: the point that drives the gripper tip, along the fingers from the palm centre


class Teleop:
    """Turns the stream of hand poses into joint commands.

    The app sends the palm frame: origin at the palm centre, x toward the fingers, z toward the index side.
    Position, relative with a clutch: when a hand starts driving (first packet, "Recaler", after a pause...)
    the present hand position and the present gripper position become the reference, and the arm does not
    move. After that the gripper tip reproduces the hand displacement from that reference.
    Orientation, "absolute" (default): the gripper frame (x = approach, z = jaw opening) takes the tilt and
    the roll of the palm frame; where the fingers head sideways is left to the base (see _in_arm_plane).
    "relative": the gripper reproduces the hand rotation from the reference instead.
    """

    def __init__(self, settings: Settings, limits: np.ndarray, q: np.ndarray, grip: float):
        self.settings, self.limits = settings, limits
        self.q = np.clip(np.asarray(q, float), limits[:, 0], limits[:, 1])  # commanded arm joints (rad)
        self.grip = float(grip)  # commanded gripper opening, 0..1
        self.ready = np.clip(kin.READY, limits[:, 0], limits[:, 1])
        self.state = "wait"  # wait | follow | home | fault
        self.note = ""
        self.pos_error = 0.0
        self._ref = None
        self._epoch = None
        self._home_seen = False
        self._home_best, self._home_stall = float("inf"), 0.0
        self._move = None
        self._filtered = None
        self._last_hand = None
        self._yaw = rot_z(settings.yaw)

    # -- return to the start pose --
    def go_ready(self) -> None:
        """Go back to the start pose without ever taking the gripper under the table.

        The simple way, all joints turning together, is used as soon as the model says it keeps the gripper
        tip above the floor. When it does not (it can sweep the gripper through the table), the tip is first
        brought toward its start position along a straight line, where the floor of teleoperation applies.
        """
        self.state, self._ref, self._move = "home", None, None
        self._home_best, self._home_stall = float("inf"), 0.0

    def _joint_line_is_clear(self) -> bool:
        floor = min(kin.forward(self.q)[0][2], self.settings.min_z) - 0.002
        return all(kin.forward(self.q + (self.ready - self.q) * t)[0][2] >= floor for t in np.linspace(0, 1, 25))

    def _step_home(self, dt: float) -> None:
        s = self.settings
        self.note = "retour à la pose de départ"
        if self._move is None:
            if not self._joint_line_is_clear():
                ready_p, ready_r, _, _ = kin.forward(self.ready)
                now_p = kin.forward(self.q)[0]
                distance = float(np.linalg.norm(ready_p - now_p))
                if distance < self._home_best - 0.002:
                    self._home_best, self._home_stall = distance, 0.0
                else:
                    self._home_stall += dt
                if self._home_stall >= 1.5:  # stuck: stop here rather than cut through the table
                    self.state, self.note = "wait", "pose de départ non atteinte"
                    return
                target = self._inside_workspace(now_p + clip_norm(ready_p - now_p, 0.03))
                q_goal, _, _ = kin.inverse(self.q, target, ready_r, self.limits)
                self._advance(q_goal, s.home_speed * dt)
                return
            span = float(np.abs(self.ready - self.q).max())
            self._move = (self.q.copy(), self.ready.copy(), max(span / s.home_speed, 0.3), 0.0)
        start, goal, duration, elapsed = self._move
        elapsed = min(elapsed + dt, duration)
        ease = 0.5 - 0.5 * math.cos(math.pi * elapsed / duration)  # slow start, slow stop
        self.q = start + (goal - start) * ease
        self._move = (start, goal, duration, elapsed)
        if elapsed >= duration:
            self.state, self._move = "wait", None

    def resync(self, q: np.ndarray, grip: float) -> None:
        """After a fault: restart from where the arm really is."""
        self.q = np.clip(np.asarray(q, float), self.limits[:, 0], self.limits[:, 1])
        self.grip, self._ref, self._move, self.state = float(grip), None, None, "wait"

    def fault(self, note: str) -> None:
        self.state, self.note, self._ref, self._move = "fault", note, None, None

    # -- one control step --
    def step(self, packet: Packet | None, age: float, dt: float) -> tuple[np.ndarray, float]:
        s = self.settings
        if self.state == "fault":
            return self.q, self.grip
        fresh = packet is not None and age <= s.timeout
        if fresh and packet.home and not self._home_seen and self.state != "home":
            self.go_ready()
        self._home_seen = bool(fresh and packet.home)

        if self.state == "home":
            self._step_home(dt)
            return self.q, self.grip

        hand = packet.hands.get(s.hand) if fresh else None
        if hand is None:
            self.state, self._ref, self._last_hand = "wait", None, None
            self.note = "pas de données du casque" if not fresh else f"main {s.hand} absente ou en pause"
            return self.q, self.grip

        point = hand.position + s.offset * hand.rotation[:, 0]  # palm centre, moved along the fingers
        position = self._yaw @ point
        rotation = self._yaw @ hand.rotation  # palm frame, seen from the arm
        glitch = self._last_hand is not None and np.linalg.norm(position - self._last_hand) > s.jump
        self._last_hand = position
        if self._ref is None or packet.epoch != self._epoch or glitch:
            # Clutch: take a new reference and do not move on this packet.
            tool_p, tool_r, _, _ = kin.forward(self.q)
            self._ref = (position, rotation, tool_p, tool_r)
            self._epoch, self._filtered = packet.epoch, None
            self.state, self.note = "follow", "nouvelle référence de la main"
            return self.q, self.grip

        ref_p, ref_r, tool_p, tool_r = self._ref
        goal_p = tool_p + s.scale * packet.scale * (position - ref_p)
        goal_r = self._in_arm_plane(rotation) if s.rotation == "absolute" else rotation @ ref_r.T @ tool_r
        if self._filtered is None:
            self._filtered = (goal_p, goal_r)
        else:
            alpha = 1 - math.exp(-dt / s.smoothing) if s.smoothing > 0 else 1.0
            old_p, old_r = self._filtered
            self._filtered = (old_p + alpha * (goal_p - old_p), old_r @ rotation_from_vector(alpha * rotation_vector(old_r.T @ goal_r)))
        goal_p, goal_r = self._filtered

        goal_p = self._inside_workspace(goal_p)
        now_p = kin.forward(self.q)[0]
        target = now_p + clip_norm(goal_p - now_p, s.lead)
        q_goal, self.pos_error, _ = kin.inverse(self.q, target, goal_r, self.limits)
        self._advance(q_goal, s.joint_speed * dt)

        if hand.grip is not None:
            step = dt / s.gripper_time
            self.grip += min(step, max(-step, hand.grip - self.grip))
        self.state = "follow"
        self.note = "hors d'atteinte" if self.pos_error > 0.01 else ""
        return self.q, self.grip

    def _in_arm_plane(self, palm: np.ndarray) -> np.ndarray:
        """The palm frame turned about the vertical so that the hand heads where the arm points.

        A 5-axis arm can tilt its gripper and roll it about the approach, not swing it sideways. Keeping only
        the tilt and roll of the palm makes them independent of where the hand heads (--yaw, a hand turned
        inward, a base that turned): otherwise a sideways heading would come out as extra tilt.
        With the fingers near vertical, heading and roll are the same motion: the hand is then read in the
        user's own frame (their forward = the arm's direction), so turning the hand about the vertical rolls
        the gripper, and nothing jumps when the fingers go from level to vertical.
        """
        fingers = palm[:2, 0]
        level = float(np.linalg.norm(fingers))  # cos of the finger elevation
        weight = float(np.clip((level - 0.05) / 0.25, 0.0, 1.0))
        weight = weight * weight * (3 - 2 * weight)  # smoothstep
        user = self.settings.yaw  # where the user's forward points, seen from the arm
        heading = user + weight * wrap_angle(math.atan2(fingers[1], fingers[0]) - user) if weight > 0 else user
        arm = -self.q[0]  # shoulder_pan turns the arm plane clockwise seen from above
        return rot_z(wrap_angle(arm - heading)) @ palm

    def _advance(self, q_goal: np.ndarray, max_step: float) -> None:
        """Move the joints toward `q_goal`, all in proportion (so the tool keeps heading for its target) and
        no joint faster than `max_step`. A step that would take the gripper tip under the floor is shortened."""
        delta = q_goal - self.q
        biggest = float(np.abs(delta).max())
        if biggest > max_step:
            delta = delta * (max_step / biggest)
        floor = min(kin.forward(self.q)[0][2], self.settings.min_z) - 1e-6
        for _ in range(5):
            if kin.forward(self.q + delta)[0][2] >= floor:
                self.q = self.q + delta
                return
            delta = delta * 0.5

    def _inside_workspace(self, p: np.ndarray) -> np.ndarray:
        p = p.copy()
        p[2] = max(p[2], self.settings.min_z)
        radial = p[:2] - kin.PAN_AXIS_XY
        r = np.linalg.norm(radial)
        if r < self.settings.min_radius:
            direction = radial / r if r > 1e-6 else np.array([1.0, 0.0])
            p[:2] = kin.PAN_AXIS_XY + direction * self.settings.min_radius
        return p


# --------------------------------------------------------------------------------------------------------
# Slow moves between two sets of motor positions (start and end of a session)
# --------------------------------------------------------------------------------------------------------
def glide(arm, start: dict[str, int], goal: dict[str, int], speed: float, label: str = "") -> None:
    distance = max(abs(goal[n] - start[n]) for n in MOTORS) / TICKS_PER_RAD
    if distance < 1e-3:
        return
    duration = max(distance / speed, 0.3)
    if label:
        print(f"{label} ({duration:.0f} s)…", flush=True)
    elapsed, last = 0.0, time.perf_counter()
    while True:
        now = time.perf_counter()
        elapsed, last = elapsed + min(now - last, 0.04), now  # a stalled PC must not make the arm jump ahead
        t = min(elapsed / duration, 1.0)
        ease = 0.5 - 0.5 * math.cos(math.pi * t)
        arm.write({n: int(round(start[n] + (goal[n] - start[n]) * ease)) for n in MOTORS})
        if t >= 1.0:
            return
        time.sleep(0.02)


def glide_path(arm, waypoints: list[dict[str, int]], speed: float, label: str,
               reached: list[dict[str, int]] | None = None) -> None:
    """Go through the waypoints one after the other. `reached` receives each waypoint once it is passed, so
    an interrupted move can be undone along the same path."""
    print(f"{label}…", flush=True)
    if reached is not None:
        reached.append(waypoints[0])
    for start, goal in zip(waypoints, waypoints[1:]):
        glide(arm, start, goal, speed)
        if reached is not None:
            reached.append(goal)


# Which joints move first when the arm rises from where it rests. Tried in this order.
_RISE_ORDERS = [
    [],  # all joints together
    [["shoulder_lift"]],
    [["shoulder_lift", "wrist_flex"]],
    [["wrist_flex"], ["shoulder_lift"]],
    [["elbow_flex"]],
    [["elbow_flex", "wrist_flex"]],
    [["wrist_flex"], ["elbow_flex"]],
]


def lowest_tip(alignment: Alignment, waypoints: list[dict[str, int]], samples: int = 40) -> float:
    """Lowest height of the gripper tip along straight moves between the waypoints, according to the model."""
    lowest = float("inf")
    for start, goal in zip(waypoints, waypoints[1:]):
        for t in np.linspace(0, 1, samples):
            ticks = {n: start[n] + (goal[n] - start[n]) * t for n in MOTORS}
            lowest = min(lowest, kin.forward(alignment.from_ticks(ticks)[0])[0][2])
    return lowest


def plan_rise(alignment: Alignment, start: dict[str, int], goal: dict[str, int], floor: float) -> list[dict[str, int]]:
    """Waypoints from the resting pose to the start pose that keep the gripper tip above the table.

    Moving every joint at once can sweep the gripper through the table, so a few orders are tried and
    checked with the model. The same waypoints, reversed, bring the arm back to rest at the end.
    """
    allowed = min(kin.forward(alignment.from_ticks(start)[0])[0][2], floor) - 0.005
    for order in _RISE_ORDERS:
        waypoints = [dict(start)]
        for group in order:
            waypoints.append({**waypoints[-1], **{n: goal[n] for n in group}})
        waypoints.append(dict(goal))
        if lowest_tip(alignment, waypoints) >= allowed:
            return waypoints
    raise BridgeError(
        "Je ne trouve pas de trajet sûr entre la position actuelle du bras et la pose de départ : la pince\n"
        "passerait sous la table. Replie ou relève le bras à la main, puis relance."
    )


def local_addresses() -> list[str]:
    """IPv4 addresses of this PC, to type in the app."""
    found = []
    try:  # the address of the default route first (a UDP "connect" sends nothing)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            found.append(probe.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            if info[4][0] not in found:
                found.append(info[4][0])
    except OSError:
        pass
    return [a for a in found if not a.startswith(("127.", "169.254.", "0."))]


# --------------------------------------------------------------------------------------------------------
# --align : record the joint zeros
# --------------------------------------------------------------------------------------------------------
def read_average(arm, count: int = 5) -> dict[str, float]:
    samples = [arm.read() for _ in range(count)]
    return {n: sum(s[n] for s in samples) / count for n in MOTORS}


def run_align(arm: RealArm, path: Path) -> None:
    arm.release()
    print(
        "\nALIGNEMENT (les moteurs sont libres, rien ne bouge tout seul)\n\n"
        "1. Tiens le bras EN ÉQUERRE, comme sur l'image so101_equerre.png (à côté de ce programme) :\n"
        "     - le premier segment (épaule -> coude) bien VERTICAL,\n"
        "     - l'avant-bras bien HORIZONTAL, vers l'avant,\n"
        "     - la pince HORIZONTALE, dans le prolongement de l'avant-bras,\n"
        "     - le tout pointant DROIT DEVANT la base,\n"
        "     - la pince « à plat », mâchoire mobile en HAUT (elle s'ouvre vers le haut).\n"
    )
    input("   Quand le bras est dans cette pose, appuie sur Entrée (sans le lâcher)… ")
    pose = read_average(arm)

    # Second pose: every joint turned the way the model calls positive, so the direction of each motor is
    # measured here, by hand, before any motor is powered.
    print(
        "\n2. En partant de l'équerre, amène le bras dans cette deuxième pose (au moins 20° sur chaque articulation) :\n"
        "     - tourne la base vers la DROITE (vu de derrière le bras),\n"
        "     - penche le premier segment vers l'AVANT,\n"
        "     - BAISSE l'avant-bras,\n"
        "     - incline la pince vers le BAS,\n"
        "     - tourne la pince : la mâchoire mobile (celle du haut) passe à GAUCHE (vu de derrière).\n"
        "   En clair : le bras se penche vers l'avant-droite, la pince pointe vers la table, tournée d'un quart de tour.\n"
    )
    sign = {}
    for attempt in range(3):
        input("   Quand le bras est dans cette pose, appuie sur Entrée… ")
        second = read_average(arm)
        delta = {n: second[n] - pose[n] for n in kin.ARM_JOINTS}
        small = [n for n in kin.ARM_JOINTS if abs(delta[n]) < math.radians(10) * TICKS_PER_RAD]
        if not small:
            sign = {n: 1 if delta[n] > 0 else -1 for n in kin.ARM_JOINTS}
            break
        print("   Pas assez bougé :", ", ".join(small), "(il faut au moins 10°). Recommence la deuxième pose.")
    if not sign:
        raise BridgeError("Deuxième pose non reconnue : relance l'alignement.")

    input("\n3. Pose le bras. FERME la pince à fond à la main, puis Entrée… ")
    closed = read_average(arm)[kin.GRIPPER]
    input("4. OUVRE la pince en grand à la main, puis Entrée… ")
    opened = read_average(arm)[kin.GRIPPER]
    if abs(opened - closed) < 200:
        raise BridgeError("La pince a à peine bougé entre « fermée » et « ouverte » : recommence l'alignement.")

    calibration = arm.calibration
    ranges = {n: (c.range_min, c.range_max) for n, c in calibration.items()}
    alignment = Alignment(
        {n: round(pose[n], 1) for n in kin.ARM_JOINTS}, sign,
        int(round(closed)), int(round(opened)), ranges, calibration_signature(calibration),
    )
    alignment.save(path)
    print("\nAlignement enregistré dans", path)
    inverted = [n for n in kin.ARM_JOINTS if sign[n] < 0]
    if inverted:
        print("Sens inversé par rapport au modèle :", ", ".join(inverted))
        print("  C'est rare sur un SO-101 monté normalement : vérifie que tu as bien bougé dans les sens demandés.")
    print("Course utilisable de chaque articulation autour de l'équerre (0°) :")
    for i, name in enumerate(kin.ARM_JOINTS):
        lo, hi = np.degrees(alignment.limits[i])
        warn = "   <- peu de marge d'un côté : vérifie la pose, ou refais la calibration" if min(-lo, hi) < 15 else ""
        print(f"   {name:14s} {lo:+7.1f}° … {hi:+7.1f}°{warn}")
    print("\nVérifie ensuite les sens de rotation :  python so101_bridge.py --port", arm.port, "--check")


# --------------------------------------------------------------------------------------------------------
# --check : move each joint a little, the user checks the direction
# --------------------------------------------------------------------------------------------------------
CHECKS = [
    ("wrist_roll", 15, "le HAUT de la pince part vers la GAUCHE (vu de derrière le bras)"),
    ("wrist_flex", 12, "le bout de la pince DESCEND"),
    ("shoulder_pan", 12, "le bras tourne vers la DROITE (vu de derrière)"),
    ("elbow_flex", 10, "l'avant-bras DESCEND"),
    ("shoulder_lift", 10, "le bras penche vers l'AVANT"),
]


def descend(arm, current: dict[str, int], reached: list[dict[str, int]], speed: float) -> None:
    """Back to rest along the waypoints already reached on the way up, in reverse: a path the arm has
    just travelled, so nothing is in the way."""
    try:
        glide_path(arm, [current] + reached[::-1], speed, "Retour à la position de repos")
        time.sleep(0.3)
    except KeyboardInterrupt:
        print("Retour interrompu : les moteurs sont relâchés tout de suite.")


def run_check(arm: RealArm, alignment: Alignment, path: Path, floor: float) -> None:
    q = np.clip(kin.READY, alignment.limits[:, 0], alignment.limits[:, 1])
    reached: list[dict[str, int]] = []
    print("\nVÉRIFICATION DES SENS. Le bras se lève en pose de départ, puis chaque articulation bouge un peu,")
    print("lentement, et revient. Garde une main près de l'interrupteur de l'alimentation. Ctrl+C arrête tout.\n")
    try:
        arm.prepare()
        start = arm.hold()
        grip = alignment.from_ticks(start)[1]
        rise = plan_rise(alignment, start, alignment.to_ticks(q, grip), floor)
        input("Dégage la zone autour du bras, puis Entrée… ")
        glide_path(arm, rise, math.radians(30), "Montée en pose de départ", reached)
        print("Attendu : pince à 22 cm devant la base et 14 cm au-dessus de la table, inclinée à 45° vers le bas.\n")
        for name, degrees, expected in CHECKS:
            i = kin.ARM_JOINTS.index(name)
            delta = math.radians(degrees)
            if q[i] + delta > alignment.limits[i, 1]:
                delta, expected = -delta, "le mouvement INVERSE de : " + expected
            input(f"{name} : Entrée pour bouger de {math.degrees(delta):+.0f}°… ")
            moved = q.copy()
            moved[i] += delta
            glide(arm, alignment.to_ticks(q, grip), alignment.to_ticks(moved, grip), math.radians(20), "  aller")
            print(f"  Attendu : {expected}.")
            time.sleep(1.0)
            glide(arm, alignment.to_ticks(moved, grip), alignment.to_ticks(q, grip), math.radians(20), "  retour")
        input("gripper : Entrée pour fermer la pince, l'ouvrir en grand, puis la remettre comme avant… ")
        now, closed, opened = (alignment.to_ticks(q, g) for g in (grip, 0.0, 1.0))
        glide(arm, now, closed, math.radians(60), "  fermeture")
        print("  Attendu : la pince est FERMÉE.")
        time.sleep(1.0)
        glide(arm, closed, opened, math.radians(60), "  ouverture")
        print("  Attendu : la pince est OUVERTE en grand.")
        time.sleep(1.0)
        glide(arm, opened, now, math.radians(60), "  retour")
        print(
            "\nSi une articulation est partie dans l'autre sens, ouvre", path.name,
            "et mets son « sign » à -1.\nSi la pince s'est fermée au lieu de s'ouvrir, échange gripper_closed et gripper_open."
        )
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
    finally:
        try:
            if reached:
                descend(arm, arm.read(), reached, math.radians(30))
        except Exception as e:
            print("Impossible de ranger le bras :", str(e).strip().splitlines()[-1] if str(e).strip() else type(e).__name__)
        try:
            arm.release()
            print("Moteurs relâchés.")
        except Exception:
            print("ATTENTION : les moteurs ne répondent plus. Coupe l'alimentation à la main si le bras force encore.")


# --------------------------------------------------------------------------------------------------------
# Teleoperation
# --------------------------------------------------------------------------------------------------------
def run_teleop(arm, alignment: Alignment, settings: Settings, udp_port: int, assume_yes: bool, dry: bool) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", udp_port))
    sock.settimeout(0.02)
    addresses = local_addresses()
    print("\nDans l'app Robot Lab (Vision Pro), active « Piloter un SO-101 réel » et entre :")
    print("   adresse du PC :", "  ou  ".join(addresses) if addresses else "(aucune adresse réseau trouvée)")
    print("   port          :", udp_port)
    print("Le casque et le PC doivent être sur le même réseau Wi-Fi.")

    teleop = None
    reached: list[dict[str, int]] = []  # waypoints passed on the way up, to come back down the same way
    risen = False
    try:
        arm.prepare()
        rest = arm.hold()  # torque on, nothing moves
        teleop = Teleop(settings, alignment.limits, *alignment.from_ticks(rest))
        rise = plan_rise(alignment, rest, alignment.to_ticks(teleop.ready, teleop.grip), settings.min_z)
        if not assume_yes:
            input("\nLe bras va se lever lentement en pose de départ. Dégage la zone, puis Entrée… ")
        glide_path(arm, rise, settings.home_speed, "Montée en pose de départ", reached)
        risen = True
        teleop.resync(teleop.ready, teleop.grip)
        print(f"Prêt. Le bras suit la main {'droite' if settings.hand == 'right' else 'gauche'}. Ctrl+C pour arrêter.\n", flush=True)

        packet, packet_time, sender = None, 0.0, None
        received = 0
        last = last_print = last_reply = last_health = time.perf_counter()
        hinted = False
        while True:
            try:
                data, sender = sock.recvfrom(4096)
                new = parse_packet(data)
                sock.setblocking(False)  # drain what queued up meanwhile, keep only the latest
                try:
                    while True:
                        data, sender = sock.recvfrom(4096)
                        new = parse_packet(data) or new
                except (BlockingIOError, OSError):
                    pass
                sock.settimeout(0.02)
                if new is not None:
                    packet, packet_time = new, time.perf_counter()
                    received += 1
            except (TimeoutError, socket.timeout):
                pass
            except OSError:
                pass  # e.g. "connection reset" raised by Windows after a reply to a closed port

            now = time.perf_counter()
            dt, last = min(now - last, 0.05), now
            q, grip = teleop.step(packet, now - packet_time, dt)
            try:
                if teleop.state != "fault":
                    arm.write(alignment.to_ticks(q, grip))
                if now - last_health > 0.5:
                    last_health = now
                    problems = arm.problems()
                    if problems and teleop.state != "fault":
                        teleop.fault(" ; ".join(problems))
                        arm.write(arm.read())  # hold where the arm really is
                        print("\n! DÉFAUT MOTEUR :", teleop.note)
                        print("  Le bras est figé. Une surcharge ne s'efface qu'en coupant puis rallumant le 5 V.")
                        print("  (Alimentation trop faible ? Le SO-101 demande 5 V, 4 A au moins.)\n", flush=True)
                    elif not problems and teleop.state == "fault":
                        teleop.resync(*alignment.from_ticks(arm.hold()))
                        print("Défaut effacé : le bras reprend là où il est. Recale ta main dans l'app.\n", flush=True)
            except (ConnectionError, RuntimeError, OSError) as e:
                if teleop.state != "fault":
                    teleop.fault(f"liaison avec le bras perdue ({type(e).__name__})")
                    print("\n! LIAISON AVEC LE BRAS PERDUE :", str(e).strip().splitlines()[-1])
                    print("  Vérifie les câbles et l'alimentation. Le programme réessaie tout seul.\n", flush=True)

            if sender is not None and now - last_reply > 0.25:
                last_reply = now
                reply = {"v": PROTOCOL_VERSION, "ok": teleop.state != "fault", "state": teleop.state, "msg": teleop.note}
                try:
                    sock.sendto(json.dumps(reply).encode(), sender)
                except OSError:
                    pass
            if now - last_print > 1.0:
                tool = kin.forward(q)[0]
                print(
                    f"[{teleop.state:6s}] {received:3d} paquets/s · pince x={tool[0] * 100:5.1f} y={tool[1] * 100:5.1f} "
                    f"z={tool[2] * 100:5.1f} cm · ouverture {grip * 100:3.0f} %  {teleop.note}", flush=True,
                )
                if received == 0 and packet is None and not hinted and now - last_reply > 15:
                    hinted = True
                    print(
                        "  Aucun paquet reçu. Vérifie : l'adresse et le port dans l'app, que le casque est sur le même\n"
                        "  Wi-Fi, et que le pare-feu Windows autorise Python en réseau privé (UDP entrant)."
                    )
                received, last_print = 0, now
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
    finally:
        sock.close()
        try:
            park(arm, alignment, teleop, reached, risen, settings.home_speed)
        except KeyboardInterrupt:
            print("Rangement interrompu.")
        except Exception as e:  # the bus is gone: nothing more can be done from here
            print("Impossible de ranger le bras :", str(e).strip().splitlines()[-1] if str(e).strip() else type(e).__name__)
        try:
            arm.release()
            print("Moteurs relâchés.")
        except Exception:
            if not dry:
                print("ATTENTION : les moteurs ne répondent plus. Coupe l'alimentation à la main si le bras force encore.")


def park(arm, alignment: Alignment, teleop: Teleop | None, reached: list[dict[str, int]], risen: bool, speed: float) -> None:
    """End of a session: back to the start pose through the model (the gripper stays above the table),
    then down to the resting pose by the way the arm came up."""
    if not reached:
        return  # the arm never left its resting pose
    if not risen:  # stopped during the rise: undo the part of the path already travelled
        descend(arm, arm.read(), reached, speed)
        return
    if teleop is None or teleop.state == "fault":
        print("Défaut en cours : le bras ne peut pas être rangé. TIENS-LE, les moteurs vont être relâchés.")
        time.sleep(3.0)
        return
    teleop.go_ready()
    print("Retour à la pose de départ…", flush=True)
    deadline = time.perf_counter() + 30
    while teleop.state == "home" and time.perf_counter() < deadline:
        q, grip = teleop.step(None, 9.0, 0.02)
        arm.write(alignment.to_ticks(q, grip))
        time.sleep(0.02)
    if teleop.state == "home" or not np.allclose(teleop.q, teleop.ready, atol=0.02):
        print("La pose de départ n'a pas été atteinte : TIENS le bras, les moteurs vont être relâchés.")
        time.sleep(3.0)
        return
    descend(arm, alignment.to_ticks(teleop.q, teleop.grip), reached, speed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", help="port série du bras, ex. COM8")
    parser.add_argument("--id", default="follower", help="identifiant de calibration LeRobot (défaut : follower)")
    parser.add_argument("--align", action="store_true", help="enregistrer les zéros des articulations (une fois)")
    parser.add_argument("--check", action="store_true", help="bouger chaque articulation un peu pour vérifier les sens")
    parser.add_argument("--dry-run", action="store_true", help="sans robot : affiche seulement ce qui serait fait")
    parser.add_argument("--hand", choices=["right", "left"], default="right", help="main qui pilote le bras")
    parser.add_argument("--scale", type=float, default=1.0, help="déplacement du robot / déplacement de la main")
    parser.add_argument("--yaw", type=float, default=0.0, help="degrés : tourne les mouvements si tu n'es pas derrière le bras")
    parser.add_argument("--min-z", type=float, default=2.0, help="cm : hauteur minimale de la pince au-dessus de la table")
    parser.add_argument("--rotation", choices=["absolute", "relative"], default="absolute",
                        help="absolute : la pince prend l'orientation de la paume ; relative : elle copie ses rotations")
    parser.add_argument("--offset", type=float, default=0.0,
                        help="cm : point qui pilote la pince, le long des doigts depuis le centre de la paume")
    parser.add_argument("--speed", type=float, default=90.0, help="vitesse maximale des articulations, en °/s")
    parser.add_argument("--udp-port", type=int, default=DEFAULT_UDP_PORT)
    parser.add_argument("--yes", action="store_true", help="ne pas demander de confirmation avant de lever le bras")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")

    settings = Settings(hand=args.hand, scale=args.scale, yaw=math.radians(args.yaw), min_z=args.min_z / 100,
                        joint_speed=math.radians(args.speed), rotation=args.rotation, offset=args.offset / 100)
    arm = None
    try:
        if args.dry_run:
            alignment = Alignment.nominal()
            arm = DryArm(alignment)
            print("SIMULATION : aucun moteur n'est commandé.")
            run_teleop(arm, alignment, settings, args.udp_port, True, True)
            return
        if not args.port:
            raise BridgeError("Indique le port du bras, par exemple --port COM8 (ou --dry-run pour essayer sans robot).")
        arm = RealArm(args.port, args.id)
        arm.connect()
        if args.align:
            run_align(arm, alignment_path(args.id))
            return
        alignment = Alignment.load(arm.calibration, alignment_path(args.id))
        if args.check:
            run_check(arm, alignment, alignment_path(args.id), settings.min_z)
        else:
            run_teleop(arm, alignment, settings, args.udp_port, args.yes, False)
    except BridgeError as e:
        print("\nERREUR :", e)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
        if arm is not None and not args.dry_run:
            try:
                arm.release()
            except Exception:
                pass
    finally:
        if arm is not None:
            arm.close()


if __name__ == "__main__":
    main()
