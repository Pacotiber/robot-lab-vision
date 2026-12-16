#!/usr/bin/env python
"""
Robot Lab -> SO-101 bridge.

The Apple Vision Pro app streams the tracked hands on the local network (UDP, JSON). This program runs on
the PC wired to a real SO-101 follower arm and makes the arm follow one hand: the gripper tip follows the
palm centre, the calibrated Vision Pro pilot aligns the jaws to the thumb–index line within the arm’s 5 axes, and
pinching thumb and index closes the gripper.

Run it with the Python of a LeRobot 0.4.x environment (pip install "lerobot[feetech]==0.4.1"):

    python so101_bridge.py --port COM8 --align     once: record where the joint zeros are
    python so101_bridge.py --port COM8 --where     read the pose live, motors free: checks the alignment by hand
    python so101_bridge.py --port COM8 --check     move each joint a little to check directions
    python so101_bridge.py --port COM8             teleoperation
    python so101_bridge.py --dry-run               no robot: only prints what it would do

At each start of the teleoperation it asks whether to also stream the raw video of the RealSense on the network,
for the headset (realsense_stream.py, http://<PC>:8091/video.mjpg); --camera / --no-camera answer in advance.

Stop with Ctrl+C: the arm goes back to where it was at start, then the motors are released.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import so101_kinematics as kin
from so101_pick import BottlePick, PickRequest

PROTOCOL_VERSION = 1
DEFAULT_UDP_PORT = 8765
# FEETECH no-load ratings at nominal supply voltage, in degrees/second (RPM × 6).
SERVO_RATES = {"C001": 52 * 6.0, "C018": 45 * 6.0}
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
    if norm < 1e-6 and angle > math.pi / 2:
        # At a half-turn, R + I is proportional to axis * axis.T. A column retains the relative signs.
        symmetric = rot + rot.T + 2 * np.eye(3)
        direction = symmetric[:, np.argmax(np.diag(symmetric))]
        if direction @ axis < 0:
            direction = -direction
        return direction / np.linalg.norm(direction) * angle
    return axis / max(norm, 1e-12) * angle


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
    wrist_mode: str | None = None  # forearm = joint 4, table = tool pitch, fingers = jaw axis
    wrist_angle: float | None = None  # radians, absent while the reference is hidden
    palm: np.ndarray | None = None  # rigid hand frame for roll when the jaw line becomes end-on
    reverse_roll: bool = False


@dataclass
class Packet:
    seq: int
    epoch: int  # changes each time the app asks for a new hand reference ("Recaler", pause...)
    home: bool  # the app asked the arm to go back to its start pose
    scale: float
    hands: dict[str, Hand]  # only the hands that are tracked and allowed to drive
    speed: float = 1.0  # optional "speed" slider of the sender: fraction of the joint speed limit (0.05..1)
    absolute: bool = False  # optional: the hand position is already where the gripper tip must go (arm frame)
    control_hand: str | None = None  # calibrated, single-hand Vision Pro pilot
    arm_span: float | None = None  # neutral-to-extended hand travel in metres
    headset_filter: bool = False   # calibrated pilot already applied the operator's tracking filter
    tracking_gap_count: int | None = None  # absent when disarmed, increments once per tracking interruption
    gripper_speed: float | None = None  # independent opening/closing speed on newer headsets
    pick: PickRequest | None = None


def parse_packet(data: bytes) -> Packet | None:
    """Decode one datagram. Anything malformed gives None: a bad packet must never move the arm."""
    try:
        msg = json.loads(data)
        if not isinstance(msg, dict) or msg.get("v") != PROTOCOL_VERSION:
            return None
        selected = msg.get("controlHand")
        if selected is not None and selected not in ("left", "right"):
            return None
        gripper_speed = msg.get("gripperSpeed")
        if gripper_speed is not None and (not selected or type(gripper_speed) not in (int, float)
                                          or not 0.05 <= gripper_speed <= 1):
            return None
        span = msg.get("armSpan")
        if span is not None:
            span = float(span)
            if not 0.08 <= span <= 1.1:
                return None
        gaps = msg.get("trackingGapCount")
        if gaps is not None and (type(gaps) is not int or gaps < 0 or selected is None or span is None or msg.get("absolute") is True):
            return None
        hands = {}
        for h in msg.get("hands", []):
            if not isinstance(h, dict) or not h.get("active") or h.get("side") not in ("left", "right"):
                continue
            if selected is not None and h["side"] != selected:
                continue
            p, q = np.array(h["p"], float), np.array(h["q"], float)  # q = (x, y, z, w)
            if p.shape != (3,) or q.shape != (4,) or not (np.isfinite(p).all() and np.isfinite(q).all()):
                continue
            if abs(np.linalg.norm(q) - 1) > 0.05:
                continue
            grip = h.get("grip")
            grip = min(1.0, max(0.0, float(grip))) if grip is not None and math.isfinite(grip) else None
            closed = bool(h["closed"]) if h.get("closed") is not None else None
            mode, angle = h.get("wristMode"), h.get("wristAngle")
            if mode is not None and (not selected or mode not in ("forearm", "table", "fingers")):
                return None
            if angle is not None and (mode is None or type(angle) not in (float, int)
                                      or not -1.571 <= angle <= 1.571):
                return None
            palm = None
            if h.get("palmQ") is not None:
                pq = np.asarray(h["palmQ"], float)
                if pq.shape != (4,) or not np.isfinite(pq).all() or abs(np.linalg.norm(pq) - 1) > 0.05:
                    return None
                palm = kin.quat_to_matrix((pq[3], pq[0], pq[1], pq[2]))
            reverse = h.get("reverseRoll", False)
            if type(reverse) is not bool:
                return None
            hands[h["side"]] = Hand(p, kin.quat_to_matrix((q[3], q[0], q[1], q[2])), grip, closed,
                                    mode, angle, palm, reverse)
        pick = None
        if "pick" in msg:
            if (not selected or hands or msg.get("home") or msg.get("absolute") or span is not None
                    or gaps is not None or type(msg.get("seq")) is not int or msg["seq"] < 1):
                return None
            pick = PickRequest.parse(msg["pick"])
        scale = float(msg.get("scale", 1.0))
        scale = scale if math.isfinite(scale) and 0.1 <= scale <= 3 else 1.0
        speed = float(msg.get("speed", 1.0))
        speed = min(1.0, max(0.05, speed)) if math.isfinite(speed) else 1.0
        return Packet(int(msg.get("seq", 0)), int(msg.get("epoch", 0)), bool(msg.get("home", False)), scale, hands,
                      speed, msg.get("absolute") is True, selected, span,
                      selected is not None and msg.get("smoothingMS") in (0, 25, 80), gaps, gripper_speed, pick)
    except (ValueError, KeyError, TypeError, OverflowError):
        return None


# --------------------------------------------------------------------------------------------------------
# Joint angles of the model <-> motor steps of this arm
# --------------------------------------------------------------------------------------------------------
class Alignment:
    """Where the model zero of each joint is, in motor steps, for one calibrated arm."""

    def __init__(self, zero: dict[str, float], sign: dict[str, int], gripper_closed: int, gripper_open: int,
                 ranges: dict[str, tuple[int, int]], signature: dict | None = None, checked: str | None = None,
                 notes: dict | None = None):
        self.zero, self.sign = zero, sign
        self.gripper_closed, self.gripper_open = gripper_closed, gripper_open
        self.ranges, self.signature = ranges, signature
        self.checked = checked  # when --check was passed on the real arm with this file, None if never
        self.notes = dict(notes or {})  # anything else written in the file (date, remarks): kept as it is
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
        return cls(zero, {n: 1 for n in kin.ARM_JOINTS}, 2048, 3100, ranges, checked="simulation")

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
        notes = {k: v for k, v in data.items() if k not in cls.KEYS}
        return cls(data["zero_ticks"], data["sign"], data["gripper_closed"], data["gripper_open"], ranges, signature,
                   data.get("checked"), notes)

    KEYS = ("zero_ticks", "sign", "gripper_closed", "gripper_open", "calibration", "checked")

    def save(self, path: Path) -> None:
        data = {
            "zero_ticks": self.zero, "sign": self.sign,
            "gripper_closed": self.gripper_closed, "gripper_open": self.gripper_open,
            "calibration": self.signature, "checked": self.checked,
            **{"created": time.strftime("%Y-%m-%d %H:%M"), **self.notes},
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

    @property
    def inverted(self) -> list[str]:
        """Joints recorded as turning the other way than on a standard SO-101 (a motor mounted reversed: rare)."""
        return [n for n in kin.ARM_JOINTS if self.sign[n] < 0]


def calibration_signature(calibration: dict) -> dict:
    return {n: [c.homing_offset, c.range_min, c.range_max] for n, c in calibration.items()}


# --------------------------------------------------------------------------------------------------------
# Where is the zero of each joint? In the middle of its travel, as in the model and in LeRobot.
# --------------------------------------------------------------------------------------------------------
# The model (so101_new_calib) puts each joint zero in the middle of its travel between the two mechanical stops,
# and LeRobot counts its degrees from the middle of the range swept during the calibration. A square pose held
# by hand is much less accurate: on the same arm, three of them differed by 6 to 10 degrees per joint, and the
# forearm was each time 8 degrees off. The wrist roll has no stops to count on: its zero is the one set by eye.
MID_TRAVEL = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
SWEEP_SLACK = math.radians(10)  # a sweep this much shorter than the model's travel did not go from stop to stop


def zeros_from_sweep(ranges: dict[str, tuple[int, int]], square: dict[str, float],
                     rest: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    """Model zero of each arm joint, in motor steps, and the joints for which the hand-held square pose had to
    be trusted because the calibration did not sweep their whole travel.

    The resting pose counts as part of the sweep: an arm at rest often leans on a stop the sweep stopped short of.
    """
    zero, by_eye = {}, []
    for i, name in enumerate(kin.ARM_JOINTS):
        lo, hi = min(ranges[name][0], rest[name]), max(ranges[name][1], rest[name])
        whole = (hi - lo) / TICKS_PER_RAD >= kin.LIMITS[i, 1] - kin.LIMITS[i, 0] - SWEEP_SLACK
        if name in MID_TRAVEL and whole:
            zero[name] = round((lo + hi) / 2, 1)
        else:
            zero[name] = round(float(square[name]), 1)
            if name in MID_TRAVEL:
                by_eye.append(name)
    return zero, by_eye


# --------------------------------------------------------------------------------------------------------
# Is the alignment believable? The folded resting pose tells, before any motor is powered.
# --------------------------------------------------------------------------------------------------------
# At rest every SO-101 looks the same: upper arm leaning back, forearm folded on it, gripper tilted down in
# front of the base. Sign of each "pitch" joint there, and how far (degrees) it is at least from the square pose.
REST_POSE = {"shoulder_lift": (-1, 60.0), "elbow_flex": (1, 50.0), "wrist_flex": (1, 25.0)}


def signs_from_rest(zero: dict[str, float], rest: dict[str, float]) -> tuple[dict[str, int], list[str]]:
    """Which way shoulder_lift, elbow_flex and wrist_flex turn, from the motor steps in the square pose (`zero`)
    and in the folded resting pose (`rest`).

    Nothing has to be moved "the right way" by hand: holding a second pose did not work, because the angle of
    the elbow also depends on where the shoulder is. Returns the signs, and the joints that are too close to
    the square pose to tell (the arm is not at rest)."""
    sign, unclear = {}, []
    for name, (expected, least) in REST_POSE.items():
        moved = math.degrees((rest[name] - zero[name]) / TICKS_PER_RAD)
        if abs(moved) < least:
            unclear.append(name)
        else:
            sign[name] = expected if moved > 0 else -expected
    return sign, unclear


def looks_at_rest(q: np.ndarray) -> bool:
    lift, elbow, wrist = (math.degrees(v) for v in q[1:4])
    tip = kin.forward(q)[0]
    return bool(lift < -REST_POSE["shoulder_lift"][1] and elbow > REST_POSE["elbow_flex"][1]
                and wrist > REST_POSE["wrist_flex"][1] and -0.06 < tip[2] < 0.12 and 0.0 < tip[0] < 0.32)


def describe_pose(q: np.ndarray) -> str:
    """Where the model says the gripper tip is, in words that a ruler can check."""
    tip, rot, _, _ = kin.forward(q)
    heading = np.array([math.cos(-q[0]), math.sin(-q[0])])  # where the arm points, seen from above
    ahead = float((tip[:2] - kin.PAN_AXIS_XY) @ heading) * 100
    height = float(tip[2]) * 100
    tilt = math.degrees(math.asin(float(np.clip(-rot[2, 0], -1.0, 1.0))))
    where = f"{ahead:.0f} cm devant l'axe de la base" if ahead >= 0 else f"{-ahead:.0f} cm DERRIÈRE l'axe de la base"
    high = f"{height:.0f} cm au-dessus de la table" if height >= -0.5 else f"{-height:.0f} cm SOUS la table"
    way = "à l'horizontale" if abs(tilt) < 3 else f"inclinée de {abs(tilt):.0f}° vers le {'bas' if tilt > 0 else 'haut'}"
    return f"pince à {where}, {high}, {way}"


def start_report(alignment: Alignment, ticks: dict[str, int], file: str = "le fichier d'alignement") -> tuple[str, str | None]:
    """What the model says of the pose the arm is in, and a reason to refuse to move when that cannot be true.

    A motor recorded the wrong way round sends the arm to a mirrored pose: it happened, and the arm then never is
    where the program believes. Before the motors are powered the arm lies on the table, so a gripper "high in the
    air" that becomes a folded resting arm once a joint is mirrored gives the mistake away."""
    q = alignment.from_ticks(ticks)[0]
    text = describe_pose(q)
    if looks_at_rest(q):
        return text + " (bras au repos)", None
    height = kin.forward(q)[0][2]
    if -0.06 < height < 0.12:
        return text, None  # lying on the table some other way: nothing to say
    names = list(REST_POSE)
    for count in (1, 2, 3):  # the fewest mirrored joints that turn this pose into a resting arm
        for mask in range(1, 8):
            chosen = [n for i, n in enumerate(names) if mask >> i & 1]
            if len(chosen) != count:
                continue
            other = q.copy()
            for n in chosen:
                other[kin.ARM_JOINTS.index(n)] *= -1
            if looks_at_rest(other):
                return text, (
                    f"L'alignement ne correspond pas au bras. D'après lui : {text}.\n"
                    f"Or le bras a tout l'air d'être au repos, avec {' et '.join(chosen)} enregistré à l'envers.\n"
                    f"Correction : dans {file}, inverse le « sign » de {' et '.join(chosen)} (1 <-> -1), "
                    "ou relance --align.\nVérifie ensuite sans moteur avec --where."
                )
    if height < -0.08:
        return text, (
            f"L'alignement ne correspond pas au bras. D'après lui : {text}, ce qui est impossible.\n"
            "Refais la calibration LeRobot en allant bien d'une butée à l'autre, puis --align, et vérifie sans moteur\n"
            "avec --where."
        )
    return text, None


# --------------------------------------------------------------------------------------------------------
# The arm: real (LeRobot bus) or simulated (--dry-run)
# --------------------------------------------------------------------------------------------------------
@dataclass
class MotorHealth:
    problems: list[str]
    overload_only: bool = False
    arm_scale: float = 1.0
    gripper_scale: float = 1.0
    faulted_motors: tuple[str, ...] = ()
    voltage_only: bool = False  # only "input voltage out of range": the motors still work, the arm slows down
    gripper_load: float | None = None  # fresh sample only: gripper effort / its overload threshold
    gripper_tick: int | None = None  # measured gripper position, read only while its effort is high

    @classmethod
    def from_status(cls, status: dict[str, int]) -> "MotorHealth":
        if not all(name in status for name in MOTORS):
            raise ConnectionError("Réponse de santé moteur incomplète.")
        active = {name: int(status[name]) for name in MOTORS if status[name]}
        messages = []
        known_mask = sum(1 << bit for bit in STATUS_BITS)
        for name, value in active.items():
            errors = [text for bit, text in STATUS_BITS.items() if value & (1 << bit)]
            if value & ~known_mask:
                errors.append(f"status 0x{value:02x}")
            messages.append(f"{name} : {', '.join(errors)}")
        return cls(messages, bool(active) and all(value == 1 << 5 for value in active.values()),
                   faulted_motors=tuple(active),
                   voltage_only=bool(active) and all(value == 1 << 0 for value in active.values()))

    def apply_load(self, loads: dict[str, int], limits: dict[str, int]) -> None:
        # Present_Load is directional (bit 10), in tenths of a percent; Overload_Torque is in percent.
        # At 70% of the configured threshold start slowing the requested motion. Keep a quarter-speed
        # approach under load; the servo's own overload status is handled separately.
        for name in MOTORS:
            magnitude = abs(int(loads[name])) & 0x3ff
            threshold = int(limits[name])
            if not 0 < threshold <= 100:
                continue
            ratio = magnitude / (10 * threshold)
            scale = min(1.0, max(0.25, (1.0 - ratio) / 0.30))
            if name == kin.GRIPPER:
                self.gripper_scale = scale
                self.gripper_load = ratio
            else:
                self.arm_scale = min(self.arm_scale, scale)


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
        self.overload_limits: dict[str, int] | None = None
        self.last_load_at = -math.inf
        self.load_scales = (1.0, 1.0)
        self.free: set[str] = set()  # motors left without torque: resting on a stop beyond their calibrated range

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
        ticks = self.bus.sync_read("Present_Position", normalize=False, num_retry=2)
        if not all(name in ticks for name in MOTORS):
            raise ConnectionError("Retour de position moteur incomplet.")
        return {name: int(ticks[name]) for name in MOTORS}

    @staticmethod
    def _soft(action, *args, **kwargs) -> None:
        """A motor that answers with an error flag in its reply (input voltage out of range, overload...) has still
        carried out the order: the flag is in its Status register too, where ArmLink handles it. Only a motor that
        does not answer at all means a lost link."""
        try:
            action(*args, **kwargs)
        except RuntimeError as e:
            if "RxPacketError" not in str(e):
                raise

    def prepare(self) -> None:
        """Same motor settings as SO101Follower.configure(), but torque stays off: configure() switches it
        back on, and each joint would jump to whatever old goal it still holds."""
        self._soft(self.bus.disable_torque, num_retry=3)
        for name in MOTORS:
            self._soft(self.bus.write, "Return_Delay_Time", name, 0, num_retry=3)  # answer at once
            self._soft(self.bus.write, "Maximum_Acceleration", name, 254, num_retry=3)
            # soft starts: lower current peaks. The gripper is light and must snap shut: full acceleration.
            self._soft(self.bus.write, "Acceleration", name, 254 if name == kin.GRIPPER else 100, num_retry=3)
            self._soft(self.bus.write, "Operating_Mode", name, 0, num_retry=3)  # position control
            # 32 (factory value) rather than LeRobot's 16: the effort is P x error, and with 16 the shoulder lags
            # 10-15 deg behind its goal when it lifts the arm, so the real gripper sits lower than the model's.
            self._soft(self.bus.write, "P_Coefficient", name, 16 if name == kin.GRIPPER else 32, num_retry=3)
            self._soft(self.bus.write, "I_Coefficient", name, 0, num_retry=3)
            self._soft(self.bus.write, "D_Coefficient", name, 32, num_retry=3)
            self._soft(self.bus.write, "Goal_Velocity", name, 0, normalize=False, num_retry=3)  # no extra speed cap
            if name == kin.GRIPPER:  # protect the gripper motor when it squeezes an object
                self._soft(self.bus.write, "Max_Torque_Limit", name, 500, num_retry=3)
                self._soft(self.bus.write, "Protection_Current", name, 250, num_retry=3)
                self._soft(self.bus.write, "Overload_Torque", name, 25, num_retry=3)

    SLACK = 100  # motor steps (9 deg) a joint may lie outside its calibrated range when the torque comes on

    def _inside(self, name: str, tick: float) -> bool:
        return self.calibration[name].range_min <= tick <= self.calibration[name].range_max

    def _power(self, name: str, tick: int) -> None:
        self._soft(self.bus.write, "Goal_Position", name, tick, normalize=False, num_retry=3)
        self._soft(self.bus.write, "Torque_Limit", name, 1000 if name != kin.GRIPPER else 500, normalize=False, num_retry=3)
        self._soft(self.bus.enable_torque, name, num_retry=3)

    def hold(self) -> dict[str, int]:
        """Switch torque on with every goal set to the present position: nothing moves.

        A motor clamps every goal to its calibrated limits. An arm at rest often leans on a stop a few degrees
        beyond them (the calibration sweep stopped short): powered there, that motor would go to its limit at
        once and press the gripper on the table. It stays free instead, until its goal comes inside the range
        (see write). More than a few degrees outside is refused: the calibration no longer fits the arm."""
        ticks = self.read()
        gaps = {n: max(c.range_min - ticks[n], ticks[n] - c.range_max) for n, c in self.calibration.items()}
        outside = [
            f"{n} (position {ticks[n]}, plage {self.calibration[n].range_min}…{self.calibration[n].range_max})"
            for n, gap in gaps.items() if gap > self.SLACK
        ]
        if outside:
            raise BridgeError(
                "Hors de la plage calibrée : " + ", ".join(outside) + ".\nLe moteur sauterait jusqu'à sa butée. "
                "Pose le bras dans sa position de repos ; si ça persiste, la calibration est à refaire."
            )
        self.free = {n for n, gap in gaps.items() if gap > 0}
        if self.free:
            print("Posé un peu au-delà de la plage calibrée :",
                  ", ".join(f"{n} ({gaps[n] * 360 / 4096:.0f}°)" for n in sorted(self.free)),
                  "-> ce moteur reste libre jusqu'à ce que le bras se lève.")
        for name in MOTORS:
            # again: lost when the motors lose their power
            self._soft(self.bus.write, "Acceleration", name, 254 if name == kin.GRIPPER else 100, num_retry=3)
            if name not in self.free:
                self._power(name, ticks[name])
        return ticks

    def reconnect(self) -> None:
        """After the link dropped (USB unplugged, power cut): open the port again; the six motors must answer."""
        try:
            self.bus.port_handler.closePort()
        except Exception:
            pass
        self.bus.port_handler.is_open = False  # a close that failed must not leave the bus "connected"
        self.bus.connect()
        self.overload_limits = None
        self.last_load_at = -math.inf

    def write(self, ticks: dict[str, int]) -> None:
        """Send the goals. A motor is never asked to go beyond its calibrated range: there it is left free (the
        arm settles on its resting stop by itself), and powered again when its goal comes back inside."""
        for name in MOTORS:
            inside = self._inside(name, ticks[name])
            if name in self.free and inside:
                self._power(name, int(ticks[name]))
                self.free.discard(name)
            elif name not in self.free and not inside:
                self._soft(self.bus.disable_torque, name, num_retry=3)
                self.free.add(name)
        self.bus.sync_write("Goal_Position", {n: t for n, t in ticks.items() if n not in self.free}, normalize=False)

    def hold_measured(self, exclude: tuple[str, ...] = ()) -> dict[str, int]:
        """Cancel prior goals without enabling torque or resetting an excluded motor's protection."""
        ticks = self.read()
        goals = {name: tick for name, tick in ticks.items()
                 if name not in self.free and name not in exclude and self._inside(name, tick)}
        if goals:
            self.bus.sync_write("Goal_Position", goals, normalize=False)
        return ticks

    def problems(self) -> list[str]:
        """Motors reporting an error (overload, voltage...)."""
        status = self.bus.sync_read("Status", normalize=False, num_retry=1)
        return MotorHealth.from_status(status).problems

    def health(self, now: float) -> MotorHealth:
        # A new position instruction can acknowledge a firmware alarm. Check Status before every write;
        # the slower load governor only needs a new sample at 10 Hz.
        sample = MotorHealth.from_status(self.bus.sync_read("Status", normalize=False, num_retry=1))
        if (not sample.problems or sample.voltage_only) and now - self.last_load_at >= 0.1:
            if self.overload_limits is None:
                self.overload_limits = self.bus.sync_read("Overload_Torque", normalize=False, num_retry=1)
            loads = self.bus.sync_read("Present_Load", normalize=False, num_retry=1)
            if not all(name in loads and name in self.overload_limits for name in MOTORS):
                raise ConnectionError("Retour d’effort moteur incomplet.")
            sample.apply_load(loads, self.overload_limits)
            if sample.gripper_load is not None and sample.gripper_load >= ArmLink.GRIP_WATCH:
                sample.gripper_tick = self.read()[kin.GRIPPER]  # is it still moving, or closed on an object?
            self.load_scales = sample.arm_scale, sample.gripper_scale
            self.last_load_at = now
        else:
            sample.arm_scale, sample.gripper_scale = self.load_scales
        return sample

    def release(self) -> None:
        self.bus.disable_torque(num_retry=5)
        self.free = set()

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
    def reconnect(self) -> None: ...
    def prepare(self) -> None: ...
    def release(self) -> None: ...
    def close(self) -> None: ...

    def read(self) -> dict[str, int]:
        return dict(self.ticks)

    def hold(self) -> dict[str, int]:
        return dict(self.ticks)

    def hold_measured(self, exclude: tuple[str, ...] = ()) -> dict[str, int]:
        return self.read()

    def write(self, ticks: dict[str, int]) -> None:
        self.ticks = dict(ticks)

    def problems(self) -> list[str]:
        return []

    def health(self, now: float) -> MotorHealth:
        return MotorHealth(self.problems())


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
    pilot_speed: float | None = None  # calibrated pilot's ceiling, if separately specified
    home_speed: float = math.radians(35)  # rad/s, moves to the start pose
    gripper_time: float = 0.35  # s for a full open/close on legacy senders
    pilot_gripper_time: float = 0.25  # fastest full stroke of the command, not the physical motor
    lead: float = 0.06  # m: the target never runs further than this ahead of the gripper
    smoothing: float = 0.05  # s: low-pass on the hand, removes tracking jitter
    jump: float = 0.15  # m: a hand "teleporting" further than this in one packet is a tracking glitch
    confirm: float = 0.15  # s: absolute mode, how long a hand that jumped must stay there before the arm goes
    reach: float = 0.37  # m: farthest the gripper tip goes from the shoulder axis (0.41 = arm stretched straight)
    timeout: float = 0.3  # s without packet -> the arm holds its pose
    rotation: str = "absolute"  # absolute: thumb–index line (legacy: palm); relative: copy turns from Start
    offset: float = 0.0  # m: the point that drives the gripper tip, along the fingers from the palm centre
    allow_pick: bool = False
    simulated: bool = False


@dataclass
class ResumeBlend:
    position: np.ndarray
    rotation: np.ndarray
    grip: float
    elapsed: float = 0

    def weight(self, dt: float) -> float:
        t = min(1.0, (self.elapsed + dt) / 0.20)
        return t * t * (3 - 2 * t)

    def toward(self, position: np.ndarray, rotation: np.ndarray, grip: float | None, dt: float):
        weight = self.weight(dt)
        self.elapsed += dt
        offset = rotation_vector(self.rotation.T @ rotation)
        return (self.position + weight * (position - self.position),
                self.rotation @ rotation_from_vector(weight * offset),
                None if grip is None else self.grip + weight * (grip - self.grip), weight == 1)


class VisionWrist:
    """Track the undirected thumb–index line with the two available wrist angles."""

    LIMIT = math.radians(88)
    ALIGN_TIME = 1.0

    def __init__(self, tool: np.ndarray, q: np.ndarray, mode: str | None, limits: np.ndarray):
        self.mode = mode
        self.start_flex = float(q[3])
        self.start_pitch, self.start_roll = self._angles(tool, q[0])
        self.pitch, self.roll = self.start_pitch, self.start_roll
        self.elapsed = 0.0
        self.axis: np.ndarray | None = None
        # The real follower may have less roll than the nominal arm, asymmetrically.
        zero = self.start_roll + q[4]
        self.low = max(-self.LIMIT, zero - limits[4, 1])
        self.high = min(self.LIMIT, zero - limits[4, 0])
        self.reset_turn()

    def reset_turn(self):
        self.last_palm = None
        self.turn = None
        self.left_span, self.right_span = self.high, -self.low

    def _roll_target(self, y, across, palm, reverse, dt):
        # The jaw line is periodic every half-turn. Follow its continuous branch instead
        # of switching from one mechanical stop to the other at a fixed absolute angle.
        twist = 0.
        if palm is not None and self.last_palm is not None:
            delta = self.last_palm.T @ palm
            twist = math.atan2(delta[2, 1] - delta[1, 2], delta[1, 1] + delta[2, 2])
            if abs(twist) > math.radians(35):
                twist = 0.
        self.last_palm = palm
        sign = -1 if reverse else 1
        length = math.hypot(y, across)
        if self.turn is None:
            if length < 0.18:
                return self.roll
            measured = math.atan2(-y, across)
            if abs(across) < 0.08 * length:
                measured = math.atan2(-y, abs(across))
            self.turn = sign * math.remainder(measured, math.pi)
        else:
            predicted = self.turn + sign * twist
            measured = sign * math.atan2(-y, across)
            weight = min(1., max(0., (length - 0.15) / 0.2))
            correction = math.remainder(measured - predicted, math.pi)
            step = math.radians(240) * dt
            self.turn = predicted + weight * float(np.clip(correction, -step, step))
        # Leave the centre one-to-one. The last 12° absorb any overtravel,
        # so reversing moves off the stop immediately and then restores absolute roll.
        left = self.turn >= 0
        limit = self.high if left else -self.low
        knee = max(0., limit - math.radians(12))
        if abs(self.turn) <= knee:
            self.left_span, self.right_span = self.high, -self.low
            return self.turn
        span = max(self.left_span if left else self.right_span, abs(self.turn))
        if left:
            self.left_span = span
        else:
            self.right_span = span
        travel = (abs(self.turn) - knee) * (limit - knee) / max(span - knee, 1e-6)
        return math.copysign(knee + travel, self.turn)

    @staticmethod
    def _angles(tool: np.ndarray, pan: float) -> tuple[float, float]:
        local = rot_z(pan) @ tool  # Ry(pitch) @ Rx(roll), including when the tool points down
        return math.atan2(-local[2, 0], local[0, 0]), math.atan2(-local[1, 2], local[1, 1])

    def target(self, hand: np.ndarray, tool: np.ndarray, q: np.ndarray, angle: float | None,
               dt: float, palm=None, reverse=False) -> tuple[np.ndarray, float | None]:
        # In the arm plane the opening is (sin(pitch)*cos(roll), -sin(roll), cos(pitch)*cos(roll)).
        # Measuring that axis directly also works when the fingers point straight up or down.
        pan = q[0]
        axis = hand[:, 2]
        current_pitch, current_roll = self._angles(tool, pan)
        if self.mode in (None, "fingers"):
            # Finger priority and older headsets use the finger line for both axes. Track one end continuously so
            # fingertip swaps and horizontal crossings cannot reverse the approach.
            reference = tool[:, 2] if self.axis is None else self.axis
            dot = reference @ axis
            if (self.axis is None or abs(dot) < 0.6) and abs(axis[2]) > 0.05:
                dot = axis[2]
            if dot < 0:
                axis = -axis
            self.axis = axis
        x, y, z = rot_z(pan) @ axis

        self.elapsed += dt
        t = min(1.0, self.elapsed / self.ALIGN_TIME)
        weight = t * t * (3 - 2 * t)

        def approach(start: float, goal: float, current: float, rate: float) -> float:
            # Ease in from the actual pose, then bound each correction even after a noisy measurement.
            delta = start + weight * (goal - start) - current
            step = math.radians(rate) * dt
            return current + min(step, max(-step, delta))

        # If a forearm or knuckle is hidden, keep that angle. Translation, roll and grip stay live.
        flex = None
        if self.mode == "forearm":
            flex = q[3] if angle is None else approach(self.start_flex, angle, q[3], 90)
            pitch = current_pitch
        elif self.mode == "table":
            pitch = current_pitch if angle is None else approach(self.start_pitch, angle, current_pitch, 60)
        else:
            if math.hypot(x, z) > 0.20 and z >= -0.05:
                self.pitch = min(self.LIMIT, max(-self.LIMIT, math.atan2(x, z)))
            pitch = approach(self.start_pitch, self.pitch, current_pitch, 60)

        # The independent bend leaves one axis for the jaws. Project the thumb–index line
        # onto the plane normal to the tool. A line parallel to the tool has no observable roll.
        across = x * math.sin(pitch) + z * math.cos(pitch)
        if self.mode in (None, "fingers"):
            # Both angles come from the same line. Keep the chosen end while pitch
            # catches up, even if the opening is momentarily behind the tool.
            across = max(0.0, across)
        if self.mode is not None:
            self.roll = self._roll_target(y, across, palm, reverse, dt)
        elif math.hypot(y, across) > 0.15:
            desired = math.remainder(math.atan2(-y, across), math.pi)
            # Hysteresis around a horizontal opening. Both signs describe nearly the same line.
            if abs(desired - self.roll) > math.radians(130):
                desired = math.copysign(self.LIMIT, self.roll)
            self.roll = min(self.LIMIT, max(-self.LIMIT, desired))
        roll = approach(self.start_roll, self.roll, current_roll, 150)
        return kin.rotation_from_euler_zyx(-pan, pitch, roll), flex


class Teleop:
    """Turns the stream of hand poses into joint commands.

    Vision Pro sends a palm centre and a thumb-index frame. The first hand position sets the
    translation reference. The jaws ease toward the absolute finger line from the current tool pose.
    Legacy senders provide the palm frame (x toward fingers, z toward index).
    Position, relative with a clutch: when a hand starts driving (first packet, "Recaler", after a pause...)
    the present hand position and the present gripper position become the reference, and the arm does not
    move. After that the gripper tip reproduces the hand displacement from that reference.
    For legacy hands, "absolute" (default): the gripper frame (x = approach, z = jaw opening) takes the tilt and
    the roll of the palm frame; where the fingers head sideways is left to the base (see _in_arm_plane).
    "relative": the gripper reproduces the hand rotation from the reference instead.
    Packets marked "absolute" (phone_hand.py after its "Zéro") carry the gripper tip target itself, in the arm
    frame: no clutch, no reference; the orientation is then always absolute.
    """

    def __init__(self, settings: Settings, limits: np.ndarray, q: np.ndarray, grip: float):
        self.settings, self.limits = settings, limits
        self.q = np.clip(np.asarray(q, float), limits[:, 0], limits[:, 1])  # commanded arm joints (rad)
        self.grip = float(grip)  # commanded gripper opening, 0..1
        self.ready = np.clip(kin.READY, limits[:, 0], limits[:, 1])
        # Forward excursion from this arm's ready pose to its workspace boundary at the same height.
        ready_tip = kin.forward(self.ready)[0]
        radial = kin.SHOULDER[0] + math.sqrt(max(0, settings.reach**2 - (ready_tip[2] - kin.SHOULDER[1])**2))
        max_x = kin.PAN_AXIS_XY[0] + math.sqrt(max(0, radial**2 - (ready_tip[1] - kin.PAN_AXIS_XY[1])**2))
        self.forward_travel = max(0.0, max_x - ready_tip[0])
        self._control_hand = settings.hand
        self._vision_wrist: VisionWrist | None = None
        self.state = "wait"  # wait | hold | relieving | resuming | follow | home | fault
        self.arm_load_scale = self.gripper_load_scale = 1.0
        self.speed_reason = ""
        self.table_limited = False
        self.downstroke = 0.0
        self.grip_hold: float | None = None  # an object is held: the gripper closes no further than this opening
        self.grip_asked: float | None = None  # opening asked by the hand, before that limit
        self.note = ""
        self.pos_error = 0.0
        self.rot_error = 0.0
        self._ref = None
        self._epoch = None
        self._home_seen = False
        self._home_best, self._home_stall = float("inf"), 0.0
        self._move = None
        self._filtered = None
        self._last_hand = None
        self._candidate = None  # absolute mode: (position, seconds) of a hand that jumped and is not yet believed
        self._gap_count: int | None = None
        self._resume: ResumeBlend | None = None
        self._jump_sample: tuple[np.ndarray, int] | None = None
        self._seen_epoch = None  # epoch of the last packet received
        self._blocked = None  # after a fault: the epoch that must change before the arm follows again
        self._yaw = rot_z(settings.yaw)
        self.pick = BottlePick(settings.allow_pick or settings.simulated, settings.simulated)

    # -- return to the start pose --
    def go_ready(self) -> None:
        """Go back to the start pose without ever taking the gripper under the table.

        The simple way, all joints turning together, is used as soon as the model says it keeps the gripper
        tip above the floor. When it does not (it can sweep the gripper through the table), the tip is first
        brought toward its start position along a straight line, where the floor of teleoperation applies.
        """
        self.pick.abort()
        self.clear_reference()
        self.state, self._move = "home", None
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
        self.pick.abort()
        self.clear_reference()
        self.grip, self._move, self.state = float(grip), None, "wait"
        self.grip_hold = None

    def clear_reference(self) -> None:
        self._ref = self._filtered = self._last_hand = None
        self._vision_wrist = None
        self.downstroke = 0.0
        self.table_limited = False
        self._gap_count = self._resume = self._jump_sample = None
        self._candidate = None

    def recover(self, q: np.ndarray, grip: float) -> None:
        """A motor fault or a lost link is over: restart from where the arm really is, by itself. The hand
        reference is taken again where the hand is now (no jump), and ArmLink brings the speed back up gently:
        nobody has to press "Recaler" or pause and resume."""
        self.resync(q, grip)
        self._blocked = None

    def fault(self, note: str) -> None:
        self.pick.abort("fault")
        self.clear_reference()
        self.state, self.note, self._move = "fault", note, None

    def sync_load_hold(self, measured: tuple[np.ndarray, float], cleared: bool) -> None:
        """Retain the hand reference, but base the next blend on the arm's actual position."""
        self.pick.abort("fault")
        q, self.grip = measured
        self.grip_hold = None
        self.q = np.clip(q, self.limits[:, 0], self.limits[:, 1])
        self._filtered = self._resume = self._jump_sample = None
        self.state, self.note = ("hold" if cleared else "relieving"), ""

    GRIP_RELEASE = 0.05  # the hand must open this much more than the held opening to let the object go

    def hold_grip(self, opening: float) -> None:
        """The jaws are closed on an object at this opening: stop closing there, at once (the goal may already
        be far inside the object, which is what overloads the motor)."""
        self.grip_hold = min(1.0, max(0.0, float(opening)))
        self.grip = max(self.grip, self.grip_hold)

    # -- one control step --
    def step(self, packet: Packet | None, age: float, dt: float) -> tuple[np.ndarray, float]:
        s = self.settings
        if self.state in ("fault", "relieving"):
            return self.q, self.grip
        fresh = packet is not None and age <= s.timeout
        if self.pick.ticket and (not fresh or packet.pick is None or age > 0.15):
            moving = self.pick.moving
            self.pick.abort("timeout" if age > 0.15 else "stopped")
            if moving:
                self.state, self.note = "hold", ""
                return self.q, self.grip
        if fresh:
            self._seen_epoch = packet.epoch
        if fresh and packet.home and not self._home_seen and self.state != "home":
            self.go_ready()
        self._home_seen = bool(fresh and packet.home)

        if self.state == "home":
            if fresh and packet.pick is not None and packet.pick.action == "stop":
                self._move, self.state, self.note = None, "hold", ""
                return self.q, self.grip
            self._step_home(dt)
            return self.q, self.grip

        if fresh and packet.pick is not None:
            self.clear_reference()
            self.state, self.note = "hold", ""
            self.pick.step(self, packet, dt)
            return self.q, self.grip
        if fresh:
            selected = packet.control_hand or s.hand
            if self._control_hand != selected:
                self.clear_reference()
                self._control_hand = selected
        hand = packet.hands.get(self._control_hand) if fresh else None
        if hand is None:
            self._resume = self._jump_sample = None
            if (fresh and packet.tracking_gap_count is not None and self._gap_count is not None
                    and packet.epoch == self._epoch and isinstance(self._ref, tuple)):
                # The headset is still armed and sending heartbeats. Keep the coordinate mapping only.
                self.state, self.note = "hold", ""
            else:
                self.clear_reference()
                self.state = "wait"
                self.note = "pas de données du casque" if not fresh else f"main {self._control_hand} absente ou en pause"
            return self.q, self.grip

        if self._blocked is not None:
            if packet.epoch == self._blocked:
                self.state, self._ref, self._last_hand = "wait", None, None
                self.note = "défaut effacé : fais « Recaler » (ou pause puis reprise) pour repartir"
                return self.q, self.grip
            self._blocked = None

        if packet.absolute:
            return self._step_absolute(packet, hand, dt)

        point = hand.position + s.offset * hand.rotation[:, 0]  # palm centre, moved along the fingers
        position = self._yaw @ point
        rotation = self._yaw @ hand.rotation  # palm frame, seen from the arm
        glitch = self._last_hand is not None and np.linalg.norm(position - self._last_hand) > s.jump
        continuous = packet.tracking_gap_count is not None
        use_wrist = packet.control_hand is not None and s.rotation != "relative"
        if (not isinstance(self._ref, tuple) or packet.epoch != self._epoch or (glitch and not continuous)
                or use_wrist != (self._vision_wrist is not None)):
            # Clutch: take a new reference and do not move on this packet.
            tool_p, tool_r, _, _ = kin.forward(self.q)
            self._ref = (position, rotation, tool_p, tool_r)
            self.downstroke = 0.0
            self.table_limited = False
            self._vision_wrist = VisionWrist(tool_r, self.q, hand.wrist_mode, self.limits) if use_wrist else None
            self._epoch, self._filtered = packet.epoch, None
            self._last_hand, self._gap_count = position, packet.tracking_gap_count
            self._resume = self._jump_sample = None
            self.state, self.note = "follow", "nouvelle référence de la main"
            return self.q, self.grip

        if continuous and glitch:
            # Confirm a large displacement with a second distinct, nearby hand packet. Reprocessing
            # a single outlier while the socket waits must never make that sample count twice.
            if self._jump_sample is None or np.linalg.norm(position - self._jump_sample[0]) > s.jump / 2:
                self._jump_sample = (position, packet.seq)
            if packet.seq == self._jump_sample[1]:
                self.note = "saut de la main : j'attends qu'il se confirme"
                return self.q, self.grip
        self._jump_sample = None
        resume = continuous and (self.state == "hold" or packet.tracking_gap_count != self._gap_count or glitch)
        self._last_hand, self._gap_count = position, packet.tracking_gap_count
        if resume:
            held_p, held_r, _, _ = kin.forward(self.q)
            self._resume = ResumeBlend(held_p, held_r, self.grip)
            if self._vision_wrist is not None:
                self._vision_wrist.reset_turn()
            self._filtered = None
            self.state, self.note = "resuming", ""
            return self.q, self.grip

        ref_p, ref_r, tool_p, tool_r = self._ref
        gain = self.forward_travel / packet.arm_span if packet.arm_span is not None else packet.scale
        goal_p = tool_p + s.scale * gain * (position - ref_p)
        wrist_flex = None
        if s.rotation == "relative":
            goal_r = rotation @ ref_r.T @ tool_r
        elif self._vision_wrist is not None:
            tool = kin.forward(self.q)[1]
            if hand.wrist_mode != self._vision_wrist.mode:
                # A live mode change starts at the current angles, without moving the hand origin.
                self._vision_wrist = VisionWrist(tool, self.q, hand.wrist_mode, self.limits)
            goal_r, wrist_flex = self._vision_wrist.target(rotation, tool, self.q, hand.wrist_angle, dt,
                                                           hand.palm, hand.reverse_roll)
        else:
            goal_r = self._in_arm_plane(rotation)
        grip = hand.grip
        if packet.control_hand:
            # Stretch only the downward stroke between the original neutral and the
            # lowest observed hand. Below-table overtravel must not swallow the return.
            downward = tool_p[2] - goal_p[2]
            available = max(0.0, tool_p[2] - s.min_z)
            self.downstroke = max(self.downstroke, downward)
            if downward > 0 and self.downstroke > available:
                goal_p[2] = tool_p[2] - available * downward / self.downstroke
        if self._resume is not None:
            if wrist_flex is not None:
                wrist_flex = self.q[3] + self._resume.weight(dt) * (wrist_flex - self.q[3])
            goal_p, goal_r, grip, finished = self._resume.toward(self._inside_workspace(goal_p), goal_r, grip, dt)
            if finished:
                self._resume = None
        return self._follow(goal_p, goal_r, grip, packet, dt, wrist_flex)

    def _step_absolute(self, packet: Packet, hand: Hand, dt: float) -> tuple[np.ndarray, float]:
        """The packet gives the tip target itself. A hand that comes back (or jumps) is not a new reference:
        the arm goes to it, at the slower start-pose speed until it has caught up."""
        s = self.settings
        position = hand.position
        if self._ref != "absolute" or packet.epoch != self._epoch:
            self._ref, self._epoch, self._filtered = "absolute", packet.epoch, None
            self._last_hand = self._candidate = None
            self._resume = self._jump_sample = None
        if self._last_hand is not None and np.linalg.norm(position - self._last_hand) > s.jump:
            # Far from where the hand just was: a wild tracking frame, or a hand that really went there. The same
            # pose is sent many times per camera frame, so one packet proves nothing: the arm waits until the hand
            # has stayed there for `confirm` seconds. A wild frame is gone long before.
            if self._candidate is None or np.linalg.norm(position - self._candidate[0]) > s.jump / 2:
                self._candidate = (position, 0.0)
            else:
                self._candidate = (self._candidate[0], self._candidate[1] + dt)
            if self._candidate[1] < s.confirm:
                self.note = "saut de la main : j'attends qu'il se confirme"
                return self.q, self.grip
        self._last_hand, self._candidate = position, None
        return self._follow(position, self._in_arm_plane(hand.rotation), hand.grip, packet, dt)

    def _follow(self, goal_p: np.ndarray, goal_r: np.ndarray, grip: float | None, packet: Packet,
                dt: float, wrist_flex: float | None = None) -> tuple[np.ndarray, float]:
        s = self.settings
        asked_p = goal_p  # before the low-pass: how far the hand really is
        if self._filtered is None:
            self._filtered = (goal_p, goal_r)
        else:
            alpha = 1 - math.exp(-dt / s.smoothing) if s.smoothing > 0 and not packet.headset_filter else 1.0
            old_p, old_r = self._filtered
            self._filtered = (old_p + alpha * (goal_p - old_p), old_r @ rotation_from_vector(alpha * rotation_vector(old_r.T @ goal_r)))
        goal_p, goal_r = self._filtered

        next_grip = self.grip
        if grip is not None:
            self.grip_asked = grip
            if self.grip_hold is not None:
                if grip > self.grip_hold + self.GRIP_RELEASE:
                    self.grip_hold = None  # the hand opens: let go
                else:
                    grip = max(grip, self.grip_hold)  # the jaws are on the object: do not push further
            if packet.gripper_speed is not None:
                rate = packet.gripper_speed / s.pilot_gripper_time
            else:
                rate = (packet.speed if packet.control_hand else 1.0) / s.gripper_time
            step = dt * rate * self.gripper_load_scale
            next_grip += min(step, max(-step, grip - self.grip))

        goal_p = self._inside_workspace(goal_p)
        now_p, now_r, _, _ = kin.forward(self.q)
        check_jaws = packet.control_hand is not None and not packet.absolute
        self.table_limited = False
        if check_jaws:
            # Keep the moving finger and the wrist case off the table as the grip changes.
            floor = max(s.min_z, self.JAW_CLEARANCE - min(kin.jaw_bottom(now_r, self.grip),
                                                         kin.jaw_bottom(goal_r, next_grip)))
            self.table_limited = goal_p[2] <= floor + 0.001
            goal_p[2] = max(floor, goal_p[2])
        target = now_p + clip_norm(goal_p - now_p, s.lead)
        q_goal, self.pos_error, self.rot_error = kin.inverse(self.q, target, goal_r, self.limits, wrist_flex=wrist_flex)
        speed = self.speed_limit(packet) * packet.speed * self.arm_load_scale
        if packet.absolute and np.linalg.norm(self._inside_workspace(asked_p) - now_p) > s.lead:
            speed = min(speed, s.home_speed)
        self._advance(q_goal, speed * dt, next_grip if check_jaws else None)
        if not check_jaws:
            self.grip = next_grip
        self.state = "resuming" if self._resume is not None else "follow"
        self.note = "hors d'atteinte" if self.pos_error > 0.01 else ""
        return self.q, self.grip

    def speed_limit(self, packet: Packet | None) -> float:
        if packet is not None and packet.control_hand and self.settings.pilot_speed is not None:
            return self.settings.pilot_speed
        return self.settings.joint_speed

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

    JAW_CLEARANCE = 0.005  # m above table for the model envelope, in addition to the tip limit

    def _advance(self, q_goal: np.ndarray, max_step: float, next_grip: float | None = None) -> None:
        """Rate-limit along the joint line, checking the tip and optional opening trajectory."""
        delta = q_goal - self.q
        biggest = float(np.abs(delta).max())
        if biggest > max_step:
            delta = delta * (max_step / biggest)
        p0, r0, _, _ = kin.forward(self.q)
        floor = min(p0[2], self.settings.min_z) - 1e-6
        if next_grip is not None:
            min_jaw = min(self.JAW_CLEARANCE, p0[2] + kin.jaw_bottom(r0, self.grip)) - 1e-6
        for _ in range(6):
            p, r, _, _ = kin.forward(self.q + delta)
            if p[2] >= floor:
                if next_grip is None:
                    self.q = self.q + delta
                    return
                if p[2] + kin.jaw_bottom(r, next_grip) >= min_jaw:
                    self.q, self.grip = self.q + delta, next_grip
                    return
                # A finger opening downward must not prevent the arm from lifting.
                if p[2] + kin.jaw_bottom(r, self.grip) >= min_jaw:
                    self.q = self.q + delta
                    self.table_limited = True
                    return
            delta *= 0.5
        if next_grip is not None:
            self.table_limited = True
            if p0[2] + kin.jaw_bottom(r0, next_grip) >= min_jaw:
                self.grip = next_grip

    def _inside_workspace(self, p: np.ndarray) -> np.ndarray:
        s = self.settings
        p = p.copy()
        radial = p[:2] - kin.PAN_AXIS_XY
        r = float(np.linalg.norm(radial))
        direction = radial / r if r > 1e-6 else np.array([1.0, 0.0])
        # Never further from the shoulder than the arm reaches with its elbow still bent. Stretched out straight
        # it has no strength left (the shoulder motor overloads) and cannot follow the hand in every direction.
        out = np.array([r - kin.SHOULDER[0], p[2] - kin.SHOULDER[1]])
        far = float(np.linalg.norm(out))
        if far > s.reach:
            out *= s.reach / far
            r, p[2] = kin.SHOULDER[0] + out[0], kin.SHOULDER[1] + out[1]
        p[2] = max(p[2], s.min_z)
        p[:2] = kin.PAN_AXIS_XY + direction * max(r, s.min_radius)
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
        "     - le premier segment (épaule -> coude) VERTICAL,\n"
        "     - l'avant-bras HORIZONTAL, vers l'avant,\n"
        "     - la pince HORIZONTALE, dans le prolongement de l'avant-bras,\n"
        "     - le tout pointant DROIT DEVANT la base,\n"
        "     - la pince bien « À PLAT », mâchoire mobile en HAUT (elle s'ouvre vers le haut) : c'est le point\n"
        "       qui compte le plus ici, il fixe le zéro de la rotation du poignet.\n"
    )
    input("   Quand le bras est dans cette pose, appuie sur Entrée (sans le lâcher)… ")
    pose = read_average(arm)

    # Direction of each motor: the one of a standard SO-101 (the model follows LeRobot's convention). The three
    # pitch joints are checked against the folded resting pose, which every arm takes the same way.
    sign = {n: 1 for n in kin.ARM_JOINTS}
    print(
        "\n2. Pose maintenant le bras AU REPOS, comme quand il est rangé : premier segment couché vers l'arrière,\n"
        "   avant-bras replié dessus, pince posée devant la base.\n"
    )
    for attempt in range(3):
        input("   Quand le bras est posé au repos, appuie sur Entrée… ")
        rest = read_average(arm)
        found, unclear = signs_from_rest(pose, rest)
        if not unclear:
            sign.update(found)
            break
        print("   Le bras ne semble pas au repos :", ", ".join(unclear), "a trop peu bougé depuis l'équerre.")
        print("   Replie-le bien et recommence (ou vérifie que l'étape 1 était bien l'équerre).")
    else:
        raise BridgeError("Position de repos non reconnue : relance l'alignement.")

    input("\n3. Laisse le bras posé. FERME la pince à fond à la main, puis Entrée… ")
    closed = read_average(arm)[kin.GRIPPER]
    input("4. OUVRE la pince en grand à la main, puis Entrée… ")
    opened = read_average(arm)[kin.GRIPPER]
    if abs(opened - closed) < 200:
        raise BridgeError("La pince a à peine bougé entre « fermée » et « ouverte » : recommence l'alignement.")

    calibration = arm.calibration
    ranges = {n: (c.range_min, c.range_max) for n, c in calibration.items()}
    zero, by_eye = zeros_from_sweep(ranges, pose, rest)
    alignment = Alignment(zero, sign, int(round(closed)), int(round(opened)), ranges, calibration_signature(calibration),
                          notes={"square_ticks": {n: round(pose[n], 1) for n in kin.ARM_JOINTS}})  # kept for reference
    alignment.save(path)
    print("\nAlignement enregistré dans", path)
    if alignment.inverted:
        print("Moteur monté à l'envers d'un SO-101 standard :", ", ".join(alignment.inverted))
        print("  C'est rare : vérifie que l'étape 1 était bien l'équerre et l'étape 2 le bras au repos.")
    print("Zéro de chaque articulation, et course utilisable autour de lui :")
    for i, name in enumerate(kin.ARM_JOINTS):
        lo, hi = np.degrees(alignment.limits[i])
        if name in by_eye or name not in MID_TRAVEL:
            source = "ton équerre"
        else:
            source = f"milieu de sa course (ton équerre en était à {math.degrees(alignment.angle(name, pose[name])):+.0f}°)"
        warn = "   <- peu de marge d'un côté" if min(-lo, hi) < 15 else ""
        print(f"   {name:14s} {lo:+7.1f}° … {hi:+7.1f}°   {source}{warn}")
    if by_eye:
        print("Pour", ", ".join(by_eye), ": la calibration LeRobot n'a pas balayé toute la course, le zéro vient donc de")
        print("  ton équerre, moins précise (plusieurs degrés). Pour mieux faire : refais la calibration en allant bien")
        print("  d'une butée à l'autre, puis cet alignement.")
    height = kin.forward(alignment.from_ticks(rest)[0])[0][2] * 100
    print(f"\nContrôle : au repos, le modèle place le bout de la pince à {height:+.1f} cm de la table.")
    if -1.5 <= height <= 2.5:
        print("  C'est cohérent avec une pince posée sur la table.")
    else:
        print("  Si la pince était bien posée sur la table, ce chiffre devrait être proche de 0 : l'alignement est")
        print("  douteux. Vérifie avec --where avant toute chose.")
    print("\nVérifie ensuite, dans cet ordre :")
    print("   python so101_bridge.py --port", arm.port, "--where    (moteurs libres : la pose lue doit être la vraie)")
    print("   python so101_bridge.py --port", arm.port, "--check    (le bras bouge : pose de départ et sens de rotation)")


# --------------------------------------------------------------------------------------------------------
# --where : read the pose live, motors free
# --------------------------------------------------------------------------------------------------------
def run_where(arm: RealArm, alignment: Alignment) -> None:
    arm.release()
    print(
        "\nLECTURE DE LA POSE (les moteurs sont libres, rien ne bouge tout seul). Ctrl+C pour arrêter.\n"
        "Bouge le bras à la main et compare ce qui s'affiche avec ce que tu vois :\n"
        "   1. bras au repos, pince posée sur la table : la hauteur affichée est entre -1 et +1 cm ;\n"
        "   2. bout de la pince posé sur la table TOUT PRÈS de la base, puis LOIN devant : toujours entre -1 et +1 cm ;\n"
        "   3. tu lèves le bout de la pince de 10 cm (à la règle) : la hauteur affichée monte de 10 cm ;\n"
        "   4. tu baisses l'avant-bras : l'angle du coude augmente. Tu penches le bras vers l'avant : celui de\n"
        "      l'épaule augmente. Tu piques la pince vers le bas : celui du poignet augmente.\n"
        "Les angles sont comptés depuis le milieu de la course de chaque articulation (au repos : épaule vers -100°,\n"
        "coude vers +95°, poignet vers +70°).\n"
        "Si la hauteur lue sur la table s'écarte de plus de 2 cm, ou si un angle part dans le mauvais sens,\n"
        "l'alignement est faux : ne lance pas la téléopération.\n"
        "   - hauteur fausse : refais la calibration LeRobot en allant bien d'une butée à l'autre, puis --align ;\n"
        "   - angle à l'envers : refais --align, le bras bien posé au repos à l'étape 2.\n"
    )
    labels = ("base", "épaule", "coude", "poignet", "rotation")
    try:
        while True:
            q = alignment.from_ticks(arm.read())[0]
            angles = "  ".join(f"{label} {math.degrees(a):+4.0f}°" for label, a in zip(labels, q))
            print(f"\r{describe_pose(q)}  |  {angles}      ", end="", flush=True)
            time.sleep(0.15)
    except KeyboardInterrupt:
        print()
    except (ConnectionError, RuntimeError, OSError) as e:
        raise BridgeError(f"Liaison avec le bras perdue : {str(e).strip().splitlines()[-1]}") from e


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


def report_reach(arm, goal: dict[str, int], names, start: dict[str, int] | None = None) -> None:
    """After a move of --check: say which joints did not get where they were sent, and any motor fault."""
    time.sleep(0.3)
    now = arm.read()
    for n in names:
        gap = math.degrees(abs(now[n] - goal[n]) / TICKS_PER_RAD)
        moved = f", bougé de {math.degrees((now[n] - start[n]) / TICKS_PER_RAD):+.0f}° sur "                 f"{math.degrees((goal[n] - start[n]) / TICKS_PER_RAD):+.0f}° demandés" if start else ""
        if gap > 4:
            print(f"  !! {n} n'a pas atteint sa consigne : écart {gap:.0f}° (position {now[n]}, consigne {goal[n]}{moved})")
        elif start:
            print(f"  Mesuré : {n}{moved}.")
    for problem in arm.problems():
        print("  !! Défaut moteur :", problem)


def confirmed(question: str) -> bool:
    """A yes/no question that wants a real answer. Enter alone is what starts each move: tapping it through
    must not count as "yes, that is what I saw"."""
    while True:
        answer = input(question + " [o/n] ").strip().lower()
        if answer in ("o", "oui", "y", "yes"):
            return True
        if answer in ("n", "non", "no"):
            return False
        print("  Réponds o (oui) ou n (non).")


def check_verdict(alignment: Alignment, path: Path, wrong_pose: bool, wrong: list[str], gripper_swapped: bool) -> bool:
    """What --check concludes from the answers. It fixes in the file what only this check can tell (which way the
    base and the wrist roll turn, which end of the gripper is "closed"), and marks the alignment as checked when
    every answer was yes: teleoperation refuses to start without that."""
    fixed = [n for n in wrong if n in ("shoulder_pan", "wrist_roll")]
    for name in fixed:
        alignment.sign[name] = -alignment.sign[name]
    if gripper_swapped:
        alignment.gripper_closed, alignment.gripper_open = alignment.gripper_open, alignment.gripper_closed
        fixed.append("gripper")
    doubt = [n for n in wrong if n not in fixed]
    print()
    if fixed:
        print("Corrigé dans", path.name, ":", ", ".join(fixed), "(sens inversé).")
    if doubt:
        print(", ".join(doubt), ": parti à l'envers, alors que la position de repos disait le contraire.")
        print("  L'alignement est à refaire :  python so101_bridge.py --port <COM> --align")
    if wrong_pose:
        print("La pose de départ n'est pas la bonne : les zéros du fichier ne correspondent pas à ce bras.")
        print("  Regarde avec --where ce que le programme lit quand le bout de la pince est posé sur la table")
        print("  (0 cm attendu, près de la base comme loin devant). Si ce n'est pas 0, la calibration LeRobot n'a pas")
        print("  balayé toute la course d'une articulation : refais-la en allant bien d'une butée à l'autre, puis --align.")
    alignment.checked = None if (fixed or doubt or wrong_pose) else time.strftime("%Y-%m-%d %H:%M")
    if fixed or alignment.checked:
        alignment.save(path)
    if alignment.checked:
        print("Vérification réussie : la téléopération peut être lancée.")
    elif fixed and not (doubt or wrong_pose):
        print("Relance --check : tout doit maintenant partir dans le bon sens.")
    return alignment.checked is not None


def run_check(arm: RealArm, alignment: Alignment, path: Path, floor: float) -> None:
    q = np.clip(kin.READY, alignment.limits[:, 0], alignment.limits[:, 1])
    reached: list[dict[str, int]] = []
    print("\nVÉRIFICATION. Le bras se lève en pose de départ, puis chaque articulation bouge un peu, lentement, et")
    print("revient. À chaque étape tu dis si c'est bien ce que tu as vu : o (oui) ou n (non). Garde une main près")
    print("de l'interrupteur de l'alimentation. Ctrl+C arrête tout.\n")
    try:
        report, refusal = start_report(alignment, arm.read(), path.name)
        print("Position lue du bras :", report)
        if refusal:
            raise BridgeError(refusal)
        arm.prepare()
        start = arm.hold()
        grip = alignment.from_ticks(start)[1]
        rise = plan_rise(alignment, start, alignment.to_ticks(q, grip), floor)
        input("Si c'est bien là qu'il est, dégage la zone autour du bras, puis Entrée… ")
        glide_path(arm, rise, math.radians(30), "Montée en pose de départ", reached)
        report_reach(arm, rise[-1], MOTORS)
        print("Attendu :", describe_pose(q) + ".")
        print("  (À la règle : la distance depuis le centre de la partie tournante de la base, et la hauteur du bout")
        print("   de la pince au-dessus de la table.)")
        wrong_pose = not confirmed("  La pince est-elle bien là, à 2 cm près ?")
        wrong: list[str] = []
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
            report_reach(arm, alignment.to_ticks(moved, grip), [name], alignment.to_ticks(q, grip))
            if not confirmed("  Est-ce bien ce que tu as vu ?"):
                wrong.append(name)
            glide(arm, alignment.to_ticks(moved, grip), alignment.to_ticks(q, grip), math.radians(20), "  retour")
        input("gripper : Entrée pour fermer la pince, l'ouvrir en grand, puis la remettre comme avant… ")
        now, closed, opened = (alignment.to_ticks(q, g) for g in (grip, 0.0, 1.0))
        glide(arm, now, closed, math.radians(60), "  fermeture")
        print("  Attendu : la pince est FERMÉE.")
        time.sleep(1.0)
        glide(arm, closed, opened, math.radians(60), "  ouverture")
        print("  Attendu : la pince est OUVERTE en grand.")
        time.sleep(1.0)
        swapped = not confirmed("  S'est-elle bien FERMÉE, puis OUVERTE en grand ?")
        glide(arm, opened, now, math.radians(60), "  retour")
        check_verdict(alignment, path, wrong_pose, wrong, swapped)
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
class ArmLink:
    """Apply operator goals, slow down under load or low voltage, and recover from every fault by itself: once
    started, the arm never waits for "Recaler" or a pause to follow the hand again."""

    RETRY = 1.0  # s between two attempts to reopen the port
    GIVE_UP: float | None = None  # s without the arm before stopping; None = keep trying (reminder every 10 s)
    SAG_SPEED = 0.3  # speed fraction while a motor reports its input voltage out of range
    SAG_RECOVERY = 2.0  # s to come back to full speed once the voltage is fine again
    CLEAR_TIME = 0.2       # continuous healthy readback before the automatic retry
    RELIEF_TIMEOUT = 1.0   # escalate if the motor can't settle
    RETRY_INTERVAL = 5.0   # repeated overload during recovery is a latched fault
    # Grasping. Present_Load is the motor drive (P x position error): it is also high while the jaws close freely,
    # so an object is recognised by a high effort AND jaws that no longer move. The goal is then brought back
    # to where the jaws really are, and the squeeze is kept between two fractions of the overload threshold.
    GRIP_WATCH = 0.5     # effort / overload threshold from which the gripper position is read
    GRIP_CONTACT = 0.6   # ... from which motionless jaws mean "closed on an object"
    GRIP_EASE = 0.85     # holding: above this, open a little
    GRIP_TIGHTEN = 0.4   # holding: below this, close a little if the hand still asks for it
    GRIP_STILL = 6       # motor steps (0.5 deg) between two samples: the jaws do not move
    GRIP_SQUEEZE = 0.02  # how far past the measured opening the goal stays when the object is caught

    def __init__(self, arm, alignment: Alignment, teleop: Teleop, say=print):
        self.arm, self.alignment, self.teleop, self.say = arm, alignment, teleop, say
        self.lost_since: float | None = None
        self.last_try = 0.0
        self.relief_since = self.retry_after = self.released_at = -math.inf
        self.clean_since: float | None = None
        self.sag_at = -math.inf  # last time a motor reported its input voltage out of range
        self.reminded = -math.inf
        self._grip_tick: int | None = None  # gripper position at the previous high-effort sample

    def _hold_object(self, health: MotorHealth) -> None:
        """Stop closing the gripper once it holds an object, instead of pushing until the motor overloads."""
        load = health.gripper_load
        if load is None:
            return  # no new effort sample on this tick
        teleop, tick = self.teleop, health.gripper_tick
        previous, self._grip_tick = self._grip_tick, tick
        if teleop.grip_hold is not None:
            if load > self.GRIP_EASE:
                teleop.hold_grip(teleop.grip_hold + 0.015)
            elif (load < self.GRIP_TIGHTEN and teleop.grip_asked is not None
                  and teleop.grip_asked < teleop.grip_hold - 0.01):
                teleop.grip_hold = max(0.0, teleop.grip_hold - 0.01)  # soft or slipping object: follow it
            return
        span = self.alignment.gripper_open - self.alignment.gripper_closed
        if tick is None or previous is None or not span or load < self.GRIP_CONTACT:
            return
        measured = (tick - self.alignment.gripper_closed) / span
        if abs(tick - previous) <= self.GRIP_STILL and teleop.grip < measured - 0.01:
            teleop.hold_grip(measured - self.GRIP_SQUEEZE)
            self.say(f"Pince : objet saisi à {measured * 100:.0f} % d'ouverture, serrage limité.", flush=True)

    def _health_allows_write(self, now: float) -> bool:
        """Check status before the next goal. A transition that changes q invalidates this tick's goal."""
        teleop = self.teleop
        health = self.arm.health(now)
        if teleop.state in ("follow", "resuming"):
            self._hold_object(health)
        if teleop.pick.reason == "fault" and teleop.state == "fault" and health.problems:
            return False
        if teleop.pick.moving and health.problems:
            # Automatic motion requires a new deliberate selection after any motor alarm.
            teleop.pick.abort("fault")
            teleop.fault(" ; ".join(health.problems))
            self.arm.hold_measured(exclude=health.faulted_motors)
            return False
        if health.voltage_only:
            # The supply sags under the effort (5 V supply, long cable): the motors still obey. Slow down, which
            # lowers the current and lets the voltage come back, instead of stopping the arm.
            if now - self.sag_at > self.SAG_RECOVERY:
                self.say("Tension d'alimentation trop basse :", ", ".join(health.problems), "· le bras ralentit.", flush=True)
            self.sag_at = now
            health = MotorHealth([], arm_scale=health.arm_scale, gripper_scale=health.gripper_scale)
        ramp = min(1.0, 0.25 + 0.75 * (now - self.released_at) / 0.5)
        sag = min(1.0, self.SAG_SPEED + (1 - self.SAG_SPEED) * (now - self.sag_at) / self.SAG_RECOVERY)
        teleop.arm_load_scale = min(ramp, sag, health.arm_scale)
        teleop.gripper_load_scale = min(ramp, sag, health.gripper_scale)
        teleop.speed_reason = ("" if teleop.arm_load_scale >= 0.999 else
                               "load" if health.arm_scale <= min(ramp, sag) else
                               "voltage" if sag <= ramp else "recovery")
        relieving = teleop.state == "relieving"
        if teleop.state == "fault":
            if not health.problems and min(health.arm_scale, health.gripper_scale) > 0.25:
                self._restart("Défaut effacé", now)
            return False

        if relieving and not health.problems:
            if min(health.arm_scale, health.gripper_scale) > 0.25:
                if self.clean_since is None:
                    self.clean_since = now
                if now - self.clean_since >= self.CLEAR_TIME:
                    teleop.sync_load_hold(self.alignment.from_ticks(self.arm.read()), cleared=True)
                    teleop.arm_load_scale = teleop.gripper_load_scale = 0.25
                    self.released_at = now
                    self.retry_after = now + self.RETRY_INTERVAL
                    self.say("Effort redescendu : reprise progressive depuis la position mesurée.", flush=True)
                    return False
            else:
                self.clean_since = None
            if now - self.relief_since < self.RELIEF_TIMEOUT:
                return False
            # The overload bit cleared but the effort never settled. Require the ordinary fault recovery.
            teleop.fault(teleop.note)
            self.say("! DÉFAUT MOTEUR :", teleop.note, flush=True)
            return False

        if health.problems:
            self.clean_since = None
            if health.overload_only and relieving and now - self.relief_since < self.RELIEF_TIMEOUT:
                return False
            if health.overload_only and teleop.state in ("follow", "resuming") and now >= self.retry_after:
                ticks = self.arm.hold_measured()  # replace the resisted goal with measured position once
                teleop.sync_load_hold(self.alignment.from_ticks(ticks), cleared=False)
                teleop.note = " ; ".join(health.problems)
                self.relief_since = now
                self.say("Effort moteur :", ", ".join(health.problems), "· consigne ramenée à la position mesurée.", flush=True)
                return False
            teleop.fault(" ; ".join(health.problems))
            if not relieving:
                self.arm.hold_measured(exclude=health.faulted_motors)
            self.say("\n! DÉFAUT MOTEUR :", teleop.note, flush=True)
            return False

        if now < self.retry_after and min(health.arm_scale, health.gripper_scale) < 1:
            self.retry_after = now + self.RETRY_INTERVAL
        return True

    def step(self, q: np.ndarray, grip: float, now: float) -> None:
        teleop = self.teleop
        if self.lost_since is not None:
            self._retry(now)
            return
        try:
            if self._health_allows_write(now):
                pick = teleop.pick
                if pick.ticket and not pick.simulated and now - pick.last_read >= 0.05:
                    pick.feedback(teleop, self.alignment.from_ticks(self.arm.read()), now)
                if pick.hold_requested:
                    pick.hold_requested = False
                    if not pick.simulated:
                        teleop.resync(*self.alignment.from_ticks(self.arm.hold_measured()))
                    return
                # Contact detection can have backed off the grip during this same tick.
                self.arm.write(self.alignment.to_ticks(q, teleop.grip))
        except (ConnectionError, RuntimeError, OSError) as e:
            self.lost_since = self.last_try = now
            teleop.fault(f"liaison avec le bras perdue ({type(e).__name__})")
            self.say("\n! LIAISON AVEC LE BRAS PERDUE :", (str(e).strip().splitlines() or [type(e).__name__])[-1])
            self.say("  Vérifie le câble USB et l'alimentation : nouvel essai chaque seconde, le bras repart tout seul.\n",
                     flush=True)

    def _restart(self, what: str, now: float) -> None:
        try:
            ticks = self.arm.hold()
        except BridgeError as e:  # the arm answers, but lies where the motors cannot hold it
            note = str(e).splitlines()[0]
            if self.teleop.note != note:
                self.say("  " + note)
            self.teleop.fault(note)
            return
        self.teleop.recover(*self.alignment.from_ticks(ticks))
        self.released_at = now  # speed back up from a quarter, over half a second
        self.say(f"{what} : le bras repart tout seul depuis là où il est, doucement.\n", flush=True)

    def _retry(self, now: float) -> None:
        if self.GIVE_UP is None:
            if now - self.reminded >= 10.0 and now - self.lost_since >= 10.0:
                self.reminded = now
                self.say(f"  Toujours pas de bras depuis {now - self.lost_since:.0f} s : vérifie le câble USB et "
                         "l'alimentation 5 V.", flush=True)
        elif now - self.lost_since > self.GIVE_UP:
            raise BridgeError(
                f"La liaison avec le bras n'est pas revenue en {self.GIVE_UP:.0f} s : le programme s'arrête.\n"
                "Vérifie le câble USB et l'alimentation, pose le bras au repos, puis relance."
            )
        if now - self.last_try < self.RETRY:
            return
        self.last_try = now
        try:
            self.arm.reconnect()
            problems = self.arm.problems()
            if problems:
                self.teleop.fault(" ; ".join(problems))
            else:
                self._restart("Liaison rétablie", now)
        except Exception:
            return  # still gone, or gone again: next try in a second
        self.lost_since = None


def open_socket(udp_port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("0.0.0.0", udp_port))
    except OSError as e:
        sock.close()
        raise BridgeError(
            f"Le port réseau {udp_port} est déjà pris : un autre pont tourne sans doute encore dans un autre terminal.\n"
            "Ferme-le (Ctrl+C dans son terminal), ou choisis un autre port avec --udp-port."
        ) from e
    sock.settimeout(0.02)
    return sock


def run_teleop(arm, alignment: Alignment, settings: Settings, udp_port: int, assume_yes: bool, dry: bool,
               file: str = "le fichier d'alignement", video_port: int | None = None) -> None:
    sock = open_socket(udp_port)
    addresses = local_addresses()
    print("\nDans Robot Lab Hands, ouvre « Connect SO-101 » ou « Connection » pour régler l’adresse du pont.")
    print("   adresse du PC :", "  ou  ".join(addresses) if addresses else "(aucune adresse réseau trouvée)")
    print("   port          :", udp_port)
    print("Le casque et le PC doivent être sur le même réseau Wi-Fi.")
    if dry:
        print("Pour tester sans casque, lance python fake_vision.py --pattern circle sur ce PC.")

    if settings.allow_pick or settings.simulated:
        print("Prise semi-automatique disponible · bouteille de 50 cl debout, zone dégagée.")
    teleop = None
    link = None
    reached: list[dict[str, int]] = []  # waypoints passed on the way up, to come back down the same way
    risen = False
    try:
        report, refusal = start_report(alignment, arm.read(), file)
        print("\nPosition lue du bras :", report)
        if refusal:
            raise BridgeError(refusal)
        if alignment.inverted:
            print("Attention : l'alignement dit que", ", ".join(alignment.inverted), "tourne à l'envers d'un SO-101 standard.")
            print("  Si la pose lue ci-dessus est fausse, c'est la cause : vérifie avec --where.")
        arm.prepare()
        rest = arm.hold()  # torque on, nothing moves
        teleop = Teleop(settings, alignment.limits, *alignment.from_ticks(rest))
        rise = plan_rise(alignment, rest, alignment.to_ticks(teleop.ready, teleop.grip), settings.min_z)
        if not assume_yes:
            print("\nLe bras va se lever lentement en pose de départ :", describe_pose(teleop.ready) + ".")
            input("Si la position lue est bien la sienne, dégage la zone, puis Entrée… ")
        glide_path(arm, rise, settings.home_speed, "Montée en pose de départ", reached)
        risen = True
        teleop.resync(teleop.ready, teleop.grip)
        link = ArmLink(arm, alignment, teleop)
        print(f"Prêt. Main choisie sur le Vision Pro, ou {'droite' if settings.hand == 'right' else 'gauche'} pour les anciens émetteurs. Ctrl+C pour arrêter.\n", flush=True)

        packet, packet_time, sender = None, 0.0, None
        received = 0
        last = last_print = last_reply = time.perf_counter()
        hinted = False
        while True:
            try:
                data, source = sock.recvfrom(4096)
                sock.setblocking(False)
                try:
                    while True:
                        new = parse_packet(data)
                        arrival = time.perf_counter()
                        if new is not None:
                            # A late or duplicate UDP sample must not undo a more recent hold or pause.
                            same_pilot = (packet is not None and source == sender and new.control_hand is not None
                                          and packet.control_hand is not None and arrival - packet_time <= settings.timeout)
                            busy = teleop.pick.ticket and source != sender and arrival - packet_time <= settings.timeout
                            if not busy and (not same_pilot or new.seq > packet.seq):
                                if sender is not None and source != sender:
                                    teleop.pick.abort("changed")
                                    teleop.clear_reference()
                                packet, sender, packet_time = new, source, arrival
                                received += 1
                        data, source = sock.recvfrom(4096)
                except BlockingIOError:
                    pass
                finally:
                    sock.settimeout(0.02)
            except (TimeoutError, socket.timeout):
                pass
            except OSError:
                pass  # e.g. "connection reset" raised by Windows after a reply to a closed port

            now = time.perf_counter()
            dt, last = min(now - last, 0.05), now
            q, grip = teleop.step(packet, now - packet_time, dt)
            link.step(q, grip, now)
            q, grip = teleop.q, teleop.grip  # a load hold may have synchronized to the encoders

            picking = packet is not None and packet.pick is not None
            if sender is not None and now - last_reply > (0.10 if picking else 0.25):
                last_reply = now
                state = "hold" if teleop.state == "relieving" else teleop.state
                reply = {"v": PROTOCOL_VERSION, "ok": teleop.state != "fault", "state": state, "msg": teleop.note,
                         "wristControl": settings.rotation != "relative", "gripperSpeedControl": True,
                         "speedReason": teleop.speed_reason, "tableLimited": teleop.table_limited,
                         "palmRollControl": True,
                         "jointSpeedLimit": round(math.degrees(teleop.speed_limit(packet)) * teleop.arm_load_scale, 2),
                         # extra, for phone_hand.py's dashboard (the Vision Pro app ignores unknown keys)
                         "tip": [round(float(v), 4) for v in kin.forward(q)[0]],
                         "joints": [round(math.degrees(float(v)), 1) for v in q],
                         "rot_error": round(math.degrees(teleop.rot_error), 1)}
                if picking:
                    reply["pick"] = teleop.pick.status(teleop)
                if video_port is not None:  # raw RealSense video on this PC: http://<this PC>:<port>/video.mjpg
                    reply["videoPort"] = video_port
                try:
                    sock.sendto(json.dumps(reply).encode(), sender)
                except OSError:
                    pass
            if now - last_print > 1.0:
                tool = kin.forward(q)[0]
                print(
                    f"[{teleop.state:6s}] {received:3d} paquets/s · pince x={tool[0] * 100:5.1f} y={tool[1] * 100:5.1f} "
                    f"z={tool[2] * 100:5.1f} cm · flexion {math.degrees(q[3]):4.0f}° roulis {math.degrees(q[4]):4.0f}° "
                    f"(écart d'orientation {math.degrees(teleop.rot_error):3.0f}°) · ouverture {grip * 100:3.0f} %  "
                    f"{teleop.note}", flush=True,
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
        if link is not None and link.lost_since is not None:
            print("Le bras ne répond plus : il ne peut être ni rangé ni relâché d'ici. Coupe son alimentation s'il force encore.")
            return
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
    if teleop is None or teleop.state in ("fault", "relieving"):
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


# --------------------------------------------------------------------------------------------------------
# Raw RealSense video for the headset (realsense_stream.py, in its own process)
# --------------------------------------------------------------------------------------------------------
VIDEO_PORT = 8091


def wants_video(choice: bool | None, assume_yes: bool) -> bool:
    """--camera / --no-camera, or the question asked at every start (no question with --yes or no keyboard)."""
    if choice is not None:
        return choice
    if assume_yes or not sys.stdin.isatty():
        return False
    return confirmed("Lancer aussi la vidéo brute de la RealSense pour le casque ?")


def video_python() -> str:
    """The Python of so101/.venv-stereo (it has pyrealsense2), or this one."""
    here = Path(__file__).resolve().parent
    for candidate in (here / ".venv-stereo" / "Scripts" / "python.exe", here / ".venv-stereo" / "bin" / "python"):
        if candidate.exists():
            return str(candidate)
    return sys.executable


def start_video(port: int) -> subprocess.Popen | None:
    """realsense_stream.py in the background: the bridge's Python (LeRobot) has no pyrealsense2, and the video
    must not slow down the control loop. Its messages appear in this terminal."""
    script = Path(__file__).resolve().with_name("realsense_stream.py")
    try:
        process = subprocess.Popen([video_python(), str(script), "--port", str(port)], cwd=script.parent)
    except OSError as e:
        print("Vidéo RealSense impossible à lancer :", e)
        return None
    print(f"Vidéo RealSense : démarrage (port {port}, adresse affichée dans un instant).")
    return process


def stop_video(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", help="port série du bras, ex. COM8")
    parser.add_argument("--id", default="follower", help="identifiant de calibration LeRobot (défaut : follower)")
    parser.add_argument("--align", action="store_true", help="enregistrer les zéros des articulations (une fois)")
    parser.add_argument("--where", action="store_true", help="afficher la pose lue en direct, moteurs libres (vérifie l'alignement)")
    parser.add_argument("--check", action="store_true", help="bouger chaque articulation un peu pour vérifier les sens")
    parser.add_argument("--dry-run", action="store_true", help="sans robot : affiche seulement ce qui serait fait")
    parser.add_argument("--hand", choices=["right", "left"], default="right", help="main qui pilote le bras")
    parser.add_argument("--scale", type=float, default=1.0, help="déplacement du robot / déplacement de la main")
    parser.add_argument("--yaw", type=float, default=0.0, help="degrés : tourne les mouvements si tu n'es pas derrière le bras")
    parser.add_argument("--min-z", type=float, default=2.0, help="cm : hauteur minimale de la pince au-dessus de la table")
    parser.add_argument("--rotation", choices=["absolute", "relative"], default="absolute",
                        help="absolute : aligne la pince sur la ligne pouce–index du Vision Pro ; relative : copie les rotations depuis Start")
    parser.add_argument("--offset", type=float, default=0.0,
                        help="cm : point qui pilote la pince, le long des doigts depuis le centre de la paume")
    parser.add_argument("--speed", type=float, help="plafond des articulations en °/s, prioritaire sur le curseur du casque")
    parser.add_argument("--servo-model", choices=list(SERVO_RATES), help="variante Feetech du follower pour le plafond du pilotage à une main")
    parser.add_argument("--udp-port", type=int, default=DEFAULT_UDP_PORT)
    parser.add_argument("--yes", action="store_true", help="ne pas demander de confirmation avant de lever le bras")
    parser.add_argument("--allow-pick", action="store_true",
                        help="autoriser la prise semi-automatique de bouteilles depuis le Vision Pro")
    parser.add_argument("--camera", action=argparse.BooleanOptionalAction, default=None,
                        help="avec (--camera) ou sans (--no-camera) la vidéo brute de la RealSense pour le casque ; "
                             "sans l'une ou l'autre, la question est posée au démarrage")
    parser.add_argument("--camera-port", type=int, default=VIDEO_PORT, help="port HTTP de la vidéo (défaut 8091)")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")

    if args.speed is not None and (not math.isfinite(args.speed) or args.speed <= 0):
        parser.error("--speed doit être un nombre positif et fini")
    rated = SERVO_RATES[args.servo_model] if args.servo_model else min(SERVO_RATES.values())
    pilot_rate = min(rated, args.speed) if args.speed is not None else rated
    print(f"Pilotage Vision Pro à une main : 100 % = consigne de {pilot_rate:g} °/s "
          f"({args.servo_model or 'plafond commun C001/C018'}).")
    settings = Settings(hand=args.hand, scale=args.scale, yaw=math.radians(args.yaw), min_z=args.min_z / 100,
                        joint_speed=math.radians(args.speed or 90), pilot_speed=math.radians(pilot_rate),
                        rotation=args.rotation, offset=args.offset / 100,
                        allow_pick=args.allow_pick, simulated=args.dry_run)
    arm = None
    video = None
    try:
        if args.dry_run:
            alignment = Alignment.nominal()
            arm = DryArm(alignment)
            print("SIMULATION : aucun moteur n'est commandé.")
            camera = wants_video(args.camera, False)
            video = start_video(args.camera_port) if camera else None
            run_teleop(arm, alignment, settings, args.udp_port, True, True,
                       video_port=args.camera_port if video else None)
            return
        if not args.port:
            raise BridgeError("Indique le port du bras, par exemple --port COM8 (ou --dry-run pour essayer sans robot).")
        arm = RealArm(args.port, args.id)
        arm.connect()
        if args.align:
            run_align(arm, alignment_path(args.id))
            return
        alignment = Alignment.load(arm.calibration, alignment_path(args.id))
        if args.where:
            run_where(arm, alignment)
        elif args.check:
            run_check(arm, alignment, alignment_path(args.id), settings.min_z)
        else:
            if not alignment.checked:
                raise BridgeError(
                    "Cet alignement n'a pas encore été vérifié sur le bras. Lance d'abord, dans cet ordre :\n"
                    f"   python so101_bridge.py --port {args.port} --where    (moteurs libres : la pose lue doit être la vraie)\n"
                    f"   python so101_bridge.py --port {args.port} --check    (pose de départ et sens de chaque moteur)\n"
                    "La téléopération se lance dès que --check a réussi."
                )
            camera = wants_video(args.camera, args.yes)
            video = start_video(args.camera_port) if camera else None
            run_teleop(arm, alignment, settings, args.udp_port, args.yes, False, alignment_path(args.id).name,
                       video_port=args.camera_port if video else None)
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
        stop_video(video)
        if arm is not None:
            arm.close()


if __name__ == "__main__":
    main()
