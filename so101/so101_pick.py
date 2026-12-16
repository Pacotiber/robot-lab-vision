"""One operator-selected, upright 50 cl bottle, expressed in the SO-101 base frame.

The headset never supplies joints or a path. Plan from the checked home pose, then
advance only while its selection is live. All outputs go through ArmLink.
"""
from __future__ import annotations

import math
import secrets
from dataclasses import dataclass

import numpy as np

import so101_kinematics as kin


@dataclass(frozen=True)
class PickRequest:
    action: str
    ticket: str = ""
    center: tuple[float, float, float] | None = None

    @classmethod
    def parse(cls, raw: dict) -> "PickRequest":
        if not isinstance(raw, dict):
            raise ValueError("pick")
        action = raw.get("action")
        if action in ("scan", "stop") and set(raw) == {"action"}:
            return cls(action)
        ticket = raw.get("ticket")
        if not isinstance(ticket, str) or len(ticket) != 24:
            raise ValueError("ticket")
        if action == "release" and set(raw) == {"action", "ticket"}:
            return cls(action, ticket)
        p = raw.get("center")
        if (action != "grasp" or set(raw) != {"action", "ticket", "center"}
                or not isinstance(p, list) or len(p) != 3
                or not all(type(v) in (float, int) and -1 < v < 1 and math.isfinite(v) for v in p)):
            raise ValueError("center")
        return cls(action, ticket, tuple(p))


def in_zone(center: np.ndarray) -> bool:
    """Table contact point in metres. Only the tested forward sector is eligible."""
    u = center[:2] - kin.PAN_AXIS_XY
    return (abs(center[2]) <= 0.015 and 0.29 <= np.linalg.norm(u) <= 0.34
            and abs(math.atan2(u[1], u[0])) <= math.radians(40))


def plan_grasp(start: np.ndarray, center: np.ndarray, limits: np.ndarray, settings):
    """Preflight a side approach. The fixed jaw is offset from the bottle centre."""
    if not in_zone(center):
        raise ValueError("outside")
    delta = center[:2] - kin.PAN_AXIS_XY
    forward = np.r_[delta / np.linalg.norm(delta), 0.]
    left = np.array([-forward[1], forward[0], 0.])
    # Approach the narrow neck below the cap. The moving jaw opens to the right.
    middle = np.r_[center[:2], 0.193]
    staging = middle - 0.065 * forward + 0.024 * left
    straddle = middle + 0.014 * forward + 0.024 * left
    seated = middle + 0.014 * forward + 0.014 * left
    path = []
    q = start.copy()
    for phase, a, b, steps in (("align", staging, staging, 1),
                               ("approach", staging, straddle, 16),
                               ("seat", straddle, seated, 5)):
        for t in np.linspace(0, 1, steps + 1)[1:]:
            p = a + t * (b - a)
            # Follow the base heading, positive roll opens the moving jaw to the right.
            u = p[:2] - kin.PAN_AXIS_XY
            yaw = math.atan2(u[1], u[0])
            r = kin.rotation_from_euler_zyx(yaw, math.radians(8), math.radians(85))
            goal, err, angle = kin.inverse(q, p, r, limits)
            if (not np.isfinite(goal).all() or err > 0.002 or angle > math.radians(4)
                    or np.any(goal < limits[:, 0]) or np.any(goal > limits[:, 1])):
                raise ValueError("unreachable")
            # Sample the path that will actually be executed, including the initial wrist rotation.
            n = max(1, math.ceil(float(np.max(abs(goal - q))) / math.radians(3)))
            for f in np.linspace(0, 1, n + 1)[1:]:
                tip, _, joints, _ = kin.forward(q + f * (goal - q))
                radius = np.linalg.norm(tip[:2] - kin.PAN_AXIS_XY)
                reach = math.hypot(radius - kin.SHOULDER[0], tip[2] - kin.SHOULDER[1])
                clearance = np.linalg.norm(tip[:2] - center[:2])
                if (tip[2] < max(settings.min_z, 0.075) or joints[2:, 2].min() < 0.055
                        or radius < settings.min_radius or reach > settings.reach
                        or (phase == "align" and clearance < 0.052)):
                    raise ValueError("clearance")
            path.append((phase, goal))
            q = goal
    return path


class BottlePick:
    """A ticket is bound to a single selection. Loss of consent burns it permanently."""

    MOVING = ("verify", "opening", "align", "approach", "seat", "closing", "releasing")
    OPEN = 0.44
    CLOSE = 0.16  # leave room for the neck even without contact feedback

    def __init__(self, enabled: bool, simulated: bool = False):
        self.enabled, self.simulated = enabled, simulated
        self.ticket = ""
        self.phase, self.reason = "idle", ""
        self.request: PickRequest | None = None
        self.path = []
        self.last_read = -math.inf
        self.measured = None
        self.elapsed = self.phase_time = 0.
        self.last_seq = None
        self.confirmations = 0
        self.hold_requested = False

    @property
    def moving(self):
        return self.phase in self.MOVING

    def at_home(self, teleop) -> bool:
        return (np.max(abs(teleop.q - kin.READY)) < math.radians(1.5)
                and (self.simulated or (self.measured is not None
                     and np.max(abs(self.measured[0] - kin.READY)) < math.radians(5)
                     and np.linalg.norm(kin.forward(self.measured[0])[0] - kin.forward(kin.READY)[0]) < 0.010)))

    def status(self, teleop) -> dict:
        return dict(enabled=self.enabled, dryRun=self.simulated, home=bool(self.at_home(teleop)),
                    phase=self.phase, reason=self.reason, ticket=self.ticket)

    def abort(self, reason="stopped"):
        if self.ticket:
            self.hold_requested |= self.moving
            self.phase, self.reason = "stopped", reason
        self.request, self.ticket = None, ""
        self.path.clear()
        self.measured = None
        self.last_read = -math.inf

    def _phase(self, name):
        self.phase, self.phase_time = name, 0.

    def feedback(self, pilot, measured, now):
        self.measured, self.last_read = measured, now
        q, grip = measured
        if not self.moving:
            return
        if np.max(abs(pilot.q - q)) > math.radians(12):
            self.abort("lag")
            return
        if self.phase == "closing" and (grip - pilot.grip > 0.035 or pilot.gripper_load_scale < 0.95):
            # Encoder lag or rising effort indicates resistance, not proof the object is held.
            pilot.grip = min(1.0, max(0.0, grip - 0.008))
            self._phase("contact")

    def step(self, pilot, packet, dt):
        cmd = packet.pick
        if not self.enabled or cmd.action == "stop":
            self.abort()
            return
        if cmd.action == "scan":
            if self.phase != "ready":
                self.abort()
                self.ticket = secrets.token_hex(12)
                self.phase, self.reason = "ready", ""
            return
        if not self.ticket or cmd.ticket != self.ticket:
            self.abort("expired")
            return
        if cmd.action == "release" and self.phase in ("closed", "contact"):
            self.request = cmd
            self.elapsed = 0.
            self._phase("releasing")
        if self.phase == "ready":
            if cmd.action != "grasp" or not self.at_home(pilot):
                self.abort("home")
                return
            try:
                self.path = plan_grasp(pilot.q, np.array(cmd.center), pilot.limits, pilot.settings)
            except ValueError as exc:
                self.abort(str(exc))
                return
            self.request = cmd
            self.elapsed = self.confirmations = 0
            self.last_seq = packet.seq
            self._phase("verify")
            return
        if not self.moving:
            return
        if cmd != self.request:
            self.abort("changed")
            return
        self.elapsed += dt
        self.phase_time += dt
        if self.elapsed > 35.:
            self.abort("timeout")
            return
        if self.phase == "verify":
            if packet.seq != self.last_seq:
                self.last_seq = packet.seq
                self.confirmations += 1
                if self.confirmations >= 3 and self.phase_time >= 0.20:
                    self._phase("opening")
            return
        if self.phase in ("opening", "closing", "releasing"):
            closing = self.phase == "closing"
            goal = self.CLOSE if closing else self.OPEN
            speed = min(packet.gripper_speed or packet.speed, 1.)
            limit = (0.32 if closing else 0.75) * dt * speed * pilot.gripper_load_scale
            pilot.grip += float(np.clip(goal - pilot.grip, -limit, limit))
            if abs(pilot.grip - goal) < 1e-6:
                if closing:
                    self._phase("closed")
                elif self.simulated or (self.measured is not None and self.measured[1] >= self.OPEN - 0.05):
                    self._phase("released" if self.phase == "releasing" else self.path[0][0])
            return
        phase, target = self.path[0]
        speed = min(math.radians(32), pilot.speed_limit(packet) * packet.speed) * pilot.arm_load_scale
        if phase == "seat":
            speed = min(speed, math.radians(12))
        pilot._advance(target, speed * dt)
        if np.max(abs(target - pilot.q)) < 1e-5:
            if len(self.path) == 1 and not self.simulated:
                # The actual fingers must arrive before they can close.
                if self.measured is None or np.linalg.norm(kin.forward(self.measured[0])[0] - kin.forward(target)[0]) > 0.010:
                    if self.phase_time > 2.:
                        self.abort("lag")
                    return
            self.path.pop(0)
            self._phase(self.path[0][0] if self.path else "closing")
