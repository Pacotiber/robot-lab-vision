#!/usr/bin/env python
"""
Robot Lab -> SO-101 without the headset: a stereo camera and MediaPipe track the hand, and this program sends
exactly the packets of the Vision Pro app to so101_bridge.py, which does not change.

Same algorithms as the app (VisionApp/AppleHandTracking.swift, RobotMath.swift, RobotLabModel.swift):
- palm frame: origin halfway between the wrist and the mean of the 4 knuckles, x toward the fingers
  (wrist -> middle knuckle), z toward the index side (little knuckle -> index knuckle), y = z x x;
- pinch: thumb tip - index tip distance through the same hysteresis filter (closed under 25 mm, open over 35 mm);
- workshop frame: x forward, y left, z up, seen by the user;
- a hand missing for less than 0.2 s keeps its last pose; after "Départ" the hand waits to be opened.
The bridge still does everything else: clutch, relative position, absolute orientation, IK, safety.

Here, each image of the pair goes through MediaPipe Hand Landmarker; the 21 joints are triangulated with the
stereo calibration, which gives metric 3D points (MediaPipe alone only gives depth relative to the wrist).

    python stereo_calibrate.py                once: calibrate the stereo pair with a printed chessboard
    python so101_bridge.py --port COM8        in another terminal (or --dry-run to try without the arm)
    python stereo_hand.py                     this program

Keys in the video window: space = pause / resume, C = "Recaler", H = "Départ", Q or Esc = quit.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROTOCOL_VERSION = 1
DEFAULT_UDP_PORT = 8765
HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "hand_landmarker.task"
DEFAULT_CALIB = HERE / "stereo_calib.npz"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"

# MediaPipe hand landmarks
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 13, 17
PALM = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]

HOLD_TIME = 0.2  # s: a hand missing for less than this keeps its last pose (as in the app)
CLOSE_DISTANCE, OPEN_DISTANCE = 0.025, 0.035  # m, pinch hysteresis (as in the app)


# --------------------------------------------------------------------------------------------------------
# Same algorithms as the Vision Pro app
# --------------------------------------------------------------------------------------------------------
def palm_frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Palm centre and palm frame (columns x, y, z) from the 21 joints, None when the hand is degenerate.

    Same construction as `palmFrame` in AppleHandTracking.swift. Hand held like a handshake (thumb up, fingers
    forward) = identity = the gripper of the SO-101 at rest, jaws opening up.
    """
    wrist, index, middle, ring, little = (np.asarray(points[i], float) for i in PALM)
    forward = middle - wrist
    if np.linalg.norm(forward) <= 0.02:
        return None
    x = forward / np.linalg.norm(forward)
    z = index - little
    z = z - (z @ x) * x
    if np.linalg.norm(z) <= 0.01:
        return None
    z = z / np.linalg.norm(z)
    y = np.cross(z, x)
    origin = (wrist + (index + middle + ring + little) / 4) / 2
    return origin, np.column_stack([x, y, z])


class PinchFilter:
    """Port of `PinchFilter` (RobotMath.swift): smoothed distance, closed under 25 mm, open again over 35 mm."""

    def __init__(self):
        self.distance: float | None = None
        self.last = 0.0
        self.closed = False

    def update(self, raw: float, now: float) -> None:
        if not math.isfinite(raw):
            return
        dt = now - self.last
        if raw <= CLOSE_DISTANCE:
            self.distance, self.closed = raw, True  # a clear contact may be the last sample before occlusion
        elif self.distance is not None and 0 < dt < 0.25:
            self.distance += (raw - self.distance) * (1 - math.exp(-dt / 0.035))
        else:
            self.distance = raw
        self.last = now
        if raw >= OPEN_DISTANCE and self.distance >= OPEN_DISTANCE:
            self.closed = False

    @property
    def grip(self) -> float | None:
        """0 = pinched .. 1 = open, as `opening / 0.04` in the app."""
        if self.distance is None:
            return None
        return float(np.clip((self.distance - CLOSE_DISTANCE) / (0.07 - CLOSE_DISTANCE), 0, 1))


def matrix_to_quat(rot: np.ndarray) -> np.ndarray:
    """3x3 rotation -> (x, y, z, w), the order of the packets."""
    m = np.asarray(rot, float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2 * math.sqrt(trace + 1)
        w, x, y, z = s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2 * math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s
    else:
        s = 2 * math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def tilt_and_roll(rot: np.ndarray) -> tuple[float, float]:
    """Degrees: how far the fingers point below the horizontal, and the roll about them (0 = index side up).

    What the bridge gives to the gripper; shown on the video to check --mount and --tilt.
    """
    x, z = rot[:, 0], rot[:, 2]
    tilt = math.degrees(math.asin(float(np.clip(-x[2], -1, 1))))
    up = np.array([0.0, 0, 1]) - x * x[2]  # the vertical, seen across the fingers
    if np.linalg.norm(up) < 1e-6:
        return tilt, 0.0
    up /= np.linalg.norm(up)
    roll = math.degrees(math.atan2(float(np.cross(up, z) @ x), float(up @ z)))
    return tilt, roll


def frame_from_tilt_and_roll(tilt: float, roll: float) -> np.ndarray:
    """The frame that tilt_and_roll reads as (tilt, roll), degrees, with its fingers heading along x."""
    t, r = math.radians(tilt), math.radians(roll)
    x = np.array([math.cos(t), 0.0, -math.sin(t)])
    up = np.array([math.sin(t), 0.0, math.cos(t)])  # the vertical, seen across the fingers
    z = math.cos(r) * up + math.sin(r) * np.cross(x, up)
    return np.column_stack([x, np.cross(z, x), z])


def wrap_degrees(angle: float) -> float:
    """Same angle in [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def make_packet(seq: int, epoch: int, side: str, position=None, rotation=None, grip: float | None = None,
                closed: bool | None = None, active: bool = True, home: bool = False, scale: float = 1.0,
                speed: float = 1.0, absolute: bool = False) -> bytes:
    """Exactly the JSON written by RealRobotLink.send in VisionApp/RobotLabModel.swift (see parse_packet), plus an
    optional "speed" (fraction of the bridge's joint speed limit) when it is below 1, and "absolute": true when the
    position is the gripper tip target itself, in the arm frame (no clutch in the bridge)."""
    hands = []
    for name in ("left", "right"):
        hand = {"side": name, "active": bool(active and name == side and position is not None)}
        if hand["active"]:
            hand["p"] = [round(float(v), 5) for v in position]
            hand["q"] = [round(float(v), 6) for v in matrix_to_quat(rotation)]
            if grip is not None:
                hand["grip"] = round(float(grip), 3)
                hand["closed"] = bool(closed)
        hands.append(hand)
    msg = {"v": PROTOCOL_VERSION, "seq": seq, "t": round(time.time(), 3), "epoch": epoch, "home": home,
           "scale": scale, "hands": hands}
    if speed < 1.0:
        msg["speed"] = round(float(speed), 3)
    if absolute:
        msg["absolute"] = True
    return json.dumps(msg).encode()


# --------------------------------------------------------------------------------------------------------
# Camera geometry
# --------------------------------------------------------------------------------------------------------
# Camera frame (OpenCV): x right in the image, y down, z out of the lens. Workshop: x forward, y left, z up.
MOUNTS = {
    # camera in front of the user, at hand height, looking back at them
    "face": np.array([[0.0, 0, -1], [1, 0, 0], [0, -1, 0]]),
    # camera above the hands looking down, top of the image toward the user's forward
    "top": np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]]),
}


def mount_rotation(mount: str, tilt_deg: float = 0.0) -> np.ndarray:
    """Rotation camera -> workshop. `tilt_deg` tips the camera about the user's left-right axis: with "face",
    positive = the camera looks down toward the hands; with "top", positive = it looks ahead instead of straight down.
    """
    a = math.radians(-tilt_deg)
    tilt = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    return tilt @ MOUNTS[mount]


class StereoRig:
    """Calibrated stereo pair: triangulates pixel coordinates into metres, in the left camera frame."""

    def __init__(self, k1, d1, k2, d2, r, t, size=None):
        self.k1, self.d1 = np.asarray(k1, float), np.asarray(d1, float).ravel()
        self.k2, self.d2 = np.asarray(k2, float), np.asarray(d2, float).ravel()
        self.r, self.t = np.asarray(r, float), np.asarray(t, float).reshape(3)
        self.size = tuple(int(v) for v in size) if size is not None else None
        self._p1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        self._p2 = np.hstack([self.r, self.t.reshape(3, 1)])
        self._rvec2 = cv2.Rodrigues(self.r)[0]

    @classmethod
    def load(cls, path: Path) -> "StereoRig":
        if not Path(path).exists():
            raise SystemExit(f"Pas de calibration stéréo ({path}). Lance d'abord : python stereo_calibrate.py")
        data = np.load(path)
        return cls(data["K1"], data["D1"], data["K2"], data["D2"], data["R"], data["T"], data["size"])

    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.t))

    def triangulate(self, uv1: np.ndarray, uv2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels in the left and right images -> (N x 3 points in metres, per-point reprojection error in px)."""
        uv1 = np.asarray(uv1, float).reshape(-1, 1, 2)
        uv2 = np.asarray(uv2, float).reshape(-1, 1, 2)
        n1 = cv2.undistortPoints(uv1, self.k1, self.d1).reshape(-1, 2)
        n2 = cv2.undistortPoints(uv2, self.k2, self.d2).reshape(-1, 2)
        h = cv2.triangulatePoints(self._p1, self._p2, n1.T, n2.T)
        points = (h[:3] / h[3]).T
        r1 = cv2.projectPoints(points, np.zeros(3), np.zeros(3), self.k1, self.d1)[0].reshape(-1, 2)
        r2 = cv2.projectPoints(points, self._rvec2, self.t, self.k2, self.d2)[0].reshape(-1, 2)
        error = np.maximum(np.linalg.norm(r1 - uv1.reshape(-1, 2), axis=1), np.linalg.norm(r2 - uv2.reshape(-1, 2), axis=1))
        return points, error


# --------------------------------------------------------------------------------------------------------
# Tracking: detections of both images -> one palm pose
# --------------------------------------------------------------------------------------------------------
@dataclass
class Detection:
    """One hand found by MediaPipe in one image."""
    side: str  # "left" | "right"
    score: float
    uv: np.ndarray  # 21 x 2 pixels, in the original (not mirrored) image
    world: np.ndarray  # 21 x 3 metres around the hand centre (MediaPipe's own metric estimate)


@dataclass
class Sample:
    position: np.ndarray  # palm centre, workshop frame (m)
    rotation: np.ndarray  # palm frame, workshop frame
    grip: float | None
    closed: bool | None
    time: float
    error: float  # median reprojection error (px)


class OneEuro:
    """One Euro filter on a vector (Casiez et al. 2012): little smoothing when moving fast, a lot when still."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = None
        self.last = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1 / (2 * math.pi * cutoff)
        return 1 / (1 + tau / dt)

    def reset(self) -> None:
        self.x = self.dx = None

    def __call__(self, value: np.ndarray, now: float) -> np.ndarray:
        value = np.asarray(value, float)
        dt = now - self.last
        self.last = now
        if self.x is None or dt <= 0:
            self.x, self.dx = value, np.zeros_like(value)
            return value
        dx = (value - self.x) / dt
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        self.x = self.x + self._alpha(cutoff, dt) * (value - self.x)
        return self.x


class StereoHandTracker:
    """Picks the driving hand in both images, triangulates it and builds the same sample as the app."""

    def __init__(self, rig: StereoRig, mount: np.ndarray, hand: str = "right", pinch: str = "model",
                 max_error: float = 12.0, depth: tuple[float, float] = (0.12, 2.5), smoothing: bool = True,
                 orient: str = "stereo"):
        self.rig, self.mount, self.hand, self.pinch, self.orient = rig, mount, hand, pinch, orient
        self.max_error, self.depth = max_error, depth
        self.smoothing = smoothing
        self.position_filter = OneEuro(min_cutoff=1.5, beta=8.0)  # m/s -> Hz
        self.axis_filters = (OneEuro(min_cutoff=1.5, beta=0.6), OneEuro(min_cutoff=1.5, beta=0.6))
        self.pinch_filter = PinchFilter()
        self.last: Sample | None = None
        self.points: np.ndarray | None = None  # last triangulated joints (workshop frame), for display
        self.reason = ""

    def _pick(self, detections: list[Detection]) -> Detection | None:
        mine = [d for d in detections if self.hand == "any" or d.side == self.hand]
        return max(mine, key=lambda d: d.score, default=None)

    def update(self, left: list[Detection], right: list[Detection], now: float) -> Sample | None:
        a, b = self._pick(left), self._pick(right)
        fresh = self._measure(a, b, now)
        if fresh is not None:
            self.last = fresh
        if self.last is not None and now - self.last.time < HOLD_TIME:
            return self.last
        if self.last is not None:  # lost for good: the next sighting starts the filters again
            self.last = None
            self.position_filter.reset()
            for f in self.axis_filters:
                f.reset()
        return None

    def _measure(self, a: Detection | None, b: Detection | None, now: float) -> Sample | None:
        if a is None or b is None:
            self.reason = "main absente de l'image " + ("gauche" if a is None else "droite")
            return None
        points, errors = self.rig.triangulate(a.uv, b.uv)
        error = float(np.median(errors))
        if not error <= self.max_error:
            self.reason = f"les deux images ne voient pas la même main ({error:.0f} px)"
            return None
        if not (self.depth[0] <= np.median(points[:, 2]) <= self.depth[1]):
            self.reason = f"main hors de portée ({np.median(points[:, 2]):.2f} m)"
            return None
        points = points @ self.mount.T  # left camera frame -> workshop frame
        frame = palm_frame(points)
        if frame is None:
            self.reason = "paume mal vue"
            return None
        self.points = points
        origin, rot = frame
        if self.orient == "model":
            rot = self._model_orientation(a, b, rot)
        if self.pinch == "stereo":
            distance = float(np.linalg.norm(points[THUMB_TIP] - points[INDEX_TIP]))
        else:  # MediaPipe's own metric hand: less sensitive to the stereo depth noise at the fingertips
            distance = float(np.mean([np.linalg.norm(d.world[THUMB_TIP] - d.world[INDEX_TIP]) for d in (a, b)]))
        self.pinch_filter.update(distance, now)
        if self.smoothing:
            origin = self.position_filter(origin, now)
            x = self.axis_filters[0](rot[:, 0], now)
            z = self.axis_filters[1](rot[:, 2], now)
            x = x / np.linalg.norm(x)
            z = z - (z @ x) * x
            z = z / np.linalg.norm(z)
            rot = np.column_stack([x, np.cross(z, x), z])
        self.reason = ""
        return Sample(origin, rot, self.pinch_filter.grip, self.pinch_filter.closed, now, error)


    def _model_orientation(self, a: Detection, b: Detection, fallback: np.ndarray) -> np.ndarray:
        """Palm frame from MediaPipe's own metric hand in each view (axes of that camera), averaged.

        Free of the stereo depth noise, which is large across the 6 cm between the index and little knuckles;
        its accuracy is that of MediaPipe's hand model instead.
        """
        frames = [palm_frame(a.world), palm_frame(b.world @ self.rig.r)]  # right camera axes -> left camera axes
        frames = [f[1] for f in frames if f is not None]
        if not frames:
            return fallback
        x = sum(f[:, 0] for f in frames)
        z = sum(f[:, 2] for f in frames)
        x = x / np.linalg.norm(x)
        z = z - (z @ x) * x
        if np.linalg.norm(z) < 1e-6:
            return fallback
        z = z / np.linalg.norm(z)
        return self.mount @ np.column_stack([x, np.cross(z, x), z])


class Session:
    """The buttons of the app: pause, "Recaler" (new reference), "Départ" (start pose), and the packet numbering."""

    def __init__(self, side: str = "right", scale: float = 1.0):
        self.side, self.scale = side, scale
        self.speed = 1.0  # fraction of the bridge's joint speed limit
        # Set by a "Zéro" (absolute mode): hand position + origin = gripper tip target, in the arm frame.
        # `angles` = tilt and roll of the palm at the zero (degrees): from there the gripper tilts and rolls as
        # much as the hand does, starting from `ready`, the tilt and roll of the gripper in the start pose.
        self.origin: np.ndarray | None = None
        self.angles: tuple[float, float] | None = None
        self.ready = (45.0, 0.0)
        self._roll: float | None = None  # palm roll, followed without the jump at +-180 degrees
        self.epoch, self.seq = 1, 0
        self.paused = False
        self.home_until = 0.0
        self.awaiting_open = False

    def set_zero(self, origin=None, angles=None) -> None:
        """Absolute mode on, or off without arguments."""
        self.origin = None if origin is None else np.asarray(origin, float)
        self.angles = None if angles is None else (float(angles[0]), float(angles[1]))
        self._roll = None

    def toggle_pause(self) -> None:
        self.paused, self.epoch = not self.paused, self.epoch + 1

    def recenter(self) -> None:
        self.epoch += 1

    def go_home(self, now: float) -> None:
        # as returnToStart(): new reference, and the pinch used to ask for it must not grab anything
        self.home_until, self.epoch, self.awaiting_open = now + 1.0, self.epoch + 1, True
        if self.origin is not None:
            self.paused = True  # absolute mode: without a pause the arm would come straight back to the hand

    MAX_TILT = 88.0  # degrees: the gripper is never asked past the vertical
    MAX_TURN = 110.0  # degrees of roll from the zero: further, "which way round" would no longer be clear

    def gripper_rotation(self, palm: np.ndarray) -> np.ndarray:
        """Absolute mode: the gripper orientation for this palm.

        Tilt and roll are each copied 1:1 from the zero: tilting the hand tilts the gripper, rolling it about its
        fingers rolls the gripper about its own axis, whatever the tilt of either. Where the fingers head
        sideways is left out: the arm cannot follow it, the bridge leaves it to the base."""
        tilt, roll = tilt_and_roll(palm)
        zero_tilt, zero_roll = self.angles
        if self._roll is None:
            self._roll = zero_roll + wrap_degrees(roll - zero_roll)  # the turn nearest to the zero
        elif abs(tilt) < 70:  # fingers near the vertical: their roll cannot be read, keep the last one
            self._roll += wrap_degrees(roll - self._roll)
        turn = min(self.MAX_TURN, max(-self.MAX_TURN, self._roll - zero_roll))
        tilt = min(self.MAX_TILT, max(-self.MAX_TILT, self.ready[0] + tilt - zero_tilt))
        return frame_from_tilt_and_roll(tilt, self.ready[1] + turn)

    def packet(self, sample: Sample | None, now: float) -> bytes:
        home = now < self.home_until
        if self.awaiting_open and sample is not None and sample.closed is False:
            self.awaiting_open = False
        active = sample is not None and not self.paused and not home and not self.awaiting_open
        self.seq += 1
        if not active:
            self._roll = None
            return make_packet(self.seq, self.epoch, self.side, active=False, home=home, scale=self.scale,
                               speed=self.speed)
        position, rotation = sample.position, sample.rotation
        if self.origin is not None:
            position = position + self.origin
            if self.angles is not None:
                rotation = self.gripper_rotation(rotation)
        return make_packet(self.seq, self.epoch, self.side, position, rotation, sample.grip,
                           sample.closed, home=home, scale=self.scale, speed=self.speed,
                           absolute=self.origin is not None)

    def status(self) -> str:
        if self.paused:
            return "PAUSE"
        if self.awaiting_open:
            return "ouvre la main pour reprendre"
        return ""


# --------------------------------------------------------------------------------------------------------
# Hardware: camera and MediaPipe (not used by the tests)
# --------------------------------------------------------------------------------------------------------
class StereoSource:
    """A stereo pair: one device giving both images side by side, or two devices."""

    APIS = {"auto": cv2.CAP_ANY, "dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}

    def __init__(self, left: int, right: int | None, width: int, height: int, fps: int, api: str = "auto",
                 swap: bool = False):
        self.split = right is None
        self.swap = swap
        self.caps = [self._open(left, width, height, fps, api)]
        if not self.split:
            self.caps.append(self._open(right, width, height, fps, api))

    def _open(self, index: int, width: int, height: int, fps: int, api: str) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(index, self.APIS[api])
        if not cap.isOpened():
            raise SystemExit(f"Caméra {index} introuvable. Essaie un autre numéro (--left) ou --api dshow.")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # needed for wide stereo frames over USB
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always the newest frame: less lag
        return cap

    def read(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self.split:
            ok, frame = self.caps[0].read()
            if not ok:
                return None
            half = frame.shape[1] // 2
            pair = frame[:, :half], frame[:, half:]
        else:
            grabbed = [cap.grab() for cap in self.caps]  # grab both first: the two images are closer in time
            if not all(grabbed):
                return None
            pair = tuple(cap.retrieve()[1] for cap in self.caps)
            if any(img is None for img in pair):
                return None
        return (pair[1], pair[0]) if self.swap else pair

    def close(self) -> None:
        for cap in self.caps:
            cap.release()


class HandDetector:
    """MediaPipe Hand Landmarker on one camera (video mode: it tracks the hand from frame to frame)."""

    def __init__(self, model: Path, mirror: bool, swap_hands: bool = False):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError:
            raise SystemExit("MediaPipe manque : pip install mediapipe (Python 3.9 à 3.12).") from None
        if not Path(model).exists():
            raise SystemExit(f"Modèle MediaPipe introuvable : {model}\nTélécharge-le une fois :\n"
                             f'  curl -L -o "{model}" {MODEL_URL}')
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.VIDEO,
            num_hands=2, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.mp, self.mirror, self.swap_hands = mp, mirror, swap_hands
        self.last_ms = -1

    def detect(self, bgr: np.ndarray, now: float) -> list[Detection]:
        # MediaPipe names the hands as if the image were a selfie (mirrored): mirror it when that is not the case.
        image = cv2.flip(bgr, 1) if self.mirror else bgr
        rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ms = max(int(now * 1000), self.last_ms + 1)  # video mode wants strictly increasing timestamps
        self.last_ms = ms
        result = self.landmarker.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms)
        h, w = bgr.shape[:2]
        found = []
        for marks, world, handedness in zip(result.hand_landmarks, result.hand_world_landmarks, result.handedness):
            uv = np.array([[m.x * w, m.y * h] for m in marks])
            xyz = np.array([[m.x, m.y, m.z] for m in world])
            if self.mirror:  # back to the original image
                uv[:, 0] = w - uv[:, 0]
                xyz[:, 0] = -xyz[:, 0]
            side = handedness[0].category_name.lower()
            if self.swap_hands:
                side = "left" if side == "right" else "right"
            found.append(Detection(side, float(handedness[0].score), uv, xyz))
        return found

    def close(self) -> None:
        self.landmarker.close()


def draw(image: np.ndarray, detections: list[Detection], chosen: str, lines: list[str]) -> np.ndarray:
    out = image.copy()
    for d in detections:
        color = (0, 220, 0) if chosen in ("any", d.side) else (160, 160, 160)
        for i, j in BONES:
            cv2.line(out, tuple(int(v) for v in d.uv[i]), tuple(int(v) for v in d.uv[j]), color, 2)
        for k in (THUMB_TIP, INDEX_TIP):
            cv2.circle(out, tuple(int(v) for v in d.uv[k]), 5, (0, 140, 255), -1)
        cv2.putText(out, d.side, tuple(int(v) for v in d.uv[WRIST] + (0, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    for i, text in enumerate(lines):
        cv2.putText(out, text, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(out, text, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="PC qui fait tourner so101_bridge.py")
    parser.add_argument("--port", type=int, default=DEFAULT_UDP_PORT)
    parser.add_argument("--left", type=int, default=0, help="numéro de la caméra (gauche, ou caméra stéréo unique)")
    parser.add_argument("--right", type=int, default=None, help="numéro de la caméra droite, si ce sont deux caméras")
    parser.add_argument("--width", type=int, default=2560, help="largeur demandée (image complète côte à côte)")
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--api", choices=list(StereoSource.APIS), default="auto")
    parser.add_argument("--swap-views", action="store_true", help="les images gauche et droite sont inversées")
    parser.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--mount", choices=list(MOUNTS), default="face",
                        help="face : caméra devant toi qui te regarde ; top : caméra au-dessus des mains")
    parser.add_argument("--tilt", type=float, default=0.0, help="degrés d'inclinaison de la caméra (voir README)")
    parser.add_argument("--hand", choices=["right", "left", "any"], default="right", help="main qui pilote")
    parser.add_argument("--swap-hands", action="store_true", help="MediaPipe confond gauche et droite")
    parser.add_argument("--pinch", choices=["model", "stereo"], default="model",
                        help="distance pouce-index : model = main métrique de MediaPipe, stereo = points triangulés")
    parser.add_argument("--orient", choices=["stereo", "model"], default="stereo",
                        help="orientation de la paume : stereo = points triangulés, model = main 3D de MediaPipe")
    parser.add_argument("--max-error", type=float, default=12.0, help="px : au-delà, les deux vues ne concordent pas")
    parser.add_argument("--no-smoothing", action="store_true", help="sans filtre One Euro (le pont filtre encore)")
    parser.add_argument("--scale", type=float, default=1.0, help="équivalent du curseur Amplitude de l'app")
    args = parser.parse_args()

    rig = StereoRig.load(args.calib)
    source = StereoSource(args.left, args.right, args.width, args.height, args.fps, args.api, args.swap_views)
    first = source.read()
    if first is None:
        raise SystemExit("La caméra ne donne pas d'image.")
    size = first[0].shape[1::-1]
    if rig.size is not None and tuple(size) != rig.size:
        raise SystemExit(f"La caméra donne des images de {size[0]} x {size[1]}, la calibration a été faite en "
                         f"{rig.size[0]} x {rig.size[1]} : même --width / --height qu'à la calibration, ou recalibre.")
    # A camera image shows the true hand, a selfie shows its mirror image: MediaPipe names the hands for selfies.
    detectors = [HandDetector(args.model, True, args.swap_hands) for _ in range(2)]
    tracker = StereoHandTracker(rig, mount_rotation(args.mount, args.tilt), args.hand, args.pinch, args.max_error,
                                smoothing=not args.no_smoothing, orient=args.orient)
    side = "right" if args.hand == "any" else args.hand
    session = Session(side, args.scale)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)
    target = (args.host, args.port)
    pool = ThreadPoolExecutor(max_workers=2)
    reply, frames, fps, fps_time, failures = "", 0, 0.0, time.monotonic(), 0
    print(f"Base stéréo {rig.baseline * 100:.1f} cm · envoi vers {args.host}:{args.port} (main {side} pour le pont)")
    print("Fenêtre vidéo : espace = pause, C = recaler, H = départ, Q = quitter.")
    try:
        while True:
            pair = source.read()
            if pair is None:
                failures += 1
                if failures > 60:
                    raise SystemExit("La caméra ne donne plus d'images.")
                continue
            failures = 0
            now = time.monotonic()
            left, right = pool.map(lambda job: job[0].detect(job[1], now), zip(detectors, pair))
            sample = tracker.update(left, right, now)
            sock.sendto(session.packet(sample, now), target)
            try:
                while True:
                    msg = json.loads(sock.recv(2048))
                    reply = f"bras : {msg.get('state', '?')} {msg.get('msg', '')}".strip()
            except (BlockingIOError, ConnectionResetError, ValueError, OSError):
                pass
            frames += 1
            if now - fps_time >= 1.0:
                fps, frames, fps_time = frames / (now - fps_time), 0, now
            lines = [f"{fps:.0f} im/s  {session.status() or ('suivi' if sample else tracker.reason)}", reply or "bras : pas de réponse du pont"]
            if sample is not None:
                tilt, roll = tilt_and_roll(sample.rotation)
                lines.append(f"doigts {tilt:+.0f} deg vers le bas, roulis {roll:+.0f} deg  "
                             f"pince {sample.grip if sample.grip is not None else '-'}{' fermee' if sample.closed else ''}")
                lines.append(f"paume {np.round(sample.position, 3)} m  erreur {sample.error:.1f} px")
            view = draw(pair[0], left, args.hand, lines)
            scale = 960 / view.shape[1]
            cv2.imshow("SO-101 stéréo", cv2.resize(view, None, fx=scale, fy=scale) if scale < 1 else view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                session.toggle_pause()
            elif key == ord("c"):
                session.recenter()
            elif key == ord("h"):
                session.go_home(now)
    except KeyboardInterrupt:
        pass
    finally:
        # Tell the bridge the hand is gone: the arm holds its pose at once instead of after the timeout.
        session.paused = True
        try:
            sock.sendto(session.packet(None, time.monotonic()), target)
        except OSError:
            pass
        pool.shutdown()
        source.close()
        for d in detectors:
            d.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
