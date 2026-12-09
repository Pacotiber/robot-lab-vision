"""Intel RealSense D4xx as a hand source for phone_hand.py.

The middle (colour) camera feeds MediaPipe; the two side cameras give the stereo depth, aligned on the colour image
by the RealSense SDK, and read under each of the 21 landmarks. phone_hand.py then treats it like the phone: same
frame object, same tracker, plus the depth used at every frame for the height (see solve_translation_depth).

Conventions are the phone's: the image is NOT mirrored, MediaPipe's labels and world landmarks are passed raw.
pyrealsense2 and mediapipe are imported only when the camera starts (python -m pip install pyrealsense2 mediapipe).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
DEFAULT_MODEL = Path(__file__).with_name("hand_landmarker.task")

# (colour w, h, fps), (depth w, h, fps), best first. 848x480 is the depth resolution Intel recommends for the D435;
# over USB 2 it only runs at 10 fps, so the 640x480 pair is used there.
MODES = [((640, 480, 30), (848, 480, 30)), ((640, 480, 30), (640, 480, 30)), ((640, 480, 15), (640, 480, 15))]


class MissingPart(RuntimeError):
    """Something that trying again will not bring: a package, the MediaPipe model file."""


@dataclass
class RawHand:
    label: str  # MediaPipe's handedness, raw (phone_hand.py swaps it, see SWAPPED_LABEL)
    score: float
    uv: np.ndarray  # 21 x 2 pixels of the colour image
    world: np.ndarray  # 21 x 3 metres, camera axes, around the hand centre
    depth: np.ndarray  # 21 metres from the stereo depth, nan where unknown


@dataclass
class RawFrame:
    seq: int
    size: tuple[int, int]
    k: np.ndarray  # 3 x 3 intrinsics of the colour image
    hands: list[RawHand]
    bgr: np.ndarray  # the colour image, for the dashboard video


def sample_depth(depth_m: np.ndarray, uv: np.ndarray, radius: int = 2) -> np.ndarray:
    """Median of the valid depths (> 0) in a (2r+1)^2 window under each pixel; nan when fewer than 3 are valid."""
    h, w = depth_m.shape
    out = np.full(len(uv), np.nan)
    for i, (u, v) in enumerate(uv):
        if not (np.isfinite(u) and np.isfinite(v)):
            continue
        x, y = int(round(u)), int(round(v))
        if not (0 <= x < w and 0 <= y < h):
            continue
        patch = depth_m[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1]
        valid = patch[patch > 0]
        if valid.size >= 3:
            out[i] = float(np.median(valid))
    return out


class RealSenseCamera:
    def __init__(self, model: Path = DEFAULT_MODEL):
        try:
            import pyrealsense2 as rs
        except ImportError:
            raise MissingPart("pyrealsense2 manque : lance phone_hand.py avec so101\\.venv-stereo (voir README)") from None
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError:
            raise MissingPart("mediapipe manque : lance phone_hand.py avec so101\\.venv-stereo (voir README)") from None
        if not Path(model).exists():
            raise MissingPart(f"modèle MediaPipe introuvable ({model}) : curl.exe -L -o hand_landmarker.task {MODEL_URL}")
        devices = rs.context().query_devices()
        if len(devices) == 0:
            raise RuntimeError("aucune RealSense branchée")
        device = devices[0]
        self.name = device.get_info(rs.camera_info.name)
        self.usb = device.get_info(rs.camera_info.usb_type_descriptor) \
            if device.supports(rs.camera_info.usb_type_descriptor) else "?"

        self.rs, self.mp = rs, mp
        self.pipeline = rs.pipeline()
        profile, last_error = None, None
        for (cw, ch, cf), (dw, dh, df) in MODES:
            config = rs.config()
            config.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, cf)
            config.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, df)
            try:
                profile = self.pipeline.start(config)
                self.mode = f"couleur {cw}×{ch}, profondeur {dw}×{dh}, {min(cf, df)} im/s"
                break
            except RuntimeError as e:
                last_error = e
        if profile is None:
            raise RuntimeError(f"aucun mode accepté par la caméra ({last_error})")
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
        self.size = (intr.width, intr.height)
        self.align = rs.align(rs.stream.color)

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.VIDEO,
            num_hands=2, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        try:
            self.landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception:
            self.pipeline.stop()
            raise
        self.seq, self.last_ms = 0, -1

    def read(self, timeout_ms: int = 1000) -> RawFrame | None:
        """Next frame with its hands, or None when the camera sent nothing in time (USB 2 drops frames)."""
        import cv2

        try:
            frames = self.align.process(self.pipeline.wait_for_frames(timeout_ms))
        except RuntimeError:
            return None
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color or not depth:
            return None
        bgr = np.asanyarray(color.get_data()).copy()
        depth_m = np.asanyarray(depth.get_data()).astype(np.float32) * self.depth_scale
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ms = max(int(time.monotonic() * 1000), self.last_ms + 1)  # video mode: strictly increasing timestamps
        self.last_ms = ms
        result = self.landmarker.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms)
        h, w = bgr.shape[:2]
        hands = []
        for marks, world, handedness in zip(result.hand_landmarks, result.hand_world_landmarks, result.handedness):
            uv = np.array([[m.x * w, m.y * h] for m in marks])
            xyz = np.array([[m.x, m.y, m.z] for m in world])
            if uv.shape != (21, 2) or xyz.shape != (21, 3):
                continue
            hands.append(RawHand(handedness[0].category_name, float(handedness[0].score), uv, xyz,
                                 sample_depth(depth_m, uv)))
        self.seq += 1
        return RawFrame(self.seq, (w, h), self.k.copy(), hands, bgr)

    def close(self) -> None:
        for close in (self.landmarker.close, self.pipeline.stop):
            try:
                close()
            except Exception:
                pass
