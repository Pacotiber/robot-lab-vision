#!/usr/bin/env python
"""
Checks of phone_hand.py without the phone: synthetic HandCam messages (a hand above a phone lying flat, lens up)
go through the whole chain: message, pose, hand size from depth, palm frame, packets, bridge, dashboard.

    python test_phone.py
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import socket
import struct
import tempfile
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import so101_kinematics as kin
from phone_hand import (DEPTH_POINTS, SCALE_FRAMES, App, Handler, PhoneHandTracker, parse_phone, read_video_frames, rot_z,
                        solve_translation)
from realsense_source import sample_depth
from so101_bridge import Settings, Teleop, parse_packet
from stereo_hand import Session, frame_from_tilt_and_roll, tilt_and_roll
from test_so101 import DT, new_teleop, real_alignment
from test_stereo import HAND, PALM_CENTRE, angle

K = (600.0, 600.0, 320.0, 240.0)  # fx, fy, cx, cy for 640 x 480
TRUE_SIZE = 1.12  # the user's hand is 12 % bigger than MediaPipe's average hand


def phone_message(position, rotation, yaw=0.0, hand=HAND, label="Left", depth=True, noise=0.0, seq=1, rng=None,
                  extra_hands=()):
    """What HandCam sends for a hand at `position`/`rotation` (workshop frame) above a phone turned by `yaw`."""
    fx, fy, cx, cy = K
    workshop = np.asarray(position) + (TRUE_SIZE * hand) @ np.asarray(rotation).T
    cam = workshop @ rot_z(yaw)  # workshop -> camera (camera -> workshop is rot_z(yaw))
    uv = np.column_stack([fx * cam[:, 0] / cam[:, 2] + cx, fy * cam[:, 1] / cam[:, 2] + cy])
    if noise and rng is not None:
        uv = uv + rng.normal(0, noise, uv.shape)
    world = (cam - cam.mean(axis=0)) / TRUE_SIZE  # MediaPipe: camera axes, average-hand size
    entry = {"label": label, "score": 0.95, "uv": uv.tolist(), "world": world.tolist(),
             "depth": cam[:, 2].tolist() if depth else [None] * 21}
    msg = {"v": 1, "seq": seq, "t": 0.0, "w": 640, "h": 480, "K": list(K), "camera": "back-dual-wide",
           "accuracy": "relative" if depth else None, "hands": [entry, *extra_hands]}
    return json.dumps(msg).encode()


def above(z=0.35):
    """A hand above the phone: palm centre `z` m above the lens."""
    return np.array([0.0, 0.0, z]) - PALM_CENTRE * TRUE_SIZE


def run(tracker, position, rotation, frames, t0=0.0, **kw):
    sample = None
    for i in range(frames):
        sample = tracker.update(parse_phone(phone_message(position, rotation, seq=i, **kw)), t0 + i * DT)
    return sample


def test_messages_parse_and_garbage_is_ignored():
    frame = parse_phone(phone_message(above(), np.eye(3)))
    assert frame.size == (640, 480) and frame.k[0, 0] == 600 and len(frame.hands) == 1
    assert frame.hands[0].uv.shape == (21, 2) and np.isfinite(frame.hands[0].depth).all()
    assert parse_phone(b"nope") is None and parse_phone(b'{"v": 2}') is None
    msg = json.loads(phone_message(above(), np.eye(3), depth=False))
    assert np.isnan(parse_phone(json.dumps(msg).encode()).hands[0].depth).all()
    msg["hands"][0]["uv"] = msg["hands"][0]["uv"][:20]
    assert parse_phone(json.dumps(msg).encode()).hands == []


def test_translation_puts_the_hand_back_where_it_is():
    rng = np.random.default_rng(3)
    for _ in range(50):
        world = rng.normal(0, 0.04, (21, 3))
        t = np.array([rng.uniform(-0.1, 0.1), rng.uniform(-0.1, 0.1), rng.uniform(0.2, 0.6)])
        cam = world + t
        uv = np.column_stack([600 * cam[:, 0] / cam[:, 2] + 320, 600 * cam[:, 1] / cam[:, 2] + 240])
        found, error = solve_translation(world, uv, np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]]))
        assert np.allclose(found, t, atol=1e-9) and error < 1e-6


def test_hand_size_from_depth_then_exact_pose():
    rotation = kin.rotation_from_euler_zyx(0.3, math.radians(20), math.radians(-15))
    tracker = PhoneHandTracker(smoothing=False)
    sample = run(tracker, above(), rotation, SCALE_FRAMES - 1)
    assert sample is not None and not sample.ready  # still measuring: the arm must not follow yet
    sample = run(tracker, above(), rotation, 2, t0=1.0)
    assert sample.ready and abs(tracker.scale - TRUE_SIZE) < 1e-6
    expected = above() + rotation @ (TRUE_SIZE * PALM_CENTRE)
    assert np.linalg.norm(sample.position - expected) < 1e-6
    assert angle(sample.rotation, rotation) < 0.01


def test_without_depth_motions_are_only_scaled():
    tracker = PhoneHandTracker(smoothing=False)
    run(tracker, above(), np.eye(3), SCALE_FRAMES + 1, depth=False)
    assert tracker.scale == 1.0
    a = run(tracker, above(0.30), np.eye(3), 1, t0=2.0, depth=False)
    b = run(tracker, above(0.30) + [0.05, 0.02, 0.04], np.eye(3), 1, t0=2.1, depth=False)
    assert np.allclose(b.position - a.position, np.array([0.05, 0.02, 0.04]) / TRUE_SIZE, atol=1e-6)
    assert angle(a.rotation, np.eye(3)) < 0.01  # orientation is not affected by the size


def test_forward_calibration_with_the_phone_turned():
    yaw = math.radians(70)  # the phone lies turned: its camera x is not the user's forward
    tracker = PhoneHandTracker(smoothing=False)
    fingers_forward = kin.rotation_from_euler_zyx(0, math.radians(10), 0)
    sample = run(tracker, above(), fingers_forward, SCALE_FRAMES + 1, yaw=yaw)
    assert abs(math.degrees(math.atan2(sample.rotation[1, 0], sample.rotation[0, 0])) + 70) < 0.1
    tracker.set_forward(sample)
    sample = run(tracker, above(), fingers_forward, 2, t0=2.0, yaw=yaw)
    assert angle(sample.rotation, fingers_forward) < 0.01
    moved = run(tracker, above() + [0.04, 0, 0], fingers_forward, 2, t0=3.0, yaw=yaw)
    assert np.allclose(moved.position - sample.position, [0.04, 0, 0], atol=1e-6)


def test_tilt_sign_survives_pixel_noise():
    # A palm almost facing the lens is where full pose solvers flip between two mirror poses.
    rng = np.random.default_rng(5)
    for tilt in (-12, -4, 4, 12):
        rotation = kin.rotation_from_euler_zyx(0, math.radians(tilt), math.radians(90))  # palm down
        tracker = PhoneHandTracker(smoothing=False)
        run(tracker, above(), rotation, SCALE_FRAMES + 1)
        for i in range(100):
            frame = parse_phone(phone_message(above(), rotation, noise=2.0, rng=rng, seq=100 + i))
            sample = tracker.update(frame, 2 + i * DT)
            measured, _ = tilt_and_roll(sample.rotation)
            assert np.sign(measured) == np.sign(tilt) and abs(measured - tilt) < 1, (tilt, measured)


def test_hands_are_named_for_an_unmirrored_camera():
    tracker = PhoneHandTracker()
    assert tracker.side_of("Left") == "right" and tracker.side_of("Right") == "left"
    tracker.swap_hands = True
    assert tracker.side_of("Left") == "left"
    tracker = PhoneHandTracker(smoothing=False)
    assert run(tracker, above(), np.eye(3), 3, label="Right") is None and "pilote" in tracker.reason
    other = json.loads(phone_message(above() + [0, 0.15, 0], np.eye(3), label="Right"))["hands"][0]
    sample = run(tracker, above(), np.eye(3), SCALE_FRAMES + 1, extra_hands=[other])
    assert abs(sample.position[1]) < 1e-6  # the driving hand, not the other one


def test_bad_or_missing_data():
    tracker = PhoneHandTracker(smoothing=False)
    msg = json.loads(phone_message(above(), np.eye(3)))
    msg["hands"][0]["uv"] = (np.array(msg["hands"][0]["uv"]) + np.random.default_rng(1).normal(0, 60, (21, 2))).tolist()
    assert tracker.update(parse_phone(json.dumps(msg).encode()), 0.0) is None and "px" in tracker.reason
    first = run(tracker, above(), np.eye(3), 1, t0=1.0)
    assert tracker.update(None, 1.1) is first and tracker.update(None, 1.3) is None


def test_session_waits_for_the_hand_size():
    tracker, session = PhoneHandTracker(), Session("right")
    sample = run(tracker, above(), np.eye(3), 3)
    assert not sample.ready and parse_packet(session.packet(None if not sample.ready else sample, 0.1)).hands == {}


def test_bridge_follows_the_phone_hand():
    tracker, session = PhoneHandTracker(), Session("right")
    teleop = new_teleop()
    start = kin.forward(teleop.q)[0]
    pose = kin.rotation_from_euler_zyx(0, math.radians(45), 0)  # palm like the gripper at the start pose
    t, seq = 0.0, 0
    for delta in ([0, 0, 0], [0.05, 0, 0], [0.05, -0.03, 0.04]):
        for _ in range(240):
            t, seq = t + DT, seq + 1
            sample = tracker.update(parse_phone(phone_message(above() + delta, pose, seq=seq)), t)
            ready = sample if sample is not None and sample.ready else None
            teleop.step(parse_packet(session.packet(ready, t)), 0.0, DT)
        p = kin.forward(teleop.q)[0]
        assert np.linalg.norm(p - (start + delta)) < 3e-3, (delta, p - start)


def test_video_frames_are_split_correctly():
    a, b = socket.socketpair()
    frames = [b"\xff\xd8" + bytes(range(256)) * k + b"\xff\xd9" for k in (1, 40, 3)]
    for i, jpeg in enumerate(frames):
        a.sendall(struct.pack(">II", len(jpeg), 10 + i) + jpeg)
    a.close()
    got = list(read_video_frames(b))
    assert [s for s, _ in got] == [10, 11, 12] and [j for _, j in got] == frames


def realsense_frame(position, rotation, seq, depth_edit=None, **kw):
    """The same hand, as the RealSense tab hands it over: camera "realsense", depth under every landmark."""
    frame = parse_phone(phone_message(position, rotation, seq=seq, **kw))
    hand = frame.hands[0]
    if depth_edit is not None:
        hand.depth = depth_edit(hand.depth.copy())
    return dataclasses.replace(frame, camera="realsense", accuracy="absolute")


def test_realsense_depth_fixes_the_height():
    # The hand size is forced wrong by 12 %: from the image only, the hand looks 12 % closer.
    tracker = PhoneHandTracker(scale=1.0, smoothing=False)
    sample = None
    for i in range(5):
        sample = tracker.update(realsense_frame(above(0.30), np.eye(3), i), i * DT)
    truth = 0.30
    assert abs(sample.height_image - truth) > 0.025, sample.height_image  # image only: off by ~3 cm
    assert sample.depth_points >= 3 and abs(sample.height - truth) < 0.004, (sample.height, sample.depth_points)
    assert abs(sample.position[2] - truth) < 0.006, sample.position
    # A phone frame with the same data keeps the image-only height (the phone depth only measures the size).
    phone = PhoneHandTracker(scale=1.0, smoothing=False).update(parse_phone(phone_message(above(0.30), np.eye(3))), 0.0)
    assert phone.depth_points == 0 and abs(phone.height - phone.height_image) < 1e-9


def test_realsense_ignores_the_ceiling_behind_the_hand():
    def ceiling_on_edges(d):
        d[[5, 17, 18]] = 1.93  # points read past the hand's edge
        d[0] = float("nan")  # one with no depth at all
        return d
    tracker = PhoneHandTracker(scale=1.0, smoothing=False)
    sample = tracker.update(realsense_frame(above(0.25), np.eye(3), 0, depth_edit=ceiling_on_edges), 0.0)
    assert sample.depth_points == len(DEPTH_POINTS) - 4 and abs(sample.height - 0.25) < 0.004, (sample.height, sample.depth_points)
    # Too few usable depths: back to the image.
    tracker = PhoneHandTracker(scale=1.0, smoothing=False)
    sample = tracker.update(realsense_frame(above(0.25), np.eye(3), 0, depth_edit=lambda d: d * np.nan), 0.0)
    assert sample.depth_points == 0 and abs(sample.height - sample.height_image) < 1e-9


def test_realsense_learns_the_hand_size_then_fuses():
    tracker = PhoneHandTracker(smoothing=False)
    sample = None
    for i in range(SCALE_FRAMES + 3):
        sample = tracker.update(realsense_frame(above(0.32), np.eye(3), i), i * DT)
    assert sample.ready and abs(tracker.scale - TRUE_SIZE) < 0.01 and abs(sample.height - 0.32) < 0.003


def test_depth_is_sampled_under_the_landmarks():
    depth = np.zeros((480, 640), np.float32)
    depth[100:110, 200:210] = 0.4
    depth[300, 300] = 0.5  # a single valid pixel among zeros: not enough
    got = sample_depth(depth, np.array([[204.6, 104.2], [300, 300], [-5, 10], [np.nan, 3]]))
    assert abs(got[0] - 0.4) < 1e-6 and np.isnan(got[1:]).all(), got


def app_args(**changes) -> SimpleNamespace:
    """Arguments of phone_hand.py for a test. "Forward" is kept in a scratch file, never in the user's own."""
    scratch = Path(tempfile.gettempdir()) / f"phone_mount_test_{os.getpid()}.json"
    scratch.unlink(missing_ok=True)
    args = dict(yaw=None, hand="right", swap_hands=False, no_depth=False, no_smoothing=False, hand_scale=None,
                bridge_host="127.0.0.1", bridge_port=9, speed=100.0, source="phone", mount_file=str(scratch))
    return SimpleNamespace(**{**args, **changes})


def active_hand(packet: bytes) -> tuple[dict, dict, np.ndarray]:
    """The message, its driving hand and the rotation it carries."""
    msg = json.loads(packet)
    hand = next(h for h in msg["hands"] if h["active"])
    x, y, z, w = hand["q"]
    return msg, hand, kin.quat_to_matrix((w, x, y, z))


def test_switching_source_is_new_geometry():
    app = App(app_args())
    app.start_camera = lambda: None  # no real camera in the tests
    app.yaws = {"phone": 0.3, "realsense": -1.0}
    app.tracker.yaw = 0.3
    run(app.tracker, above(), np.eye(3), SCALE_FRAMES + 1)
    assert app.tracker.scale is not None
    epoch = app.session.epoch
    with app.lock:
        app.set_source("realsense")
    assert app.source == "realsense" and app.tracker.yaw == -1.0 and app.tracker.scale is None
    assert app.session.epoch == epoch + 1 and app.frame is None
    with app.lock:
        app.set_source("phone")
    assert app.tracker.yaw == 0.3 and app.yaws["realsense"] == -1.0
    app.running = False


def test_camera_comes_back_by_itself():
    import time

    import realsense_source

    closed = []

    class FakeCamera:
        """Missing at the first two tries; then it opens, gives three images and goes silent; then it is back."""
        name, usb, mode = "Fake D435", "3.2", "test"
        made = 0

        def __init__(self, model):
            FakeCamera.made += 1
            self.number, self.images = FakeCamera.made, 0
            if self.number <= 2:
                raise RuntimeError("aucune RealSense branchée")

        def read(self, timeout_ms=1000):
            time.sleep(0.01)
            self.images += 1
            if self.number == 3 and self.images > 3:
                return None
            return realsense_source.RawFrame(self.images, (64, 48), np.eye(3), [], np.zeros((48, 64, 3), np.uint8))

        def close(self):
            closed.append(self.number)

    class NoPackage:
        def __init__(self, model):
            raise realsense_source.MissingPart("mediapipe manque")

    def wait(condition, seconds=5.0):
        deadline = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < deadline, (app.camera_info, FakeCamera.made, closed)
            said.add(app.camera_info)
            time.sleep(0.005)

    saved = realsense_source.RealSenseCamera, App.CAMERA_RETRY, App.CAMERA_SILENT
    realsense_source.RealSenseCamera, App.CAMERA_RETRY, App.CAMERA_SILENT = FakeCamera, 0.05, 0.15
    app, said = App(app_args(source="realsense")), set()
    try:
        with app.lock:
            app.start_camera()
        wait(lambda: FakeCamera.made >= 4 and app.frame is not None and "Fake D435" in app.camera_info)
        assert closed == [3]  # the one that went silent was closed before the next try
        assert any("aucune RealSense branchée" in s and "nouvel essai" in s for s in said), said
        assert any("ne répond plus" in s for s in said), said
        # Leaving the tab ends the thread and closes the camera; coming back starts it again.
        with app.lock:
            app.set_source("phone")
        wait(lambda: app.camera_thread is None)
        assert closed == [3, 4]
        with app.lock:
            app.set_source("realsense")
        wait(lambda: FakeCamera.made >= 5 and app.frame is not None)
        with app.lock:
            app.set_source("phone")
        wait(lambda: app.camera_thread is None)
        # A missing package will not come back: said once, no retry.
        realsense_source.RealSenseCamera = NoPackage
        with app.lock:
            app.set_source("realsense")
        wait(lambda: app.camera_thread is None)
        assert "mediapipe manque" in app.camera_info and "essai" not in app.camera_info
    finally:
        app.running = False
        realsense_source.RealSenseCamera, App.CAMERA_RETRY, App.CAMERA_SILENT = saved


# A hand lying flat above the camera, palm down, as the RealSense reads it: fingers 25 deg down, roll -80 deg.
FLAT = (25.0, -80.0)


def test_zero_makes_the_gripper_follow_the_hand():
    app = App(app_args(no_smoothing=True))
    sample = run(app.tracker, above(0.30), np.eye(3), SCALE_FRAMES + 2)
    flat = dataclasses.replace(sample, position=np.array([0.02, -0.03, 0.45]), rotation=frame_from_tilt_and_roll(*FLAT))
    # No zero yet: the arm waits, and "Pause" does not let it go.
    app.action("pause")
    assert app.session.paused and "Zéro" in app.notice and app.state()["needs_zero"]
    assert not any(h["active"] for h in json.loads(app.session.packet(flat, 0.5))["hands"])
    app.set_zero(flat)
    assert app.session.paused and "Pause" in app.notice  # the zero itself moves nothing
    app.action("pause")
    assert not app.session.paused and not app.state()["needs_zero"]
    tool_p, tool_r, _, _ = kin.forward(kin.READY)
    ready_tilt, ready_roll = tilt_and_roll(tool_r)
    msg, hand, rot = active_hand(app.session.packet(flat, 1.0))
    assert msg["absolute"] is True and np.allclose(hand["p"], tool_p, atol=1e-3)  # the zero = the start pose
    assert np.allclose(tilt_and_roll(rot), (ready_tilt, ready_roll), atol=0.1) and abs(ready_tilt - 45) < 0.5

    def gripper(position, tilt, roll, heading=0.0):
        palm = rot_z(math.radians(heading)) @ frame_from_tilt_and_roll(tilt, roll)
        _, hand, rot = active_hand(app.session.packet(dataclasses.replace(flat, position=np.array(position), rotation=palm), 2.0))
        return np.array(hand["p"]), tilt_and_roll(rot)

    p, angles = gripper([0.02, -0.03, 0.55], *FLAT)  # 10 cm higher
    assert np.allclose(p, tool_p + [0, 0, 0.10], atol=1e-3) and np.allclose(angles, (ready_tilt, ready_roll), atol=0.1)
    p, angles = gripper([0.07, 0.01, 0.40], *FLAT)  # 5 cm forward, 4 cm left, 5 cm lower
    assert np.allclose(p, tool_p + [0.05, 0.04, -0.05], atol=1e-3)
    # fingers 20 deg further down: the gripper tilts 20 deg, and does not roll
    assert np.allclose(gripper(flat.position, FLAT[0] + 20, FLAT[1])[1], (ready_tilt + 20, ready_roll), atol=0.1)
    # the hand rolls 40 deg about its fingers: the gripper rolls 40 deg about its own axis, and does not tilt
    assert np.allclose(gripper(flat.position, FLAT[0], FLAT[1] + 40)[1], (ready_tilt, ready_roll + 40), atol=0.1)
    assert np.allclose(gripper(flat.position, FLAT[0], FLAT[1] - 40)[1], (ready_tilt, ready_roll - 40), atol=0.1)
    # where the fingers head sideways changes nothing
    assert np.allclose(gripper(flat.position, FLAT[0] + 20, FLAT[1] + 40, heading=35)[1],
                       (ready_tilt + 20, ready_roll + 40), atol=0.1)
    # never past the vertical
    assert gripper(flat.position, FLAT[0] + 60, FLAT[1])[1][0] <= Session.MAX_TILT + 0.1
    # the roll goes through +-180 deg without the gripper swinging to the other side
    turns = [gripper(flat.position, FLAT[0], roll)[1][1] - ready_roll for roll in (-120, -160, 170, 150)]
    assert np.allclose(turns, [-40, -80, -110, -110], atol=0.2), turns
    assert np.allclose(gripper(flat.position, *FLAT)[1], (ready_tilt, ready_roll), atol=0.1)
    # the zero is for this run only: nothing about it in the file
    app.save_mount()
    assert "zero" not in app.mount_file.read_text()
    # a hand standing on its fingers is refused: its roll cannot be read
    app.zeros["phone"] = None
    app.apply_zero()
    app.set_zero(dataclasses.replace(flat, rotation=frame_from_tilt_and_roll(70, -80)))
    assert app.session.origin is None and "refusé" in app.notice
    app.set_zero(flat)
    app.action("pause")
    assert not app.session.paused
    app.action("zero_clear")  # without its zero the arm waits again
    assert app.session.origin is None and app.session.paused and "Zéro" in app.notice
    app.mount_file.unlink(missing_ok=True)
    # --relative: the clutch of the headset, no zero asked
    app = App(app_args(relative=True))
    assert not app.session.paused and not app.needs_zero()
    msg = json.loads(app.session.packet(flat, 0.0))
    assert "absolute" not in msg and any(h["active"] for h in msg["hands"])
    app.action("pause")
    assert app.session.paused


def test_start_pose_button_pauses_in_absolute_mode():
    session = Session("right")
    sample = run(PhoneHandTracker(smoothing=False), above(0.30), np.eye(3), SCALE_FRAMES + 2)
    session.go_home(10.0)  # relative mode: as in the app, the arm follows again once the hand is open
    assert not session.paused and json.loads(session.packet(sample, 10.5))["home"] is True
    assert any(h["active"] for h in json.loads(session.packet(sample, 11.5))["hands"])
    session.set_zero([0.2, 0.0, -0.2], (0.0, 0.0))
    session.go_home(20.0)  # absolute mode: the arm would come straight back to the hand, so the session pauses
    assert session.paused and json.loads(session.packet(sample, 20.5))["home"] is True
    assert not any(h["active"] for h in json.loads(session.packet(sample, 25.0))["hands"])
    session.toggle_pause()
    assert any(h["active"] for h in json.loads(session.packet(sample, 26.0))["hands"])


def test_the_real_setup_replayed():
    """The RealSense on the table, turned 83.6 deg from the arm, a hand flat above it, and the arm of 2026-12-08
    with its own zeros and calibrated ranges: zero, moves, turns, a lost hand, "Départ" and a motor fault."""
    yaw = math.radians(83.6)
    alignment = real_alignment()
    teleop = Teleop(Settings(), alignment.limits, kin.READY, 1.0)
    app = App(app_args(no_smoothing=True, source="realsense", yaw=83.6))
    tool_p, tool_r, _, _ = kin.forward(kin.READY)
    ready_tilt, ready_roll = tilt_and_roll(tool_r)
    clock = {"t": 0.0, "seq": 0}
    seen = {"roll": 0.0}
    zero_at = np.array([0.02, -0.03, 0.45])

    def drive(centre, tilt=FLAT[0], roll=FLAT[1], seconds=3.0, visible=True):
        palm = frame_from_tilt_and_roll(tilt, roll)
        position = np.asarray(centre, float) - TRUE_SIZE * palm @ PALM_CENTRE  # the palm centre at `centre`
        sample = None
        for _ in range(int(seconds / DT)):
            clock["t"] += DT
            clock["seq"] += 1
            frame = realsense_frame(position, palm, clock["seq"], yaw=yaw) if visible else None
            sample = app.tracker.update(frame, clock["t"])
            ready = sample if sample is not None and sample.ready else None
            teleop.step(parse_packet(app.session.packet(ready, clock["t"])), 0.0, DT)
            assert (teleop.q >= alignment.limits[:, 0] - 1e-9).all() and (teleop.q <= alignment.limits[:, 1] + 1e-9).all()
            seen["roll"] = max(seen["roll"], abs(math.degrees(teleop.q[4] - kin.READY[4])))
        return sample

    def tip() -> np.ndarray:
        return kin.forward(teleop.q)[0]

    def angles() -> tuple[float, float]:
        return tilt_and_roll(kin.forward(teleop.q)[1])

    # Before the zero the arm does not move, whatever the hand does, and "Pause" does not let it go.
    app.action("pause")
    sample = drive(zero_at, seconds=1.5)
    assert sample.ready and sample.depth_points >= 3 and abs(sample.position[2] - 0.45) < 0.01, sample
    assert np.allclose(tilt_and_roll(sample.rotation), FLAT, atol=1.0)  # the camera's turn is undone by "forward"
    assert np.allclose(teleop.q, kin.READY) and app.session.paused

    app.set_zero(sample)
    app.action("pause")
    drive(zero_at)
    assert np.linalg.norm(tip() - tool_p) < 0.003, tip() - tool_p  # the hand of the zero = the start pose
    assert np.abs(teleop.q - kin.READY).max() < math.radians(2), np.degrees(teleop.q - kin.READY)

    for move in ([0, 0, 0.10], [0.10, 0, 0], [-0.08, 0, 0], [0, 0.10, 0], [0, -0.10, 0], [0.05, 0.05, -0.06]):
        drive(zero_at + move)
        assert np.linalg.norm(tip() - (tool_p + move)) < 0.006, (move, tip() - tool_p)  # 1:1
        assert abs(math.degrees(teleop.q[4] - kin.READY[4])) < 1  # the hand did not roll: neither did the wrist
    drive(zero_at + [0, 0, -0.20])  # the hand goes lower than the table is: the gripper stops just above it
    assert abs(tip()[2] - teleop.settings.min_z) < 0.004 and np.linalg.norm(tip()[:2] - tool_p[:2]) < 0.01, tip()
    drive(zero_at)
    assert seen["roll"] < 15, seen  # even while the base swings round after a hand that jumped 10 cm sideways

    drive(zero_at, tilt=FLAT[0] + 25)  # fingers 25 deg further down
    assert abs(angles()[0] - (ready_tilt + 25)) < 6 and np.linalg.norm(tip() - tool_p) < 0.004, angles()
    drive(zero_at, tilt=FLAT[0] - 30)  # fingers 30 deg up
    assert abs(angles()[0] - (ready_tilt - 30)) < 6 and np.linalg.norm(tip() - tool_p) < 0.004, angles()
    for turn in (40, -40):  # the hand rolls about its fingers
        drive(zero_at, roll=FLAT[1] + turn)
        assert abs(angles()[1] - (ready_roll + turn)) < 4 and abs(angles()[0] - ready_tilt) < 4, (turn, angles())
        # the wrist_roll motor counts the other way round from the roll read on a hand
        assert abs(math.degrees(teleop.q[4] - kin.READY[4]) + turn) < 4 and np.linalg.norm(tip() - tool_p) < 0.004
    drive(zero_at)

    # The hand leaves the image: the arm holds. It comes back 5 cm higher: the arm goes there, the zero did not move.
    held = teleop.q.copy()
    drive(zero_at, seconds=1.0, visible=False)
    assert np.allclose(teleop.q, held) and teleop.state == "wait"
    drive(zero_at + [0, 0, 0.05])
    assert np.linalg.norm(tip() - (tool_p + [0, 0, 0.05])) < 0.005

    # "Départ": the arm goes back to its start pose and stays there (pause), the hand still in view elsewhere.
    app.session.go_home(clock["t"])
    drive(zero_at + [0.06, 0.04, 0.05], seconds=5.0)
    assert app.session.paused and np.abs(teleop.q - kin.READY).max() < math.radians(1)
    app.session.toggle_pause()
    drive(zero_at + [0.06, 0.04, 0.05])
    assert np.linalg.norm(tip() - (tool_p + [0.06, 0.04, 0.05])) < 0.006

    # A motor fault: once cleared, the arm joins the hand again by itself, without "Recaler" or a pause.
    teleop.fault("shoulder_lift : surcharge")
    drive(zero_at, seconds=0.5)
    sagged = teleop.q + np.radians([0, 3.0, -2.0, 0, 0])
    teleop.recover(sagged, teleop.grip)
    drive(zero_at)
    assert "Recaler" not in teleop.note and np.linalg.norm(tip() - tool_p) < 0.004
    app.running = False


def test_dashboard_serves_page_state_and_actions():
    app = App(app_args(yaw=0.0))
    with app.lock:
        app.frame = parse_phone(phone_message(above(), np.eye(3)))
        app.frame_time = __import__("time").monotonic()
        app.sample = run(app.tracker, above(), np.eye(3), SCALE_FRAMES + 1)
    Handler.app = app
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"SO-101" in urllib.request.urlopen(base + "/").read()
        state = json.loads(urllib.request.urlopen(base + "/state").read())
        assert state["sample"]["ready"] and len(state["hands"]) == 1 and state["hands"][0]["side"] == "right"
        assert len(state["sample"]["points"]) == 21
        assert state["paused"] and state["needs_zero"] and not state["absolute"]  # nothing moves before the "Zéro"
        epoch = app.session.epoch
        urllib.request.urlopen(urllib.request.Request(base + "/action/recenter", method="POST"))
        urllib.request.urlopen(urllib.request.Request(base + "/action/pause", method="POST"))
        assert app.session.epoch == epoch + 1 and app.session.paused and "Zéro" in app.notice
        with app.lock:
            app.set_zero(app.sample)
        urllib.request.urlopen(urllib.request.Request(base + "/action/pause", method="POST"))
        after = json.loads(urllib.request.urlopen(base + "/state").read())
        assert not after["paused"] and after["absolute"] and not after["needs_zero"]
        assert np.allclose(after["target"], kin.forward(kin.READY)[0], atol=2e-3) and abs(after["target_tilt"] - 45) < 1
        urllib.request.urlopen(urllib.request.Request(base + "/action/pause", method="POST"))
        assert app.session.paused
        assert state["speed"] == 100 and "speed" not in json.loads(app.session.packet(None, 0.0))
        urllib.request.urlopen(urllib.request.Request(base + "/action/speed/40", method="POST"))
        assert json.loads(urllib.request.urlopen(base + "/state").read())["speed"] == 40
        assert json.loads(app.session.packet(None, 0.0))["speed"] == 0.4
        urllib.request.urlopen(urllib.request.Request(base + "/action/speed/0", method="POST"))
        assert app.session.speed == 0.05  # never 0: the arm must still be able to move
        page = urllib.request.urlopen(base + "/").read()
        assert b"tab_realsense" in page and state["source"] == "phone"
    finally:
        app.running = False
        server.shutdown()


def test_raw_realsense_video_is_served():
    import socket as _socket
    import urllib.error

    import cv2
    from realsense_stream import Frames, serve

    with _socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    frames = Frames(quality=90)
    server = serve(frames, port, "127.0.0.1")
    base = f"http://127.0.0.1:{port}"
    try:
        try:  # no frame yet: a clear answer, not a hang
            urllib.request.urlopen(base + "/color.jpg", timeout=2)
            raise AssertionError("image before the camera")
        except urllib.error.HTTPError as e:
            assert e.code == 503
        color = np.zeros((48, 64, 3), np.uint8)
        color[:, :32] = (0, 0, 255)  # left half red (BGR)
        depth = np.arange(48 * 64, dtype=np.uint16).reshape(48, 64)
        frames.publish(color, depth, now=12.5)
        info = json.loads(urllib.request.urlopen(base + "/info", timeout=2).read())
        assert info["seq"] == 1 and info["time"] == 12.5
        reply = urllib.request.urlopen(base + "/color.jpg", timeout=2)
        assert reply.headers["X-Seq"] == "1" and reply.headers["Content-Type"] == "image/jpeg"
        image = cv2.imdecode(np.frombuffer(reply.read(), np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == color.shape and image[10, 5, 2] > 200 and image[10, 60, 2] < 50
        raw = cv2.imdecode(np.frombuffer(urllib.request.urlopen(base + "/depth.png", timeout=2).read(), np.uint8),
                           cv2.IMREAD_UNCHANGED)
        assert raw.dtype == np.uint16 and np.array_equal(raw, depth)  # depth exactly as measured, in mm
        stream = urllib.request.urlopen(base + "/video.mjpg", timeout=2)
        assert stream.headers["Content-Type"].startswith("multipart/x-mixed-replace")
        frames.publish(color, depth)
        head = b""
        while b"\r\n\r\n" not in head:
            head += stream.read(1)
        assert b"X-Seq: " in head and b"image/jpeg" in head
        length = int(head.split(b"Content-Length: ")[1].split(b"\r\n")[0])
        part = stream.read(length)
        assert cv2.imdecode(np.frombuffer(part, np.uint8), cv2.IMREAD_COLOR).shape == color.shape
        stream.close()
    finally:
        frames.running = False
        server.shutdown()


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("ok   ", name)
        except AssertionError as e:
            failed += 1
            print("ÉCHEC", name, e)
    print(f"\n{len(tests) - failed} / {len(tests)} tests réussis")
    raise SystemExit(1 if failed else 0)
