#!/usr/bin/env python
"""
Checks of phone_hand.py without the phone: synthetic HandCam messages (a hand above a phone lying flat, lens up)
go through the whole chain: message, pose, hand size from depth, palm frame, packets, bridge, dashboard.

    python test_phone.py
"""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np

import so101_kinematics as kin
from phone_hand import (SCALE_FRAMES, App, Handler, PhoneHandTracker, parse_phone, read_video_frames, rot_z,
                        solve_translation)
from so101_bridge import parse_packet
from stereo_hand import Session, tilt_and_roll
from test_so101 import DT, new_teleop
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


def test_dashboard_serves_page_state_and_actions():
    args = SimpleNamespace(yaw=0.0, hand="right", swap_hands=False, no_depth=False, no_smoothing=False,
                           hand_scale=None, bridge_host="127.0.0.1", bridge_port=9)
    app = App(args)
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
        epoch = app.session.epoch
        urllib.request.urlopen(urllib.request.Request(base + "/action/recenter", method="POST"))
        urllib.request.urlopen(urllib.request.Request(base + "/action/pause", method="POST"))
        assert app.session.epoch == epoch + 2 and app.session.paused
    finally:
        app.running = False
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
