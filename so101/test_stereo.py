#!/usr/bin/env python
"""
Checks of stereo_hand.py that need neither the camera nor MediaPipe: a synthetic hand is projected into a
simulated stereo pair, and the whole chain (triangulation, palm frame, pinch, packets, bridge) is run on it.

    python test_stereo.py
"""

from __future__ import annotations

import json
import math

import cv2
import numpy as np

import so101_kinematics as kin
from so101_bridge import parse_packet
from stereo_calibrate import calibrate
from stereo_hand import (INDEX_TIP, MOUNTS, THUMB_TIP, Detection, OneEuro, PinchFilter, Session, StereoHandTracker,
                         StereoRig, matrix_to_quat, mount_rotation, palm_frame, tilt_and_roll)
from test_so101 import DT, new_teleop, settle

# A right hand in its own palm frame (x toward the fingers, z toward the index side), metres.
# Wrist, thumb (4), index (4), middle (4), ring (4), little (4): the MediaPipe order.
HAND = np.array([
    [0.000, 0.000, 0.000],
    [0.025, 0.020, 0.030], [0.045, 0.030, 0.045], [0.065, 0.035, 0.055], [0.085, 0.035, 0.060],
    [0.090, 0.000, 0.030], [0.130, 0.000, 0.032], [0.155, 0.000, 0.033], [0.175, 0.000, 0.034],
    [0.095, 0.000, 0.000], [0.140, 0.000, 0.000], [0.168, 0.000, 0.000], [0.190, 0.000, 0.000],
    [0.090, 0.000, -0.015], [0.130, 0.000, -0.016], [0.155, 0.000, -0.017], [0.172, 0.000, -0.018],
    [0.080, 0.000, -0.030], [0.110, 0.000, -0.032], [0.130, 0.000, -0.033], [0.145, 0.000, -0.034],
])
PALM_CENTRE = (HAND[0] + (HAND[5] + HAND[9] + HAND[13] + HAND[17]) / 4) / 2


def rig() -> StereoRig:
    k = np.array([[700.0, 0, 640], [0, 700, 360], [0, 0, 1]])
    r = cv2.Rodrigues(np.radians([0.5, -2.0, 0.3]))[0]
    return StereoRig(k, [0.05, -0.02, 0, 0, 0], k * [[1.01], [1.01], [1]], [0.03, -0.01, 0, 0, 0], r,
                     [-0.06, 0.001, 0.0], (1280, 720))


def pinched(distance: float) -> np.ndarray:
    """The hand with the thumb tip `distance` away from the index tip."""
    hand = HAND.copy()
    hand[THUMB_TIP] = hand[INDEX_TIP] + [0, distance, 0]
    return hand


def detections(stereo: StereoRig, mount: np.ndarray, position, rotation, hand=HAND, side="right"):
    """What MediaPipe would report in each image for this hand pose (workshop frame)."""
    workshop = position + hand @ rotation.T
    camera = workshop @ mount  # workshop -> left camera (mount is camera -> workshop)
    uv1 = cv2.projectPoints(camera, np.zeros(3), np.zeros(3), stereo.k1, stereo.d1)[0].reshape(-1, 2)
    uv2 = cv2.projectPoints(camera, cv2.Rodrigues(stereo.r)[0], stereo.t, stereo.k2, stereo.d2)[0].reshape(-1, 2)
    # MediaPipe's metric hand: around the hand centre, along the axes of each camera
    camera2 = camera @ stereo.r.T + stereo.t
    world1, world2 = camera - camera.mean(axis=0), camera2 - camera2.mean(axis=0)
    return [Detection(side, 0.9, uv1, world1)], [Detection(side, 0.9, uv2, world2)]


def angle(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(np.linalg.norm(cv2.Rodrigues(a.T @ b)[0]))


def test_palm_frame_handshake_is_identity():
    origin, rot = palm_frame(HAND)
    assert np.allclose(rot, np.eye(3), atol=1e-9) and np.allclose(origin, PALM_CENTRE)
    turned = kin.rotation_from_euler_zyx(0.4, -0.3, 1.2)
    origin, rot = palm_frame(HAND @ turned.T + [1, 2, 3])
    assert np.allclose(rot, turned, atol=1e-9)
    assert palm_frame(np.zeros((21, 3))) is None


def test_mounts_are_rotations():
    for name in MOUNTS:
        for tilt in (0, 25):
            m = mount_rotation(name, tilt)
            assert np.allclose(m @ m.T, np.eye(3)) and abs(np.linalg.det(m) - 1) < 1e-9
    # facing the user, the lens looks back toward them; tipped 30 deg down it also looks down
    assert np.allclose(mount_rotation("face") @ [0, 0, 1], [-1, 0, 0])
    assert np.allclose(mount_rotation("face", 30) @ [0, 0, 1], [-math.cos(math.radians(30)), 0, -0.5])
    assert np.allclose(mount_rotation("top") @ [0, 0, 1], [0, 0, -1])  # looking down
    assert np.allclose(mount_rotation("top") @ [0, -1, 0], [1, 0, 0])  # top of the image = forward


def test_triangulation_round_trip():
    stereo = rig()
    points = np.random.default_rng(2).uniform([-0.2, -0.15, 0.3], [0.2, 0.15, 0.9], (50, 3))
    uv1 = cv2.projectPoints(points, np.zeros(3), np.zeros(3), stereo.k1, stereo.d1)[0]
    uv2 = cv2.projectPoints(points, cv2.Rodrigues(stereo.r)[0], stereo.t, stereo.k2, stereo.d2)[0]
    found, error = stereo.triangulate(uv1, uv2)
    assert np.abs(found - points).max() < 1e-5 and error.max() < 1e-3


def test_tracker_gives_the_palm_pose_in_the_workshop_frame():
    stereo = rig()
    for mount_name, tilt, position in (("face", 0, [-0.5, 0.05, 0.0]), ("face", 25, [-0.45, -0.1, -0.2]),
                                       ("top", 10, [0.0, 0.0, -0.55])):
        mount = mount_rotation(mount_name, tilt)
        for rotation in (np.eye(3), kin.rotation_from_euler_zyx(0.3, math.radians(45), math.radians(-30))):
            tracker = StereoHandTracker(stereo, mount, smoothing=False)
            left, right = detections(stereo, mount, np.array(position), rotation)
            sample = tracker.update(left, right, 1.0)
            assert sample is not None, tracker.reason
            assert np.linalg.norm(sample.position - (position + rotation @ PALM_CENTRE)) < 1e-4
            assert angle(sample.rotation, rotation) < 0.05
            assert sample.error < 0.01


def test_orientation_from_the_hand_model():
    stereo = rig()
    for mount in (mount_rotation("face", 20), mount_rotation("top")):
        rotation = kin.rotation_from_euler_zyx(-0.4, math.radians(50), math.radians(35))
        left, right = detections(stereo, mount, np.array([-0.4, 0.1, -0.3]), rotation)
        tracker = StereoHandTracker(stereo, mount, smoothing=False, orient="model")
        sample = tracker.update(left, right, 1.0)
        assert sample is not None and angle(sample.rotation, rotation) < 0.05
        noisy = [Detection("right", 0.9, left[0].uv + 3.0, left[0].world)]  # pixel error does not reach it
        assert angle(tracker.update(noisy, right, 1.1).rotation, rotation) < 0.05


def test_wrong_hand_missing_view_or_mismatch_give_nothing():
    stereo, mount = rig(), mount_rotation("face")
    position = np.array([-0.5, 0.0, 0.0])
    left, right = detections(stereo, mount, position, np.eye(3), side="left")
    assert StereoHandTracker(stereo, mount).update(left, right, 1.0) is None  # only a left hand
    assert StereoHandTracker(stereo, mount, hand="left").update(left, right, 1.0) is not None
    assert StereoHandTracker(stereo, mount, hand="any").update(left, right, 1.0) is not None
    left, right = detections(stereo, mount, position, np.eye(3))
    tracker = StereoHandTracker(stereo, mount)
    assert tracker.update(left, [], 1.0) is None and "droite" in tracker.reason
    shifted = [Detection("right", 0.9, right[0].uv + [0, 40], right[0].world)]  # not the same hand
    assert tracker.update(left, shifted, 1.0) is None and "px" in tracker.reason


def test_the_best_matching_hand_is_chosen():
    stereo, mount = rig(), mount_rotation("face")
    left, right = detections(stereo, mount, np.array([-0.5, 0.0, 0.0]), np.eye(3))
    left_other, right_other = detections(stereo, mount, np.array([-0.5, 0.3, 0.0]), np.eye(3), side="left")
    sample = StereoHandTracker(stereo, mount, smoothing=False).update(left + left_other, right_other + right, 1.0)
    assert sample is not None and abs(sample.position[1] - PALM_CENTRE[1]) < 1e-4


def test_a_hand_lost_briefly_keeps_its_pose_then_goes():
    stereo, mount = rig(), mount_rotation("face")
    tracker = StereoHandTracker(stereo, mount)
    left, right = detections(stereo, mount, np.array([-0.5, 0.0, 0.0]), np.eye(3))
    first = tracker.update(left, right, 1.0)
    assert tracker.update([], [], 1.15) is first
    assert tracker.update([], [], 1.25) is None


def test_pinch_filter_is_the_one_of_the_app():
    f = PinchFilter()
    assert f.grip is None
    f.update(0.08, 0.0)
    assert not f.closed and f.grip == 1.0
    f.update(0.02, 0.02)  # contact: closes at once
    assert f.closed and f.grip == 0.0
    for i in range(10):
        f.update(0.03, 0.04 + 0.02 * i)  # between the thresholds: stays closed
    assert f.closed
    for i in range(20):
        f.update(0.05, 0.3 + 0.02 * i)
    assert not f.closed and abs(f.grip - (0.05 - 0.025) / 0.045) < 0.02


def test_pinch_from_the_hand_model():
    stereo, mount = rig(), mount_rotation("face")
    tracker = StereoHandTracker(stereo, mount)
    for i in range(5):
        left, right = detections(stereo, mount, np.array([-0.5, 0.0, 0.0]), np.eye(3), pinched(0.08))
        sample = tracker.update(left, right, 1.0 + i * DT)
    assert sample.closed is False and sample.grip == 1.0
    left, right = detections(stereo, mount, np.array([-0.5, 0.0, 0.0]), np.eye(3), pinched(0.01))
    sample = tracker.update(left, right, 2.0)
    assert sample.closed and sample.grip == 0.0


def test_quaternion_matches_the_bridge():
    rng = np.random.default_rng(4)
    for _ in range(200):
        rot = cv2.Rodrigues(rng.normal(0, 1.2, 3))[0]
        x, y, z, w = matrix_to_quat(rot)
        assert np.allclose(kin.quat_to_matrix((w, x, y, z)), rot, atol=1e-9)
    for rot in (np.diag([1.0, -1, -1]), np.diag([-1.0, 1, -1]), np.diag([-1.0, -1, 1])):  # half turns
        x, y, z, w = matrix_to_quat(rot)
        assert np.allclose(kin.quat_to_matrix((w, x, y, z)), rot, atol=1e-9)


def test_packets_parse_in_the_bridge():
    stereo, mount = rig(), mount_rotation("face")
    rotation = kin.rotation_from_euler_zyx(0.2, 0.6, -0.4)
    sample = StereoHandTracker(stereo, mount, smoothing=False).update(
        *detections(stereo, mount, np.array([-0.5, 0.0, 0.0]), rotation), 1.0)
    session = Session("right")
    packet = parse_packet(session.packet(sample, 1.0))
    hand = packet.hands["right"]
    assert np.allclose(hand.position, sample.position, atol=1e-5) and angle(hand.rotation, rotation) < 0.05
    assert hand.grip == 1.0 and hand.closed is False and "left" not in packet.hands
    raw = json.loads(session.packet(sample, 1.0))
    assert [h["side"] for h in raw["hands"]] == ["left", "right"] and raw["seq"] == 2
    session.toggle_pause()
    assert parse_packet(session.packet(sample, 1.1)).hands == {}
    session.toggle_pause()
    assert parse_packet(session.packet(None, 1.2)).hands == {}  # no hand seen


def test_home_then_wait_for_an_open_hand():
    stereo, mount = rig(), mount_rotation("face")
    tracker = StereoHandTracker(stereo, mount)
    closed = tracker.update(*detections(stereo, mount, np.array([-0.5, 0, 0]), np.eye(3), pinched(0.01)), 1.0)
    session = Session("right")
    epoch = session.epoch
    session.go_home(1.0)
    packet = parse_packet(session.packet(closed, 1.5))
    assert packet.home and packet.hands == {} and packet.epoch == epoch + 1
    assert parse_packet(session.packet(closed, 2.5)).hands == {}  # still pinched: ignored
    opened = tracker.update(*detections(stereo, mount, np.array([-0.5, 0, 0]), np.eye(3), pinched(0.08)), 2.6)
    assert "right" in parse_packet(session.packet(opened, 2.6)).hands


def test_bridge_follows_the_stereo_hand():
    # The whole chain: images -> triangulation -> palm -> packet -> the bridge's teleoperation -> joints.
    stereo, mount = rig(), mount_rotation("face", 15)
    tracker, session = StereoHandTracker(stereo, mount), Session("right")
    teleop = new_teleop()
    start = kin.forward(teleop.q)[0]
    pose = kin.rotation_from_euler_zyx(0, math.radians(45), 0)  # palm like the gripper at the start pose
    base = np.array([-0.45, 0.0, -0.1])
    t = 0.0
    for delta in ([0, 0, 0], [0.05, 0, 0], [0.05, 0.03, 0.04]):
        sample = None
        for _ in range(240):
            t += DT
            sample = tracker.update(*detections(stereo, mount, base + delta, pose), t)
            teleop.step(parse_packet(session.packet(sample, t)), 0.0, DT)
        p = kin.forward(teleop.q)[0]
        assert np.linalg.norm(p - (start + delta)) < 3e-3, (delta, p - start)


def test_tilt_and_roll_readout():
    for tilt, roll in ((0, 0), (45, 0), (30, 40), (-20, -70), (60, 120)):
        rot = kin.rotation_from_euler_zyx(0.7, math.radians(tilt), math.radians(roll))
        t, r = tilt_and_roll(rot)
        assert abs(t - tilt) < 1e-6 and abs(r - roll) < 1e-6, (tilt, roll, t, r)


def test_calibration_finds_the_rig_back():
    import tempfile
    from pathlib import Path
    truth = rig()
    board = np.zeros((54, 3), np.float32)
    board[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * 0.025
    rng = np.random.default_rng(7)
    objects, lefts, rights = [], [], []
    for _ in range(25):  # the chessboard held at various distances and angles
        rvec = rng.uniform(-0.5, 0.5, 3)
        tvec = np.array([rng.uniform(-0.15, 0.05), rng.uniform(-0.1, 0.0), rng.uniform(0.35, 0.8)])
        r = cv2.Rodrigues(rvec)[0]
        cam = board @ r.T + tvec
        uv1 = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), truth.k1, truth.d1)[0].astype(np.float32)
        uv2 = cv2.projectPoints(cam, cv2.Rodrigues(truth.r)[0], truth.t, truth.k2, truth.d2)[0].astype(np.float32)
        objects.append(board)
        lefts.append(uv1 + rng.normal(0, 0.1, uv1.shape).astype(np.float32))
        rights.append(uv2 + rng.normal(0, 0.1, uv2.shape).astype(np.float32))
    data, (_, _, rms) = calibrate(objects, lefts, rights, (1280, 720))
    path = Path(tempfile.mkdtemp()) / "stereo_calib.npz"
    np.savez(path, **data)
    found = StereoRig.load(path)
    assert rms < 0.5 and found.size == (1280, 720)
    assert abs(found.baseline - truth.baseline) < 1e-3 and angle(found.r, truth.r) < 0.2


def test_one_euro_settles_on_a_still_value():
    f = OneEuro(1.5, 8.0)
    rng = np.random.default_rng(1)
    for i in range(300):
        out = f(np.array([0.3, 0.1, 0.0]) + rng.normal(0, 0.002, 3), i / 60)
    assert np.linalg.norm(out - [0.3, 0.1, 0.0]) < 0.002
    f.reset()
    assert np.allclose(f(np.array([1.0, 2, 3]), 10.0), [1, 2, 3])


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
