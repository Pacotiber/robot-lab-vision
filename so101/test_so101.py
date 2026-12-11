#!/usr/bin/env python
"""
Checks of the SO-101 bridge that need neither the robot nor the headset.

    python test_so101.py
"""

from __future__ import annotations

import builtins
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import so101_bridge
import so101_kinematics as kin
from fake_vision import make_packet
from so101_bridge import (MOTORS, Alignment, ArmLink, BridgeError, DryArm, MotorHealth, RealArm, Settings, Teleop,
                          check_verdict,
                          confirmed, describe_pose, glide_path, looks_at_rest, lowest_tip, park, parse_packet,
                          plan_rise, rotation_from_vector, rotation_vector, run_align, run_check, signs_from_rest,
                          start_report, zeros_from_sweep)

DT = 1 / 60


def settle(teleop: Teleop, packet, steps: int = 240):
    for _ in range(steps):
        teleop.step(packet, 0.0, DT)
    return kin.forward(teleop.q)


READY_PITCH = math.radians(45)  # palm fingers 45 deg down = the gripper of the start pose


def hand_packet(position, pitch=READY_PITCH, roll=0.0, grip=1.0, epoch=1, **kw):
    return parse_packet(make_packet(1, epoch, "right", position, pitch, roll, grip, **kw))


def new_teleop(**settings) -> Teleop:
    alignment = Alignment.nominal()
    return Teleop(Settings(**settings), alignment.limits, kin.READY, 1.0)


# A real arm, in motor steps, as recorded on 2026-12-08: the ranges swept by its LeRobot calibration, the square
# pose held by hand, and where it lies at rest (the shoulder leans 4 degrees beyond what the sweep reached).
REAL_RANGES = {"shoulder_pan": (691, 3406), "shoulder_lift": (922, 3204), "elbow_flex": (785, 2981),
               "wrist_flex": (915, 3244), "wrist_roll": (964, 2978), "gripper": (1905, 3360)}
REAL_SQUARE = {"shoulder_pan": 2042.0, "shoulder_lift": 2012.0, "elbow_flex": 2031.0, "wrist_flex": 2062.0, "wrist_roll": 1998.0}
REAL_REST = {"shoulder_pan": 2042, "shoulder_lift": 873, "elbow_flex": 2960, "wrist_flex": 2858, "wrist_roll": 1998,
             "gripper": 1907}
REAL_ZERO = zeros_from_sweep(REAL_RANGES, REAL_SQUARE, REAL_REST)[0]  # what --align writes for that arm


def real_alignment(**sign) -> Alignment:
    """That arm. Every motor turns the standard way; `sign` records some of them the other way round."""
    return Alignment(dict(REAL_ZERO), {**{n: 1 for n in kin.ARM_JOINTS}, **sign}, 1907, 3370, dict(REAL_RANGES))


def absolute_packet(position, tilt=45.0, roll=0.0, epoch=1, **kw):
    """What phone_hand.py sends after its "Zéro": the gripper tip target itself, in the arm frame."""
    raw = json.loads(make_packet(1, epoch, "right", [float(v) for v in position], math.radians(tilt), math.radians(roll),
                                 1.0, **kw))
    raw["absolute"] = True
    return parse_packet(json.dumps(raw).encode())


def test_kinematics_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(300):
        q = rng.uniform(kin.LIMITS[:, 0] * 0.9, kin.LIMITS[:, 1] * 0.9)
        p, rot, _, _ = kin.forward(q)
        if np.linalg.norm(p[:2] - kin.PAN_AXIS_XY) < 0.06:
            continue
        start = np.clip(q + rng.normal(0, 0.05, 5), kin.LIMITS[:, 0], kin.LIMITS[:, 1])
        _, pos_error, rot_error = kin.inverse(start, p, rot, iterations=60)
        assert pos_error < 1e-3 and rot_error < math.radians(1), (pos_error, rot_error)


def test_zero_pose_is_the_square():
    p, rot, origins, _ = kin.forward(np.zeros(5))
    assert abs(origins[2][2] - origins[1][2] - 0.11257) < 1e-4  # upper arm vertical
    assert abs(origins[3][2] - origins[2][2]) < 0.006  # forearm horizontal
    assert np.allclose(rot[:, 0], [1, 0, 0], atol=1e-3)  # gripper points straight ahead
    assert abs(p[1]) < 1e-3


def test_unreachable_target_stays_finite_and_inside_limits():
    for target in ([0.9, 0, 0.1], [0.0388, 0, 0.3], [0.2, 0.2, -0.3], [-0.3, 0, 0.1]):
        q, _, _ = kin.inverse(kin.READY, target, np.eye(3), iterations=80)
        assert np.isfinite(q).all()
        assert (q >= kin.LIMITS[:, 0] - 1e-9).all() and (q <= kin.LIMITS[:, 1] + 1e-9).all()


def test_position_wins_when_the_wrist_is_at_its_limit():
    # A calibrated arm with less wrist travel than the model: asking for more tilt must not move the tip away.
    limits = np.radians([[-110.0, 110.0], [-96.9, 62.7], [-66.8, 93.7], [-92.0, 74.7], [-85.9, 85.9]])
    q = np.radians([0.0, -73.3, 40.3, 74.7, 3.0])
    p, rot, _, _ = kin.forward(q)
    more_tilt = rot @ kin.rotation_from_euler_zyx(0, math.radians(14), 0)
    q2, pos_error, rot_error = kin.inverse(q, p + [-0.01, 0, 0.004], more_tilt, limits)
    assert pos_error < 5e-4, pos_error
    assert rot_error > math.radians(5)  # the tilt could not be reached, and that is the accepted loss
    assert (q2 >= limits[:, 0] - 1e-9).all() and (q2 <= limits[:, 1] + 1e-9).all()


def test_packet_parsing_rejects_garbage():
    good = make_packet(7, 3, "right", [0.1, 0.2, 0.3], 0.1, 0.2, 0.5)
    packet = parse_packet(good)
    assert packet.seq == 7 and packet.epoch == 3 and "right" in packet.hands and "left" not in packet.hands
    assert abs(packet.hands["right"].grip - 0.5) < 1e-6
    assert parse_packet(b"hello") is None
    assert parse_packet(b'{"v": 2, "hands": []}') is None
    broken = json.loads(good)
    broken["hands"][1]["p"] = [0.1, float("nan"), 0.3]
    assert "right" not in parse_packet(json.dumps(broken).encode()).hands
    broken["hands"][1]["p"] = [0.1, 0.2]
    assert "right" not in parse_packet(json.dumps(broken).encode()).hands
    paused = parse_packet(make_packet(1, 1, "right", [0, 0, 0], 0, 0, 1, active=False))
    assert paused.hands == {}


def test_first_packet_is_a_clutch_and_does_not_move():
    teleop = new_teleop()
    before = teleop.q.copy()
    teleop.step(hand_packet([0.3, -0.2, 1.0]), 0.0, DT)
    assert np.allclose(teleop.q, before) and teleop.state == "follow"


def test_gripper_follows_the_hand_displacement():
    teleop = new_teleop()
    start = kin.forward(teleop.q)[0]
    teleop.step(hand_packet([0.3, -0.2, 1.0]), 0.0, DT)
    for delta in ([0.05, 0, 0], [0.05, 0.04, 0], [0.05, 0.04, 0.03], [0, 0, 0]):
        p = settle(teleop, hand_packet(np.add([0.3, -0.2, 1.0], delta)))[0]
        assert np.linalg.norm(p - (start + delta)) < 2e-3, (delta, p - start)


def test_scale_and_yaw():
    teleop = new_teleop(scale=0.5)
    start = kin.forward(teleop.q)[0]
    teleop.step(hand_packet([0, 0, 1.0]), 0.0, DT)
    p = settle(teleop, hand_packet([0.08, 0, 1.0]))[0]
    assert np.linalg.norm(p - (start + [0.04, 0, 0])) < 2e-3
    teleop = new_teleop(yaw=math.pi / 2)  # the user faces the arm's left side: "forward" becomes the arm's left
    start = kin.forward(teleop.q)[0]
    teleop.step(hand_packet([0, 0, 1.0]), 0.0, DT)
    p = settle(teleop, hand_packet([0.05, 0, 1.0]))[0]
    assert np.linalg.norm(p - (start + [0, 0.05, 0])) < 2e-3


def approach_tilt(r) -> float:
    """Degrees the gripper approach direction points below the horizontal."""
    return math.degrees(math.asin(-r[2, 0]))


def test_wrist_pitch_and_roll_turn_the_gripper():
    # relative orientation: the gripper copies the turns of the hand from the reference
    teleop = new_teleop(rotation="relative")
    teleop.step(hand_packet([0.3, -0.2, 1.0], pitch=0.0), 0.0, DT)
    p0, r0, _, _ = kin.forward(teleop.q)
    p, r, _, _ = settle(teleop, hand_packet([0.3, -0.2, 1.0], pitch=math.radians(20)))
    assert np.linalg.norm(p - p0) < 2e-3  # the tip stays where it was
    tilt = approach_tilt(r) - approach_tilt(r0)  # approach direction went 20 deg further down
    assert abs(tilt - 20) < 1.5, tilt
    p, r, _, _ = settle(teleop, hand_packet([0.3, -0.2, 1.0], pitch=math.radians(20), roll=math.radians(25)))
    assert np.linalg.norm(p - p0) < 2e-3
    assert abs(math.degrees(teleop.q[4] - kin.READY[4])) > 15  # wrist_roll did the work


def test_gripper_takes_the_orientation_of_the_palm():
    teleop = new_teleop()  # absolute orientation is the default
    # The palm matches the start pose: engaging does not turn the wrist.
    teleop.step(hand_packet([0.3, -0.2, 1.0]), 0.0, DT)
    q0 = teleop.q.copy()
    p0, r0, _, _ = settle(teleop, hand_packet([0.3, -0.2, 1.0]))
    assert np.abs(teleop.q - q0).max() < math.radians(1.5), np.degrees(teleop.q - q0)
    # Engaging with the palm 20 deg down: the gripper ends 20 deg down, whatever it was before.
    teleop = new_teleop()
    teleop.step(hand_packet([0.3, -0.2, 1.0], pitch=math.radians(20)), 0.0, DT)
    p, r, _, _ = settle(teleop, hand_packet([0.3, -0.2, 1.0], pitch=math.radians(20)))
    assert np.linalg.norm(p - p0) < 2e-3  # the tip stays where it was
    assert abs(approach_tilt(r) - 20) < 1.5, approach_tilt(r)
    # Palm rolled 30 deg about the fingers: the jaws roll the same way.
    p, r, _, _ = settle(teleop, hand_packet([0.3, -0.2, 1.0], pitch=math.radians(20), roll=math.radians(30)))
    assert np.linalg.norm(p - p0) < 2e-3
    want = kin.rotation_from_euler_zyx(0, math.radians(20), 0) @ kin.rotation_from_euler_zyx(0, 0, math.radians(30))
    assert np.degrees(np.arccos(np.clip(r[:, 2] @ want[:, 2], -1, 1))) < 2  # jaw opening axis
    assert np.degrees(np.arccos(np.clip(r[:, 0] @ want[:, 0], -1, 1))) < 2  # approach axis


def test_palm_heading_does_not_change_tilt_or_roll():
    # The user sits facing the arm (--yaw), or holds the hand turned inward: the gripper still takes the
    # palm tilt and roll, the heading is left to the base.
    reference = None
    for yaw, heading in ((0, 0), (90, 0), (180, 0), (0, 60), (0, -90)):
        teleop = new_teleop(yaw=math.radians(yaw))
        packet = hand_packet([0.3, -0.2, 1.0], roll=math.radians(20))
        packet.hands["right"].rotation = kin.rotation_from_euler_zyx(math.radians(heading), READY_PITCH, math.radians(20))
        teleop.step(packet, 0.0, DT)
        p0 = kin.forward(teleop.q)[0]
        p, r, _, _ = settle(teleop, packet)
        assert np.linalg.norm(p - p0) < 2e-3, (yaw, heading)
        assert abs(approach_tilt(r) - 45) < 1.5, (yaw, heading, approach_tilt(r))
        roll = math.degrees(teleop.q[4] - kin.READY[4])
        reference = roll if reference is None else reference
        assert abs(abs(roll) - 20) < 3 and abs(roll - reference) < 2, (yaw, heading, np.degrees(teleop.q))


def test_fingers_going_vertical_do_not_spin_the_wrist():
    # Heading and roll merge when the fingers point down: the roll must not jump on the way there.
    for yaw in (0, 180):
        rolls = []
        for pitch in range(45, 90, 5):
            teleop = new_teleop(yaw=math.radians(yaw))
            packet = hand_packet([0.3, -0.2, 1.0], pitch=math.radians(pitch), roll=math.radians(10))
            teleop.step(packet, 0.0, DT)
            settle(teleop, packet)
            rolls.append(math.degrees(teleop.q[4]))
        assert max(rolls) - min(rolls) < 3, (yaw, rolls)


def test_turning_the_palm_keeps_the_tip_still_and_offset_moves_the_point():
    teleop = new_teleop()
    teleop.step(hand_packet([0.3, -0.2, 1.0]), 0.0, DT)
    p0 = settle(teleop, hand_packet([0.3, -0.2, 1.0]))[0]
    p = settle(teleop, hand_packet([0.3, -0.2, 1.0], pitch=math.radians(25)))[0]
    assert np.linalg.norm(p - p0) < 2e-3  # the palm centre did not move, nor does the tip
    # With an offset, the driving point is ahead of the palm: tilting the palm down lowers it.
    teleop = new_teleop(offset=0.08)
    teleop.step(hand_packet([0.3, -0.2, 1.0]), 0.0, DT)
    p0 = settle(teleop, hand_packet([0.3, -0.2, 1.0]))[0]
    p = settle(teleop, hand_packet([0.3, -0.2, 1.0], pitch=math.radians(65)))[0]
    expected = 0.08 * np.array([math.cos(math.radians(65)) - math.cos(math.radians(45)), 0,
                                -math.sin(math.radians(65)) + math.sin(math.radians(45))])
    assert np.linalg.norm(p - (p0 + expected)) < 3e-3, (p - p0, expected)


def test_new_epoch_takes_a_new_reference():
    teleop = new_teleop()
    teleop.step(hand_packet([0.3, -0.2, 1.0]), 0.0, DT)
    p1 = settle(teleop, hand_packet([0.35, -0.2, 1.0]))[0]
    # "Recaler": the hand is somewhere else, the arm must not move
    p2 = settle(teleop, hand_packet([0.10, 0.10, 1.2], epoch=2))[0]
    assert np.linalg.norm(p2 - p1) < 1e-3


def test_no_packet_holds_then_reclutches():
    teleop = new_teleop()
    teleop.step(hand_packet([0.3, -0.2, 1.0]), 0.0, DT)
    p1 = settle(teleop, hand_packet([0.33, -0.2, 1.0]))[0]
    for _ in range(60):
        teleop.step(hand_packet([0.5, 0.3, 1.3]), 1.0, DT)  # stale packet: 1 s old
    assert teleop.state == "wait" and np.linalg.norm(kin.forward(teleop.q)[0] - p1) < 1e-6
    p2 = settle(teleop, hand_packet([0.5, 0.3, 1.3]))[0]  # fresh again: new reference, no jump
    assert np.linalg.norm(p2 - p1) < 1e-3
    for _ in range(30):
        teleop.step(None, 9.0, DT)
    assert teleop.state == "wait"


def test_tracking_glitch_does_not_throw_the_arm():
    teleop = new_teleop()
    teleop.step(hand_packet([0.3, -0.2, 1.0]), 0.0, DT)
    p1 = settle(teleop, hand_packet([0.31, -0.2, 1.0]))[0]
    p2 = settle(teleop, hand_packet([0.31, 0.2, 1.0]), steps=60)[0]  # the hand "teleports" 40 cm
    assert np.linalg.norm(p2 - p1) < 1e-3


def test_floor_and_joint_speed_limit():
    teleop = new_teleop(min_z=0.03)
    teleop.step(hand_packet([0.3, -0.2, 1.0]), 0.0, DT)
    previous = teleop.q.copy()
    for i in range(400):
        teleop.step(hand_packet([0.3, -0.2, 1.0 - min(i, 100) * 0.003]), 0.0, DT)  # push 30 cm down
        assert np.abs(teleop.q - previous).max() <= teleop.settings.joint_speed * DT + 1e-9
        previous = teleop.q.copy()
    assert kin.forward(teleop.q)[0][2] > 0.028


def test_absolute_packets_put_the_tip_on_the_target():
    raw = json.loads(make_packet(1, 1, "right", [0.3, -0.2, 1.0], READY_PITCH, 0, 1.0))
    assert parse_packet(json.dumps(raw).encode()).absolute is False  # the Vision Pro app: relative, with clutch
    raw["absolute"] = True
    target = kin.forward(kin.READY)[0] + np.array([0.04, 0.05, -0.08])
    raw["hands"][1]["p"] = target.tolist()
    teleop = new_teleop()
    tip, _, _, _ = settle(teleop, parse_packet(json.dumps(raw).encode()), 400)
    assert np.linalg.norm(tip - target) < 0.005, tip - target  # no clutch: the first packet already drives
    # The hand is lost, the arm holds; it comes back elsewhere: the arm goes there (no new reference).
    for _ in range(30):
        teleop.step(None, 9.0, DT)
    target2 = target + np.array([-0.05, -0.08, 0.06])
    raw["hands"][1]["p"] = target2.tolist()
    previous = teleop.q.copy()
    for _ in range(3):  # catching up: no faster than the start-pose speed
        teleop.step(parse_packet(json.dumps(raw).encode()), 0.0, DT)
        assert np.abs(teleop.q - previous).max() <= teleop.settings.home_speed * DT + 1e-9
        previous = teleop.q.copy()
    tip, _, _, _ = settle(teleop, parse_packet(json.dumps(raw).encode()), 400)
    assert np.linalg.norm(tip - target2) < 0.005, tip - target2
    # A wild camera frame (20 cm away) is sent many times before the next frame comes: the arm does not move
    # for it, and carries on when the hand is back where it was.
    good = parse_packet(json.dumps(raw).encode())
    raw["hands"][1]["p"] = (target2 + np.array([0.0, 0.2, 0.0])).tolist()
    wild = parse_packet(json.dumps(raw).encode())
    previous = teleop.q.copy()
    for _ in range(6):  # 0.1 s
        teleop.step(wild, 0.0, DT)
        assert np.allclose(teleop.q, previous) and "saut" in teleop.note
    teleop.step(good, 0.0, DT)
    assert teleop.note == "" and np.abs(teleop.q - previous).max() < math.radians(0.5)
    # A hand that really went there: once it has stayed 0.15 s the arm goes, no faster than the start-pose speed.
    for _ in range(9):
        teleop.step(wild, 0.0, DT)
    assert np.allclose(teleop.q, previous)
    for _ in range(5):
        teleop.step(wild, 0.0, DT)
        assert np.abs(teleop.q - previous).max() <= teleop.settings.home_speed * DT + 1e-9
        previous = teleop.q.copy()
    tip, _, _, _ = settle(teleop, wild, 400)
    assert np.linalg.norm(tip - (target2 + [0.0, 0.2, 0.0])) < 0.005


def test_after_a_fault_the_arm_follows_again_by_itself():
    # A motor overloads while the hand drives. When the fault clears the arm follows again without "Recaler" or
    # a pause, from where it really is: the hand is the new reference, nothing jumps.
    for packet_of in (lambda epoch: absolute_packet(kin.forward(kin.READY)[0] + [0.05, 0, 0.05], epoch=epoch),
                      lambda epoch: hand_packet([0.35, -0.2, 1.05], epoch=epoch)):
        teleop = new_teleop()
        settle(teleop, packet_of(1), 60)
        teleop.fault("shoulder_lift : surcharge")
        frozen = teleop.q.copy()
        teleop.step(packet_of(1), 0.0, DT)
        assert teleop.state == "fault" and np.allclose(teleop.q, frozen)
        sagged = frozen + np.radians([0, 4.0, -2.0, 0, 0])  # where the arm really is once the motor gave way
        teleop.recover(sagged, 1.0)
        teleop.step(packet_of(1), 0.0, DT)  # same epoch: nobody pressed anything
        assert teleop.state in ("follow", "resuming") and np.abs(teleop.q - sagged).max() < math.radians(3)
        settle(teleop, packet_of(1), 240)
        assert teleop.state in ("follow", "resuming") and "Recaler" not in teleop.note
    # a fault with nobody driving blocks nothing
    teleop = new_teleop()
    teleop.fault("gripper : tension hors limites")
    teleop.recover(kin.READY, 1.0)
    settle(teleop, absolute_packet(kin.forward(kin.READY)[0] + [0.03, 0, 0]), 120)
    assert teleop.state == "follow"


def shoulder_distance(q) -> float:
    tip = kin.forward(q)[0]
    return math.hypot(np.linalg.norm(tip[:2] - kin.PAN_AXIS_XY) - kin.SHOULDER[0], tip[2] - kin.SHOULDER[1])


def test_the_arm_is_never_asked_to_stretch_out_straight():
    # A hand 45 cm above the camera taken as the gripper height: far above what the arm reaches.
    teleop = new_teleop()
    settle(teleop, absolute_packet([0.22, -0.05, 0.47]), 600)
    assert shoulder_distance(teleop.q) < teleop.settings.reach + 0.004, shoulder_distance(teleop.q)
    straight = abs(math.degrees(teleop.q[2]) + 90)  # elbow at -90 deg = upper arm and forearm in line
    assert straight > 20, np.degrees(teleop.q)
    # the same in the relative mode of the headset
    teleop = new_teleop()
    teleop.step(hand_packet([0.3, -0.2, 1.0]), 0.0, DT)
    settle(teleop, hand_packet([0.6, -0.2, 1.4]), 600)
    assert shoulder_distance(teleop.q) < teleop.settings.reach + 0.004
    # and inside that distance nothing changes: the target is reached exactly
    target = np.array([0.33, 0.05, 0.25])
    tip = settle(new_teleop(), absolute_packet(target, tilt=10), 600)[0]
    assert np.linalg.norm(tip - target) < 0.004, tip - target


def test_start_pose_leaves_room_around_it():
    limits = real_alignment().limits
    ready_p, ready_r, _, _ = kin.forward(kin.READY)
    ahead = float(np.linalg.norm(ready_p[:2] - kin.PAN_AXIS_XY))
    assert abs(ahead - 0.22) < 0.003 and abs(ready_p[2] - 0.14) < 0.003  # what --check tells the user to measure
    assert abs(approach_tilt(ready_r) - 45) < 0.5 and "45° vers le bas" in describe_pose(kin.READY)
    margin = np.degrees(np.minimum(kin.READY - limits[:, 0], limits[:, 1] - kin.READY))
    assert margin.min() > 35, margin

    def reach(offset, tilt, roll=0.0):
        q = kin.READY.copy()
        want = kin.rotation_from_euler_zyx(0, math.radians(tilt), math.radians(roll))
        for _ in range(8):
            q, pos_error, rot_error = kin.inverse(q, ready_p + offset, want, limits)
        return pos_error, math.degrees(rot_error)

    for offset in ([0, 0, 0], [-0.08, 0, 0], [0.12, 0, 0], [0, 0, -0.12], [0, 0, 0.06], [0, 0.10, 0], [0, -0.10, 0]):
        pos_error, rot_error = reach(np.array(offset), 45)
        assert pos_error < 0.003 and rot_error < 3, (offset, pos_error, rot_error)
    assert reach(np.array([0, 0, 0.10]), 45)[0] < 0.003  # 10 cm up: reached, the gripper then levels out a little
    for tilt in (15, 30, 60, 75):
        pos_error, rot_error = reach(np.zeros(3), tilt)
        assert pos_error < 0.003 and rot_error < 6, (tilt, pos_error, rot_error)
    for roll in (-80, -40, 40, 80):
        pos_error, rot_error = reach(np.zeros(3), 45, roll)
        assert pos_error < 0.003 and rot_error < 3, (roll, pos_error, rot_error)


def test_signs_come_from_the_resting_pose():
    sign, unclear = signs_from_rest(REAL_ZERO, REAL_REST)
    assert sign == {"shoulder_lift": 1, "elbow_flex": 1, "wrist_flex": 1} and not unclear
    # an elbow motor mounted the other way round: its steps go down when the forearm folds
    mirrored = {**REAL_REST, "elbow_flex": 2 * 2031 - 2960}
    assert signs_from_rest(REAL_ZERO, mirrored)[0]["elbow_flex"] == -1
    # the arm was not put to rest (still near the square pose): no guess
    sign, unclear = signs_from_rest(REAL_ZERO, {**REAL_REST, "shoulder_lift": 1900, "elbow_flex": 2300})
    assert unclear == ["shoulder_lift", "elbow_flex"] and "wrist_flex" in sign


def test_zeros_come_from_the_middle_of_the_travel():
    zero, by_eye = zeros_from_sweep(REAL_RANGES, REAL_SQUARE, REAL_REST)
    # base, elbow and wrist: the middle of the swept range. Shoulder: the sweep stopped at 922, the arm rests at 873.
    assert zero == {"shoulder_pan": 2048.5, "shoulder_lift": 2038.5, "elbow_flex": 1883.0, "wrist_flex": 2079.5,
                    "wrist_roll": 1998.0} and by_eye == []
    # With them the resting gripper lies on the table, and the folded elbow is on the stop of the model. The square
    # pose held by hand that day put the same gripper 4 cm up in the air.
    rest = real_alignment().from_ticks(REAL_REST)[0]
    assert abs(kin.forward(rest)[0][2]) < 0.01 and abs(math.degrees(rest[2]) - 96.8) < 3
    by_hand = Alignment(dict(REAL_SQUARE), {n: 1 for n in kin.ARM_JOINTS}, 1907, 3370, dict(REAL_RANGES))
    assert kin.forward(by_hand.from_ticks(REAL_REST)[0])[0][2] > 0.035
    # A calibration that did not sweep the whole travel of a joint (here the elbow: 145 deg out of 194): its middle
    # means nothing, the square pose is used for that joint, and --align says so.
    short = {**REAL_RANGES, "elbow_flex": (1330, 2981)}
    zero, by_eye = zeros_from_sweep(short, REAL_SQUARE, REAL_REST)
    assert by_eye == ["elbow_flex"] and zero["elbow_flex"] == 2031.0 and zero["wrist_flex"] == 2079.5
    # the wrist roll is never taken from its sweep
    assert zeros_from_sweep({**REAL_RANGES, "wrist_roll": (100, 4000)}, REAL_SQUARE, REAL_REST)[0]["wrist_roll"] == 1998.0


def test_a_mirrored_joint_is_caught_before_the_motors_are_powered():
    good = real_alignment()
    assert looks_at_rest(good.from_ticks(REAL_REST)[0])
    text, refusal = start_report(good, REAL_REST)
    assert refusal is None and "bras au repos" in text and "devant l'axe de la base" in text
    # The file of 2026-12-08: zeros from the square pose held by hand, elbow and wrist roll recorded the wrong way
    # round. The arm at rest then "is" 26 cm up in the air behind its base, and the start pose of that day (14 cm
    # high, 45 deg down) really came out 36 cm high, pointing up.
    signs = {**{n: 1 for n in kin.ARM_JOINTS}, "elbow_flex": -1, "wrist_roll": -1}
    bad = Alignment(dict(REAL_SQUARE), signs, 1907, 3370, dict(REAL_RANGES))
    text, refusal = start_report(bad, REAL_REST, "x.json")
    assert "DERRIÈRE" in text and refusal is not None
    assert "elbow_flex" in refusal and "shoulder_lift" not in refusal and "x.json" in refusal
    asked = np.radians([0.0, -57.0, 34.0, 68.0, 3.0])
    tip, rot, _, _ = kin.forward(good.from_ticks(bad.to_ticks(asked, 0.0))[0])  # where the motors really went
    assert tip[2] > 0.33 and approach_tilt(rot) < -8, (tip, approach_tilt(rot))
    assert "elbow_flex" in start_report(real_alignment(elbow_flex=-1), REAL_REST)[1]
    for name in ("shoulder_lift", "wrist_flex"):
        assert name in start_report(real_alignment(**{name: -1}), REAL_REST)[1]
    # Other ways to lie on the table, or an arm held in the air: nothing to say.
    lying = good.to_ticks(np.radians([7.0, 65.0, -69.0, 75.0, 60.0]), 0.0)
    assert start_report(good, lying)[1] is None
    assert start_report(good, good.to_ticks(kin.READY, 0.0))[1] is None
    # A pose under the table that no mirrored joint explains: the zeros are wrong.
    under = good.to_ticks(np.radians([0.0, 80.0, 0.0, 0.0, 0.0]), 0.0)
    text, refusal = start_report(good, under)
    assert "SOUS la table" in text and refusal is not None and "impossible" in refusal
    # the simulated arm starts at rest too
    nominal = Alignment.nominal()
    assert start_report(nominal, DryArm(nominal).read())[1] is None


class FlakyArm(DryArm):
    """A simulated arm whose motors can report a fault and whose link can drop."""

    def __init__(self, alignment):
        super().__init__(alignment)
        self.status: list[str] = []
        self.voltage = False  # the status is only "input voltage out of range"
        self.gone = False
        self.reconnects = 0

    def health(self, now):
        self._check()
        return MotorHealth(list(self.status), voltage_only=self.voltage and bool(self.status))

    def _check(self):
        if self.gone:
            raise ConnectionError("no answer")

    def read(self):
        self._check()
        return super().read()

    def hold(self):
        self._check()
        return super().hold()

    def write(self, ticks):
        if self.gone:
            raise OSError("WriteFile failed")
        super().write(ticks)

    def problems(self):
        self._check()
        return list(self.status)

    def reconnect(self):
        self.reconnects += 1
        self._check()


def test_arm_link_survives_a_fault_and_a_lost_link():
    alignment = Alignment.nominal()
    arm = FlakyArm(alignment)
    arm.write(alignment.to_ticks(kin.READY, 1.0))
    teleop = Teleop(Settings(), alignment.limits, kin.READY, 1.0)
    said = []
    link = ArmLink(arm, alignment, teleop, say=lambda *a, **k: said.append(" ".join(str(x) for x in a)))
    packet = absolute_packet(kin.forward(kin.READY)[0] + [0.04, 0, 0.03])
    now = 0.0

    def run(seconds, epoch=1):
        nonlocal now
        for _ in range(int(seconds / DT)):
            now += DT
            link.step(*teleop.step(absolute_packet(kin.forward(kin.READY)[0] + [0.04, 0, 0.03], epoch=epoch), 0.0, DT), now)

    run(1.0)
    assert teleop.state == "follow" and arm.ticks == alignment.to_ticks(teleop.q, teleop.grip)
    arm.status = ["shoulder_lift : surcharge"]
    run(1.0)
    assert teleop.state == "fault" and any("DÉFAUT MOTEUR" in s for s in said)
    frozen = dict(arm.ticks)
    run(1.0)
    assert arm.ticks == frozen  # nothing is sent to a motor in fault
    arm.status = []
    run(1.0)
    assert teleop.state in ("follow", "resuming") and any("tout seul" in s for s in said)  # cleared: goes on
    # the supply sags: the motors report their voltage out of range and keep working, the arm slows down
    arm.status = ["shoulder_lift : tension hors limites"]
    arm.voltage = True
    run(0.5)
    assert teleop.state in ("follow", "resuming") and teleop.arm_load_scale <= ArmLink.SAG_SPEED + 1e-6
    assert any("ralentit" in s for s in said) and not any(s.count("DÉFAUT") > 1 for s in said)
    arm.status, arm.voltage = [], False
    run(ArmLink.SAG_RECOVERY + 0.5)
    assert teleop.arm_load_scale == 1.0
    # the USB cable comes off for 3 s
    arm.gone = True
    run(3.0, epoch=2)
    assert teleop.state == "fault" and link.lost_since is not None and 2 <= arm.reconnects <= 4
    assert any("LIAISON" in s for s in said)
    arm.gone = False
    run(1.5, epoch=2)
    assert link.lost_since is None and any("Liaison rétablie" in s for s in said)
    run(1.0, epoch=2)  # same epoch: the arm goes on by itself
    assert teleop.state in ("follow", "resuming")
    # gone for a long time: the bridge keeps trying (and reminds) instead of stopping
    arm.gone = True
    run(25.0, epoch=2)
    assert link.lost_since is not None and any("Toujours pas de bras" in s for s in said)
    arm.gone = False
    run(1.5, epoch=2)
    assert link.lost_since is None and teleop.state in ("follow", "resuming")
    assert packet.absolute


class FakeBus:
    """Six position servos as the bridge sees them: a powered motor goes at once to its goal, clamped to its
    calibrated limits; a motor without torque stays where it is, except that a joint let go near the stop it
    rests on (`stops`) falls back on it, as the folded arm does under its own weight. Every move is recorded."""

    def __init__(self, calibration: dict, positions: dict[str, int], stops: dict[str, int] | None = None):
        self.calibration = calibration
        self.stops = dict(stops or {})
        self.position = dict(positions)
        self.goal = dict(positions)
        self.torque = {n: False for n in positions}
        self.trace: list[tuple[dict, dict]] = []  # (positions, torques) after each order

    def _names(self, motors) -> list[str]:
        return list(self.position) if motors is None else [motors] if isinstance(motors, str) else list(motors)

    def _settle(self) -> None:
        for name, on in self.torque.items():
            if on:
                c = self.calibration[name]
                self.position[name] = min(c.range_max, max(c.range_min, int(round(self.goal[name]))))
            elif name in self.stops and abs(self.position[name] - self.stops[name]) < 150:
                self.position[name] = self.stops[name]
        self.trace.append((dict(self.position), dict(self.torque)))

    def sync_read(self, register, normalize=False, num_retry=0):
        return dict(self.position) if register == "Present_Position" else {n: 0 for n in self.position}

    def write(self, register, name, value, normalize=True, num_retry=0):
        if register == "Goal_Position":
            self.goal[name] = value
            self._settle()

    def sync_write(self, register, values, normalize=True):
        assert register == "Goal_Position"
        self.goal.update(values)
        self._settle()

    def enable_torque(self, motors=None, num_retry=0):
        for name in self._names(motors):
            self.torque[name] = True
        self._settle()

    def disable_torque(self, motors=None, num_retry=0):
        for name in self._names(motors):
            self.torque[name] = False
        self._settle()


def real_arm_at_rest() -> tuple[RealArm, FakeBus]:
    """The bridge's own RealArm, on simulated motors that have the calibration of the real arm, lying at rest."""
    calibration = {n: SimpleNamespace(homing_offset=0, range_min=lo, range_max=hi) for n, (lo, hi) in REAL_RANGES.items()}
    arm = RealArm.__new__(RealArm)
    arm.device = SimpleNamespace(calibration=calibration, calibration_fpath="test")
    arm.bus = FakeBus(calibration, REAL_REST, {"shoulder_lift": REAL_REST["shoulder_lift"]})
    arm.port, arm.free = "TEST", set()
    return arm, arm.bus


def yes(prompt: str) -> str:
    """Enter to start each move, "o" to each yes/no question."""
    return "o" if "[o/n]" in prompt else ""


@contextlib.contextmanager
def fast_clock(answer=yes):
    """Run the bridge's timed moves without waiting, answer its questions, keep its messages."""
    clock = {"t": 0.0}

    def sleep(seconds):
        clock["t"] += seconds

    said = io.StringIO()
    real_time, real_input = so101_bridge.time, builtins.input
    so101_bridge.time = SimpleNamespace(perf_counter=lambda: clock["t"], sleep=sleep, strftime=time.strftime)
    builtins.input = lambda prompt="": print(prompt) or answer(prompt)
    try:
        with contextlib.redirect_stdout(said):
            yield said
    finally:
        so101_bridge.time, builtins.input = real_time, real_input


def tip_heights(alignment: Alignment, bus: FakeBus) -> np.ndarray:
    return np.array([kin.forward(alignment.from_ticks(position)[0])[0][2] for position, _ in bus.trace])


def test_align_writes_the_zeros_of_the_real_arm():
    folder = Path(tempfile.mkdtemp())
    path = folder / "so101_alignment_test.json"
    arm, bus = real_arm_at_rest()
    bus.position = {**REAL_REST, "shoulder_lift": 1500}  # wherever the user holds it when the program starts

    def answer(prompt: str) -> str:  # the user puts the arm where each step asks, then presses Enter
        if "dans cette pose" in prompt:
            bus.position.update({n: int(t) for n, t in REAL_SQUARE.items()})
        elif "posé au repos" in prompt:
            bus.position.update(REAL_REST)
        elif "FERME" in prompt:
            bus.position["gripper"] = 1907
        elif "OUVRE" in prompt:
            bus.position["gripper"] = 3370
        return ""

    with fast_clock(answer) as said:
        run_align(arm, path)
    saved, text = json.loads(path.read_text()), said.getvalue()
    assert saved["zero_ticks"] == REAL_ZERO and saved["sign"] == {n: 1 for n in kin.ARM_JOINTS}
    assert (saved["gripper_closed"], saved["gripper_open"]) == (1907, 3370) and saved["checked"] is None
    assert saved["square_ticks"] == REAL_SQUARE and not any(bus.torque.values())
    assert "milieu de sa course" in text and "cohérent avec une pince posée sur la table" in text
    assert "--where" in text and "--check" in text and "à l'envers" not in text
    # The file it wrote is the one the bridge then loads, and it still has to pass --check.
    loaded = Alignment.load(arm.calibration, path)
    assert loaded.checked is None and np.allclose(loaded.limits, real_alignment().limits)
    # An arm that was not put to rest at step 2 is not guessed at.
    bus.position = dict(REAL_REST)

    def lazy(prompt: str) -> str:
        if "dans cette pose" in prompt:
            bus.position.update({n: int(t) for n, t in REAL_SQUARE.items()})
        return ""

    with fast_clock(lazy):
        try:
            run_align(arm, path)
            raise AssertionError("accepted")
        except BridgeError as e:
            assert "repos" in str(e)
    for f in folder.iterdir():
        f.unlink()
    folder.rmdir()


def test_first_moves_of_the_real_arm_stay_above_the_table():
    alignment = real_alignment()
    arm, bus = real_arm_at_rest()
    settings = Settings()
    with fast_clock() as said:
        arm.prepare()
        rest = arm.hold()
        # The shoulder rests 4 deg beyond its calibrated range: powered there, its motor would go to its limit at
        # once and press the gripper 6 mm into the table. It stays free, the five others hold, nothing has moved.
        assert rest == REAL_REST and bus.position == REAL_REST and arm.free == {"shoulder_lift"}
        assert bus.torque == {n: n != "shoulder_lift" for n in MOTORS} and "reste libre" in said.getvalue()
        pressed = alignment.from_ticks({**REAL_REST, "shoulder_lift": REAL_RANGES["shoulder_lift"][0]})[0]
        assert kin.forward(pressed)[0][2] < -0.004
        teleop = Teleop(settings, alignment.limits, *alignment.from_ticks(rest))
        ready = alignment.to_ticks(teleop.ready, teleop.grip)
        rise = plan_rise(alignment, rest, ready, settings.min_z)
        reached: list[dict[str, int]] = []
        glide_path(arm, rise, settings.home_speed, "Montée", reached)
        assert bus.position == ready and all(bus.torque.values()) and not arm.free
        heights = tip_heights(alignment, bus)
        assert heights.min() > -0.001, heights.min()  # never into the table
        powered_at = next(position for position, torque in bus.trace if torque["shoulder_lift"])
        assert kin.forward(alignment.from_ticks(powered_at)[0])[0][2] > 0.008  # the gripper had already left the table
        assert all(lo <= position[n] <= hi or not torque[n] for position, torque in bus.trace
                   for n, (lo, hi) in REAL_RANGES.items())  # no motor is ever powered outside its range
        tip, rot, _, _ = kin.forward(alignment.from_ticks(bus.position)[0])
        assert np.linalg.norm(tip - kin.forward(kin.READY)[0]) < 0.003 and abs(approach_tilt(rot) - 45) < 1

        # A session, then the way back: start pose, then down along the same path. The shoulder is let go just
        # before its limit and settles on its stop by itself; the gripper is never pushed into the table.
        teleop.resync(teleop.ready, teleop.grip)
        for _ in range(180):
            arm.write(alignment.to_ticks(*teleop.step(absolute_packet(kin.forward(kin.READY)[0] + [0.06, 0.05, 0.04]), 0.0, DT)))
        assert teleop.state == "follow"
        bus.trace.clear()
        park(arm, alignment, teleop, reached, True, settings.home_speed)
        heights = tip_heights(alignment, bus)
        assert heights.min() > -0.001, heights.min()
        assert arm.free == {"shoulder_lift"} and not bus.torque["shoulder_lift"]
        freed_at = next(position for position, torque in bus.trace if not torque["shoulder_lift"])
        assert kin.forward(alignment.from_ticks(freed_at)[0])[0][2] > 0.005  # let go before the gripper is down
        assert all(abs(bus.position[n] - REAL_REST[n]) <= 2 for n in MOTORS)
        arm.release()
        assert not any(bus.torque.values()) and not arm.free


def test_check_asks_and_is_required_before_teleoperation():
    folder = Path(tempfile.mkdtemp())
    path = folder / "so101_alignment_test.json"
    calibration = {n: SimpleNamespace(homing_offset=7, range_min=lo, range_max=hi) for n, (lo, hi) in REAL_RANGES.items()}
    signature = so101_bridge.calibration_signature(calibration)

    def fresh() -> Alignment:
        a = real_alignment()
        a.signature, a.notes = signature, {"created": "2026-12-08 18:04", "note": "kept"}
        a.save(path)
        return Alignment.load(calibration, path)

    # The whole check on the simulated arm, every answer "yes": the file is marked, with its notes untouched.
    alignment = fresh()
    assert alignment.checked is None and alignment.notes["note"] == "kept"
    arm, bus = real_arm_at_rest()
    with fast_clock() as said:
        run_check(arm, alignment, path, 0.02)
    text = said.getvalue()
    assert "Vérification réussie" in text and "22 cm devant l'axe de la base, 14 cm au-dessus" in text
    for joint in ("wrist_roll", "wrist_flex", "shoulder_pan", "elbow_flex", "shoulder_lift"):
        assert f"{joint} : Entrée" in text and f"Mesuré : {joint}, bougé de" in text
    assert tip_heights(alignment, bus).min() > -0.001 and not any(bus.torque.values())
    saved = json.loads(path.read_text())
    assert saved["checked"] and saved["note"] == "kept" and saved["created"] == "2026-12-08 18:04"
    assert Alignment.load(calibration, path).checked == saved["checked"]

    # The wrist rolled the other way: its direction is fixed in the file, and the check must be passed again.
    alignment = fresh()
    arm, bus = real_arm_at_rest()
    state = {"joint": ""}

    def answer(prompt: str) -> str:
        if ": Entrée pour bouger" in prompt:
            state["joint"] = prompt.split(" :")[0]
        return "n" if "Est-ce bien ce que tu as vu" in prompt and state["joint"] == "wrist_roll" else yes(prompt)

    with fast_clock(answer) as said:
        run_check(arm, alignment, path, 0.02)
    saved = json.loads(path.read_text())
    assert saved["sign"]["wrist_roll"] == -1 and saved["sign"]["shoulder_pan"] == 1 and saved["checked"] is None
    assert "Relance --check" in said.getvalue() and not any(bus.torque.values())

    # Tapping Enter through the questions is not an answer: the question comes back until it gets o or n.
    replies = iter(["", "ok", "O"])
    with fast_clock(lambda prompt: next(replies)) as said:
        assert confirmed("  Vu ?") is True
    assert said.getvalue().count("Réponds o (oui) ou n (non)") == 2
    with fast_clock(lambda prompt: "n"):
        assert confirmed("  Vu ?") is False

    # The verdicts one by one.
    with contextlib.redirect_stdout(io.StringIO()) as said:
        alignment = fresh()
        assert not check_verdict(alignment, path, True, [], False) and json.loads(path.read_text())["checked"] is None
        assert "zéros" in said.getvalue()
        alignment = fresh()
        assert not check_verdict(alignment, path, False, ["elbow_flex"], False) and "--align" in said.getvalue()
        assert json.loads(path.read_text())["sign"]["elbow_flex"] == 1  # the resting pose decides that one, not a guess
        alignment = fresh()
        assert not check_verdict(alignment, path, False, [], True)
        saved = json.loads(path.read_text())
        assert (saved["gripper_closed"], saved["gripper_open"]) == (3370, 1907) and saved["checked"] is None
        alignment = fresh()
        assert check_verdict(alignment, path, False, [], False) and json.loads(path.read_text())["checked"]
    # Without the mark the bridge refuses to drive the arm, and says what to run.
    assert real_alignment().checked is None and Alignment.nominal().checked
    for f in folder.iterdir():
        f.unlink()
    folder.rmdir()


def test_speed_slider_slows_the_joints():
    raw = json.loads(make_packet(1, 1, "right", [0.3, -0.2, 1.0], READY_PITCH, 0, 1.0))
    assert parse_packet(json.dumps(raw).encode()).speed == 1.0  # the Vision Pro app sends no speed
    for value, expected in ((0.25, 0.25), (0.0, 0.05), (7, 1.0), ("x", None)):
        raw["speed"] = value
        packet = parse_packet(json.dumps(raw).encode())
        assert (packet is None) if expected is None else packet.speed == expected
    teleop = new_teleop()
    raw["speed"] = 0.25
    teleop.step(parse_packet(json.dumps(raw).encode()), 0.0, DT)
    previous = teleop.q.copy()
    for i in range(200):
        raw["hands"][1]["p"] = [0.3, -0.2 + min(i, 60) * 0.004, 1.0 - min(i, 60) * 0.003]  # fast hand move
        teleop.step(parse_packet(json.dumps(raw).encode()), 0.0, DT)
        assert np.abs(teleop.q - previous).max() <= 0.25 * teleop.settings.joint_speed * DT + 1e-9
        previous = teleop.q.copy()


def test_joints_stay_inside_the_arm_limits():
    alignment = Alignment.nominal()
    teleop = new_teleop()
    teleop.step(hand_packet([0, 0, 1.0]), 0.0, DT)
    rng = np.random.default_rng(3)
    position = np.array([0.0, 0.0, 1.0])
    for _ in range(1500):
        position += rng.normal(0, 0.01, 3)
        teleop.step(hand_packet(position, pitch=rng.uniform(-1, 1), roll=rng.uniform(-1, 1)), 0.0, DT)
        assert (teleop.q >= alignment.limits[:, 0] - 1e-9).all() and (teleop.q <= alignment.limits[:, 1] + 1e-9).all()
        assert np.isfinite(teleop.q).all()


def test_pinch_closes_the_gripper_and_missing_pinch_holds():
    teleop = new_teleop()
    teleop.step(hand_packet([0.3, -0.2, 1.0]), 0.0, DT)
    settle(teleop, hand_packet([0.3, -0.2, 1.0], grip=0.0), steps=60)
    assert teleop.grip < 0.01
    raw = json.loads(make_packet(1, 1, "right", [0.3, -0.2, 1.0], 0, 0, 1.0))
    del raw["hands"][1]["grip"], raw["hands"][1]["closed"]  # fingertips hidden: no pinch information
    for _ in range(60):
        teleop.step(parse_packet(json.dumps(raw).encode()), 0.0, DT)
    assert teleop.grip < 0.01


def test_home_command_goes_back_to_the_start_pose():
    teleop = new_teleop()
    teleop.step(hand_packet([0.3, -0.2, 1.0]), 0.0, DT)
    settle(teleop, hand_packet([0.36, -0.15, 1.05]))
    assert np.abs(teleop.q - kin.READY).max() > 0.05
    for _ in range(600):
        teleop.step(hand_packet([0.36, -0.15, 1.05], active=False, home=True), 0.0, DT)
    assert teleop.state == "wait" and np.allclose(teleop.q, teleop.ready, atol=1e-6)


def test_return_to_start_never_dips_under_the_table():
    alignment = Alignment.nominal()
    rng = np.random.default_rng(7)
    checked = arrived = 0
    while checked < 40:
        q = rng.uniform(alignment.limits[:, 0], alignment.limits[:, 1])
        start_z = kin.forward(q)[0][2]
        if start_z < 0.02 or np.linalg.norm(kin.forward(q)[0][:2] - kin.PAN_AXIS_XY) < 0.09:
            continue
        checked += 1
        teleop = Teleop(Settings(), alignment.limits, q, 1.0)
        teleop.go_ready()
        lowest, steps = start_z, 0
        while teleop.state == "home" and steps < 1500:
            teleop.step(None, 9.0, 0.02)
            lowest = min(lowest, kin.forward(teleop.q)[0][2])
            steps += 1
        assert teleop.state == "wait", np.degrees(q)  # it always ends: arrived, or stopped and said so
        if np.allclose(teleop.q, teleop.ready, atol=1e-6):
            arrived += 1
        else:
            assert teleop.note == "pose de départ non atteinte"
        assert lowest >= min(start_z, teleop.settings.min_z) - 0.003, (np.degrees(q).round(0), lowest)
    assert arrived >= 36, arrived  # from random joint poses; from poses reached in teleoperation it always arrives


def test_rise_from_rest_is_checked_against_the_table():
    alignment = Alignment.nominal()
    ready = alignment.to_ticks(kin.READY, 0.0)
    floor = 0.02
    # Two usual resting poses: folded back, and lying forward with the gripper on the table.
    for rest_deg in ([0.0, -95.0, 92.0, 70.0, 0.0], [7.0, 65.0, -69.0, 75.0, 60.0]):
        rest = alignment.to_ticks(np.radians(rest_deg), 0.0)
        path = plan_rise(alignment, rest, ready, floor)
        start_z = kin.forward(alignment.from_ticks(rest)[0])[0][2]
        assert path[0] == rest and path[-1] == ready
        assert lowest_tip(alignment, path) >= min(start_z, floor) - 0.005
    # A pose from which every order tried would hit the table must be refused, not attempted.
    rng = np.random.default_rng(11)
    refused = accepted = 0
    for _ in range(300):
        q = rng.uniform(alignment.limits[:, 0], alignment.limits[:, 1])
        rest = alignment.to_ticks(q, 0.0)
        start_z = kin.forward(alignment.from_ticks(rest)[0])[0][2]
        try:
            path = plan_rise(alignment, rest, ready, floor)
            accepted += 1
            assert lowest_tip(alignment, path) >= min(start_z, floor) - 0.005
        except BridgeError:
            refused += 1
    assert accepted > 100, (accepted, refused)


def test_alignment_maps_angles_to_motor_steps_and_back():
    alignment = Alignment.nominal()
    q = np.radians([10.0, -40.0, 30.0, 50.0, -20.0])
    ticks = alignment.to_ticks(q, 0.5)
    assert ticks["shoulder_pan"] == round(2048 + math.radians(10) * 4096 / (2 * math.pi))
    back, grip = alignment.from_ticks(ticks)
    assert np.abs(back - q).max() < math.radians(0.1) and abs(grip - 0.5) < 0.01
    flipped = Alignment({n: 2048.0 for n in kin.ARM_JOINTS}, {n: -1 for n in kin.ARM_JOINTS}, 3000, 2100,
                        {**alignment.ranges, kin.GRIPPER: (2100, 3000)})
    ticks = flipped.to_ticks(q, 1.0)
    assert ticks["shoulder_pan"] < 2048 and ticks[kin.GRIPPER] == 2100
    assert np.abs(flipped.from_ticks(ticks)[0] - q).max() < math.radians(0.1)


def test_rotation_vector_round_trip():
    rng = np.random.default_rng(5)
    for _ in range(200):
        v = rng.normal(0, 1, 3)
        v *= rng.uniform(0, 3.0) / np.linalg.norm(v)
        assert np.allclose(rotation_vector(rotation_from_vector(v)), v, atol=1e-6)


def test_video_is_asked_at_each_start():
    import so101_bridge as bridge

    assert bridge.wants_video(True, False) is True and bridge.wants_video(False, False) is False
    assert bridge.wants_video(None, True) is False  # --yes: no question, no video
    saved_tty, saved_input = sys.stdin, builtins.input
    try:
        class Keyboard:
            def isatty(self):
                return True

        sys.stdin = Keyboard()
        for answer, expected in (("o", True), ("n", False)):
            builtins.input = lambda prompt, a=answer: a
            assert bridge.wants_video(None, False) is expected
    finally:
        sys.stdin, builtins.input = saved_tty, saved_input
    assert Path(bridge.video_python()).exists()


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
