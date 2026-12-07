#!/usr/bin/env python
"""
Checks of the SO-101 bridge that need neither the robot nor the headset.

    python test_so101.py
"""

from __future__ import annotations

import json
import math

import numpy as np

import so101_kinematics as kin
from fake_vision import make_packet
from so101_bridge import (Alignment, BridgeError, Settings, Teleop, lowest_tip, parse_packet, plan_rise,
                          rotation_from_vector, rotation_vector)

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
