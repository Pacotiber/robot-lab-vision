"""Simulate register readback and exercise the real bridge's motor command path."""
import math
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

import so101_bridge as bridge
import so101_kinematics as kin


class ServoBus:
    def __init__(self, ticks):
        self.registers = {
            "Present_Position": dict(ticks),
            "Present_Load": dict.fromkeys(ticks, 0),
            "Status": dict.fromkeys(ticks, 0),
            "Overload_Torque": {name: 25 if name == kin.GRIPPER else 80 for name in ticks},
        }
        self.writes = []

    def sync_read(self, register, **kwargs):
        return self.registers[register].copy()

    def sync_write(self, register, goals, **kwargs):
        assert register == "Goal_Position"
        self.writes.append(goals.copy())
        self.registers["Present_Position"].update(goals)


class LoadTests(unittest.TestCase):
    def setUp(self):
        alignment = bridge.Alignment.nominal()
        arm = bridge.RealArm.__new__(bridge.RealArm)
        self.bus = arm.bus = ServoBus(alignment.to_ticks(kin.READY, 1))
        arm.free, arm.overload_limits = set(), None
        arm.last_load_at, arm.load_scales = -math.inf, (1., 1.)
        arm.device = SimpleNamespace(calibration={k: SimpleNamespace(range_min=a, range_max=b)
                                                   for k, (a, b) in alignment.ranges.items()})
        self.pilot = bridge.Teleop(bridge.Settings(), alignment.limits, kin.READY, 1)
        self.link = bridge.ArmLink(arm, alignment, self.pilot, say=lambda *args, **kwargs: None)
        self.hand = bridge.Hand(np.array([0.25, 0., 0.3]), kin.forward(kin.READY)[1], 1., False)
        self.packet = bridge.Packet(0, 3, False, 1., {"right": self.hand}, control_hand="right",
                                    arm_span=.4, headset_filter=True, tracking_gap_count=0)
        self.now = 0.
        self.run_ticks(10)

    def run_ticks(self, count):
        for _ in range(count):
            self.now += .02
            self.packet = replace(self.packet, seq=self.packet.seq + 1)
            self.link.step(*self.pilot.step(self.packet, 0., .02), self.now)

    def test_gripper_speed_is_independent_and_still_slows_under_load(self):
        self.packet = replace(self.packet, speed=0.1, gripper_speed=1.0)
        self.hand.grip = 0.
        self.run_ticks(13)  # 260 ms with the arm at 10%
        self.assertAlmostEqual(self.pilot.grip, 0.)
        self.packet = replace(self.packet, gripper_speed=0.5)
        self.hand.grip = 1.
        self.run_ticks(5)
        self.assertAlmostEqual(self.pilot.grip, 0.2)
        self.bus.registers["Present_Load"]["gripper"] = 240
        self.run_ticks(6)
        before = self.pilot.grip
        self.run_ticks(5)
        self.assertAlmostEqual(self.pilot.grip - before, 0.05)

    def test_effort_softens_motion_and_keeps_following(self):
        self.bus.registers["Present_Load"]["shoulder_lift"] = (1 << 10) | 680
        self.hand.position = self.hand.position + [0.08, 0.03, 0.]
        self.run_ticks(30)
        self.assertAlmostEqual(self.pilot.arm_load_scale, .5)
        self.assertEqual(self.pilot.gripper_load_scale, 1)
        self.assertEqual(self.pilot.state, "follow")
        self.assertGreater(np.linalg.norm(self.pilot.q - kin.READY), .015)
        self.bus.registers["Present_Load"]["shoulder_lift"] = 0
        self.bus.registers["Present_Load"]["gripper"] = 240
        self.run_ticks(10)
        self.assertEqual((self.pilot.arm_load_scale, self.pilot.gripper_load_scale), (1, .25))

    def test_brief_overload_retries_from_encoder_pose_then_latches_on_recurrence(self):
        self.bus.registers["Status"]["elbow_flex"] = 32
        self.run_ticks(6)
        self.assertEqual(self.pilot.state, "relieving")
        writes = len(self.bus.writes)
        self.hand.position = self.hand.position + [0.05, 0.04, 0.]
        self.run_ticks(7)
        self.assertEqual(len(self.bus.writes), writes)
        self.bus.registers["Status"]["elbow_flex"] = 0
        ticks = self.bus.registers["Present_Position"]
        ticks["elbow_flex"] += 30  # physical joint settled while the command was being held
        measured, _ = self.link.alignment.from_ticks(ticks)
        for _ in range(25):
            self.run_ticks(1)
            if self.pilot.state == "hold":
                break
        np.testing.assert_allclose(self.pilot.q, measured)
        self.assertEqual(len(self.bus.writes), writes)
        self.run_ticks(40)
        self.assertEqual(self.pilot.state, "follow")  # same epoch, no Start/reclutch
        self.assertGreater(np.linalg.norm(self.pilot.q - measured), math.radians(1))
        self.bus.registers["Status"]["elbow_flex"] = 32
        self.run_ticks(6)
        self.assertEqual(self.pilot.state, "fault")

    def test_persistent_mixed_and_unknown_alarms_require_fault_handling(self):
        self.bus.registers["Status"]["shoulder_lift"] = 32
        self.run_ticks(65)
        self.assertEqual(self.pilot.state, "fault")
        for status in (8, 4 | 32, 2, 0x80):  # 1 alone (input voltage) only slows down, see below
            self.setUp()
            self.bus.registers["Status"]["shoulder_lift"] = status
            self.run_ticks(6)
            self.assertEqual(self.pilot.state, "fault")
            self.assertNotIn("shoulder_lift", self.bus.writes[-1])

    def test_low_voltage_slows_down_and_keeps_following(self):
        self.bus.registers["Status"]["shoulder_lift"] = 1  # input voltage out of range: the motor still works
        self.hand.position = self.hand.position + [0.05, 0.03, 0.]
        writes = len(self.bus.writes)
        self.run_ticks(20)
        self.assertEqual(self.pilot.state, "follow")
        self.assertLessEqual(self.pilot.arm_load_scale, bridge.ArmLink.SAG_SPEED + 1e-6)
        self.assertGreater(len(self.bus.writes), writes)  # goals keep going out
        self.bus.registers["Status"]["shoulder_lift"] = 0
        self.run_ticks(int(bridge.ArmLink.SAG_RECOVERY / .02) + 5)
        self.assertEqual((self.pilot.state, self.pilot.arm_load_scale), ("follow", 1))

    def test_pause_during_relief_does_not_resume_an_old_goal(self):
        self.bus.registers["Status"]["gripper"] = 32
        self.run_ticks(6)
        self.packet = replace(self.packet, hands={}, tracking_gap_count=None, epoch=4)
        self.bus.registers["Status"]["gripper"] = 0
        frozen = self.bus.registers["Present_Position"].copy()
        self.run_ticks(40)
        self.assertEqual(self.pilot.state, "wait")
        self.assertEqual(self.bus.registers["Present_Position"], frozen)

    def test_gripper_stops_on_an_object_instead_of_pushing_until_overload(self):
        alignment, bus = self.link.alignment, self.bus
        span = alignment.gripper_open - alignment.gripper_closed
        object_tick = round(alignment.gripper_closed + 0.4 * span)  # the jaws meet the object at 40 % opening
        write = bus.sync_write

        def squeezing(register, goals, **kwargs):  # the jaws stop on the object; effort = P x error, as on the servo
            write(register, goals, **kwargs)
            goal = goals["gripper"]
            blocked = (goal - object_tick) * (1 if span > 0 else -1) < 0
            real = object_tick if blocked else goal
            bus.registers["Present_Position"]["gripper"] = real
            bus.registers["Present_Load"]["gripper"] = min(1000, 4 * abs(goal - real))

        bus.sync_write = squeezing
        self.hand.grip = 0.  # the hand pinches fully
        self.run_ticks(100)
        self.assertEqual(self.pilot.state, "follow")
        self.assertIsNotNone(self.pilot.grip_hold)
        self.assertLess(0.4 - self.pilot.grip, 0.08)  # the goal stays next to the object, not at 0 %
        load = bus.registers["Present_Load"]["gripper"] / 250  # 250 = overload threshold of the gripper
        self.assertGreater(load, 0.3)  # still squeezing
        self.assertLess(load, bridge.ArmLink.GRIP_EASE + 0.1)  # but far from the overload
        self.hand.grip = 0.35  # barely more open than the hold: the object is kept
        self.run_ticks(20)
        self.assertIsNotNone(self.pilot.grip_hold)
        self.hand.grip = 1.  # the hand opens: let go
        self.run_ticks(40)
        self.assertIsNone(self.pilot.grip_hold)
        self.assertAlmostEqual(self.pilot.grip, 1.)

    def test_gripper_closing_freely_is_not_taken_for_a_grasp(self):
        bus, write = self.bus, self.bus.sync_write

        def lagging(register, goals, **kwargs):  # the jaws follow with a lag, so the drive is high while they move
            write(register, goals, **kwargs)
            bus.registers["Present_Load"]["gripper"] = 200

        bus.sync_write = lagging
        self.hand.grip = 0.
        self.run_ticks(150)
        self.assertIsNone(self.pilot.grip_hold)
        self.assertLess(self.pilot.grip, 0.02)  # it did close


if __name__ == "__main__":
    unittest.main()
