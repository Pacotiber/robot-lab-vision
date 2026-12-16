"""Exercise the Vision Pro hand-loss protocol on the same kinematics used by the physical bridge."""
import math
import unittest
from dataclasses import replace

import numpy as np

import so101_bridge as bridge
import so101_kinematics as kin
from test_so101 import real_alignment


class TrackingRecoveryTests(unittest.TestCase):
    dt = 1 / 60

    def setUp(self):
        self.pilot = bridge.Teleop(bridge.Settings(), bridge.Alignment.nominal().limits, kin.READY, 0)
        self.start, self.rotation, _, _ = kin.forward(kin.READY)
        self.hand = bridge.Hand(np.array([0.3, 0., 1.]), self.rotation, 0., True)
        self.packet = bridge.Packet(0, 3, False, 1, {}, control_hand="right", arm_span=0.45,
                                    headset_filter=True, tracking_gap_count=0)

    def send(self, hand, gap=0, epoch=3, frames=1):
        for _ in range(frames):
            self.packet = replace(self.packet, seq=self.packet.seq + 1, epoch=epoch, tracking_gap_count=gap,
                                  hands={"right": hand} if hand is not None else {})
            before = self.pilot.q.copy()
            self.pilot.step(self.packet, 0., self.dt)
            self.assertLessEqual(max(abs(self.pilot.q - before)), self.pilot.speed_limit(self.packet) * self.dt + 1e-8)

    def pose(self, yaw, pitch, roll):
        return replace(self.hand, rotation=kin.rotation_from_euler_zyx(*np.radians([yaw, pitch, roll])))

    def test_start_and_reengagement_align_gradually_without_a_tip_jump(self):
        self.pilot = bridge.Teleop(bridge.Settings(pilot_speed=math.radians(270)), real_alignment().limits,
                                  kin.READY, 1)
        for epoch, pose in enumerate([(0, 45, 55), (20, 35, -25), (60, 45, -60), (0, 0, 180), (90, 90, 80)]):
            with self.subTest(pose=pose):
                initial = self.pilot.q.copy()
                hand = replace(self.pose(*pose), grip=1.)
                self.send(hand, epoch=epoch)
                np.testing.assert_array_equal(self.pilot.q, initial)
                self.send(hand, epoch=epoch, frames=2)
                self.assertLess(max(abs(self.pilot.q - initial)), math.radians(1))
                for _ in range(120):
                    self.send(hand, epoch=epoch)
                    p, rot, _, _ = kin.forward(self.pilot.q)
                    self.assertLess(np.linalg.norm(p - self.start), 0.002)
                    self.assertGreater((bridge.rot_z(self.pilot.q[0]) @ rot)[0, 0], 0)
                if epoch < 2:  # Both angles are reachable at this tip position.
                    self.assertGreater(abs(rot[:, 2] @ hand.rotation[:, 2]), math.cos(math.radians(1)))

    def test_gap_preserves_translation_and_recovers_the_actual_jaw_line(self):
        self.send(self.pose(0, 45, 55), frames=90)
        held = self.pilot.q.copy()
        self.send(None, gap=1, frames=12)
        moved = replace(self.pose(15, 35, -45), position=self.hand.position + [0.02, 0.04, 0.01])
        self.send(moved, gap=1)
        np.testing.assert_array_equal(self.pilot.q, held)
        self.send(moved, gap=1, frames=90)
        p, rot, _, _ = kin.forward(self.pilot.q)
        expected = self.start + (moved.position - self.hand.position) * self.pilot.forward_travel / self.packet.arm_span
        np.testing.assert_allclose(p, expected, atol=0.002)
        self.assertGreater(abs(rot[:, 2] @ moved.rotation[:, 2]), math.cos(math.radians(1)))

    def test_vertical_fingers_follow_roll_and_a_reversed_line_does_not_flip(self):
        self.send(self.pose(0, 89, 0), frames=100)
        initial = self.pilot.q.copy()
        for roll in range(1, 61):
            self.send(self.pose(0, 89, roll))
        self.assertGreater(initial[4] - self.pilot.q[4], math.radians(50))
        turned = self.pilot.q.copy()
        self.send(self.pose(0, 89, 240), frames=20)  # same line, opposite direction
        np.testing.assert_allclose(self.pilot.q, turned, atol=0.005)
        for roll in range(60, 106):
            self.send(self.pose(0, 89, roll))
        for roll in range(105, -1, -1):
            self.send(self.pose(0, 89, roll))
        self.send(self.pose(0, 89, 0), frames=30)
        np.testing.assert_allclose(self.pilot.q, initial, atol=0.005)

    def test_switch_wrist_reference_without_moving_the_tip(self):
        hand = replace(self.pose(0, 40, 35), wrist_mode="forearm", wrist_angle=math.radians(25))
        self.send(hand, frames=100)
        self.assertAlmostEqual(math.degrees(self.pilot.q[3]), 25, delta=0.3)
        self.send(replace(hand, wrist_angle=None), frames=10)
        self.assertAlmostEqual(math.degrees(self.pilot.q[3]), 25, delta=0.3)
        before = self.pilot.q.copy()
        hand = replace(hand, wrist_mode="table", wrist_angle=math.radians(40))
        self.send(hand)
        np.testing.assert_allclose(self.pilot.q, before, atol=0.005)
        self.send(hand, frames=90)
        p, rot, _, _ = kin.forward(self.pilot.q)
        self.assertAlmostEqual(math.degrees(math.asin(-rot[2, 0])), 40, delta=0.3)
        self.assertGreater(abs(rot[:, 2] @ hand.rotation[:, 2]), math.cos(math.radians(1)))
        np.testing.assert_allclose(p, self.start, atol=0.002)

    def test_floor_overtravel_releases_and_neutral_stays_fixed(self):
        hand = replace(self.pose(0, 45, 0), grip=1., wrist_mode="table", wrist_angle=math.radians(45))
        self.send(hand, frames=90)
        heights = []
        for dz in (-0.45, -0.35, 0.):
            self.send(replace(hand, position=hand.position + [0, 0, dz]), frames=120)
            p, r, _, _ = kin.forward(self.pilot.q)
            self.assertGreaterEqual(p[2] + kin.jaw_bottom(r, self.pilot.grip), 0.0049)
            heights.append(p[2])
        self.assertGreater(heights[1] - heights[0], 0.020)
        self.assertAlmostEqual(heights[-1], self.start[2], delta=0.001)

    def test_palm_carries_roll_when_the_finger_line_points_at_the_tool(self):
        hand = replace(self.pose(0, 45, 0), wrist_mode="table", wrist_angle=math.radians(45), palm=np.eye(3))
        self.send(hand, frames=80)
        for roll in range(1, 61):
            edge = self.pose(0, 135, 0).rotation
            palm = self.pose(0, 0, roll).rotation
            self.send(replace(hand, rotation=edge, palm=palm))
        self.assertAlmostEqual(math.degrees(kin.READY[4] - self.pilot.q[4]), 60, delta=2)

    def test_turning_past_a_stop_does_not_command_a_half_turn(self):
        self.pilot = bridge.Teleop(bridge.Settings(pilot_speed=math.radians(270)), real_alignment().limits,
                                  kin.READY, 1)
        def rotate(angle):
            return replace(self.pose(0, 35, angle), wrist_mode="table", wrist_angle=math.radians(35), grip=1.)
        self.send(rotate(-70), frames=90)
        initial = self.pilot.q.copy()
        for angle in range(-70, -151, -1):
            self.send(rotate(angle))
        limit = self.pilot.q[4]
        self.assertGreater(limit, initial[4])
        for angle in range(-150, -130):
            self.send(rotate(angle))
        self.assertLess(self.pilot.q[4], limit - math.radians(1))
        for angle in range(-130, -69):
            self.send(rotate(angle))
        self.send(rotate(-70), frames=60)
        np.testing.assert_allclose(self.pilot.q, initial, atol=math.radians(1.0))

    def test_return_with_closed_gripper_uses_original_mapping(self):
        self.send(self.hand, frames=3)
        delta = np.array([0.04, 0.17, 0.015])
        target = replace(self.hand, position=self.hand.position + delta)
        self.send(None, gap=1, frames=6)
        np.testing.assert_array_equal(self.pilot.q, kin.READY)
        self.send(target, gap=1, frames=5)
        midway = kin.forward(self.pilot.q)[0]
        self.assertEqual(self.pilot.state, "resuming")
        self.assertLess(np.linalg.norm(midway - self.start),
                        0.5 * np.linalg.norm(delta) * self.pilot.forward_travel / self.packet.arm_span)
        # Lose tracking again halfway through the blend and return elsewhere with both fingertips hidden.
        held = self.pilot.q.copy()
        self.send(None, gap=2, frames=120)
        np.testing.assert_array_equal(self.pilot.q, held)
        self.assertEqual(self.pilot.state, "hold")
        delta = np.array([0.06, -0.07, 0.03])
        target = replace(self.hand, position=self.hand.position + delta, grip=None, closed=None)
        self.send(target, gap=2, frames=170)
        np.testing.assert_allclose(kin.forward(self.pilot.q)[0],
                                   self.start + delta * self.pilot.forward_travel / self.packet.arm_span, atol=0.003)
        self.assertEqual(self.pilot.state, "follow")
        self.assertEqual(self.pilot.grip, 0.)

    def test_missed_hold_datagram_outlier_and_explicit_pause(self):
        self.send(self.hand)
        distant = replace(self.hand, position=self.hand.position + [0.03, 0.17, 0.02])
        # Only the later active packet reaches the bridge. Its loss counter carries the interruption.
        self.send(distant, gap=1)
        for age in (0.02, 0.04, 0.07):
            self.pilot.step(self.packet, age, self.dt)
        np.testing.assert_array_equal(self.pilot.q, kin.READY)  # one wild datagram is never its own confirmation
        self.send(distant, gap=1, frames=180)
        self.assertGreater(np.linalg.norm(kin.forward(self.pilot.q)[0] - self.start), 0.06)
        held = self.pilot.q.copy()
        self.send(None, gap=None, epoch=4)
        self.send(self.hand, gap=0, epoch=5)
        np.testing.assert_array_equal(self.pilot.q, held)
        self.pilot.step(self.packet, self.pilot.settings.timeout + 1, self.dt)
        self.assertEqual(self.pilot.state, "wait")

    def test_rotation_and_grip_blend(self):
        axis = np.array([1., -1., 0.]) / np.sqrt(2)
        target = bridge.rotation_from_vector(np.pi * axis)
        blend = bridge.ResumeBlend(np.zeros(3), np.eye(3), 0.)
        p, r, g, done = blend.toward(np.ones(3), target, 1., 0.1)
        np.testing.assert_allclose(p, np.full(3, 0.5))
        np.testing.assert_allclose(r @ r, target, atol=1e-7)
        self.assertEqual((g, done), (0.5, False))
        _, r, g, done = blend.toward(np.ones(3), target, None, 0.1)
        np.testing.assert_allclose(r, target, atol=1e-7)
        self.assertEqual((g, done), (None, True))


if __name__ == "__main__":
    unittest.main()
