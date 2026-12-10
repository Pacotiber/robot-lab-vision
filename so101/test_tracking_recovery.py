"""Exercise the Vision Pro hand-loss protocol on the same kinematics used by the physical bridge."""
import unittest
from dataclasses import replace

import numpy as np

import so101_bridge as bridge
import so101_kinematics as kin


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
