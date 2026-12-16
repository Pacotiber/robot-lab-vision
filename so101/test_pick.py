"""Small hardware-free checks for the one-shot pickup protocol and its stop paths."""
import json
import math
import unittest
from dataclasses import replace

import numpy as np

import so101_bridge as bridge
import so101_kinematics as kin
from so101_pick import PickRequest
from test_so101 import real_alignment


class PickupTests(unittest.TestCase):
    def setUp(self):
        self.pilot = bridge.Teleop(bridge.Settings(simulated=True), real_alignment().limits, kin.READY, 0.)
        self.packet = bridge.Packet(1, 1, False, 1., {}, control_hand="right", pick=PickRequest("scan"))
        self.advance()
        self.ticket = self.pilot.pick.ticket
        self.request = PickRequest("grasp", self.ticket, (0.353, 0., 0.))

    def advance(self, count=1):
        for _ in range(count):
            self.packet.seq += 1
            q = self.pilot.q.copy()
            self.pilot.step(self.packet, 0., 1/60)
            self.assertLessEqual(max(abs(self.pilot.q-q)), math.radians(32) / 60 + 1e-8)
            self.assertGreaterEqual(kin.forward(self.pilot.q)[0][2], self.pilot.settings.min_z)

    def test_select_once_and_release(self):
        self.packet.pick = self.request
        self.advance()
        for _ in range(25):  # re-reading one datagram is never consent to start
            self.pilot.step(self.packet, 0.01, 1/60)
        self.assertEqual(self.pilot.pick.phase, "verify")
        self.advance(600)
        self.assertEqual(self.pilot.pick.phase, "closed")
        self.assertAlmostEqual(self.pilot.grip, self.pilot.pick.CLOSE)
        np.testing.assert_allclose(kin.forward(self.pilot.q)[0], [0.367, 0.014, 0.193], atol=0.002)
        self.packet.pick = PickRequest("release", self.ticket)
        self.advance(60)
        self.assertEqual(self.pilot.pick.phase, "released")
        self.packet.pick = self.request
        self.advance(50)
        self.assertEqual(self.pilot.pick.phase, "released")

    def test_tracking_loss_packet_timeout_and_fault_burn_the_ticket(self):
        for cause in ("stop", "timeout", "fault", "changed"):
            with self.subTest(cause=cause):
                self.setUp()
                self.packet.pick = self.request
                self.advance(110)
                self.assertEqual(self.pilot.pick.phase, "align")
                if cause == "timeout":
                    self.pilot.step(self.packet, 0.31, 1/60)
                elif cause == "fault":
                    self.pilot.fault("test")
                    self.pilot.recover(self.pilot.q, self.pilot.grip)
                else:
                    self.packet.pick = (PickRequest("stop") if cause == "stop" else
                                        replace(self.request, center=(0.358, 0., 0.)))
                    self.advance()
                frozen = self.pilot.q.copy()
                self.packet.pick = self.request
                self.advance(60)
                np.testing.assert_array_equal(self.pilot.q, frozen)
                self.assertFalse(self.pilot.pick.ticket)

    def test_no_motion_without_opt_in_or_for_an_infeasible_target(self):
        self.packet.pick = replace(self.request, center=(0.60, 0., 0.))
        self.advance(90)
        self.assertEqual(self.pilot.pick.reason, "outside")
        np.testing.assert_array_equal(self.pilot.q, kin.READY)
        self.pilot = bridge.Teleop(bridge.Settings(), kin.LIMITS, kin.READY, 0.)
        self.packet.pick = PickRequest("scan")
        self.advance()
        self.assertFalse(self.pilot.pick.ticket)
        self.packet.pick = self.request
        self.advance(90)
        np.testing.assert_array_equal(self.pilot.q, kin.READY)
        self.assertEqual(self.pilot.grip, 0.)

    def test_invalid_or_mixed_commands_are_rejected(self):
        msg = dict(v=1, seq=4, controlHand="right", pick=vars(self.request))
        self.assertEqual(bridge.parse_packet(json.dumps(msg).encode()).pick, self.request)
        for changes in (dict(home=True), dict(absolute=True), dict(armSpan=.5),
                        dict(pick={**msg["pick"], "center": [0.3, float("nan"), 0]}),
                        dict(hands=[dict(active=True, side="right", p=[0, 0, 0], q=[0, 0, 0, 1])])):
            self.assertIsNone(bridge.parse_packet(json.dumps({**msg, **changes}).encode()))


if __name__ == "__main__":
    unittest.main()
