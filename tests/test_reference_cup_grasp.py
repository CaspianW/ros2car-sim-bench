"""B11 opt-in simulated physical replay; not an autonomous perception test."""
import unittest
import test_c55_digital_twin as baseline


class ReferenceCupGraspTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        baseline.C55DigitalTwinTests.setUpClass()
        cls.base_url = baseline.C55DigitalTwinTests.base_url

    @classmethod
    def tearDownClass(cls):
        baseline.C55DigitalTwinTests.tearDownClass()

    def post(self, path, payload):
        code, body = baseline._http_post_json(self.base_url, path, payload)
        self.assertEqual(code, 200)
        return body

    def move(self, x, y, z):
        return self.post("/api/shadow/step", {
            "cmd_type": "arm", "payload": {"x": x, "y": y, "z": z}, "wait_settle": True})

    def pump(self, on):
        return self.post("/api/shadow/step", {
            "cmd_type": "pump", "payload": {"on": on}, "wait_settle": True})

    def replay(self, gap, enabled, empty=False):
        self.post("/api/scene/c55_random_pick", {
            "seed": 404, "realism_tier": "shadow_twin",
            "block_type": "cube_40", "empty_table": empty, "color": "#007ee1",
            "arm_xy_cmd": [270., 0.], "yaw_deg": 0.,
            "c55_cad_arm_visual": True, "c55_reference_cup_visual": enabled,
        })
        cfg = self.post("/api/scene/config", {"car": {"nut_to_cup_mm": gap}})
        self.assertEqual(cfg["scene_config"]["car"]["nut_to_cup_mm"], gap)
        high = self.move(270., 0., 80.)
        self.assertTrue(high["accepted_by_firmware"])
        self.assertEqual(high["cup_seal_coverage"], 0.0)
        self.assertIsNone(high["attached_block"])
        self.pump(True)
        contact = self.move(270., 0., -6.)
        lifted = self.move(270., 0., 80.)
        if empty:
            self.assertIsNone(contact["attached_block"])
            self.assertEqual(contact["cup_seal_coverage"], 0.0)
            self.assertIsNone(lifted["attached_block"])
        else:
            self.assertGreaterEqual(contact["cup_seal_coverage"], .92)
            self.assertIsNotNone(contact["attached_block"])
            self.assertIsNotNone(lifted["attached_block"])
            code, truth = baseline._http_get_json(self.base_url, "/api/eval/c55_pick_truth")
            self.assertEqual(code, 200)
            self.assertEqual(truth["verdict"], "LIFTED_OK")
            self.move(270., 0., -5.)
        self.pump(False)
        released = self.move(270., 0., 80.)
        self.assertIsNone(released["attached_block"])
        self.assertFalse(released["pump_on"])
        # This only verifies attachment/release outcomes, not physical-world placement.
        return [r["attached_block"] is not None for r in (high, contact, lifted, released)]

    def test_same_gap_positive_and_empty(self):
        for gap in (16., 17., 18.):
            with self.subTest(gap=gap):
                self.assertEqual(self.replay(gap, False), self.replay(gap, True))
        self.assertEqual(self.replay(17., False, empty=True), self.replay(17., True, empty=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
