"""Check compiled dimensions and published scene identity on synthetic data."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scene_presets as sp
import sim_engine as se

FLAG = "c55_reference_cup_visual"
GAP = "nut_to_cup_mm"
PRESET = "c55_twin_31deg"


class SceneIntegrity(unittest.TestCase):
    def setUp(self):
        self.e = se.SimEngine(preset=PRESET, headless=True)
        self.ctx = {"_renderer": se._PersistentOffscreenRenderer()}
        self.addCleanup(self.ctx["_renderer"].close)
        self.e._init_context(self.ctx, self.e._scene_config)

    def run_cmd(self, kind, *args):
        box = {}
        self.e._enqueue_cmd(kind, (*args, box))
        self.e._drain_commands(self.ctx)
        self.assertNotIn("error", box)
        self.e._render_and_publish(self.ctx, fps=20., force_perceive=True)
        return self.e.get_c55_pick_truth()

    def gap(self, expected):
        d = self.ctx["data"]
        mm = (d.site("nut_bottom_site").xpos[2] - d.site("cup_mouth_site").xpos[2])*1000
        gap = self.e.export_scene_config()["car"][GAP]
        print("expected/config/compiled", expected, gap, round(mm, 4))
        self.assertEqual(expected, gap)
        self.assertAlmostEqual(expected, mm, delta=.02)

    def test_gaps(self):
        self.gap(14)
        self.run_cmd("update_config", {"car": {FLAG: True}})
        self.gap(17)
        for value in (16, 18, 14):
            with self.subTest(value=value):
                self.run_cmd("load_preset", PRESET, 2026)
                self.run_cmd("update_config", {"car": {GAP: value}})
                self.run_cmd("update_config", {"car": {FLAG: True}})
                self.gap(value)
                self.run_cmd("update_config", {"car": {FLAG: False}})
                exported = json.loads(json.dumps(self.e.export_scene_config()))
                self.run_cmd("import_config", exported, None)
                self.run_cmd("update_config", {"car": {FLAG: True}})
                self.gap(value)
                self.run_cmd("update_config", {"car": {FLAG: False}})
                self.run_cmd("update_config", {"car": {FLAG: True, GAP: value}})
                self.gap(value)

    def test_explicit_default_preserves_runtime(self):
        self.run_cmd("c55_random_pick", {"seed": 511, "block_type": "cube_40"})
        model, data = self.ctx["model"], self.ctx["data"]
        block_x = model.joint("j_block_0").qposadr[0]
        data.qpos[block_x] += .012
        data.time = .656
        self.ctx["arm_cmd_xyz"] = [260, 0, 90]
        self.ctx["pump_on"] = True
        se.mujoco.mj_forward(model, data)
        before = data.qpos.copy()
        for partial in ({"car": {GAP: 14}}, {"car": {GAP: 14}}):
            self.run_cmd("update_config", partial)
            self.assertIs(self.ctx["model"], model)
            self.assertIs(self.ctx["data"], data)
            self.assertTrue((before == data.qpos).all())
            state = self.e.get_state()
            self.assertEqual(state["sim_time_s"], .656)
            self.assertEqual(state["arm_cmd_xyz"], [260, 0, 90])
            self.assertTrue(state["pump_on"])
            for cfg in (state["scene_config"], self.e.export_scene_config()):
                self.assertNotIn("nut_to_cup_default_mm", cfg["car"])
        self.run_cmd("update_config", {"car": {FLAG: True}})
        self.assertIsNot(self.ctx["model"], model)
        self.gap(14)
        model = self.ctx["model"]
        self.run_cmd("update_config", {"car": {GAP: 16}})
        self.assertIsNot(self.ctx["model"], model)
        self.gap(16)

    def test_default_with_camera_patch(self):
        model = self.ctx["model"]
        self.run_cmd("update_config", {"car": {GAP: 14}, "camera_pitch_deg": 27})
        self.assertIs(self.ctx["model"], model)
        self.assertEqual(self.ctx["cfg"]["camera_pitch_deg"], 27)
        self.run_cmd("update_config", {"car": {FLAG: True}})
        self.gap(14)

    def test_random(self):
        for name in ("", "c55_trial20_replay", "c55_yellow50_green30"):
            with self.subTest(preset=name):
                self.run_cmd("c55_random_pick", {"preset": name, GAP: 18, FLAG: True})
                self.gap(18)

    def check_scene(self, t, seed, generated, size):
        state = self.e.get_state()
        seeds = (state["seed"], self.e.export_scene_config()["seed"],
                 state["scene_config"]["seed"], t.get("episode_seed"))
        origin = (t["spawn_meta"] or {}).get("seed")
        print("episode seeds / generation / pitch / center / top", seeds, origin,
              t["camera_pitch_deg"], t.get("block_center_world_m"), t.get("block_top_z_m"))
        with self.subTest(seeds=seeds, origin=origin):
            self.assertEqual(origin, generated)
            self.assertEqual(seeds, (seed,)*4)
        self.assertEqual(t["has_block"], bool(size))
        if size:
            bid = self.ctx["blocks"][0]["body_id"]
            z = self.ctx["data"].xpos[bid, 2]
            with self.subTest(z=z):
                self.assertAlmostEqual(t["block_top_z_m"], z + size/2000, delta=1e-5)
                self.assertAlmostEqual(t["block_center_world_m"][2], z, delta=1e-5)

    def test_origin(self):
        for empty in (False, True):
            params = dict(seed=2026, camera_pitch_deg=28, block_type="cube_40")
            self.check_scene(self.run_cmd("c55_random_pick", params), 2026, 2026, 40)
            self.check_scene(self.run_cmd("reset_scene", 938), 938, 2026, 40)
            cfg, _ = sp.build_c55_random_pick_config(dict(
                seed=934, camera_pitch_deg=23, block_type="cube_30", empty_table=empty))
            t = self.run_cmd("import_config", cfg, None)
            self.assertEqual(t["camera_pitch_deg"], 23)
            self.check_scene(t, 934, None, 0 if empty else 30)
            self.check_scene(self.run_cmd("reset_scene", 938), 938, None, 0 if empty else 30)
        self.run_cmd("c55_random_pick", params)
        self.assertIsNone(self.run_cmd("update_config", {"blocks": []})["spawn_meta"])
        self.check_scene(self.run_cmd("reset_scene", 938), 938, 2026, 40)
        self.assertIsNone(self.run_cmd("load_preset", PRESET, 932)["spawn_meta"])


if __name__ == "__main__":
    unittest.main()
