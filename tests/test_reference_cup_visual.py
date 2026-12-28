"""B11 opt-in reference cup: geometry, exact physical invariants and simulated grasp replay."""
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_builder as mb
import scene_presets as sp
import sim_engine as se

FLAG = "c55_reference_cup_visual"


def build_pair(gap, **arm_flags):
    base = sp.get_preset("c55_twin_31deg", seed=2026)
    base = sp.normalize_scene_config({"car": {"nut_to_cup_mm": gap, **arm_flags}}, base=base)
    on = sp.normalize_scene_config({"car": {FLAG: True, "nut_to_cup_mm": gap}}, base=base)
    return base, on


def compile_scene(cfg):
    model = mj.MjModel.from_xml_string(mb.build_mjcf(cfg), assets=mb.load_mesh_assets())
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    se._sync_fourbar_visual_links(model, data)
    return model, data


class ReferenceCupVisualTests(unittest.TestCase):
    def test_explicit_opt_in_and_dimensions(self):
        base = sp.get_preset("c55_twin_31deg", seed=2026)
        old = mb.build_mjcf(base)
        for flag in (False, None, 1, "true"):
            test = sp.normalize_scene_config({"car": {FLAG: flag}}, base=base)
            self.assertEqual(mb.build_mjcf(test), old)
        on = sp.normalize_scene_config({"car": {FLAG: True}}, base=base)
        self.assertEqual(on["car"]["nut_to_cup_mm"], 17.0)
        for gap in (16., 17., 18.):
            cfg = sp.normalize_scene_config({"car": {"nut_to_cup_mm": gap}}, base=on)
            self.assertEqual(cfg["car"]["nut_to_cup_mm"], gap)
            self.assertEqual(sp.normalize_scene_config({"car": {FLAG: True}}, base=cfg)["car"]["nut_to_cup_mm"], gap)
        # A legacy scene ignores the flag including the nominal gap override.
        for preset in ("", "c55_trial20_replay", "c55_yellow50_green30"):
            legacy, _ = sp.build_c55_random_pick_config({"seed": 2, "preset": preset, "end_effector_style": "legacy"})
            test, _ = sp.build_c55_random_pick_config({"seed": 2, "preset": preset, "end_effector_style": "legacy", FLAG: True})
            self.assertEqual(mb.build_mjcf(legacy), mb.build_mjcf(test))
            ref, _ = sp.build_c55_random_pick_config({"seed": 2, "preset": preset, FLAG: True})
            self.assertEqual(ref["car"]["nut_to_cup_mm"], 17.0)
            self.assertIn("mesh_c55_reference_cup", mb.build_mjcf(ref))

    def test_visual_mesh_and_mouth_alignment(self):
        for flags in ({}, {"c55_measured_wrist_visual": True}, {"c55_cad_arm_visual": True}):
            for gap in (16., 17., 18.):
                with self.subTest(gap=gap, flags=flags):
                    _, cfg = build_pair(gap, **flags)
                    xml = ET.fromstring(mb.build_mjcf(cfg))
                    vis = xml.findall(".//geom[@name='cup_bell_vis']")
                    self.assertEqual(len(vis), 1)
                    self.assertEqual(vis[0].get("mesh"), "mesh_c55_reference_cup")
                    for key in ("mass", "contype", "conaffinity"):
                        self.assertEqual(vis[0].get(key), "0")
                    lip = xml.findall(".//geom[@name='cup_reference_lip_vis']")
                    self.assertEqual(len(lip), 1)
                    for key in ("mass", "contype", "conaffinity"):
                        self.assertEqual(lip[0].get(key), "0")
                    self.assertLess(float(xml.find(".//material[@name='mat_c55_reference_lip']").get("rgba").split()[-1]),1.0)
                    old = xml.findall(".//geom[@name='cup_bell_vis_baseline_inertia']")
                    self.assertEqual(len(old), 1)
                    self.assertEqual(old[0].get("rgba"), "0 0 0 0")
                    self.assertEqual(old[0].get("mesh"), "mesh_c55_bell_cup")
                    m, d = compile_scene(cfg)
                    for spring in (0., .006, .013):
                        d.qpos[6] = spring
                        se._sync_fourbar_visual_links(m, d)
                        vertices = []
                        for name in ("cup_bell_vis", "cup_reference_lip_vis"):
                            i = m.geom(name).dataid[0]
                            v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i]+m.mesh_vertnum[i]]
                            geom = d.geom(name)
                            vertices.append(v @ geom.xmat.reshape(3, 3).T + geom.xpos)
                        xyz = np.concatenate(vertices)
                        cup = d.site("cup_mouth_site").xpos
                        nut = d.site("nut_bottom_site").xpos
                        self.assertAlmostEqual(2e3*np.linalg.norm((xyz-cup)[:, :2], axis=1).max(), 21., delta=.03)
                        self.assertAlmostEqual((xyz[:, 2].min()-cup[2])*1e3, 0., delta=.02)
                        self.assertAlmostEqual((nut[2]-xyz[:, 2].min())*1e3, gap, delta=.02)
                    # The effective seal/physical radius remains the original 10 mm.
                    self.assertEqual(cfg["car"]["cup_lip_radius_mm"], 10.)
                    self.assertAlmostEqual(m.geom("cup_mouth").size[0]*2e3, 20.)

    def test_no_physics_change_at_same_gap(self):
        for flags in ({}, {"c55_measured_wrist_visual": True}, {"c55_cad_arm_visual": True}):
            for gap in (16., 17., 18.):
                with self.subTest(gap=gap, flags=flags):
                    base, cfg = build_pair(gap, **flags)
                    a, da = compile_scene(base)
                    b, db = compile_scene(cfg)
                    for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat",
                                  "jnt_range", "jnt_axis", "dof_M0", "actuator_ctrlrange",
                                  "cam_pos", "site_pos"):
                        np.testing.assert_array_equal(getattr(a, field), getattr(b, field), err_msg=field)
                    for key in ("cup_neck", "cup_bellows", "cup_mouth"):
                        for fld in ("size", "pos", "quat", "friction", "solref", "solimp", "contype", "conaffinity"):
                            np.testing.assert_array_equal(getattr(a.geom(key), fld), getattr(b.geom(key), fld), err_msg=f"{key}.{fld}")
                    for key in ("cup_lip_radius_mm",):
                        self.assertEqual(base["car"][key], cfg["car"][key])
                    self.assertEqual(base["noise"], cfg["noise"])
                    for model, data in ((a, da), (b, db)):
                        mj.mj_resetDataKeyframe(model, data, 0)
                        data.ctrl[3:6] = [.1, .239, -.088]
                    for _ in range(120):
                        for model, data in ((a, da), (b, db)):
                            mj.mj_step(model, data)
                            se._sync_fourbar_visual_links(model, data)
                        for field in ("qpos", "qvel", "site_xpos", "efc_force"):
                            np.testing.assert_array_equal(getattr(da, field), getattr(db, field), err_msg=field)


if __name__ == "__main__":
    unittest.main(verbosity=2)
