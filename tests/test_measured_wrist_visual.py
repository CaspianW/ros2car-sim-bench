"""Offline measured-wrist visual prototype tests; no real robot."""
import copy
import math
import unittest
from pathlib import Path
import sys

import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import model_builder as mb
import scene_presets as sp
import sim_engine as se


POSES = ((250, 0, 25), (280, 0, 15), (260, 0, 5),
         (255, 30, 10), (255, -30, 10), (260, 0, -10))


def compile_scene(config):
    m = mujoco.MjModel.from_xml_string(mb.build_mjcf(config), assets=mb.load_mesh_assets())
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    se._sync_fourbar_visual_links(m, d)
    return m, d


def gpos(m, d, name):
    return d.geom_xpos[m.geom(name).id]


def meshverts(m, d, name):
    gi = m.geom(name).id
    mid = int(m.geom_dataid[gi])
    a, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
    return np.asarray(m.mesh_vert[a:a+n], float) @ d.geom_xmat[gi].reshape(3, 3).T + d.geom_xpos[gi]


def local_points(m, d, body, points):
    b = m.body(body).id
    rot = d.xmat[b].reshape(3, 3)
    return (np.asarray(points) - d.xpos[b]) @ rot


def dims(m, d):
    rear = local_points(m, d, "arm_ee", gpos(m, d, "c55_rear_screw_l")) * 1000.
    front = local_points(m, d, "arm_ee", gpos(m, d, "c55_front_screw_l")) * 1000.
    cup = local_points(m, d, "arm_ee", d.site_xpos[m.site("cup_mouth_site").id]) * 1000.
    plate = local_points(m, d, "arm_ee", gpos(m, d, "c55_bot_plate")) * 1000.
    pg = m.geom("c55_bot_plate").id
    br_low = plate[2] - 1000.*m.geom_size[pg, 2]
    side_verts = local_points(m, d, "arm_ee", meshverts(m, d, "c55_plate_l")) * 1000.
    cv = local_points(m, d, "arm_ee", meshverts(m, d, "cup_bell_vis")) * 1000.
    od = 2.*np.linalg.norm(cv[:, :2] - cup[:2], axis=1).max()
    fg = m.geom("c55_fore_brass_0").id
    if int(m.geom_type[fg]) == int(mujoco.mjtGeom.mjGEOM_MESH):
        fv = local_points(m, d, "arm_turret", meshverts(m, d, "c55_fore_brass_0"))*1000.
        af = min(np.ptp(fv[:, 0]*math.cos(a) + fv[:, 2]*math.sin(a))
                 for a in (math.pi/6., math.pi/2., 5.*math.pi/6.))
        axial = np.ptp(fv[:, 1])
    else:
        af = None
        axial = 2000.*m.geom_size[fg, 1]
    # Compare rear pin with actual rendered visible forearm hub in turret XZ.
    a = local_points(m, d, "arm_turret", gpos(m, d, "c55_rear_screw_l"))[[0, 2]]
    b = local_points(m, d, "arm_turret", gpos(m, d, "c55_fore_hub_wl"))[[0, 2]]
    elbow = local_points(m, d, "arm_turret", gpos(m, d, "c55_fore_hub_el"))[[0, 2]]
    cfg = {
        "rear_front_screw_span_xz_mm": float(np.linalg.norm((front-rear)[[0, 2]])),
        "bottom_plate_to_cup_mesh_low_mm": float(br_low - cv[:, 2].min()),
        "side_plate_to_cup_mesh_low_mm": float(side_verts[:, 2].min() - cv[:, 2].min()),
        "visual_cup_od_mm": float(od),
        "contact_cup_diameter_mm": float(2000.*m.geom_size[m.geom("cup_mouth").id, 0]),
        "forearm_post_across_flats_mm": float(af) if af is not None else None,
        "forearm_post_axial_mm": float(axial),
        "visible_forearm_hinge_mismatch_mm": float(1000.*np.linalg.norm(a-b)),
        "visible_forearm_length_mm": float(1000.*np.linalg.norm(b-elbow)),
    }
    return cfg


def physical_equal(test, a, b, context=""):
    ma, da = a; mb_, db = b
    for f in ("body_mass", "body_inertia", "body_ipos", "body_iquat",
              "jnt_range", "jnt_stiffness", "dof_damping", "actuator_ctrlrange"):
        np.testing.assert_allclose(getattr(ma, f), getattr(mb_, f), atol=1e-12, rtol=0,
                                   err_msg=context+f)
    np.testing.assert_allclose(da.qpos, db.qpos, atol=1e-12, rtol=0)
    for site in ("cup_mouth_site", "nut_bottom_site"):
        np.testing.assert_allclose(da.site_xpos[ma.site(site).id], db.site_xpos[mb_.site(site).id], atol=1e-12, rtol=0)
    ca = {ma.geom(i).name for i in range(ma.ngeom) if ma.geom_contype[i] or ma.geom_conaffinity[i]}
    cb = {mb_.geom(i).name for i in range(mb_.ngeom) if mb_.geom_contype[i] or mb_.geom_conaffinity[i]}
    test.assertEqual(ca, cb, context)
    for name in ca:
        ga, gb = ma.geom(name).id, mb_.geom(name).id
        for f in ("geom_size", "geom_contype", "geom_conaffinity", "geom_friction"):
            np.testing.assert_allclose(getattr(ma, f)[ga], getattr(mb_, f)[gb], atol=1e-12, rtol=0)
        np.testing.assert_allclose(da.geom_xpos[ga], db.geom_xpos[gb], atol=1e-12, rtol=0)
    test.assertEqual(int(da.ncon), int(db.ncon), context)


class MeasuredWristVisualTests(unittest.TestCase):
    def test_c55_builder_requires_explicit_boolean_and_preserves_camera(self):
        key = "c55_measured_wrist_visual"
        args = dict(seed=2026, empty_table=True, camera_pitch_deg=30.37)
        plain, _ = sp.build_c55_random_pick_config(args)
        for flag in (False, "true", 1, None):
            cfg, _ = sp.build_c55_random_pick_config(dict(args, **{key: flag}))
            self.assertEqual(cfg, plain)
        cfg, _ = sp.build_c55_random_pick_config(dict(args, **{key: True}))
        self.assertIs(cfg["car"].pop(key), True)
        self.assertEqual(cfg, plain)
        center = np.array(mb.CAM_POS_LOCAL)*1000 + cfg["camera_offset_mm"]
        np.testing.assert_allclose(center, [85.9, 0, 155], atol=1e-8, rtol=0)

    def test_opt_in_and_exact_dimensions(self):
        c = sp.get_preset("c55_twin_31deg", seed=2026)
        self.assertNotIn("c55_measured_wrist_visual", c["car"])
        for xyz in POSES:
            with self.subTest(xyz=xyz):
                c["car"]["arm_xyz"] = list(xyz)
                base = compile_scene(c)
                meas = compile_scene(sp.normalize_scene_config(
                    {"car": {"c55_measured_wrist_visual": True}}, base=c))
                physical_equal(self, base, meas, f"xyz={xyz}")
                m, d = meas
                o = dims(m, d)
                self.assertAlmostEqual(o["rear_front_screw_span_xz_mm"], 55., delta=0.02)
                self.assertAlmostEqual(o["bottom_plate_to_cup_mesh_low_mm"], 45., delta=0.02)
                self.assertAlmostEqual(o["side_plate_to_cup_mesh_low_mm"], 45., delta=0.02)
                self.assertAlmostEqual(o["visual_cup_od_mm"], 21., delta=0.03)
                self.assertAlmostEqual(o["forearm_post_across_flats_mm"], 5., delta=0.03)
                self.assertAlmostEqual(o["forearm_post_axial_mm"], 8., delta=0.02)
                self.assertAlmostEqual(o["visible_forearm_length_mm"], 160., delta=0.02)
                self.assertLess(o["visible_forearm_hinge_mismatch_mm"], .02)
                self.assertEqual(int(d.ncon), 0)
                self.assertEqual(int(m.geom_type[m.geom("c55_fore_brass_0").id]), int(mujoco.mjtGeom.mjGEOM_MESH))
                self.assertNotIn("measured", base[0].mesh("mesh_c55_wrist_plate").name)
        # Toggling it off and legacy style must both leave default MJCF intact.
        disabled = sp.normalize_scene_config({"car": {"c55_measured_wrist_visual": False}}, base=c)
        self.assertEqual(mb.build_mjcf(c), mb.build_mjcf(disabled))
        legacy = sp.get_preset("yellow_green_cubes", seed=2026)
        on_legacy = sp.normalize_scene_config({"car": {"c55_measured_wrist_visual": True}}, base=legacy)
        self.assertEqual(mb.build_mjcf(legacy), mb.build_mjcf(on_legacy))

    def test_spring_compression_is_not_a_new_contact_model(self):
        cfg = sp.get_preset("c55_twin_31deg", seed=2026)
        cfg["car"]["arm_xyz"] = [255, 0, 10]
        baseline = compile_scene(cfg)
        candidate = compile_scene(sp.normalize_scene_config({"car": {"c55_measured_wrist_visual": True}}, base=cfg))
        for q in (0., .006, .012):
            for m, d in (baseline, candidate):
                jd = m.joint("cup_spring").qposadr
                d.qpos[jd] = q
                se._sync_fourbar_visual_links(m, d)
            physical_equal(self, baseline, candidate, f"spring={q}")
            m, d = candidate
            o = dims(m, d)
            self.assertAlmostEqual(o["bottom_plate_to_cup_mesh_low_mm"], 45.-q*1000., delta=.03)
            self.assertLess(o["visible_forearm_hinge_mismatch_mm"], .02)

if __name__ == "__main__":
    unittest.main()
