"""Offline checks for the optional C55 CAD plates."""
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cad_arm_visual as cad
import model_builder as mb
import scene_presets as sp
import sim_engine as se


FLAG = "c55_cad_arm_visual"


def compile_scene(cfg):
    m = mj.MjModel.from_xml_string(mb.build_mjcf(cfg), assets=mb.load_mesh_assets())
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    se._sync_fourbar_visual_links(m, d)
    return m, d


def dimensions(m, d):
    """Measure holes on the compiled, posed surfaces in the turret plane (mm)."""
    def local(xyz):
        frame = d.body("arm_turret")
        return (xyz-frame.xpos) @ frame.xmat.reshape(3, 3) * 1000.

    def centre(key):
        return local(d.geom(key).xpos)[[0, 2]]

    def verts(key):
        mesh = m.geom(key).dataid[0]
        i = m.mesh_vertadr[mesh]
        v = m.mesh_vert[i:i+m.mesh_vertnum[mesh]]
        g = d.geom(key)
        return local(v @ g.xmat.reshape(3, 3).T + g.xpos)

    def hole(v, y, ref, radius):
        xz = v[abs(v[:, 1]-y) < .001][:, [0, 2]]
        ring = xz[abs(np.linalg.norm(xz-ref, axis=1)-radius) < .03]
        if len(ring) < 10:
            raise AssertionError((y, ref, radius, len(ring)))
        return np.linalg.lstsq(np.c_[2*ring, np.ones(len(ring))],
                               (ring*ring).sum(axis=1), rcond=None)[0][:2]

    norm = np.linalg.norm
    upper, fore, wrist = (verts("b10_"+k) for k in ("upper", "fore", "bracket"))
    s0 = np.array([17.404, 40.])
    e0 = centre("c55_fore_hub_el")
    w0 = centre("c55_fore_hub_wl")
    s = hole(upper, 10, s0, 4.)
    e = hole(upper, 10, e0, 4.5)
    f = hole(fore, 4, e0, 2.25)
    w = hole(fore, 4, w0, 2.25)
    rear = hole(wrist, 10, centre("c55_rear_screw_l"), 4.5)
    front = hole(wrist, 10, centre("b10_front"), 2.25)
    top = hole(wrist, 10, centre("b10_peak"), 2.25)
    cup = local(d.site("cup_mouth_site").xpos)
    lip = verts("cup_bell_vis")
    result = dict(upper_mm=norm(s-e), fore_mm=norm(w-f), pin_span_mm=norm(front-rear),
                  bottom_to_lip_mm=wrist[:, 2].min()-lip[:, 2].min(),
                  lip_od_mm=2*norm((lip-cup)[:, :2], axis=1).max(),
                  contact_od_mm=2000*m.geom("cup_mouth").size[0],
                  rod_gap_mm=norm(w-rear), elbow_gap_mm=norm(e-f),
                  peak_gap_mm=norm(top-centre("b10_peak")),
                  tail_gap_mm=norm(hole(fore, 4, centre("b10_pin_C"), 2.25)-centre("b10_pin_C")))
    for key, error in zip(("S", "E_upper", "E_fore", "W", "W_rear"),
                          (s-s0, e-e0, f-e0, w-w0, rear-centre("c55_rear_screw_l"))):
        result[key+"_dr_mm"], result[key+"_dz_mm"] = error
    for i in range(2):
        name = "b10_post"+str(i)
        post = verts(name)
        p = post[:, [0, 2]]
        result[name+"_axial"] = np.ptp(post[:, 1])
        # Across flats is the minimum caliper width in the section plane.
        section = p[post[:, 1] > 0]
        delta = (section[None, :, :] - section[:, None, :]).reshape(-1, 2)
        edges = delta[norm(delta, axis=1) > 1e-4]
        normals = edges[:, ::-1] * [1, -1] / norm(edges, axis=1)[:, None]
        result[name+"_af"] = np.ptp(p @ normals.T, axis=0).min()
        result[name+"_gap"] = abs(abs(fore[:, 1]).min()-post[:, 1].max())
        result[name+"_bore"] = norm(hole(fore, 4, centre(name), 2.25)-centre(name))
    return result


class CADVisualTests(unittest.TestCase):
    def setUp(self):
        self.base = sp.get_preset("c55_twin_31deg", seed=2026)
        self.on = sp.normalize_scene_config({"car": {FLAG: True}}, base=self.base)

    def test_explicit_only(self):
        xml = mb.build_mjcf(self.base)
        for flag in (False, 1, None, "true"):
            test = sp.normalize_scene_config({"car": {FLAG: flag}}, base=self.base)
            self.assertEqual(mb.build_mjcf(test), xml)
        cfg = sp.get_preset(sp.BENCHMARK_TASKS[0], seed=2026)
        self.assertEqual(mb.build_mjcf(cfg), mb.build_mjcf(
            sp.normalize_scene_config({"car": {FLAG: True}}, base=cfg)))
        for preset in ("", "c55_trial20_replay", "c55_yellow50_green30"):
            c, _ = sp.build_c55_random_pick_config({FLAG: True, "seed": 2, "preset": preset})
            self.assertIn("b10_bracket", mb.build_mjcf(c))

    def test_asset_and_visibility(self):
        with self.assertRaises(ValueError):
            list(cad._shells("motor2", b"wrong asset"))
        xml = ET.fromstring(mb.build_mjcf(self.on))
        for g in xml.findall(".//geom"):
            n = g.get("name", "")
            if n.startswith("b10_"):
                for k in ("mass", "contype", "conaffinity"):
                    self.assertEqual(g.get(k), "0")
            if n.startswith(("cad_motor2", "cad_motor3", "c55_plate", "c55_fore_",
                             "c55_up_", "c55_crank_", "c55_rear_", "c55_par_")):
                self.assertEqual(g.get("rgba"), "0 0 0 0")
        for key in ("b10_bracket", "b10_upper", "b10_fore", "cup_bell_vis"):
            self.assertEqual(len(xml.findall(f".//geom[@name='{key}']")), 1)
        self.assertIsNone(xml.find(".//geom[@mesh='mesh_end_link']"))

    def test_raised_axis_and_compression(self):
        m, d = compile_scene(self.on)
        for yaw, r, z, spring in ((.19, .23, -.065, 0), (-.14, .18, .01, .006),
                                  (0., .241, -.094, .013), (.19, .23, -.065, 0)):
            d.qpos[3:7] = yaw, r, z, spring
            se._sync_fourbar_visual_links(m, d)
            a = dimensions(m, d)
            for key, val in a.items():
                expected = dict(upper_mm=148, fore_mm=160, pin_span_mm=55,
                                bottom_to_lip_mm=45-1000*spring, lip_od_mm=21,
                                contact_od_mm=20).get(key, 0)
                if key.endswith("_af"):
                    expected = 5
                if key.endswith("_axial"):
                    expected = 8
                self.assertAlmostEqual(val, expected, delta=.02, msg=key)

    def test_clipping_remains_visible(self):
        m, d = compile_scene(self.on)
        d.qpos[3:7] = 0., .310, -.1245, 0.
        se._sync_fourbar_visual_links(m, d)
        a = dimensions(m, d)
        self.assertAlmostEqual(a["rod_gap_mm"], 12.769, delta=.02)
        self.assertAlmostEqual(a["fore_mm"], 160, delta=.02)
        self.assertAlmostEqual(d.site("cup_mouth_site").xpos[2], 0., delta=1e-7)

    def test_dynamics(self):
        m, _ = compile_scene(self.on)
        for measured in (False, True):
            cfg = sp.normalize_scene_config({"car": {"c55_measured_wrist_visual": measured}},
                                            base=self.base)
            b, _ = compile_scene(cfg)
            for field in ("body_mass", "body_inertia", "body_ipos", "body_iquat",
                          "jnt_range", "jnt_axis", "dof_M0", "actuator_ctrlrange", "cam_pos"):
                np.testing.assert_array_equal(getattr(m, field), getattr(b, field))
            da, db = mj.MjData(m), mj.MjData(b)
            for model, data in ((m, da), (b, db)):
                mj.mj_resetDataKeyframe(model, data, 0)
                data.ctrl[3:6] = [.1, .239, -.088]
            for _ in range(120):
                for model, data in ((m, da), (b, db)):
                    mj.mj_step(model, data)
                    se._sync_fourbar_visual_links(model, data)
                for field in ("qpos", "qvel", "site_xpos", "efc_force"):
                    np.testing.assert_array_equal(getattr(da, field), getattr(db, field))


if __name__ == "__main__":
    unittest.main()
