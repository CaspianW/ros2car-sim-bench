import unittest

import mujoco
import numpy as np

import model_builder as mb
from fit95_camera import Camera


def fixture():
    profile = dict(camera_pitch_deg=31.123, camera_yaw_deg=3.27, camera_roll_deg=-1.2,
                   camera=dict(image_wh=[640, 480], K=[[521., 0., 311.], [0., 509., 248.], [0., 0., 1.]],
                               D=[.03, -.08, .004, -.009, .02]))
    return Camera.from_profile(profile, height_mm=149.3, source="synthetic")


class CameraTests(unittest.TestCase):
    def test_profile_survives_mjcf_and_rounding(self):
        cfg, c = fixture().scene()
        self.assertEqual(c.angles[0], 31.12)
        self.assertEqual(cfg["camera_intrinsics"]["dist_coeffs"], c.D.tolist())
        model = mujoco.MjModel.from_xml_string(mb.build_mjcf(cfg), assets=mb.load_mesh_assets())
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        i = model.camera("robot_cam").id
        np.testing.assert_allclose(1000 * data.cam_xpos[i], c.center, atol=1e-5)
        np.testing.assert_allclose(np.diag([1, -1, -1]) @ data.cam_xmat[i].reshape(3, 3).T,
                                   c.R, atol=1e-5)
        np.testing.assert_allclose(model.cam_intrinsic[i] * 1e5, [521, 509, 9, -8], atol=.001)

    def test_distorted_intersections_and_paper(self):
        c = fixture()
        xyz = np.array([[365, 74, 0], [365, -66, 0], [285, -66, 0], [285, 74, 0]])
        uv = c.project(xyz)
        np.testing.assert_allclose(c.intersect(uv), xyz, atol=1e-5)
        solutions = c.plane_candidates(uv, [140, 80])
        self.assertTrue(solutions)
        first = solutions[0]
        self.assertLess(first["rms_px"], 1e-5)
        self.assertAlmostEqual(first["height_mm"], c.center[2], places=4)
        self.assertAlmostEqual(first["pitch_deg"], c.angles[0], places=4)
        self.assertAlmostEqual(first["roll_deg"], c.angles[2], places=4)

    def test_missing_support_and_invalid_camera(self):
        c = fixture()
        with self.assertRaises(ValueError):
            c.intersect([[320, 230]], 150)
        with self.assertRaises(ValueError):
            c.plane_candidates([[1, 1]]*4, [150, 100])
        c.center[2] = 300
        with self.assertRaises(ValueError):
            c.scene()
