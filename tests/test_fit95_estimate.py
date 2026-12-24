import unittest

import numpy as np

from fit95_estimate import estimate
from fit95_scene import corners, scene_for
from test_fit95_camera import fixture


class EstimateTests(unittest.TestCase):
    def setUp(self):
        self.cam = fixture().scene()[1]
        self.uv = self.cam.project(corners([300, 25], .31, [34, 47, 28]))
        self.top = self.uv[:4]
        self.base = [None, None, *self.uv[6:]]

    def test_distinct_axes_and_yaw_without_catalog(self):
        for xyz, yaw, dims in (([300, 25], .31, [34, 47, 28]),
                               ([315, -42], -.48, [51, 36, 22]),
                               ([280, 0], .07, [29, 37, 43])):
            uv = self.cam.project(corners(xyz, yaw, dims))
            out = estimate(self.cam, uv[:4], [None, None, *uv[6:]], sigma_px=.25)
            self.assertEqual(out["status"], "estimated")
            np.testing.assert_allclose(out["size_mm"], dims, atol=1e-4)
            np.testing.assert_allclose(out["xy_mm"], xyz, atol=1e-4)
            self.assertAlmostEqual(out["yaw_deg"], np.rad2deg(yaw), places=4)
            blocks = scene_for(self.cam, [out])[0]["blocks"]
            self.assertEqual(len(blocks), 1)
            self.assertEqual(blocks[0]["size_mm"], dims)

    def test_missing_scale_bad_points_and_clipping(self):
        for cam, top, base in ((None, self.top, self.base), (self.cam, self.top, [None]*4),
                               (self.cam, self.top[:3], self.base),
                               (self.cam, self.top, [None]*3 + [[640, 2]]),
                               (self.cam, self.top, [None]*3 + [[33, np.nan]])):
            out = estimate(cam, top, base)
            self.assertEqual(out["status"], "unobservable")
            self.assertNotIn("size_mm", out)

    def test_shadow_and_single_support_are_not_accepted(self):
        for base in ([None]*3 + self.base[3:], [None, None, self.uv[6]+[32., 0], self.uv[7]]):
            out = estimate(self.cam, self.top, base, sigma_px=.25)
            self.assertEqual(out["status"], "review")
            with self.assertRaises(ValueError):
                scene_for(self.cam, [out])

    def test_no_leaked_metadata_and_noisy_coverage(self):
        with self.assertRaises(TypeError):
            estimate(self.cam, self.top, self.base, size_mm=[30]*3)
        with self.assertRaises(TypeError):
            estimate(self.cam, self.top, self.base, color="red")
        out = estimate(self.cam, self.top, self.base, sigma_px=6)
        self.assertIn("pixel_uncertainty_over_5pct", out["reason"])
