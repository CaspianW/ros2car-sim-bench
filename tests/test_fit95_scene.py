import unittest

import cv2
import numpy as np

from fit95_scene import corners, known_size, scene_for, render_masks
from test_fit95_camera import fixture


class SceneTests(unittest.TestCase):
    def setUp(self):
        _, self.cam = fixture().scene()
        self.dims = [43., 32., 21.]
        self.uv = self.cam.project(corners([306., -27.], .33, self.dims))
        self.row = known_size(self.cam, self.uv[:4], self.dims)

    def test_known_only_pose_and_masks(self):
        self.assertLess(self.row["rms_px"], 1e-5)
        np.testing.assert_allclose(self.row["xy_mm"], [306., -27.], atol=1e-5)
        cfg, _ = scene_for(self.cam, [self.row])
        self.assertEqual(cfg["blocks"][0]["size_mm"], self.dims)
        mask, = render_masks(cfg)
        expected = np.zeros((480, 640), np.uint8)
        cv2.fillConvexPoly(expected, cv2.convexHull(np.rint(self.uv).astype('i')), 1)
        iou = np.count_nonzero(expected & mask) / np.count_nonzero(expected | mask)
        print("mask IoU", iou, "render", cv2.boundingRect(mask.astype('uint8')),
              "analytical", cv2.boundingRect(expected))
        self.assertGreaterEqual(iou, .95)

    def test_no_spurious_blocks(self):
        cfg, _ = scene_for(self.cam, [])
        self.assertEqual(cfg["blocks"], [])
        for rows in ([self.row]*2, [dict(self.row, status="unobservable")],
                     [dict(self.row, size_mm=[5., 22., 23.])]):
            with self.assertRaises(ValueError):
                scene_for(self.cam, rows)

    def test_reject_mixed_corner_order_and_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            known_size(self.cam, self.uv[[0, 2, 1, 3]], self.dims)
        with self.assertRaises(ValueError):
            known_size(self.cam, self.uv[:4], [20, -5, 10])
