import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fit95_camera import Camera
from fit95_joint import fixed_sheet, joint, paper_residual, paper_world, params
from fit95_r02 import edge_line, locate_top
from fit95_r02_eval import as_mask, compare
from fit95_scene import corners


class R02Tests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(np.array([[492., 0, 315], [0, 495, 244], [0, 0, 1]]),
                             np.array([.01, -.09, .008, -.02, 0]),
                             np.array([85.9, 0., 144.]), np.array([32., 7., 2.]), 'fixture')

    def test_visible_segments_and_null_corner(self):
        sheets = []
        for i, p in enumerate([[330., 30., .08], [260., 38., .34]]):
            xyz = paper_world(p)
            pts = self.camera.project(xyz).tolist()
            runs = {}
            if i:
                pts[1] = None
                for side in range(4):
                    for k, alpha in enumerate([np.arange(.1, .32, .05), np.arange(.7, .92, .05)]):
                        a = xyz[side]
                        b = xyz[(side+1) % 4]
                        runs[side, k] = self.camera.project(a+(b-a)*alpha[:, None])
            sheets.append((pts, runs))
        p = fixed_sheet(self.camera, sheets[1])
        seen, errors = paper_residual(self.camera, p, sheets[1])
        self.assertEqual(seen.shape, (3, 2))
        self.assertEqual(len(errors), 8)
        self.assertLess(np.max(np.abs(seen)), .002)
        trial = Camera(self.camera.K, self.camera.D, np.array([85.9, 0., 136.]),
                       np.array([31., 7., 1.]), 'seed')
        candidate, _, _ = joint(trial, sheets)
        np.testing.assert_allclose(params(candidate), params(self.camera), atol=.01)
        np.testing.assert_array_equal(params(trial), [136., 31., 1.])
        self.assertIsNone(sheets[1][0][1])

    def test_pose_recovery_and_occluded_base(self):
        dims = [38., 30., 20.]
        pose = [265., 22., .4]
        pix = self.camera.project(corners(pose[:2], pose[2], dims))
        ids = [0, 1, 2, 3, 6, 7]
        sample = dict(top=pix[:4], points=pix[ids], ids=ids, dims=dims)
        paper = self.camera.project(paper_world([345., 24., .08])).tolist()
        _, rows, _ = joint(self.camera, [(paper, {})], [sample])
        np.testing.assert_allclose(rows[0]['xy_mm'], pose[:2], atol=.001)
        self.assertLess(rows[0]['rms_px'], .001)

    def test_pixels_and_empty_patch(self):
        with self.assertRaises(ValueError):
            edge_line(np.zeros((50, 50, 3), np.uint8), [5, 12], [40, 12])
        image = np.zeros((100, 100, 3), np.uint8)
        image[21:80, 21:80] = [210, 88, 10]
        pred = locate_top(image, [[20, 19], [81, 21], [79, 81], [21, 80]])
        np.testing.assert_allclose(pred['top'], [[20.5, 20.5], [79.5, 20.5],
                                                [79.5, 79.5], [20.5, 79.5]], atol=.4)

    def test_absolute_gate_and_boundary(self):
        real = np.array([[10,10],[29,10],[29,29],[10,29]])
        sample = dict(top=real, bottom=[None]*4)
        for dx, passed in [(1, True), (-1, True), (2, False), (-2, False)]:
            poly = real.copy()
            poly[[1,2],0] += dx
            score = compare(np.tile(real, (2, 1)), as_mask(poly), sample, real)
            self.assertEqual(score['all_six_pass'], passed)
            self.assertIsNone(score['bottom_rms_px'])
            self.assertEqual(score['bottom_error_px'], [None]*4)


if __name__ == '__main__':
    unittest.main()
