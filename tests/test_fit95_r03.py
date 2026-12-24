import unittest

from fit95_r03_lock import leave_out, order, solve
from fit95_r03_render import geometry, held_errors
from fit95_camera import Camera
from fit95_scene import corners

import numpy as np


class R03Tests(unittest.TestCase):
    def setUp(self):
        self.cam = Camera(np.array([[480.,0,320],[0,491,240],[0,0,1]]),
                          np.zeros(5), np.array([83.,0,151]), np.array([31.,4.,1.]), 'fixture')
        uv = self.cam.project(corners([280., 5.], -.32, [36., 47., 27.]))
        self.top = uv[:4].tolist()
        self.base = [None, None, *uv[6:].tolist()]

    def test_reject_metadata_and_sort(self):
        a = dict(top=self.top, bottom=self.base)
        b = dict(top=(np.array(self.top)+[60,0]).tolist(), bottom=[None]*4)
        self.assertEqual(order([b,a]), [a,b])
        with self.assertRaises(ValueError):
            order([dict(a, size_mm=[])])

    def test_missing_base_produces_no_geometry(self):
        e = solve(self.cam, self.top, [None]*4)
        self.assertNotIn('size_mm', e)
        self.assertEqual(e['decision'],'review_no_estimate')
        self.assertIsNone(geometry(dict(estimate=e), None, self.top))

    def test_no_reuse_of_held_corner(self):
        a = leave_out(self.cam, self.top, self.base)
        b = leave_out(self.cam, self.top, self.base[:3]+[[1,2]])
        self.assertEqual(a[1], b[1])
        self.assertEqual(a[1]['fit']['decision'], 'review_single_pair')
        self.assertEqual(len(a),2)
        errors = held_errors(dict(holdout=a), dict(bottom=self.base))
        self.assertLess(max(p['distance_px'] for p in errors),1.e-4)

    def test_single_pair_does_not_render(self):
        partial = self.base[:3]+[None]
        fit = solve(self.cam, self.top, partial)
        self.assertEqual(fit['decision'], 'review_single_pair')
        self.assertIsNone(geometry(dict(estimate=fit), None, self.top))


if __name__ == '__main__':
    unittest.main()
