"""同一底角的误差不能被侧棱或相邻图像边缘掩盖。"""
import unittest
from types import SimpleNamespace
import numpy as np

from fit95_catalog import neighbor_evidence


class ConflictTests(unittest.TestCase):
    def evidence(self, bottom=None, side_gain=0.):
        pts = np.array([[0, 0], [0, 30], [30, 30], [30, 0]], 'f')
        obs = dict(top=pts, bottom=[None]*3 + [bottom], sides=[[[0, 5], [0, 6]]]*4)
        local = SimpleNamespace(index=0, label='A', footprint=pts, rounded_footprint=pts,
                                row=dict(fit_px=1., fit_bottom_px=[None]*3+[.3],
                                         fit_side_rms_px=[.1+side_gain]*4))
        peer = SimpleNamespace(index=1, label='C', footprint=pts+20, rounded_footprint=pts+20)
        win = dict(label='B', fit_px=1.5, fit_bottom_px=[None]*3+[9.],
                   fit_side_rms_px=[.1]*4, visibility=dict(non_top_edge_px=50,side_support=1.))
        return neighbor_evidence(obs, [local], [peer], win)

    def test_edge_support_does_not_prove_height(self):
        self.assertTrue(self.evidence()['conflict_review'])
        self.assertFalse(self.evidence(side_gain=3.)['conflict_review'])

    def test_same_bottom_beats_extra_sides(self):
        e = self.evidence(bottom=[32, 35], side_gain=3.)
        self.assertTrue(e['conflict_review'])
        self.assertEqual(e['suggested_bottom'], 3)
        self.assertEqual(e['contrary_bottom'], [3])
