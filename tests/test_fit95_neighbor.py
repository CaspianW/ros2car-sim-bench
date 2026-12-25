"""用相机投影生成独立于实拍和规格配色的近邻回归。"""
import unittest

import numpy as np

from fit95_catalog import SIZES, solve
from fit95_scene import corners
from fit95_tool_input import calibration, parse


class NeighborTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cam, _ = calibration()

    def pair(self, shift, gap=.7):
        def uv(x, spec):
            return self.cam.project(corners([x, 0], 0, spec) + [0, 0, .4])

        rear = uv(510, SIZES[0])
        edge = [((1-t)*rear[2]+t*rear[6]).tolist() for t in (.045, .22)]
        front = uv(510-35-gap, SIZES[1]) + [0, shift]
        return [dict(top=rear[:4].tolist(), sides=[None, None, edge, None]),
                dict(top=front[:4].tolist(), bottom=[None, None, *front[6:].tolist()])]

    def test_only_overridden_instance_needs_review(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                obs = self.pair(-1)
                if reverse:
                    obs.reverse()
                rows, search = solve(self.cam, parse(obs), None)
                rear, front = rows[::-1] if reverse else rows
                self.assertEqual([rear['selected'], front['selected']], [None, 'B'])
                self.assertEqual(search['ranked'][0]['code'], 'BB')
                self.assertEqual(len(rear['candidates']), 3)
                evidence = rear['evidence']
                self.assertEqual(evidence['independent'], 'A')
                self.assertEqual(evidence['joint'], 'B')
                self.assertEqual(evidence['conflicts'][0]['index'], 0 if reverse else 1)
                self.assertGreater(evidence['conflicts'][0]['area_mm2'], 0)
                self.assertEqual(evidence['suggested_bottom'], 2)
                best = rear['candidates'][0]
                self.assertAlmostEqual(best['top_rms_px'], np.mean(np.square(best['fit_top_px']))**.5)
                self.assertGreater(best['top_rms_px'], best['fit_px'])

    def test_clear_and_spaced_and_single_still_resolve(self):
        for shift, gap in [(0, .7), (-1, 5)]:
            observations = parse(self.pair(shift, gap))
            for n in [1, 2]:
                rows, _ = solve(self.cam, observations[:n], None)
                self.assertEqual([r['selected'] for r in rows], list('AB'[:n]))
                self.assertFalse(rows[0]['evidence']['conflicts'])

    def test_suggested_corner_tracks_the_observed_edge(self):
        obs = self.pair(-1)
        for field in ('top', 'sides'):
            points = obs[0][field]
            obs[0][field] = points[2:] + points[:2]
        rows, _ = solve(self.cam, parse(obs), None)
        self.assertEqual(rows[0]['status'], 'review')
        self.assertEqual(rows[0]['evidence']['suggested_bottom'], 0)
