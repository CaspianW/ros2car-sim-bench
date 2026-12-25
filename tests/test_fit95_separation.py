"""R62 的原始像素，单测省略图像以隔离几何。完整 CLI 另用原图复测。"""
import unittest

from fit95_catalog import solve
from fit95_separation import footprint, separating_axis
from fit95_tool_input import calibration, parse


class SeparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cam, _ = calibration()

    def check_case(self, raw, rounding_only):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                rows, search = solve(self.cam, parse(raw[::-1] if reverse else raw), None)
                self.assertEqual([r['selected'] for r in rows], list('AC' if reverse else 'CA'))
                audit = search['refit']
                self.assertEqual(audit['status'], 'feasible')
                before = audit['initial'][0]
                self.assertEqual(before['continuous_gap_mm'] > 0, rounding_only)
                self.assertLess(before['published_gap_mm'], 0)
                self.assertEqual(search['evaluated'], 9)
                self.assertEqual(len(search['ranked'])+search['rejected_overlap'], 9)
                self.assertEqual(len({r['code'] for r in search['ranked']}),len(search['ranked']))
                for rounded in (False, True):
                    a,b = [footprint(r['candidates'][0], rounded) for r in rows]
                    self.assertGreater(separating_axis(a,b)[0], 0)
                self.assertFalse(audit['final'][0]['overlap'])
                self.assertTrue(all(r['evidence']['refit_used'] for r in rows))

    def test_only_published_poses_intersect(self):
        # H121_side
        self.check_case([
            dict(top=[[320,42],[355,41],[360,48],[325,49]],bottom=[None,None,None,[324,87]]),
            dict(top=[[362,52],[388,52],[388,58],[360,57]],bottom=[None,None,None,[360,84]],
                 sides=[None,None,[[387,64],[387,80]],None])], True)

    def test_continuous_poses_intersect(self):
        # D_36_-1_-1
        self.check_case([
            dict(top=[[424,36],[457,37],[462,43],[429,42]],bottom=[None,None,None,[424,78]]),
            dict(top=[[464,47],[489,49],[488,54],[462,52]],bottom=[None,None,None,[458,78]])], False)

    def test_coincident_centres_do_not_get_pushed_apart(self):
        q = dict(top=[[320,42],[355,41],[360,48],[325,49]],bottom=[None,None,None,[324,87]])
        rows, search = solve(self.cam, parse([q,q]), None)
        self.assertEqual(search['refit']['status'], 'outside_local_range')
        # 相同像点可对应不同深度的异规格。三个同规格组合才必定重合。
        rejected = {entry['code'] for entry in search['conflicts']}
        self.assertTrue({'AA','BB','CC'}.issubset(rejected))
        self.assertNotIn(search['refit']['code'], {r['code'] for r in search['ranked']})
        self.assertTrue(all(r['selected'] is None for r in rows))
