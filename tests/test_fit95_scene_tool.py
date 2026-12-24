import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from fit95_catalog import SIZES, assess, solve
from fit95_scene import corners
from fit95_tool_input import DEFAULT_CAMERA, calibration, parse, read_image, read_json, refine
from reconstruct_scene import main, prepare

FIXTURES = Path(__file__).resolve().parents[1] / 'examples' / 'fit95'


class SceneToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.camera, cls.meta = calibration()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def project(self, y=15, index=0, x=310, yaw=0):
        return self.camera.project(corners([x,y], np.deg2rad(yaw), SIZES[index]))

    def sample(self, **kw):
        uv = self.project(**kw).tolist()
        return dict(top=uv[:4],bottom=[None,None,*uv[6:]])

    def fit(self, raw, image=None):
        return solve(self.camera, prepare(parse(raw), image, False)[1], image)

    def cli(self, raw, expected, *args):
        src = self.root/'corners.json'
        src.write_text(json.dumps(raw),encoding='utf8')
        dest = self.root/'out'
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            code = main(['--observations',str(src),'--output',str(dest),*args])
        self.assertEqual(code,expected)
        return dest

    def test_three_duplicates_arbitrary_order_yaw_and_colors(self):
        raw = [dict(self.sample(y=y, yaw=11), id=key, color=color)
               for y,key,color in [(-65,12,'#ffff00'),(100,'中','#0000ff'),(15,'r','#00ff00')]]
        rows, search = self.fit(raw)
        self.assertEqual(search['combinations'],27)
        self.assertEqual([r['selected'] for r in rows],['A']*3)
        for row,y in zip(rows,[-65,100,15],strict=True):
            top = row['candidates'][0]
            np.testing.assert_allclose(top['xy_mm'],[310,y],atol=1e-5)
            self.assertAlmostEqual(top['yaw_deg'],11,places=5)

    def test_color_outline_and_check_are_excluded(self):
        raw = self.sample(index=1)
        controls = self.fit([raw])
        other = dict(raw, color='#00ff00', id='任意',
                     outline=[[100,100],[140,100],[140,140]],
                     check_bottom=[None,[133,202],None,None])
        self.assertEqual(self.fit([other]), controls)
        with self.assertRaisesRegex(ValueError,'check_bottom'):
            parse([dict(raw,check_bottom=raw['bottom'])])

    def test_partial_vertical_edge_only(self):
        uv = self.project(index=2)
        line = [((1-t)*uv[2]+t*uv[6]).tolist() for t in (.12,.5,.8)]
        rows,_ = self.fit([dict(top=uv[:4].tolist(),sides=[None,None,line,None])])
        self.assertEqual(rows[0]['selected'],'C')
        self.assertLess(rows[0]['candidates'][0]['fit_side_rms_px'][2],.01)

    def test_top_only_review_without_side_evidence(self):
        raw = dict(top=self.sample()['top'])
        for image in [None, np.zeros((480,640,3),'uint8')]:
            rows,_ = self.fit([raw],image)
            self.assertIsNone(rows[0]['selected'])
            self.assertEqual(len(rows[0]['candidates']),3)
            self.assertEqual(rows[0]['free_size_diagnostic']['status'],'unobservable')
        corner = raw['top'][2]
        raw['sides'] = [None,None,[corner,[corner[0],corner[1]+.5]],None]
        self.assertIsNone(self.fit([raw])[0][0]['selected'])

    def test_overlap_and_tie_cannot_force_a_winner(self):
        obj = self.sample()
        rows, search = self.fit([obj,obj])
        self.assertEqual(search['rejected_overlap'],9)
        self.assertTrue(all(r['status']=='review' for r in rows))
        stats = dict(hidden_markers=0,hidden_fraction=.2,non_top_edge_px=23,side_support=.9)
        self.assertIn('并列',assess(.2,0,stats,True)[0])
        self.assertTrue(assess(.2,8,stats,True,incomplete=True))
        self.assertTrue(assess(.2,8,dict(stats,hidden_markers=1),True))

    def test_real_corners_with_and_without_paper(self):
        for case in ('R01','R02'):
            rows, combo = self.fit(read_json(FIXTURES/(case+'.json')))
            self.assertEqual([r['selected'] for r in rows],list('BAC'))
            self.assertTrue(combo['exhaustive'])

    def test_r03_no_photo_partial_scene(self):
        dest = self.cli(read_json(FIXTURES/'R03.json'),3)
        result = read_json(dest/'result.json')
        self.assertEqual([r['selected'] for r in result['objects']],['C',None,'B'])
        self.assertGreater(result['search']['best_stats']['1']['occluded_pixels_by_index']['2'],0)
        self.assertIsNone(result['objects'][1]['metrics'])
        self.assertEqual(len(read_json(dest/'scene.json')['blocks']),2)
        self.assertFalse((dest/'overlay.png').exists())

    def test_r03_synthetic_occluding_edge(self):
        inputs = read_json(FIXTURES/'R03.json')
        image = np.full((480,640,3),210,'uint8')
        for i,obj in enumerate(inputs['objects']):
            cv2.fillPoly(image,[np.rint(obj.pop('outline')).astype('i')],(35+60*i,)*3)
        rows, combos = self.fit(inputs,image)
        self.assertEqual([r['selected'] for r in rows],list('CAB'))
        self.assertEqual(rows[1]['confidence'],'image_supported')
        self.assertEqual(combos['evaluated'],27)
        self.assertGreater(combos['best_stats'][1]['occluded_pixels_by_index'][2],0)

    def test_empty_scene_and_repeated_run(self):
        dest = self.cli({'objects':[]},0)
        self.assertEqual(read_json(dest/'scene.json')['blocks'],[])
        self.assertEqual(read_json(dest/'result.json')['status'],'empty')
        self.cli([self.sample()],0)
        self.assertEqual(read_json(dest/'scene.json')['blocks'],[])
        second = self.root/'out-002'
        self.assertTrue(read_json(second/'result.json')['scene_loader_verified'])
        self.assertEqual(read_image(second/'fpv.png').shape,(480,640,3))

    def test_three_full_blocks_and_held_corner(self):
        raw = [self.sample(index=i,y=y) for i,y in enumerate([100,15,-65])]
        for obj in raw:
            obj['check_bottom'] = [None,None,obj['bottom'][2],None]
            obj['bottom'][2] = None
        dest = self.cli(raw,0)
        data = read_json(dest/'result.json')
        self.assertEqual(data['coverage']['held_bottom_points'],3)
        for i,row in enumerate(data['objects']):
            self.assertEqual(row['metrics']['fit_bottom']['count'],1)
            # 已有场景在初始帧给底面留出 0.4 mm 间隙。按相机模型独立重投影。
            self.assertAlmostEqual(row['state']['bottom_mm'],.4,places=6)
            xyz = corners([310,[100,15,-65][i]],0,SIZES[i])[6]
            foot, raised = self.camera.project([xyz, xyz+[0,0,.4]])
            expected = np.linalg.norm(raised-foot)
            # MJCF 将相机高度写到 0.01 mm。此处约 2 px/mm，另计朝向取整。
            actual = row['metrics']['held_bottom']['rms_px']
            self.assertAlmostEqual(actual,expected,delta=.04)
            self.assertAlmostEqual(actual,np.linalg.norm(row['state']['uv'][6]-foot),places=8)
            self.assertIsNone(row['metrics']['visible_iou'])
            np.testing.assert_allclose(row['state']['size_mm'],SIZES[i])
            self.assertTrue((dest/f'mask_observed_{i}.png').exists())

    def test_invalid_quad_and_empty_input(self):
        obj = self.sample()
        a,b,c,d = obj['top']
        for top in [[a,b,c],[a,b,None,d],[a,c,b,d],[a,d,c,b],[a,b,c,c],[a,[640,9],c,d]]:
            with self.subTest(top=top), self.assertRaisesRegex(ValueError,r'objects\[0\].*top'):
                parse([dict(top=top)])
        for obs in [{},None,[dict(obj,id=3),dict(obj,id='3')],[dict(obj,spec='A')]]:
            with self.assertRaises(ValueError):
                parse(obs)
        out = self.cli([dict(id='bad',top=[a,c,b,d])],2)
        self.assertIn('bad',read_json(out/'error.json')['message'])
        self.assertFalse((out/'scene.json').exists())

    def test_disabled_or_uninformative_refinement(self):
        top = self.sample()['top']
        for image,flag in [(None,True),(np.zeros((480,640,3),'uint8'),True),(None,False)]:
            audit = refine(image,top,flag)
            self.assertFalse(audit['accepted'])
            self.assertEqual(audit['raw'],audit['used'])

    def test_reject_wrong_resolution(self):
        image = self.root/'bad.png'
        image.write_bytes(cv2.imencode('.png',np.zeros((640,480,3),'uint8'))[1].tobytes())
        with self.assertRaisesRegex(ValueError,'640'):
            read_image(image)

    def test_frozen_camera_and_vehicle_profile(self):
        raw = read_json(DEFAULT_CAMERA)
        intr = dict(K=raw['K'],D=raw['D'],image_wh=[640,480])
        path = self.root/'profile.json'
        path.write_text(json.dumps(dict(camera=intr)),encoding='utf8')
        cam, info = calibration(path)
        self.assertIsNotNone(info['profile_sha256'])
        np.testing.assert_array_equal(cam.angles,self.camera.angles)
        path.write_text(json.dumps(dict(camera=intr,car_id='other')),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'profile'):
            calibration(profile=path)
        raw['center_mm'][2] += .001
        path.write_text(json.dumps(raw),encoding='utf8')
        with self.assertRaisesRegex(ValueError,'camera'):
            calibration(path)
        with patch('fit95_tool_input.DEFAULT_CAMERA',path), self.assertRaisesRegex(ValueError,'冻结'):
            calibration(path)


if __name__ == '__main__':
    unittest.main()
