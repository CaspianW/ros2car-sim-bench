"""只验证离线首帧、复核状态和输入保护，原有几何测试不变。"""
import contextlib
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import mujoco
import numpy as np

import fit95_runtime_preview as preview
from fit95_tool_input import read_json
from model_builder import DISTORT_OVERSCAN_X, DISTORT_OVERSCAN_Y
from sim_engine import SimEngine


class RuntimePreviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def invoke(self, *args):
        with contextlib.redirect_stdout(StringIO()), contextlib.redirect_stderr(StringIO()):
            return preview.main(list(map(str,args)))

    def test_wide_rgb_review_and_replay(self):
        points = Path(__file__).resolve().parents[1]/'examples'/'fit95'/'R03.json'
        out = self.root/'example'
        with patch.object(SimEngine, 'start', side_effect=AssertionError('unexpected thread')), \
                patch.object(SimEngine, '_step_physics', side_effect=AssertionError('unexpected step')):
            self.assertEqual(self.invoke('--observations',points,'--output',out),3)
            original = {p.name:p.read_bytes() for p in out.iterdir()}
            self.assertEqual(self.invoke('--scene',out/'scene.json','--output',out),3)
        self.assertEqual({p.name:p.read_bytes() for p in out.iterdir()},original)
        self.assertEqual((self.root/'example-002'/'runtime_fpv.png').read_bytes(),original['runtime_fpv.png'])
        doc = read_json(out/'runtime_preview.json')
        self.assertEqual((doc['frame_seq'],doc['time_s'],doc['blocks']),(1,0.,2))
        self.assertEqual(doc['scene_sha256'],read_json(out/'result.json')['scene_sha256'])
        self.assertEqual(doc['reconstruction_status'],'review')
        self.assertIn('runtime_compare.png',original)

        # 独立走宽视场渲染与引擎成像处理，核对 RGB 排列和编码前帧。
        e = SimEngine(config_path=str(out/'scene.json'),record_dir=None)
        ctx = {}
        e._init_context(ctx,e._scene_config)
        with mujoco.Renderer(ctx['model'],height=480+2*DISTORT_OVERSCAN_Y,width=640+2*DISTORT_OVERSCAN_X) as r:
            r.update_scene(ctx['data'],camera='robot_cam_wide',scene_option=ctx['opt_fp'])
            expected = e._apply_camera_realism(ctx,r.render().copy())
        actual = cv2.imdecode(np.frombuffer(original['runtime_fpv.png'],np.uint8),1)[:,:,::-1]
        np.testing.assert_array_equal(actual,expected)
        self.assertNotEqual(original['fpv.png'],original['runtime_fpv.png'])

    def test_refuse_silent_preset_fallback(self):
        scene = self.root/'partial.json'
        scene.write_text('{"blocks":[]}',encoding='utf8')
        self.assertEqual(self.invoke('--scene',scene,'--output',self.root/'out'),2)
        self.assertFalse((self.root/'out'/'runtime_fpv.png').exists())

    def test_scene_rejects_overrides(self):
        with self.assertRaises(SystemExit) as err:
            self.invoke('--scene','scene.json','--camera','camera.json','--output',self.root/'out')
        self.assertEqual(err.exception.code,2)
        self.assertFalse((self.root/'out').exists())
