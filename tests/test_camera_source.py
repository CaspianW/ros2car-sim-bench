"""Regression checks for the native camera and viewer split."""
import base64
import hashlib
import threading
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import shadow_video_studio as studio
import sim_engine as engine


class CameraSourceTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((480, 640, 3), np.uint8)
        self.hd = np.zeros((960, 1280, 3), np.uint8)
        self.png = cv2.imencode(".png", self.image)[1].tobytes()
        self.url = "http://localhost/api/frame.png"

    def fetch(self, raw, headers, redirected=False):
        opener = MagicMock()
        reply = opener.open.return_value.__enter__.return_value
        reply.geturl.return_value = self.url if not redirected else self.url.replace("frame", "view/first")
        reply.read.return_value = raw
        reply.headers = headers
        with patch.object(studio, "_http_opener", return_value=opener):
            try:
                return studio._fetch_native("http://localhost/")
            finally:
                opener.open.assert_called_once_with(self.url, timeout=10.0)

    def test_legacy_endpoint_keeps_missing_timestamps_unknown(self):
        raw, image, meta = self.fetch(self.png, {})
        self.assertEqual(raw, self.png)
        self.assertEqual(meta["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(meta["original_wh"], [640, 480])
        self.assertEqual(meta["endpoint"], "/api/frame.png")
        self.assertEqual(image.shape, self.image.shape)
        for key in ("source", "seq", "published_monotonic_s", "sim_time_s", "exposure_unix_ns"):
            self.assertIsNone(meta[key])

    def test_no_hd_redirect_jpeg_or_remap_failure(self):
        for raw, headers, redirect in [
            (self.png, {}, True),
            (self.png, {"X-Frame-Source": "headless-native"}, False),
            (self.png, {"X-Width": "1280"}, False),
            (self.png, {"X-Optics": "remap-failed"}, False),
            (cv2.imencode(".jpg", self.image)[1].tobytes(), {}, False),
            (cv2.imencode(".png", self.hd)[1].tobytes(), {}, False),
        ]:
            with self.subTest(headers=headers, length=len(raw), redirect=redirect):
                with self.assertRaises(ValueError):
                    self.fetch(raw, headers, redirect)

    def test_no_measurement_resize(self):
        for a, b in [(self.image, self.hd), (self.hd, self.image)]:
            with self.assertRaisesRegex(ValueError, "640x480"):
                studio._measure_block_pixel_errors(a, b, [])
            with self.assertRaisesRegex(ValueError, "640x480"):
                studio._build_overlay_and_sbs(a, b, None)

    def test_stream_provenance_and_state(self):
        raw, _, meta = self.fetch(self.png, {"X-Frame-Source": "native", "X-Frame-Seq": "5"})
        row = dict(first_b64=base64.b64encode(raw), first_meta=meta, state={"frame_seq": 6})
        meta.update(state_seq=6, same_state_seq=False)
        studio._check_stream_frame(row, "first_b64")
        for change in (dict(endpoint="/api/view/first.png"), dict(sha256="0"),
                       dict(original_wh=[1280, 960]), dict(same_state_seq=True)):
            with self.assertRaises(ValueError):
                studio._check_stream_frame(dict(row, first_meta=dict(meta, **change)), "first_b64")
        with self.assertRaisesRegex(ValueError, "640x480"):
            studio._check_stream_frame(dict(first_b64=base64.b64encode(cv2.imencode(".png", self.hd)[1])),
                                       "first_b64")

    def test_delayed_encoder_keeps_own_sequence(self):
        e = engine.SimEngine.__new__(engine.SimEngine)
        e._lock = threading.Lock()
        e._frame_png_seq, e._frame_seq = -1, 1
        e._frame_fp_rgb, e._native_meta = self.image, dict(seq=1)

        def encode(rgb):
            with e._lock:
                e._frame_seq, e._native_meta = 2, dict(seq=2)
                e._frame_fp_rgb = self.image + 1
            return self.png

        with patch.object(engine, "_encode_png", side_effect=encode):
            self.assertEqual(e.camera_packet("native"), (self.png, dict(seq=1)))
        self.assertEqual(e._frame_png_seq, -1)
        png, meta = e.camera_packet("native")
        self.assertEqual(meta["seq"], 2)
        self.assertEqual(e._frame_png_seq, 2)
        np.testing.assert_array_equal(studio._native_png(png), self.image + 1)

    def test_gui_lens_map_tracks_native_grid_only_on_request(self):
        from scene_presets import build_c55_random_pick_config
        cfg, _ = build_c55_random_pick_config({"seed": 2026})
        for options in ({}, {"hd_lens": True}, {"headless": True, "hd_lens": True}):
            with self.subTest(options=options):
                e = engine.SimEngine(config=cfg, record_dir=None, **options)
                ctx = {}
                e._init_context(ctx, e._scene_config)
                self.assertIsNotNone(ctx["dist_maps_wide"])
                if not options.get("hd_lens") or options.get("headless"):
                    self.assertIsNone(ctx["hd_maps"])
                    continue
                hd = np.stack(ctx["hd_maps"])
                self.assertEqual(hd.shape, (2, 960, 1280))
                np.testing.assert_allclose(hd[:, ::2, ::2] / 2, ctx["dist_maps_wide"], rtol=0, atol=1e-4)
