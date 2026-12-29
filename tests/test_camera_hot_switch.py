"""Synthetic camera hot-swap regression. Optional CSV and native PNG output."""
import csv
import hashlib
import itertools
import os
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scene_presets as sp
import sim_engine as se


def render(engine, ctx):
    engine._render_and_publish(ctx, fps=20., force_perceive=True)
    raw, meta = engine.camera_packet("native")
    pixels = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
    assert pixels.shape == (480, 640, 3) and meta["seq"] == engine.get_state()["frame_seq"]
    return raw, meta, pixels


def project(ctx, idx, points):
    k = ctx["cfg"]["camera_intrinsics"]
    mat = np.array([[k["fx"], 0., k["cx"]], [0., k["fy"], k["cy"]], [0., 0., 1.]])
    coeff = np.array(k["dist_coeffs"]) if k["apply_lens_distortion"] else None
    d = ctx["data"]
    rot = d.cam_xmat[idx].reshape(3, 3)
    xyz = (points - d.cam_xpos[idx]) @ rot * [1, -1, -1]
    return cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), mat, coeff)[0][:, 0]


def run_case(lens):
    cfg, _ = sp.build_c55_random_pick_config(dict(
        seed=94501, block_type="cube_40", camera_pitch_deg=28., arm_xy_cmd=[270., 5.]))
    cfg["camera_intrinsics"]["apply_lens_distortion"] = lens
    # Isolate geometry from the ISP noise pattern, which shifts with frame number.
    cfg["noise"].update(usb_cam_sensor_noise_std=0., usb_cam_chroma_noise_std=0.)
    engine = se.SimEngine(config=cfg, seed=94501, headless=True, record_dir=None)
    ctx = {"_renderer": se._PersistentOffscreenRenderer()}
    fresh = {"_renderer": se._PersistentOffscreenRenderer()}
    out = os.environ.get("CAMERA_AUDIT")
    rows = []
    try:
        engine._init_context(ctx, engine._scene_config)
        model, data = ctx["model"], ctx["data"]
        wide = ctx["cam_wide_id"]
        assert (wide >= 0) == lens
        cam = wide if lens else ctx["cam_id"]
        q = data.qpos.copy()
        body = ctx["blocks"][0]["body_id"]
        corners = data.xpos[body] + .020 * np.array(
            list(itertools.product((-1, 1), repeat=3))) @ data.xmat[body].reshape(3, 3).T
        keys = ("camera_pitch_deg", "camera_yaw_deg", "camera_roll_deg")
        start = tuple(ctx["cfg"][k] for k in keys)
        pitch = (start[0] + 3, *start[1:])
        for tag, angles in (("base", start), ("pitch", pitch), ("repeat", pitch),
                            ("mixed", (32., -4., 2.)), ("back", start)):
            changed = dict(zip(keys, angles))
            if tag in ("pitch", "repeat"):
                changed = {keys[0]: angles[0]}
            reply = {}
            engine._enqueue_cmd("update_config", (changed, reply))
            force = engine._drain_commands(ctx)[0]
            assert not reply and force == (tag not in ("base", "repeat"))
            assert ctx["model"] is model and ctx["data"] is data
            np.testing.assert_array_equal(q, data.qpos)
            raw, meta, frame = render(engine, ctx)
            assert meta["camera"] == ("robot_cam_wide" if lens else "robot_cam")
            ref_cfg = engine.export_scene_config()
            assert tuple(ref_cfg[k] for k in keys) == angles
            ref = se.SimEngine(config=ref_cfg, seed=94501, headless=True, record_dir=None)
            ref._init_context(fresh, ref._scene_config)
            np.testing.assert_array_equal(q, fresh["data"].qpos)
            full, _, expected = render(ref, fresh)
            error = np.linalg.norm(project(ctx, cam, corners)-project(fresh, cam, corners), axis=1)
            x = data.cam_xmat[cam].reshape(3, 3)
            main = data.cam_xmat[ctx["cam_id"]].reshape(3, 3)
            gap = np.degrees(np.arccos(np.clip((np.trace(x.T @ main)-1)/2, -1., 1.)))
            rows.append(dict(lens=lens, case=tag, seq=meta["seq"], source=meta["camera"],
                             optics=meta["optics"], angles=angles, main_wide_deg=gap,
                             projection_median_px=np.median(error), max_px=error.max(),
                             rgb_mae=cv2.absdiff(frame, expected).mean(),
                             matrix=x.ravel().tolist(), native=hashlib.sha256(raw).hexdigest(),
                             rebuild=hashlib.sha256(full).hexdigest()))
            if out and lens and tag in ("base", "pitch", "mixed"):
                for name, buf in (("hot", raw), ("rebuild", full)):
                    (Path(out) / f"{tag}_{name}.png").write_bytes(buf)
        return rows
    finally:
        for c in (ctx, fresh):
            c["_renderer"].close()


class CameraSwitchTests(unittest.TestCase):
    def test_first_native_vs_rebuild(self):
        rows = run_case(True) + run_case(False)
        if os.environ.get("CAMERA_AUDIT"):
            with (Path(os.environ["CAMERA_AUDIT"])/"frames.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        for i, row in enumerate(rows):
            with self.subTest(lens=row["lens"], case=row["case"]):
                self.assertEqual(row["seq"], i % 5 + 1)
                self.assertLess(row["main_wide_deg"], .001)
                self.assertLess(row["max_px"], .02)
                self.assertLess(row["rgb_mae"], 1.)


if __name__ == "__main__":
    unittest.main()
