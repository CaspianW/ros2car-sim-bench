#!/usr/bin/env python3
"""Offline self-test & real-20261223 regression suite for shadow_video_studio.py.

Uses an ephemeral localhost mock HTTP server on a random free port (NEVER port 8765)
and strictly reads (never modifies) ros2car_sim, ros2-car-pick, or 20261223 field data.
"""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
STUDIO_DIR = REPO_DIR
STUDIO_SCRIPT = REPO_DIR / "shadow_video_studio.py"
_FIELD_ENV = os.environ.get("ROS2CAR_SHADOW_FIELD_DIR", "").strip()
REAL_FIELD_DIR = Path(_FIELD_ENV) if _FIELD_ENV else None

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import shadow_video_studio as svs  # noqa: E402


def _project_world_xy_to_uv(wx, wy, height_mm=30.0, pitch_deg=31.3):
    """Simple pinhole projection matching c55 camera (X_cam=85.9mm, Z_cam=155mm) for synthetic test rendering."""
    fx, fy = 492.11, 495.42
    cx, cy = 315.25, 243.66
    cam_x, cam_z = 0.0859, 0.1550
    dx = float(wx) - cam_x
    dy = float(wy)
    dz = (float(height_mm) / 1000.0) - cam_z
    th = math.radians(pitch_deg)
    zc = max(0.05, dx * math.cos(th) - dz * math.sin(th))
    xc = -dy
    yc = -dx * math.sin(th) - dz * math.cos(th)
    u = cx + fx * (xc / zc)
    v = cy + fy * (yc / zc)
    return u, v, zc


def _hex_to_bgr(hex_str):
    s = str(hex_str or "#d6b037").lstrip("#")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return (b, g, r)


def _render_synthetic_table(blocks, pitch_deg=31.3, width=640, height=480, third_person=False, tick=0):
    img = np.full((height, width, 3), (140, 168, 206), dtype=np.uint8)
    for x in range(80, width, 140):
        cv2.line(img, (x, 0), (x, height), (124, 150, 186), 1)
    if third_person:
        cv2.rectangle(img, (40, 40), (width - 40, height - 40), (112, 134, 168), 3)
        cv2.putText(img, f"MOCK 3RD PERSON tick={tick}", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (30, 40, 55), 3, cv2.LINE_AA)
    scale_x = width / 640.0
    scale_y = height / 480.0
    for b in blocks:
        pos = b.get("pos_m") or [0.24, 0.0]
        sz = b.get("size_mm") or [30.0, 30.0, 30.0]
        u, v, zc = _project_world_xy_to_uv(pos[0], pos[1], height_mm=sz[2] * 0.5, pitch_deg=pitch_deg)
        rad_u = int(round((sz[0] / 2000.0) * 492.0 / zc * scale_x))
        rad_v = int(round((sz[2] / 2000.0) * 495.0 / zc * scale_y))
        cu = int(round(u * scale_x))
        cv_y = int(round(v * scale_y))
        bgr = _hex_to_bgr(b.get("color"))
        cv2.rectangle(img, (cu - rad_u, cv_y - rad_v), (cu + rad_u, cv_y + rad_v), bgr, -1)
        cv2.rectangle(img, (cu - rad_u, cv_y - rad_v), (cu + rad_u, cv_y + rad_v), (25, 25, 25), 2)
    return img


class _MockSimState:
    def __init__(self):
        self.lock = threading.Lock()
        self.pitch_deg = 31.3
        self.yaw_deg = 5.55
        self.roll_deg = 0.15
        self.blocks = []
        self.arm_xyz = [250.0, 0.0, 110.0]
        self.pump_on = False
        self.attached_block = None
        self.seal_cov = 0.0
        self.poll_tick = 0
        self.requests = []
        self.shadow_report = {
            "ok": True,
            "preset": "c55_twin_31deg",
            "seed": 2026,
            "step_count": 4,
            "accepted_count": 3,
            "dropped_count": 1,
            "dropped_by_reason": {"post_pump_uart_drop": 1},
            "steps": [],
        }


def _start_mock_server():
    st = _MockSimState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send(self, code, content_type, body_bytes):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body_bytes)))
            self.end_headers()
            self.wfile.write(body_bytes)

        def do_GET(self):
            with st.lock:
                st.poll_tick += 1
                tick = st.poll_tick
                blocks = list(st.blocks)
                pitch = st.pitch_deg
                if tick >= 4:
                    st.arm_xyz = [260.0, 25.0, -14.0]
                    st.pump_on = True
                    st.seal_cov = 0.96
                    st.attached_block = "yellow_40"

                if self.path in ("/api/frame.png", "/api/view/first.png"):
                    img = _render_synthetic_table(blocks, pitch_deg=pitch, width=640, height=480, tick=tick)
                    ok, buf = cv2.imencode(".png", img)
                    self._send(200, "image/png", buf.tobytes())
                    return
                if self.path == "/api/view/first.jpg":
                    img = _render_synthetic_table(blocks, pitch_deg=pitch, width=640, height=480, tick=tick)
                    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    self._send(200, "image/jpeg", buf.tobytes())
                    return
                if self.path == "/api/view/third.jpg":
                    img = _render_synthetic_table(blocks, pitch_deg=pitch, width=1280, height=960, third_person=True, tick=tick)
                    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                    self._send(200, "image/jpeg", buf.tobytes())
                    return
                if self.path == "/api/state":
                    payload = {
                        "arm_cmd_xyz": list(st.arm_xyz),
                        "arm_actual_xyz": list(st.arm_xyz),
                        "pump_on": st.pump_on,
                        "attached_block": st.attached_block,
                        "accepted_by_firmware": True,
                        "dropped_reason": None,
                        "arm_moving": False,
                        "sim_time_s": round(tick * 0.1, 2),
                        "wall_time_s": round(tick * 0.1, 2),
                        "cup_observation": {
                            "cup_seal_coverage": st.seal_cov,
                            "cup_seal_candidate": st.attached_block,
                            "cup_uv_640": [320.5, 250.2],
                            "nut_uv_640": [320.0, 232.0],
                        },
                    }
                    self._send(200, "application/json", json.dumps(payload).encode("utf-8"))
                    return
                if self.path == "/api/shadow/report":
                    self._send(200, "application/json", json.dumps(st.shadow_report).encode("utf-8"))
                    return
            self._send(404, "application/json", b'{"error":"not_found"}')

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n) if n > 0 else b"{}"
            body = json.loads(raw.decode("utf-8")) if raw else {}
            with st.lock:
                st.requests.append((self.path, body))
                if self.path == "/api/scene/c55_random_pick":
                    st.pitch_deg = float(body.get("camera_pitch_deg", 31.3))
                    st.yaw_deg = float(body.get("camera_yaw_deg", 5.55))
                    st.roll_deg = float(body.get("camera_roll_deg", 0.15))
                    st.blocks = []
                    resp = {
                        "ok": True,
                        "scene_config": {
                            "preset": "c55_twin_31deg",
                            "camera_pitch_deg": st.pitch_deg,
                            "camera_yaw_deg": st.yaw_deg,
                            "camera_roll_deg": st.roll_deg,
                            "camera_intrinsics": dict(svs.DEFAULT_C55_INTRINSICS),
                            "car": {"arm_scale": dict(svs.DEFAULT_C55_ARM_SCALE)},
                            "blocks": [],
                            "targets": [],
                        },
                    }
                    self._send(200, "application/json", json.dumps(resp).encode("utf-8"))
                    return
                if self.path == "/api/scene/config":
                    if "blocks" in body:
                        st.blocks = list(body["blocks"])
                    if isinstance(body.get("car"), dict) and "arm_xyz" in body["car"]:
                        st.arm_xyz = list(body["car"]["arm_xyz"])
                    resp = {"ok": True, "scene_config": {"blocks": st.blocks, "targets": body.get("targets", [])}}
                    self._send(200, "application/json", json.dumps(resp).encode("utf-8"))
                    return
            self._send(404, "application/json", b'{"error":"not_found"}')

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = int(srv.server_address[1])
    assert port != 8765, "ephemeral test port must never collide with 8765"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, st, f"http://127.0.0.1:{port}"


def _run_cli(*cli_args):
    cmd = [sys.executable, "-B", str(STUDIO_SCRIPT), *[str(a) for a in cli_args]]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60.0)


def _check_video(mp4_path, expected_w, expected_h):
    p = Path(mp4_path)
    if not p.is_file() or p.stat().st_size < 1024:
        return False, 0, (0, 0)
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return False, 0, (0, 0)
    frames = 0
    shape = (0, 0)
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frames += 1
        shape = (frame.shape[1], frame.shape[0])
    cap.release()
    return (frames > 0 and shape == (expected_w, expected_h)), frames, shape


class ShadowVideoStudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv, cls.mock_state, cls.base_url = _start_mock_server()
        cls.tmp_root = Path(tempfile.mkdtemp(prefix="shadow_studio_test_"))

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def test_01_sync_scene_fallback_bottom_contour_and_scan_json(self):
        """sync-scene converts yellow:40 + green:30 coords, generates overlay/SBS PNGs, and fallback --auto-refine reduces px error."""
        sdir = self.tmp_root / "sync_test"
        sdir.mkdir(parents=True, exist_ok=True)

        gt_blocks = [
            {"name": "yellow_40", "size_mm": [40.0, 40.0, 40.0], "pos_m": [0.258, 0.036], "color": "#d6b037"},
            {"name": "green_30", "size_mm": [30.0, 30.0, 30.0], "pos_m": [0.242, -0.042], "color": "#009e77"},
        ]
        real_img = _render_synthetic_table(gt_blocks, pitch_deg=31.3, width=640, height=480)
        real_png = sdir / "t_sync_overview.png"
        cv2.imwrite(str(real_png), real_img)

        proc = _run_cli(
            "sync-scene",
            "--sim-url", self.base_url,
            "--real-scene", str(real_png),
            "--out-dir", str(sdir),
            "--block", "yellow:40:262,18,0",
            "--block", "green:30:238,-24,5",
            "--auto-refine",
        )
        self.assertEqual(proc.returncode, 0, f"sync-scene failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        res = json.loads(proc.stdout)
        self.assertEqual(res["status"], "SCENE_SYNCED")
        self.assertEqual(len(res["blocks"]), 2)
        self.assertEqual(res["blocks"][0]["size_mm"], [40.0, 40.0, 40.0])
        self.assertEqual(res["blocks"][0]["color"], "#d6b037")
        self.assertAlmostEqual(res["blocks"][0]["mass"], 0.060, places=3)
        self.assertEqual(res["blocks"][1]["size_mm"], [30.0, 30.0, 30.0])
        self.assertEqual(res["blocks"][1]["color"], "#009e77")
        self.assertAlmostEqual(res["blocks"][1]["mass"], 0.025, places=3)

        ov_p = Path(res["overlay_png"])
        sbs_p = Path(res["side_by_side_png"])
        self.assertTrue(ov_p.is_file() and ov_p.name == "init_overlay_real_vs_sim.png")
        self.assertTrue(sbs_p.is_file() and sbs_p.name == "init_side_by_side.png")
        self.assertEqual(cv2.imread(str(ov_p)).shape[:2], (480, 640))
        self.assertEqual(cv2.imread(str(sbs_p)).shape[1], 1280)

        self.assertIsNotNone(res["before_rms_px"])
        self.assertIsNotNone(res["after_rms_px"])
        self.assertGreater(res["before_rms_px"], 10.0)
        self.assertLess(res["after_rms_px"], res["before_rms_px"] * 0.50)

    def test_02_record_start_status_stop_default_900s_and_shadow_report(self):
        """record start defaults to max_sec=900, runs detached, writes UTC ms _sim_stream.jsonl, and saves shadow_report.json."""
        rdir = self.tmp_root / "rec_test"
        rdir.mkdir(parents=True, exist_ok=True)
        with self.mock_state.lock:
            self.mock_state.poll_tick = 0

        # Omit --max-sec to verify default is now 900s (not 600s)
        p_start = _run_cli(
            "record", "start",
            "--sim-url", self.base_url,
            "--out-dir", str(rdir),
            "--fps", "10",
        )
        self.assertEqual(p_start.returncode, 0, f"record start failed:\n{p_start.stderr}")
        st_start = json.loads(p_start.stdout)
        self.assertEqual(st_start["status"], "SIM_RECORDING_STARTED")
        self.assertAlmostEqual(float(st_start["max_sec"]), 900.0, places=1)
        self.assertGreaterEqual(st_start["frames"], 1)

        time.sleep(1.0)

        p_stat = _run_cli("record", "status", "--out-dir", str(rdir))
        self.assertEqual(p_stat.returncode, 0, p_stat.stderr)
        st_mid = json.loads(p_stat.stdout)
        self.assertTrue(st_mid.get("alive"), f"worker should still be alive: {st_mid}")
        self.assertGreaterEqual(int(st_mid.get("frames", 0)), 4)

        p_stop = _run_cli("record", "stop", "--out-dir", str(rdir), "--sim-url", self.base_url)
        self.assertEqual(p_stop.returncode, 0, p_stop.stderr)
        st_stop = json.loads(p_stop.stdout)
        self.assertEqual(st_stop["status"], "SIM_RECORDING_STOPPED")
        self.assertEqual(st_stop["state"], "STOPPED")
        self.assertTrue((rdir / "shadow_report.json").is_file())

        lines = [json.loads(ln) for ln in (rdir / "_sim_stream.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(lines), 6)
        self.assertTrue(any((r["state"] or {}).get("attached_block") == "yellow_40" for r in lines))
        self.assertGreaterEqual(max(float((r["state"] or {}).get("cup_seal_coverage", 0.0)) for r in lines), 0.95)

    def test_03_compile_3pane_basename_cup_matching_and_fidelity_report(self):
        """compile matches capture cup UV by basename+ts_ms (incl. du_dv + top_center_px), outputs 5 MP4s & fidelity reports."""
        cdir = self.tmp_root / "compile_test"
        cdir.mkdir(parents=True, exist_ok=True)

        t0_ms = 1766480000000
        blocks_y = [{"name": "yellow_40", "size_mm": [40.0, 40.0, 40.0], "pos_m": [0.255, 0.028], "color": "#d6b037"}]

        real_stream = cdir / "_live_stream.jsonl"
        sim_stream = cdir / "_sim_stream.jsonl"

        with open(real_stream, "w", encoding="utf-8") as fr:
            for i in range(22):
                img = _render_synthetic_table(blocks_y, width=640, height=480, tick=i)
                _, jb = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                ts = t0_ms + i * 100
                fr.write(json.dumps({"ts_ms": ts, "car_ts_ms": ts, "b64": base64.b64encode(jb.tobytes()).decode("ascii")}) + "\n")

        with open(sim_stream, "w", encoding="utf-8") as fs:
            for i in range(22):
                ts = t0_ms + 100 + i * 100
                fp_img = _render_synthetic_table(blocks_y, width=640, height=480, tick=i)
                tp_img = _render_synthetic_table(blocks_y, width=1280, height=960, third_person=True, tick=i)
                _, jb1 = cv2.imencode(".jpg", fp_img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                _, jb3 = cv2.imencode(".jpg", tp_img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                pump_on = i >= 8
                attached = "yellow_40" if i >= 14 else None
                seal = 0.0 if i < 10 else (0.65 if i < 14 else 0.97)
                z_cmd = 110.0 - min(124.0, i * 10.0) if i < 16 else 85.0
                fs.write(json.dumps({
                    "ts_ms": ts,
                    "first_b64": base64.b64encode(jb1.tobytes()).decode("ascii"),
                    "third_b64": base64.b64encode(jb3.tobytes()).decode("ascii"),
                    "state": {
                        "arm_cmd_xyz": [260.0, 25.0, z_cmd],
                        "arm_actual_xyz": [259.6, 24.8, z_cmd + 0.4],
                        "pump_on": pump_on,
                        "attached_block": attached,
                        "cup_seal_coverage": seal,
                        "sim_cup_uv": [318.0, 246.0],
                        "accepted_by_firmware": True,
                    },
                }) + "\n")

        # Sibling perceive.json so du_dv reconstructs exact cup_uv
        (cdir / "b1_yellow").mkdir(exist_ok=True)
        (cdir / "b1_yellow" / "perceive.json").write_text(json.dumps({
            "block": {"target_label": "yellow", "top_center_px": [300.0, 250.0]},
            "guidance": {"effective_top_center_px": [300.0, 250.0]},
        }), encoding="utf-8")

        trace1 = cdir / "shadow_trace_b1.jsonl"
        trace2 = cdir / "shadow_trace_b2.jsonl"
        t1_rows = [
            {
                "ok": True, "seq": 1, "ts_ms": t0_ms + 300, "cmd_type": "arm",
                "payload": {"x": 260.0, "y": 25.0, "z": 60.0},
                "sim": {"accepted_by_firmware": True, "sim_cmd_xyz": [260.0, 25.0, 60.0], "cup_seal_coverage": 0.0},
            },
            {
                "ok": True, "seq": 2, "ts_ms": t0_ms + 600, "cmd_type": "capture",
                "payload": {},
                "real_meta": {"real_image": "<USER_HOME>/.local/state/ros2-car-pick-c55/work/a1_d1_z0.png"},
                "sim": {"accepted_by_firmware": True, "sim_cup_uv": [318.0, 246.0], "cup_seal_coverage": 0.0},
            },
            {
                "ok": True, "seq": 3, "ts_ms": t0_ms + 900, "cmd_type": "pump",
                "payload": {"on": True},
                "sim": {"accepted_by_firmware": True, "pump_on": True},
            },
        ]
        t2_rows = [
            {
                "ok": True, "seq": 4, "ts_ms": t0_ms + 1100, "cmd_type": "arm",
                "payload": {"x": 260.0, "y": 25.0, "z": -14.0},
                "sim": {"accepted_by_firmware": False, "dropped_reason": "post_pump_uart_drop"},
            },
            {
                "ok": True, "seq": 5, "ts_ms": t0_ms + 1400, "cmd_type": "arm",
                "payload": {"x": 260.0, "y": 25.0, "z": -14.0},
                "sim": {"accepted_by_firmware": True, "attached_block": "yellow_40", "cup_seal_coverage": 0.97},
            },
            {
                "ok": True, "seq": 6, "ts_ms": t0_ms + 1700, "cmd_type": "capture",
                "payload": {},
                "real_meta": {"real_image": "work/a1_d2_z-5.png"},
                "sim": {"accepted_by_firmware": True, "sim_cup_uv": [319.0, 251.0], "attached_block": "yellow_40", "cup_seal_coverage": 0.97},
            },
        ]
        trace1.write_text("\n".join(json.dumps(r) for r in t1_rows) + "\n", encoding="utf-8")
        trace2.write_text("\n".join(json.dumps(r) for r in t2_rows) + "\n", encoding="utf-8")

        # Event 1 uses du_dv + top_center_px -> [300+22, 250-1] = [322, 249] vs [318, 246] -> err=5.0px
        # Event 2 uses direct cup_uv -> [325, 259] vs [319, 251] -> err=10.0px
        pe_path = cdir / "perceive_events.jsonl"
        pe_path.write_text("\n".join([
            json.dumps({"ts_ms": t0_ms + 1200, "image": "a1_d1_z0.png", "target_label": "yellow", "cup_status": "OK", "du_dv": [22.0, -1.0], "contact": False}),
            json.dumps({"ts_ms": t0_ms + 2300, "image": "a1_d2_z-5.png", "target_label": "yellow", "cup_status": "OK", "cup_uv": [325.0, 259.0], "contact": True}),
        ]) + "\n", encoding="utf-8")

        sr_path = cdir / "shadow_report.json"
        sr_path.write_text(json.dumps(self.mock_state.shadow_report), encoding="utf-8")

        proc = _run_cli(
            "compile",
            "--real-stream", str(real_stream),
            "--sim-stream", str(sim_stream),
            "--shadow-trace", str(trace1), str(trace2),
            "--shadow-report", str(sr_path),
            "--perceive-events", str(pe_path),
            "--real-attached", "yellow_40",
            "--out-dir", str(cdir),
            "--fps", "10",
            "--speed", "1.0",
        )
        self.assertEqual(proc.returncode, 0, f"compile failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        out = json.loads(proc.stdout)
        self.assertEqual(out["status"], "COMPILED")
        self.assertEqual(out["timeline_mode"], "intersection")

        expected_vids = {
            "video_real_vs_sim_3pane.mp4": (1924, 560),
            "video_real_fpv.mp4": (640, 480),
            "video_sim_dualview.mp4": (1280, 480),
            "video_sim_first.mp4": (640, 480),
            "video_sim_third.mp4": (640, 480),
        }
        for fname, (ew, eh) in expected_vids.items():
            ok, n_f, shp = _check_video(cdir / fname, ew, eh)
            self.assertTrue(ok, f"{fname} invalid: frames={n_f}, shape={shp}, expected={(ew, eh)}")
            self.assertEqual(n_f, out["compiled_frames"])

        rep = json.loads((cdir / "fidelity_report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["cup_uv_consistency"]["matched_capture_count"], 2)
        self.assertAlmostEqual(rep["cup_uv_consistency"]["mean_err_px"], 7.5, places=1)
        self.assertAlmostEqual(rep["cup_uv_consistency"]["median_err_px"], 7.5, places=1)
        self.assertTrue(rep["suction_outcome"]["outcome_match"])

    def test_04_real_20261223_4corner_geometric_solver_and_profile_sync(self):
        """Real 20261223 perceive.json + camera_arm_profile.json solve yellow_40 & green_30 3D pose+yaw accurately."""
        if REAL_FIELD_DIR is None or not REAL_FIELD_DIR.is_dir():
            self.skipTest("optional ROS2CAR_SHADOW_FIELD_DIR field dataset not configured")
        sdir = self.tmp_root / "real_20261223_sync"
        sdir.mkdir(parents=True, exist_ok=True)
        with self.mock_state.lock:
            self.mock_state.requests.clear()

        proc = _run_cli(
            "sync-scene",
            "--sim-url", self.base_url,
            "--real-scene", str(REAL_FIELD_DIR / "sync_overview.png"),
            "--profile", str(REAL_FIELD_DIR / "camera_arm_profile.json"),
            "--scan-json", str(REAL_FIELD_DIR / "b1_yellow40" / "perceive.json"),
            "--scan-json", str(REAL_FIELD_DIR / "b2_green30" / "perceive.json"),
            "--out-dir", str(sdir),
            "--auto-refine",  # Must NOT corrupt 4corner_geom solved blocks!
        )
        self.assertEqual(proc.returncode, 0, f"real sync-scene failed:\n{proc.stderr}")
        res = json.loads(proc.stdout)

        # Profile camera_pitch_deg=30.37, camera_yaw_deg=4.46, camera_roll_deg=1.2 synchronized & default tier is shadow_twin
        cp = res["camera_pose_deg"]
        self.assertAlmostEqual(cp["pitch"], 30.37, places=2)
        self.assertAlmostEqual(cp["yaw"], 4.46, places=2)
        self.assertAlmostEqual(cp["roll"], 1.2, places=2)
        self.assertEqual(res["realism_tier"], "shadow_twin")
        self.assertEqual(res["primary_alignment_metric"], "corner_4c_rms_px")
        self.assertIsNotNone(res["corner_4c_rms_px"])
        self.assertLessEqual(res["corner_4c_rms_px"], 3.5)
        self.assertEqual(res["arm_scale_sync"]["source"], "profile_scaled")

        by_name = {d["name"]: d for d in res["block_solve_details"]}
        y40 = by_name["yellow_40"]
        g30 = by_name["green_30"]
        self.assertEqual(y40["solved_by"], "4corner_geom")
        self.assertEqual(g30["solved_by"], "4corner_geom")
        self.assertLessEqual(y40["corner_rms_px"], 4.0)
        self.assertLessEqual(g30["corner_rms_px"], 4.0)

        # Yellow 40mm near real landing [0.244..0.264, 0.040..0.052], yaw +20..+28 deg (NOT pushed to 0.278m!)
        self.assertGreaterEqual(y40["pos_m"][0], 0.240)
        self.assertLessEqual(y40["pos_m"][0], 0.264)
        self.assertGreaterEqual(y40["pos_m"][1], 0.040)
        self.assertLessEqual(y40["pos_m"][1], 0.052)
        self.assertGreaterEqual(y40["yaw_deg"], 20.0)
        self.assertLessEqual(y40["yaw_deg"], 28.0)

        # Green 30mm near real landing [0.240..0.262, -0.036..-0.022], yaw -42..-33 deg
        self.assertGreaterEqual(g30["pos_m"][0], 0.240)
        self.assertLessEqual(g30["pos_m"][0], 0.262)
        self.assertGreaterEqual(g30["pos_m"][1], -0.036)
        self.assertLessEqual(g30["pos_m"][1], -0.022)
        self.assertGreaterEqual(g30["yaw_deg"], -42.0)
        self.assertLessEqual(g30["yaw_deg"], -33.0)

    def test_05_real_20261223_compile_cup_uv_matching(self):
        """Real 20261223 shadow_trace + perceive_events produce matched_capture_count > 0 (fixing 0-pair bug)."""
        if REAL_FIELD_DIR is None or not REAL_FIELD_DIR.is_dir():
            self.skipTest("optional ROS2CAR_SHADOW_FIELD_DIR field dataset not configured")
        odir = self.tmp_root / "real_20261223_fidelity"
        odir.mkdir(parents=True, exist_ok=True)
        proc = _run_cli(
            "compile",
            "--report-only",
            "--shadow-trace",
            str(REAL_FIELD_DIR / "b1_yellow40_shadow_trace.jsonl"),
            str(REAL_FIELD_DIR / "b2_green30_shadow_trace.jsonl"),
            "--shadow-report", str(REAL_FIELD_DIR / "shadow_report.json"),
            "--perceive-events",
            str(REAL_FIELD_DIR / "b1_yellow40_perceive_events.jsonl"),
            str(REAL_FIELD_DIR / "b2_green30_perceive_events.jsonl"),
            "--out-dir", str(odir),
        )
        self.assertEqual(proc.returncode, 0, f"compile --report-only failed:\n{proc.stderr}")
        rep = json.loads((odir / "fidelity_report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["shadow_commands"]["total_commands"], 97)
        self.assertEqual(rep["shadow_commands"]["firmware_accepted_count"], 93)
        self.assertEqual(rep["shadow_commands"]["firmware_dropped_count"], 4)
        uv = rep["cup_uv_consistency"]
        self.assertGreaterEqual(uv["matched_capture_count"], 20, f"Expected >=20 matched captures, got {uv}")
        self.assertIsNotNone(uv["median_err_px"])
        self.assertIsNotNone(uv["mean_err_px"])
        self.assertGreater(uv["median_err_px"], 0.0)
        self.assertLess(uv["median_err_px"], 60.0)

    def test_06_compile_trim_idle_sec_and_speed_2x(self):
        """--trim-idle-sec 4.0 compresses long Agent-thinking pauses to 0.4s with FAST-FWD IDLE badge and works with --speed 2.0."""
        idir = self.tmp_root / "idle_trim_test"
        idir.mkdir(parents=True, exist_ok=True)

        t0_ms = 1766490000000
        blocks_y = [{"name": "yellow_40", "size_mm": [40.0, 40.0, 40.0], "pos_m": [0.255, 0.028], "color": "#d6b037"}]
        real_stream = idir / "_live_stream.jsonl"
        sim_stream = idir / "_sim_stream.jsonl"
        trace_p = idir / "shadow_trace.jsonl"

        # 16.0 seconds at 5 fps (81 frames): active 0..2.5s, pure idle 2.5..13.5s (11s gap!), active 13.5..16.0s
        fp_img = _render_synthetic_table(blocks_y, width=640, height=480, tick=0)
        tp_img = _render_synthetic_table(blocks_y, width=640, height=480, third_person=True, tick=0)
        _, jb1 = cv2.imencode(".jpg", fp_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        _, jb3 = cv2.imencode(".jpg", tp_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        b1 = base64.b64encode(jb1.tobytes()).decode("ascii")
        b3 = base64.b64encode(jb3.tobytes()).decode("ascii")

        with open(real_stream, "w", encoding="utf-8") as fr, open(sim_stream, "w", encoding="utf-8") as fs:
            for i in range(81):
                ts = t0_ms + i * 200
                t_s = i * 0.2
                fr.write(json.dumps({"ts_ms": ts, "b64": b1}) + "\n")
                if t_s <= 2.4:
                    z_v = 110.0 - t_s * 20.0
                    moving = True
                elif t_s < 13.6:
                    z_v = 62.0
                    moving = False
                else:
                    z_v = 62.0 - (t_s - 13.6) * 25.0
                    moving = True
                fs.write(json.dumps({
                    "ts_ms": ts,
                    "first_b64": b1,
                    "third_b64": b3,
                    "state": {
                        "arm_cmd_xyz": [260.0, 25.0, round(z_v, 1)],
                        "arm_actual_xyz": [260.0, 25.0, round(z_v, 1)],
                        "arm_moving": moving,
                        "pump_on": t_s >= 14.0,
                        "attached_block": "yellow_40" if t_s >= 15.0 else None,
                        "cup_seal_coverage": 0.96 if t_s >= 15.0 else 0.0,
                    },
                }) + "\n")

        trace_p.write_text("\n".join([
            json.dumps({"ok": True, "seq": 1, "ts_ms": t0_ms + 400, "cmd_type": "arm", "payload": {"x": 260, "y": 25, "z": 62}, "sim": {"accepted_by_firmware": True}}),
            json.dumps({"ok": True, "seq": 2, "ts_ms": t0_ms + 14000, "cmd_type": "pump", "payload": {"on": True}, "sim": {"accepted_by_firmware": True}}),
        ]) + "\n", encoding="utf-8")

        out_1x = idir / "out_1x"
        out_2x = idir / "out_2x"
        p1 = _run_cli(
            "compile", "--real-stream", str(real_stream), "--sim-stream", str(sim_stream),
            "--shadow-trace", str(trace_p), "--out-dir", str(out_1x),
            "--fps", "10", "--speed", "1.0", "--trim-idle-sec", "4.0",
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        r1 = json.loads(p1.stdout)
        self.assertEqual(r1["idle_stats"]["idle_segments_trimmed"], 1)
        self.assertGreaterEqual(r1["idle_stats"]["idle_seconds_saved"], 6.0)
        self.assertLess(r1["duration_s"], 10.5, f"Expected trimmed duration < 10.5s, got {r1['duration_s']}s")
        ok1, n1, _ = _check_video(out_1x / "video_real_vs_sim_3pane.mp4", 1924, 560)
        self.assertTrue(ok1 and n1 == r1["compiled_frames"])

        p2 = _run_cli(
            "compile", "--real-stream", str(real_stream), "--sim-stream", str(sim_stream),
            "--shadow-trace", str(trace_p), "--out-dir", str(out_2x),
            "--fps", "10", "--speed", "2.0", "--trim-idle-sec", "4.0",
        )
        self.assertEqual(p2.returncode, 0, p2.stderr)
        r2 = json.loads(p2.stdout)
        self.assertEqual(r2["idle_stats"]["idle_segments_trimmed"], 1)
        self.assertLess(r2["duration_s"], r1["duration_s"] * 0.65, f"2x speed should shrink duration: {r2['duration_s']} vs {r1['duration_s']}")
        ok2, n2, _ = _check_video(out_2x / "video_real_vs_sim_3pane.mp4", 1924, 560)
        self.assertTrue(ok2 and n2 == r2["compiled_frames"])

    def test_07_compile_sim_time_offset_manual_and_auto(self):
        """--sim-time-offset-ms auto recovers synthetic +850ms sim lag via motion-energy cross-correlation and safely falls back on static streams."""
        odir = self.tmp_root / "offset_align_test"
        odir.mkdir(parents=True, exist_ok=True)
        t0_ms = 1766491000000
        true_lag_ms = 850.0  # Sim lags 850ms behind Real -> optimal offset = +850ms

        def _arm_y_at(t_s):
            # Two crisp motion ramps separated by quiet pauses
            if 1.5 <= t_s <= 3.0:
                return 60.0 + 180.0 * ((t_s - 1.5) / 1.5)
            if 3.0 < t_s < 6.0:
                return 240.0
            if 6.0 <= t_s <= 7.5:
                return 240.0 - 150.0 * ((t_s - 6.0) / 1.5)
            if t_s > 7.5:
                return 90.0
            return 60.0

        def _make_frame_b64(arm_y, *, third=False, flash=False):
            img = np.full((480, 640, 3), (128, 152, 184), dtype=np.uint8)
            cv2.rectangle(img, (260, 290), (350, 380), (55, 176, 214), -1)
            cy = int(round(arm_y))
            cv2.rectangle(img, (295, max(0, cy - 80)), (345, cy), (32, 34, 38), -1)
            cv2.circle(img, (320, cy + 12), 16, (242, 240, 236), -1)
            if third:
                cv2.putText(img, "TP", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            if flash:
                img = np.clip(img.astype(np.int32) + 70, 0, 255).astype(np.uint8)
            _, jb = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            return base64.b64encode(jb.tobytes()).decode("ascii")

        real_stream = odir / "_live_stream.jsonl"
        sim_stream = odir / "_sim_stream.jsonl"
        static_real = odir / "_static_real.jsonl"
        static_sim = odir / "_static_sim.jsonl"

        with open(real_stream, "w", encoding="utf-8") as fr, open(sim_stream, "w", encoding="utf-8") as fs:
            for i in range(110):  # 11.0 s at 10 FPS
                ts = t0_ms + i * 100
                t_s = i * 0.1
                # Inject a 1-frame flash spike at t=4.5s to verify median de-spiking
                rb64 = _make_frame_b64(_arm_y_at(t_s), flash=(i == 45))
                sb64 = _make_frame_b64(_arm_y_at(t_s - true_lag_ms / 1000.0))
                tb64 = _make_frame_b64(_arm_y_at(t_s - true_lag_ms / 1000.0), third=True)
                fr.write(json.dumps({"ts_ms": ts, "b64": rb64}) + "\n")
                fs.write(json.dumps({
                    "ts_ms": ts,
                    "first_b64": sb64,
                    "third_b64": tb64,
                    "state": {
                        "arm_cmd_xyz": [260.0, 0.0, round(120.0 - _arm_y_at(t_s - true_lag_ms / 1000.0) * 0.4, 1)],
                        "pump_on": False,
                        "attached_block": None,
                        "cup_seal_coverage": 0.0,
                    },
                }) + "\n")

        # 1. Auto mode recovers +850 ms within +/-100 ms and logs to fidelity_report.json & .md
        out_auto = odir / "out_auto"
        p_auto = _run_cli(
            "compile",
            "--real-stream", str(real_stream),
            "--sim-stream", str(sim_stream),
            "--out-dir", str(out_auto),
            "--fps", "10",
            "--sim-time-offset-ms", "auto",
        )
        self.assertEqual(p_auto.returncode, 0, p_auto.stderr)
        rep_auto = json.loads((out_auto / "fidelity_report.json").read_text(encoding="utf-8"))
        tl = rep_auto["timeline"]
        self.assertEqual(tl["sim_time_offset_mode"], "auto")
        self.assertFalse(tl["sim_time_offset_auto_fallback"])
        self.assertIsNotNone(tl["sim_time_offset_auto_corr"])
        self.assertGreaterEqual(tl["sim_time_offset_auto_corr"], 0.70)
        self.assertAlmostEqual(tl["sim_time_offset_ms"], true_lag_ms, delta=100.0)
        md_auto = (out_auto / "fidelity_report.md").read_text(encoding="utf-8")
        self.assertIn("Sim Time Offset", md_auto)
        self.assertIn("mode=auto", md_auto)
        ok_v, n_v, _ = _check_video(out_auto / "video_real_vs_sim_3pane.mp4", 1924, 560)
        self.assertTrue(ok_v and n_v == rep_auto["timeline"]["compiled_frames"])

        # 2. Manual numeric offset mode
        out_man = odir / "out_manual"
        p_man = _run_cli(
            "compile",
            "--real-stream", str(real_stream),
            "--sim-stream", str(sim_stream),
            "--out-dir", str(out_man),
            "--report-only",
            "--sim-time-offset-ms", "500.0",
        )
        self.assertEqual(p_man.returncode, 0, p_man.stderr)
        rep_man = json.loads((out_man / "fidelity_report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep_man["timeline"]["sim_time_offset_mode"], "manual")
        self.assertAlmostEqual(rep_man["timeline"]["sim_time_offset_ms"], 500.0, places=1)

        # 3. Static streams safely fall back to 0.0 ms under auto mode
        st_b64 = _make_frame_b64(120.0)
        with open(static_real, "w", encoding="utf-8") as fr, open(static_sim, "w", encoding="utf-8") as fs:
            for i in range(30):
                ts = t0_ms + i * 100
                fr.write(json.dumps({"ts_ms": ts, "b64": st_b64}) + "\n")
                fs.write(json.dumps({"ts_ms": ts, "first_b64": st_b64, "third_b64": st_b64, "state": {}}) + "\n")
        out_fb = odir / "out_fallback"
        p_fb = _run_cli(
            "compile",
            "--real-stream", str(static_real),
            "--sim-stream", str(static_sim),
            "--out-dir", str(out_fb),
            "--report-only",
            "--sim-time-offset-ms", "auto",
        )
        self.assertEqual(p_fb.returncode, 0, p_fb.stderr)
        rep_fb = json.loads((out_fb / "fidelity_report.json").read_text(encoding="utf-8"))
        self.assertTrue(rep_fb["timeline"]["sim_time_offset_auto_fallback"])
        self.assertEqual(rep_fb["timeline"]["sim_time_offset_ms"], 0.0)

    def test_08_sparse_500s_3pct_negative_500ms_auto_offset(self):
        """500s stream with only ~3% active motion & Sim leading Real by -500ms recovers -500 +/- 100ms without fallback."""
        odir = self.tmp_root / "sparse_500s_test"
        odir.mkdir(parents=True, exist_ok=True)
        t0_ms = 1766500000000
        # Real lags 500ms behind Sim -> Sim is 500ms ahead -> optimal offset = -500 ms
        true_offset_ms = -500.0

        def _arm_y_sparse(t_s):
            # 3% active motion out of 500s: three 5.0s ramps (15s total = 3.0%!)
            if 60.0 <= t_s <= 65.0:
                return 60.0 + 180.0 * ((t_s - 60.0) / 5.0)
            if 65.0 < t_s < 240.0:
                return 240.0
            if 240.0 <= t_s <= 245.0:
                return 240.0 - 160.0 * ((t_s - 240.0) / 5.0)
            if 245.0 < t_s < 410.0:
                return 80.0
            if 410.0 <= t_s <= 415.0:
                return 80.0 + 140.0 * ((t_s - 410.0) / 5.0)
            if t_s > 415.0:
                return 220.0
            return 60.0

        frame_cache = {}
        def _frame_for(y_val):
            key = int(round(y_val))
            if key not in frame_cache:
                img = np.full((480, 640, 3), (128, 152, 184), dtype=np.uint8)
                cv2.rectangle(img, (260, 290), (350, 380), (55, 176, 214), -1)
                cv2.rectangle(img, (295, max(0, key - 80)), (345, key), (32, 34, 38), -1)
                cv2.circle(img, (320, key + 12), 16, (242, 240, 236), -1)
                _, jb = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                frame_cache[key] = base64.b64encode(jb.tobytes()).decode("ascii")
            return frame_cache[key]

        # 500s at 5 FPS (2500 frames -> fast in-process test of _estimate_sim_time_offset_auto!)
        real_recs = []
        sim_recs = []
        for i in range(2500):
            ts = t0_ms + i * 200
            t_s = i * 0.2
            # Real occurs at t_s, Sim already performed the same motion 0.5s EARLIER (at t_s + 0.5s in Real time)
            real_recs.append({"ts_ms": ts, "b64": _frame_for(_arm_y_sparse(t_s))})
            sim_recs.append({"ts_ms": ts, "first_b64": _frame_for(_arm_y_sparse(t_s + 0.50))})

        applied_ms, info = svs._estimate_sim_time_offset_auto(real_recs, sim_recs)
        self.assertFalse(info["fallback"], f"Sparse 500s/3% stream should NOT fallback: {info}")
        self.assertAlmostEqual(applied_ms, true_offset_ms, delta=100.0, msg=f"Expected -500 +/- 100ms, got {info}")
        self.assertGreaterEqual(info["correlation"], 0.65, f"Expected high correlation, got {info}")
        self.assertLessEqual(info["real_active_pct"], 8.0)

    def test_09_sync_scene_in_situ_arm_anchors_and_perceive_autodiscovery(self):
        """--arm-anchors solves shifted arm_scale (incl. y_offset_m) to <1.5px and pushes it via sync-scene; perceive.py auto-discovers."""
        true_scale = {
            "sx_mm_per_unit": 0.745,
            "sy_ratio": 1.58,
            "sz_ratio": 1.65,
            "x_ref": 250.0,
            "x_base_m": 0.258,
            "y_offset_m": 0.0115,
            "z_phys_table_cmd": -44.0,
            "arm_z_drift": 0.015,
            "z_drift_ref": 31.0,
        }
        K, D = svs._resolve_camera_K_D()
        pitch, yaw, roll = 30.37, 4.46, 1.20
        anchor_cmds = [
            [280.0, 32.0, 14.0],
            [280.0, 32.0, -2.0],
            [276.0, -36.0, 6.0],
            [276.0, -36.0, -10.0],
        ]
        anchors = []
        for idx, c in enumerate(anchor_cmds):
            sx_m = true_scale["sx_mm_per_unit"] / 1000.0
            xw = true_scale["x_base_m"] + sx_m * ((c[0] - 250.0) + true_scale["arm_z_drift"] * (c[2] - 31.0))
            yw = true_scale["y_offset_m"] + sx_m * true_scale["sy_ratio"] * c[1]
            zw = max(0.0, (c[2] - true_scale["z_phys_table_cmd"]) * sx_m * true_scale["sz_ratio"])
            uv = svs._project_world_pts_cv(
                [[xw, yw, zw]], pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll,
                cam_pos_m=svs.DEFAULT_C55_CAM_POS_M, K=K, D=D
            )[0]
            anchors.append({"label": f"a{idx}", "cmd_xyz": c, "cup_uv": [round(float(uv[0]), 2), round(float(uv[1]), 2)]})

        sdir = self.tmp_root / "anchors_sync_test"
        sdir.mkdir(parents=True, exist_ok=True)
        anchors_path = sdir / "anchors.json"
        anchors_path.write_text(json.dumps(anchors, indent=2), encoding="utf-8")

        with self.mock_state.lock:
            self.mock_state.requests.clear()

        proc = _run_cli(
            "sync-scene",
            "--sim-url", self.base_url,
            "--arm-anchors", str(anchors_path),
            "--camera-pitch", str(pitch),
            "--camera-yaw", str(yaw),
            "--camera-roll", str(roll),
            "--block", "yellow:40:260,25,0",
            "--out-dir", str(sdir),
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        res = json.loads(proc.stdout)
        self.assertEqual(res["realism_tier"], "shadow_twin")
        af = res["arm_scale_sync"]["anchor_fit"]
        self.assertIsNotNone(af)
        self.assertEqual(af["anchor_count"], 4)
        self.assertGreater(af["before_rms_px"], 10.0)
        self.assertLess(af["after_rms_px"], 1.5)
        self.assertAlmostEqual(af["arm_scale"]["y_offset_m"], 0.0115, delta=0.004)
        # Verify arm_scale was pushed in POST /api/scene/c55_random_pick
        with self.mock_state.lock:
            init_reqs = [b for p, b in self.mock_state.requests if p == "/api/scene/c55_random_pick"]
        self.assertTrue(init_reqs and "arm_scale" in init_reqs[-1])
        self.assertEqual(init_reqs[-1]["realism_tier"], "shadow_twin")

        # Auto-discovery helper finds explicit path cleanly
        fake_p = sdir / "perceive.py"
        fake_p.write_text("# dummy\n", encoding="utf-8")
        self.assertEqual(svs._find_perceive_py(str(fake_p)), fake_p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
