"""Unit & integration tests for the c55 Real-to-Sim Digital Twin and Shadow API."""
import base64
import io
import json
import math
from pathlib import Path
import sys
import time
import unittest
import urllib.request

import numpy as np
from PIL import Image as PILImage

SIM_DIR = Path(__file__).resolve().parent.parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import model_builder  # noqa: E402
import scene_presets  # noqa: E402
import sim_server  # noqa: E402


def _http_get_json(base_url, path, timeout=10.0):
    req = urllib.request.Request(f"{base_url}{path}", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_post_json(base_url, path, payload, timeout=15.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class C55DigitalTwinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd, cls.engine = sim_server.start_server(
            host="127.0.0.1",
            port=0,
            preset="c55_twin_31deg",
            seed=2026,
            headless=True,
            record_dir=None,
        )
        cls.base_url = f"http://127.0.0.1:{cls.httpd.server_port}"
        dl = time.monotonic() + 20.0
        while time.monotonic() < dl:
            try:
                st, h = _http_get_json(cls.base_url, "/api/health", timeout=2.0)
                if st == 200 and h.get("ok"):
                    break
            except Exception:
                time.sleep(0.05)
        else:
            raise RuntimeError("sim_server failed to become healthy")

    @classmethod
    def tearDownClass(cls):
        try:
            cls.httpd.shutdown()
            cls.httpd.server_close()
        finally:
            cls.engine.stop()

    def test_01_c55_presets_and_extrinsics_intrinsics(self):
        """c55_twin / c55_twin_31deg / c55_twin_23deg load cleanly with real yaw offset & intrinsics."""
        for pname in ("c55_twin", "c55_twin_31deg", "c55_twin_23deg"):
            st, body = _http_post_json(self.base_url, "/api/scene/preset", {"preset": pname, "seed": 2026})
            self.assertEqual(st, 200)
            self.assertTrue(body.get("ok"))
            cfg = body["scene_config"]
            self.assertGreater(float(cfg.get("camera_yaw_deg", 0.0)), 3.0)
            self.assertIsInstance(cfg.get("camera_intrinsics"), dict)
            self.assertIsInstance(cfg["car"].get("arm_scale"), dict)
            asc = cfg["car"]["arm_scale"]
            self.assertAlmostEqual(float(asc["sx_mm_per_unit"]), 0.675, places=3)
            self.assertAlmostEqual(float(asc["sy_ratio"]), 1.665, places=3)
            self.assertAlmostEqual(float(asc["sz_ratio"]), 1.863, places=3)
            self.assertEqual(float(asc["z_table_cmd"]), -22.0)
            self.assertAlmostEqual(float(cfg["car"].get("nut_to_cup_mm")), 14.0, places=2)
            # Verify fixed camera optical center & rotation pivot at (85.9, 0.0, 155.0) mm
            cam_off = cfg.get("camera_offset_mm") or [0.0, 0.0, 0.0]
            self.assertAlmostEqual(30.0 + float(cam_off[0]), 85.9, places=1)
            self.assertAlmostEqual(float(cam_off[1]), 0.0, places=1)
            self.assertAlmostEqual(164.0 + float(cam_off[2]), 155.0, places=1)
            self.assertAlmostEqual(float(cfg["noise"].get("arm_z_backlash_mm")), 5.5, places=2)
            self.assertAlmostEqual(float(cfg["noise"].get("arm_y_backlash_mm")), 2.8, places=2)
            self.assertTrue(bool((cfg.get("firmware") or {}).get("enabled")))
            self.assertTrue(bool((cfg.get("firmware") or {}).get("post_pump_drop_first_move")))

            # Move arm to mid-workspace Y=0: positive c55 camera_yaw_deg shifts nut u right of center (>345 px)
            st_s, step = _http_post_json(
                self.base_url,
                "/api/shadow/step",
                {"cmd_type": "arm", "payload": {"x": 250.0, "y": 0.0, "z": 31.0}, "wait_settle": True},
            )
            self.assertEqual(st_s, 200)
            self.assertTrue(step["accepted_by_firmware"])
            nut_uv = step.get("sim_nut_uv")
            cup_uv = step.get("sim_cup_uv")
            self.assertIsNotNone(nut_uv)
            self.assertIsNotNone(cup_uv)
            self.assertGreater(nut_uv[0], 345.0, f"{pname} positive yaw should shift Y=0 right of 320px: {nut_uv}")
            self.assertGreater(cup_uv[1], nut_uv[1] + 15.0, f"cup mouth must project below nut bottom: cup={cup_uv} nut={nut_uv}")

    def test_02_firmware_z_floor_and_radial_silent_drop(self):
        """STM32 firmware silently drops Z < -20, R_xy > 345, and low-Z R_xy > 334 without moving arm."""
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "c55_twin_31deg", "seed": 2026})
        _, s0 = _http_post_json(
            self.base_url,
            "/api/shadow/step",
            {"cmd_type": "arm", "payload": {"x": 265.0, "y": 0.0, "z": 28.0}, "wait_settle": True},
        )
        self.assertTrue(s0["accepted_by_firmware"])
        pose0 = list(s0["sim_pose_xyz"])

        # 1. Z < -20.0 -> silent drop
        st_z, res_z = _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 275.0, "y": 0.0, "z": -22.0, "wait": True},
        )
        self.assertEqual(st_z, 200)
        self.assertTrue(res_z["ok"])
        self.assertFalse(res_z["accepted_by_firmware"])
        self.assertEqual(res_z["dropped_reason"], "z_floor_stop")
        _, st_after_z = _http_get_json(self.base_url, "/api/state")
        self.assertLess(abs(st_after_z["arm_actual_xyz"][2] - pose0[2]), 1.5)

        # 2. R_xy > 345 -> silent drop
        _, s_rad = _http_post_json(
            self.base_url,
            "/api/shadow/step",
            {"cmd_type": "arm", "payload": {"x": 348.0, "y": 15.0, "z": 25.0}, "wait_settle": True},
        )
        self.assertFalse(s_rad["accepted_by_firmware"])
        self.assertEqual(s_rad["dropped_reason"], "radial_ik_limit")
        self.assertLess(abs(s_rad["sim_pose_xyz"][0] - pose0[0]), 1.5)

        # 3. Low-Z R_xy > 334 (e.g. trial09 grasp_blue 332, 43, -13 -> R=334.8) -> silent drop
        _, s_low = _http_post_json(
            self.base_url,
            "/api/shadow/step",
            {"cmd_type": "arm", "payload": {"x": 332.0, "y": 43.0, "z": -13.0}, "wait_settle": True},
        )
        self.assertFalse(s_low["accepted_by_firmware"])
        self.assertEqual(s_low["dropped_reason"], "radial_ik_limit_low_z")
        self.assertLess(abs(s_low["sim_pose_xyz"][0] - pose0[0]), 1.5)

        # 4. Valid sweet-spot low Z=-19.0, X=310 -> accepted!
        _, s_ok = _http_post_json(
            self.base_url,
            "/api/shadow/step",
            {"cmd_type": "arm", "payload": {"x": 310.0, "y": 0.0, "z": -19.0}, "wait_settle": True},
        )
        self.assertTrue(s_ok["accepted_by_firmware"])
        self.assertIsNone(s_ok["dropped_reason"])
        self.assertGreater(s_ok["sim_pose_xyz"][0], 295.0)

    def test_03_y_backlash_hysteresis_and_zero_drift(self):
        """arm_y_backlash_mm introduces measurable Y-reversal hysteresis; zero backlash removes it."""
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "c55_twin_31deg", "seed": 2026})
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"noise": {"arm_y_backlash_mm": 2.8, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}},
        )

        # Approach Y=0 from -Y (-24 -> 0)
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": -24.0, "z": 35.0}, "wait_settle": True})
        _, s_from_neg = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": 35.0}, "wait_settle": True})

        # Approach Y=0 from +Y (+24 -> 0)
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 24.0, "z": 35.0}, "wait_settle": True})
        _, s_from_pos = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": 35.0}, "wait_settle": True})

        y_diff_units = float(s_from_pos["sim_pose_xyz"][1]) - float(s_from_neg["sim_pose_xyz"][1])
        # With sy ~ 0.98 mm/u and 2.8 mm backlash, reversal split should be ~2.8 units
        self.assertGreater(y_diff_units, 1.8, f"expected >=1.8u Y backlash split, got {y_diff_units:.3f}u")
        self.assertLess(y_diff_units, 4.2, f"unexpectedly huge Y backlash split: {y_diff_units:.3f}u")

        # Turn off Y backlash -> split drops to ~0
        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"arm_y_backlash_mm": 0.0}})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": -24.0, "z": 35.0}, "wait_settle": True})
        _, z_neg = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": 35.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 24.0, "z": 35.0}, "wait_settle": True})
        _, z_pos = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": 35.0}, "wait_settle": True})
        self.assertLess(abs(float(z_pos["sim_pose_xyz"][1]) - float(z_neg["sim_pose_xyz"][1])), 0.6)

    def test_04_near_deadzone_and_sweet_spot_grasp_ab_swap(self):
        """Sweet-spot block (X=280) seals & lifts, whereas near-deadzone block (X=212, low Z) leaks & fails."""
        def _attempt_pick(x_cmd, h_mm, size_xy_mm):
            _http_post_json(self.base_url, "/api/scene/preset", {"preset": "c55_twin_31deg", "seed": 2026})
            _, st0 = _http_get_json(self.base_url, "/api/state")
            asc = st0["scene_config"]["car"]["arm_scale"]
            lx, ly, _ = model_builder.arm_cmd_to_local_m([x_cmd, 0.0, 0.0], arm_scale=asc)
            _, _, _, _, sz_m, z_phys, _, _ = model_builder.resolve_arm_scale(asc)
            z_press = max(-19.5, z_phys + (h_mm / 1000.0) / sz_m - 5.5)
            _http_post_json(
                self.base_url,
                "/api/scene/config",
                {
                    "blocks": [{"name": "ab_blk", "size_mm": [size_xy_mm, size_xy_mm, h_mm], "pos_m": [round(lx, 4), round(ly, 4)], "yaw_deg": 0.0, "color": "#2f9e44"}],
                    "noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0},
                },
            )
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": x_cmd, "y": 0.0, "z": 45.0}, "wait_settle": True})
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "pump", "payload": {"on": True}, "wait_settle": True})
            # Double-send after pump toggle (default post_pump_drop_first_move=True drops 1st, 2nd executes)
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": x_cmd, "y": 0.0, "z": z_press}, "wait_settle": True})
            _, press_s = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": x_cmd, "y": 0.0, "z": z_press}, "wait_settle": True})
            _, lift_s = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": x_cmd, "y": 0.0, "z": 85.0}, "wait_settle": True})
            return press_s, lift_s

        p_sweet, l_sweet = _attempt_pick(280.0, h_mm=30.0, size_xy_mm=34.0)
        self.assertFalse(p_sweet["near_deadzone_active"])
        self.assertEqual(l_sweet["attached_block"], "ab_blk")

        p_near, l_near = _attempt_pick(212.0, h_mm=26.0, size_xy_mm=30.0)
        self.assertTrue(p_near["near_deadzone_active"])
        self.assertIsNone(l_near["attached_block"])

        # Piecewise-linear near_deadzone_x_by_z curve:
        #   Z <= -18 -> 230, Z = -10 -> 220, Z >= 0 -> 210 (inactive when Z > near_deadzone_z=16)
        # Verify X=227 at Z=+8 and Z=-4 does NOT trigger false near-deadzone (unlike old flat X<235)
        fw_c55 = scene_presets.C55_FIRMWARE_CONFIG
        self.assertAlmostEqual(scene_presets.eval_near_deadzone_x_limit(fw_c55, -19.5), 230.0, places=3)
        self.assertAlmostEqual(scene_presets.eval_near_deadzone_x_limit(fw_c55, -10.0), 220.0, places=3)
        self.assertAlmostEqual(scene_presets.eval_near_deadzone_x_limit(fw_c55, -4.0), 214.0, places=3)
        self.assertAlmostEqual(scene_presets.eval_near_deadzone_x_limit(fw_c55, 8.0), 210.0, places=3)
        # Scalar fallback when near_deadzone_x_by_z is empty/None
        self.assertAlmostEqual(
            scene_presets.eval_near_deadzone_x_limit({"near_deadzone_x": 235.0, "near_deadzone_x_by_z": None}, -4.0),
            235.0,
            places=3,
        )

        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "c55_twin_31deg", "seed": 2026})
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {
                "noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0},
                "firmware": {"post_pump_drop_first_move": False},
            },
        )
        _, s_z8 = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 227.0, "y": 0.0, "z": 8.0}, "wait_settle": True})
        self.assertFalse(s_z8["near_deadzone_active"], "X=227, Z=+8 must NOT trigger near-deadzone")
        _, s_zm4 = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 227.0, "y": 0.0, "z": -4.0}, "wait_settle": True})
        self.assertFalse(s_zm4["near_deadzone_active"], "X=227, Z=-4 must NOT trigger near-deadzone (x_lim=214)")
        _, s_zm19 = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 212.0, "y": 0.0, "z": -19.5}, "wait_settle": True})
        self.assertTrue(s_zm19["near_deadzone_active"], "X=212, Z=-19.5 must trigger near-deadzone (x_lim=230)")

    def test_05_post_pump_uart_drop_and_double_send(self):
        """Default c55_twin has post_pump_drop_first_move=True: 1st move after pump toggle drops, 2nd succeeds."""
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "c55_twin_31deg", "seed": 2026})
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}},
        )
        _, s0 = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": 50.0}, "wait_settle": True})
        self.assertTrue(s0["accepted_by_firmware"])
        z0 = float(s0["sim_pose_xyz"][2])

        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "pump", "payload": {"on": True}, "wait_settle": True})
        _, s1 = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": 18.0}, "wait_settle": True})
        self.assertFalse(s1["accepted_by_firmware"])
        self.assertEqual(s1["dropped_reason"], "post_pump_uart_drop")
        self.assertLess(abs(float(s1["sim_pose_xyz"][2]) - z0), 2.0)

        _, s2 = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": 18.0}, "wait_settle": True})
        self.assertTrue(s2["accepted_by_firmware"])
        self.assertIsNone(s2["dropped_reason"])
        self.assertLess(abs(float(s2["sim_pose_xyz"][2]) - 18.0), 2.5)

    def test_06_usb_cam_brightness_bias_visual_domain(self):
        """usb_cam_brightness_bias=+40 visibly raises mean luminance vs 0 (simulating factory brightness=+50)."""
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "c55_twin_23deg", "seed": 2026})
        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"usb_cam_brightness_bias": 0.0}})
        _, s_norm = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "capture", "capture_frame": "full"})
        arr0 = np.asarray(PILImage.open(io.BytesIO(base64.b64decode(s_norm["frame_png_b64"]))).convert("RGB"), dtype=np.float32)

        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"usb_cam_brightness_bias": 45.0}})
        _, s_bright = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "capture", "capture_frame": "full"})
        arr1 = np.asarray(PILImage.open(io.BytesIO(base64.b64decode(s_bright["frame_png_b64"]))).convert("RGB"), dtype=np.float32)

        self.assertGreater(float(arr1.mean()) - float(arr0.mean()), 25.0)

    def test_07_shadow_step_and_report_api(self):
        """POST /api/shadow/step supports arm/pump/cmd_vel/capture + full/thumb frames; GET /api/shadow/report summarizes."""
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "c55_twin_31deg", "seed": 2026})

        _, s_arm = _http_post_json(
            self.base_url,
            "/api/shadow/step",
            {"seq": 10, "ts_ms": 123456.0, "cmd_type": "arm", "payload": {"x": 250.0, "y": 0.0, "z": 31.0}, "wait_settle": True, "capture_frame": "full"},
        )
        self.assertEqual(s_arm["seq"], 10)
        self.assertIn("frame_png_b64", s_arm)
        img_full = PILImage.open(io.BytesIO(base64.b64decode(s_arm["frame_png_b64"])))
        self.assertEqual(img_full.size, (640, 480))

        _, s_drop = _http_post_json(
            self.base_url,
            "/api/shadow/step",
            {"seq": 11, "cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": -25.0}, "wait_settle": True, "capture_frame": "thumb"},
        )
        self.assertFalse(s_drop["accepted_by_firmware"])
        self.assertEqual(s_drop["dropped_reason"], "z_floor_stop")
        self.assertIn("frame_thumb_jpg_b64", s_drop)
        img_th = PILImage.open(io.BytesIO(base64.b64decode(s_drop["frame_thumb_jpg_b64"])))
        self.assertEqual(img_th.size, (320, 240))

        _, s_pump = _http_post_json(
            self.base_url,
            "/api/shadow/step",
            {"seq": 12, "cmd_type": "pump", "payload": {"on": True}, "wait_settle": True},
        )
        self.assertTrue(s_pump["pump_on"])

        _, s_vel = _http_post_json(
            self.base_url,
            "/api/shadow/step",
            {"seq": 13, "cmd_type": "cmd_vel", "payload": {"vx": 0.10, "wz": 0.0, "ttl_s": 0.25}, "wait_settle": True},
        )
        self.assertGreater(float(s_vel["odom"]["x"]), 0.015)

        st_rep, rep = _http_get_json(self.base_url, "/api/shadow/report")
        self.assertEqual(st_rep, 200)
        self.assertTrue(rep["ok"])
        self.assertEqual(rep["step_count"], 4)
        self.assertEqual(rep["accepted_count"], 3)
        self.assertEqual(rep["dropped_count"], 1)
        self.assertEqual(rep["dropped_by_reason"].get("z_floor_stop"), 1)
        for s in rep["steps"]:
            self.assertNotIn("frame_png_b64", s)
            self.assertNotIn("frame_thumb_jpg_b64", s)

    def test_08_l1_to_l6_zero_regression_defaults(self):
        """All L1-L6 benchmark presets & JSON templates keep c55 firmware/scale/bias defaults strictly OFF."""
        for task in scene_presets.BENCHMARK_TASKS:
            cfg = scene_presets.get_preset(task, seed=42)
            self.assertFalse(bool((cfg.get("firmware") or {}).get("enabled", False)), f"{task} must keep firmware OFF")
            self.assertIsNone((cfg.get("car") or {}).get("arm_scale"), f"{task} must keep default arm_scale=None")
            self.assertEqual(float(cfg.get("camera_yaw_deg", 0.0)), 0.0)
            self.assertEqual(float(cfg.get("camera_roll_deg", 0.0)), 0.0)
            self.assertEqual(float((cfg.get("noise") or {}).get("arm_y_backlash_mm", 0.0)), 0.0)
            self.assertEqual(float((cfg.get("noise") or {}).get("usb_cam_brightness_bias", 0.0)), 0.0)

        for fname in (
            "l1_arm_pick.json",
            "l2_approach_pick.json",
            "l3_color_place.json",
            "l4_search_noisy.json",
            "l5_stack_blocks.json",
            "l6_dual_sort.json",
        ):
            cfg = scene_presets.load_config_file(SIM_DIR / "configs" / fname)
            self.assertFalse(bool((cfg.get("firmware") or {}).get("enabled", False)), f"{fname} must keep firmware OFF")
            self.assertIsNone((cfg.get("car") or {}).get("arm_scale"), f"{fname} must keep default arm_scale=None")

    def test_09_z_backlash_5p5mm_and_contact_z_window(self):
        """arm_z_backlash_mm=5.5 reproduces ~5-6 au Z hysteresis; 30mm block contacts in [-18, -12], 20mm hits Z=-20."""
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "c55_twin_31deg", "seed": 2026})
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 5.5, "arm_zero_drift_mm": 0.0}},
        )

        # Descend 60 -> 10 vs ascend -18 -> 10: Z hysteresis should be ~5.2 au (~5.5 mm / 1.056 mm/u)
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 265.0, "y": 0.0, "z": 60.0}, "wait_settle": True})
        _, s_desc = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 265.0, "y": 0.0, "z": 10.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 265.0, "y": 0.0, "z": -18.0}, "wait_settle": True})
        _, s_asc = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 265.0, "y": 0.0, "z": 10.0}, "wait_settle": True})
        z_hyst_u = float(s_desc["sim_pose_xyz"][2]) - float(s_asc["sim_pose_xyz"][2])
        self.assertGreater(z_hyst_u, 4.0, f"expected >=4.0u Z backlash split with 5.5mm lash, got {z_hyst_u:.2f}u")
        self.assertLess(z_hyst_u, 7.0, f"unexpectedly large Z backlash split: {z_hyst_u:.2f}u")

        # Verify 30mm block descending contact_z lies inside [-18, -12] (with 5.5mm Z backlash active)
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {"seed": 101, "camera_pitch_deg": 31.0, "block_type": "cube_30", "arm_xy_cmd": [280.0, 0.0], "yaw_deg": 0.0},
        )
        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"arm_y_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 280.0, "y": 0.0, "z": 40.0}, "wait_settle": True})
        contact_z = None
        for z_try in (-8.0, -10.0, -12.0, -14.0, -16.0, -18.0, -20.0):
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 280.0, "y": 0.0, "z": z_try}, "wait_settle": True})
            _, tr = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
            if float(tr["cup_z_above_top_mm"]) <= 1.0:
                contact_z = z_try
                break
        self.assertIsNotNone(contact_z, "30mm block must be contacted during descent")
        self.assertGreaterEqual(contact_z, -18.0)
        self.assertLessEqual(contact_z, -12.0, f"expected 30mm block contact_z in [-18, -12], got {contact_z}")

        # Verify 20mm ultra-short block hits Z=-20 floor limit without sealing
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {"seed": 102, "camera_pitch_deg": 31.0, "block_type": "flat_40x40x20", "arm_xy_cmd": [280.0, 0.0], "yaw_deg": 0.0},
        )
        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"arm_y_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 280.0, "y": 0.0, "z": 35.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "pump", "payload": {"on": True}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 280.0, "y": 0.0, "z": -20.0}, "wait_settle": True})
        _, s_floor = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 280.0, "y": 0.0, "z": -20.0}, "wait_settle": True})
        self.assertTrue(s_floor["accepted_by_firmware"])
        self.assertIsNone(s_floor["attached_block"], "20mm ultra-short block should hit Z=-20 floor without sealing")
        _, s_below = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 280.0, "y": 0.0, "z": -22.0}, "wait_settle": True})
        self.assertFalse(s_below["accepted_by_firmware"])
        self.assertEqual(s_below["dropped_reason"], "z_floor_stop")

    def test_10_multi_pitch_20_to_35_empty_table_and_random_single_block(self):
        """POST /api/scene/c55_random_pick supports arbitrary pitches [18,38] incl. 27-29deg, empty table, lighting & 4 block types."""
        # 1. Multi-pitch empty-table mode for re-calibration across 20, 23, 27, 29, 31, 35 deg + 3 lighting presets
        lights = ("c55_warm_wood_night", "c55_bright_daylight_wood", "c55_dim_wood")
        for idx, pitch in enumerate((20.0, 23.0, 27.0, 29.0, 31.0, 35.0)):
            st, res = _http_post_json(
                self.base_url,
                "/api/scene/c55_random_pick",
                {"seed": 500 + idx, "camera_pitch_deg": pitch, "lighting": lights[idx % len(lights)], "empty_table": True},
            )
            self.assertEqual(st, 200)
            self.assertTrue(res["ok"])
            cfg = res["scene_config"]
            self.assertAlmostEqual(float(cfg["camera_pitch_deg"]), pitch, places=2)
            self.assertGreaterEqual(float(cfg["camera_yaw_deg"]), 4.0)
            self.assertLessEqual(float(cfg["camera_yaw_deg"]), 7.0)
            self.assertGreaterEqual(float(cfg["camera_roll_deg"]), -1.0)
            self.assertLessEqual(float(cfg["camera_roll_deg"]), 1.0)
            self.assertEqual(res["blocks"], [])
            self.assertEqual(res["c55_pick_truth"]["verdict"], "EMPTY_TABLE")

        # 2. Exact 4 real-owned block types spawn cleanly in sweet spot with stationary car & deterministic seed
        self.assertEqual(set(scene_presets.C55_BLOCK_POOL.keys()), {"cube_30", "cube_40", "cube_50", "flat_40x40x20"})
        for btype, expected_sz in (
            ("cube_30", [30.0, 30.0, 30.0]),
            ("cube_40", [40.0, 40.0, 40.0]),
            ("cube_50", [50.0, 50.0, 50.0]),
            ("flat_40x40x20", [40.0, 40.0, 20.0]),
        ):
            st1, r1 = _http_post_json(
                self.base_url,
                "/api/scene/c55_random_pick",
                {"seed": 777, "camera_pitch_deg": 28.0, "block_type": btype},
            )
            st2, r2 = _http_post_json(
                self.base_url,
                "/api/scene/c55_random_pick",
                {"seed": 777, "camera_pitch_deg": 28.0, "block_type": btype},
            )
            self.assertEqual(st1, 200)
            self.assertEqual(st2, 200)
            self.assertEqual(r1["spawn"], r2["spawn"], "same seed must yield bit-identical spawn")
            sp = r1["spawn"]
            self.assertEqual(sp["block_size_mm"], expected_sz)
            sx_cmd, sy_cmd = sp["spawn_arm_xy_cmd"]
            self.assertGreaterEqual(sx_cmd, 245.0)
            self.assertLessEqual(sx_cmd, 315.0)
            self.assertGreaterEqual(sy_cmd, -60.0)
            self.assertLessEqual(sy_cmd, 60.0)
            self.assertLessEqual(math.hypot(sx_cmd, sy_cmd), 315.01)
            self.assertGreaterEqual(sp["block_yaw_deg"], -45.0)
            self.assertLessEqual(sp["block_yaw_deg"], 45.0)
            self.assertEqual(len(r1["blocks"]), 1)
            car = r1["scene_config"]["car"]
            self.assertEqual((car["x"], car["y"], car["yaw_deg"]), (0.0, 0.0, 0.0))

    def test_11_c55_pick_truth_regular_lifted_and_ultrashort_centered(self):
        """GET /api/eval/c55_pick_truth verifies cube_30/cube_40/cube_50 LIFTED_OK and flat_40x40x20 ULTRA_SHORT_CENTERED_OK."""
        # A. Regular cube_30, cube_40, cube_50 lifted >= 25mm -> LIFTED_OK without camera/retract conflict
        for idx, (btype, x_cmd, y_cmd, byaw, z_press) in enumerate((
            ("cube_30", 278.0, 12.0, 18.0, -19.0),
            ("cube_40", 282.0, -8.0, -15.0, -10.0),
            ("cube_50", 285.0, 6.0, 25.0, 0.0),
        )):
            _http_post_json(
                self.base_url,
                "/api/scene/c55_random_pick",
                {"seed": 801 + idx, "camera_pitch_deg": 27.5, "block_type": btype, "arm_xy_cmd": [x_cmd, y_cmd], "yaw_deg": byaw},
            )
            _http_post_json(self.base_url, "/api/scene/config", {"noise": {"arm_y_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}})
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": x_cmd, "y": y_cmd, "z": 65.0}, "wait_settle": True})
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "pump", "payload": {"on": True}, "wait_settle": True})
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": x_cmd, "y": y_cmd, "z": z_press}, "wait_settle": True})
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": x_cmd, "y": y_cmd, "z": z_press}, "wait_settle": True})
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": x_cmd, "y": y_cmd, "z": 90.0}, "wait_settle": True})

            st_t1, tr1 = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
            self.assertEqual(st_t1, 200)
            self.assertTrue(tr1["has_block"])
            self.assertFalse(tr1["is_ultra_short"])
            self.assertTrue(tr1["attached"], f"{btype} should seal and lift: {tr1}")
            self.assertTrue(tr1["lifted_25mm"], f"{btype} should lift >=25mm: {tr1}")
            self.assertGreaterEqual(float(tr1["lifted_mm"]), 25.0)
            self.assertLess(float(tr1["cup_xy_error_mm"]), 4.0)
            self.assertEqual(tr1["verdict"], "LIFTED_OK")

        # B. Ultra-short flat_40x40x20 centered at Z=-20 without edge overhang -> ULTRA_SHORT_CENTERED_OK
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {"seed": 810, "camera_pitch_deg": 28.5, "block_type": "flat_40x40x20", "arm_xy_cmd": [275.0, -10.0], "yaw_deg": -20.0},
        )
        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"arm_y_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 275.0, "y": -10.0, "z": 30.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 275.0, "y": -10.0, "z": -20.0}, "wait_settle": True})

        st_t2, tr2 = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
        self.assertEqual(st_t2, 200)
        self.assertTrue(tr2["has_block"])
        self.assertTrue(tr2["is_ultra_short"])
        self.assertTrue(tr2["at_z_floor_stop"])
        self.assertGreaterEqual(float(tr2["cup_top_coverage"]), 0.99)
        self.assertGreaterEqual(float(tr2["edge_clearance_mm"]), 0.0)
        self.assertLess(float(tr2["cup_xy_error_mm"]), 3.5)
        self.assertTrue(tr2["ultra_short_centered_ok"])
        self.assertEqual(tr2["verdict"], "ULTRA_SHORT_CENTERED_OK")

        # Verify /api/agent/observation still never leaks c55_pick_truth or block coords
        _, obs = _http_get_json(self.base_url, "/api/agent/observation")
        self.assertNotIn("c55_pick_truth", obs)
        self.assertNotIn("blocks", obs)

    def test_12_bright_daylight_wood_exposure_and_no_blowout(self):
        """20deg & 23deg empty wood table under c55_bright_daylight_wood has mean_gray in [165, 205] and overexposed_ratio < 5%."""
        import cv2

        for pitch in (20.0, 23.0):
            for smode in ("none", "realistic", "harsh_overhead"):
                st, res = _http_post_json(
                    self.base_url,
                    "/api/scene/c55_random_pick",
                    {
                        "seed": 2026,
                        "camera_pitch_deg": pitch,
                        "lighting": "c55_bright_daylight_wood",
                        "arm_shadow_mode": smode,
                        "empty_table": True,
                    },
                )
                self.assertEqual(st, 200)
                self.assertEqual(res["spawn"]["arm_shadow_mode"], smode)
                _, cap = _http_post_json(
                    self.base_url,
                    "/api/shadow/step",
                    {"cmd_type": "capture", "capture_frame": "full"},
                )
                rgb = np.asarray(PILImage.open(io.BytesIO(base64.b64decode(cap["frame_png_b64"]))).convert("RGB"), dtype=np.uint8)
                bgr = rgb[:, :, ::-1].copy()
                H, W = bgr.shape[:2]
                roi = bgr[int(0.15 * H) : int(0.95 * H), int(0.05 * W) : int(0.95 * W)]
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
                over_m = (lab[:, :, 0] > 245) | ((hsv[:, :, 2] > 250) & (hsv[:, :, 1] < 35))
                mean_gray = float(gray.mean())
                over_ratio = float(over_m.mean())
                self.assertGreaterEqual(mean_gray, 165.0, f"pitch={pitch} {smode} too dark: mean_gray={mean_gray:.2f}")
                self.assertLessEqual(mean_gray, 205.0, f"pitch={pitch} {smode} too bright: mean_gray={mean_gray:.2f}")
                self.assertLess(over_ratio, 0.05, f"pitch={pitch} {smode} overexposed: {over_ratio*100:.2f}%")

    def test_13_arm_shadow_modes_tabletop_and_block_top(self):
        """Overhead ceiling lamp (az~12, el~79.5, H~2.5m): standby shadow, (160,0,135) clearing, and hover-over-block top shadow."""
        import cv2

        def _cap_bgr():
            _, cap = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "capture", "capture_frame": "full"})
            rgb = np.asarray(PILImage.open(io.BytesIO(base64.b64decode(cap["frame_png_b64"]))).convert("RGB"), dtype=np.uint8)
            return rgb[:, :, ::-1].copy()

        # Verify default arm_shadow_mode is "realistic" and steep near-overhead geometry (~2.5 m)
        _, res_def = _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {"seed": 2026, "camera_pitch_deg": 31.0, "empty_table": True},
        )
        self.assertEqual(res_def["spawn"]["arm_shadow_mode"], "realistic")
        lt_def = res_def["scene_config"]["lighting"]
        self.assertGreaterEqual(float(lt_def["elevation_deg"]), 75.0)
        self.assertGreaterEqual(float(lt_def.get("light_dist", 0.0)), 2.0)

        # 1. Standby (250,0,110) casts clear tabletop shadow, while retract (160,0,135) clears center sweet spot
        table_dL = {}
        standby_px = {}
        retract_px = {}
        for smode in ("none", "realistic", "harsh_overhead"):
            _http_post_json(
                self.base_url,
                "/api/scene/c55_random_pick",
                {
                    "seed": 2026,
                    "camera_pitch_deg": 30.31,
                    "camera_yaw_deg": 5.55,
                    "camera_roll_deg": 0.15,
                    "lighting": "c55_warm_wood_night",
                    "arm_shadow_mode": smode,
                    "empty_table": True,
                },
            )
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 250.0, "y": 0.0, "z": 110.0}, "wait_settle": True})
            b110 = _cap_bgr()
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 160.0, "y": 0.0, "z": 135.0}, "wait_settle": True})
            bret = _cap_bgr()
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 150.0, "y": 50.0, "z": 130.0}, "wait_settle": True})
            baway = _cap_bgr()

            L110 = cv2.cvtColor(b110, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
            Lret = cv2.cvtColor(bret, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
            Laway = cv2.cvtColor(baway, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)

            # Mild 5x5 spatial filter suppresses zero-mean CMOS sensor micro-noise while preserving real arm shadows
            diff_sr = cv2.GaussianBlur((Lret - L110)[160:475, 100:560], (5, 5), 1.0)
            sm = diff_sr > 10.0
            standby_px[smode] = int(sm.sum())
            table_dL[smode] = float(np.median(diff_sr[sm])) if standby_px[smode] > 200 else 0.0
            # Center sweet-spot residual shadow when retracted to (160,0,135)
            diff_ar = cv2.GaussianBlur((Laway - Lret)[180:460, 140:520], (5, 5), 1.0)
            retract_px[smode] = int((diff_ar > 10.0).sum())

        self.assertLess(table_dL["none"], 5.0, f"none mode should have no arm shadow, got dL={table_dL['none']:.1f}")
        self.assertLess(standby_px["none"], 150, f"none mode should have negligible shadow px, got {standby_px['none']}")
        self.assertGreater(standby_px["realistic"], 2500)
        self.assertGreaterEqual(table_dL["realistic"], 50.0, f"realistic tabletop shadow too weak: dL={table_dL['realistic']:.1f}")
        self.assertLessEqual(table_dL["realistic"], 85.0, f"realistic tabletop shadow too dark: dL={table_dL['realistic']:.1f}")
        self.assertGreater(standby_px["harsh_overhead"], 2500)
        self.assertGreaterEqual(table_dL["harsh_overhead"], 70.0, f"harsh_overhead tabletop shadow too weak: dL={table_dL['harsh_overhead']:.1f}")
        self.assertLessEqual(table_dL["harsh_overhead"], 110.0, f"harsh_overhead tabletop shadow too extreme: dL={table_dL['harsh_overhead']:.1f}")
        self.assertGreater(table_dL["harsh_overhead"], table_dL["realistic"] + 10.0)
        # Retract (160,0,135) must eliminate center sweet-spot shadow (matching real trial17b b1)
        self.assertLess(retract_px["realistic"], 200, f"(160,0,135) retract left shadow px={retract_px['realistic']}")
        self.assertLess(retract_px["harsh_overhead"], 200, f"(160,0,135) harsh retract left shadow px={retract_px['harsh_overhead']}")

        # 2. Hover directly above sweet-spot yellow cube_30(280,-10) at Z=20 casts shadow directly onto top face
        hover_dL = {}
        hover_frac = {}
        for smode in ("none", "realistic", "harsh_overhead"):
            _http_post_json(
                self.base_url,
                "/api/scene/c55_random_pick",
                {
                    "seed": 300,
                    "camera_pitch_deg": 30.31,
                    "camera_yaw_deg": 5.55,
                    "camera_roll_deg": 0.15,
                    "lighting": "c55_warm_wood_night",
                    "arm_shadow_mode": smode,
                    "block_type": "cube_30",
                    "color": scene_presets.C55_COLOR_NAMES["yellow"],
                    "arm_xy_cmd": [280.0, -10.0],
                    "yaw_deg": 0.0,
                },
            )
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 160.0, "y": 0.0, "z": 135.0}, "wait_settle": True})
            b_clean = _cap_bgr()
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 280.0, "y": -10.0, "z": 20.0}, "wait_settle": True})
            b_hover = _cap_bgr()
            lab_c = cv2.cvtColor(b_clean, cv2.COLOR_BGR2LAB)
            lab_h = cv2.cvtColor(b_hover, cv2.COLOR_BGR2LAB)
            Lc = lab_c[:, :, 0].astype(np.float32)
            Lh = lab_h[:, :, 0].astype(np.float32)
            hc = cv2.cvtColor(b_clean, cv2.COLOR_BGR2HSV)
            hh = cv2.cvtColor(b_hover, cv2.COLOR_BGR2HSV)
            # Isolate yellow block top face (H >= 17 & Lab b* >= 178 cleanly excludes warm oak floor H ~ 13-15, b* ~ 170-173)
            bmc = (hc[:, :, 0] >= 17) & (hc[:, :, 0] <= 36) & (lab_c[:, :, 2] >= 178)
            bmh = (hh[:, :, 0] >= 12) & (hh[:, :, 0] <= 40) & (lab_h[:, :, 2] >= 145)
            top_c = bmc & (Lc >= float(np.percentile(Lc[bmc], 80)) - 22.0)
            vis = top_c & bmh
            self.assertGreater(int(vis.sum()), 1500)
            tdiff = cv2.GaussianBlur(Lc - Lh, (5, 5), 1.0)[vis]
            sm_top = tdiff > 15.0
            hover_frac[smode] = float(sm_top.mean())
            hover_dL[smode] = float(np.median(tdiff[sm_top])) if int(sm_top.sum()) > 50 else 0.0

        self.assertLess(hover_frac["none"], 0.05, f"none hover should not shadow top face: frac={hover_frac['none']:.2f}")
        self.assertGreaterEqual(hover_frac["realistic"], 0.35, f"realistic hover shadow missed block top: frac={hover_frac['realistic']:.2f}")
        self.assertGreaterEqual(hover_dL["realistic"], 50.0)
        self.assertLessEqual(hover_dL["realistic"], 90.0)
        self.assertGreaterEqual(hover_frac["harsh_overhead"], 0.35, f"harsh hover shadow missed block top: frac={hover_frac['harsh_overhead']:.2f}")
        self.assertGreaterEqual(hover_dL["harsh_overhead"], 70.0)
        self.assertLessEqual(hover_dL["harsh_overhead"], 115.0)
        self.assertGreater(hover_dL["harsh_overhead"], hover_dL["realistic"] + 12.0)

        # 3. Verify bright sky-blue flat_40x40x20(260,0) lit top Lab L >= 150 & hover shadow ~32-48% atten
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {
                "seed": 301,
                "camera_pitch_deg": 30.31,
                "camera_yaw_deg": 5.55,
                "camera_roll_deg": 0.15,
                "lighting": "c55_warm_wood_night",
                "arm_shadow_mode": "realistic",
                "block_type": "flat_40x40x20",
                "color": scene_presets.C55_COLOR_NAMES["blue"],
                "arm_xy_cmd": [260.0, 0.0],
                "yaw_deg": 0.0,
            },
        )
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 160.0, "y": 0.0, "z": 135.0}, "wait_settle": True})
        bb_c = _cap_bgr()
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": 20.0}, "wait_settle": True})
        bb_h = _cap_bgr()
        Lbc = cv2.cvtColor(bb_c, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        Lbh = cv2.cvtColor(bb_h, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        hbc = cv2.cvtColor(bb_c, cv2.COLOR_BGR2HSV)
        hbh = cv2.cvtColor(bb_h, cv2.COLOR_BGR2HSV)
        bmc_b = (hbc[:, :, 0] >= 90) & (hbc[:, :, 0] <= 125) & (hbc[:, :, 1] >= 80)
        bmh_b = (hbh[:, :, 0] >= 88) & (hbh[:, :, 0] <= 130) & (hbh[:, :, 1] >= 45)
        vis_b = bmc_b & (Lbc >= np.percentile(Lbc[bmc_b], 45)) & bmh_b
        lit_L_b = float(np.median(Lbc[vis_b]))
        self.assertGreaterEqual(lit_L_b, 150.0, f"sky-blue block lit top still too dark: Lab L={lit_L_b:.1f}")
        tdiff_b = cv2.GaussianBlur(Lbc - Lbh, (5, 5), 1.0)[vis_b]
        sm_b = tdiff_b > 15.0
        self.assertGreaterEqual(float(sm_b.mean()), 0.35, f"blue flat block hover shadow coverage too low: {float(sm_b.mean()):.2f}")
        dL_b = float(np.median(tdiff_b[sm_b]))
        atten_b = dL_b / max(1.0, lit_L_b)
        self.assertGreaterEqual(dL_b, 50.0, f"realistic blue hover shadow too weak: dL={dL_b:.1f}")
        self.assertGreaterEqual(atten_b, 0.30, f"realistic blue hover attenuation too low: {atten_b*100:.1f}%")
        self.assertLessEqual(atten_b, 0.50, f"realistic blue hover attenuation too extreme: {atten_b*100:.1f}%")

        # 4. Verify DASE7506 L1-L6 default lighting remains 100% unchanged (no ambient_direct / light_dist)
        for task in scene_presets.BENCHMARK_TASKS:
            lt_b = scene_presets.get_preset(task)["lighting"]
            self.assertNotIn("ambient_direct", lt_b)
            self.assertNotIn("light_dist", lt_b)
            lp_b = model_builder.light_params_from_config(lt_b)
            self.assertGreaterEqual(lp_b["ambient"][0], 0.36)

    def test_14_usb_cam_isp_pipeline_and_dase7506_byte_compat(self):
        """USB camera ISP params (gamma/contrast/s_curve/saturation/wb_gains) work cleanly and default to byte-exact no-op on DASE7506."""
        import types
        import sim_engine

        # 1. Verify DASE7506 L1-L6 presets carry ZERO usb_cam_* ISP overrides and default/identity ISP is zero-copy byte-exact
        raw = np.random.default_rng(2026).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        dummy_data = types.SimpleNamespace(qvel=np.zeros(6))
        dummy_ids = {"car_dof": [0, 1, 2]}
        eng_dummy = object.__new__(sim_engine.SimEngine)
        for task in scene_presets.BENCHMARK_TASKS:
            cfg_t = scene_presets.get_preset(task, seed=2026)
            nz = cfg_t["noise"]
            for k in (
                "usb_cam_brightness_bias",
                "usb_cam_gamma",
                "usb_cam_contrast",
                "usb_cam_s_curve",
                "usb_cam_saturation",
                "usb_cam_wb_gains",
                "usb_cam_ccm",
                "usb_cam_black_lift_rgb",
                "usb_cam_lens_blur_sigma",
                "usb_cam_near_defocus_sigma",
                "usb_cam_sensor_noise_std",
                "usb_cam_chroma_noise_std",
                "usb_cam_jpeg_quality",
            ):
                self.assertNotIn(k, nz, f"DASE7506 {task} must not carry optional ISP key {k}")
            # Verify omitted ISP & explicit identity ISP are both byte-for-byte identical (no-op fast path)
            out_omit = eng_dummy._apply_camera_realism({"cfg": cfg_t, "data": dummy_data, "ids": dummy_ids}, raw)
            cfg_ident = scene_presets.normalize_scene_config(
                {
                    "noise": {
                        "usb_cam_brightness_bias": 0.0,
                        "usb_cam_gamma": 1.0,
                        "usb_cam_contrast": 1.0,
                        "usb_cam_s_curve": 0.0,
                        "usb_cam_saturation": 1.0,
                        "usb_cam_wb_gains": [1.0, 1.0, 1.0],
                        "usb_cam_ccm": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        "usb_cam_black_lift_rgb": [0.0, 0.0, 0.0],
                        "usb_cam_lens_blur_sigma": 0.0,
                        "usb_cam_near_defocus_sigma": 0.0,
                        "usb_cam_sensor_noise_std": 0.0,
                        "usb_cam_chroma_noise_std": 0.0,
                        "usb_cam_jpeg_quality": 0,
                    }
                },
                base=cfg_t,
            )
            out_ident = eng_dummy._apply_camera_realism({"cfg": cfg_ident, "data": dummy_data, "ids": dummy_ids}, raw)
            self.assertIs(out_omit, raw, f"Omitted ISP on {task} must be zero-copy identity")
            self.assertIs(out_ident, raw, f"Explicit identity ISP on {task} must be zero-copy identity")
            self.assertEqual(out_omit.tobytes(), raw.tobytes())
            self.assertEqual(out_ident.tobytes(), raw.tobytes())

        # 2. Verify each ISP control visibly modulates rendered HTTP output in expected direction
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {
                "seed": 42,
                "camera_pitch_deg": 30.31,
                "lighting": "c55_warm_wood_night",
                "arm_shadow_mode": "realistic",
                "block_type": "cube_30",
                "color": "blue",
                "arm_xy_cmd": [270.0, 0.0],
                "usb_cam_brightness_bias": 0.0,
                "usb_cam_gamma": 1.0,
                "usb_cam_contrast": 1.0,
                "usb_cam_s_curve": 0.0,
                "usb_cam_saturation": 1.0,
                "usb_cam_wb_gains": [1.0, 1.0, 1.0],
                "usb_cam_ccm": None,
                "usb_cam_black_lift_rgb": None,
                "usb_cam_lens_blur_sigma": 0.0,
                "usb_cam_near_defocus_sigma": 0.0,
                "usb_cam_sensor_noise_std": 0.0,
                "usb_cam_chroma_noise_std": 0.0,
                "usb_cam_jpeg_quality": 0,
            },
        )

        def _cap_rgb():
            _, cap = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "capture", "capture_frame": "full"})
            return np.asarray(PILImage.open(io.BytesIO(base64.b64decode(cap["frame_png_b64"]))).convert("RGB"), dtype=np.float32)

        base_rgb = _cap_rgb()
        # Gamma > 1 brightens midtones, Gamma < 1 darkens midtones
        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"usb_cam_gamma": 1.40}})
        g_hi = _cap_rgb()
        self.assertGreater(float(g_hi.mean()), float(base_rgb.mean()) + 15.0)
        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"usb_cam_gamma": 0.70}})
        g_lo = _cap_rgb()
        self.assertLess(float(g_lo.mean()), float(base_rgb.mean()) - 15.0)

        # Reset gamma, test contrast > 1 & s_curve > 0 increase dynamic range (std)
        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"usb_cam_gamma": 1.0, "usb_cam_contrast": 1.30}})
        c_rgb = _cap_rgb()
        self.assertGreater(float(c_rgb.std()), float(base_rgb.std()) + 3.0)

        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"usb_cam_contrast": 1.0, "usb_cam_s_curve": 1.0}})
        s_rgb = _cap_rgb()
        self.assertGreater(float(s_rgb.std()), float(base_rgb.std()) + 4.0)

        # Reset s_curve, test saturation > 1 boosts chroma spread (max-min per pixel)
        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"usb_cam_s_curve": 0.0, "usb_cam_saturation": 1.5}})
        sat_rgb = _cap_rgb()
        base_chroma = float((base_rgb.max(axis=2) - base_rgb.min(axis=2)).mean())
        sat_chroma = float((sat_rgb.max(axis=2) - sat_rgb.min(axis=2)).mean())
        self.assertGreater(sat_chroma, base_chroma * 1.25)

        # Reset saturation, test wb_gains shifts R/B ratio
        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"usb_cam_saturation": 1.0, "usb_cam_wb_gains": [1.18, 1.0, 0.84]}})
        wb_rgb = _cap_rgb()
        base_rb = float(base_rgb[:, :, 0].mean() / max(1.0, base_rgb[:, :, 2].mean()))
        wb_rb = float(wb_rgb[:, :, 0].mean() / max(1.0, wb_rgb[:, :, 2].mean()))
        self.assertGreater(wb_rb, base_rb * 1.25)

        # Verify FPV optical lens blur reduces edge gradient and CMOS sensor noise raises flat-desk noise std
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"noise": {"usb_cam_wb_gains": [1.0, 1.0, 1.0], "usb_cam_lens_blur_sigma": 1.2, "usb_cam_sensor_noise_std": 0.0}},
        )
        blur_rgb = _cap_rgb()
        import cv2
        base_lap = float(cv2.Laplacian(base_rgb.mean(axis=2).astype(np.float32), cv2.CV_32F).var())
        blur_lap = float(cv2.Laplacian(blur_rgb.mean(axis=2).astype(np.float32), cv2.CV_32F).var())
        self.assertLess(blur_lap, base_lap * 0.50, f"usb_cam_lens_blur_sigma did not soften sharpness: {blur_lap:.2f} vs {base_lap:.2f}")

        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"noise": {"usb_cam_lens_blur_sigma": 0.0, "usb_cam_sensor_noise_std": 4.0, "usb_cam_chroma_noise_std": 1.2}},
        )
        noisy_rgb = _cap_rgb()
        base_hp = float(np.diff(base_rgb[60:140, 60:180].mean(axis=2), axis=1).std())
        noisy_hp = float(np.diff(noisy_rgb[60:140, 60:180].mean(axis=2), axis=1).std())
        self.assertGreater(noisy_hp, base_hp + 2.0, f"usb_cam_sensor_noise_std did not add CMOS grain: {noisy_hp:.2f} vs {base_hp:.2f}")

    def test_15_c55_real_acrylic_end_effector_and_legacy_isolation(self):
        """c55_real_acrylic remodels wrist/spring/nut/bell-cup with zero site drift & keeps DASE7506 strictly on legacy."""
        # 1. DASE7506 L1-L6 strictly stay on "legacy" with original cad_end_link and zero c55 procedural meshes
        for task in scene_presets.BENCHMARK_TASKS:
            cfg_t = scene_presets.get_preset(task, seed=2026)
            self.assertEqual(cfg_t["car"].get("end_effector_style"), "legacy")
            xml_t = model_builder.build_mjcf(cfg_t)
            self.assertIn('name="cad_end_link"', xml_t)
            self.assertNotIn("mesh_c55_bell_cup", xml_t)
            self.assertNotIn("c55_bot_plate", xml_t)
            self.assertNotIn("c55_pneu_red_collar", xml_t)

        # 2. c55_twin_* presets & c55_random_pick default to "c55_real_acrylic" with v2 triangular wrist, 3 brass standoffs,
        #    non-emissive frosted bell cup (emission=0.0), extended tabletop/wall, and default pitches 25..35 deg
        self.assertEqual(scene_presets.C55_DEFAULT_PITCHES_DEG, (25.0, 27.5, 30.0, 32.5, 35.0))
        for pname in ("c55_twin", "c55_twin_31deg", "c55_twin_23deg"):
            cfg_c = scene_presets.get_preset(pname, seed=2026)
            self.assertEqual(cfg_c["car"].get("end_effector_style"), "c55_real_acrylic")
            self.assertGreaterEqual(
                float((cfg_c.get("wall") or {}).get("x_m", 0.0)),
                2.6 if pname == "c55_twin_23deg" else 1.45,
            )
            self.assertGreater(float((cfg_c.get("lighting") or {}).get("side_fill_intensity", 0.0)), 0.0)
            xml_c = model_builder.build_mjcf(cfg_c)
            for token in (
                "mesh_c55_bell_cup",
                "mesh_c55_spring_coil",
                "mesh_c55_hex_nut",
                "mesh_c55_wrist_plate",
                "c55_bot_plate",
                "c55_brass_top_h0",
                "c55_brass_rear_h0",
                "c55_brass_front_h0",
                "c55_pneu_red_collar",
                "c55_white_spacer_l",
                "c55_up_main_l",
                "c55_fore_main_l",
                "c55_crank_tail_l",
                "c55_el_tri_top",
                "c55_par_up_l",
                "c55_par_fore_l",
                "c55_r_horn",
                "c55_r_pushrod",
                "arm_tube_31",
                "c55_glint_fr",
                "room_bounce_front",
                'name="mat_c55_cup"',
                'emission="0.0"',
                'size="2.40 2.20 0.020"',
            ):
                self.assertIn(token, xml_c, f"Missing {token} in c55_real_acrylic MJCF for {pname}")
            self.assertNotIn('name="cad_end_link"', xml_c)

        # 3. Exact geometric site equivalence (cup_mouth_site & nut_bottom_site) between legacy and c55_real_acrylic
        # 3a. Exact static MuJoCo site coordinates (zero millimeter drift: < 1e-6 m)
        import mujoco
        site_pos = {}
        for style in ("legacy", "c55_real_acrylic"):
            cfg_s, _ = scene_presets.build_c55_random_pick_config(
                {"seed": 2026, "empty_table": True, "camera_pitch_deg": 30.31, "end_effector_style": style}
            )
            m_s = mujoco.MjModel.from_xml_string(model_builder.build_mjcf(cfg_s), assets=model_builder.load_mesh_assets())
            d_s = mujoco.MjData(m_s)
            mujoco.mj_resetDataKeyframe(m_s, d_s, 0)
            mujoco.mj_forward(m_s, d_s)
            sid_n = mujoco.mj_name2id(m_s, mujoco.mjtObj.mjOBJ_SITE, "nut_bottom_site")
            sid_c = mujoco.mj_name2id(m_s, mujoco.mjtObj.mjOBJ_SITE, "cup_mouth_site")
            site_pos[style] = (d_s.site_xpos[sid_n].copy(), d_s.site_xpos[sid_c].copy())
        self.assertLess(float(np.linalg.norm(site_pos["legacy"][0] - site_pos["c55_real_acrylic"][0])), 1e-6)
        self.assertLess(float(np.linalg.norm(site_pos["legacy"][1] - site_pos["c55_real_acrylic"][1])), 1e-6)

        # 3a-bis. Exact geometric closure (< 1.0 mm) of every c55_real_acrylic 4-bar linkage rod & continuous air tube across 4 representative poses
        import sim_engine as _se
        cfg_cl, _ = scene_presets.build_c55_random_pick_config(
            {"seed": 2026, "empty_table": True, "camera_pitch_deg": 30.31, "end_effector_style": "c55_real_acrylic"}
        )
        m_cl = mujoco.MjModel.from_xml_string(model_builder.build_mjcf(cfg_cl), assets=model_builder.load_mesh_assets())
        d_cl = mujoco.MjData(m_cl)
        ids_cl = _se._resolve_sim_ids(m_cl)
        asc_cl = cfg_cl["car"]["arm_scale"]
        mujoco.mj_resetDataKeyframe(m_cl, d_cl, 0)
        for pose_xyz in ([160.0, 0.0, 135.0], [260.0, 0.0, 90.0], [295.0, -45.0, -5.0], [320.0, 0.0, -20.0]):
            p_loc = model_builder.arm_cmd_to_local_m(pose_xyz, arm_scale=asc_cl)
            q_yaw_p, r_w_p, z_rel_p = model_builder.arm_local_m_to_turret_rz(p_loc)
            d_cl.qpos[ids_cl["jnt_qpos"]["arm_yaw"]] = q_yaw_p
            d_cl.qpos[ids_cl["jnt_qpos"]["arm_r"]] = r_w_p
            d_cl.qpos[ids_cl["jnt_qpos"]["arm_z"]] = z_rel_p
            _se._sync_fourbar_visual_links(m_cl, d_cl, ids=ids_cl)
            kp = model_builder.compute_c55_linkage_keypoints(r_w_p, z_rel_p)
            for gname, pa, pb, pad in (
                ("c55_up_main_l", kp["S"], kp["E"], 0.0020),
                ("c55_up_main_r", kp["S"], kp["E"], 0.0020),
                ("c55_fore_main_l", kp["E"], kp["W_rear_ee"], 0.0015),
                ("c55_fore_main_r", kp["E"], kp["W_rear_ee"], 0.0015),
                ("c55_crank_tail_l", kp["E"], kp["C_rear"], 0.0020),
                ("c55_crank_tail_r", kp["E"], kp["C_rear"], 0.0020),
                ("c55_par_up_l", kp["S_rear"], kp["E_rear"], 0.0042),
                ("c55_par_fore_l", kp["E_peak"], kp["W_peak_ee"], 0.0042),
                ("c55_r_horn", kp["S"], kp["S_horn"], 0.0048),
                ("c55_r_pushrod", kp["S_horn"], kp["C_rear"], 0.0042),
                ("c55_el_tri_rear", kp["E"], kp["E_rear"], 0.0015),
                ("c55_el_tri_front", kp["E"], kp["E_peak"], 0.0015),
                ("c55_el_tri_top", kp["E_rear"], kp["E_peak"], 0.0015),
            ):
                gid = mujoco.mj_name2id(m_cl, mujoco.mjtObj.mjOBJ_GEOM, gname)
                self.assertGreaterEqual(gid, 0, f"missing geom {gname}")
                pos = np.array(m_cl.geom_pos[gid], dtype=np.float64)
                mat = np.zeros(9, dtype=np.float64)
                mujoco.mju_quat2Mat(mat, m_cl.geom_quat[gid])
                ax_x = mat.reshape(3, 3)[:, 0]
                hl = float(m_cl.geom_size[gid, 0])
                for pt in (pa, pb):
                    v = np.array([pt[0], pos[1], pt[1]], dtype=np.float64) - pos
                    along = float(np.dot(v, ax_x))
                    perp = float(np.linalg.norm(v - along * ax_x))
                    err_mm = math.hypot(perp, abs(abs(along) - (hl - pad))) * 1000.0
                    self.assertLess(err_mm, 1.0, f"{gname} closure error {err_mm:.3f}mm >= 1mm at {pose_xyz}")
            # Verify continuous silicone air tube (0 gap between consecutive segments & exact wrist entry)
            prev_end = None
            for k in range(model_builder.C55_TUBE_SEGMENTS):
                gid = mujoco.mj_name2id(m_cl, mujoco.mjtObj.mjOBJ_GEOM, f"arm_tube_{k}")
                pos = np.array(m_cl.geom_pos[gid], dtype=np.float64)
                mat = np.zeros(9, dtype=np.float64)
                mujoco.mju_quat2Mat(mat, m_cl.geom_quat[gid])
                ax_z = mat.reshape(3, 3)[:, 2]
                hl_raw = float(m_cl.geom_size[gid, 1]) / 1.03
                p0 = pos - hl_raw * ax_z
                p1 = pos + hl_raw * ax_z
                if prev_end is not None:
                    self.assertLess(float(np.linalg.norm(p0 - prev_end)) * 1000.0, 0.5, f"tube gap at seg {k} {pose_xyz}")
                prev_end = p1
            pneu_pt = np.array([kp["W_pneu"][0], 0.0, kp["W_pneu"][1]], dtype=np.float64)
            self.assertLess(float(np.linalg.norm(prev_end - pneu_pt)) * 1000.0, 0.5, f"tube wrist mismatch at {pose_xyz}")

        # 3b. Dynamic HTTP shadow_step UV equivalence (< 1.0 px across 4ms PD settling steps)
        for xyz in ((270.0, 0.0, 15.0), (270.0, 0.0, -10.0)):
            uvs = {}
            for style in ("legacy", "c55_real_acrylic"):
                _http_post_json(
                    self.base_url,
                    "/api/scene/c55_random_pick",
                    {
                        "seed": 2026,
                        "empty_table": True,
                        "camera_pitch_deg": 30.31,
                        "camera_yaw_deg": 5.55,
                        "camera_roll_deg": 0.15,
                        "end_effector_style": style,
                    },
                )
                _http_post_json(
                    self.base_url,
                    "/api/scene/config",
                    {"noise": {"arm_zero_drift_mm": 0.0}},
                )
                _, r = _http_post_json(
                    self.base_url,
                    "/api/shadow/step",
                    {"cmd_type": "arm", "payload": {"x": xyz[0], "y": xyz[1], "z": xyz[2]}, "wait_settle": True},
                )
                uvs[style] = (r["sim_nut_uv"], r["sim_cup_uv"])
            duv_nut = math.hypot(
                uvs["legacy"][0][0] - uvs["c55_real_acrylic"][0][0],
                uvs["legacy"][0][1] - uvs["c55_real_acrylic"][0][1],
            )
            duv_cup = math.hypot(
                uvs["legacy"][1][0] - uvs["c55_real_acrylic"][1][0],
                uvs["legacy"][1][1] - uvs["c55_real_acrylic"][1][1],
            )
            self.assertLess(duv_nut, 1.0, f"nut_bottom_site drifted by {duv_nut:.3f} px at {xyz}")
            self.assertLess(duv_cup, 1.0, f"cup_mouth_site drifted by {duv_cup:.3f} px at {xyz}")

        # 4. Verify physical suction grasp & lift still succeeds cleanly under c55_real_acrylic
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {
                "seed": 505,
                "camera_pitch_deg": 31.0,
                "block_type": "cube_30",
                "color": "blue",
                "arm_xy_cmd": [275.0, 0.0],
                "yaw_deg": 0.0,
                "post_pump_drop_first_move": False,
            },
        )
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 275.0, "y": 0.0, "z": 20.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "pump", "payload": {"on": True}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 275.0, "y": 0.0, "z": -16.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 275.0, "y": 0.0, "z": 65.0}, "wait_settle": True})
        _, truth = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
        self.assertEqual(truth.get("verdict"), "LIFTED_OK", f"c55_real_acrylic failed to lift sweet-spot cube_30: {truth}")
        self.assertTrue(truth.get("lifted_25mm"))

    def test_16_real_stress_warp_varnish_ae_awb_and_multiblock_bowl(self):
        """Verify real_stress nonlinear warp/sag, glossy_varnish glare, dynamic AE/AWB, multi-block + bowl drop truth, and standard/L1-L6 zero regression."""
        import cv2

        # 1. Zero regression: DASE7506 L1-L6 & default standard c55_random_pick keep all stress features strictly OFF
        for task in scene_presets.BENCHMARK_TASKS:
            cfg_t = scene_presets.get_preset(task, seed=42)
            nz_t = cfg_t.get("noise") or {}
            for k_stress in (
                "arm_polar_warp_mm",
                "arm_gravity_sag_mm",
                "usb_cam_dynamic_ae_strength",
                "usb_cam_dynamic_awb_strength",
            ):
                self.assertNotIn(k_stress, nz_t, f"DASE7506 {task} must not carry optional stress key {k_stress}")
            xml_t = model_builder.build_mjcf(cfg_t)
            self.assertNotIn("c55_varnish_glare", xml_t)
            self.assertNotIn("_varnish", xml_t)

        cfg_std, meta_std = scene_presets.build_c55_random_pick_config({"seed": 2026, "camera_pitch_deg": 30.31})
        self.assertEqual(meta_std["realism_tier"], "standard")
        self.assertEqual(meta_std["block_finish"], "matte")
        self.assertEqual(meta_std["distractor_count"], 0)
        self.assertFalse(meta_std["include_bowl"])
        self.assertFalse(meta_std["edge_bias"])
        self.assertEqual(float((cfg_std.get("noise") or {}).get("arm_polar_warp_mm", 0.0)), 0.0)
        self.assertEqual(float((cfg_std.get("noise") or {}).get("usb_cam_dynamic_ae_strength", 0.0)), 0.0)
        self.assertNotIn("c55_varnish_glare", model_builder.build_mjcf(cfg_std))

        # 2. Nonlinear polar warp & gravity sag: accurate near Y=0, pronounced lateral offset at |Y|=50
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {
                "seed": 2026,
                "empty_table": True,
                "realism_tier": "real_stress",
                "camera_pitch_deg": 30.31,
                "arm_xy_jitter_mm": 0.0,
                "arm_z_jitter_mm": 0.0,
                "arm_deadband_mm": 0.0,
                "post_pump_drop_first_move": False,
            },
        )
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}},
        )
        _, st_w = _http_get_json(self.base_url, "/api/state")
        asc = st_w["scene_config"]["car"]["arm_scale"]

        def _phys_err_mm(xyz):
            _, r = _http_post_json(
                self.base_url,
                "/api/shadow/step",
                {"cmd_type": "arm", "payload": {"x": xyz[0], "y": xyz[1], "z": xyz[2]}, "wait_settle": True},
            )
            nom = model_builder.arm_cmd_to_local_m(xyz, arm_scale=asc)
            act = model_builder.arm_cmd_to_local_m(r["sim_pose_xyz"], arm_scale=asc)
            return math.sqrt(sum((a - b) ** 2 for a, b in zip(nom, act))) * 1000.0

        err_center = _phys_err_mm([250.0, 0.0, 20.0])
        err_lat_neg = _phys_err_mm([285.0, -50.0, 0.0])
        err_lat_pos = _phys_err_mm([285.0, 50.0, 0.0])
        self.assertLess(err_center, 2.5, f"real_stress center Y=0 error too large: {err_center:.2f} mm")
        self.assertGreater(err_lat_neg, 5.5, f"real_stress Y=-50 polar warp too weak: {err_lat_neg:.2f} mm")
        self.assertGreater(err_lat_pos, 5.5, f"real_stress Y=+50 polar warp too weak: {err_lat_pos:.2f} mm")

        # 3. Glossy varnish glare visibly brightens yellow 50mm top face vs matte without blowing out desk
        def _yellow_top_L(tier):
            _http_post_json(
                self.base_url,
                "/api/scene/c55_random_pick",
                {
                    "seed": 2026,
                    "realism_tier": tier,
                    "camera_pitch_deg": 30.31,
                    "camera_yaw_deg": 6.96,
                    "camera_roll_deg": 0.98,
                    "block_type": "cube_50",
                    "color": "yellow",
                    "arm_xy_cmd": [275.0, 0.0],
                    "yaw_deg": -8.0,
                    "post_pump_drop_first_move": False,
                },
            )
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 160.0, "y": 0.0, "z": 135.0}, "wait_settle": True})
            png = urllib.request.urlopen(f"{self.base_url}/api/frame.png", timeout=10.0).read()
            bgr = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            sub_l = lab[175:350, 295:440, 0].astype(np.float32)
            sub_b = lab[175:350, 295:440, 2].astype(np.float32)
            mask = (sub_b >= 160) | (sub_l >= 225)
            vals = sub_l[mask]
            desk_g = cv2.cvtColor(bgr[70:150, 70:210], cv2.COLOR_BGR2GRAY)
            return float(np.percentile(vals, 85)), float((desk_g >= 250).mean() * 100.0)

        top_l_matte, desk_oe_matte = _yellow_top_L("standard")
        top_l_varnish, desk_oe_varnish = _yellow_top_L("real_stress")
        self.assertGreater(top_l_varnish - top_l_matte, 8.0, f"glossy_varnish did not boost top glare: {top_l_varnish:.1f} vs {top_l_matte:.1f}")
        self.assertLess(desk_oe_varnish, 5.0, f"glossy_varnish blew out desk: {desk_oe_varnish:.2f}%")

        # 4. Dynamic AE/AWB: black arm entering FOV lifts unoccluded desk patch under real_stress, invariant under standard
        def _ae_delta(tier):
            _http_post_json(
                self.base_url,
                "/api/scene/c55_random_pick",
                {
                    "seed": 2026,
                    "realism_tier": tier,
                    "camera_pitch_deg": 30.31,
                    "camera_yaw_deg": 6.96,
                    "camera_roll_deg": 0.98,
                    "block_type": "cube_40",
                    "color": "red",
                    "arm_xy_cmd": [275.0, 0.0],
                    "post_pump_drop_first_move": False,
                },
            )
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 160.0, "y": 0.0, "z": 135.0}, "wait_settle": True})
            rgb0 = np.asarray(PILImage.open(io.BytesIO(urllib.request.urlopen(f"{self.base_url}/api/frame.png", timeout=10.0).read())).convert("RGB"), dtype=np.float32)[120:220, 40:140]
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 270.0, "y": 0.0, "z": 10.0}, "wait_settle": True})
            rgb1 = np.asarray(PILImage.open(io.BytesIO(urllib.request.urlopen(f"{self.base_url}/api/frame.png", timeout=10.0).read())).convert("RGB"), dtype=np.float32)[120:220, 40:140]
            l0 = float((0.299 * rgb0[:, :, 0] + 0.587 * rgb0[:, :, 1] + 0.114 * rgb0[:, :, 2]).mean())
            l1 = float((0.299 * rgb1[:, :, 0] + 0.587 * rgb1[:, :, 1] + 0.114 * rgb1[:, :, 2]).mean())
            rb0 = float(rgb0[:, :, 0].mean() / max(1.0, rgb0[:, :, 2].mean()))
            rb1 = float(rgb1[:, :, 0].mean() / max(1.0, rgb1[:, :, 2].mean()))
            return l1 - l0, rb1 - rb0

        dl_std, drb_std = _ae_delta("standard")
        dl_str, drb_str = _ae_delta("real_stress")
        self.assertLess(abs(dl_std), 0.8, f"standard AE should stay locked, got dl={dl_std:.2f}")
        self.assertGreater(dl_str, 2.0, f"real_stress dynamic AE did not lift brightness: dl={dl_str:.2f}")
        self.assertGreater(abs(drb_str), 0.015, f"real_stress dynamic AWB did not shift R/B: drb={drb_str:.4f}")

        # 5. Multi-block (distractor_count=2) + edge_bias + include_bowl collision-free spawn & bowl drop truth
        for sd in (3031, 4042, 5053):
            cfg_mb, meta_mb = scene_presets.build_c55_random_pick_config(
                {"seed": sd, "realism_tier": "real_stress", "distractor_count": 2, "edge_bias": True, "include_bowl": True}
            )
            self.assertEqual(len(cfg_mb["blocks"]), 3, f"expected 3 blocks for seed={sd}")
            self.assertEqual(len(cfg_mb["targets"]), 1, f"expected 1 light-green bowl for seed={sd}")
            self.assertEqual(cfg_mb["targets"][0]["kind"], "bowl")
            tx, ty = meta_mb["spawn_arm_xy_cmd"]
            is_edge = (abs(ty) >= 34.9) or (tx <= 250.1) or (tx >= 301.9)
            self.assertTrue(is_edge, f"edge_bias target ({tx}, {ty}) not on lateral/near/far edge for seed={sd}")
            pts = [b["pos_m"] for b in cfg_mb["blocks"]]
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    sep_mm = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) * 1000.0
                    self.assertGreaterEqual(sep_mm, 85.0, f"block overlap {sep_mm:.1f}mm < 85mm for seed={sd}")
            bp = cfg_mb["targets"][0]["pos_m"]
            for p_blk in pts:
                bsep_mm = math.hypot(p_blk[0] - bp[0], p_blk[1] - bp[1]) * 1000.0
                self.assertGreaterEqual(bsep_mm, 88.0, f"block-bowl overlap {bsep_mm:.1f}mm < 88mm for seed={sd}")

        # End-to-end pick & release into green_bowl -> dropped_in_bowl=True & verdict=DROPPED_IN_BOWL_OK
        _, r_setup = _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {
                "seed": 6064,
                "camera_pitch_deg": 30.31,
                "block_type": "cube_30",
                "color": "red",
                "arm_xy_cmd": [270.0, -35.0],
                "yaw_deg": 0.0,
                "distractor_count": 2,
                "include_bowl": True,
                "bowl_arm_xy_cmd": [295.0, 68.0],
                "post_pump_drop_first_move": False,
            },
        )
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}},
        )
        self.assertEqual(len(r_setup["blocks"]), 3)
        self.assertEqual(len(r_setup["targets"]), 1)
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 270.0, "y": -35.0, "z": 25.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "pump", "payload": {"on": True}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 270.0, "y": -35.0, "z": -16.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 270.0, "y": -35.0, "z": 70.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 295.0, "y": 68.0, "z": 70.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 295.0, "y": 68.0, "z": 18.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "pump", "payload": {"on": False}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 250.0, "y": 0.0, "z": 120.0}, "wait_settle": True})
        _, tr_bowl = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
        self.assertTrue(tr_bowl.get("has_bowl"))
        self.assertTrue(tr_bowl.get("dropped_in_bowl"), f"Expected dropped_in_bowl=True, got {tr_bowl}")
        self.assertEqual(tr_bowl.get("verdict"), "DROPPED_IN_BOWL_OK")

    def test_17_sim_bridge_compound_commands_order_and_drop(self):
        """sim_bridge executes compound &&/; commands in strict order (pump + sleep + double-send /position) without swallowing /set_arm_cup."""
        import contextlib
        import sim_bridge

        # 1. Verify quote-preserving command splitting
        parts = sim_bridge._split_shell_commands(
            'source /opt/ros/humble/setup.bash && export ROS_DOMAIN_ID=0; '
            'ros2 service call /set_arm_cup std_srvs/srv/SetBool "{data: false}" && '
            'sleep 0.5 && '
            'ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 250.0, y: 0.0, z: 110.0}"'
        )
        self.assertEqual(len(parts), 5)
        self.assertIn("/set_arm_cup", parts[2])
        self.assertEqual(parts[3], "sleep 0.5")
        self.assertIn("{x: 250.0, y: 0.0, z: 110.0}", parts[4])

        # 2. Live end-to-end compound pick & release.sh --mode drop via sim_bridge (with post_pump_drop_first_move=True!)
        sim_uri = self.base_url.replace("http://", "sim://")
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {
                "seed": 7071,
                "camera_pitch_deg": 30.31,
                "block_type": "cube_30",
                "color": "red",
                "arm_xy_cmd": [270.0, -35.0],
                "yaw_deg": 0.0,
                "include_bowl": True,
                "bowl_arm_xy_cmd": [295.0, 68.0],
                "post_pump_drop_first_move": True,
            },
        )
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}},
        )

        # Hover over target, then compound with full real $ROS2CAR_ROS_ENV preamble (incl. mkdir -p /dev/shm/rcllog)
        ros_env = (
            "mkdir -p /dev/shm/rcllog 2>/dev/null; export ROS_LOG_DIR=/dev/shm/rcllog; "
            "source /opt/ros/humble/setup.bash; source /home/pi/crobot_ws_ros2/install/setup.bash; "
            "export ROS_DOMAIN_ID=10; export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp; "
        )
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
            rc_hov = sim_bridge.main([
                sim_uri,
                ros_env + 'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 270.0, y: -35.0, z: 25.0}" --keep-alive 2',
            ])
            rc_pick = sim_bridge.main([
                sim_uri,
                ros_env
                + 'timeout 15 ros2 service call /set_arm_cup std_srvs/srv/SetBool "{data: true}" >/dev/null && '
                'sleep 0.3 && '
                'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 270.0, y: -35.0, z: -16.0}" --keep-alive 1 >/dev/null && '
                'sleep 0.3 && '
                'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 270.0, y: -35.0, z: -16.0}" --keep-alive 1 >/dev/null',
            ])
            rc_carry = sim_bridge.main([
                sim_uri,
                ros_env
                + 'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 270.0, y: -35.0, z: 75.0}" --keep-alive 2 && '
                'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 295.0, y: 68.0, z: 75.0}" --keep-alive 2 && '
                'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 295.0, y: 68.0, z: 22.0}" --keep-alive 2',
            ])
        self.assertEqual(rc_hov, 0, buf_err.getvalue())
        self.assertEqual(rc_pick, 0, buf_err.getvalue())
        self.assertEqual(rc_carry, 0, buf_err.getvalue())
        _, tr_mid = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
        self.assertTrue(tr_mid.get("pump_on"), f"pump should be ON before drop: {tr_mid}")
        self.assertTrue(tr_mid.get("attached"), f"block should be attached over bowl: {tr_mid}")

        # Compound release.sh --mode drop: pump OFF -> sleep 0.5 (free-fall into bowl) -> double-send lift to Z=110
        buf_out2, buf_err2 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_out2), contextlib.redirect_stderr(buf_err2):
            rc_drop = sim_bridge.main([
                sim_uri,
                ros_env
                + 'timeout 15 ros2 service call /set_arm_cup std_srvs/srv/SetBool "{data: false}" >/dev/null && '
                'sleep 0.5 && '
                'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 250.0, y: 0.0, z: 110.0}" --keep-alive 2 >/dev/null && '
                'sleep 0.3 && '
                'timeout 15 ros2 topic pub --once /position geometry_msgs/msg/Point "{x: 250.0, y: 0.0, z: 110.0}" --keep-alive 2 >/dev/null',
            ])
        self.assertEqual(rc_drop, 0, buf_err2.getvalue())
        _, tr_after = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
        self.assertFalse(tr_after.get("pump_on"), f"/set_arm_cup false was swallowed! {tr_after}")
        self.assertFalse(tr_after.get("attached"), f"block stayed attached after drop! {tr_after}")
        self.assertTrue(tr_after.get("dropped_in_bowl"), f"block did not drop into bowl! {tr_after}")
        self.assertEqual(tr_after.get("verdict"), "DROPPED_IN_BOWL_OK")
        _, st_after = _http_get_json(self.base_url, "/api/state")
        self.assertGreater(float(st_after["arm_cmd_xyz"][2]), 95.0, "arm should have lifted to Z=110 after drop")

        # 3. Short-circuit failure: unsupported subcommand aborts immediately without executing trailing command
        buf_out3, buf_err3 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf_out3), contextlib.redirect_stderr(buf_err3):
            rc_fail = sim_bridge.main([
                sim_uri,
                'definitely_unknown_cmd_xyz && ros2 service call /set_arm_cup std_srvs/srv/SetBool "{data: true}"',
            ])
        self.assertNotEqual(rc_fail, 0)
        _, tr_fail = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
        self.assertFalse(tr_fail.get("pump_on"), "trailing command must not run after earlier failure")

    def test_18_c55_random_pick_bowl_reachability_20_seeds(self):
        """Across 20 random seeds with include_bowl=True & distractor_count=1, bowl_arm_xy_cmd is 20/20 non-null, |Y|<=74, R<=326, zero overlap."""
        for idx, sd in enumerate(range(1001, 1021)):
            edge_b = bool(idx % 2 == 1)
            cfg_b, meta_b = scene_presets.build_c55_random_pick_config(
                {
                    "seed": sd,
                    "include_bowl": True,
                    "distractor_count": 1,
                    "edge_bias": edge_b,
                }
            )
            bowl_cmd = meta_b.get("bowl_arm_xy_cmd")
            self.assertIsNotNone(bowl_cmd, f"seed={sd} (edge_bias={edge_b}) produced null bowl_arm_xy_cmd: {meta_b}")
            bx_cmd, by_cmd = float(bowl_cmd[0]), float(bowl_cmd[1])
            self.assertGreaterEqual(bx_cmd, 245.0, f"seed={sd} bowl X={bx_cmd} < 245")
            self.assertLessEqual(bx_cmd, 315.0, f"seed={sd} bowl X={bx_cmd} > 315")
            self.assertLessEqual(abs(by_cmd), 74.0 + 1e-6, f"seed={sd} bowl |Y|={abs(by_cmd)} > 74")
            self.assertLessEqual(math.hypot(bx_cmd, by_cmd), 326.0 + 1e-6, f"seed={sd} bowl R_xy > 326")

            self.assertEqual(len(cfg_b["targets"]), 1, f"seed={sd} missing bowl target")
            self.assertEqual(len(cfg_b["blocks"]), 2, f"seed={sd} expected target + 1 distractor")
            bp = cfg_b["targets"][0]["pos_m"]
            t_pos = cfg_b["blocks"][0]["pos_m"]
            d_pos = cfg_b["blocks"][1]["pos_m"]
            d_tb = math.hypot(t_pos[0] - bp[0], t_pos[1] - bp[1]) * 1000.0
            d_db = math.hypot(d_pos[0] - bp[0], d_pos[1] - bp[1]) * 1000.0
            d_td = math.hypot(t_pos[0] - d_pos[0], t_pos[1] - d_pos[1]) * 1000.0
            self.assertGreaterEqual(d_tb, 90.0 - 0.1, f"seed={sd} target-bowl {d_tb:.1f}mm < 90mm")
            self.assertGreaterEqual(d_db, 95.0 - 0.1, f"seed={sd} distractor-bowl {d_db:.1f}mm < 95mm")
            self.assertGreaterEqual(d_td, 85.0 - 0.1, f"seed={sd} target-distractor {d_td:.1f}mm < 85mm")

    def test_19_real_stress_v2_low_z_warp_edge_slide_trial20_replay_and_edge_zones(self):
        """Verify real_stress v2 low-Z warp/compression, edge-graze sliding, c55_trial20_replay, edge_zone bounds, and standard/legacy zero regression."""
        # 1. Zero regression on L1-L6 / legacy & standard c55_random_pick
        for task in scene_presets.BENCHMARK_TASKS:
            cfg_t = scene_presets.get_preset(task, seed=42)
            nz_t = cfg_t.get("noise") or {}
            self.assertNotIn("arm_low_z_forward_mm", nz_t)
            self.assertNotIn("arm_low_z_compress_mm", nz_t)
            xml_t = model_builder.build_mjcf(cfg_t)
            self.assertIn('friction="0.02 0.001 0.0001"', xml_t)
            self.assertIn('friction="0.95 0.005 0.0001"', xml_t)
            self.assertNotIn('priority="1"', xml_t)
            self.assertNotIn('priority="2"', xml_t)

        cfg_std, _ = scene_presets.build_c55_random_pick_config({"seed": 2026, "camera_pitch_deg": 30.3})
        xml_std = model_builder.build_mjcf(cfg_std)
        self.assertEqual(float((cfg_std.get("noise") or {}).get("arm_low_z_forward_mm", 0.0)), 0.0)
        self.assertEqual(float((cfg_std.get("noise") or {}).get("arm_low_z_compress_mm", 0.0)), 0.0)
        self.assertIn('friction="0.02 0.001 0.0001"', xml_std)
        self.assertIn('friction="0.95 0.005 0.0001"', xml_std)

        # 2. Low-Z warp monotonicity & right-side (-Y) stronger bias + cube_30 physical reachability at (230, -51, -20)
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {
                "seed": 2026,
                "empty_table": True,
                "realism_tier": "real_stress",
                "camera_pitch_deg": 30.3,
                "arm_polar_warp_mm": 0.0,
                "arm_gravity_sag_mm": 0.0,
                "arm_xy_jitter_mm": 0.0,
                "arm_z_jitter_mm": 0.0,
                "arm_deadband_mm": 0.0,
                "post_pump_drop_first_move": False,
            },
        )
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}},
        )
        _, st_lz = _http_get_json(self.base_url, "/api/state")
        asc = st_lz["scene_config"]["car"]["arm_scale"]

        def _delta_xz_mm(xyz):
            _, r = _http_post_json(
                self.base_url,
                "/api/shadow/step",
                {"cmd_type": "arm", "payload": {"x": xyz[0], "y": xyz[1], "z": xyz[2]}, "wait_settle": True},
            )
            nom = model_builder.arm_cmd_to_local_m(xyz, arm_scale=asc)
            act = model_builder.arm_cmd_to_local_m(r["sim_pose_xyz"], arm_scale=asc)
            return (act[0] - nom[0]) * 1000.0, (act[2] - nom[2]) * 1000.0

        dx_hi, dz_hi = _delta_xz_mm([250.0, 0.0, 22.0])
        dx_mid, dz_mid = _delta_xz_mm([250.0, 0.0, 0.0])
        dx_lo_c, dz_lo_c = _delta_xz_mm([250.0, 0.0, -20.0])
        dx_lo_l, dz_lo_l = _delta_xz_mm([235.0, 51.0, -20.0])
        dx_lo_r, dz_lo_r = _delta_xz_mm([235.0, -51.0, -20.0])
        self.assertLess(abs(dx_hi), 0.8, f"low-Z forward must stay ~0 at Z=22, got {dx_hi:.2f}mm")
        self.assertLess(abs(dz_hi), 0.8, f"low-Z compress must stay ~0 at Z=22, got {dz_hi:.2f}mm")
        self.assertGreater(dx_lo_c, dx_mid + 2.0, f"low-Z forward not monotonic: {dx_mid:.2f} -> {dx_lo_c:.2f}")
        self.assertGreater(dz_lo_c, dz_mid + 1.5, f"low-Z compress not monotonic: {dz_mid:.2f} -> {dz_lo_c:.2f}")
        self.assertGreater(dx_lo_r, dx_lo_l + 2.5, f"right -Y should have stronger low-Z forward than left +Y: {dx_lo_r:.2f} vs {dx_lo_l:.2f}")
        self.assertGreater(dz_lo_r, dz_lo_l + 0.8, f"right -Y should have stronger low-Z compress than left +Y: {dz_lo_r:.2f} vs {dz_lo_l:.2f}")

        # 2b. Zero global sy_ratio stretch under full real_stress polar warp + sag + low-Z on --high-pitch grid (Z=40 & Z=5)
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {
                "seed": 2026,
                "empty_table": True,
                "realism_tier": "real_stress",
                "camera_pitch_deg": 30.3,
                "arm_xy_jitter_mm": 0.0,
                "arm_z_jitter_mm": 0.0,
                "arm_deadband_mm": 0.0,
                "post_pump_drop_first_move": False,
            },
        )
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}},
        )

        def _world_xy_mm(xyz):
            _, r = _http_post_json(
                self.base_url,
                "/api/shadow/step",
                {"cmd_type": "arm", "payload": {"x": xyz[0], "y": xyz[1], "z": xyz[2]}, "wait_settle": True},
            )
            p = model_builder.arm_cmd_to_local_m(r["sim_pose_xyz"], arm_scale=asc)
            return p[0] * 1000.0, p[1] * 1000.0

        for z_chk in (40.0, 5.0):
            x0, _ = _world_xy_mm([230.0, 0.0, z_chk])
            x1, _ = _world_xy_mm([295.0, 0.0, z_chk])
            _, ym = _world_xy_mm([250.0, -24.0, z_chk])
            _, yp = _world_xy_mm([250.0, 24.0, z_chk])
            sx_eff = (x1 - x0) / 65.0
            sy_eff = (yp - ym) / 48.0
            sy_ratio_eff = sy_eff / max(1e-6, sx_eff)
            self.assertGreaterEqual(sy_ratio_eff, 1.55, f"Z={z_chk} effective sy_ratio too low: {sy_ratio_eff:.4f}")
            self.assertLessEqual(sy_ratio_eff, 1.80, f"Z={z_chk} effective sy_ratio stretched past 1.80: {sy_ratio_eff:.4f}")

        # Verify cube_30 at (230, -51) in c55_trial20_replay (retest) is physically liftable at Z=-20 under full real_stress v2 warp
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {
                "preset": "c55_trial20_replay",
                "variant": "retest",
                "target_block": "blue",
                "seed": 2026,
                "arm_xy_jitter_mm": 0.0,
                "arm_z_jitter_mm": 0.0,
                "arm_deadband_mm": 0.0,
                "post_pump_drop_first_move": False,
            },
        )
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}},
        )
        sx_mm = float(asc["sx_mm_per_unit"])
        sy_mm = sx_mm * float(asc["sy_ratio"])
        cx_cmd, cy_cmd = 230.0, -51.0
        for _ in range(4):
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": cx_cmd, "y": cy_cmd, "z": 5.0}, "wait_settle": True})
            _, tr_c = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
            cx_cmd -= float(tr_c["cup_offset_world_mm"][0]) / sx_mm
            cy_cmd -= float(tr_c["cup_offset_world_mm"][1]) / sy_mm
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "pump", "payload": {"on": True}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": cx_cmd, "y": cy_cmd, "z": -20.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": cx_cmd, "y": cy_cmd, "z": 70.0}, "wait_settle": True})
        _, tr_retest = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
        self.assertEqual(tr_retest.get("block_name"), "blue_right")
        self.assertEqual(tr_retest.get("verdict"), "LIFTED_OK", f"cube_30 at (230,-51,-20) must be liftable: {tr_retest}")

        # 3. Off-center edge-graze slide on cube_30: real_stress >= 2.5 mm vs centered < 1.5 mm & standard < 1.5 mm
        def _press_slide_mm(tier, dy_mm):
            _http_post_json(
                self.base_url,
                "/api/scene/c55_random_pick",
                {
                    "seed": 2026,
                    "realism_tier": tier,
                    "camera_pitch_deg": 30.3,
                    "block_type": "cube_30",
                    "color": "blue",
                    "arm_xy_cmd": [270.0, 0.0],
                    "yaw_deg": 0.0,
                    "arm_polar_warp_mm": 0.0,
                    "arm_gravity_sag_mm": 0.0,
                    "arm_low_z_forward_mm": 0.0,
                    "arm_low_z_compress_mm": 0.0,
                    "arm_xy_jitter_mm": 0.0,
                    "arm_z_jitter_mm": 0.0,
                    "arm_deadband_mm": 0.0,
                    "post_pump_drop_first_move": False,
                },
            )
            _http_post_json(
                self.base_url,
                "/api/scene/config",
                {"noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0}},
            )
            _, t0 = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
            p0 = t0["block_center_world_m"][:2]
            y_cmd = dy_mm / sy_mm
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 270.0, "y": y_cmd, "z": 25.0}, "wait_settle": True})
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 270.0, "y": y_cmd, "z": -16.0}, "wait_settle": True})
            _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 270.0, "y": y_cmd, "z": 45.0}, "wait_settle": True})
            _, t1 = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
            p1 = t1["block_center_world_m"][:2]
            return math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * 1000.0

        disp_std_edge = _press_slide_mm("standard", 12.0)
        disp_str_center = _press_slide_mm("real_stress", 0.0)
        disp_str_edge = _press_slide_mm("real_stress", 12.0)
        self.assertLess(disp_std_edge, 1.5, f"standard friction should keep block steady, got {disp_std_edge:.2f}mm")
        self.assertLess(disp_str_center, 1.5, f"centered press on real_stress should not slide, got {disp_str_center:.2f}mm")
        self.assertGreaterEqual(disp_str_edge, 2.5, f"real_stress off-center press should slide >=2.5mm, got {disp_str_edge:.2f}mm")
        self.assertLessEqual(disp_str_edge, 16.0, f"real_stress off-center press slide unreasonably huge: {disp_str_edge:.2f}mm")

        # 4. c55_trial20_replay preset & target_block switching + zero overlap + no bowl
        self.assertIn("c55_trial20_replay", scene_presets.PRESETS)
        for var, exp_blue_xy in (("trial20", [228.0, -55.0]), ("retest", [230.0, -51.0])):
            for tb_key, tb_name in (("green", "green_left"), ("pink", "pink_center"), ("blue", "blue_right")):
                cfg_r, meta_r = scene_presets.build_c55_trial20_replay_config({"variant": var, "target_block": tb_key, "seed": 2026})
                self.assertEqual(cfg_r["targets"], [], "c55_trial20_replay must have no bowl")
                self.assertEqual(len(cfg_r["blocks"]), 3)
                self.assertEqual(cfg_r["blocks"][0]["name"], tb_name)
                self.assertEqual(meta_r["target_block_name"], tb_name)
                self.assertEqual(meta_r["layout"]["blue_right"]["arm_xy_cmd"], exp_blue_xy)
                self.assertEqual(meta_r["layout"]["green_left"]["arm_xy_cmd"], [228.0, 54.0])
                self.assertAlmostEqual(meta_r["layout"]["green_left"]["yaw_deg"], 44.0, places=3)
                # Verify pairwise physical non-overlap of the 3 blocks and comfortable green-pink separation
                blks = cfg_r["blocks"]
                by_nm = {b["name"]: b for b in blks}
                gp_mm = math.hypot(
                    by_nm["green_left"]["pos_m"][0] - by_nm["pink_center"]["pos_m"][0],
                    by_nm["green_left"]["pos_m"][1] - by_nm["pink_center"]["pos_m"][1],
                ) * 1000.0
                self.assertGreaterEqual(gp_mm, 47.0, f"green_left too close to pink_center: {gp_mm:.2f}mm")
                for i in range(3):
                    for j in range(i + 1, 3):
                        dx_mm = (blks[i]["pos_m"][0] - blks[j]["pos_m"][0]) * 1000.0
                        dy_mm = (blks[i]["pos_m"][1] - blks[j]["pos_m"][1]) * 1000.0
                        self.assertGreater(math.hypot(dx_mm, dy_mm), 47.0, f"trial20 overlap between {blks[i]['name']} and {blks[j]['name']}")
        # Verify HTTP target_block switching reflects in /api/eval/c55_pick_truth
        _http_post_json(self.base_url, "/api/scene/c55_random_pick", {"preset": "c55_trial20_replay", "target_block": "green", "variant": "trial20"})
        _, tr_g = _http_get_json(self.base_url, "/api/eval/c55_pick_truth")
        self.assertEqual(tr_g.get("block_name"), "green_left")
        self.assertFalse(tr_g.get("has_bowl"))

        # 5. c55_random_pick(edge_bias=True, edge_zone=...) all 6 zones + zero overlap + default no bowl
        zone_bounds = {
            "left": (242.0, 312.0, 42.0, 62.0),
            "right": (242.0, 312.0, -62.0, -42.0),
            "near_left": (232.0, 248.0, 40.0, 62.0),
            "near_right": (232.0, 248.0, -62.0, -40.0),
            "far_left": (300.0, 318.0, 40.0, 62.0),
            "far_right": (300.0, 318.0, -62.0, -40.0),
        }
        for ez, (xlo, xhi, ylo, yhi) in zone_bounds.items():
            cfg_e, meta_e = scene_presets.build_c55_random_pick_config(
                {"seed": 8080, "realism_tier": "real_stress", "block_type": "cube_30", "edge_bias": True, "edge_zone": ez, "distractor_count": 1}
            )
            self.assertEqual(cfg_e["targets"], [], f"edge_zone={ez} default include_bowl must be False")
            self.assertEqual(meta_e["resolved_edge_zone"], ez)
            ex, ey = meta_e["spawn_arm_xy_cmd"]
            self.assertGreaterEqual(ex, xlo - 1e-6, f"{ez}: x={ex} < {xlo}")
            self.assertLessEqual(ex, xhi + 1e-6, f"{ez}: x={ex} > {xhi}")
            self.assertGreaterEqual(ey, ylo - 1e-6, f"{ez}: y={ey} < {ylo}")
            self.assertLessEqual(ey, yhi + 1e-6, f"{ez}: y={ey} > {yhi}")
            self.assertLessEqual(math.hypot(ex, ey), 324.1, f"{ez}: R_xy > 324")
            self.assertEqual(len(cfg_e["blocks"]), 2)
            b0, b1 = cfg_e["blocks"][0]["pos_m"], cfg_e["blocks"][1]["pos_m"]
            self.assertGreaterEqual(math.hypot(b0[0] - b1[0], b0[1] - b1[1]) * 1000.0, 85.0 - 0.1)

    def test_20_c55_155mm_fixed_pivot_yellow50_green30_and_ik_closure(self):
        """Verify fixed 155mm/85.9mm camera pivot across 23-35 deg, c55_yellow50_green30 preset modes, and full-workspace IK closure."""
        # 1. Camera pivot stays strictly fixed at (85.9, 0.0, 155.0) mm across pitches 23..35 deg
        for pitch in (23.0, 27.5, 31.3, 35.0):
            cfg_p, _ = scene_presets.build_c55_random_pick_config({"seed": 2026, "empty_table": True, "camera_pitch_deg": pitch})
            off = cfg_p["camera_offset_mm"]
            self.assertAlmostEqual(model_builder.CAM_POS_LOCAL[0] * 1000.0 + float(off[0]), 85.9, places=1)
            self.assertAlmostEqual(model_builder.CAM_POS_LOCAL[1] * 1000.0 + float(off[1]), 0.0, places=1)
            self.assertAlmostEqual(model_builder.CAM_POS_LOCAL[2] * 1000.0 + float(off[2]), 155.0, places=1)
            xml_p = model_builder.build_mjcf(cfg_p)
            self.assertIn('name="cam_head" pos="0.08590 0.00000 0.15500"', xml_p)
            self.assertIn('name="robot_cam" pos="0.08590 0.00000 0.15500"', xml_p)
            self.assertIn('name="robot_cam_wide" pos="0.08590 0.00000 0.15500"', xml_p)

        # 2. Reusable c55_yellow50_green30 preset: default dist_mode="front_edge" (105mm->center 130mm) & green_align="front_flush", plus optional modes
        self.assertIn("c55_yellow50_green30", scene_presets.PRESETS)
        cfg_def, meta_def = scene_presets.build_c55_yellow50_green30_config()
        self.assertEqual(cfg_def["targets"], [])
        self.assertEqual(len(cfg_def["blocks"]), 2)
        self.assertAlmostEqual(cfg_def["camera_pitch_deg"], 31.3, places=2)
        self.assertEqual(meta_def["dist_mode"], "front_edge")
        self.assertEqual(meta_def["green_align"], "front_flush")
        self.assertAlmostEqual(meta_def["yellow_front_edge_dist_from_cam_mm"], 105.0, places=1)
        self.assertAlmostEqual(meta_def["yellow_center_dist_from_cam_mm"], 130.0, places=1)
        y_x_mm = cfg_def["blocks"][0]["pos_m"][0] * 1000.0
        g_x_mm = cfg_def["blocks"][1]["pos_m"][0] * 1000.0
        self.assertAlmostEqual(y_x_mm, 215.9, places=1)
        self.assertAlmostEqual(g_x_mm, 205.9, places=1)
        # Yellow front face (y_x - 25) and green front face (g_x - 15) must be strictly coplanar
        self.assertAlmostEqual(y_x_mm - 25.0, g_x_mm - 15.0, places=3)
        # True physical PLA colors (no fake pink)
        self.assertEqual(cfg_def["blocks"][0]["color"], "#d6b037")
        self.assertEqual(cfg_def["blocks"][1]["color"], "#009e77")

        cfg_ct, meta_ct = scene_presets.build_c55_yellow50_green30_config(
            {"dist_mode": "center", "green_align": "center", "yellow_dist_mm": 105.0}
        )
        self.assertEqual(cfg_ct["targets"], [])
        self.assertAlmostEqual(meta_ct["yellow_center_dist_from_cam_mm"], 105.0, places=1)
        self.assertAlmostEqual(meta_ct["yellow_front_edge_dist_from_cam_mm"], 80.0, places=1)
        self.assertAlmostEqual(cfg_ct["blocks"][0]["pos_m"][0] * 1000.0, 190.9, places=1)
        self.assertAlmostEqual(cfg_ct["blocks"][1]["pos_m"][0] * 1000.0, 190.9, places=1)

        # 2b. Verify true 4-color pool (no fake pink) + trial20_replay true red albedo with "red"/"pink" aliases + 3rd-person vs 1st-person ISP color isolation
        expected_4 = {"#d31e26", "#009e77", "#007ee1", "#d6b037"}
        self.assertEqual(set(scene_presets.C55_COLOR_NAMES.values()), expected_4)
        for bspec in scene_presets.C55_BLOCK_POOL.values():
            self.assertEqual(set(bspec["colors"]), expected_4)
        cfg_t20_red, meta_t20_red = scene_presets.build_c55_trial20_replay_config({"target_block": "red"})
        cfg_t20_pink, meta_t20_pink = scene_presets.build_c55_trial20_replay_config({"target_block": "pink"})
        self.assertEqual(meta_t20_red["target_block_name"], "pink_center")
        self.assertEqual(meta_t20_pink["target_block_name"], "pink_center")
        self.assertEqual(cfg_t20_red["blocks"][0]["color"], "#d31e26")

        # 1st-person CCM + black_lift_rgb shifts true red (#d31e26) toward rose-pink in FPV while 3rd-person stays untouched true red
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {
                "seed": 77,
                "camera_pitch_deg": 31.3,
                "lighting": "c55_warm_wood_night",
                "arm_shadow_mode": "realistic",
                "block_type": "cube_30",
                "color": "red",
                "arm_xy_cmd": [255.0, 0.0],
                "yaw_deg": 0.0,
                "post_pump_drop_first_move": False,
            },
        )
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 160.0, "y": 0.0, "z": 135.0}, "wait_settle": True})
        _http_post_json(self.base_url, "/api/camera/orbit", {"d_azimuth": 0.0, "interactive": False})
        fp_with_ccm = np.asarray(PILImage.open(io.BytesIO(urllib.request.urlopen(f"{self.base_url}/api/frame.png", timeout=10.0).read())).convert("RGB"), dtype=np.float32)
        tp_with_ccm = np.asarray(PILImage.open(io.BytesIO(urllib.request.urlopen(f"{self.base_url}/api/view/third.png", timeout=10.0).read())).convert("RGB"), dtype=np.float32)
        _http_post_json(self.base_url, "/api/scene/config", {"noise": {"usb_cam_ccm": None, "usb_cam_black_lift_rgb": None}})
        _http_post_json(self.base_url, "/api/camera/orbit", {"d_azimuth": 0.0, "interactive": False})
        fp_no_ccm = np.asarray(PILImage.open(io.BytesIO(urllib.request.urlopen(f"{self.base_url}/api/frame.png", timeout=10.0).read())).convert("RGB"), dtype=np.float32)
        tp_no_ccm = np.asarray(PILImage.open(io.BytesIO(urllib.request.urlopen(f"{self.base_url}/api/view/third.png", timeout=10.0).read())).convert("RGB"), dtype=np.float32)
        # FPV red-block region shifts strongly toward rose-pink (higher B & G channels) under c55 CCM
        red_roi_ccm = fp_with_ccm[280:400, 260:420]
        red_roi_raw = fp_no_ccm[280:400, 260:420]
        rm = (red_roi_raw[:, :, 0] > 180) & (red_roi_raw[:, :, 1] < 80)
        self.assertGreater(int(rm.sum()), 200)
        self.assertGreater(float(red_roi_ccm[rm, 2].mean() - red_roi_raw[rm, 2].mean()), 45.0, "c55 CCM did not shift FPV red toward rose-pink")
        # 3rd-person view must be completely unaffected by FPV-only usb_cam_ccm / usb_cam_black_lift_rgb
        self.assertLess(float(np.abs(tp_with_ccm - tp_no_ccm).mean()), 0.5, "3rd-person view must remain invariant to FPV USB CCM")

        # 3. Full-workspace official XACRO IK closure (zero clamped poses & zero linkage gap across X=[210,325], Y=[-70,70], Z=[-20,140])
        asc = scene_presets.C55_ARM_SCALE_TRIAL15
        d_max_lim = model_builder.ARM_L1 + model_builder.ARM_L2 - 0.002
        d_min_lim = abs(model_builder.ARM_L1 - model_builder.ARM_L2) + 0.002
        for x in range(210, 326, 15):
            for y in range(-70, 71, 20):
                if math.hypot(x, y) > 335:
                    continue
                for z in range(-20, 141, 20):
                    pm = model_builder.arm_cmd_to_local_m([x, y, z], arm_scale=asc)
                    _, r_w, z_rel = model_builder.arm_local_m_to_turret_rz(pm)
                    dr = (r_w + model_builder.C55_WRIST_REAR_DX) - model_builder.ARM_SHOULDER_DX
                    dz_w = (z_rel + model_builder.C55_WRIST_REAR_DZ) - model_builder.ARM_SHOULDER_DZ
                    d = math.hypot(dr, dz_w)
                    self.assertGreaterEqual(d, d_min_lim, f"IK near singularity at {(x,y,z)}: d={d:.4f}")
                    self.assertLessEqual(d, d_max_lim, f"IK overextended at {(x,y,z)}: d={d:.4f}")
                    kp = model_builder.compute_c55_linkage_keypoints(r_w, z_rel)
                    gap_mm = math.hypot(kp["W_rear"][0] - kp["W_rear_ee"][0], kp["W_rear"][1] - kp["W_rear_ee"][1]) * 1000.0
                    self.assertLess(gap_mm, 1e-3, f"4-bar gap at {(x,y,z)}: {gap_mm:.4f}mm")

    def test_21_c55_bellows_cup_realtime_pacing_and_arm_slew_speed(self):
        """Verify 2-bellows cup/spring/nut remodel, arm_slew_speed_mps config, and ~1.0x wall-clock pacing under dual-view rendering."""
        # 1. c55_real_acrylic MJCF has 6-turn chrome spring, thickened 3.2mm chrome rod, warm-silver nut, and opaque 2-bellows cup; legacy untouched
        cfg_c55, _ = scene_presets.build_c55_random_pick_config({"seed": 2026, "empty_table": True})
        xml_c55 = model_builder.build_mjcf(cfg_c55)
        self.assertIn('name="spring_ring_5"', xml_c55)
        self.assertIn('name="spring_core" type="cylinder"', xml_c55)
        self.assertIn('size="0.00320 ', xml_c55)
        self.assertIn('name="mat_c55_nut_metal" rgba="0.5200 0.5050 0.4750 1.0"', xml_c55)
        self.assertIn('name="mat_c55_cup" rgba="0.9850 0.9620 0.9200 1.0" emission="0.0"', xml_c55)

        cfg_leg = scene_presets.get_preset("bench_l1_arm_pick", seed=2026)
        self.assertNotIn("arm_slew_speed_mps", cfg_leg["car"])
        xml_leg = model_builder.build_mjcf(cfg_leg)
        self.assertIn('size="0.00240 0.00900"', xml_leg)
        self.assertNotIn("mesh_c55_bell_cup", xml_leg)

        # 2. car.arm_slew_speed_mps normalization + runtime lift timing comparison
        cfg_slow = scene_presets.normalize_scene_config({"car": {"arm_slew_speed_mps": 0.02}}, base=cfg_c55)
        self.assertAlmostEqual(cfg_slow["car"]["arm_slew_speed_mps"], 0.05, places=3)
        cfg_fast = scene_presets.normalize_scene_config({"car": {"arm_slew_speed_mps": 2.5}}, base=cfg_c55)
        self.assertAlmostEqual(cfg_fast["car"]["arm_slew_speed_mps"], 1.0, places=3)

        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {"seed": 2026, "empty_table": True, "realism_tier": "standard", "post_pump_drop_first_move": False},
        )
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 270.0, "y": 0.0, "z": -15.0}, "wait_settle": True})
        _, st0 = _http_get_json(self.base_url, "/api/state")
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 270.0, "y": 0.0, "z": 65.0}, "wait_settle": True})
        _, st1 = _http_get_json(self.base_url, "/api/state")
        dt_default_sim = float(st1["sim_time_s"]) - float(st0["sim_time_s"])
        self.assertLess(dt_default_sim, 1.15, f"Default 260mm/s lift took too long: {dt_default_sim:.3f}s")

        _http_post_json(self.base_url, "/api/scene/config", {"car": {"arm_slew_speed_mps": 0.10}})
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 270.0, "y": 0.0, "z": -15.0}, "wait_settle": True})
        _, st2 = _http_get_json(self.base_url, "/api/state")
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 270.0, "y": 0.0, "z": 65.0}, "wait_settle": True})
        _, st3 = _http_get_json(self.base_url, "/api/state")
        dt_slow_sim = float(st3["sim_time_s"]) - float(st2["sim_time_s"])
        self.assertGreater(dt_slow_sim, dt_default_sim + 0.35, f"arm_slew_speed_mps=0.10 ({dt_slow_sim:.3f}s) not slower than default ({dt_default_sim:.3f}s)")

        # 3. Non-headless dual-view 10 FPS wall-clock pacing tracks ~1.0x real-time (not 0.27x slow-mo)
        import sim_engine as _se
        eng_rt = _se.SimEngine(config=cfg_c55, headless=False)
        eng_rt.start()
        try:
            time.sleep(0.25)
            w0 = time.monotonic()
            s0 = float(eng_rt.get_state()["sim_time_s"])
            for _ in range(20):
                _ = eng_rt.get_view_jpg("first")
                _ = eng_rt.get_view_jpg("third")
                time.sleep(0.10)
            w1 = time.monotonic()
            s1 = float(eng_rt.get_state()["sim_time_s"])
            ratio = (s1 - s0) / max(1e-6, w1 - w0)
            self.assertGreaterEqual(ratio, 0.80, f"Dual-view real-time ratio too slow: {ratio:.3f}x")
            self.assertLessEqual(ratio, 1.15, f"Dual-view real-time ratio too fast: {ratio:.3f}x")
        finally:
            eng_rt.stop()

    def test_22_shadow_twin_tier_y_offset_and_seal_coverage_z_gate(self):
        """Verify shadow_twin zero-secondary-noise tier, arm_scale.y_offset_m, and cup_seal_coverage vertical Z gate."""
        # 1. shadow_twin zeros all secondary synthetic arm noise & post_pump_drop_first_move while keeping strict seal & c55 visuals
        cfg_sh, meta_sh = scene_presets.build_c55_random_pick_config({
            "seed": 2026,
            "empty_table": True,
            "realism_tier": "shadow_twin",
            "arm_scale": {"y_offset_m": 0.0125, "x_base_m": 0.252},
        })
        self.assertEqual(meta_sh["realism_tier"], "shadow_twin")
        self.assertEqual(cfg_sh["car"]["end_effector_style"], "c55_real_acrylic")
        self.assertFalse(cfg_sh["firmware"]["post_pump_drop_first_move"])
        self.assertTrue(cfg_sh["noise"]["strict_suction_seal"])
        self.assertAlmostEqual(cfg_sh["noise"]["suction_min_coverage"], 0.92, places=3)
        self.assertAlmostEqual(cfg_sh["noise"]["overpress_reject_mm"], 25.0, places=2)
        for k_zero in (
            "arm_polar_warp_mm", "arm_gravity_sag_mm", "arm_low_z_forward_mm", "arm_low_z_compress_mm",
            "arm_xy_jitter_mm", "arm_z_jitter_mm", "arm_y_backlash_mm", "arm_z_backlash_mm",
            "arm_z_drift_deg", "arm_zero_drift_mm", "arm_deadband_mm", "arm_noise_mm",
        ):
            self.assertEqual(float(cfg_sh["noise"][k_zero]), 0.0, f"shadow_twin must zero {k_zero}")
        self.assertAlmostEqual(cfg_sh["car"]["arm_scale"]["y_offset_m"], 0.0125, places=5)
        self.assertAlmostEqual(cfg_sh["car"]["arm_scale"]["x_base_m"], 0.252, places=5)

        # 2. arm_scale.y_offset_m exact forward/inverse roundtrip (default 0.0 leaves existing presets unchanged)
        asc = cfg_sh["car"]["arm_scale"]
        p_loc = model_builder.arm_cmd_to_local_m([260.0, 20.0, 10.0], arm_scale=asc)
        p_loc_0 = model_builder.arm_cmd_to_local_m([260.0, 20.0, 10.0], arm_scale={**asc, "y_offset_m": 0.0})
        self.assertAlmostEqual(p_loc[1] - p_loc_0[1], 0.0125, places=5)
        cmd_rt = model_builder.local_m_to_arm_cmd(p_loc, arm_scale=asc)
        self.assertAlmostEqual(cmd_rt[0], 260.0, places=1)
        self.assertAlmostEqual(cmd_rt[1], 20.0, places=1)
        self.assertAlmostEqual(cmd_rt[2], 10.0, places=1)

        # 3. real_stress and standard defaults strictly unchanged
        cfg_st, _ = scene_presets.build_c55_random_pick_config({"seed": 2026, "empty_table": True, "realism_tier": "real_stress"})
        self.assertGreater(cfg_st["noise"]["arm_polar_warp_mm"], 0.0)
        self.assertTrue(cfg_st["firmware"]["post_pump_drop_first_move"])

        # 4. cup_seal_coverage vertical Z gate: 0.0 when hovering unattached at Z=80, >0.92 at touchdown & when attached at Z=80
        _http_post_json(
            self.base_url,
            "/api/scene/c55_random_pick",
            {
                "seed": 404,
                "realism_tier": "shadow_twin",
                "block_type": "cube_40",
                "color": "yellow",
                "arm_xy_cmd": [270.0, 0.0],
                "yaw_deg": 0.0,
            },
        )
        # Unattached high hover directly above yellow block -> cup_seal_coverage MUST be strictly 0.0
        _, r_hi = _http_post_json(
            self.base_url,
            "/api/shadow/step",
            {"cmd_type": "arm", "payload": {"x": 270.0, "y": 0.0, "z": 80.0}, "wait_settle": True},
        )
        self.assertIsNone(r_hi.get("attached_block"))
        self.assertEqual(float(r_hi.get("cup_seal_coverage", -1.0)), 0.0, f"High hover Z=80 must report 0.0 seal, got {r_hi}")

        # Touchdown & attach -> seal >= 0.92 both at touchdown and while lifted attached at Z=80
        _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "pump", "payload": {"on": True}, "wait_settle": True})
        _, r_td = _http_post_json(
            self.base_url,
            "/api/shadow/step",
            {"cmd_type": "arm", "payload": {"x": 270.0, "y": 0.0, "z": -6.0}, "wait_settle": True},
        )
        self.assertGreaterEqual(float(r_td.get("cup_seal_coverage", 0.0)), 0.92)
        self.assertIsNotNone(r_td.get("attached_block"))
        _, r_lift = _http_post_json(
            self.base_url,
            "/api/shadow/step",
            {"cmd_type": "arm", "payload": {"x": 270.0, "y": 0.0, "z": 80.0}, "wait_settle": True},
        )
        self.assertIsNotNone(r_lift.get("attached_block"))
        self.assertGreaterEqual(float(r_lift.get("cup_seal_coverage", 0.0)), 0.92)


if __name__ == "__main__":
    unittest.main(verbosity=2)
