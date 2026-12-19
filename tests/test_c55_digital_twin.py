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
            self.assertEqual(float(cfg["car"]["arm_scale"]["z_table_cmd"]), -22.0)
            self.assertTrue(bool((cfg.get("firmware") or {}).get("enabled")))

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
            self.assertGreater(cup_uv[1], nut_uv[1] + 20.0, f"cup mouth must project below nut bottom: cup={cup_uv} nut={nut_uv}")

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
            _, _, _, _, sz_m, z_tab, _, _ = model_builder.resolve_arm_scale(asc)
            z_press = max(-19.5, z_tab + (h_mm / 1000.0) / sz_m - 6.0)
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
            _, press_s = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": x_cmd, "y": 0.0, "z": z_press}, "wait_settle": True})
            _, lift_s = _http_post_json(self.base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": x_cmd, "y": 0.0, "z": 85.0}, "wait_settle": True})
            return press_s, lift_s

        p_sweet, l_sweet = _attempt_pick(280.0, h_mm=35.0, size_xy_mm=36.0)
        self.assertFalse(p_sweet["near_deadzone_active"])
        self.assertEqual(l_sweet["attached_block"], "ab_blk")

        p_near, l_near = _attempt_pick(212.0, h_mm=25.0, size_xy_mm=30.0)
        self.assertTrue(p_near["near_deadzone_active"])
        self.assertIsNone(l_near["attached_block"])

    def test_05_post_pump_uart_drop_and_double_send(self):
        """With post_pump_drop_first_move=True, 1st move after pump toggle drops, 2nd identical move succeeds."""
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "c55_twin_31deg", "seed": 2026})
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {
                "firmware": {"enabled": True, "post_pump_drop_first_move": True},
                "noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0},
            },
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
