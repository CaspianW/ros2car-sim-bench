"""Benchmark platform verification suite for ros2car_sim (sim-time, memory, anti-cheat, L1-L5, physics)."""
import ctypes
import json
import math
import os
from pathlib import Path
import sys
import time
import unittest
import urllib.request

SIM_DIR = Path(__file__).resolve().parents[1]
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import sim_server  # noqa: E402
from scene_presets import BENCHMARK_TASKS  # noqa: E402


def _http_get_json(base_url, path, timeout=10.0):
    with urllib.request.urlopen(f"{base_url}{path}", timeout=timeout) as resp:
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


def _get_rss_mb():
    """Cross-platform current process RSS in MB (no external psutil dependency)."""
    if sys.platform == "win32":
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(pmc)
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return pmc.WorkingSetSize / (1024.0 * 1024.0)

    if sys.platform.startswith("linux") and os.path.isfile("/proc/self/status"):
        with open("/proc/self/status", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("VmRSS:"):
                    return float(ln.split()[1]) / 1024.0
    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / (1024.0 * 1024.0) if sys.platform == "darwin" else usage / 1024.0


class BenchmarkPlatformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd, cls.engine = sim_server.start_server(
            host="127.0.0.1",
            port=0,
            preset="bench_l1_arm_pick",
            seed=42,
            headless=False,
        )
        cls.base_url = f"http://127.0.0.1:{cls.httpd.server_port}"
        dl = time.monotonic() + 15.0
        while time.monotonic() < dl:
            try:
                st, d = _http_get_json(cls.base_url, "/api/health", timeout=2.0)
                if st == 200 and d.get("ok"):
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

    def _wait_sim_time(self, delta_sim_s, timeout=15.0):
        _, st0 = _http_get_json(self.base_url, "/api/state")
        target = float(st0["sim_time_s"]) + float(delta_sim_s)
        dl = time.monotonic() + timeout
        while time.monotonic() < dl:
            _, st = _http_get_json(self.base_url, "/api/state")
            if float(st["sim_time_s"]) >= target:
                return st
            time.sleep(0.03)
        raise TimeoutError(f"sim_time_s did not advance by {delta_sim_s}s within {timeout}s")

    def test_01_sim_time_cmd_vel_accuracy(self):
        """cmd_vel integrates strictly in MuJoCo sim time: zero-noise linear & angular error < 10%."""
        _http_post_json(self.base_url, "/api/eval/reset", {"task": "empty_calibration", "seed": 100})
        _, st0 = _http_get_json(self.base_url, "/api/state")
        x0 = float(st0["odom"]["x"])

        # Linear: vx=0.25, ttl_s=0.5 -> theoretical dx = 0.125 m
        _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.25, "wz": 0.0, "ttl_s": 0.5})
        st1 = self._wait_sim_time(0.75)
        dx = float(st1["odom"]["x"]) - x0
        lin_err = abs(dx - 0.125) / 0.125
        self.assertLess(lin_err, 0.10, f"linear sim-time displacement error too large: dx={dx:.5f}m (expected 0.125m)")

        # Angular: wz=1.0, ttl_s=0.5 -> theoretical dyaw = 0.500 rad
        yaw0 = float(st1["odom"]["yaw"])
        _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.0, "wz": 1.0, "ttl_s": 0.5})
        st2 = self._wait_sim_time(0.75)
        dyaw = float(st2["odom"]["yaw"]) - yaw0
        ang_err = abs(dyaw - 0.500) / 0.500
        self.assertLess(ang_err, 0.10, f"angular sim-time rotation error too large: dyaw={dyaw:.5f}rad (expected 0.500rad)")

    def test_02_preset_switch_no_memory_leak(self):
        """20 consecutive preset switches must not linearly leak OpenGL memory (RSS delta < 40 MB)."""
        cycle = [
            "default_red",
            "red3_gray2",
            "bench_l3_color_place",
            "real_20261129_ryg_sort",
            "bench_l5_stack_blocks",
        ]
        # Warm up once
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": cycle[0], "seed": 1})
        rss_before = _get_rss_mb()

        for i in range(20):
            preset = cycle[i % len(cycle)]
            st, body = _http_post_json(self.base_url, "/api/scene/preset", {"preset": preset, "seed": 10 + i})
            self.assertEqual(st, 200)
            self.assertTrue(body.get("ok"))

        rss_after = _get_rss_mb()
        delta_mb = rss_after - rss_before
        self.assertLess(
            delta_mb,
            40.0,
            f"RSS grew by {delta_mb:.1f} MB over 20 preset switches ({rss_before:.1f} -> {rss_after:.1f} MB)",
        )

    def test_03_reproducible_seed_reset_and_anti_pollution(self):
        """Same task + seed twice via /api/eval/reset yields identical initial state even after scene mutations."""
        _, r1 = _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l3_color_place", "seed": 777})
        ev1 = r1["eval"]
        self.assertEqual(ev1["seed"], 777)
        self.assertEqual(ev1["action_count"], 0)
        self.assertEqual(ev1["collision_count"], 0)
        self.assertEqual(ev1["oob_count"], 0)

        # Pollute scene via config edit, car drive, and arm move
        _http_post_json(self.base_url, "/api/scene/config", {"blocks": []})
        _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.2, "wz": 0.4, "ttl_s": 0.3})
        _http_post_json(self.base_url, "/api/arm_position", {"x": 220.0, "y": 15.0, "z": 50.0, "wait": True})

        # Verify /api/scene/reset restores clean preset (anti-pollution!)
        _, r_clean = _http_post_json(self.base_url, "/api/scene/reset", {"seed": 777})
        self.assertEqual(len(r_clean["scene_config"]["blocks"]), 3)

        # Second /api/eval/reset with identical task + seed must match ev1 item-for-item
        _, r2 = _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l3_color_place", "seed": 777})
        ev2 = r2["eval"]
        self.assertEqual(ev1["blocks"], ev2["blocks"])
        self.assertEqual(ev1["targets"], ev2["targets"])
        self.assertEqual(ev1["odom"], ev2["odom"])
        self.assertEqual(ev2["action_count"], 0)
        self.assertEqual(ev2["collision_count"], 0)
        self.assertEqual(ev2["oob_count"], 0)

    def test_04_agent_observation_anti_cheat(self):
        """GET /api/agent/observation never leaks block coords/odom/attached_block; vacuum_sealed opt-in."""
        _http_post_json(
            self.base_url,
            "/api/eval/reset",
            {"task": "bench_l1_arm_pick", "seed": 42, "expose_vacuum_sensor": False},
        )
        st, obs = _http_get_json(self.base_url, "/api/agent/observation")
        self.assertEqual(st, 200)
        expected_keys = {
            "arm_actual_xyz",
            "pump_on",
            "ultrasonic_m",
            "sim_time_s",
            "action_count",
            "stalled",
            "stall_reason",
        }
        self.assertEqual(set(obs.keys()), expected_keys)
        for forbidden in ("blocks", "odom", "attached_block", "targets", "vacuum_sealed", "cup_seal_coverage"):
            self.assertNotIn(forbidden, obs)

        # Enable expose_vacuum_sensor -> vacuum_sealed boolean appears, still no block/odom leaks
        _http_post_json(
            self.base_url,
            "/api/eval/reset",
            {"task": "bench_l1_arm_pick", "seed": 42, "expose_vacuum_sensor": True},
        )
        _, obs_vac = _http_get_json(self.base_url, "/api/agent/observation")
        self.assertIn("vacuum_sealed", obs_vac)
        self.assertIsInstance(obs_vac["vacuum_sealed"], bool)
        self.assertNotIn("blocks", obs_vac)
        self.assertNotIn("odom", obs_vac)
        self.assertNotIn("attached_block", obs_vac)

        # Restore default expose_vacuum_sensor=False
        _http_post_json(
            self.base_url,
            "/api/eval/reset",
            {"task": "bench_l1_arm_pick", "seed": 42, "expose_vacuum_sensor": False},
        )

    def test_05_l1_to_l5_presets_and_eval_scoring(self):
        """All L1-L5 tasks load cleanly and /api/eval/status scores milestones & strict success accurately."""
        for task in BENCHMARK_TASKS:
            with self.subTest(task=task):
                st, body = _http_post_json(self.base_url, "/api/eval/reset", {"task": task, "seed": 123})
                self.assertEqual(st, 200)
                ev = body["eval"]
                self.assertEqual(ev["task"], task)
                self.assertFalse(ev["success"])
                self.assertGreaterEqual(len(ev["blocks"]), 1)
                if task == "bench_l3_color_place":
                    self.assertEqual(len(ev["targets"]), 1)
                    self.assertEqual(ev["targets"][0]["kind"], "bowl")

        # Execute full L1 pick & hold >= 0.5s -> stage_score 100 & success=True
        _, r_l1 = _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l1_arm_pick", "seed": 42})
        blk = r_l1["eval"]["blocks"][0]
        bx, by = blk["pos_m"][0], blk["pos_m"][1]
        H_mm = blk["size_mm"][2]
        x_cmd = 250.0 + (bx - 0.185) / 0.0010
        y_cmd = by / 0.00055
        z_touch = 4.0 + (H_mm / 1.6) - 1.0  # slight press onto block top

        _http_post_json(self.base_url, "/api/arm_position", {"x": x_cmd, "y": y_cmd, "z": z_touch + 15.0, "wait": True})
        _http_post_json(self.base_url, "/api/arm_position", {"x": x_cmd, "y": y_cmd, "z": z_touch, "wait": True})
        _, ev_touch = _http_get_json(self.base_url, "/api/eval/status")
        self.assertGreaterEqual(ev_touch["stage_score"], 50)

        _http_post_json(self.base_url, "/api/pump", {"on": True})
        _http_post_json(self.base_url, "/api/arm_position", {"x": x_cmd, "y": y_cmd, "z": 95.0, "wait": True})
        self._wait_sim_time(0.65)
        _, ev_done = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_done["success"], f"expected L1 success, got {ev_done}")
        self.assertEqual(ev_done["stage_score"], 100)
        self.assertGreaterEqual(ev_done["stage_detail"]["hold_time_s"], 0.5)

        # Verify L5 stacking judge detects stable stacked state
        _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l5_stack_blocks", "seed": 99})
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {
                "blocks": [
                    {"name": "yellow_block", "size_mm": [56.0, 56.0, 54.0], "pos_m": [0.38, 0.0], "yaw_deg": 0.0, "color": "#ebd448"},
                    {"name": "red_block", "size_mm": [48.0, 48.0, 48.0], "stack_on": "yellow_block", "yaw_deg": 0.0, "color": "#e23c42"},
                ]
            },
        )
        self._wait_sim_time(0.70)
        _, ev_l5 = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_l5["success"], f"expected L5 stacked success, got {ev_l5}")
        self.assertEqual(ev_l5["stage_score"], 100)

        # Verify L3 bowl placement judge detects red inside green_bowl
        _, r_l3 = _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l3_color_place", "seed": 55})
        bowl_pos = r_l3["eval"]["targets"][0]["pos_m"]
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {
                "blocks": [
                    {"name": "red_block", "size_mm": [50.0, 50.0, 50.0], "pos_m": bowl_pos, "z_m": 0.004, "yaw_deg": 0.0, "color": "#e23c42"},
                    {"name": "yellow_block", "size_mm": [50.0, 50.0, 50.0], "pos_m": [0.44, 0.02], "yaw_deg": 0.0, "color": "#ebd448"},
                    {"name": "blue_block", "size_mm": [50.0, 50.0, 50.0], "pos_m": [0.46, 0.14], "yaw_deg": 0.0, "color": "#3474d6"},
                ]
            },
        )
        self._wait_sim_time(0.50)
        _, ev_l3 = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_l3["success"], f"expected L3 bowl placement success, got {ev_l3}")
        self.assertEqual(ev_l3["stage_score"], 100)

    def test_06_physics_hardening_air_gap_stall_and_wall_us(self):
        """Reject +3.5mm mid-air suction, report contact_stall on chassis jam, and read ~0.02m ultrasonic at wall."""
        # A. Mid-air +3.5mm hover MUST NOT attach
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {
                "preset": "custom",
                "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0]},
                "blocks": [
                    {"name": "air_test", "size_mm": [56.0, 56.0, 40.0], "pos_m": [0.185, 0.0], "yaw_deg": 0.0, "color": "#e23c42"}
                ],
                "noise": {"arm_noise_mm": 0.0, "arm_deadband_mm": 0.0, "arm_z_backlash_mm": 0.0,
                          "arm_z_drift_deg": 0.0, "strict_suction_seal": True, "suction_min_coverage": 0.92},
            },
        )
        # Block top = 40.0 mm -> Z for 43.5 mm (+3.5 mm air gap) is 4 + 43.5/1.6 = 31.19
        _http_post_json(self.base_url, "/api/arm_position", {"x": 250.0, "y": 0.0, "z": 31.2, "wait": True})
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        self._wait_sim_time(0.15)
        _, st_air = _http_get_json(self.base_url, "/api/state")
        self.assertIsNone(st_air["attached_block"], f"mid-air +3.5mm hover must NOT seal: {st_air['arm_actual_xyz']}")
        _http_post_json(self.base_url, "/api/pump", {"on": False})

        # Flush contact (Z=28.5 -> 39.2mm touching 40mm top) MUST attach
        _http_post_json(self.base_url, "/api/arm_position", {"x": 250.0, "y": 0.0, "z": 28.5, "wait": True})
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        self._wait_sim_time(0.15)
        _, st_seal = _http_get_json(self.base_url, "/api/state")
        self.assertEqual(st_seal["attached_block"], "air_test")
        _http_post_json(self.base_url, "/api/pump", {"on": False})

        # B. Extreme low-inner command into chassis MUST NOT lie arrived=True
        _http_post_json(self.base_url, "/api/eval/reset", {"task": "empty_calibration", "seed": 1})
        _, res_jam = _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 100.0, "y": -40.0, "z": 0.0, "wait": True, "timeout_s": 6.0},
        )
        self.assertFalse(res_jam.get("arrived"), f"chassis jam must NOT report arrived=True: {res_jam}")
        self.assertTrue(res_jam.get("stalled"), f"chassis jam must report stalled=True: {res_jam}")
        self.assertEqual(res_jam.get("stall_reason"), "contact_stall")

        # C. Pressed against rear_wall -> ultrasonic must read ~0.02 m (not 0.052 m)
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {
                "wall": {"color": "#ededeb", "x_m": 0.80},
                "car": {"x": 0.68, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0]},
                "blocks": [],
            },
        )
        # Wall front face = 0.80 - 0.03 = 0.77 m; car front bumper = 0.68 + 0.087 = 0.767 m (3 mm gap -> clamped 0.02 m)
        _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.15, "wz": 0.0, "ttl_s": 0.35})
        st_wall = self._wait_sim_time(0.45)
        us_m = float(st_wall["ultrasonic_m"])
        self.assertLessEqual(us_m, 0.028, f"wall-flush ultrasonic should read ~0.02m, got {us_m}m")
        self.assertGreaterEqual(us_m, 0.019)


if __name__ == "__main__":
    unittest.main()
