"""Comprehensive v2 benchmark platform verification suite for ros2car_sim."""
import ctypes
from html.parser import HTMLParser
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

import numpy as np
from PIL import Image as PILImage

SIM_DIR = Path(__file__).resolve().parents[1]
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

import sim_server  # noqa: E402
from scene_presets import BENCHMARK_TASKS  # noqa: E402


def _http_get_raw(base_url, path, timeout=10.0):
    with urllib.request.urlopen(f"{base_url}{path}", timeout=timeout) as resp:
        return resp.status, dict(resp.headers.items()), resp.read()


def _http_get_json(base_url, path, timeout=10.0):
    try:
        with urllib.request.urlopen(f"{base_url}{path}", timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        return err.code, json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}


def _http_post_json(base_url, path, payload, timeout=15.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        return err.code, json.loads(raw) if raw.strip().startswith("{") else {"raw": raw}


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


class _TagBalanceParser(HTMLParser):
    VOID_TAGS = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }

    def __init__(self):
        super().__init__()
        self.stack = []
        self.errors = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t not in self.VOID_TAGS:
            self.stack.append(t)

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in self.VOID_TAGS:
            return
        if not self.stack or self.stack[-1] != t:
            self.errors.append(f"mismatched </{t}> (stack={self.stack[-4:]})")
        else:
            self.stack.pop()


class BenchmarkPlatformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd, cls.engine = sim_server.start_server(
            host="127.0.0.1",
            port=0,
            preset="bench_l1_arm_pick",
            seed=42,
            headless=False,
            record_dir=None,
        )
        cls.base_url = f"http://127.0.0.1:{cls.httpd.server_port}"
        dl = time.monotonic() + 20.0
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

        _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.25, "wz": 0.0, "ttl_s": 0.5})
        st1 = self._wait_sim_time(0.75)
        dx = float(st1["odom"]["x"]) - x0
        lin_err = abs(dx - 0.125) / 0.125
        self.assertLess(lin_err, 0.10, f"linear sim-time displacement error too large: dx={dx:.5f}m")

        yaw0 = float(st1["odom"]["yaw"])
        _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.0, "wz": 1.0, "ttl_s": 0.5})
        st2 = self._wait_sim_time(0.75)
        dyaw = float(st2["odom"]["yaw"]) - yaw0
        ang_err = abs(dyaw - 0.500) / 0.500
        self.assertLess(ang_err, 0.10, f"angular sim-time rotation error too large: dyaw={dyaw:.5f}rad")

    def test_02_preset_switch_no_memory_leak_with_stl(self):
        """20 consecutive preset switches WITH official CAD STL meshes must keep RSS delta < 40 MB."""
        cycle = [
            "default_red",
            "red3_gray2",
            "bench_l3_color_place",
            "bench_l6_dual_sort",
            "bench_l5_stack_blocks",
        ]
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
            f"RSS grew by {delta_mb:.1f} MB over 20 STL preset switches ({rss_before:.1f} -> {rss_after:.1f} MB)",
        )

    def test_03_reproducible_seed_reset_and_anti_pollution(self):
        """Same task + seed twice via /api/eval/reset yields identical initial state even after scene mutations."""
        _, r1 = _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l6_dual_sort", "seed": 777})
        ev1 = r1["eval"]
        self.assertEqual(ev1["seed"], 777)
        self.assertEqual(ev1["total_calls"], 0)
        self.assertEqual(ev1["action_count"], 0)
        self.assertEqual(ev1["collision_count"], 0)

        _http_post_json(self.base_url, "/api/scene/config", {"blocks": []})
        _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.2, "wz": 0.4, "ttl_s": 0.3})
        _http_post_json(self.base_url, "/api/arm_position", {"x": 220.0, "y": 15.0, "z": 50.0, "wait": True})

        _, r_clean = _http_post_json(self.base_url, "/api/scene/reset", {"seed": 777})
        self.assertEqual(len(r_clean["scene_config"]["blocks"]), 3)

        _, r2 = _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l6_dual_sort", "seed": 777})
        ev2 = r2["eval"]
        self.assertEqual(ev1["blocks"], ev2["blocks"])
        self.assertEqual(ev1["targets"], ev2["targets"])
        self.assertEqual(ev1["odom"], ev2["odom"])
        self.assertEqual(ev2["total_calls"], 0)

    def test_04_agent_observation_anti_cheat(self):
        """GET /api/agent/observation never leaks block coords/odom/attached_block; vacuum_sealed opt-in."""
        _http_post_json(
            self.base_url,
            "/api/eval/reset",
            {"task": "bench_l1_arm_pick", "seed": 42, "expose_vacuum_sensor": False, "expose_tactile_stall": False},
        )
        st, obs = _http_get_json(self.base_url, "/api/agent/observation")
        self.assertEqual(st, 200)
        for forbidden in ("blocks", "odom", "attached_block", "targets", "vacuum_sealed", "cup_seal_coverage"):
            self.assertNotIn(forbidden, obs)
        self.assertEqual(obs["arm_actual_xyz"], obs["arm_cmd_xyz"])
        self.assertEqual(obs["total_calls"], 1)
        self.assertEqual(obs["max_calls"], 24)
        self.assertEqual(obs["remaining_calls"], 23)
        self.assertEqual(obs["max_wall_s"], 480.0)
        self.assertGreaterEqual(obs["wall_time_s"], 0.0)
        self.assertAlmostEqual(obs["remaining_wall_s"], max(0.0, 480.0 - obs["wall_time_s"]), delta=0.05)

        # Verify action endpoints also return live call & wall-time budget (without leaking attached_block/blocks/odom)
        st_arm, res_arm = _http_post_json(
            self.base_url, "/api/arm_position", {"x": 250.0, "y": 0.0, "z": 100.0, "wait": True}
        )
        self.assertEqual(st_arm, 200)
        self.assertEqual(res_arm["total_calls"], 2)
        self.assertEqual(res_arm["max_calls"], 24)
        self.assertEqual(res_arm["remaining_calls"], 22)
        self.assertEqual(res_arm["max_wall_s"], 480.0)
        self.assertIn("remaining_wall_s", res_arm)

        st_vel, res_vel = _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.05, "wz": 0.0, "ttl_s": 0.1})
        self.assertEqual(st_vel, 200)
        self.assertEqual(res_vel["total_calls"], 3)
        self.assertEqual(res_vel["max_calls"], 24)
        self.assertEqual(res_vel["remaining_calls"], 21)
        self.assertEqual(res_vel["max_wall_s"], 480.0)
        self.assertIn("remaining_wall_s", res_vel)

        st_pump, res_pump = _http_post_json(self.base_url, "/api/pump", {"on": False})
        self.assertEqual(st_pump, 200)
        self.assertEqual(res_pump["total_calls"], 4)
        self.assertEqual(res_pump["max_calls"], 24)
        self.assertEqual(res_pump["remaining_calls"], 20)
        self.assertEqual(res_pump["max_wall_s"], 480.0)
        self.assertIn("remaining_wall_s", res_pump)
        for forbidden in ("blocks", "odom", "attached_block", "vacuum_sealed"):
            self.assertNotIn(forbidden, res_pump)

        st_obs2, obs2 = _http_get_json(self.base_url, "/api/agent/observation")
        self.assertEqual(st_obs2, 200)
        self.assertEqual(obs2["total_calls"], 5)
        self.assertEqual(obs2["max_calls"], 24)
        self.assertEqual(obs2["remaining_calls"], 19)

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

        _http_post_json(
            self.base_url,
            "/api/eval/reset",
            {"task": "bench_l1_arm_pick", "seed": 42, "expose_vacuum_sensor": False},
        )

    def test_05_l1_to_l6_presets_and_eval_scoring(self):
        """All L1-L6 tasks load cleanly and /api/eval/status scores L1/L3/L5/L6 strict_score & spl_score."""
        self.assertEqual(len(BENCHMARK_TASKS), 6)
        self.assertIn("bench_l6_dual_sort", BENCHMARK_TASKS)
        expected_budgets = {
            "bench_l1_arm_pick": ("l1_arm_pick.json", 24, 480.0, 8),
            "bench_l2_approach_pick": ("l2_approach_pick.json", 35, 700.0, 12),
            "bench_l3_color_place": ("l3_color_place.json", 52, 1020.0, 20),
            "bench_l4_search_noisy": ("l4_search_noisy.json", 52, 1020.0, 18),
            "bench_l5_stack_blocks": ("l5_stack_blocks.json", 61, 1200.0, 24),
            "bench_l6_dual_sort": ("l6_dual_sort.json", 91, 1800.0, 38),
        }
        for task in BENCHMARK_TASKS:
            with self.subTest(task=task):
                cfg_name, exp_calls, exp_wall, exp_nopt = expected_budgets[task]
                cfg_json = json.loads((SIM_DIR / "configs" / cfg_name).read_text(encoding="utf-8"))
                self.assertEqual(float(cfg_json["camera_pitch_deg"]), 24.0)
                self.assertEqual(float(cfg_json["noise"]["overpress_reject_mm"]), 25.0)
                self.assertEqual(cfg_json["eval_rules"]["max_calls"], exp_calls)
                self.assertEqual(float(cfg_json["eval_rules"]["max_wall_s"]), exp_wall)
                self.assertEqual(cfg_json["eval_rules"]["n_opt"], exp_nopt)

                st, body = _http_post_json(self.base_url, "/api/eval/reset", {"task": task, "seed": 123})
                self.assertEqual(st, 200)
                ev = body["eval"]
                self.assertEqual(ev["task"], task)
                self.assertEqual(ev["max_calls"], exp_calls)
                self.assertEqual(float(ev["max_wall_s"]), exp_wall)
                self.assertEqual(ev["n_opt"], exp_nopt)
                self.assertFalse(ev["success"])
                self.assertFalse(ev["terminated"])
                self.assertIsNone(ev["failed_reason"])
                self.assertEqual(ev["strict_score"], 0)
                # Verify no L1-L6 preset false-triggers CHASSIS_BLOCK_COLLISION on initial settle
                self._wait_sim_time(0.10)
                _, ev_settle = _http_get_json(self.base_url, "/api/eval/status")
                self.assertFalse(ev_settle["terminated"], f"{task} false-terminated on spawn: {ev_settle}")
                self.assertIsNone(ev_settle["failed_reason"])
                self.assertGreaterEqual(len(ev["blocks"]), 1)
                if task == "bench_l3_color_place":
                    self.assertEqual(len(ev["targets"]), 1)
                    self.assertTrue(ev["targets"][0]["movable"])
                if task == "bench_l6_dual_sort":
                    self.assertEqual(len(ev["targets"]), 2)
                    self.assertEqual({t["name"] for t in ev["targets"]}, {"green_bowl", "blue_bowl"})

        # L1 full pick & hold >= 0.5s -> strict_score=100, spl_score > 0
        _, r_l1 = _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l1_arm_pick", "seed": 42})
        blk = r_l1["eval"]["blocks"][0]
        bx, by = blk["pos_m"][0], blk["pos_m"][1]
        H_mm = blk["size_mm"][2]
        x_cmd = 250.0 + (bx - 0.185) / 0.0010
        y_cmd = by / 0.00055
        z_touch = 4.0 + (H_mm / 1.6) - 1.0

        _http_post_json(self.base_url, "/api/arm_position", {"x": x_cmd, "y": y_cmd, "z": z_touch + 15.0, "wait": True})
        _http_post_json(self.base_url, "/api/arm_position", {"x": x_cmd, "y": y_cmd, "z": z_touch, "wait": True})
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        _http_post_json(self.base_url, "/api/arm_position", {"x": x_cmd, "y": y_cmd, "z": 95.0, "wait": True})
        self._wait_sim_time(0.65)
        _, ev_done = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_done["success"], f"expected L1 success, got {ev_done}")
        self.assertEqual(ev_done["strict_score"], 100)
        self.assertGreater(ev_done["spl_score"], 0.0)
        self.assertEqual(ev_done["diagnostic_stage_score"], 100)

        # L6 dual sort judge detects red in green_bowl AND yellow in blue_bowl
        _, r_l6 = _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l6_dual_sort", "seed": 42})
        bowls = {t["name"]: t["pos_m"] for t in r_l6["eval"]["targets"]}
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {
                "blocks": [
                    {"name": "red_block", "size_mm": [50.0, 50.0, 50.0], "pos_m": bowls["green_bowl"], "z_m": 0.004, "yaw_deg": 0.0, "color": "#e23c42"},
                    {"name": "yellow_block", "size_mm": [50.0, 50.0, 50.0], "pos_m": bowls["blue_bowl"], "z_m": 0.004, "yaw_deg": 0.0, "color": "#ebd448"},
                    {"name": "blue_block", "size_mm": [50.0, 50.0, 50.0], "pos_m": [0.48, 0.05], "yaw_deg": 0.0, "color": "#3474d6"},
                ]
            },
        )
        self._wait_sim_time(0.50)
        _, ev_l6 = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_l6["success"], f"expected L6 dual sort success, got {ev_l6}")
        self.assertEqual(ev_l6["strict_score"], 100)

    def test_06_physics_hardening_air_gap_no_tactile_overpress_and_wall_us(self):
        """Reject +3.5mm hover, seal <=25mm press, reject/one-shot-kick >25mm overpress with zero idle drift, verify dual-height US & bumper push."""
        base_scene = {
            "task": "custom_physics_test",
            "preset": "custom_physics_test",
            "seed": 1,
            "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0]},
            "blocks": [
                {"name": "air_test", "size_mm": [56.0, 56.0, 40.0], "pos_m": [0.185, 0.0], "yaw_deg": 0.0, "color": "#e23c42"}
            ],
            "noise": {
                "arm_noise_mm": 0.0, "arm_xy_jitter_mm": 0.0, "arm_z_jitter_mm": 0.0,
                "arm_deadband_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_z_drift_deg": 0.0,
                "strict_suction_seal": True, "suction_min_coverage": 0.92, "overpress_reject_mm": 25.0,
            },
            "eval_rules": {"strict_veto": False, "expose_tactile_stall": False},
        }
        _http_post_json(self.base_url, "/api/scene/import", base_scene)

        # A. Mid-air +3.5mm hover MUST NOT attach
        _http_post_json(self.base_url, "/api/arm_position", {"x": 250.0, "y": 0.0, "z": 31.2, "wait": True})
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        self._wait_sim_time(0.15)
        _, st_air = _http_get_json(self.base_url, "/api/state")
        self.assertIsNone(st_air["attached_block"])
        _http_post_json(self.base_url, "/api/pump", {"on": False})

        # A2. Normal/moderate press <= 25.0 mm (Z=18.0 -> 22.4mm goal vs 40mm top = 17.6mm press) MUST seal & lift!
        _http_post_json(self.base_url, "/api/arm_position", {"x": 250.0, "y": 0.0, "z": 18.0, "wait": True})
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        self._wait_sim_time(0.15)
        _http_post_json(self.base_url, "/api/arm_position", {"x": 250.0, "y": 0.0, "z": 78.0, "wait": True})
        self._wait_sim_time(0.15)
        _, st_lifted = _http_get_json(self.base_url, "/api/state")
        self.assertEqual(
            st_lifted["attached_block"],
            "air_test",
            f"17.6mm compression (<=25mm) must stably seal & lift: {st_lifted['attached_block']}",
        )
        self.assertGreaterEqual(
            float(st_lifted["blocks"][0]["bottom_z_m"]),
            0.040,
            f"block should lift >= 40mm under 17.6mm press, got {st_lifted['blocks'][0]}",
        )
        _http_post_json(self.base_url, "/api/pump", {"on": False})

        # B. Extreme overpress > 25.0 mm (Z=8 -> 6.4mm vs 40mm top = 33.6mm overpress):
        #    Must NOT report block-top tactile stall, MUST NOT attach, and MUST visibly kick block laterally ONCE!
        _http_post_json(self.base_url, "/api/scene/import", base_scene)
        _, st_before = _http_get_json(self.base_url, "/api/state")
        p0 = list(st_before["blocks"][0]["pos_m"])
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        _, res_slam = _http_post_json(self.base_url, "/api/arm_position", {"x": 250.0, "y": 0.0, "z": 8.0, "wait": True})
        self.assertFalse(res_slam.get("stalled"), f"block press must NOT leak tactile stall: {res_slam}")
        self.assertEqual(res_slam.get("arm_actual_xyz"), res_slam.get("arm_cmd_xyz"))
        self._wait_sim_time(0.25)
        _, st_after = _http_get_json(self.base_url, "/api/state")
        self.assertIsNone(st_after["attached_block"], "overpress >25mm blind slam must NOT seal!")
        p1 = st_after["blocks"][0]["pos_m"]
        disp_mm = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * 1000.0
        self.assertGreater(disp_mm, 5.0, f"extreme >25mm blind slam should visibly slip block once, disp={disp_mm:.2f}mm")

        # B2. Stationary zero-drift check: keep arm motionless with pump_on=True; once settled, block MUST NOT drift!
        self._wait_sim_time(0.50)
        _, st_settled = _http_get_json(self.base_url, "/api/state")
        p_settled = list(st_settled["blocks"][0]["pos_m"])
        self._wait_sim_time(1.00)
        _, st_idle = _http_get_json(self.base_url, "/api/state")
        p_idle = st_idle["blocks"][0]["pos_m"]
        drift_mm = math.hypot(p_idle[0] - p_settled[0], p_idle[1] - p_settled[1]) * 1000.0
        self.assertIsNone(st_idle["attached_block"], "stationary overpress must remain unsealed")
        self.assertLess(
            drift_mm,
            0.5,
            f"stationary arm with pump_on=True must NOT keep kicking block, drift={drift_mm:.3f}mm",
        )
        # Also verify toggling pump OFF -> ON while stationary does NOT kick the block
        _http_post_json(self.base_url, "/api/pump", {"on": False})
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        self._wait_sim_time(0.35)
        _, st_retoggle = _http_get_json(self.base_url, "/api/state")
        p_retog = st_retoggle["blocks"][0]["pos_m"]
        retog_drift_mm = math.hypot(p_retog[0] - p_idle[0], p_retog[1] - p_idle[1]) * 1000.0
        self.assertLess(
            retog_drift_mm,
            0.5,
            f"toggling pump ON while arm is stationary must NOT kick block, drift={retog_drift_mm:.3f}mm",
        )
        # Lifting after an unsealed overpress MUST NOT falsely snap-seal on the way up
        _http_post_json(self.base_url, "/api/arm_position", {"x": 250.0, "y": 0.0, "z": 80.0, "wait": True})
        _, st_lift_fail = _http_get_json(self.base_url, "/api/state")
        self.assertIsNone(st_lift_fail["attached_block"], "lifting from overpress must NOT falsely seal on the way up")
        _http_post_json(self.base_url, "/api/pump", {"on": False})

        # C. Extreme low-inner command into chassis MUST still report hard contact_stall
        _http_post_json(self.base_url, "/api/eval/reset", {"task": "empty_calibration", "seed": 1})
        _, res_jam = _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 100.0, "y": -40.0, "z": 0.0, "wait": True, "timeout_s": 6.0},
        )
        self.assertFalse(res_jam.get("arrived"))
        self.assertTrue(res_jam.get("stalled"))
        self.assertEqual(res_jam.get("stall_reason"), "contact_stall")

        # D. Wall-flush ultrasonic reads ~0.02 m AND dual-height ultrasonic accurately detects 28mm & 50mm blocks
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {
                "wall": {"color": "#ededeb", "x_m": 0.80},
                "car": {"x": 0.64, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0]},
                "blocks": [],
            },
        )
        _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.15, "wz": 0.0, "ttl_s": 0.35})
        st_wall = self._wait_sim_time(0.45)
        us_m = float(st_wall["ultrasonic_m"])
        self.assertLessEqual(us_m, 0.028)
        self.assertGreaterEqual(us_m, 0.019)

        # D2. Verify dual-height ultrasonic rays detect both 28mm short block and 50mm standard block (not wall at 1.15m)
        for blk_h_mm in (28.0, 50.0):
            _http_post_json(
                self.base_url,
                "/api/scene/config",
                {
                    "wall": {"color": "#ededeb", "x_m": 1.15},
                    "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0]},
                    "blocks": [
                        {"name": "us_blk", "size_mm": [50.0, 50.0, blk_h_mm], "pos_m": [0.32, 0.0], "yaw_deg": 0.0, "color": "#e23c42"}
                    ],
                },
            )
            st_us_blk = self._wait_sim_time(0.10)
            us_blk_m = float(st_us_blk["ultrasonic_m"])
            # Expected front-face distance: (0.32 - 0.025) - 0.112 = 0.183 m
            self.assertGreater(us_blk_m, 0.14, f"{blk_h_mm}mm block US too close: {us_blk_m}")
            self.assertLess(us_blk_m, 0.24, f"{blk_h_mm}mm block US missed block & hit wall: {us_blk_m}")

        # E. Physical anti-clipping (strict_veto=False): driving into a front block pushes it at real nose edge (+0.1175 m)
        _http_post_json(
            self.base_url,
            "/api/scene/import",
            {
                "task": "custom_bumper_push",
                "preset": "custom_bumper_push",
                "seed": 1,
                "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0]},
                "blocks": [
                    {"name": "front_blk", "size_mm": [50.0, 50.0, 28.0], "pos_m": [0.22, 0.0], "yaw_deg": 0.0, "color": "#e23c42"}
                ],
                "noise": {"arm_noise_mm": 0.0, "chassis_slip": 0.0, "chassis_deadband_s": 0.0, "chassis_yaw_drift": 0.0},
                "eval_rules": {"strict_veto": False},
            },
        )
        _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.30, "wz": 0.0, "ttl_s": 0.65})
        st_push = self._wait_sim_time(0.75)
        car_x = float(st_push["odom"]["x"])
        blk_x = float(st_push["blocks"][0]["pos_m"][0])
        self.assertGreater(blk_x, 0.25, f"chassis front bumper must push block forward, blk_x={blk_x:.4f}")
        self.assertGreaterEqual(
            (blk_x - 0.025) - (car_x + 0.1175),
            -0.008,
            f"block clipped into chassis nose! car_front={car_x + 0.1175:.4f}, blk_rear={blk_x - 0.025:.4f}",
        )

    def test_07_config_import_export_roundtrip_and_cli_config(self):
        """POST /api/scene/import & GET /api/scene/export roundtrip cleanly, and --config CLI loads templates."""
        cfg_file = SIM_DIR / "configs" / "custom_example.json"
        self.assertTrue(cfg_file.is_file())
        original = json.loads(cfg_file.read_text(encoding="utf-8"))

        st, imp = _http_post_json(self.base_url, "/api/scene/import", original)
        self.assertEqual(st, 200)
        self.assertTrue(imp.get("ok"))

        st_exp, hdrs, raw = _http_get_raw(self.base_url, "/api/scene/export")
        self.assertEqual(st_exp, 200)
        self.assertIn("attachment", hdrs.get("Content-Disposition", ""))
        exported = json.loads(raw.decode("utf-8"))
        self.assertEqual(exported["task"], original["task"])
        self.assertEqual(exported["seed"], original["seed"])
        self.assertEqual(exported["blocks"], original["blocks"])
        self.assertEqual(exported["targets"], original["targets"])
        self.assertEqual(exported["noise"], original["noise"])
        self.assertEqual(exported["eval_rules"], original["eval_rules"])

        # Also verify import by path
        st_p, imp_p = _http_post_json(self.base_url, "/api/scene/import", {"path": "configs/l6_dual_sort.json"})
        self.assertEqual(st_p, 200)
        self.assertEqual(imp_p["task"], "bench_l6_dual_sort")

        # Verify start_server(config_path=...)
        h2, e2 = sim_server.start_server(
            host="127.0.0.1",
            port=0,
            config_path=str(cfg_file),
            headless=True,
            record_dir=None,
        )
        try:
            u2 = f"http://127.0.0.1:{h2.server_port}"
            _, h = _http_get_json(u2, "/api/health")
            self.assertEqual(h["task"], "custom_example")
            self.assertEqual(h["seed"], 100)
        finally:
            h2.shutdown()
            h2.server_close()
            e2.stop()

    def test_08_static_camera_zero_jitter(self):
        """10 consecutive frames while stationary with cam_jitter_px=0 have zero camera jitter."""
        _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l6_dual_sort", "seed": 42})
        self._wait_sim_time(0.45)
        frames = []
        for _ in range(10):
            _, _, png = _http_get_raw(self.base_url, "/api/frame.png")
            arr = np.asarray(PILImage.open(io.BytesIO(png)).convert("RGB"), dtype=np.int16)
            frames.append(arr)
            time.sleep(0.055)
        mean_diff = max(float(np.abs(f - frames[0]).mean()) for f in frames[1:])
        max_diff = max(int(np.abs(f - frames[0]).max()) for f in frames[1:])
        self.assertLess(mean_diff, 0.02, f"stationary camera mean pixel drift too high: {mean_diff:.5f}")
        self.assertLessEqual(max_diff, 2, f"stationary camera frames must NOT jitter (max_abs_diff={max_diff})")

    def test_09_default_episode_recording_and_no_record(self):
        """Recording writes frames/, trajectory.jsonl, final_eval.json; --no-record disables it."""
        with tempfile.TemporaryDirectory(prefix="ros2car-rec-test-") as td:
            h_rec, e_rec = sim_server.start_server(
                host="127.0.0.1",
                port=0,
                preset="bench_l1_arm_pick",
                seed=42,
                tag="ut_rec",
                headless=True,
                record_dir=td,
            )
            try:
                url = f"http://127.0.0.1:{h_rec.server_port}"
                _, r_res = _http_post_json(
                    url, "/api/eval/reset", {"task": "bench_l1_arm_pick", "seed": 99, "tag": "demo_tag"}
                )
                ep_dir = Path(r_res["episode_dir"])
                self.assertTrue(ep_dir.is_dir())
                self.assertIn("__demo_tag__bench_l1_arm_pick__seed99", ep_dir.name)
                self.assertTrue((ep_dir / "frames" / "step_0000_init.png").is_file())

                _http_get_json(url, "/api/agent/observation")
                _http_post_json(url, "/api/arm_position", {"x": 250.0, "y": 0.0, "z": 80.0, "wait": True})
                _http_post_json(url, "/api/pump", {"on": True})

                traj_lines = [
                    json.loads(ln)
                    for ln in (ep_dir / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                self.assertGreaterEqual(len(traj_lines), 3)
                self.assertTrue((ep_dir / "frames" / "step_0002_before.png").is_file())
                self.assertTrue((ep_dir / "frames" / "step_0002_after.png").is_file())
                final_ev = json.loads((ep_dir / "final_eval.json").read_text(encoding="utf-8"))
                self.assertIn("config_snapshot", final_ev)
                self.assertEqual(final_ev["task"], "bench_l1_arm_pick")
            finally:
                h_rec.shutdown()
                h_rec.server_close()
                e_rec.stop()

        # Verify default CLI has --no-record disabled (record_dir=None in our test server has recording=False)
        _, health_norec = _http_get_json(self.base_url, "/api/health")
        self.assertFalse(health_norec["recording"])
        self.assertIsNone(health_norec["episode_dir"])

    def test_10_strict_veto_enforcement_and_http_409(self):
        """Verify BUDGET_EXCEEDED, TIMEOUT, CONTAINER_DISTURBED, WRONG_OBJECT_GRASPED, MID_AIR_DROP, MISSED_RELEASE -> 409."""
        # 1. BUDGET_EXCEEDED (explicit violation -> 409)
        _http_post_json(
            self.base_url,
            "/api/scene/import",
            {
                "task": "bench_l1_arm_pick",
                "seed": 42,
                "eval_rules": {"max_calls": 2, "max_wall_s": 180.0, "n_opt": 2, "strict_veto": True},
            },
        )
        self.assertEqual(_http_get_json(self.base_url, "/api/agent/observation")[0], 200)
        self.assertEqual(_http_post_json(self.base_url, "/api/pump", {"on": False})[0], 200)
        st_409, b_409 = _http_post_json(self.base_url, "/api/pump", {"on": True})
        self.assertEqual(st_409, 409)
        self.assertTrue(b_409["terminated"])
        self.assertEqual(b_409["failed_reason"], "BUDGET_EXCEEDED")
        self.assertEqual(b_409["strict_score"], 0)
        self.assertEqual(b_409["spl_score"], 0.0)

        # 1b. BUDGET_EXCEEDED auto-settle when agent stops politely at remaining_calls == 0 (no 3rd call)
        _http_post_json(
            self.base_url,
            "/api/scene/import",
            {
                "task": "bench_l1_arm_pick",
                "seed": 42,
                "eval_rules": {"max_calls": 2, "max_wall_s": 180.0, "n_opt": 2, "strict_veto": True},
            },
        )
        self.assertEqual(_http_get_json(self.base_url, "/api/agent/observation")[0], 200)
        st_last, b_last = _http_post_json(self.base_url, "/api/pump", {"on": False})
        self.assertEqual(st_last, 200)
        self.assertEqual(b_last["remaining_calls"], 0)
        self._wait_sim_time(1.75)
        _, ev_auto = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_auto["terminated"], f"remaining_calls==0 must auto-settle BUDGET_EXCEEDED: {ev_auto}")
        self.assertEqual(ev_auto["failed_reason"], "BUDGET_EXCEEDED")
        self.assertEqual(ev_auto["strict_score"], 0)
        frozen_wall = float(ev_auto["wall_time_s"])
        self.assertGreater(frozen_wall, 0.0)
        time.sleep(0.25)
        _, ev_auto2 = _http_get_json(self.base_url, "/api/eval/status")
        self.assertEqual(float(ev_auto2["wall_time_s"]), frozen_wall, "wall_time_s must freeze after auto BUDGET_EXCEEDED")

        # 1c. Buzzer-beater pass on the exact final call (remaining_calls == 0) MUST NOT be killed during 1.5s grace
        _, r_bb = _http_post_json(
            self.base_url,
            "/api/scene/import",
            {
                "task": "bench_l1_arm_pick",
                "seed": 42,
                "eval_rules": {"max_calls": 3, "max_wall_s": 180.0, "n_opt": 3, "strict_veto": True},
            },
        )
        _, ev_bb0 = _http_get_json(self.base_url, "/api/eval/status")
        blk_bb = ev_bb0["blocks"][0]
        x_bb = 250.0 + (blk_bb["pos_m"][0] - 0.185) / 0.0010
        y_bb = blk_bb["pos_m"][1] / 0.00055
        z_bb = 4.0 + (blk_bb["size_mm"][2] / 1.6) - 1.0
        _http_post_json(self.base_url, "/api/arm_position", {"x": x_bb, "y": y_bb, "z": z_bb, "wait": True})
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        st_bb3, res_bb3 = _http_post_json(self.base_url, "/api/arm_position", {"x": x_bb, "y": y_bb, "z": 95.0, "wait": True})
        self.assertEqual(st_bb3, 200)
        self.assertEqual(res_bb3["remaining_calls"], 0)
        self._wait_sim_time(0.70)
        _, ev_bb_done = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_bb_done["success"], f"final-call buzzer-beater lift must succeed during 1.5s grace: {ev_bb_done}")
        self.assertFalse(ev_bb_done["terminated"])
        self.assertEqual(ev_bb_done["strict_score"], 100)

        # 2. TIMEOUT (lazy wall_time_s starts on first valid agent call, then expires after 5.0s)
        _http_post_json(
            self.base_url,
            "/api/scene/import",
            {
                "task": "bench_l1_arm_pick",
                "seed": 42,
                "eval_rules": {"max_calls": 20, "max_wall_s": 5.0, "n_opt": 8, "strict_veto": True},
            },
        )
        self.assertEqual(_http_get_json(self.base_url, "/api/agent/observation")[0], 200)
        time.sleep(5.15)
        st_to, b_to = _http_post_json(self.base_url, "/api/pump", {"on": True})
        self.assertEqual(st_to, 409)
        self.assertEqual(b_to["failed_reason"], "TIMEOUT")

        # 3. CONTAINER_DISTURBED (ram green_bowl in L3 -> >35mm shift -> terminated + 409)
        _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l3_color_place", "seed": 42})
        # Place car facing directly into green_bowl and drive through it
        _, ev_l3 = _http_get_json(self.base_url, "/api/eval/status")
        bx, by = ev_l3["targets"][0]["pos_m"]
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"car": {"x": bx - 0.14, "y": by, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0]}},
        )
        _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.55, "wz": 0.0, "ttl_s": 0.9})
        self._wait_sim_time(1.10)
        _, ev_dist = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_dist["terminated"], f"expected CONTAINER_DISTURBED, got {ev_dist}")
        self.assertEqual(ev_dist["failed_reason"], "CONTAINER_DISTURBED")
        self.assertEqual(ev_dist["strict_score"], 0)
        st_c409, _ = _http_post_json(self.base_url, "/api/pump", {"on": True})
        self.assertEqual(st_c409, 409)

        # 4. WRONG_OBJECT_GRASPED (lift yellow_block in L3 >= 25mm)
        _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l3_color_place", "seed": 42})
        _, ev_w0 = _http_get_json(self.base_url, "/api/eval/status")
        yb = next(b for b in ev_w0["blocks"] if b["name"] == "yellow_block")
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {
                "blocks": [
                    {"name": "red_block", "size_mm": [50, 50, 50], "pos_m": [0.38, 0.10], "yaw_deg": 0.0, "color": "#e23c42"},
                    {"name": "yellow_block", "size_mm": [50, 50, 50], "pos_m": [yb["pos_m"][0], yb["pos_m"][1]], "z_m": 0.05, "yaw_deg": 0.0, "color": "#ebd448"},
                    {"name": "blue_block", "size_mm": [50, 50, 50], "pos_m": [0.46, 0.14], "yaw_deg": 0.0, "color": "#3474d6"},
                ]
            },
        )
        self._wait_sim_time(0.15)
        _, ev_w1 = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_w1["terminated"])
        self.assertEqual(ev_w1["failed_reason"], "WRONG_OBJECT_GRASPED")
        self.assertEqual(_http_post_json(self.base_url, "/api/pump", {"on": False})[0], 409)

        # 5. MID_AIR_DROP (pick red_block in L1, lift >=40mm, drop mid-air before 0.5s hold)
        _, r_drop = _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l1_arm_pick", "seed": 42})
        blk = r_drop["eval"]["blocks"][0]
        x_cmd = 250.0 + (blk["pos_m"][0] - 0.185) / 0.0010
        y_cmd = blk["pos_m"][1] / 0.00055
        z_touch = 4.0 + (blk["size_mm"][2] / 1.6) - 1.0
        _http_post_json(self.base_url, "/api/arm_position", {"x": x_cmd, "y": y_cmd, "z": z_touch, "wait": True})
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        _http_post_json(self.base_url, "/api/arm_position", {"x": x_cmd, "y": y_cmd, "z": 80.0, "wait": True})
        _http_post_json(self.base_url, "/api/pump", {"on": False})
        self._wait_sim_time(0.15)
        _, ev_md = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_md["terminated"], f"expected MID_AIR_DROP, got {ev_md}")
        self.assertEqual(ev_md["failed_reason"], "MID_AIR_DROP")
        self.assertEqual(_http_post_json(self.base_url, "/api/pump", {"on": True})[0], 409)

        # 6. MISSED_RELEASE (L3: lift red_block, lower to table outside bowl, release & settle)
        _http_post_json(
            self.base_url,
            "/api/scene/import",
            {
                "task": "bench_l3_color_place",
                "seed": 42,
                "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0]},
                "blocks": [
                    {"name": "red_block", "size_mm": [50.0, 50.0, 50.0], "pos_m": [0.185, 0.0], "yaw_deg": 0.0, "color": "#e23c42"},
                    {"name": "yellow_block", "size_mm": [50.0, 50.0, 50.0], "pos_m": [0.44, 0.05], "yaw_deg": 0.0, "color": "#ebd448"},
                    {"name": "blue_block", "size_mm": [50.0, 50.0, 50.0], "pos_m": [0.46, 0.15], "yaw_deg": 0.0, "color": "#3474d6"},
                ],
                "noise": {
                    "arm_noise_mm": 0.0, "arm_xy_jitter_mm": 0.0, "arm_z_jitter_mm": 0.0,
                    "arm_deadband_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_z_drift_deg": 0.0,
                    "strict_suction_seal": True, "suction_min_coverage": 0.92,
                },
                "eval_rules": {"max_calls": 36, "max_wall_s": 360.0, "n_opt": 20, "strict_veto": True},
            },
        )
        z_t = 4.0 + (50.0 / 1.6) - 1.0
        _http_post_json(self.base_url, "/api/arm_position", {"x": 250.0, "y": 0.0, "z": z_t, "wait": True})
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        _http_post_json(self.base_url, "/api/arm_position", {"x": 250.0, "y": 0.0, "z": 78.0, "wait": True})
        # Lower gently back to tabletop outside green_bowl (bottom_z ~ 8 mm < 35 mm -> not mid-air drop)
        _http_post_json(self.base_url, "/api/arm_position", {"x": 250.0, "y": 0.0, "z": z_t + 5.0, "wait": True})
        _http_post_json(self.base_url, "/api/pump", {"on": False})
        self._wait_sim_time(0.55)
        _, ev_mr = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_mr["terminated"], f"expected MISSED_RELEASE, got {ev_mr}")
        self.assertEqual(ev_mr["failed_reason"], "MISSED_RELEASE")
        self.assertEqual(_http_post_json(self.base_url, "/api/pump", {"on": True})[0], 409)

        # 7. CHASSIS_BLOCK_COLLISION (Scheme 1A: light graze < 80mm logs hit without veto; hard push > 80mm -> veto + 409)
        _http_post_json(
            self.base_url,
            "/api/scene/import",
            {
                "task": "bench_l2_approach_pick",
                "seed": 42,
                "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0]},
                "blocks": [
                    {"name": "red_block", "size_mm": [54.0, 54.0, 50.0], "pos_m": [0.18, 0.0], "yaw_deg": 0.0, "color": "#e23c42"}
                ],
                "noise": {"arm_noise_mm": 0.0, "chassis_slip": 0.0, "chassis_deadband_s": 0.0, "chassis_yaw_drift": 0.0},
                "eval_rules": {"max_calls": 35, "max_wall_s": 700.0, "n_opt": 12, "strict_veto": True},
            },
        )
        # 7a. Light graze (~25-45 mm nudge, upright) -> chassis_block_hits >= 1, NOT terminated!
        _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.16, "wz": 0.0, "ttl_s": 0.42})
        self._wait_sim_time(0.55)
        _, ev_graze = _http_get_json(self.base_url, "/api/eval/status")
        self.assertGreaterEqual(int(ev_graze.get("chassis_block_hits", 0)), 1, f"light graze must increment chassis_block_hits: {ev_graze}")
        self.assertFalse(ev_graze["terminated"], f"light graze (<80mm, upright) must NOT terminate episode: {ev_graze}")

        # 7b. Hard sustained push (>80 mm) -> CHASSIS_BLOCK_COLLISION veto + HTTP 409
        _http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.45, "wz": 0.0, "ttl_s": 0.8})
        self._wait_sim_time(0.95)
        _, ev_hit = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_hit["terminated"], f"expected CHASSIS_BLOCK_COLLISION on >80mm hard push, got {ev_hit}")
        self.assertEqual(ev_hit["failed_reason"], "CHASSIS_BLOCK_COLLISION")
        self.assertEqual(ev_hit["strict_score"], 0)
        self.assertEqual(ev_hit["spl_score"], 0.0)
        self.assertEqual(_http_post_json(self.base_url, "/api/cmd_vel", {"vx": 0.1, "wz": 0.0, "ttl_s": 0.2})[0], 409)

    def test_11_web_ui_html_js_and_english_purity(self):
        """web_ui.html has balanced HTML, passes node --check, and has 0 CJK chars in pure EN mode."""
        html_path = SIM_DIR / "web_ui.html"
        html = html_path.read_text(encoding="utf-8")

        # 1. HTML tag balance (strip script contents before parsing)
        no_script = re.sub(r"<script\b[^>]*>.*?</script>", "<script></script>", html, flags=re.DOTALL | re.IGNORECASE)
        parser = _TagBalanceParser()
        parser.feed(no_script)
        self.assertEqual(parser.errors, [], f"HTML tag errors: {parser.errors}")
        self.assertEqual(parser.stack, [], f"Unclosed HTML tags: {parser.stack}")

        # 2. Pure English static HTML (outside <script>) has ZERO CJK characters
        cjk = re.findall(r"[\u4e00-\u9fff]", no_script)
        self.assertEqual(cjk, [], f"Static HTML in EN mode must have 0 CJK chars, found: {cjk[:10]}")

        # 3. Extract <script> and check JS syntax via `node --check` + verify I18N.en has 0 CJK chars
        m_js = re.search(r"<script\b[^>]*>(.*?)</script>", html, flags=re.DOTALL | re.IGNORECASE)
        self.assertIsNotNone(m_js)
        js_src = m_js.group(1)

        m_en = re.search(r"en\s*:\s*\{(.*?)\}\s*,\s*zh\s*:", js_src, flags=re.DOTALL)
        self.assertIsNotNone(m_en)
        self.assertEqual(re.findall(r"[\u4e00-\u9fff]", m_en.group(1)), [], "I18N.en must have 0 CJK chars")

        node_exe = shutil.which("node")
        if node_exe:
            with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                tf.write(js_src)
                tmp_js = tf.name
            try:
                res = subprocess.run([node_exe, "--check", tmp_js], capture_output=True, text=True, timeout=15)
                self.assertEqual(res.returncode, 0, f"node --check failed:\n{res.stderr}")
            finally:
                try:
                    os.unlink(tmp_js)
                except OSError:
                    pass

    def test_12_wall_time_lazy_start_and_freeze(self):
        """wall_time_s stays 0.0 before first agent call, increments after first call, and freezes on pass/veto."""
        # A. Lazy start + freeze on PASS
        _, r_l1 = _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l1_arm_pick", "seed": 42})
        self.assertEqual(r_l1["eval"]["wall_time_s"], 0.0)
        time.sleep(0.35)
        _, ev_idle = _http_get_json(self.base_url, "/api/eval/status")
        self.assertEqual(ev_idle["wall_time_s"], 0.0, f"wall_time_s must stay 0.0 before first agent call: {ev_idle}")

        # First valid agent call starts wall clock
        st_obs, _ = _http_get_json(self.base_url, "/api/agent/observation")
        self.assertEqual(st_obs, 200)
        time.sleep(0.30)
        _, ev_running = _http_get_json(self.base_url, "/api/eval/status")
        self.assertGreater(ev_running["wall_time_s"], 0.20, f"wall_time_s should increment after first call: {ev_running}")

        # Complete L1 pick & hold -> wall_time_s must freeze upon success=True
        blk = r_l1["eval"]["blocks"][0]
        x_cmd = 250.0 + (blk["pos_m"][0] - 0.185) / 0.0010
        y_cmd = blk["pos_m"][1] / 0.00055
        z_touch = 4.0 + (blk["size_mm"][2] / 1.6) - 1.0
        _http_post_json(self.base_url, "/api/arm_position", {"x": x_cmd, "y": y_cmd, "z": z_touch, "wait": True})
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        _http_post_json(self.base_url, "/api/arm_position", {"x": x_cmd, "y": y_cmd, "z": 95.0, "wait": True})
        self._wait_sim_time(0.65)
        _, ev_pass1 = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_pass1["success"])
        frozen_pass_t = float(ev_pass1["wall_time_s"])
        self.assertGreater(frozen_pass_t, 0.25)
        time.sleep(0.35)
        _, ev_pass2 = _http_get_json(self.base_url, "/api/eval/status")
        self.assertEqual(float(ev_pass2["wall_time_s"]), frozen_pass_t, "wall_time_s must freeze after success")

        # B. Freeze on VETO termination
        _http_post_json(
            self.base_url,
            "/api/scene/import",
            {
                "task": "bench_l1_arm_pick",
                "seed": 42,
                "eval_rules": {"max_calls": 1, "max_wall_s": 420.0, "n_opt": 8, "strict_veto": True},
            },
        )
        self.assertEqual(_http_get_json(self.base_url, "/api/agent/observation")[0], 200)
        time.sleep(0.25)
        st_veto, _ = _http_post_json(self.base_url, "/api/pump", {"on": True})
        self.assertEqual(st_veto, 409)
        _, ev_term1 = _http_get_json(self.base_url, "/api/eval/status")
        self.assertTrue(ev_term1["terminated"])
        frozen_term_t = float(ev_term1["wall_time_s"])
        self.assertGreater(frozen_term_t, 0.15)
        time.sleep(0.35)
        _, ev_term2 = _http_get_json(self.base_url, "/api/eval/status")
        self.assertEqual(float(ev_term2["wall_time_s"]), frozen_term_t, "wall_time_s must freeze after termination")

    def test_13_hd_view_png_and_agent_640x480_compat(self):
        """Verify /api/view/first.png & /api/view/third.png return lossless 1280x960 PNG while /api/frame.png stays 640x480."""
        _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l1_arm_pick", "seed": 42})
        self._wait_sim_time(0.15)

        st_a, _, raw_a = _http_get_raw(self.base_url, "/api/frame.png")
        self.assertEqual(st_a, 200)
        im_a = PILImage.open(io.BytesIO(raw_a))
        self.assertEqual(im_a.size, (640, 480))

        for ep in ("/api/view/first.png", "/api/view/third.png"):
            st, hdrs, raw = _http_get_raw(self.base_url, ep)
            self.assertEqual(st, 200)
            self.assertTrue(raw.startswith(b"\x89PNG"))
            self.assertIn("attachment", hdrs.get("Content-Disposition", ""))
            im = PILImage.open(io.BytesIO(raw))
            self.assertEqual(im.size, (1280, 960), f"{ep} should be 1280x960, got {im.size}")

    def test_14_orbit_fast_path_latency_and_lazy_frame_encoding(self):
        """10 consecutive set_camera_orbit calls average < 45ms and lazy PNG/YUY2 + HD views all work."""
        _http_post_json(self.base_url, "/api/eval/reset", {"task": "bench_l1_arm_pick", "seed": 42})
        self._wait_sim_time(0.15)

        st0, _, tp_before = _http_get_raw(self.base_url, "/api/view/third.png")
        self.assertEqual(st0, 200)
        arr_before = np.asarray(PILImage.open(io.BytesIO(tp_before)), dtype=np.int16)

        # Warm up 1 interactive orbit call, then benchmark 10 consecutive calls
        st_w, _ = _http_post_json(self.base_url, "/api/camera/orbit", {"d_azimuth": 2.0, "interactive": True})
        self.assertEqual(st_w, 200)

        t0 = time.perf_counter()
        for _ in range(10):
            st_o, body_o = _http_post_json(
                self.base_url,
                "/api/camera/orbit",
                {"d_azimuth": 4.5, "d_elevation": -0.4, "interactive": True},
            )
            self.assertEqual(st_o, 200)
            self.assertTrue(body_o.get("ok"))
        avg_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
        self.assertLess(
            avg_ms,
            45.0,
            f"10 consecutive interactive camera_orbit calls averaged {avg_ms:.2f} ms (must be < 45 ms)",
        )

        # Release / HQ restore call
        st_hq, _ = _http_post_json(self.base_url, "/api/camera/orbit", {"interactive": False})
        self.assertEqual(st_hq, 200)

        # Verify third-person JPG & lossless PNG updated at full 1280x960
        st_jpg, _, raw_jpg = _http_get_raw(self.base_url, "/api/view/third.jpg")
        self.assertEqual(st_jpg, 200)
        im_jpg = PILImage.open(io.BytesIO(raw_jpg))
        self.assertEqual(im_jpg.size, (1280, 960))

        st_tp, _, tp_after = _http_get_raw(self.base_url, "/api/view/third.png")
        self.assertEqual(st_tp, 200)
        im_tp = PILImage.open(io.BytesIO(tp_after))
        self.assertEqual(im_tp.size, (1280, 960))
        arr_after = np.asarray(im_tp, dtype=np.int16)
        self.assertGreater(float(np.abs(arr_after - arr_before).mean()), 1.0, "3rd-person view must reflect orbit rotation")

        # Verify lazy-encoded /api/frame.png (640x480), /api/frame.yuy2 (614400B), and /api/view/first.png (1280x960)
        st_fp1, _, raw_fp1 = _http_get_raw(self.base_url, "/api/frame.png")
        st_fp2, _, raw_fp2 = _http_get_raw(self.base_url, "/api/frame.png")
        self.assertEqual(st_fp1, 200)
        self.assertEqual(st_fp2, 200)
        self.assertTrue(raw_fp1.startswith(b"\x89PNG"))
        self.assertTrue(raw_fp2.startswith(b"\x89PNG"))
        self.assertEqual(PILImage.open(io.BytesIO(raw_fp1)).size, (640, 480))

        st_y, hdr_y, raw_y = _http_get_raw(self.base_url, "/api/frame.yuy2")
        self.assertEqual(st_y, 200)
        self.assertEqual(len(raw_y), 640 * 480 * 2)
        self.assertGreater(int(hdr_y.get("X-Frame-Seq", "0")), 0)

        st_fhd, _, raw_fhd = _http_get_raw(self.base_url, "/api/view/first.png")
        self.assertEqual(st_fhd, 200)
        self.assertTrue(raw_fhd.startswith(b"\x89PNG"))
        self.assertEqual(PILImage.open(io.BytesIO(raw_fhd)).size, (1280, 960))


if __name__ == "__main__":
    unittest.main()
