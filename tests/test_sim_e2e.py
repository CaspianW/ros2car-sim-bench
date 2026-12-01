"""End-to-end verification suite for Crobot MuJoCo 4.0 simulator and ros2-car-pick skill."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

import cv2
import numpy as np

SIM_DIR = Path(__file__).resolve().parents[1]
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

SKILL_DIR = Path(
    os.environ.get(
        "ROS2CAR_SKILL_DIR",
        str(Path.home() / ".claude" / "skills" / "ros2-car-pick"),
    )
)
SKILL_SCRIPTS = SKILL_DIR / "scripts"


def _find_git_bash():
    cands = [os.environ.get("ROS2CAR_BASH")]
    if os.name != "nt":
        cands.append(shutil.which("bash"))
    else:
        git_exe = shutil.which("git")
        if git_exe:
            git_root = Path(git_exe).resolve().parents[1]
            cands.append(str(git_root / "bin" / "bash.exe"))
            cands.append(str(git_root / "usr" / "bin" / "bash.exe"))
        for env_dir in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData"):
            base = os.environ.get(env_dir)
            if base:
                cands.append(str(Path(base) / "Git" / "bin" / "bash.exe"))
                cands.append(str(Path(base) / "Programs" / "Git" / "bin" / "bash.exe"))
        cands.append(shutil.which("bash"))
    for cand in cands:
        if cand and Path(cand).is_file() and "system32" not in str(cand).lower():
            return str(cand)
    raise FileNotFoundError("Git Bash not found; install Git for Windows or set ROS2CAR_BASH")


def _http_get(base_url, path, timeout=10.0):
    req = urllib.request.Request(f"{base_url}{path}", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, dict(resp.headers.items()), resp.read()


def _http_get_json(base_url, path, timeout=10.0):
    status, headers, body = _http_get(base_url, path, timeout=timeout)
    return status, headers, json.loads(body.decode("utf-8"))


def _http_post_json(base_url, path, payload, timeout=15.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, dict(resp.headers.items()), json.loads(resp.read().decode("utf-8"))


def _extract_json_block(text):
    """Parse JSON from stdout that may include preceding status lines."""
    raw = text.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        return json.loads(raw[start : end + 1])
    raise ValueError(f"no JSON object found in output:\n{text[-800:]}")


def _decode_yuy2_frame(raw_bytes, width=640, height=480):
    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width, 2))
    return cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_YUY2)


def _block_bottom_z_mm(block_state):
    """Compute block bottom height above tabletop (mm) from /api/state block entry."""
    size_mm = block_state.get("size_mm") or [50.0, 50.0, 50.0]
    half_h_mm = float(size_mm[2]) / 2.0
    pos_m = block_state.get("pos_m") or block_state.get("pos") or [0.0, 0.0, 0.0]
    if len(pos_m) >= 3:
        center_z_mm = float(pos_m[2]) * 1000.0
    else:
        center_z_mm = float(block_state.get("z_m", 0.0)) * 1000.0
    return center_z_mm - half_h_mm


class SimE2ETests(unittest.TestCase):
    """Real MuJoCo + HTTP + fake_ros + Git Bash E2E tests."""

    @classmethod
    def setUpClass(cls):
        import sim_server  # imported lazily so module discovery works before server start

        cls.bash = _find_git_bash()
        cls.httpd, cls.engine = sim_server.start_server(
            host="127.0.0.1",
            port=0,
            preset="yellow_green_cubes",
        )
        cls.port = cls.httpd.server_port
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.sim_host = f"sim://127.0.0.1:{cls.port}"

        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            try:
                st, _, data = _http_get_json(cls.base_url, "/api/health", timeout=2.0)
                if st == 200 and data.get("ok"):
                    break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("sim_server failed to become healthy within 15s")

        # Wait until at least one rendered frame is available
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                st, _, body = _http_get(cls.base_url, "/api/frame.png", timeout=2.0)
                if st == 200 and body.startswith(b"\x89PNG"):
                    break
            except Exception:
                pass
            time.sleep(0.1)
        else:
            raise RuntimeError("sim_server failed to produce initial PNG frame")

    @classmethod
    def tearDownClass(cls):
        try:
            cls.httpd.shutdown()
            cls.httpd.server_close()
        except Exception:
            pass
        try:
            cls.engine.stop()
        except Exception:
            pass

    def _make_isolated_env(self, root: Path):
        fake_home = root / "home"
        work_dir = root / "work_root"
        (fake_home / ".config" / "ros2-car-pick" / "profiles").mkdir(parents=True, exist_ok=True)
        (work_dir / "work").mkdir(parents=True, exist_ok=True)

        env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "ROS2CAR_HOST",
                "ROS2CAR_PROFILE",
                "ROS2CAR_WORK",
                "ROS2CAR_CURRENT",
                "ROS2CAR_CONFIG",
                "XDG_STATE_HOME",
            )
        }
        git_bin = str(Path(self.bash).parent)
        env["PATH"] = git_bin + os.pathsep + env.get("PATH", "")
        env["HOME"] = fake_home.as_posix()
        env["USERPROFILE"] = str(fake_home)
        env["XDG_STATE_HOME"] = (fake_home / ".local" / "state").as_posix()
        env["ROS2CAR_HOST"] = self.sim_host
        env["ROS2CAR_WORK"] = work_dir.as_posix()
        env["ROS2CAR_CURRENT"] = (fake_home / ".config" / "ros2-car-pick" / "current.env").as_posix()
        env["ROS2CAR_CONFIG"] = (fake_home / ".config" / "ros2-car-pick" / "local.env").as_posix()
        env["ROS2CAR_SIM_BRIDGE"] = (SIM_DIR / "sim_bridge.py").as_posix()
        env["ROS2CAR_BASH"] = self.bash
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        return fake_home, work_dir, env

    def _wait_fresh_yuy2(self, min_seq=None, timeout=5.0):
        if min_seq is None:
            _, hdr0, _ = _http_get(self.base_url, "/api/frame.yuy2")
            min_seq = int(hdr0.get("X-Frame-Seq", 0)) + 2
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            st, hdr, body = _http_get(self.base_url, "/api/frame.yuy2")
            seq = int(hdr.get("X-Frame-Seq", 0))
            if st == 200 and seq >= min_seq and len(body) == 640 * 480 * 2:
                return hdr, body
            time.sleep(0.05)
        raise TimeoutError(f"timed out waiting for X-Frame-Seq >= {min_seq}")

    def _run_bash_script(self, script_name, args, env, cwd, timeout=120):
        script_posix = (SKILL_SCRIPTS / script_name).as_posix()
        return subprocess.run(
            [self.bash, script_posix, *args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )

    def _run_py_script(self, script_name, args, env, cwd, timeout=60):
        script_path = str(SKILL_SCRIPTS / script_name)
        return subprocess.run(
            [sys.executable, "-B", script_path, *args],
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )

    def test_01_rendering_and_scene_controls(self):
        """Verify dual renders, tabletop shadows, floor color shift, pitch shift, and block add/remove."""
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "default_red"})
        hdr, yuy2 = self._wait_fresh_yuy2()
        self.assertEqual(hdr.get("X-Width"), "640")
        self.assertEqual(hdr.get("X-Height"), "480")
        self.assertTrue(int(hdr.get("X-Frame-Seq", 0)) > 0)
        self.assertGreater(float(hdr.get("X-Frame-Ts", 0.0)), 0.0)
        bgr_yuy2 = _decode_yuy2_frame(yuy2, 640, 480)
        self.assertEqual(bgr_yuy2.shape, (480, 640, 3))
        self.assertGreater(float(bgr_yuy2.std()), 5.0)

        st_png, _, png_bytes = _http_get(self.base_url, "/api/frame.png")
        self.assertEqual(st_png, 200)
        self.assertTrue(png_bytes.startswith(b"\x89PNG"))
        img_png = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(img_png)
        self.assertEqual(img_png.shape, (480, 640, 3))

        for view in ("first", "third"):
            st_j, _, jpg_bytes = _http_get(self.base_url, f"/api/view/{view}.jpg")
            self.assertEqual(st_j, 200)
            self.assertTrue(jpg_bytes.startswith(b"\xff\xd8"))
            img_j = cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(img_j)
            self.assertGreater(float(img_j.std()), 5.0)

        # Tabletop shadows present: compare harsh_side with cast_shadow=True vs False
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"lighting": {"preset": "harsh_side", "cast_shadow": True}},
        )
        _, yuy2_sh_on = self._wait_fresh_yuy2()
        bgr_sh_on = _decode_yuy2_frame(yuy2_sh_on)

        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"lighting": {"preset": "harsh_side", "cast_shadow": False}},
        )
        _, yuy2_sh_off = self._wait_fresh_yuy2()
        bgr_sh_off = _decode_yuy2_frame(yuy2_sh_off)
        shadow_diff = np.abs(bgr_sh_off.astype(np.int16) - bgr_sh_on.astype(np.int16))
        self.assertGreater(
            int((shadow_diff.mean(axis=2) > 12.0).sum()),
            200,
            "toggling cast_shadow should visibly cast/remove tabletop shadows",
        )

        # Changing floor color shifts desk RGB
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"lighting": {"preset": "neutral", "cast_shadow": True}, "floor": {"color": "#e2e2e2", "texture": "solid"}},
        )
        _, yuy2_gray = self._wait_fresh_yuy2()
        bgr_gray = _decode_yuy2_frame(yuy2_gray)

        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"floor": {"color": "#2868d8", "texture": "solid"}},
        )
        _, yuy2_blue = self._wait_fresh_yuy2()
        bgr_blue = _decode_yuy2_frame(yuy2_blue)
        patch_gray = bgr_gray[360:460, 20:140].mean(axis=(0, 1))
        patch_blue = bgr_blue[360:460, 20:140].mean(axis=(0, 1))
        self.assertGreater(
            float(patch_blue[0] - patch_blue[2]),
            float(patch_gray[0] - patch_gray[2]) + 40.0,
            f"blue floor should shift desk B-R strongly (gray={patch_gray}, blue={patch_blue})",
        )

        # Changing camera_pitch_deg shifts image geometry
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "default_red"})
        _http_post_json(self.base_url, "/api/scene/config", {"camera_pitch_deg": 24.0})
        _, yuy2_p24 = self._wait_fresh_yuy2()
        bgr_p24 = _decode_yuy2_frame(yuy2_p24)

        _http_post_json(self.base_url, "/api/scene/config", {"camera_pitch_deg": 42.0})
        _, yuy2_p42 = self._wait_fresh_yuy2()
        bgr_p42 = _decode_yuy2_frame(yuy2_p42)

        def _red_centroid_v(img):
            b, g, r = (img[:, :, i].astype(np.int16) for i in range(3))
            m = (r > 90) & (r - g > 35) & (r - b > 45)
            ys = np.where(m)[0]
            self.assertGreater(len(ys), 50)
            return float(ys.mean())

        v24 = _red_centroid_v(bgr_p24)
        v42 = _red_centroid_v(bgr_p42)
        self.assertLess(v42, v24 - 40.0, f"higher downward pitch should move block higher in image (v24={v24}, v42={v42})")

        # Adding/removing hexahedron blocks via POST /api/scene/config
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {
                "blocks": [
                    {
                        "name": "test_blue_box",
                        "size_mm": [48.0, 36.0, 32.0],
                        "pos_m": [0.38, -0.03],
                        "yaw_deg": 15.0,
                        "color": "#2868d8",
                    }
                ]
            },
        )
        self._wait_fresh_yuy2()
        _, _, st_added = _http_get_json(self.base_url, "/api/state")
        names_added = [b["name"] for b in st_added.get("blocks", [])]
        self.assertEqual(names_added, ["test_blue_box"])

        _http_post_json(self.base_url, "/api/scene/config", {"blocks": []})
        self._wait_fresh_yuy2()
        _, _, st_removed = _http_get_json(self.base_url, "/api/state")
        self.assertEqual(st_removed.get("blocks", []), [])

    def test_02_stage0_calibration_pitch_28_and_36(self):
        """Verify calibrate_probe.sh --force recovers camera pitch within +-3.5 deg at 28 and 36 deg."""
        for target_pitch in (28.0, 36.0):
            with self.subTest(pitch_deg=target_pitch):
                with tempfile.TemporaryDirectory(prefix=f"ros2car-e2e-cal{int(target_pitch)}-") as td:
                    root = Path(td)
                    fake_home, work_dir, env = self._make_isolated_env(root)

                    _http_post_json(self.base_url, "/api/scene/preset", {"preset": "empty_calibration"})
                    _http_post_json(self.base_url, "/api/scene/config", {"camera_pitch_deg": target_pitch})
                    self._wait_fresh_yuy2()

                    res = self._run_bash_script("calibrate_probe.sh", ["--force"], env, work_dir, timeout=90)
                    self.assertEqual(res.returncode, 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}")
                    prof = _extract_json_block(res.stdout)

                    self.assertIn(prof.get("status"), (None, "CALIBRATED"))
                    self.assertEqual(prof.get("warnings"), [])
                    self.assertIn("camera_pitch_deg", prof)
                    self.assertAlmostEqual(float(prof["camera_pitch_deg"]), target_pitch, delta=3.5)

                    # Verify isolated per-host profile file was saved in temp HOME
                    slug = f"sim_127.0.0.1_{self.port}.json"
                    prof_file = fake_home / ".config" / "ros2-car-pick" / "profiles" / slug
                    self.assertTrue(prof_file.is_file(), f"expected profile at {prof_file}")

    def _run_pick_lift_release_pipeline(self, preset_name, target_color, expected_block_name):
        with tempfile.TemporaryDirectory(prefix=f"ros2car-e2e-{preset_name}-") as td:
            root = Path(td)
            _, work_dir, env = self._make_isolated_env(root)

            # Reset preset cleanly (empty_calibration -> calibrate -> target preset, or calibrate directly on target)
            # Run Stage 0 calibration via calibrate_probe.sh --force on empty_calibration first (clean air),
            # then switch to target preset and run calibrate_probe.sh (cached reuse) + full pick pipeline.
            _http_post_json(self.base_url, "/api/scene/preset", {"preset": "empty_calibration"})
            self._wait_fresh_yuy2()
            r_cal = self._run_bash_script("calibrate_probe.sh", ["--force"], env, work_dir, timeout=90)
            self.assertEqual(r_cal.returncode, 0, f"calibrate_probe failed:\n{r_cal.stderr}\n{r_cal.stdout}")
            prof = _extract_json_block(r_cal.stdout)
            self.assertEqual(prof.get("warnings"), [])

            _http_post_json(self.base_url, "/api/scene/preset", {"preset": preset_name})
            self._wait_fresh_yuy2()

            # Reuse calibration via real calibrate_probe.sh
            r_reuse = self._run_bash_script("calibrate_probe.sh", [], env, work_dir, timeout=30)
            self.assertEqual(r_reuse.returncode, 0, r_reuse.stderr)

            # Move arm to retract pose
            r_move = self._run_bash_script("move.sh", ["250", "0", "110"], env, work_dir, timeout=30)
            self.assertEqual(r_move.returncode, 0, r_move.stderr)

            # Capture scene
            r_cap = self._run_bash_script("capture.sh", ["scene"], env, work_dir, timeout=30)
            self.assertEqual(r_cap.returncode, 0, r_cap.stderr)
            scene_png = (work_dir / "work" / "scene.png").as_posix()
            self.assertTrue(Path(scene_png).is_file())

            # Perceive scan + lock color
            r_scan = self._run_py_script(
                "perceive.py", [scene_png, "--clear-target", "--scan"], env, work_dir, timeout=30
            )
            self.assertEqual(r_scan.returncode, 0, f"perceive --scan failed:\n{r_scan.stderr}\n{r_scan.stdout}")
            scan_data = _extract_json_block(r_scan.stdout)
            self.assertGreaterEqual(len(scan_data.get("objects", [])), 1)

            r_lock = self._run_py_script(
                "perceive.py", [scene_png, "--lock-color", target_color], env, work_dir, timeout=30
            )
            self.assertEqual(r_lock.returncode, 0, f"perceive --lock-color failed:\n{r_lock.stderr}\n{r_lock.stdout}")
            lock_data = _extract_json_block(r_lock.stdout)
            self.assertEqual(lock_data.get("status"), "LOCKED")

            # Auto-approach
            r_app = self._run_bash_script(
                "auto_approach.sh", ["auto", "auto", "8", "approach_1"], env, work_dir, timeout=120
            )
            self.assertEqual(r_app.returncode, 0, f"auto_approach failed:\n{r_app.stderr}\n{r_app.stdout}")
            app_data = _extract_json_block(r_app.stdout)
            self.assertNotIn(app_data.get("status"), ("FAILED", "NO_CAMERA", "NO_CMD_VEL_SUBSCRIBER"))
            approach_png = (work_dir / "work" / "approach_1.png").as_posix()
            self.assertTrue(Path(approach_png).is_file())

            # Save visual memory
            r_mem = self._run_py_script(
                "perceive.py", [approach_png, "--save-memory"], env, work_dir, timeout=30
            )
            self.assertEqual(r_mem.returncode, 0, f"perceive --save-memory failed:\n{r_mem.stderr}\n{r_mem.stdout}")
            mem_data = _extract_json_block(r_mem.stdout)
            self.assertIn(
                (mem_data.get("block") or {}).get("status"),
                ("TOP_PNP", "TOP_POLY"),
                f"expected full top view after approach, got: {json.dumps(mem_data.get('block'))}",
            )

            # Grasp descend + pump lift
            t_grasp0 = time.monotonic()
            r_grasp = self._run_bash_script("grasp_descend.sh", ["--pump-lift"], env, work_dir, timeout=180)
            grasp_elapsed = time.monotonic() - t_grasp0
            self.assertEqual(r_grasp.returncode, 0, f"grasp_descend failed:\n{r_grasp.stderr}\n{r_grasp.stdout}")
            grasp_data = _extract_json_block(r_grasp.stdout)
            self.assertEqual(grasp_data.get("status"), "LIFTED_CHECK_REQUIRED")

            # Confirm physical lift in /api/state
            _, _, st_lifted = _http_get_json(self.base_url, "/api/state")
            self.assertTrue(st_lifted.get("pump_on"))
            self.assertEqual(st_lifted.get("attached_block"), expected_block_name)
            blk_lifted = next(b for b in st_lifted["blocks"] if b["name"] == expected_block_name)
            lifted_bottom_mm = _block_bottom_z_mm(blk_lifted)
            self.assertGreater(
                lifted_bottom_mm,
                20.0,
                f"expected block lifted >20mm off tabletop, got {lifted_bottom_mm:.1f}mm",
            )

            # Release + retract
            r_rel = self._run_bash_script("release.sh", [], env, work_dir, timeout=90)
            self.assertEqual(r_rel.returncode, 0, f"release.sh failed:\n{r_rel.stderr}\n{r_rel.stdout}")
            rel_data = _extract_json_block(r_rel.stdout)
            self.assertEqual(rel_data.get("status"), "RELEASED")

            # Verify block gently returned to tabletop and arm retracted
            _, _, st_rel = _http_get_json(self.base_url, "/api/state")
            self.assertFalse(st_rel.get("pump_on"))
            self.assertIsNone(st_rel.get("attached_block"))
            blk_rel = next(b for b in st_rel["blocks"] if b["name"] == expected_block_name)
            rel_bottom_mm = _block_bottom_z_mm(blk_rel)
            self.assertLess(
                abs(rel_bottom_mm),
                6.0,
                f"expected block back on tabletop (bottom z ~0), got {rel_bottom_mm:.1f}mm",
            )
            arm_cmd = st_rel.get("arm_cmd_xyz") or []
            arm_act = st_rel.get("arm_actual_xyz") or []
            self.assertAlmostEqual(float(arm_cmd[2]), 110.0, delta=3.0)
            self.assertAlmostEqual(float(arm_act[2]), 110.0, delta=8.0)
            return grasp_elapsed, rel_data

    def test_03_pick_lift_release_default_red(self):
        """Full real-script pick-lift-release pipeline on default_red preset."""
        self._run_pick_lift_release_pipeline("default_red", "red", "red_block")

    def test_04_pick_lift_release_yellow_green_cubes(self):
        """Full real-script pick-lift-release pipeline on yellow_green_cubes preset."""
        grasp_elapsed, rel_data = self._run_pick_lift_release_pipeline(
            "yellow_green_cubes", "yellow", "yellow_cube"
        )
        put_pose = rel_data.get("put_pose") or [0.0, 0.0, 0.0]
        self.assertGreaterEqual(
            float(put_pose[2]),
            35.0,
            f"expected gentle release >= 35 mm for 60 mm yellow_cube, got {put_pose}",
        )
        self.assertLess(
            grasp_elapsed,
            35.0,
            f"expected fast sim:// HTTP grasp_descend < 35.0s, took {grasp_elapsed:.2f}s",
        )

    def test_05_strict_suction_seal_rejects_off_edge(self):
        """Pumping with cup centered near/off the block edge does NOT attach when strict_suction_seal=True."""
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {
                "preset": "custom",
                "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0]},
                "blocks": [
                    {
                        "name": "seal_test_block",
                        "size_mm": [46.0, 31.0, 30.0],
                        "pos_m": [0.185, 0.0],
                        "yaw_deg": 0.0,
                        "color": "#d83428",
                    }
                ],
                "noise": {
                    "arm_noise_mm": 0.0,
                    "arm_deadband_mm": 0.0,
                    "chassis_slip": 0.0,
                    "strict_suction_seal": True,
                },
            },
        )
        self._wait_fresh_yuy2()

        # Cup at Y=26 -> local y = +14.3 mm (inside 15.5 mm half-width, outside strict 11.5 mm inner seal)
        # Z=22.75 puts cup mouth at z=30 mm (top surface of 30 mm block)
        _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 250.0, "y": 26.0, "z": 22.0, "wait": True},
        )
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        time.sleep(0.15)
        _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 250.0, "y": 26.0, "z": 80.0, "wait": True},
        )
        _, _, st_edge = _http_get_json(self.base_url, "/api/state")
        self.assertIsNone(st_edge.get("attached_block"), "off-edge suction must not attach")
        blk_edge = next(b for b in st_edge["blocks"] if b["name"] == "seal_test_block")
        self.assertLess(_block_bottom_z_mm(blk_edge), 8.0)

        # Clean up pump off, then confirm centered seal attaches cleanly
        _http_post_json(self.base_url, "/api/pump", {"on": False})
        _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 250.0, "y": 0.0, "z": 22.0, "wait": True},
        )
        _http_post_json(self.base_url, "/api/pump", {"on": True})
        time.sleep(0.15)
        _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 250.0, "y": 0.0, "z": 80.0, "wait": True},
        )
        _, _, st_center = _http_get_json(self.base_url, "/api/state")
        self.assertEqual(st_center.get("attached_block"), "seal_test_block")
        blk_center = next(b for b in st_center["blocks"] if b["name"] == "seal_test_block")
        self.assertGreater(_block_bottom_z_mm(blk_center), 20.0)
        _http_post_json(self.base_url, "/api/pump", {"on": False})
        _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 250.0, "y": 0.0, "z": 110.0, "wait": True},
        )

    def test_06_arm_observability_and_ik_workspace(self):
        """Verify startup Z=62 arm/cup visibility, turret yaw + IK tracking at (250,18,45), and Z=110 retract."""
        if str(SKILL_SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SKILL_SCRIPTS))
        import perceive

        def _fetch_frame_and_detect():
            _, _, png_bytes = _http_get(self.base_url, "/api/frame.png")
            img = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(img)
            K, _ = perceive.camera_for(img.shape[1], img.shape[0])
            return img, perceive.detect_cup_and_nut(img, K)

        # 1. Default yellow_green_cubes startup (Z=62): cup observable & perceive detects OK
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "yellow_green_cubes"})
        self._wait_fresh_yuy2()
        _, _, st_start = _http_get_json(self.base_url, "/api/state")
        arm_cmd = st_start.get("arm_cmd_xyz") or []
        self.assertEqual(len(arm_cmd), 3)
        self.assertAlmostEqual(float(arm_cmd[2]), 62.0, delta=1.5)

        obs_start = st_start.get("cup_observation") or {}
        self.assertTrue(obs_start.get("observable"), f"expected observable=True at startup Z=62, got {obs_start}")
        self.assertLessEqual(float(obs_start.get("cup_tilt_deg", 999.0)), 0.1)
        self.assertLessEqual(float(obs_start.get("spring_compression_mm", 999.0)), 0.3)
        uv_start = obs_start.get("cup_uv_640") or []
        self.assertEqual(len(uv_start), 2)

        _, cup_start = _fetch_frame_and_detect()
        self.assertEqual(cup_start.get("status"), "OK", f"expected cup status OK at Z=62, got {cup_start}")

        # 2. Move arm to (250, 18, 45): cup_uv_640[0] shifts left and perceive tracks it
        _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 250.0, "y": 18.0, "z": 45.0, "wait": True},
        )
        self._wait_fresh_yuy2()
        _, _, st_left = _http_get_json(self.base_url, "/api/state")
        obs_left = st_left.get("cup_observation") or {}
        self.assertTrue(obs_left.get("observable"), f"expected observable=True at (250,18,45), got {obs_left}")
        self.assertLessEqual(float(obs_left.get("cup_tilt_deg", 999.0)), 0.1)
        uv_left = obs_left.get("cup_uv_640") or []
        self.assertEqual(len(uv_left), 2)
        self.assertLess(
            float(uv_left[0]),
            float(uv_start[0]) - 20.0,
            f"expected y=+18 to shift cup_uv_640[0] left (start={uv_start}, shifted={uv_left})",
        )

        _, cup_left = _fetch_frame_and_detect()
        self.assertEqual(cup_left.get("status"), "OK", f"expected cup status OK at (250,18,45), got {cup_left}")
        self.assertLess(
            float(cup_left["mouth_px"][0]),
            float(cup_start["mouth_px"][0]) - 20.0,
            f"expected perceive mouth_px[0] to track left shift (start={cup_start['mouth_px']}, shifted={cup_left['mouth_px']})",
        )

        # 3. Retract to (250, 0, 110): cup leaves FOV and perceive returns OUT_OF_VIEW
        _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 250.0, "y": 0.0, "z": 110.0, "wait": True},
        )
        self._wait_fresh_yuy2()
        _, _, st_retract = _http_get_json(self.base_url, "/api/state")
        obs_retract = st_retract.get("cup_observation") or {}
        self.assertFalse(
            bool(obs_retract.get("observable")),
            f"expected observable=False at retract (250,0,110), got {obs_retract}",
        )
        self.assertLessEqual(float(obs_retract.get("cup_tilt_deg", 999.0)), 0.1)

        _, cup_retract = _fetch_frame_and_detect()
        self.assertEqual(
            cup_retract.get("status"),
            "OUT_OF_VIEW",
            f"expected OUT_OF_VIEW at retract (250,0,110), got {cup_retract}",
        )

        # 4. Dynamic verticality sweep: cup must stay strictly vertical (<= 0.1 deg) throughout X=290 -> X=180
        _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 290.0, "y": 0.0, "z": 45.0, "wait": True},
        )
        _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 180.0, "y": 0.0, "z": 45.0, "wait": False},
        )
        saw_moving = False
        max_tilt_deg = 0.0
        for _ in range(45):
            _, _, st_dyn = _http_get_json(self.base_url, "/api/state")
            obs_dyn = st_dyn.get("cup_observation") or {}
            tilt = float(obs_dyn.get("cup_tilt_deg", 999.0))
            max_tilt_deg = max(max_tilt_deg, tilt)
            self.assertLessEqual(tilt, 0.1, f"cup tilted during motion: {obs_dyn}")
            if st_dyn.get("arm_moving"):
                saw_moving = True
            elif saw_moving:
                break
            time.sleep(0.08)
        self.assertTrue(saw_moving, "expected arm_moving=True during X=290->180 dynamic sweep")
        self.assertLessEqual(max_tilt_deg, 0.1)

        # 5. Spring compression telemetry: free air at (250,0,62) <= 0.3 mm, press onto yellow_cube > 1.5 mm, lift back <= 0.3 mm
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "yellow_green_cubes"})
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"car": {"x": 0.195, "y": 0.075, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 62.0]}},
        )
        self._wait_fresh_yuy2()
        _, _, st_air = _http_get_json(self.base_url, "/api/state")
        obs_air = st_air.get("cup_observation") or {}
        self.assertLessEqual(float(obs_air.get("cup_tilt_deg", 999.0)), 0.1)
        self.assertLessEqual(
            float(obs_air.get("spring_compression_mm", 999.0)),
            0.3,
            f"expected free-air spring_compression_mm <= 0.3 at (250,0,62), got {obs_air}",
        )

        # Press onto 60 mm yellow_cube center top (nominal Z=36 -> 51.2 mm < 60 mm compresses spring)
        _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 250.0, "y": 0.0, "z": 36.0, "wait": True},
        )
        self._wait_fresh_yuy2()
        _, _, st_press = _http_get_json(self.base_url, "/api/state")
        obs_press = st_press.get("cup_observation") or {}
        self.assertLessEqual(float(obs_press.get("cup_tilt_deg", 999.0)), 0.1)
        self.assertGreater(
            float(obs_press.get("spring_compression_mm", 0.0)),
            1.5,
            f"expected spring_compression_mm > 1.5 when pressing yellow_cube top, got {obs_press}",
        )

        # Lift back up to free air (250, 0, 62) -> spring returns <= 0.3 mm
        _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 250.0, "y": 0.0, "z": 62.0, "wait": True},
        )
        self._wait_fresh_yuy2()
        _, _, st_lift = _http_get_json(self.base_url, "/api/state")
        obs_lift = st_lift.get("cup_observation") or {}
        self.assertLessEqual(float(obs_lift.get("cup_tilt_deg", 999.0)), 0.1)
        self.assertLessEqual(
            float(obs_lift.get("spring_compression_mm", 999.0)),
            0.3,
            f"expected spring_compression_mm <= 0.3 after lifting back up, got {obs_lift}",
        )

    def test_07_batch_stack_randomize_and_red3_gray2(self):
        """Verify red3_gray2 3+2 perception + cup over gray, 2-block stack stability, and randomize bounds."""
        if str(SKILL_SCRIPTS) not in sys.path:
            sys.path.insert(0, str(SKILL_SCRIPTS))
        import perceive

        # 1. Load red3_gray2 preset: verify 5 blocks (3 red + 2 gray), retract to Z=110, scan 3 red + 2 gray
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "red3_gray2"})
        self._wait_fresh_yuy2()
        _, _, st_preset = _http_get_json(self.base_url, "/api/state")
        blocks_preset = st_preset.get("blocks", [])
        self.assertEqual(len(blocks_preset), 5, blocks_preset)
        preset_names = {b["name"] for b in blocks_preset}
        self.assertEqual(
            sum(1 for n in preset_names if n.startswith("red_")),
            3,
            preset_names,
        )
        self.assertEqual(
            sum(1 for n in preset_names if n.startswith("gray_")),
            2,
            preset_names,
        )

        _http_post_json(
            self.base_url,
            "/api/arm_position",
            {"x": 250.0, "y": 0.0, "z": 110.0, "wait": True},
        )
        self._wait_fresh_yuy2()
        _, _, png_bytes = _http_get(self.base_url, "/api/frame.png")
        img_scan = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(img_scan)

        scan = perceive.scan_objects(img_scan, include_achromatic=True)
        labels = [o["color_label"] for o in scan.get("objects", [])]
        self.assertEqual(labels.count("red"), 3, f"expected 3 red objects, got {labels}")
        achrom_count = sum(1 for lbl in labels if lbl in ("gray", "dark"))
        self.assertEqual(achrom_count, 2, f"expected 2 neutral gray/dark objects, got {labels}")
        self.assertEqual(len(labels), 5, f"unexpected extra objects/shadows in {labels}")

        # Move rover/arm over gray_1 ([0.35, -0.10]) at Z=62 and verify detect_cup_and_nut returns OK
        _http_post_json(
            self.base_url,
            "/api/scene/config",
            {"car": {"x": 0.10, "y": -0.10, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 62.0]}},
        )
        self._wait_fresh_yuy2()
        _, _, png_gray = _http_get(self.base_url, "/api/frame.png")
        img_gray = cv2.imdecode(np.frombuffer(png_gray, np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(img_gray)
        K, _ = perceive.camera_for(img_gray.shape[1], img_gray.shape[0])
        cup_gray = perceive.detect_cup_and_nut(img_gray, K)
        self.assertEqual(cup_gray.get("status"), "OK", f"expected cup OK over gray_1, got {cup_gray}")

        # 2. POST /api/blocks/batch to build a 2-block vertical stack, wait 0.6s, verify stable stacking
        _, _, batch_res = _http_post_json(
            self.base_url,
            "/api/blocks/batch",
            {
                "replace": True,
                "mode": "stack",
                "pos_m": [0.40, 0.0],
                "groups": [
                    {"count": 1, "prefix": "base", "color": "#d83428", "size_mm": [50.0, 50.0, 50.0]},
                    {"count": 1, "prefix": "top", "color": "#686e78", "size_mm": [48.0, 48.0, 48.0]},
                ],
            },
        )
        self.assertTrue(batch_res.get("ok"))
        time.sleep(0.65)
        self._wait_fresh_yuy2()
        _, _, st_stack = _http_get_json(self.base_url, "/api/state")
        stack_blocks = {b["name"]: b for b in st_stack.get("blocks", [])}
        self.assertEqual(set(stack_blocks.keys()), {"base_1", "top_1"})
        base_b = stack_blocks["base_1"]
        top_b = stack_blocks["top_1"]
        self.assertAlmostEqual(float(base_b["bottom_z_m"]), 0.0, delta=0.003)
        self.assertAlmostEqual(
            float(top_b["bottom_z_m"]),
            0.050,
            delta=0.003,
            msg=f"top block did not rest stably on 50mm base block: {top_b}",
        )
        xy_drift = float(
            np.hypot(
                float(top_b["pos_m"][0]) - float(base_b["pos_m"][0]),
                float(top_b["pos_m"][1]) - float(base_b["pos_m"][1]),
            )
        )
        self.assertLess(xy_drift, 0.015, f"stacked top block slipped off center: drift={xy_drift:.4f}m")

        # 3. POST /api/blocks/randomize in [0.32, 0.50] x [-0.14, 0.14] and verify bounds + no overlap
        _http_post_json(self.base_url, "/api/scene/preset", {"preset": "red3_gray2"})
        _, _, rand_res = _http_post_json(
            self.base_url,
            "/api/blocks/randomize",
            {
                "x_min": 0.32,
                "x_max": 0.50,
                "y_min": -0.14,
                "y_max": 0.14,
                "yaw_min": -30.0,
                "yaw_max": 30.0,
                "min_gap_m": 0.02,
                "allow_stack": False,
                "seed": 42,
            },
        )
        self.assertTrue(rand_res.get("ok"))
        self._wait_fresh_yuy2()
        _, _, st_rand = _http_get_json(self.base_url, "/api/state")
        rand_blocks = st_rand.get("blocks", [])
        self.assertEqual(len(rand_blocks), 5)
        for blk in rand_blocks:
            bx, by = float(blk["pos_m"][0]), float(blk["pos_m"][1])
            self.assertGreaterEqual(bx, 0.318, blk)
            self.assertLessEqual(bx, 0.502, blk)
            self.assertGreaterEqual(by, -0.142, blk)
            self.assertLessEqual(by, 0.142, blk)
        min_center_dist = min(
            float(
                np.hypot(
                    float(rand_blocks[i]["pos_m"][0]) - float(rand_blocks[j]["pos_m"][0]),
                    float(rand_blocks[i]["pos_m"][1]) - float(rand_blocks[j]["pos_m"][1]),
                )
            )
            for i in range(len(rand_blocks))
            for j in range(i + 1, len(rand_blocks))
        )
        self.assertGreaterEqual(
            min_center_dist,
            0.04,
            f"randomized blocks overlap: min_center_dist={min_center_dist:.4f}m",
        )


if __name__ == "__main__":
    unittest.main()
