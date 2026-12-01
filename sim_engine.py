"""Thread-safe MuJoCo 4.0 simulation engine for the Crobot suction car and benchmark platform."""
import copy
import ctypes
import gc
import importlib
import importlib.util
import io
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np
from PIL import Image as PILImage


def configure_mujoco_gl():
    """Auto-select headless OpenGL backend on Linux when DISPLAY is absent (must run before import mujoco)."""
    if sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL") and not os.environ.get("DISPLAY"):
        for lib_name, backend in (("libEGL.so.1", "egl"), ("libOSMesa.so.8", "osmesa"), ("libOSMesa.so.6", "osmesa")):
            try:
                ctypes.CDLL(lib_name)
                os.environ["MUJOCO_GL"] = backend
                return backend
            except OSError:
                continue
        os.environ["MUJOCO_GL"] = "egl"
        return "egl"
    return os.environ.get("MUJOCO_GL", "")


configure_mujoco_gl()

import mujoco  # noqa: E402

from model_builder import (  # noqa: E402
    ARM_X_BASE_M,
    ARM_X_REF,
    ARM_X_SCALE,
    ARM_Y_SCALE,
    ARM_Z_REF,
    ARM_Z_SCALE,
    CAM_FOVY_DEG,
    US_BUMPER_LOCAL,
    US_RAY_ORIGIN_X,
    apply_z_drift_to_local_m,
    arm_cmd_to_local_m,
    arm_local_m_to_turret_rz,
    arm_rz_to_sh_el,
    build_mjcf,
    cam_head_quat_for_pitch,
    camera_quat_for_pitch,
    local_m_to_arm_cmd,
)
from scene_presets import (  # noqa: E402
    BENCHMARK_TASKS,
    PRESETS,
    generate_batch_blocks,
    get_preset,
    normalize_scene_config,
    randomize_blocks_in_range,
)

FP_WIDTH = 640
FP_HEIGHT = 480
TP_WIDTH = 800
TP_HEIGHT = 600

ORBIT_PRESETS = {
    "iso": {"azimuth": 132.0, "elevation": -24.0, "distance": 0.84, "lookat": [0.18, 0.0, 0.09]},
    "side": {"azimuth": 90.0, "elevation": -16.0, "distance": 0.85, "lookat": [0.12, 0.0, 0.11]},
    "top": {"azimuth": 90.0, "elevation": -86.0, "distance": 1.05, "lookat": [0.18, 0.0, 0.02]},
    "front": {"azimuth": 180.0, "elevation": -20.0, "distance": 0.85, "lookat": [0.12, 0.0, 0.11]},
    "close": {"azimuth": 128.0, "elevation": -18.0, "distance": 0.56, "lookat": [0.06, 0.0, 0.12]},
}

_US_RAY_ANGLES_RAD = tuple(math.radians(deg) for deg in (-6.0, -3.0, 0.0, 3.0, 6.0))
_PERCEIVE_CACHE = None

CUP_MOUTH_RADIUS_M = 0.0105


def _build_unit_disk_samples(n=21):
    grid = np.linspace(-1.0, 1.0, n, dtype=np.float64)
    gx, gy = np.meshgrid(grid, grid)
    mask = (gx * gx + gy * gy) <= 1.0
    return gx[mask], gy[mask]


_CUP_DISK_UX, _CUP_DISK_UY = _build_unit_disk_samples(21)


def compute_cup_top_coverage(lx, ly, half_l, half_w, radius_m=CUP_MOUTH_RADIUS_M):
    """Return fraction [0, 1] of the circular suction cup mouth lying inside block top rectangle."""
    px = float(lx) + radius_m * _CUP_DISK_UX
    py = float(ly) + radius_m * _CUP_DISK_UY
    inside = (np.abs(px) <= float(half_l)) & (np.abs(py) <= float(half_w))
    return float(inside.mean())


def block_upward_face(R, size_m):
    """Identify whichever of a box's 6 flat faces currently points upward (+world Z).

    Returns (axis_idx, sign, half_h, half_u, half_v, align, u_idx, v_idx, world_half_z).
    Allows suction, coverage, and eval grading to work naturally even if a block tips 90 deg.
    """
    world_z_local = R[2, :]
    axis_idx = int(np.argmax(np.abs(world_z_local)))
    align = float(abs(world_z_local[axis_idx]))
    sign = 1.0 if float(world_z_local[axis_idx]) >= 0.0 else -1.0
    u_idx, v_idx = (i for i in (0, 1, 2) if i != axis_idx)
    half_h = 0.5 * float(size_m[axis_idx])
    half_u = 0.5 * float(size_m[u_idx])
    half_v = 0.5 * float(size_m[v_idx])
    world_half_z = 0.5 * (
        abs(float(R[2, 0])) * float(size_m[0])
        + abs(float(R[2, 1])) * float(size_m[1])
        + abs(float(R[2, 2])) * float(size_m[2])
    )
    return axis_idx, sign, half_h, half_u, half_v, align, u_idx, v_idx, world_half_z


def _get_perceive_module():
    """Optionally load external perceive.py ONLY when explicitly requested via env/flag."""
    global _PERCEIVE_CACHE
    if _PERCEIVE_CACHE is not None:
        return _PERCEIVE_CACHE if _PERCEIVE_CACHE is not False else None
    env_path = os.environ.get("ROS2CAR_PERCEIVE_PATH", "").strip()
    if env_path and Path(env_path).is_file():
        try:
            spec = importlib.util.spec_from_file_location("ros2car_perceive_live", env_path)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _PERCEIVE_CACHE = mod
                return mod
        except Exception:
            pass
    try:
        mod = importlib.import_module("perceive")
        _PERCEIVE_CACHE = mod
        return mod
    except Exception:
        _PERCEIVE_CACHE = False
        return None


def _resolve_sim_ids(model):
    """Resolve MuJoCo joint/actuator/body/geom IDs and addresses without magic slice indices."""
    def _jnt(name):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise RuntimeError(f"missing MuJoCo joint '{name}'")
        return jid, int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])

    jnt_names = ("car_x", "car_y", "car_yaw", "arm_yaw", "arm_r", "arm_z", "cup_spring", "arm_sh", "arm_el")
    jnt_info = {name: _jnt(name) for name in jnt_names}
    act_names = ("act_car_x", "act_car_y", "act_car_yaw", "act_arm_yaw", "act_arm_r", "act_arm_z")
    act_ids = {}
    for name in act_names:
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if aid < 0:
            raise RuntimeError(f"missing MuJoCo actuator '{name}'")
        act_ids[name] = aid

    first_blk_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_block_0")
    n_robot_qpos = int(model.jnt_qposadr[first_blk_jid]) if first_blk_jid >= 0 else int(model.nq)

    arm_collider_gids = set()
    for gname in ("cup_mouth", "cup_bellows", "cup_neck", "hex_nut", "wrist_clevis"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            arm_collider_gids.add(int(gid))

    chassis_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "chassis_main"))
    wall_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rear_wall"))
    table_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop"))

    return {
        "jnt_qpos": {k: v[1] for k, v in jnt_info.items()},
        "jnt_dof": {k: v[2] for k, v in jnt_info.items()},
        "act": act_ids,
        "n_robot_qpos": n_robot_qpos,
        "car_qpos": [jnt_info["car_x"][1], jnt_info["car_y"][1], jnt_info["car_yaw"][1]],
        "car_dof": [jnt_info["car_x"][2], jnt_info["car_y"][2], jnt_info["car_yaw"][2]],
        "arm_qpos": [jnt_info["arm_yaw"][1], jnt_info["arm_r"][1], jnt_info["arm_z"][1]],
        "arm_dof": [jnt_info["arm_yaw"][2], jnt_info["arm_r"][2], jnt_info["arm_z"][2]],
        "arm_motion_dof": [
            jnt_info["arm_yaw"][2],
            jnt_info["arm_r"][2],
            jnt_info["arm_z"][2],
            jnt_info["cup_spring"][2],
        ],
        "car_act": [act_ids["act_car_x"], act_ids["act_car_y"], act_ids["act_car_yaw"]],
        "arm_act": [act_ids["act_arm_yaw"], act_ids["act_arm_r"], act_ids["act_arm_z"]],
        "car_base_id": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "car_base"),
        "arm_ee_id": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_ee"),
        "cup_plunger_id": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cup_plunger"),
        "cam_head_id": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cam_head"),
        "cup_site_id": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "cup_mouth_site"),
        "cam_id": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "robot_cam"),
        "spring_core_id": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "spring_core"),
        "spring_ring_ids": [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"spring_ring_{i}")
            for i in range(5)
        ],
        "arm_collider_gids": arm_collider_gids,
        "chassis_gid": chassis_gid,
        "wall_gid": wall_gid,
        "table_gid": table_gid,
    }


def _sync_fourbar_visual_links(model, data, ids=None):
    """Sync visual 4-bar upper/forearm hinge angles and compress/expand coil spring visuals."""
    if ids is None:
        ids = _resolve_sim_ids(model)
    jq = ids["jnt_qpos"]
    jd = ids["jnt_dof"]
    q_sh, q_el = arm_rz_to_sh_el(float(data.qpos[jq["arm_r"]]), float(data.qpos[jq["arm_z"]]))
    data.qpos[jq["arm_sh"]] = q_sh
    data.qpos[jq["arm_el"]] = q_el
    data.qvel[jd["arm_sh"]] = 0.0
    data.qvel[jd["arm_el"]] = 0.0

    q_spring = _clamp(data.qpos[jq["cup_spring"]], 0.0, 0.014)
    z_wrist_bot = -0.0325
    z_nut_top = -0.0480 + q_spring
    ring_ids = ids["spring_ring_ids"]
    n_rings = len(ring_ids)
    for i, gid in enumerate(ring_ids):
        if gid >= 0:
            frac = (i + 0.5) / float(max(1, n_rings))
            model.geom_pos[gid, 2] = z_nut_top + frac * (z_wrist_bot - z_nut_top)

    core_id = ids["spring_core_id"]
    if core_id >= 0:
        z_core_top = -0.0312
        z_core_bot = -0.0488 + q_spring
        model.geom_pos[core_id, 2] = 0.5 * (z_core_top + z_core_bot)
        model.geom_size[core_id, 1] = max(0.0005, 0.5 * (z_core_top - z_core_bot))

    mujoco.mj_forward(model, data)


def rgb_to_yuy2_bytes(rgb):
    """Convert HxWx3 RGB uint8 image into packed YUY2 bytes matching cv2.COLOR_YUV2BGR_YUY2."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    y = np.clip(np.rint(16.0 + 0.097906 * b + 0.504129 * g + 0.256788 * r), 16.0, 235.0).astype(np.uint8)
    u = 128.0 + 0.439216 * b - 0.290993 * g - 0.148223 * r
    v = 128.0 - 0.071427 * b - 0.367788 * g + 0.439216 * r
    u_pair = np.clip(np.rint(0.5 * (u[:, 0::2] + u[:, 1::2])), 16.0, 240.0).astype(np.uint8)
    v_pair = np.clip(np.rint(0.5 * (v[:, 0::2] + v[:, 1::2])), 16.0, 240.0).astype(np.uint8)
    h, w = rgb.shape[:2]
    yuy2 = np.empty((h, w, 2), dtype=np.uint8)
    yuy2[:, :, 0] = y
    yuy2[:, 0::2, 1] = u_pair
    yuy2[:, 1::2, 1] = v_pair
    return yuy2.tobytes()


def bgr_to_yuy2_bytes(bgr):
    """Backward-compatible helper converting BGR uint8 image to YUY2 bytes."""
    return rgb_to_yuy2_bytes(bgr[:, :, ::-1])


def _encode_png(rgb):
    buf = io.BytesIO()
    PILImage.fromarray(rgb, mode="RGB").save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _encode_jpg(rgb, quality=86):
    buf = io.BytesIO()
    PILImage.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def _clamp(val, lo, hi):
    return max(lo, min(hi, float(val)))


def _quat_to_yaw_deg(quat):
    w, x, y, z = (float(v) for v in quat[:4])
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.degrees(math.atan2(siny, cosy))


def _apply_matte_texture_grain(model, cfg):
    """Inject smooth non-periodic matte micro-grain into blocks and matte_desk textures using Pillow."""
    rng = np.random.default_rng(20261128)

    def _inject_tex(tex_name, amp, low_res=16):
        tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, tex_name)
        if tid < 0:
            return
        adr = int(model.tex_adr[tid])
        h = int(model.tex_height[tid])
        w = int(model.tex_width[tid])
        nc = int(model.tex_nchannel[tid])
        if h <= 0 or w <= 0 or nc < 3:
            return
        coarse = rng.uniform(-1.0, 1.0, size=(low_res, low_res)).astype(np.float32)
        coarse_u8 = np.clip((coarse + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
        smooth_u8 = np.asarray(
            PILImage.fromarray(coarse_u8, mode="L").resize((w, h), PILImage.Resampling.BICUBIC),
            dtype=np.float32,
        )
        smooth = (smooth_u8 / 127.5) - 1.0
        fine = rng.uniform(-0.35, 0.35, size=(h, w)).astype(np.float32)
        delta = np.rint(amp * (0.8 * smooth + 0.2 * fine)).astype(np.int16)[:, :, None]
        sl = model.tex_data[adr : adr + h * w * nc].reshape(h, w, nc)
        sl[:, :, :3] = np.clip(sl[:, :, :3].astype(np.int16) + delta, 0, 255).astype(np.uint8)

    if (cfg.get("floor") or {}).get("texture") == "matte_desk":
        _inject_tex("floor_tex", amp=3.0, low_res=24)
    for b in cfg.get("blocks") or []:
        amp = 3.5 if float(b.get("roughness", 0.65)) <= 0.55 else 10.0
        _inject_tex(f"tex_{b['name']}", amp=amp, low_res=28)


class _PersistentOffscreenRenderer:
    """Single-GLContext / reusable-MjrContext renderer eliminating OpenGL leak on preset swaps."""

    def __init__(self, max_width=TP_WIDTH, max_height=TP_HEIGHT):
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self._gl = None
        self._mjr = None
        self._shadow_size = None
        self._ntex_cap = 0
        self._scene = None
        self._fp_buf = np.empty((FP_HEIGHT, FP_WIDTH, 3), dtype=np.uint8)
        self._tp_buf = np.empty((TP_HEIGHT, TP_WIDTH, 3), dtype=np.uint8)
        self._fp_cam = mujoco.MjvCamera()
        self._fp_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED

    def bind_model(self, model, cam_id):
        if self._gl is None:
            self._gl = mujoco.GLContext(self.max_width, self.max_height)
        self._gl.make_current()

        shadow_sz = int(model.vis.quality.shadowsize)
        can_reuse = (
            self._mjr is not None
            and shadow_sz == self._shadow_size
            and int(model.ntex) <= self._ntex_cap
            and int(model.nmesh) == 0
            and int(model.nskin) == 0
        )
        if can_reuse:
            for tid in range(int(model.ntex)):
                mujoco.mjr_uploadTexture(model, self._mjr, tid)
        else:
            if self._mjr is not None:
                try:
                    self._mjr.free()
                except Exception:
                    pass
                self._mjr = None
            self._mjr = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
            self._shadow_size = shadow_sz
            self._ntex_cap = int(self._mjr.ntexture)

        self._scene = mujoco.MjvScene(model, maxgeom=1200)
        self._fp_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._fp_cam.fixedcamid = int(cam_id)

    def render_fp(self, model, data, opt_fp):
        self._gl.make_current()
        mujoco.mjv_updateScene(
            model, data, opt_fp, None, self._fp_cam, mujoco.mjtCatBit.mjCAT_ALL, self._scene
        )
        vp = mujoco.MjrRect(0, 0, FP_WIDTH, FP_HEIGHT)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._mjr)
        mujoco.mjr_render(vp, self._scene, self._mjr)
        mujoco.mjr_readPixels(self._fp_buf, None, vp, self._mjr)
        return self._fp_buf[::-1].copy()

    def render_tp(self, model, data, mjv_cam, opt_tp):
        self._gl.make_current()
        mujoco.mjv_updateScene(
            model, data, opt_tp, None, mjv_cam, mujoco.mjtCatBit.mjCAT_ALL, self._scene
        )
        vp = mujoco.MjrRect(0, 0, TP_WIDTH, TP_HEIGHT)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._mjr)
        mujoco.mjr_render(vp, self._scene, self._mjr)
        mujoco.mjr_readPixels(self._tp_buf, None, vp, self._mjr)
        return self._tp_buf[::-1].copy()

    def close(self):
        self._scene = None
        if self._mjr is not None:
            try:
                if self._gl is not None:
                    self._gl.make_current()
                self._mjr.free()
            except Exception:
                pass
            self._mjr = None
        if self._gl is not None:
            try:
                self._gl.free()
            except Exception:
                pass
            self._gl = None
        self._shadow_size = None
        self._ntex_cap = 0


class SimEngine:
    """Single-thread MuJoCo 4.0 simulation engine with thread-safe camera, agent, and eval snapshots."""

    def __init__(
        self,
        preset="yellow_green_cubes",
        pitch_deg=None,
        config=None,
        seed=2026,
        headless=False,
        expose_vacuum_sensor=False,
        enable_perceive_overlay=False,
    ):
        self._seed = int(seed if seed is not None else 2026)
        self._headless = bool(headless)
        self._expose_vacuum_sensor = bool(expose_vacuum_sensor)
        self._enable_perceive_overlay = bool(enable_perceive_overlay)

        base_cfg = get_preset(preset, seed=self._seed)
        cfg = normalize_scene_config(config, base=base_cfg) if config else base_cfg
        if pitch_deg is not None:
            cfg = normalize_scene_config({"camera_pitch_deg": pitch_deg}, base=cfg)
        self._base_scene_config = copy.deepcopy(cfg)
        self._scene_config = copy.deepcopy(cfg)

        self._lock = threading.Lock()
        self._cmd_queue = queue.Queue()
        self._stop_evt = threading.Event()
        self._ready_evt = threading.Event()
        self._thread = None
        self._running = False
        self._error = None

        self._rng = np.random.default_rng(self._seed)

        # Latest rendered & physics snapshots (guarded by self._lock)
        self._frame_yuy2 = b""
        self._frame_png = b""
        self._frame_fp_jpg = b""
        self._frame_tp_jpg = b""
        self._frame_seq = 0
        self._frame_ts = 0.0
        self._state = {}
        self._agent_obs = {}
        self._eval_status = {}

        # Orbit camera state (guarded by thread / self._lock for snapshots)
        self._orbit = {
            "preset": "iso",
            "azimuth": ORBIT_PRESETS["iso"]["azimuth"],
            "elevation": ORBIT_PRESETS["iso"]["elevation"],
            "distance": ORBIT_PRESETS["iso"]["distance"],
            "lookat": list(ORBIT_PRESETS["iso"]["lookat"]),
            "follow_car": True,
        }

        # Live chassis velocity commands (sim-time deadlines live inside ctx)
        self._cmd_vx = 0.0
        self._cmd_wz = 0.0
        self._tp_render_requested = not self._headless

    def start(self):
        """Start engine on a background thread (used by unit tests and programmatic callers)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_evt.clear()
            self._ready_evt.clear()
            self._error = None
            self._thread = threading.Thread(target=self._run_loop, name="mujoco-sim-thread", daemon=True)
            self._thread.start()
        if not self._ready_evt.wait(timeout=15.0):
            raise RuntimeError("SimEngine failed to initialize within 15s")
        if self._error is not None:
            raise RuntimeError(f"SimEngine startup failed: {self._error}")

    def run_forever(self):
        """Run MuJoCo physics & OpenGL rendering on the calling/main thread (macOS/Linux/Windows safe)."""
        with self._lock:
            self._stop_evt.clear()
            self._ready_evt.clear()
            self._error = None
            self._thread = None
        self._run_loop()

    def wait_ready(self, timeout=15.0):
        if not self._ready_evt.wait(timeout=timeout):
            raise RuntimeError("SimEngine failed to become ready within timeout")
        if self._error is not None:
            raise RuntimeError(f"SimEngine startup failed: {self._error}")

    def stop(self):
        self._stop_evt.set()
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=5.0)
        with self._lock:
            self._running = False
            if th is not None and not th.is_alive():
                self._thread = None

    def get_health(self):
        with self._lock:
            return {
                "ok": bool(self._running and self._error is None and self._frame_seq > 0),
                "running": bool(self._running),
                "frame_seq": int(self._frame_seq),
                "fps": float(self._state.get("fps", 0.0)),
                "preset": self._scene_config.get("preset", "custom"),
                "seed": int(self._seed),
                "headless": bool(self._headless),
                "error": self._error,
            }

    def get_state(self):
        with self._lock:
            return copy.deepcopy(self._state)

    def get_agent_observation(self):
        """Anti-cheat observation for evaluated agents (never leaks block coords or ground-truth odom)."""
        with self._lock:
            obs = copy.deepcopy(self._agent_obs)
            if not self._expose_vacuum_sensor:
                obs.pop("vacuum_sealed", None)
            return obs

    def get_eval_status(self):
        """Judge-only benchmark status with milestones, success verdict, and full ground-truth state."""
        with self._lock:
            return copy.deepcopy(self._eval_status)

    def get_frame_yuy2(self):
        with self._lock:
            return self._frame_yuy2, int(self._frame_seq), float(self._frame_ts), FP_WIDTH, FP_HEIGHT

    def get_frame_png(self):
        with self._lock:
            return self._frame_png

    def get_view_jpg(self, view):
        v = str(view or "").strip().lower()
        with self._lock:
            if v == "first":
                return self._frame_fp_jpg
            if v == "third":
                self._tp_render_requested = True
                return self._frame_tp_jpg
        raise ValueError(f"unknown view '{view}'; expected 'first' or 'third'")

    def set_cmd_vel(self, vx, wz, ttl_s=0.45):
        vx_c = _clamp(vx, -0.8, 0.8)
        wz_c = _clamp(wz, -3.5, 3.5)
        ttl_c = _clamp(ttl_s, 0.01, 5.0)
        self._cmd_queue.put(("cmd_vel", (vx_c, wz_c, ttl_c), None))
        return {"ok": True, "vx": round(vx_c, 4), "wz": round(wz_c, 4), "ttl_s": round(ttl_c, 3)}

    def set_arm_position(self, x, y, z, wait=False, timeout_s=4.0):
        tx = _clamp(x, 100.0, 300.0)
        ty = _clamp(y, -40.0, 40.0)
        tz = _clamp(z, 0.0, 140.0)
        evt = threading.Event() if wait else None
        res_box = {}
        self._cmd_queue.put(("arm_pos", (tx, ty, tz, res_box), evt))
        if wait and evt is not None:
            completed = evt.wait(timeout=max(0.1, float(timeout_s)))
            with self._lock:
                actual = list(self._state.get("arm_actual_xyz", [tx, ty, tz]))
            if not completed:
                return {
                    "ok": True,
                    "arrived": False,
                    "stalled": True,
                    "stall_reason": "timeout",
                    "arm_cmd_xyz": [round(tx, 2), round(ty, 2), round(tz, 2)],
                    "arm_actual_xyz": actual,
                }
            arrived = bool(res_box.get("arrived", True))
            stalled = bool(res_box.get("stalled", not arrived))
            stall_reason = res_box.get("stall_reason")
            out = {
                "ok": True,
                "arrived": arrived,
                "stalled": stalled,
                "stall_reason": stall_reason,
                "arm_cmd_xyz": [round(tx, 2), round(ty, 2), round(tz, 2)],
                "arm_actual_xyz": actual,
            }
            return out
        return {
            "ok": True,
            "arrived": False,
            "stalled": False,
            "stall_reason": None,
            "arm_cmd_xyz": [round(tx, 2), round(ty, 2), round(tz, 2)],
        }

    def set_pump(self, on):
        evt = threading.Event()
        self._cmd_queue.put(("pump", bool(on), evt))
        evt.wait(timeout=1.5)
        with self._lock:
            return {
                "ok": True,
                "pump_on": bool(self._state.get("pump_on", False)),
                "attached_block": self._state.get("attached_block"),
            }

    def update_scene_config(self, partial_cfg):
        evt = threading.Event()
        res_box = {}
        self._cmd_queue.put(("update_config", (copy.deepcopy(partial_cfg or {}), res_box), evt))
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_state()

    def load_preset(self, preset_name, seed=None):
        if str(preset_name) not in PRESETS:
            raise ValueError(f"unknown preset '{preset_name}'; expected one of {list(PRESETS.keys())}")
        evt = threading.Event()
        res_box = {}
        self._cmd_queue.put(("load_preset", (str(preset_name), seed, res_box), evt))
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_state()

    def reset_scene(self, seed=None):
        evt = threading.Event()
        res_box = {}
        self._cmd_queue.put(("reset_scene", (seed, res_box), evt))
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_state()

    def eval_reset(self, task=None, seed=None, expose_vacuum_sensor=None):
        evt = threading.Event()
        res_box = {}
        self._cmd_queue.put(("eval_reset", (task, seed, expose_vacuum_sensor, res_box), evt))
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_eval_status()

    def batch_add_blocks(self, spec=None):
        evt = threading.Event()
        res_box = {}
        self._cmd_queue.put(("batch_blocks", (copy.deepcopy(spec or {}), res_box), evt))
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_state()

    def randomize_blocks(self, spec=None):
        evt = threading.Event()
        res_box = {}
        self._cmd_queue.put(("randomize_blocks", (copy.deepcopy(spec or {}), res_box), evt))
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_state()

    def set_camera_orbit(self, orbit_cfg):
        evt = threading.Event()
        self._cmd_queue.put(("camera_orbit", copy.deepcopy(orbit_cfg or {}), evt))
        evt.wait(timeout=2.0)
        with self._lock:
            return copy.deepcopy(self._orbit)

    # ------------------------------------------------------------------
    # Dedicated MuJoCo + OpenGL Loop (Main Thread or Background Thread)
    # ------------------------------------------------------------------

    def _run_loop(self):
        ctx = {}
        renderer = _PersistentOffscreenRenderer(
            max_width=TP_WIDTH,
            max_height=TP_HEIGHT,
        )
        ctx["_renderer"] = renderer
        try:
            self._init_context(ctx, self._scene_config, reset_pose=True, reset_episode=True)
            self._render_and_publish(ctx, fps=20.0, force_perceive=True)
            with self._lock:
                self._running = True
            self._ready_evt.set()
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._running = False
            renderer.close()
            self._ready_evt.set()
            return

        substeps_per_frame = 12  # 12 * 0.004s = 0.048s (~20.8 Hz render, 250 Hz physics)
        last_render_t = time.monotonic()
        fps_ema = 20.0

        try:
            while not self._stop_evt.is_set():
                t0 = time.monotonic()
                force_render, post_render_evts = self._drain_commands(ctx)

                dt_step = float(ctx["model"].opt.timestep)
                for _ in range(substeps_per_frame):
                    if self._step_physics(ctx, dt_step):
                        force_render = True

                now = time.monotonic()
                dt_wall = max(1e-4, now - last_render_t)
                if force_render or dt_wall >= 0.046:
                    inst_fps = 1.0 / dt_wall
                    fps_ema = 0.8 * fps_ema + 0.2 * min(60.0, inst_fps)
                    last_render_t = now
                    self._render_and_publish(ctx, fps=fps_ema, force_perceive=force_render)
                    for evt in post_render_evts:
                        evt.set()
                    for evt, res_box, status_info in ctx.pop("arm_ready_evts", []):
                        res_box.update(status_info)
                        evt.set()
                elif post_render_evts:
                    for evt in post_render_evts:
                        evt.set()

                elapsed = time.monotonic() - t0
                target_period = substeps_per_frame * dt_step
                sleep_s = target_period - elapsed
                if sleep_s > 0.001:
                    self._stop_evt.wait(min(sleep_s, 0.02))
        except Exception as exc:
            with self._lock:
                self._error = str(exc)
                self._running = False
        finally:
            renderer.close()
            ctx.clear()
            gc.collect()
            with self._lock:
                self._running = False

    def _cup_local_m(self, ctx):
        data = ctx["data"]
        p_car = data.xpos[ctx["car_base_id"]]
        R_car = data.xmat[ctx["car_base_id"]].reshape(3, 3)
        p_cup = data.site_xpos[ctx["cup_site_id"]]
        return R_car.T @ (p_cup - p_car)

    def _init_eval_tracker(self, cfg):
        preset = str(cfg.get("preset") or "custom")
        blocks = cfg.get("blocks") or []
        targets = cfg.get("targets") or []
        target_block = "red_block" if any(b["name"] == "red_block" for b in blocks) else (
            blocks[0]["name"] if blocks else None
        )
        base_block = "yellow_block" if any(b["name"] == "yellow_block" for b in blocks) else None
        target_zone = targets[0]["name"] if targets else None
        return {
            "task": preset,
            "target_block": target_block,
            "base_block": base_block,
            "target_zone": target_zone,
            "reached_approach": False,
            "cup_aligned_contact": False,
            "lifted_40mm": False,
            "hold_time_s": 0.0,
            "settle_time_s": 0.0,
            "placed_or_stacked": False,
            "success": False,
            "stage_score": 0,
            "reason": "in_progress",
            "oob_blocks": set(),
            "in_collision_prev": False,
        }

    def _init_context(self, ctx, cfg, reset_pose=True, prev_car_pose=None, prev_arm_m=None, reset_episode=True):
        renderer = ctx.get("_renderer")
        prev_action_count = 0 if reset_episode else int(ctx.get("action_count", 0))
        prev_collision_count = 0 if reset_episode else int(ctx.get("collision_count", 0))
        prev_oob_count = 0 if reset_episode else int(ctx.get("oob_count", 0))
        prev_eval = None if reset_episode else ctx.get("eval")
        prev_rebuild_n = int(ctx.get("_rebuild_count", 0)) + 1

        # Release old MjModel/MjData references before building new ones
        for k in ("model", "data", "ids", "blocks", "targets"):
            ctx.pop(k, None)

        xml = build_mjcf(cfg)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        data.time = 0.0

        ids = _resolve_sim_ids(model)
        if not reset_pose and prev_car_pose is not None:
            n_copy = min(ids["n_robot_qpos"], len(prev_car_pose))
            data.qpos[:n_copy] = list(prev_car_pose[:n_copy])
        for aid, qadr in zip(ids["car_act"] + ids["arm_act"], ids["car_qpos"] + ids["arm_qpos"]):
            data.ctrl[aid] = data.qpos[qadr]
        _sync_fourbar_visual_links(model, data, ids=ids)
        _apply_matte_texture_grain(model, cfg)

        if renderer is not None:
            renderer.bind_model(model, ids["cam_id"])

        opt_fp = mujoco.MjvOption()
        opt_fp.geomgroup[3] = 0
        opt_tp = mujoco.MjvOption()
        opt_tp.geomgroup[:] = 1

        blocks = []
        block_gids = set()
        for idx, b in enumerate(cfg["blocks"]):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"block_{idx}")
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_block_{idx}")
            eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"suction_weld_{idx}")
            jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j_block_{idx}")
            dof_adr = int(model.jnt_dofadr[jnt_id]) if jnt_id >= 0 else -1
            if geom_id >= 0:
                block_gids.add(int(geom_id))
            L_mm, W_mm, H_mm = b["size_mm"]
            blocks.append({
                "idx": idx,
                "name": b["name"],
                "color": b["color"],
                "size_mm": list(b["size_mm"]),
                "size_m": (L_mm / 1000.0, W_mm / 1000.0, H_mm / 1000.0),
                "body_id": body_id,
                "geom_id": int(geom_id),
                "eq_id": eq_id,
                "dof_adr": dof_adr,
            })

        targets = []
        for idx, t in enumerate(cfg.get("targets") or []):
            L_mm, W_mm, H_mm = t["size_mm"]
            targets.append({
                "idx": idx,
                "name": t["name"],
                "kind": t["kind"],
                "pos_m": list(t["pos_m"]),
                "size_mm": list(t["size_mm"]),
                "size_m": (L_mm / 1000.0, W_mm / 1000.0, H_mm / 1000.0),
                "wall_m": float(t.get("wall_mm", 6.0)) / 1000.0,
                "yaw_deg": float(t.get("yaw_deg", 0.0)),
                "color": t["color"],
            })

        mjv_cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, mjv_cam)
        mjv_cam.type = mujoco.mjtCamera.mjCAMERA_FREE

        if reset_pose or prev_arm_m is None:
            arm_init_cmd = [float(v) for v in cfg["car"]["arm_xyz"]]
            z_drift_deg = float((cfg.get("noise") or {}).get("arm_z_drift_deg", 0.0))
            arm_init_m = np.array(
                apply_z_drift_to_local_m(arm_cmd_to_local_m(arm_init_cmd), drift_deg=z_drift_deg),
                dtype=np.float64,
            )
        else:
            arm_init_m = np.array(prev_arm_m, dtype=np.float64)
            arm_init_cmd = local_m_to_arm_cmd(arm_init_m)

        ctx.clear()
        ctx.update({
            "_renderer": renderer,
            "_rebuild_count": prev_rebuild_n,
            "cfg": copy.deepcopy(cfg),
            "model": model,
            "data": data,
            "opt_fp": opt_fp,
            "opt_tp": opt_tp,
            "mjv_cam": mjv_cam,
            "ids": ids,
            "n_robot_qpos": ids["n_robot_qpos"],
            "car_base_id": ids["car_base_id"],
            "arm_ee_id": ids["arm_ee_id"],
            "cup_plunger_id": ids["cup_plunger_id"],
            "cam_head_id": ids["cam_head_id"],
            "cup_site_id": ids["cup_site_id"],
            "cam_id": ids["cam_id"],
            "blocks": blocks,
            "block_gids": block_gids,
            "targets": targets,
            "car_target": np.array(data.qpos[ids["car_qpos"]], dtype=np.float64),
            "arm_cmd_xyz": [float(v) for v in arm_init_cmd],
            "arm_eff_cmd_xyz": [float(v) for v in arm_init_cmd],
            "arm_z_eff_mm": float(arm_init_m[2]) * 1000.0,
            "arm_curr_m": arm_init_m.copy(),
            "arm_goal_m": arm_init_m.copy(),
            "arm_waiters": [],
            "arm_slew_done_sim_t": float(data.time),
            "arm_stalled": False,
            "arm_stall_reason": None,
            "pump_on": False,
            "attached_idx": None,
            "attached_block": None,
            "attach_local_p": None,
            "attach_stress_steps": 0,
            "vel_active": False,
            "vel_start_sim_t": 0.0,
            "cmd_vel_end_sim_t": 0.0,
            "vel_settle_end_sim_t": 0.0,
            "action_count": prev_action_count,
            "collision_count": prev_collision_count,
            "oob_count": prev_oob_count,
            "eval": self._init_eval_tracker(cfg) if (reset_episode or prev_eval is None) else prev_eval,
            "last_perceive_t": 0.0,
            "perceive_cup": {
                "status": "DISABLED" if not self._enable_perceive_overlay else "OUT_OF_VIEW",
                "mouth_px": None,
                "nut_bbox_px": None,
                "cam_xyz_mm": None,
            },
        })
        if reset_pose:
            self._cmd_vx = 0.0
            self._cmd_wz = 0.0
        if prev_rebuild_n % 4 == 0:
            gc.collect()

    def _drain_commands(self, ctx):
        force_render = False
        post_render_evts = []
        while True:
            try:
                kind, payload, evt = self._cmd_queue.get_nowait()
            except queue.Empty:
                break

            try:
                if kind == "cmd_vel":
                    vx, wz, ttl_s = payload
                    was_active = bool(ctx["vel_active"])
                    sim_now = float(ctx["data"].time)
                    self._cmd_vx = vx
                    self._cmd_wz = wz
                    is_nonzero = abs(vx) > 1e-6 or abs(wz) > 1e-6
                    ctx["vel_active"] = is_nonzero
                    if is_nonzero:
                        ctx["action_count"] += 1
                        if not was_active:
                            ctx["vel_start_sim_t"] = sim_now
                        ctx["cmd_vel_end_sim_t"] = sim_now + float(ttl_s)
                        ctx["vel_settle_end_sim_t"] = ctx["cmd_vel_end_sim_t"] + 0.16
                    else:
                        ctx["cmd_vel_end_sim_t"] = sim_now
                        ctx["vel_settle_end_sim_t"] = sim_now
                        ctx["car_target"][:] = ctx["data"].qpos[ctx["ids"]["car_qpos"]]

                elif kind == "arm_pos":
                    tx, ty, tz, res_box = payload
                    ctx["action_count"] += 1
                    noisy_xyz = self._apply_arm_noise_and_deadband(ctx, [tx, ty, tz])
                    ctx["arm_cmd_xyz"] = [round(tx, 2), round(ty, 2), round(tz, 2)]
                    z_drift_deg = float((ctx["cfg"].get("noise") or {}).get("arm_z_drift_deg", 0.0))
                    ctx["arm_goal_m"][:] = apply_z_drift_to_local_m(
                        arm_cmd_to_local_m(noisy_xyz), drift_deg=z_drift_deg
                    )
                    ctx["arm_slew_done_sim_t"] = None
                    if evt is not None:
                        ctx["arm_waiters"].append((evt, res_box, float(ctx["data"].time)))

                elif kind == "pump":
                    on = bool(payload)
                    ctx["action_count"] += 1
                    ctx["pump_on"] = on
                    if not on:
                        self._detach_suction(ctx)
                    else:
                        self._try_attach_suction(ctx)
                    force_render = True
                    if evt is not None:
                        post_render_evts.append(evt)

                elif kind == "update_config":
                    partial, res_box = payload
                    force_render = self._handle_update_config(ctx, partial, res_box) or force_render
                    if evt is not None:
                        post_render_evts.append(evt)

                elif kind == "load_preset":
                    preset_name, seed, res_box = payload
                    try:
                        if seed is not None:
                            self._seed = int(seed)
                        self._rng = np.random.default_rng(self._seed)
                        new_cfg = get_preset(preset_name, seed=self._seed)
                        self._base_scene_config = copy.deepcopy(new_cfg)
                        self._scene_config = copy.deepcopy(new_cfg)
                        self._init_context(ctx, new_cfg, reset_pose=True, reset_episode=True)
                        force_render = True
                    except Exception as exc:
                        res_box["error"] = str(exc)
                    if evt is not None:
                        post_render_evts.append(evt)

                elif kind == "reset_scene":
                    seed, res_box = payload
                    try:
                        if seed is not None:
                            self._seed = int(seed)
                            base_preset = str(self._base_scene_config.get("preset") or "")
                            if base_preset in PRESETS:
                                refreshed = get_preset(base_preset, seed=self._seed)
                                # Preserve explicit camera_pitch_deg override on base config if customized
                                if "camera_pitch_deg" in self._base_scene_config:
                                    refreshed["camera_pitch_deg"] = self._base_scene_config["camera_pitch_deg"]
                                self._base_scene_config = copy.deepcopy(refreshed)
                        self._rng = np.random.default_rng(self._seed)
                        self._scene_config = copy.deepcopy(self._base_scene_config)
                        self._init_context(ctx, self._base_scene_config, reset_pose=True, reset_episode=True)
                        force_render = True
                    except Exception as exc:
                        res_box["error"] = str(exc)
                    if evt is not None:
                        post_render_evts.append(evt)

                elif kind == "eval_reset":
                    task, seed, expose_vac, res_box = payload
                    try:
                        if expose_vac is not None:
                            self._expose_vacuum_sensor = bool(expose_vac)
                        if seed is not None:
                            self._seed = int(seed)
                        self._rng = np.random.default_rng(self._seed)
                        target_preset = str(task).strip() if task else str(self._base_scene_config.get("preset") or "bench_l1_arm_pick")
                        if target_preset not in PRESETS:
                            raise ValueError(f"unknown task/preset '{target_preset}'; expected one of {list(PRESETS.keys())}")
                        new_cfg = get_preset(target_preset, seed=self._seed)
                        self._base_scene_config = copy.deepcopy(new_cfg)
                        self._scene_config = copy.deepcopy(new_cfg)
                        self._init_context(ctx, new_cfg, reset_pose=True, reset_episode=True)
                        force_render = True
                    except Exception as exc:
                        res_box["error"] = str(exc)
                    if evt is not None:
                        post_render_evts.append(evt)

                elif kind == "batch_blocks":
                    spec, res_box = payload
                    try:
                        opts = dict(spec or {})
                        if "min_gap_m" not in opts and "min_gap_mm" in opts:
                            opts["min_gap_m"] = float(opts.pop("min_gap_mm")) / 1000.0
                        else:
                            opts.pop("min_gap_mm", None)
                        allowed = {
                            "count", "prefix", "color", "size_mm", "mass", "roughness",
                            "groups", "mode", "replace", "pos_m", "stack_on",
                            "x_min", "x_max", "y_min", "y_max", "yaw_min", "yaw_max",
                            "yaw_deg", "min_gap_m", "allow_stack", "seed",
                        }
                        if "layout" in opts and "mode" not in opts:
                            opts["mode"] = opts["layout"]
                        if "specs" in opts and "groups" not in opts:
                            opts["groups"] = opts["specs"]
                        kw = {k: v for k, v in opts.items() if k in allowed}
                        new_blocks = generate_batch_blocks(ctx["cfg"].get("blocks") or [], **kw)
                        force_render = self._handle_update_config(ctx, {"blocks": new_blocks}, res_box) or force_render
                    except Exception as exc:
                        res_box["error"] = str(exc)
                    if evt is not None:
                        post_render_evts.append(evt)

                elif kind == "randomize_blocks":
                    spec, res_box = payload
                    try:
                        opts = dict(spec or {})
                        if "min_gap_m" not in opts and "min_gap_mm" in opts:
                            opts["min_gap_m"] = float(opts.pop("min_gap_mm")) / 1000.0
                        else:
                            opts.pop("min_gap_mm", None)
                        allowed = {
                            "x_min", "x_max", "y_min", "y_max", "yaw_min", "yaw_max",
                            "min_gap_m", "allow_stack", "seed",
                        }
                        kw = {k: v for k, v in opts.items() if k in allowed}
                        new_blocks = randomize_blocks_in_range(ctx["cfg"].get("blocks") or [], **kw)
                        force_render = self._handle_update_config(ctx, {"blocks": new_blocks}, res_box) or force_render
                    except Exception as exc:
                        res_box["error"] = str(exc)
                    if evt is not None:
                        post_render_evts.append(evt)

                elif kind == "camera_orbit":
                    self._apply_orbit_update(payload)
                    self._tp_render_requested = True
                    force_render = True
                    if evt is not None:
                        post_render_evts.append(evt)
            except Exception:
                if evt is not None:
                    evt.set()
        return force_render, post_render_evts

    def _apply_arm_noise_and_deadband(self, ctx, cmd_xyz):
        noise_cfg = ctx["cfg"].get("noise") or {}
        deadband_mm = float(noise_cfg.get("arm_deadband_mm", 0.0))
        backlash_mm = float(noise_cfg.get("arm_z_backlash_mm", 0.0))
        noise_mm = float(noise_cfg.get("arm_noise_mm", 0.0))

        prev_eff = ctx.get("arm_eff_cmd_xyz") or ctx["arm_cmd_xyz"]
        eff = [float(cmd_xyz[0]), float(cmd_xyz[1]), float(cmd_xyz[2])]

        # 1. Mechanical Z-axis directional backlash (gear play operator)
        if backlash_mm > 0.0:
            z_cmd_mm = max(0.0, (eff[2] - ARM_Z_REF) * ARM_Z_SCALE * 1000.0)
            z_eff_mm = float(ctx.get("arm_z_eff_mm", z_cmd_mm))
            half_lash = 0.5 * backlash_mm
            if z_cmd_mm > z_eff_mm + half_lash:
                z_eff_mm = z_cmd_mm - half_lash
            elif z_cmd_mm < z_eff_mm - half_lash:
                z_eff_mm = z_cmd_mm + half_lash
            ctx["arm_z_eff_mm"] = z_eff_mm
            eff[2] = ARM_Z_REF + z_eff_mm / (ARM_Z_SCALE * 1000.0)
        else:
            ctx["arm_z_eff_mm"] = max(0.0, (eff[2] - ARM_Z_REF) * ARM_Z_SCALE * 1000.0)

        # 2. Per-axis servo deadband
        if deadband_mm > 0.0:
            scales = (1.0, ARM_Y_SCALE * 1000.0, ARM_Z_SCALE * 1000.0)
            for i in range(3):
                if abs(eff[i] - prev_eff[i]) * scales[i] < deadband_mm:
                    eff[i] = float(prev_eff[i])
        ctx["arm_eff_cmd_xyz"] = list(eff)

        # 3. Servo placement noise (real-car 3~5 mm spread when enabled)
        if noise_mm > 0.0:
            eff[0] += float(self._rng.normal(0.0, noise_mm * 0.72))
            eff[1] += float(self._rng.normal(0.0, (noise_mm * 0.72) / (ARM_Y_SCALE * 1000.0)))
            eff[2] += float(self._rng.normal(0.0, (noise_mm * 0.55) / (ARM_Z_SCALE * 1000.0)))
        eff[0] = _clamp(eff[0], 100.0, 300.0)
        eff[1] = _clamp(eff[1], -40.0, 40.0)
        eff[2] = _clamp(eff[2], 0.0, 140.0)
        return eff

    def _handle_update_config(self, ctx, partial, res_box):
        try:
            old_cfg = ctx["cfg"]
            new_cfg = normalize_scene_config(partial, base=old_cfg)
        except Exception as exc:
            res_box["error"] = str(exc)
            return False

        self._scene_config = copy.deepcopy(new_cfg)
        changed_keys = {
            k for k in ("camera_pitch_deg", "floor", "wall", "lighting", "car", "blocks", "targets", "noise", "preset")
            if new_cfg.get(k) != old_cfg.get(k)
        }
        if not changed_keys:
            return False

        # Fast path 1: noise only
        if changed_keys <= {"noise"}:
            ctx["cfg"] = copy.deepcopy(new_cfg)
            return True

        # Fast path 2: camera_pitch_deg (and optionally noise) in-place
        if changed_keys <= {"camera_pitch_deg", "noise"}:
            ctx["cfg"] = copy.deepcopy(new_cfg)
            model = ctx["model"]
            data = ctx["data"]
            pitch = new_cfg["camera_pitch_deg"]
            model.cam_quat[ctx["cam_id"]] = camera_quat_for_pitch(pitch)
            model.body_quat[ctx["cam_head_id"]] = cam_head_quat_for_pitch(pitch)
            mujoco.mj_forward(model, data)
            return True

        # Full MJCF rebuild (reusing persistent GLContext/MjrContext)
        preserve_car = "car" not in partial and "preset" not in partial
        prev_car = tuple(float(v) for v in ctx["data"].qpos[:ctx["n_robot_qpos"]]) if preserve_car else None
        prev_arm_m = self._cup_local_m(ctx) if preserve_car else None
        self._init_context(
            ctx,
            new_cfg,
            reset_pose=not preserve_car,
            prev_car_pose=prev_car,
            prev_arm_m=prev_arm_m,
            reset_episode=False,
        )
        return True

    def _apply_orbit_update(self, cfg):
        if not isinstance(cfg, dict):
            return
        preset = cfg.get("preset")
        if preset in ORBIT_PRESETS:
            p = ORBIT_PRESETS[preset]
            self._orbit["preset"] = preset
            self._orbit["azimuth"] = p["azimuth"]
            self._orbit["elevation"] = p["elevation"]
            self._orbit["distance"] = p["distance"]
            self._orbit["lookat"] = list(p["lookat"])
        if "azimuth" in cfg:
            self._orbit["azimuth"] = float(cfg["azimuth"])
            self._orbit["preset"] = "custom"
        if "elevation" in cfg:
            self._orbit["elevation"] = _clamp(cfg["elevation"], -89.0, 20.0)
            self._orbit["preset"] = "custom"
        if "distance" in cfg:
            self._orbit["distance"] = _clamp(cfg["distance"], 0.25, 3.5)
        if "d_azimuth" in cfg:
            self._orbit["azimuth"] = float(self._orbit["azimuth"]) + float(cfg["d_azimuth"])
            self._orbit["preset"] = "custom"
        if "d_elevation" in cfg:
            self._orbit["elevation"] = _clamp(float(self._orbit["elevation"]) + float(cfg["d_elevation"]), -89.0, 20.0)
            self._orbit["preset"] = "custom"
        if "d_distance" in cfg:
            self._orbit["distance"] = _clamp(float(self._orbit["distance"]) + float(cfg["d_distance"]), 0.25, 3.5)
        if isinstance(cfg.get("lookat"), (list, tuple)) and len(cfg["lookat"]) == 3:
            self._orbit["lookat"] = [float(v) for v in cfg["lookat"]]
            self._orbit["preset"] = "custom"
        if "follow_car" in cfg:
            self._orbit["follow_car"] = bool(cfg["follow_car"])
        if "pan_dx" in cfg or "pan_dy" in cfg:
            pan_dx = float(cfg.get("pan_dx", 0.0))
            pan_dy = float(cfg.get("pan_dy", 0.0))
            az = math.radians(float(self._orbit["azimuth"]))
            lx, ly, lz = self._orbit["lookat"]
            lx += (-math.sin(az)) * pan_dx + (-math.cos(az)) * pan_dy
            ly += (math.cos(az)) * pan_dx + (-math.sin(az)) * pan_dy
            self._orbit["lookat"] = [round(lx, 4), round(ly, 4), round(lz, 4)]

    def _scan_contacts(self, ctx):
        """Inspect active MuJoCo contacts for arm-chassis, arm-wall, and car-wall hits."""
        data = ctx["data"]
        ids = ctx["ids"]
        arm_gids = ids["arm_collider_gids"]
        chassis_gid = ids["chassis_gid"]
        wall_gid = ids["wall_gid"]
        table_gid = ids["table_gid"]
        block_gids = ctx["block_gids"]

        arm_hit_chassis = False
        arm_hit_wall = False
        arm_hit_table = False
        arm_hit_block = False
        car_hit_wall = False

        for i in range(int(data.ncon)):
            con = data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            pair = (g1, g2)
            if (g1 in arm_gids and g2 == chassis_gid) or (g2 in arm_gids and g1 == chassis_gid):
                arm_hit_chassis = True
            if (g1 in arm_gids and g2 == wall_gid) or (g2 in arm_gids and g1 == wall_gid):
                arm_hit_wall = True
            if (g1 in arm_gids and g2 == table_gid) or (g2 in arm_gids and g1 == table_gid):
                arm_hit_table = True
            if (g1 in arm_gids and g2 in block_gids) or (g2 in arm_gids and g1 in block_gids):
                arm_hit_block = True
            if (chassis_gid in pair) and (wall_gid in pair):
                car_hit_wall = True
        return arm_hit_chassis, arm_hit_wall, arm_hit_table, arm_hit_block, car_hit_wall

    def _update_eval_metrics(self, ctx, dt, abnormal_collision):
        """Continuously update benchmark stage milestones, OOB, and collision counters."""
        data = ctx["data"]
        ev = ctx["eval"]

        if abnormal_collision and not ev["in_collision_prev"]:
            ctx["collision_count"] += 1
        ev["in_collision_prev"] = bool(abnormal_collision)

        # Out-of-bounds tracking
        for b in ctx["blocks"]:
            pos = data.xpos[b["body_id"]]
            if float(pos[2]) < -0.02 or abs(float(pos[0])) > 1.35 or abs(float(pos[1])) > 1.15:
                if b["name"] not in ev["oob_blocks"]:
                    ev["oob_blocks"].add(b["name"])
                    ctx["oob_count"] += 1

        task = ev["task"]
        blocks_by_name = {b["name"]: b for b in ctx["blocks"]}
        t_blk = blocks_by_name.get(ev["target_block"])
        if t_blk is None:
            return

        bid = t_blk["body_id"]
        p_blk = data.xpos[bid]
        R_blk = data.xmat[bid].reshape(3, 3)
        t_axis, t_sign, t_hh, t_hu, t_hv, t_align, t_u, t_v, t_world_hz = block_upward_face(R_blk, t_blk["size_m"])
        bottom_z = float(p_blk[2]) - t_world_hz

        # Stage 1 (25): target block inside car-local reachable zone
        p_car = data.xpos[ctx["car_base_id"]]
        R_car = data.xmat[ctx["car_base_id"]].reshape(3, 3)
        blk_in_car = R_car.T @ (p_blk - p_car)
        if 0.11 <= float(blk_in_car[0]) <= 0.255 and abs(float(blk_in_car[1])) <= 0.055:
            ev["reached_approach"] = True

        # Stage 2 (50): cup aligned & touching any upward flat face of target block (or attached)
        p_cup = data.site_xpos[ctx["cup_site_id"]]
        loc_cup = R_blk.T @ (p_cup - p_blk)
        dz_cup = t_sign * float(loc_cup[t_axis]) - t_hh
        cov = compute_cup_top_coverage(float(loc_cup[t_u]), float(loc_cup[t_v]), t_hu, t_hv)
        if ctx["attached_block"] == t_blk["name"] or (t_align >= 0.96 and cov >= 0.80 and -0.005 <= dz_cup <= 0.004):
            ev["cup_aligned_contact"] = True

        # Stage 3 (75): target block lifted >= 40 mm off tabletop
        if bottom_z >= 0.040:
            ev["lifted_40mm"] = True
            ev["hold_time_s"] += dt
        else:
            if not ev["success"]:
                ev["hold_time_s"] = 0.0

        # Stage 4 (100): task-specific strict success geometry
        dof = t_blk["dof_adr"]
        blk_speed = float(np.linalg.norm(data.qvel[dof : dof + 3])) if dof >= 0 else 0.0
        upright = t_align >= 0.94

        if task in ("bench_l1_arm_pick", "bench_l2_approach_pick", "bench_l4_search_noisy"):
            if bottom_z >= 0.040 and ev["hold_time_s"] >= 0.5:
                ev["placed_or_stacked"] = True
                ev["success"] = True
                ev["reason"] = "lifted_and_held_40mm"

        elif task == "bench_l3_color_place":
            t_zone = next((t for t in ctx["targets"] if t["name"] == ev["target_zone"]), None)
            if t_zone is not None:
                zx, zy = t_zone["pos_m"]
                z_yaw = math.radians(t_zone["yaw_deg"])
                cz, sz = math.cos(-z_yaw), math.sin(-z_yaw)
                dx, dy = float(p_blk[0]) - zx, float(p_blk[1]) - zy
                lx = cz * dx - sz * dy
                ly = sz * dx + cz * dy
                zL, zW, _ = t_zone["size_m"]
                margin = t_zone["wall_m"] if t_zone["kind"] == "bowl" else 0.0
                inside_zone = (abs(lx) <= max(0.01, 0.5 * zL - margin)) and (abs(ly) <= max(0.01, 0.5 * zW - margin))
                other_inside = False
                for ob in ctx["blocks"]:
                    if ob["name"] == t_blk["name"]:
                        continue
                    op = data.xpos[ob["body_id"]]
                    odx, ody = float(op[0]) - zx, float(op[1]) - zy
                    olx = cz * odx - sz * ody
                    oly = sz * odx + cz * ody
                    if abs(olx) <= 0.5 * zL and abs(oly) <= 0.5 * zW:
                        other_inside = True
                        break
                released = (not ctx["pump_on"]) and (ctx["attached_block"] is None)
                if inside_zone and upright and bottom_z <= 0.015 and released and blk_speed < 0.015 and not other_inside:
                    ev["settle_time_s"] += dt
                    if ev["settle_time_s"] >= 0.3:
                        ev["placed_or_stacked"] = True
                        ev["success"] = True
                        ev["reason"] = "placed_in_target_zone"
                else:
                    if not ev["success"]:
                        ev["settle_time_s"] = 0.0

        elif task == "bench_l5_stack_blocks":
            b_blk = blocks_by_name.get(ev["base_block"])
            if b_blk is not None:
                p_base = data.xpos[b_blk["body_id"]]
                R_base = data.xmat[b_blk["body_id"]].reshape(3, 3)
                _, _, _, b_hu, b_hv, b_align, _, _, b_world_hz = block_upward_face(R_base, b_blk["size_m"])
                base_bottom_z = float(p_base[2]) - b_world_hz
                base_top_z = float(p_base[2]) + b_world_hz
                base_upright = b_align >= 0.95
                bdof = b_blk["dof_adr"]
                base_speed = float(np.linalg.norm(data.qvel[bdof : bdof + 3])) if bdof >= 0 else 0.0
                horiz_off = float(np.hypot(float(p_blk[0]) - float(p_base[0]), float(p_blk[1]) - float(p_base[1])))
                released = (not ctx["pump_on"]) and (ctx["attached_block"] is None)
                stacked_geom = (
                    upright
                    and base_upright
                    and base_bottom_z <= 0.005
                    and abs(bottom_z - base_top_z) <= 0.006
                    and horiz_off <= min(b_hu, b_hv)
                    and released
                    and blk_speed < 0.015
                    and base_speed < 0.015
                )
                if stacked_geom:
                    ev["settle_time_s"] += dt
                    if ev["settle_time_s"] >= 0.5:
                        ev["placed_or_stacked"] = True
                        ev["success"] = True
                        ev["reason"] = "stacked_stably"
                else:
                    if not ev["success"]:
                        ev["settle_time_s"] = 0.0
        else:
            if bottom_z >= 0.040 and ev["hold_time_s"] >= 0.5:
                ev["placed_or_stacked"] = True
                ev["success"] = True
                ev["reason"] = "lifted_and_held_40mm"

        score = 0
        if ev["reached_approach"]:
            score = 25
        if ev["cup_aligned_contact"]:
            score = 50
        if ev["lifted_40mm"]:
            score = 75
        if ev["success"]:
            score = 100
        ev["stage_score"] = max(ev["stage_score"], score)
        if not ev["success"]:
            if ev["lifted_40mm"]:
                ev["reason"] = "lifted_40mm"
            elif ev["cup_aligned_contact"]:
                ev["reason"] = "cup_contact_aligned"
            elif ev["reached_approach"]:
                ev["reason"] = "approached_reachable_zone"
            else:
                ev["reason"] = "in_progress"

    def _step_physics(self, ctx, dt):
        model = ctx["model"]
        data = ctx["data"]
        ids = ctx["ids"]
        car_qpos = ids["car_qpos"]
        car_dof = ids["car_dof"]
        car_act = ids["car_act"]
        arm_act = ids["arm_act"]
        arm_motion_dof = ids["arm_motion_dof"]
        sim_now = float(data.time)

        # 1. Chassis velocity integration strictly in MuJoCo simulation time (FPS-independent!)
        if ctx["vel_active"]:
            if sim_now < float(ctx["cmd_vel_end_sim_t"]):
                noise_cfg = ctx["cfg"].get("noise") or {}
                slip = float(noise_cfg.get("chassis_slip", 0.0))
                deadband_s = float(noise_cfg.get("chassis_deadband_s", 0.0))
                yaw_drift = float(noise_cfg.get("chassis_yaw_drift", 0.0))
                vx = self._cmd_vx
                wz = self._cmd_wz
                if deadband_s > 0.0 and (sim_now - float(ctx.get("vel_start_sim_t", 0.0))) < deadband_s:
                    vx = 0.0
                    wz = 0.0
                else:
                    if slip > 0.0:
                        vx *= max(0.2, 1.0 - 0.5 * slip + float(self._rng.normal(0.0, 0.25 * slip)))
                        wz *= max(0.2, 1.0 - 0.35 * slip + float(self._rng.normal(0.0, 0.25 * slip)))
                    if abs(yaw_drift) > 1e-6 and abs(vx) > 1e-4:
                        wz += yaw_drift * vx + float(self._rng.normal(0.0, abs(yaw_drift) * 0.25 * abs(vx)))
                yaw = float(data.qpos[car_qpos[2]])
                ctx["car_target"][0] += vx * math.cos(yaw) * dt
                ctx["car_target"][1] += vx * math.sin(yaw) * dt
                ctx["car_target"][2] += wz * dt
                cx_cur = float(data.qpos[car_qpos[0]])
                cy_cur = float(data.qpos[car_qpos[1]])
                ctx["car_target"][0] = _clamp(ctx["car_target"][0], cx_cur - 0.06, cx_cur + 0.06)
                ctx["car_target"][1] = _clamp(ctx["car_target"][1], cy_cur - 0.06, cy_cur + 0.06)
            else:
                ctx["vel_active"] = False
                self._cmd_vx = 0.0
                self._cmd_wz = 0.0
                # Hold integrated car_target briefly until vel_settle_end_sim_t so PD finishes tracking v*ttl_s
        elif sim_now >= float(ctx.get("vel_settle_end_sim_t", 0.0)):
            if (
                abs(float(data.qvel[car_dof[0]])) > 0.003
                or abs(float(data.qvel[car_dof[1]])) > 0.003
                or abs(float(data.qvel[car_dof[2]])) > 0.006
            ):
                ctx["car_target"][:] = data.qpos[car_qpos]

        data.ctrl[car_act] = ctx["car_target"]

        # 2. Smooth task-space arm trajectory (~140 mm/s) -> analytical 3-DOF IK + parallel wrist
        max_step = 0.140 * dt
        diff = ctx["arm_goal_m"] - ctx["arm_curr_m"]
        dist = float(np.linalg.norm(diff))
        if dist > max_step and dist > 1e-9:
            ctx["arm_curr_m"] += diff * (max_step / dist)
            ctx["arm_slew_done_sim_t"] = None
        else:
            ctx["arm_curr_m"][:] = ctx["arm_goal_m"]
            if ctx["arm_slew_done_sim_t"] is None:
                ctx["arm_slew_done_sim_t"] = sim_now
        data.ctrl[arm_act] = arm_local_m_to_turret_rz(ctx["arm_curr_m"])

        # 3. Step MuJoCo and sync visual 4-bar upper/forearm linkage & spring coils
        mujoco.mj_step(model, data)
        _sync_fourbar_visual_links(model, data, ids=ids)
        sim_after = float(data.time)

        # 4. Contact scan + suction attachment / violent-impact detach
        arm_hit_chassis, arm_hit_wall, arm_hit_table, arm_hit_block, car_hit_wall = self._scan_contacts(ctx)
        if car_hit_wall:
            ctx["car_target"][0] = float(data.qpos[car_qpos[0]])
            ctx["car_target"][1] = float(data.qpos[car_qpos[1]])

        if ctx["pump_on"] and ctx["attached_idx"] is None:
            self._try_attach_suction(ctx)
        elif ctx["attached_idx"] is not None:
            blk = ctx["blocks"][ctx["attached_idx"]]
            p_blk = data.xpos[blk["body_id"]]
            R_blk = data.xmat[blk["body_id"]].reshape(3, 3)
            p_cup = data.site_xpos[ctx["cup_site_id"]]
            attach_local = ctx.get("attach_local_p")
            if attach_local is not None:
                expected_p = p_blk + R_blk @ attach_local
                sep_m = float(np.linalg.norm(p_cup - expected_p))
            else:
                sep_m = 0.0
            _, _, _, _, _, blk_align, _, _, _ = block_upward_face(R_blk, blk["size_m"])
            if sep_m > 0.014 or blk_align < 0.72:
                ctx["attach_stress_steps"] = int(ctx.get("attach_stress_steps", 0)) + 1
                if ctx["attach_stress_steps"] >= 5:
                    self._detach_suction(ctx)
                    ctx["collision_count"] += 1
            else:
                ctx["attach_stress_steps"] = 0

        abnormal_collision = arm_hit_chassis or arm_hit_wall or car_hit_wall
        self._update_eval_metrics(ctx, dt, abnormal_collision)

        # 5. Honest arm convergence / stall reporting (never lie arrived=True when jammed into chassis/wall)
        if ctx["arm_waiters"] and ctx["arm_slew_done_sim_t"] is not None:
            cup_local = self._cup_local_m(ctx)
            delta_vec = cup_local - ctx["arm_goal_m"]
            pos_err = float(np.linalg.norm(delta_vec))
            xy_err = float(math.hypot(float(delta_vec[0]), float(delta_vec[1])))
            z_err = abs(float(delta_vec[2]))
            qvel_norm = float(np.linalg.norm(data.qvel[arm_motion_dof]))
            q_spring = max(0.0, float(data.qpos[ids["jnt_qpos"]["cup_spring"]]))
            settled_after = sim_after - float(ctx["arm_slew_done_sim_t"])

            converged = (not arm_hit_chassis) and (not arm_hit_wall) and (pos_err < 0.0022) and (qvel_norm < 0.025) and (settled_after >= 0.024)
            block_press_ok = (
                (not arm_hit_chassis)
                and (not arm_hit_wall)
                and arm_hit_block
                and (xy_err < 0.006)
                and (q_spring > 0.0005)
                and (z_err <= 0.016)
                and (qvel_norm < 0.022)
                and (settled_after >= 0.20)
            )
            stalled_on_contact = (qvel_norm < 0.022) and (settled_after >= 0.28)

            if converged or block_press_ok or stalled_on_contact:
                if converged or block_press_ok:
                    status_info = {"arrived": True, "stalled": False, "stall_reason": None}
                    ctx["arm_stalled"] = False
                    ctx["arm_stall_reason"] = None
                else:
                    if arm_hit_chassis or arm_hit_wall or pos_err >= 0.006:
                        reason = "contact_stall"
                        status_info = {"arrived": False, "stalled": True, "stall_reason": reason}
                        ctx["arm_stalled"] = True
                        ctx["arm_stall_reason"] = reason
                    else:
                        status_info = {"arrived": True, "stalled": False, "stall_reason": None}
                        ctx["arm_stalled"] = False
                        ctx["arm_stall_reason"] = None
                waiters = ctx["arm_waiters"]
                ctx["arm_waiters"] = []
                ready = ctx.setdefault("arm_ready_evts", [])
                for evt, res_box, _ in waiters:
                    ready.append((evt, res_box, status_info))
                return True
        return False

    def _try_attach_suction(self, ctx):
        if not ctx["pump_on"] or ctx["attached_idx"] is not None:
            return
        model = ctx["model"]
        data = ctx["data"]
        cup_plunger_id = ctx["cup_plunger_id"]
        cup_world = data.site_xpos[ctx["cup_site_id"]]
        R1 = data.xmat[cup_plunger_id].reshape(3, 3)
        p1 = data.xpos[cup_plunger_id]

        noise_cfg = ctx["cfg"].get("noise") or {}
        strict = bool(noise_cfg.get("strict_suction_seal", True))
        min_cov = float(noise_cfg.get("suction_min_coverage", 0.92)) if strict else 0.50

        best = None
        for b in ctx["blocks"]:
            b_id = b["body_id"]
            p2 = data.xpos[b_id]
            R2 = data.xmat[b_id].reshape(3, 3)
            axis_idx, sign, half_h, half_u, half_v, align, u_idx, v_idx, _ = block_upward_face(R2, b["size_m"])
            if align < 0.96:
                continue
            local = R2.T @ (cup_world - p2)
            lu, lv = float(local[u_idx]), float(local[v_idx])
            dz = sign * float(local[axis_idx]) - half_h
            # Tightened physical contact envelope: rejects mid-air hover (> +1.0 mm)
            if not (-0.0045 <= dz <= 0.0010):
                continue
            cov = compute_cup_top_coverage(lu, lv, half_u, half_v, radius_m=CUP_MOUTH_RADIUS_M)
            if cov >= min_cov:
                err = abs(dz) + math.hypot(lu, lv) - 0.01 * cov
                if best is None or err < best[0]:
                    best = (err, b, p2, R2, local.copy())

        if best is None:
            return
        _, blk, p2, R2, local_attach = best
        eq_id = blk["eq_id"]
        rel_p = R1.T @ (p2 - p1)
        rel_R = R1.T @ R2
        rel_q = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(rel_q, rel_R.ravel())
        model.eq_data[eq_id, 0:3] = [0.0, 0.0, 0.0]
        model.eq_data[eq_id, 3:6] = rel_p
        model.eq_data[eq_id, 6:10] = rel_q
        model.eq_data[eq_id, 10] = 1.0
        data.eq_active[eq_id] = 1
        mujoco.mj_forward(model, data)
        ctx["attached_idx"] = blk["idx"]
        ctx["attached_block"] = blk["name"]
        ctx["attach_local_p"] = local_attach
        ctx["attach_stress_steps"] = 0

    def _detach_suction(self, ctx):
        idx = ctx["attached_idx"]
        if idx is not None:
            eq_id = ctx["blocks"][idx]["eq_id"]
            ctx["data"].eq_active[eq_id] = 0
            mujoco.mj_forward(ctx["model"], ctx["data"])
        ctx["attached_idx"] = None
        ctx["attached_block"] = None
        ctx["attach_local_p"] = None
        ctx["attach_stress_steps"] = 0

    def _measure_ultrasonic_m(self, ctx):
        """Cast ultrasonic cone rays from safely inside front bumper and subtract bumper offset."""
        model = ctx["model"]
        data = ctx["data"]
        car_x, car_y, car_yaw = (float(v) for v in data.qpos[ctx["ids"]["car_qpos"]])
        c, s = math.cos(car_yaw), math.sin(car_yaw)
        ux_bumper, uy, uz = US_BUMPER_LOCAL
        ray_x = US_RAY_ORIGIN_X
        bumper_offset = max(0.0, ux_bumper - ray_x)
        pnt = np.array([car_x + c * ray_x - s * uy, car_y + s * ray_x + c * uy, uz], dtype=np.float64)
        geomid = np.zeros(1, dtype=np.int32)
        min_d = 4.0
        for ang in _US_RAY_ANGLES_RAD:
            ray_yaw = car_yaw + ang
            vec = np.array([math.cos(ray_yaw), math.sin(ray_yaw), 0.0], dtype=np.float64)
            d = float(mujoco.mj_ray(model, data, pnt, vec, None, 1, ctx["car_base_id"], geomid))
            if d >= 0.0:
                d_bumper = max(0.0, d - bumper_offset)
                if d_bumper < min_d:
                    min_d = d_bumper
        return round(_clamp(min_d, 0.02, 4.0), 4)

    def _compute_cup_observation(self, ctx):
        """Compute exact analytical projection of cup_mouth_site into robot_cam."""
        data = ctx["data"]
        cam_id = ctx["cam_id"]
        cup_plunger_id = ctx["cup_plunger_id"]
        z_dot = float(data.xmat[cup_plunger_id].reshape(3, 3)[2, 2])
        cup_tilt_deg = round(math.degrees(math.acos(_clamp(z_dot, -1.0, 1.0))), 3)

        q_spring = max(0.0, float(data.qpos[ctx["ids"]["jnt_qpos"]["cup_spring"]]))
        spring_compression_mm = round(q_spring * 1000.0, 2)
        overpress = bool(q_spring >= 0.0115)

        p_cup = data.site_xpos[ctx["cup_site_id"]]
        best_cov = 0.0
        best_cov_blk = None
        for b in ctx["blocks"]:
            b_id = b["body_id"]
            p2 = data.xpos[b_id]
            R2 = data.xmat[b_id].reshape(3, 3)
            _, _, _, half_u, half_v, align, u_idx, v_idx, _ = block_upward_face(R2, b["size_m"])
            if align < 0.96:
                continue
            loc = R2.T @ (p_cup - p2)
            cov = compute_cup_top_coverage(float(loc[u_idx]), float(loc[v_idx]), half_u, half_v)
            if cov > best_cov:
                best_cov = cov
                best_cov_blk = b["name"]
        p_cam = data.cam_xpos[cam_id]
        R_wc = data.cam_xmat[cam_id].reshape(3, 3)
        p_mj = R_wc.T @ (p_cup - p_cam)
        x_cv = float(p_mj[0])
        y_cv = float(-p_mj[1])
        z_cv = float(-p_mj[2])
        cam_xyz_mm = [round(x_cv * 1000.0, 1), round(y_cv * 1000.0, 1), round(z_cv * 1000.0, 1)]
        if z_cv <= 0.02:
            return {
                "observable": False,
                "in_frame": False,
                "cup_uv_640": None,
                "cup_cam_xyz_mm": cam_xyz_mm,
                "cup_tilt_deg": cup_tilt_deg,
                "spring_compression_mm": spring_compression_mm,
                "overpress": overpress,
                "cup_seal_coverage": round(best_cov, 3),
                "cup_seal_candidate": best_cov_blk,
            }
        fy = FP_HEIGHT / (2.0 * math.tan(math.radians(CAM_FOVY_DEG) * 0.5))
        u = 0.5 * FP_WIDTH + fy * (x_cv / z_cv)
        v = 0.5 * FP_HEIGHT + fy * (y_cv / z_cv)
        in_frame = (0.0 <= u < FP_WIDTH) and (0.0 <= v < FP_HEIGHT)
        observable = in_frame and (12.0 <= u <= FP_WIDTH - 12.0) and (24.0 <= v <= FP_HEIGHT - 8.0)
        return {
            "observable": bool(observable),
            "in_frame": bool(in_frame),
            "cup_uv_640": [round(u, 1), round(v, 1)],
            "cup_cam_xyz_mm": cam_xyz_mm,
            "cup_tilt_deg": cup_tilt_deg,
            "spring_compression_mm": spring_compression_mm,
            "overpress": overpress,
            "cup_seal_coverage": round(best_cov, 3),
            "cup_seal_candidate": best_cov_blk,
        }

    def _update_perceive_cup(self, ctx, rgb_fp, now, force=False):
        """Optional live CV suction-cup detection (OFF by default to decouple external skills & keep FPS high)."""
        if not self._enable_perceive_overlay:
            return ctx["perceive_cup"]
        if not force and (now - ctx.get("last_perceive_t", 0.0)) < 0.24:
            return ctx["perceive_cup"]
        ctx["last_perceive_t"] = now
        pmod = _get_perceive_module()
        if pmod is None:
            out = {"status": "UNAVAILABLE", "mouth_px": None, "nut_bbox_px": None, "cam_xyz_mm": None}
            ctx["perceive_cup"] = out
            return out
        try:
            bgr_fp = rgb_fp[:, :, ::-1].copy()
            K, _ = pmod.camera_for(FP_WIDTH, FP_HEIGHT)
            excl = pmod.red_mask(bgr_fp) | pmod.chromatic_fg_mask(bgr_fp)
            det = pmod.detect_cup_and_nut(bgr_fp, K, target_mask_bool=excl)
            out = {
                "status": det.get("status", "UNKNOWN"),
                "mouth_px": det.get("mouth_px"),
                "nut_bbox_px": det.get("nut_bbox_px"),
                "cam_xyz_mm": det.get("cam_xyz_mm"),
            }
        except Exception:
            out = {"status": "ERROR", "mouth_px": None, "nut_bbox_px": None, "cam_xyz_mm": None}
        ctx["perceive_cup"] = out
        return out

    def _apply_camera_realism(self, ctx, rgb_fp):
        """Apply optional camera micro-jitter, subtle sensor grain, and auto-exposure flicker via Pillow+NumPy."""
        noise_cfg = ctx["cfg"].get("noise") or {}
        jitter_px = float(noise_cfg.get("cam_jitter_px", 0.0))
        if jitter_px <= 0.0:
            return rgb_fp
        dx = float(self._rng.normal(0.0, 0.45 * jitter_px))
        dy = float(self._rng.normal(0.0, 0.45 * jitter_px))
        ang = float(self._rng.normal(0.0, 0.14 * jitter_px))
        pil_img = PILImage.fromarray(rgb_fp, mode="RGB").rotate(
            ang,
            resample=PILImage.Resampling.BILINEAR,
            translate=(dx, dy),
        )
        out = np.asarray(pil_img, dtype=np.float32)
        cup_z_m = float(self._cup_local_m(ctx)[2])
        descent_dim = max(0.0, min(0.08, (0.095 - cup_z_m) * 1.1)) if cup_z_m < 0.095 else 0.0
        ae_gain = 1.0 + float(self._rng.normal(0.0, 0.015)) - descent_dim
        sensor_noise = self._rng.normal(0.0, 1.8, size=out.shape).astype(np.float32)
        return np.clip(out * ae_gain + sensor_noise, 0.0, 255.0).astype(np.uint8)

    def _render_and_publish(self, ctx, fps, force_perceive=False):
        model = ctx["model"]
        data = ctx["data"]
        renderer = ctx["_renderer"]
        now = time.monotonic()

        # 1st-person robot camera (group 3 rover body/boards hidden from FPV)
        rgb_fp = self._apply_camera_realism(ctx, renderer.render_fp(model, data, ctx["opt_fp"]))
        yuy2_bytes = rgb_to_yuy2_bytes(rgb_fp)
        png_bytes = _encode_png(rgb_fp)
        fp_jpg_bytes = _encode_jpg(rgb_fp, quality=88)

        # 3rd-person orbit camera (skipped in headless mode unless explicitly requested via /api/view/third.jpg)
        tp_jpg_bytes = None
        if (not self._headless) or self._tp_render_requested:
            ids = ctx["ids"]
            car_qpos = ids["car_qpos"]
            mjv_cam = ctx["mjv_cam"]
            mjv_cam.azimuth = float(self._orbit["azimuth"])
            mjv_cam.elevation = float(self._orbit["elevation"])
            mjv_cam.distance = float(self._orbit["distance"])
            lx, ly, lz = self._orbit["lookat"]
            if self._orbit["follow_car"]:
                lx += float(data.qpos[car_qpos[0]])
                ly += float(data.qpos[car_qpos[1]])
            mjv_cam.lookat[:] = [lx, ly, lz]
            rgb_tp = renderer.render_tp(model, data, mjv_cam, ctx["opt_tp"])
            tp_jpg_bytes = _encode_jpg(rgb_tp, quality=86)

        # Build live state, anti-cheat agent observation, and judge eval snapshots
        ids = ctx["ids"]
        car_qpos = ids["car_qpos"]
        car_x, car_y, car_yaw = (float(v) for v in data.qpos[car_qpos])
        arm_actual = local_m_to_arm_cmd(self._cup_local_m(ctx))
        arm_moving = bool(
            np.linalg.norm(ctx["arm_goal_m"] - ctx["arm_curr_m"]) > 1e-4
            or np.linalg.norm(data.qvel[ids["arm_motion_dof"]]) > 0.02
        )
        us_m = self._measure_ultrasonic_m(ctx)
        cup_obs = self._compute_cup_observation(ctx)
        perceive_cup = self._update_perceive_cup(ctx, rgb_fp, now, force=force_perceive)
        sim_time_s = round(float(data.time), 4)

        blocks_state = []
        for b in ctx["blocks"]:
            bid = b["body_id"]
            pos = data.xpos[bid]
            quat = data.xquat[bid]
            R_b = data.xmat[bid].reshape(3, 3)
            _, _, _, _, _, _, _, _, world_hz = block_upward_face(R_b, b["size_m"])
            blocks_state.append({
                "name": b["name"],
                "color": b["color"],
                "size_mm": list(b["size_mm"]),
                "pos_m": [round(float(pos[0]), 5), round(float(pos[1]), 5), round(float(pos[2]), 5)],
                "bottom_z_m": round(float(pos[2] - world_hz), 5),
                "top_z_m": round(float(pos[2] + world_hz), 5),
                "quat": [round(float(v), 5) for v in quat],
                "yaw_deg": round(_quat_to_yaw_deg(quat), 2),
            })

        targets_state = [
            {
                "name": t["name"],
                "kind": t["kind"],
                "pos_m": list(t["pos_m"]),
                "size_mm": list(t["size_mm"]),
                "yaw_deg": t["yaw_deg"],
                "color": t["color"],
            }
            for t in ctx.get("targets") or []
        ]

        odom_snap = {
            "x": round(car_x, 5),
            "y": round(car_y, 5),
            "yaw": round(car_yaw, 5),
            "yaw_deg": round(math.degrees(car_yaw), 2),
        }

        state_snap = {
            "odom": odom_snap,
            "arm_cmd_xyz": [round(float(v), 2) for v in ctx["arm_cmd_xyz"]],
            "arm_actual_xyz": [round(float(v), 2) for v in arm_actual],
            "arm_moving": arm_moving,
            "stalled": bool(ctx.get("arm_stalled", False)),
            "stall_reason": ctx.get("arm_stall_reason"),
            "pump_on": bool(ctx["pump_on"]),
            "attached_block": ctx["attached_block"],
            "ultrasonic_m": us_m,
            "sim_time_s": sim_time_s,
            "action_count": int(ctx.get("action_count", 0)),
            "collision_count": int(ctx.get("collision_count", 0)),
            "oob_count": int(ctx.get("oob_count", 0)),
            "seed": int(self._seed),
            "cup_observation": cup_obs,
            "perceive_cup": perceive_cup,
            "blocks": blocks_state,
            "targets": targets_state,
            "scene_config": copy.deepcopy(ctx["cfg"]),
            "camera_orbit": copy.deepcopy(self._orbit),
            "fps": round(float(fps), 1),
            "presets": list(PRESETS.keys()),
            "benchmark_tasks": list(BENCHMARK_TASKS),
        }

        agent_obs = {
            "arm_actual_xyz": [round(float(v), 2) for v in arm_actual],
            "pump_on": bool(ctx["pump_on"]),
            "ultrasonic_m": us_m,
            "sim_time_s": sim_time_s,
            "action_count": int(ctx.get("action_count", 0)),
            "stalled": bool(ctx.get("arm_stalled", False)),
            "stall_reason": ctx.get("arm_stall_reason"),
        }
        if self._expose_vacuum_sensor:
            agent_obs["vacuum_sealed"] = bool(ctx["attached_block"] is not None)

        ev = ctx["eval"]
        eval_snap = {
            "task": ev["task"],
            "preset": ctx["cfg"].get("preset", "custom"),
            "seed": int(self._seed),
            "sim_time_s": sim_time_s,
            "action_count": int(ctx.get("action_count", 0)),
            "collision_count": int(ctx.get("collision_count", 0)),
            "oob_count": int(ctx.get("oob_count", 0)),
            "success": bool(ev["success"]),
            "stage_score": int(ev["stage_score"]),
            "stage_detail": {
                "reached_approach": bool(ev["reached_approach"]),
                "cup_aligned_contact": bool(ev["cup_aligned_contact"]),
                "lifted_40mm": bool(ev["lifted_40mm"]),
                "hold_time_s": round(float(ev["hold_time_s"]), 3),
                "settle_time_s": round(float(ev["settle_time_s"]), 3),
                "placed_or_stacked": bool(ev["placed_or_stacked"]),
                "reason": ev["reason"],
            },
            "blocks": blocks_state,
            "targets": targets_state,
            "odom": odom_snap,
            "attached_block": ctx["attached_block"],
            "pump_on": bool(ctx["pump_on"]),
            "expose_vacuum_sensor": bool(self._expose_vacuum_sensor),
        }

        ts = time.monotonic()
        with self._lock:
            self._frame_seq += 1
            seq = self._frame_seq
            self._frame_ts = ts
            self._frame_yuy2 = yuy2_bytes
            self._frame_png = png_bytes
            self._frame_fp_jpg = fp_jpg_bytes
            if tp_jpg_bytes is not None:
                self._frame_tp_jpg = tp_jpg_bytes
            state_snap["frame_seq"] = seq
            self._state = state_snap
            self._agent_obs = agent_obs
            self._eval_status = eval_snap
