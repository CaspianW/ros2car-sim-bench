#!/usr/bin/env python3
"""Shadow Video Studio — Real-car <-> MuJoCo digital-twin scene sync, dual-view recorder,
3-pane synchronized video compiler, and quantitative fidelity reporter.

Lives in the ros2car_sim repository root and resolves local paths relative to
`Path(__file__).resolve().parent` for zero-config cross-machine usage.
"""
import argparse
import base64
import bisect
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    from scipy.optimize import least_squares as _scipy_least_squares
except Exception:
    _scipy_least_squares = None


# ---------------------------------------------------------------------------
# Constants aligned with ros2car_sim (scene_presets.py / model_builder.py)
# ---------------------------------------------------------------------------
DEFAULT_C55_CAM_POS_M = (0.0859, 0.0, 0.1550)
DEFAULT_C55_PITCH_DEG = 31.3
DEFAULT_C55_YAW_DEG = 5.55
DEFAULT_C55_ROLL_DEG = 0.15

DEFAULT_C55_ARM_SCALE = {
    "sx_mm_per_unit": 0.675,
    "sy_ratio": 1.665,
    "sz_ratio": 1.863,
    "x_ref": 250.0,
    "x_base_m": 0.241,
    "z_table_cmd": -22.0,
    "z_phys_table_cmd": -38.0,
    "arm_z_drift": 0.0322,
    "z_drift_ref": 31.0,
}

DEFAULT_C55_INTRINSICS = {
    "image_wh": [640, 480],
    "fx": 492.111152,
    "fy": 495.423991,
    "cx": 315.249085,
    "cy": 243.659192,
    "dist_coeffs": [0.016344, -0.08881, 0.007675, -0.020158, 0.0],
}

C55_TRUE_COLOR_HEX = {
    "red": "#d31e26",
    "pink": "#d31e26",  # Real hardware has red PLA (looks rose-pink on c55 USB cam)
    "green": "#009e77",
    "blue": "#007ee1",
    "yellow": "#d6b037",
}

C55_REAL_STRESS_BLOCK_FRICTION = "0.34 0.004 0.0001"
REPO_DIR = Path(__file__).resolve().parent


def _find_perceive_py(explicit_path=None):
    """Auto-discover local read-only perceive.py across CLI flag, env var, repo-relative, and standard skill roots."""
    candidates = []
    if explicit_path:
        candidates.append(_norm_path(explicit_path))
    env_skill = os.environ.get("ROS2CAR_SKILL_DIR")
    if env_skill:
        candidates.append(_norm_path(env_skill) / "scripts" / "perceive.py")
    home = Path.home()
    candidates.extend([
        REPO_DIR / "scripts" / "perceive.py",
        REPO_DIR.parent / "ros2-car-pick" / "scripts" / "perceive.py",
        home / ".claude" / "skills" / "ros2-car-pick" / "scripts" / "perceive.py",
        home / ".agents" / "skills" / "ros2-car-pick" / "scripts" / "perceive.py",
    ])
    for cand in candidates:
        try:
            if cand and cand.is_file():
                return cand
        except Exception:
            continue
    return None

# Default two-block spec requested for yellow 40mm + green 30mm sync sessions
DEFAULT_TWO_BLOCK_SPEC = [
    {"name": "yellow_40", "color": "yellow", "size_mm": [40.0, 40.0, 40.0], "mass": 0.060},
    {"name": "green_30", "color": "green", "size_mm": [30.0, 30.0, 30.0], "mass": 0.025},
]


# ---------------------------------------------------------------------------
# Generic HTTP, JSON, Path, Font, and Geometry Utilities
# ---------------------------------------------------------------------------
def _norm_path(raw_path):
    s = str(raw_path).strip()
    m = re.match(r"^/([a-zA-Z])/(.*)$", s)
    if m:
        return Path(f"{m.group(1).upper()}:/{m.group(2)}")
    return Path(s)


def _atomic_write_json(path, payload):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def _http_opener():
    # Bypass system/VPN proxies for local simulator loopback requests
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_bytes(url, method="GET", body_dict=None, timeout_s=8.0):
    data = None
    headers = {}
    if body_dict is not None:
        data = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with _http_opener().open(req, timeout=timeout_s) as resp:
        return resp.read()


def _http_json(url, method="GET", body_dict=None, timeout_s=8.0):
    raw = _http_bytes(url, method=method, body_dict=body_dict, timeout_s=timeout_s)
    txt = raw.decode("utf-8", errors="replace").strip()
    return json.loads(txt) if txt else {}


def _c55_arm_xy_to_world_m(x_cmd, y_cmd, z_cmd, arm_scale=None):
    """Exact replica of scene_presets._c55_arm_xy_to_world_m (stationary car at origin)."""
    sc = arm_scale if isinstance(arm_scale, dict) else DEFAULT_C55_ARM_SCALE
    sx_m = float(sc.get("sx_mm_per_unit", DEFAULT_C55_ARM_SCALE["sx_mm_per_unit"])) / 1000.0
    sy_m = sx_m * float(sc.get("sy_ratio", DEFAULT_C55_ARM_SCALE["sy_ratio"]))
    x_ref = float(sc.get("x_ref", DEFAULT_C55_ARM_SCALE["x_ref"]))
    x_base_m = float(sc.get("x_base_m", DEFAULT_C55_ARM_SCALE["x_base_m"]))
    y_offset_m = float(sc.get("y_offset_m", 0.0))
    z_drift = float(sc.get("arm_z_drift", DEFAULT_C55_ARM_SCALE["arm_z_drift"]))
    z_drift_ref = float(sc.get("z_drift_ref", DEFAULT_C55_ARM_SCALE["z_drift_ref"]))
    x_m = x_base_m + sx_m * ((float(x_cmd) - x_ref) + z_drift * (float(z_cmd) - z_drift_ref))
    y_m = y_offset_m + sy_m * float(y_cmd)
    return round(x_m, 4), round(y_m, 4)


def _estimate_z_top_cmd(height_mm, arm_scale=None):
    sc = arm_scale if isinstance(arm_scale, dict) else DEFAULT_C55_ARM_SCALE
    sx_mm = float(sc.get("sx_mm_per_unit", DEFAULT_C55_ARM_SCALE["sx_mm_per_unit"]))
    sz_mm = sx_mm * float(sc.get("sz_ratio", DEFAULT_C55_ARM_SCALE["sz_ratio"]))
    z_phys = float(sc.get("z_phys_table_cmd", sc.get("z_table_cmd", -38.0)))
    return max(-20.0, z_phys + float(height_mm) / max(1e-6, sz_mm))


def _default_mass_for_size(size_mm, realism_tier="shadow_twin"):
    lx, ly, lz = [float(v) for v in size_mm]
    if abs(lx - 30.0) < 2.0 and abs(ly - 30.0) < 2.0 and abs(lz - 30.0) < 2.0:
        return 0.025 if realism_tier in ("real_stress", "shadow_twin") else 0.035
    if abs(lx - 40.0) < 2.0 and abs(ly - 40.0) < 2.0 and abs(lz - 40.0) < 2.0:
        return 0.060
    if abs(lx - 50.0) < 2.0 and abs(ly - 50.0) < 2.0 and abs(lz - 50.0) < 2.0:
        return 0.095
    if abs(lx - 40.0) < 2.0 and abs(ly - 40.0) < 2.0 and abs(lz - 20.0) < 2.0:
        return 0.036 if realism_tier == "real_stress" else 0.042
    vol_cm3 = max(1.0, (lx * ly * lz) / 1000.0)
    return round(max(0.018, min(0.25, vol_cm3 * 0.00085)), 4)


def _normalize_color_key(raw):
    c = str(raw or "").strip().lower()
    if c in ("r", "red", "crimson", "pink", "rose", "magenta"):
        return "red"
    if c in ("g", "green", "emerald", "mint"):
        return "green"
    if c in ("b", "blue", "cobalt", "cyan", "sky"):
        return "blue"
    if c in ("y", "yellow", "gold", "amber", "orange"):
        return "yellow"
    return c or "yellow"


def _color_to_hex(raw):
    s = str(raw or "").strip()
    if re.match(r"^#[0-9a-fA-F]{6}$", s):
        return s.lower()
    return C55_TRUE_COLOR_HEX.get(_normalize_color_key(s), "#d6b037")


def _parse_size_token(tok):
    if isinstance(tok, (list, tuple)) and len(tok) == 3:
        return [float(tok[0]), float(tok[1]), float(tok[2])]
    s = str(tok).strip().lower()
    if "x" in s:
        parts = [float(v) for v in s.split("x") if v.strip()]
        if len(parts) == 3:
            return parts
    v = float(s)
    return [v, v, v]


def _pick_font(candidates, size):
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _load_ui_fonts():
    bold_cjk = (
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
    )
    reg_cjk = (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
    )
    mono_bold = (
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\msyhbd.ttc",
    )
    return {
        "title": _pick_font(bold_cjk, 20),
        "hud_big": _pick_font(mono_bold, 21),
        "hud_val": _pick_font(bold_cjk, 18),
        "hud_lbl": _pick_font(reg_cjk, 14),
        "badge": _pick_font(bold_cjk, 16),
        "small": _pick_font(mono_bold, 14),
    }


def _decode_img_bytes(raw_bytes):
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


NATIVE_PATH = "/api/frame.png"
NATIVE_WH = (640, 480)


def _require_native(image, label):
    wh = None if image is None else image.shape[1::-1]
    if wh != NATIVE_WH:
        raise ValueError(f"{label} requires native 640x480, received {wh}")
    return image


def _native_png(raw):
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"{NATIVE_PATH} requires a lossless PNG")
    return _require_native(_decode_img_bytes(raw), NATIVE_PATH)


def _fetch_native(base_url, timeout_s=10.0):
    url = base_url.rstrip("/") + NATIVE_PATH
    start = time.time_ns()
    with _http_opener().open(url, timeout=timeout_s) as response:
        if response.geturl() != url:
            raise ValueError("Native FPV request was redirected")
        raw, h = response.read(), response.headers
    end = time.time_ns()
    if h.get("X-Frame-Source", "native") != "native" or h.get("X-Optics") == "remap-failed":
        raise ValueError("Simulator did not publish a valid native camera frame")
    if (int(h.get("X-Width", 640)), int(h.get("X-Height", 480))) != NATIVE_WH:
        raise ValueError("Native camera size headers disagree with the 640x480 contract")
    meta = dict(endpoint=NATIVE_PATH, source=h.get("X-Frame-Source"), camera=h.get("X-Camera"),
                optics=h.get("X-Optics"), original_wh=list(NATIVE_WH), encoding="png",
                sha256=hashlib.sha256(raw).hexdigest(), request_unix_ns=start, received_unix_ns=end,
                seq=int(h["X-Frame-Seq"]) if "X-Frame-Seq" in h else None,
                published_monotonic_s=float(h["X-Frame-Ts"]) if "X-Frame-Ts" in h else None,
                sim_time_s=float(h["X-Sim-Time-S"]) if "X-Sim-Time-S" in h else None,
                exposure_unix_ns=None)
    return raw, _native_png(raw), meta


def _decode_b64_bgr(b64_str):
    if not b64_str:
        return None
    try:
        return _decode_img_bytes(base64.b64decode(b64_str))
    except Exception:
        return None


def _is_pid_alive(pid):
    try:
        pid_i = int(pid)
    except Exception:
        return False
    if pid_i <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(
                SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid_i
            )
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                return bool(ok and exit_code.value == 259)
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid_i, 0)
        return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# First-Principles 4-Corner Geometric Projection Solver (immune to lighting/color)
# ---------------------------------------------------------------------------
def camera_cv_rot_from_rpy(pitch_deg, yaw_deg=0.0, roll_deg=0.0):
    """Exact replica of model_builder.camera_cv_rot_from_rpy mapping car_base -> OpenCV cam."""
    r_base = np.array([
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ], dtype=np.float64)
    cp, sp = math.cos(math.radians(float(pitch_deg))), math.sin(math.radians(float(pitch_deg)))
    cy, sy = math.cos(math.radians(float(yaw_deg))), math.sin(math.radians(float(yaw_deg)))
    cr, sr = math.cos(math.radians(float(roll_deg))), math.sin(math.radians(float(roll_deg)))
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx @ r_base


def _resolve_camera_K_D(cam_intr=None, profile=None):
    K = None
    D = None
    if isinstance(cam_intr, dict) and all(k in cam_intr for k in ("fx", "fy", "cx", "cy")):
        K = np.array([
            [float(cam_intr["fx"]), 0.0, float(cam_intr["cx"])],
            [0.0, float(cam_intr["fy"]), float(cam_intr["cy"])],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        dc = cam_intr.get("dist_coeffs")
        if isinstance(dc, (list, tuple)) and len(dc) >= 4:
            D = np.array([float(v) for v in dc[:5]], dtype=np.float64)
    if K is None and isinstance(profile, dict):
        cam_p = profile.get("camera") if isinstance(profile.get("camera"), dict) else {}
        if isinstance(cam_p.get("K"), list) and len(cam_p["K"]) == 3:
            K = np.array(cam_p["K"], dtype=np.float64)
        if D is None and isinstance(cam_p.get("D"), list) and len(cam_p["D"]) >= 4:
            D = np.array([float(v) for v in cam_p["D"][:5]], dtype=np.float64)
    if K is None:
        K = np.array([
            [DEFAULT_C55_INTRINSICS["fx"], 0.0, DEFAULT_C55_INTRINSICS["cx"]],
            [0.0, DEFAULT_C55_INTRINSICS["fy"], DEFAULT_C55_INTRINSICS["cy"]],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
    if D is None:
        D = np.array(DEFAULT_C55_INTRINSICS["dist_coeffs"], dtype=np.float64)
    if len(D) == 4:
        D = np.append(D, 0.0)
    return K, D


def solve_block_pose_from_top_corners(
    top_corners_px,
    size_mm,
    *,
    pitch_deg=DEFAULT_C55_PITCH_DEG,
    yaw_deg=DEFAULT_C55_YAW_DEG,
    roll_deg=DEFAULT_C55_ROLL_DEG,
    cam_pos_m=DEFAULT_C55_CAM_POS_M,
    cam_intr=None,
    profile=None,
):
    """Solve exact world `(pos_x_m, pos_y_m, yaw_deg)` from 4 observed top-face corners via nonlinear least squares.

    Projects 3D top corners `[cx +/- Lx/2, cy +/- Ly/2, H]` rotated by `yaw_deg` through the exact
    c55 camera model `(cam_pos_m, pitch/yaw/roll, K, D)` (8 equations, 3 unknowns).
    Handles arbitrary corner ordering & 90-deg square symmetry (canonicalizing square yaw into [-45, +45] deg).
    """
    obs = np.asarray(top_corners_px, dtype=np.float64)
    if obs.shape != (4, 2) or not np.all(np.isfinite(obs)):
        return None
    Lx, Ly, H = [float(v) / 1000.0 for v in size_mm]
    if Lx <= 1e-4 or Ly <= 1e-4 or H <= 1e-4:
        return None

    K, D = _resolve_camera_K_D(cam_intr=cam_intr, profile=profile)
    R_cv = camera_cv_rot_from_rpy(pitch_deg, yaw_deg, roll_deg)
    cam_p = np.asarray(cam_pos_m, dtype=np.float64).reshape(3)

    # Order observed corners cleanly in cyclic angle order around their 2D centroid
    oc = obs.mean(axis=0)
    obs_ord = obs[np.argsort(np.arctan2(obs[:, 1] - oc[1], obs[:, 0] - oc[0]))]

    # Analytic initial guess: back-project observed centroid ray onto horizontal plane z = H
    und = cv2.undistortPoints(oc.reshape(1, 1, 2), K, D)[0, 0]
    ray_w = R_cv.T @ np.array([float(und[0]), float(und[1]), 1.0], dtype=np.float64)
    if abs(ray_w[2]) < 1e-6:
        return None
    t_hit = (H - cam_p[2]) / ray_w[2]
    if t_hit <= 0.02 or t_hit > 2.5:
        return None
    p0 = cam_p + t_hit * ray_w
    cx0, cy0 = float(np.clip(p0[0], 0.11, 0.46)), float(np.clip(p0[1], -0.24, 0.24))

    base_local = np.array([
        [-0.5 * Lx,  0.5 * Ly],
        [ 0.5 * Lx,  0.5 * Ly],
        [ 0.5 * Lx, -0.5 * Ly],
        [-0.5 * Lx, -0.5 * Ly],
    ], dtype=np.float64)
    rvec0 = np.zeros(3, dtype=np.float64)
    tvec0 = np.zeros(3, dtype=np.float64)

    def _project_ordered(cx, cy, yw_deg, local_pts):
        th = math.radians(float(yw_deg))
        c, s = math.cos(th), math.sin(th)
        pts_w = np.column_stack([
            cx + c * local_pts[:, 0] - s * local_pts[:, 1],
            cy + s * local_pts[:, 0] + c * local_pts[:, 1],
            np.full(4, H, dtype=np.float64),
        ])
        pts_c = (R_cv @ (pts_w - cam_p).T).T
        uv, _ = cv2.projectPoints(pts_c.reshape(-1, 1, 3), rvec0, tvec0, K, D)
        return uv.reshape(4, 2)

    # Coarse global grid over yaw + all 4 cyclic shifts + both windings -> fixed smooth correspondence
    is_square = abs(Lx - Ly) < 1e-4
    yaw_grid = np.linspace(-45.0, 45.0, 19) if is_square else np.linspace(-90.0, 90.0, 37)
    best_init = None
    for rev in (False, True):
        loc_base = base_local[::-1] if rev else base_local
        for sh in range(4):
            loc_cand = np.roll(loc_base, sh, axis=0)
            for y_try in yaw_grid:
                uv_p = _project_ordered(cx0, cy0, float(y_try), loc_cand)
                err = float(np.sum((uv_p - obs_ord) ** 2))
                if best_init is None or err < best_init[0]:
                    best_init = (err, float(y_try), loc_cand)

    _, y0, loc_fixed = best_init

    def _resid(x):
        return (_project_ordered(x[0], x[1], x[2], loc_fixed) - obs_ord).ravel()

    x_init = np.array([cx0, cy0, y0], dtype=np.float64)
    lo = np.array([0.10, -0.25, -135.0], dtype=np.float64)
    hi = np.array([0.48,  0.25,  135.0], dtype=np.float64)

    if _scipy_least_squares is not None:
        res = _scipy_least_squares(_resid, x_init, bounds=(lo, hi), xtol=1e-9, ftol=1e-9)
        x_sol = res.x
        fun = res.fun
    else:
        # Pure-numpy damped Gauss-Newton fallback
        x_sol = x_init.copy()
        eps = np.array([1e-5, 1e-5, 1e-3], dtype=np.float64)
        lam = 1e-2
        for _ in range(40):
            f0 = _resid(x_sol)
            J = np.zeros((8, 3), dtype=np.float64)
            for j in range(3):
                xp = x_sol.copy()
                xp[j] += eps[j]
                J[:, j] = (_resid(xp) - f0) / eps[j]
            H_mat = J.T @ J + lam * np.eye(3)
            try:
                step = -np.linalg.solve(H_mat, J.T @ f0)
            except np.linalg.LinAlgError:
                break
            x_try = np.clip(x_sol + step, lo, hi)
            if float(np.sum(_resid(x_try) ** 2)) < float(np.sum(f0 ** 2)):
                x_sol = x_try
                lam = max(1e-5, lam * 0.5)
                if float(np.linalg.norm(step)) < 1e-6:
                    break
            else:
                lam *= 4.0
        fun = _resid(x_sol)

    cx_f, cy_f, yw_f = float(x_sol[0]), float(x_sol[1]), float(x_sol[2])
    if is_square:
        yw_f = ((yw_f + 45.0) % 90.0) - 45.0
    else:
        yw_f = ((yw_f + 90.0) % 180.0) - 90.0
    # Corner-wise Euclidean RMS error (in pixels)
    corner_d = np.linalg.norm(fun.reshape(4, 2), axis=1)
    rms_px = float(np.sqrt(np.mean(corner_d ** 2)))
    pred_uv = _project_ordered(cx_f, cy_f, yw_f, base_local)
    return {
        "pos_m": [round(cx_f, 4), round(cy_f, 4)],
        "yaw_deg": round(yw_f, 2),
        "corner_rms_px": round(rms_px, 2),
        "pred_top_center_px": [round(float(pred_uv[:, 0].mean()), 1), round(float(pred_uv[:, 1].mean()), 1)],
    }


def _load_profile_camera_params(profile_path):
    """Read optional camera_arm_profile.json and return dict of profile + camera pose/intrinsics."""
    if not profile_path:
        return None
    p = _norm_path(profile_path)
    if not p.is_file():
        return None
    try:
        prof = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(prof, dict):
            return None
        ext = prof.get("extrinsics") if isinstance(prof.get("extrinsics"), dict) else {}
        yaw = prof.get("camera_yaw_deg", ext.get("camera_yaw_deg"))
        roll = prof.get("camera_roll_deg", ext.get("camera_roll_deg"))
        pitch = prof.get("camera_pitch_deg", ext.get("camera_pitch_deg"))
        return {
            "path": str(p.as_posix()),
            "raw": prof,
            "camera_yaw_deg": float(yaw) if yaw is not None else None,
            "camera_roll_deg": float(roll) if roll is not None else None,
            "camera_pitch_deg": float(pitch) if pitch is not None else None,
        }
    except Exception:
        return None


def derive_arm_scale_from_profile(
    profile,
    *,
    pitch_deg,
    yaw_deg,
    roll_deg,
    cam_pos_m=DEFAULT_C55_CAM_POS_M,
    fallback_scale=None,
):
    """Scale a real camera_arm_profile.json extrinsics block into physical 1:1 meter coordinates (Z_cam=155 mm)."""
    base = copy.deepcopy(fallback_scale if isinstance(fallback_scale, dict) else DEFAULT_C55_ARM_SCALE)
    base.setdefault("y_offset_m", 0.0)
    if not isinstance(profile, dict):
        return base
    ext = profile.get("extrinsics") if isinstance(profile.get("extrinsics"), dict) else {}
    gp = profile.get("ground_plane") if isinstance(profile.get("ground_plane"), dict) else {}
    d_table_mm = gp.get("d_table_mm", ext.get("d_ground_mm", profile.get("d_ground_mm")))
    z_cam_mm = float(cam_pos_m[2]) * 1000.0
    scale_ratio = 1.0
    if d_table_mm is not None and float(d_table_mm) > 40.0:
        scale_ratio = max(0.80, min(1.60, z_cam_mm / float(d_table_mm)))

    sx_prof = ext.get("sx_mm_per_unit")
    if sx_prof is not None and float(sx_prof) > 0.1:
        base["sx_mm_per_unit"] = round(float(sx_prof) * scale_ratio, 5)
    if ext.get("sy_ratio") is not None:
        base["sy_ratio"] = round(float(ext["sy_ratio"]), 5)
    if ext.get("sz_ratio") is not None:
        base["sz_ratio"] = round(float(ext["sz_ratio"]), 5)
    if ext.get("arm_z_drift") is not None:
        base["arm_z_drift"] = round(float(ext["arm_z_drift"]), 5)
    if gp.get("z_table_cmd") is not None:
        base["z_phys_table_cmd"] = round(float(gp["z_table_cmd"]), 3)
        base["z_table_cmd"] = round(float(gp["z_table_cmd"]), 3)

    ref_pose = ext.get("ref_pose")
    t_ref_mm = ext.get("t_ref_mm")
    if (
        isinstance(ref_pose, (list, tuple)) and len(ref_pose) == 3
        and isinstance(t_ref_mm, (list, tuple)) and len(t_ref_mm) == 3
    ):
        try:
            xr, yr, zr = (float(v) for v in ref_pose)
            R_cv = camera_cv_rot_from_rpy(pitch_deg, yaw_deg, roll_deg)
            p_c_m = np.array([float(v) * scale_ratio / 1000.0 for v in t_ref_mm], dtype=np.float64)
            p_w = np.asarray(cam_pos_m, dtype=np.float64) + R_cv.T @ p_c_m
            if str(ext.get("t_ref_point") or "nut_bottom").lower() == "nut_bottom":
                n2c_mm = float(ext.get("nut_to_cup_mm", 12.0)) * scale_ratio
                p_w[2] -= n2c_mm / 1000.0
            sx_m = float(base["sx_mm_per_unit"]) / 1000.0
            sy_m = sx_m * float(base["sy_ratio"])
            sz_m = sx_m * float(base["sz_ratio"])
            x_ref = float(base.get("x_ref", 250.0))
            zd = float(base.get("arm_z_drift", 0.0))
            zd_ref = float(base.get("z_drift_ref", 31.0))
            x_base_est = float(p_w[0]) - sx_m * ((xr - x_ref) + zd * (zr - zd_ref))
            y_off_est = float(p_w[1]) - sy_m * yr
            z_phys_est = zr - float(p_w[2]) / max(1e-6, sz_m)
            if 0.14 <= x_base_est <= 0.34:
                base["x_base_m"] = round(x_base_est, 5)
            if -0.06 <= y_off_est <= 0.06:
                base["y_offset_m"] = round(y_off_est, 5)
            if -70.0 <= z_phys_est <= -10.0:
                base["z_phys_table_cmd"] = round(z_phys_est, 3)
        except Exception:
            pass
    return base


def _project_world_pts_cv(pts_world_m, *, pitch_deg, yaw_deg, roll_deg, cam_pos_m, K, D):
    R_cv = camera_cv_rot_from_rpy(pitch_deg, yaw_deg, roll_deg)
    cam_pos = np.asarray(cam_pos_m, dtype=np.float64).reshape(3)
    tvec = (-R_cv @ cam_pos).reshape(3, 1)
    rvec, _ = cv2.Rodrigues(R_cv)
    pts = np.asarray(pts_world_m, dtype=np.float64).reshape(-1, 1, 3)
    uv, _ = cv2.projectPoints(pts, rvec, tvec, K, D)
    return uv.reshape(-1, 2)


def solve_arm_scale_from_anchors(
    anchors,
    *,
    prior_arm_scale,
    pitch_deg,
    yaw_deg,
    roll_deg,
    cam_pos_m=DEFAULT_C55_CAM_POS_M,
    cam_intr=None,
    profile=None,
):
    """Bounded regularized nonlinear least-squares fit of 7-param arm_scale from >=2 real (cmd_xyz, cup_uv) anchors."""
    valid = []
    for a in (anchors or []):
        if not isinstance(a, dict):
            continue
        cxyz = a.get("cmd_xyz") or a.get("arm_xyz")
        uv = a.get("cup_uv") or a.get("cup_mouth_px")
        if (
            isinstance(cxyz, (list, tuple)) and len(cxyz) == 3
            and isinstance(uv, (list, tuple)) and len(uv) == 2
        ):
            valid.append((
                [float(cxyz[0]), float(cxyz[1]), float(cxyz[2])],
                [float(uv[0]), float(uv[1])],
                a.get("label") or a.get("seq"),
            ))
    if len(valid) < 2:
        return None

    K, D = _resolve_camera_K_D(cam_intr=cam_intr, profile=profile)
    sc0 = copy.deepcopy(prior_arm_scale if isinstance(prior_arm_scale, dict) else DEFAULT_C55_ARM_SCALE)
    x_ref = float(sc0.get("x_ref", 250.0))
    z_drift_ref = float(sc0.get("z_drift_ref", 31.0))

    p0 = np.array([
        float(sc0.get("x_base_m", 0.241)),
        float(sc0.get("y_offset_m", 0.0)),
        float(sc0.get("z_phys_table_cmd", sc0.get("z_table_cmd", -38.0))),
        float(sc0.get("sx_mm_per_unit", 0.675)),
        float(sc0.get("sy_ratio", 1.665)),
        float(sc0.get("sz_ratio", 1.863)),
        float(sc0.get("arm_z_drift", 0.0322)),
    ], dtype=np.float64)

    lo = np.array([0.150, -0.060, -70.0, 0.42, 1.10, 1.10, -0.18], dtype=np.float64)
    hi = np.array([0.330, +0.060, -10.0, 1.05, 2.20, 2.30, +0.18], dtype=np.float64)
    p0 = np.clip(p0, lo + 1e-5, hi - 1e-5)

    # Soft physical prior scales (px-equivalent): allows 2-4 anchors to nail translation/zero while regularizing unexcited ratios
    reg_scales = np.array([0.040, 0.025, 14.0, 0.09, 0.16, 0.16, 0.06], dtype=np.float64)
    reg_weights = np.array([0.8, 0.8, 1.0, 2.2, 2.5, 2.2, 2.5], dtype=np.float64)

    cmds = np.array([v[0] for v in valid], dtype=np.float64)
    obs_uv = np.array([v[1] for v in valid], dtype=np.float64)

    def _predict_uv(params):
        xb, yoff, zphys, sx_mm, sy_r, sz_r, zd = params
        sx_m = sx_mm / 1000.0
        sy_m = sx_m * sy_r
        sz_m = sx_m * sz_r
        xw = xb + sx_m * ((cmds[:, 0] - x_ref) + zd * (cmds[:, 2] - z_drift_ref))
        yw = yoff + sy_m * cmds[:, 1]
        zw = np.maximum(0.0, (cmds[:, 2] - zphys) * sz_m)
        pts = np.stack([xw, yw, zw], axis=1)
        return _project_world_pts_cv(
            pts, pitch_deg=pitch_deg, yaw_deg=yaw_deg, roll_deg=roll_deg, cam_pos_m=cam_pos_m, K=K, D=D
        )

    uv_before = _predict_uv(p0)
    err_before = np.linalg.norm(uv_before - obs_uv, axis=1)
    rms_before = float(np.sqrt(np.mean(err_before ** 2)))

    def _resid(params):
        pred = _predict_uv(params)
        data_res = (pred - obs_uv).ravel()
        reg_res = reg_weights * ((params - p0) / reg_scales)
        return np.concatenate([data_res, reg_res])

    from scipy.optimize import least_squares
    res = least_squares(_resid, p0, bounds=(lo, hi), method="trf", max_nfev=300)
    pf = res.x
    uv_after = _predict_uv(pf)
    err_after = np.linalg.norm(uv_after - obs_uv, axis=1)
    rms_after = float(np.sqrt(np.mean(err_after ** 2)))

    out_scale = copy.deepcopy(sc0)
    out_scale["x_base_m"] = round(float(pf[0]), 5)
    out_scale["y_offset_m"] = round(float(pf[1]), 5)
    out_scale["z_phys_table_cmd"] = round(float(pf[2]), 3)
    out_scale["sx_mm_per_unit"] = round(float(pf[3]), 5)
    out_scale["sy_ratio"] = round(float(pf[4]), 5)
    out_scale["sz_ratio"] = round(float(pf[5]), 5)
    out_scale["arm_z_drift"] = round(float(pf[6]), 5)
    return {
        "arm_scale": out_scale,
        "anchor_count": len(valid),
        "before_rms_px": round(rms_before, 2),
        "after_rms_px": round(rms_after, 2),
        "per_anchor_err_px": [
            {
                "label": valid[i][2],
                "cmd_xyz": valid[i][0],
                "obs_uv": [round(float(obs_uv[i, 0]), 1), round(float(obs_uv[i, 1]), 1)],
                "pred_uv": [round(float(uv_after[i, 0]), 1), round(float(uv_after[i, 1]), 1)],
                "err_px": round(float(err_after[i]), 2),
            }
            for i in range(len(valid))
        ],
    }


# ---------------------------------------------------------------------------
# Fallback Same-Semantic Bottom-Contour Segmentation (ONLY when top_corners_px absent)
# ---------------------------------------------------------------------------
def _segment_color_bottom_feature(bgr_img, color_key, expected_uv=None):
    """Extract same-semantic bottom-contour `(u_center, v_bottom)` & full-mask bbox in BGR image.

    Used ONLY as fallback for blocks missing `top_corners_px`. Compares bottom edge `v_bottom`
    (96th percentile y) + lower-band horizontal center to avoid top-only vs whole-block bias.
    """
    if bgr_img is None or bgr_img.size == 0:
        return None
    H, W = bgr_img.shape[:2]
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    a_ch, b_ch = lab[:, :, 1], lab[:, :, 2]

    ck = _normalize_color_key(color_key)
    if ck == "yellow":
        # Capture both bright lemon top AND warm orange-amber shaded front face, excluding wood floor
        mask = (
            ((h >= 14) & (h <= 40) & (s >= 42) & (v >= 95) & (b_ch >= 152))
            | ((h >= 8) & (h <= 22) & (s >= 95) & (v >= 90) & (b_ch >= 148) & (a_ch >= 140))
        )
    elif ck == "green":
        mask = (h >= 40) & (h <= 96) & (s >= 38) & (v >= 45) & (a_ch <= 118)
    elif ck == "blue":
        mask = (h >= 94) & (h <= 136) & (s >= 45) & (v >= 45) & (b_ch <= 118)
    elif ck == "red":
        mask = (((h <= 12) | (h >= 160)) & (s >= 55) & (v >= 55) & (a_ch >= 148))
    else:
        return None

    m_u8 = mask.astype(np.uint8) * 255
    m_u8[: int(0.08 * H), :] = 0
    kernel = np.ones((5, 5), np.uint8)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, kernel)
    m_u8 = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
    best = None
    best_score = -1e9
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 180:
            continue
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        score = float(area)
        if expected_uv is not None:
            dist = math.hypot(cx - float(expected_uv[0]), cy - float(expected_uv[1]))
            score = float(area) / (1.0 + (dist / 80.0) ** 2)
        if score > best_score:
            best_score = score
            comp_ys, comp_xs = np.where(labels == idx)
            v_bot = float(np.percentile(comp_ys, 96))
            y_lo_band = v_bot - max(6.0, 0.35 * float(comp_ys.max() - comp_ys.min() + 1))
            bot_xs = comp_xs[comp_ys >= y_lo_band]
            u_bot = float(np.median(bot_xs)) if bot_xs.size > 0 else cx
            bx, by, bw, bh = [int(stats[idx, k]) for k in (
                cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT
            )]
            best = {
                "uv": [round(u_bot, 2), round(v_bot, 2)],
                "centroid_uv": [round(cx, 2), round(cy, 2)],
                "area_px": area,
                "bbox_px": [bx, by, bw, bh],
            }
    return best


# ---------------------------------------------------------------------------
# Subcommand 1: sync-scene
# ---------------------------------------------------------------------------
def _extract_coords_from_perceive_payload(payload):
    """Extract per-color `(arm_xy, yaw_deg, top_corners_px, top_center_px, bbox_px, center_px, pos_m)`."""
    found = {}

    def _put(
        ck,
        *,
        arm_xy=None,
        yaw_deg=None,
        center_px=None,
        pos_m=None,
        top_corners_px=None,
        top_center_px=None,
        bbox_px=None,
        bottom_mid_px=None,
    ):
        ck_n = _normalize_color_key(ck)
        cur = found.setdefault(ck_n, {})
        if arm_xy is not None and len(arm_xy) == 2:
            cur["arm_xy"] = [float(arm_xy[0]), float(arm_xy[1])]
        if yaw_deg is not None:
            cur["yaw_deg"] = float(yaw_deg)
        if center_px is not None and len(center_px) == 2:
            cur["center_px"] = [float(center_px[0]), float(center_px[1])]
        if pos_m is not None and len(pos_m) == 2:
            cur["pos_m"] = [float(pos_m[0]), float(pos_m[1])]
        if isinstance(top_corners_px, (list, tuple)) and len(top_corners_px) == 4:
            cur["top_corners_px"] = [[float(pt[0]), float(pt[1])] for pt in top_corners_px]
        if isinstance(top_center_px, (list, tuple)) and len(top_center_px) == 2:
            cur["top_center_px"] = [float(top_center_px[0]), float(top_center_px[1])]
        if isinstance(bbox_px, (list, tuple)) and len(bbox_px) == 4:
            cur["bbox_px"] = [float(v) for v in bbox_px]
        if isinstance(bottom_mid_px, (list, tuple)) and len(bottom_mid_px) == 2:
            cur["bottom_mid_px"] = [float(bottom_mid_px[0]), float(bottom_mid_px[1])]

    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            ck = item.get("color") or item.get("color_label") or item.get("target_label") or item.get("label") or item.get("name")
            if not ck:
                continue
            xy = item.get("arm_xy") or item.get("suggest_hover_xy")
            if xy is None and item.get("target_x") is not None and item.get("target_y") is not None:
                xy = [item["target_x"], item["target_y"]]
            _put(
                ck,
                arm_xy=xy,
                yaw_deg=item.get("yaw_deg"),
                center_px=item.get("center_px"),
                pos_m=item.get("pos_m"),
                top_corners_px=item.get("top_corners_px"),
                top_center_px=item.get("top_center_px") or item.get("effective_top_center_px"),
                bbox_px=item.get("bbox_px"),
                bottom_mid_px=item.get("bottom_mid_px"),
            )
        return found

    if not isinstance(payload, dict):
        return found

    # Case A: perceive.py analyze() output {"block": {...}, "memory": {...}, "guidance": {...}}
    if "guidance" in payload or "block" in payload:
        blk = payload.get("block") if isinstance(payload.get("block"), dict) else {}
        mem = payload.get("memory") if isinstance(payload.get("memory"), dict) else {}
        gd = payload.get("guidance") if isinstance(payload.get("guidance"), dict) else {}
        spec = payload.get("target_spec") or mem.get("target_spec") or {}
        ck = (
            blk.get("target_label")
            or spec.get("label")
            or blk.get("color_label")
            or payload.get("target_label")
            or payload.get("color")
            or "yellow"
        )
        xy = gd.get("suggest_hover_xy") or blk.get("arm_xy")
        if xy is None and gd.get("target_x") is not None and gd.get("target_y") is not None:
            xy = [gd["target_x"], gd["target_y"]]
        yaw = blk.get("yaw_deg", gd.get("yaw_deg"))
        top_corners = blk.get("top_corners_px") or mem.get("top_corners_px")
        top_center = (
            gd.get("effective_top_center_px")
            or gd.get("grasp_target_px")
            or blk.get("top_center_px")
            or mem.get("top_center_px")
        )
        bbox = blk.get("bbox_px") or mem.get("bbox_px")
        bot_mid = blk.get("bottom_mid_px")
        cpx = top_center or blk.get("center_px")
        if xy is not None or top_corners is not None or cpx is not None:
            _put(
                ck,
                arm_xy=xy,
                yaw_deg=yaw,
                center_px=cpx,
                top_corners_px=top_corners,
                top_center_px=top_center,
                bbox_px=bbox,
                bottom_mid_px=bot_mid,
            )

    # Case B: perceive.py --scan output {"objects": [...]}
    if isinstance(payload.get("objects"), list):
        for obj in payload["objects"]:
            if not isinstance(obj, dict):
                continue
            ck = obj.get("color_label") or obj.get("color") or obj.get("label")
            if not ck:
                continue
            xy = obj.get("arm_xy") or obj.get("suggest_hover_xy")
            if xy is None and obj.get("target_x") is not None and obj.get("target_y") is not None:
                xy = [obj["target_x"], obj["target_y"]]
            gxy = obj.get("ground_xy_cm")
            pos_m = None
            if xy is None and isinstance(gxy, (list, tuple)) and len(gxy) == 2:
                pos_m = [round(float(gxy[0]) / 100.0, 4), round(float(gxy[1]) / 100.0, 4)]
            _put(
                ck,
                arm_xy=xy,
                yaw_deg=obj.get("yaw_deg"),
                center_px=obj.get("center_px"),
                pos_m=pos_m,
                top_corners_px=obj.get("top_corners_px"),
                top_center_px=obj.get("top_center_px"),
                bbox_px=obj.get("bbox_px"),
                bottom_mid_px=obj.get("bottom_mid_px"),
            )

    # Case C: {"blocks": [...]} or direct color dict {"yellow": {...}, "green": {...}}
    if isinstance(payload.get("blocks"), list):
        for ck_s, info_s in _extract_coords_from_perceive_payload(payload["blocks"]).items():
            found.setdefault(ck_s, {}).update(info_s)
    else:
        for k, v in payload.items():
            if k.lower() in ("red", "green", "blue", "yellow", "pink") and isinstance(v, dict):
                xy = v.get("arm_xy") or v.get("suggest_hover_xy")
                if xy is None and v.get("target_x") is not None and v.get("target_y") is not None:
                    xy = [v["target_x"], v["target_y"]]
                _put(
                    k,
                    arm_xy=xy,
                    yaw_deg=v.get("yaw_deg"),
                    center_px=v.get("center_px"),
                    pos_m=v.get("pos_m"),
                    top_corners_px=v.get("top_corners_px"),
                    top_center_px=v.get("top_center_px") or v.get("effective_top_center_px"),
                    bbox_px=v.get("bbox_px"),
                    bottom_mid_px=v.get("bottom_mid_px"),
                )

    return found


def _parse_cli_block_arg(raw_str, idx=0):
    """Parse `--block yellow:40:260,25,0` or `--block green:30x30x30:255,-30,15` or `--block yellow:40`."""
    parts = [p.strip() for p in str(raw_str).split(":")]
    if len(parts) < 2:
        raise ValueError(f"invalid --block format '{raw_str}'; expected color:size[:x,y[,yaw]]")
    color_key = _normalize_color_key(parts[0])
    size_mm = _parse_size_token(parts[1])
    entry = {
        "name": f"{color_key}_{int(round(size_mm[2]))}" if idx == 0 else f"{color_key}_{int(round(size_mm[2]))}_{idx}",
        "color": color_key,
        "size_mm": size_mm,
    }
    if len(parts) >= 3 and parts[2]:
        nums = [float(v.strip()) for v in parts[2].split(",") if v.strip()]
        if len(nums) < 2:
            raise ValueError(f"invalid coords in --block '{raw_str}'; need at least x,y")
        entry["arm_xy"] = [nums[0], nums[1]]
        entry["yaw_deg"] = nums[2] if len(nums) >= 3 else 0.0
        entry["_manual_pose"] = True
    return entry


def _run_readonly_perceive_for_color(real_scene_path, color_key, profile_path=None, perceive_py=None):
    """Invoke read-only perceive.py in a temporary subprocess without touching the skill repo."""
    p_script = _find_perceive_py(perceive_py)
    if p_script is None:
        return None
    cmd = [sys.executable, "-B", str(p_script), str(real_scene_path), "--color", color_key, "--no-target-spec"]
    if profile_path:
        cmd.extend(["--profile", str(profile_path)])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=25.0)
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        pass
    return None


def _build_overlay_and_sbs(
    real_bgr, sim_bgr, out_dir, header_note="", refinement_rows=None, overlay_name="init_overlay_real_vs_sim.png"
):
    """Generate 50/50 translucent overlay and side-by-side comparison PNGs."""
    _require_native(real_bgr, "real image")
    H, W = real_bgr.shape[:2]
    sim_rs = _require_native(sim_bgr, "sim image")

    overlay_bgr = cv2.addWeighted(real_bgr, 0.50, sim_rs, 0.50, 0.0)
    ov_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
    im_ov = Image.fromarray(ov_rgb)
    dr_ov = ImageDraw.Draw(im_ov)
    fonts = _load_ui_fonts()
    dr_ov.rectangle([(0, 0), (W, 28)], fill=(18, 22, 30))
    ov_title = f"50/50 Overlay: REAL c55 vs SIM Twin | {header_note}".strip(" |")
    dr_ov.text((8, 5), ov_title, fill=(240, 245, 255), font=fonts["small"])
    overlay_path = Path(out_dir) / overlay_name
    im_ov.save(overlay_path)

    def _annotate_pane(bgr, title):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        dr = ImageDraw.Draw(im)
        for v in (80, 160, 240, 320, 400):
            if v < H:
                dr.line([(0, v), (W, v)], fill=(255, 245, 110), width=1)
                dr.text((4, max(26, v - 14)), f"v={v}", fill=(255, 245, 110), font=fonts["small"])
        dr.rectangle([(0, 0), (W, 28)], fill=(18, 22, 30))
        dr.text((8, 5), title, fill=(242, 246, 255), font=fonts["small"])
        return im

    im_l = _annotate_pane(real_bgr, "REAL c55 FPV (reference)")
    im_r = _annotate_pane(sim_rs, "SIM Twin FPV (synced)")
    rows = list(refinement_rows or [])
    footer_h = 28 + 20 * max(1, len(rows))
    sbs = Image.new("RGB", (W * 2, H + footer_h), (18, 22, 30))
    sbs.paste(im_l, (0, 0))
    sbs.paste(im_r, (W, 0))
    dr_s = ImageDraw.Draw(sbs)
    dr_s.text((10, H + 6), header_note or "Scene Sync Alignment Summary", fill=(255, 232, 130), font=fonts["small"])
    for idx, ln in enumerate(rows):
        dr_s.text((12, H + 26 + idx * 20), ln, fill=(228, 236, 246), font=fonts["small"])
    sbs_path = Path(out_dir) / "init_side_by_side.png"
    sbs.save(sbs_path)
    return overlay_path, sbs_path


def _measure_block_pixel_errors(real_bgr, sim_bgr, blocks_meta):
    """Measure per-block same-semantic bottom-contour offset `(du, dv) = real - sim` in pixels."""
    _require_native(real_bgr, "real image")
    _require_native(sim_bgr, "sim image")
    results = []
    errs = []
    for bm in blocks_meta:
        ck = bm["color_key"]
        exp_uv = bm.get("bottom_mid_px") or bm.get("real_center_px")
        r_det = _segment_color_bottom_feature(real_bgr, ck, expected_uv=exp_uv)
        s_det = _segment_color_bottom_feature(sim_bgr, ck, expected_uv=(r_det["uv"] if r_det else exp_uv))
        row = {
            "name": bm["name"],
            "color": ck,
            "solved_by": bm.get("solved_by"),
            "corner_rms_px": bm.get("corner_rms_px"),
            "real_uv": r_det["uv"] if r_det else None,
            "sim_uv": s_det["uv"] if s_det else None,
            "du_px": None,
            "dv_px": None,
            "err_px": None,
        }
        if r_det and s_det:
            du = float(r_det["uv"][0]) - float(s_det["uv"][0])
            dv = float(r_det["uv"][1]) - float(s_det["uv"][1])
            err = math.hypot(du, dv)
            row["du_px"] = round(du, 2)
            row["dv_px"] = round(dv, 2)
            row["err_px"] = round(err, 2)
            errs.append(err)
        results.append(row)
    rms = round(math.sqrt(sum(e * e for e in errs) / len(errs)), 2) if errs else None
    return results, rms


def cmd_sync_scene(args):
    sim_url = str(args.sim_url).rstrip("/")
    real_scene_path = _norm_path(args.real_scene) if args.real_scene else None
    out_dir = _norm_path(args.out_dir) if args.out_dir else (
        real_scene_path.parent if real_scene_path is not None else Path.cwd()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    real_bgr = real_meta = None
    if real_scene_path is not None:
        raw = real_scene_path.read_bytes()
        real_bgr = _require_native(_decode_img_bytes(raw), "--real-scene")
        real_meta = dict(file=real_scene_path.name, sha256=hashlib.sha256(raw).hexdigest(),
                         original_wh=list(NATIVE_WH), source="user-file", exposure_unix_ns=None)

    # 0. Load optional real calibration profile (auto-syncs pitch, yaw, roll unless explicitly overridden)
    prof_info = _load_profile_camera_params(args.profile)
    eff_pitch = (
        float(args.camera_pitch)
        if args.camera_pitch is not None
        else (prof_info["camera_pitch_deg"] if (prof_info and prof_info["camera_pitch_deg"] is not None) else DEFAULT_C55_PITCH_DEG)
    )
    eff_yaw = (
        float(args.camera_yaw)
        if args.camera_yaw is not None
        else (prof_info["camera_yaw_deg"] if (prof_info and prof_info["camera_yaw_deg"] is not None) else DEFAULT_C55_YAW_DEG)
    )
    eff_roll = (
        float(args.camera_roll)
        if args.camera_roll is not None
        else (prof_info["camera_roll_deg"] if (prof_info and prof_info["camera_roll_deg"] is not None) else DEFAULT_C55_ROLL_DEG)
    )

    # 1. Load optional scan/perceive JSON coordinate & 4-corner hints (accepts multiple files)
    hint_by_color = {}
    for sp in (args.scan_json or []):
        for tok in str(sp).split(","):
            tok = tok.strip()
            if not tok:
                continue
            p_scan = _norm_path(tok)
            if p_scan.is_file():
                payload = json.loads(p_scan.read_text(encoding="utf-8"))
                for ck, info in _extract_coords_from_perceive_payload(payload).items():
                    cur = hint_by_color.setdefault(ck, {})
                    # Prefer rich top_corners_px over bare scan fields
                    for k_i, v_i in info.items():
                        if k_i == "top_corners_px" or k_i not in cur or cur[k_i] is None:
                            cur[k_i] = v_i

    # 2. Parse requested block specifications
    requested = []
    if args.blocks_spec:
        raw_spec = str(args.blocks_spec).strip()
        p_spec = _norm_path(raw_spec)
        if p_spec.is_file():
            spec_obj = json.loads(p_spec.read_text(encoding="utf-8"))
        else:
            spec_obj = json.loads(raw_spec)
        if isinstance(spec_obj, dict) and ("objects" in spec_obj or "guidance" in spec_obj or "block" in spec_obj):
            for ck, info in _extract_coords_from_perceive_payload(spec_obj).items():
                hint_by_color.setdefault(ck, {}).update(info)
            if isinstance(spec_obj.get("blocks"), list):
                requested.extend(spec_obj["blocks"])
        elif isinstance(spec_obj, list):
            requested.extend(spec_obj)
        elif isinstance(spec_obj, dict):
            if isinstance(spec_obj.get("blocks"), list):
                requested.extend(spec_obj["blocks"])
            else:
                for ck, info in spec_obj.items():
                    if isinstance(info, dict):
                        item = dict(info)
                        item.setdefault("color", ck)
                        requested.append(item)

    if args.block:
        cli_blocks = [_parse_cli_block_arg(b_str, idx=i) for i, b_str in enumerate(args.block)]
        if requested:
            by_ck = {_normalize_color_key(b.get("color", b.get("name"))): i for i, b in enumerate(requested)}
            for cb in cli_blocks:
                ck = cb["color"]
                if ck in by_ck:
                    requested[by_ck[ck]].update(cb)
                else:
                    requested.append(cb)
        else:
            requested = cli_blocks

    if not requested:
        requested = copy.deepcopy(DEFAULT_TWO_BLOCK_SPEC)

    # 3. Derive profile-scaled arm_scale prior + optional in-situ arm-anchor least-squares calibration
    prior_arm_scale = derive_arm_scale_from_profile(
        prof_info["raw"] if prof_info else None,
        pitch_deg=eff_pitch,
        yaw_deg=eff_yaw,
        roll_deg=eff_roll,
        cam_pos_m=DEFAULT_C55_CAM_POS_M,
        fallback_scale=DEFAULT_C55_ARM_SCALE,
    )
    arm_anchors_raw = []
    if getattr(args, "arm_anchors", None):
        raw_aa = str(args.arm_anchors).strip()
        p_aa = _norm_path(raw_aa)
        aa_obj = json.loads(p_aa.read_text(encoding="utf-8")) if p_aa.is_file() else json.loads(raw_aa)
        if isinstance(aa_obj, dict) and isinstance(aa_obj.get("anchors"), list):
            arm_anchors_raw = aa_obj["anchors"]
        elif isinstance(aa_obj, list):
            arm_anchors_raw = aa_obj

    arm_scale_fit = None
    synced_arm_scale = None
    if arm_anchors_raw:
        arm_scale_fit = solve_arm_scale_from_anchors(
            arm_anchors_raw,
            prior_arm_scale=prior_arm_scale,
            pitch_deg=eff_pitch,
            yaw_deg=eff_yaw,
            roll_deg=eff_roll,
            cam_pos_m=DEFAULT_C55_CAM_POS_M,
            cam_intr=DEFAULT_C55_INTRINSICS,
            profile=(prof_info["raw"] if prof_info else None),
        )
        if arm_scale_fit is not None:
            synced_arm_scale = arm_scale_fit["arm_scale"]
    elif prof_info is not None:
        synced_arm_scale = prior_arm_scale

    # 3b. Initialize empty c55 digital-twin table on simulator with synchronized camera + arm_scale
    init_body = {
        "seed": int(args.seed),
        "empty_table": True,
        "realism_tier": str(args.realism_tier),
        "camera_pitch_deg": eff_pitch,
        "camera_yaw_deg": eff_yaw,
        "camera_roll_deg": eff_roll,
        "lighting": str(args.lighting),
        "arm_shadow_mode": str(args.arm_shadow_mode),
        "end_effector_style": "c55_real_acrylic",
        "include_bowl": False,
    }
    if synced_arm_scale is not None:
        init_body["arm_scale"] = synced_arm_scale
    init_resp = _http_json(f"{sim_url}/api/scene/c55_random_pick", method="POST", body_dict=init_body, timeout_s=15.0)
    sc_cfg = init_resp.get("scene_config") if isinstance(init_resp, dict) else {}
    arm_scale = synced_arm_scale or ((sc_cfg or {}).get("car") or {}).get("arm_scale") or DEFAULT_C55_ARM_SCALE
    cam_intr = (sc_cfg or {}).get("camera_intrinsics") or DEFAULT_C55_INTRINSICS

    # 4. Resolve each block's exact pose: priority = 4-corner geometric projection > manual/direct > arm_scale
    seen_names = {}
    normalized_req = []
    for i, raw_b in enumerate(requested):
        b = dict(raw_b)
        ck = _normalize_color_key(b.get("color") or b.get("color_label") or b.get("name") or "yellow")
        size_mm = _parse_size_token(b.get("size_mm") or b.get("size") or 30.0)
        base_nm = str(b.get("name") or f"{ck}_{int(round(size_mm[2]))}")
        cnt = seen_names.get(base_nm, 0)
        seen_names[base_nm] = cnt + 1
        name = base_nm if cnt == 0 else f"{base_nm}_{cnt}"

        arm_xy = b.get("arm_xy")
        if arm_xy is None and b.get("target_x") is not None and b.get("target_y") is not None:
            arm_xy = [float(b["target_x"]), float(b["target_y"])]
        pos_m = b.get("pos_m")
        yaw_deg = b.get("yaw_deg")
        manual_pose = bool(b.get("_manual_pose"))
        top_corners = b.get("top_corners_px")
        top_center = b.get("top_center_px")
        bbox_px = b.get("bbox_px")
        bottom_mid = b.get("bottom_mid_px")
        real_cpx = b.get("center_px")

        if ck in hint_by_color:
            h = hint_by_color[ck]
            if top_corners is None and h.get("top_corners_px") is not None:
                top_corners = h["top_corners_px"]
            if top_center is None and h.get("top_center_px") is not None:
                top_center = h["top_center_px"]
            if bbox_px is None and h.get("bbox_px") is not None:
                bbox_px = h["bbox_px"]
            if bottom_mid is None and h.get("bottom_mid_px") is not None:
                bottom_mid = h["bottom_mid_px"]
            if real_cpx is None and h.get("center_px") is not None:
                real_cpx = h["center_px"]
            if not manual_pose:
                if arm_xy is None and h.get("arm_xy") is not None:
                    arm_xy = h["arm_xy"]
                if pos_m is None and h.get("pos_m") is not None:
                    pos_m = h["pos_m"]
                if yaw_deg is None and h.get("yaw_deg") is not None:
                    yaw_deg = h["yaw_deg"]

        if (
            top_corners is None
            and arm_xy is None
            and pos_m is None
            and real_scene_path is not None
            and real_scene_path.is_file()
            and args.use_perceive
        ):
            p_res = _run_readonly_perceive_for_color(
                real_scene_path, ck, profile_path=args.profile, perceive_py=getattr(args, "perceive_py", None)
            )
            if p_res:
                h_p = _extract_coords_from_perceive_payload(p_res).get(ck)
                if h_p:
                    top_corners = h_p.get("top_corners_px") or top_corners
                    top_center = h_p.get("top_center_px") or top_center
                    bbox_px = h_p.get("bbox_px") or bbox_px
                    bottom_mid = h_p.get("bottom_mid_px") or bottom_mid
                    arm_xy = h_p.get("arm_xy") or arm_xy
                    pos_m = h_p.get("pos_m") or pos_m
                    if yaw_deg is None and h_p.get("yaw_deg") is not None:
                        yaw_deg = h_p["yaw_deg"]
                    real_cpx = h_p.get("center_px") or real_cpx

        solved_by = None
        corner_rms_px = None

        # First-principles 4-corner geometric fit (priority unless user explicitly overrode pose via --block x,y,yaw)
        if not manual_pose and top_corners is not None:
            geom = solve_block_pose_from_top_corners(
                top_corners,
                size_mm,
                pitch_deg=eff_pitch,
                yaw_deg=eff_yaw,
                roll_deg=eff_roll,
                cam_pos_m=DEFAULT_C55_CAM_POS_M,
                cam_intr=cam_intr,
                profile=(prof_info["raw"] if prof_info else None),
            )
            if geom is not None:
                pos_m = geom["pos_m"]
                yaw_deg = geom["yaw_deg"]
                corner_rms_px = geom["corner_rms_px"]
                solved_by = "4corner_geom"

        if solved_by is None:
            if pos_m is not None:
                pos_m = [round(float(pos_m[0]), 4), round(float(pos_m[1]), 4)]
                solved_by = "direct_pos_m"
            else:
                if arm_xy is None:
                    arm_xy = [260.0, 22.0 if i % 2 == 0 else -28.0]
                z_top_est = _estimate_z_top_cmd(size_mm[2], arm_scale=arm_scale)
                wx, wy = _c55_arm_xy_to_world_m(arm_xy[0], arm_xy[1], z_top_est, arm_scale=arm_scale)
                pos_m = [wx, wy]
                solved_by = "arm_scale"

        normalized_req.append({
            "name": name,
            "color_key": ck,
            "color_hex": _color_to_hex(b.get("color_hex") or b.get("color") or ck),
            "size_mm": size_mm,
            "arm_xy": [float(arm_xy[0]), float(arm_xy[1])] if arm_xy is not None else None,
            "pos_m": list(pos_m),
            "init_pos_m": list(pos_m),
            "yaw_deg": float(yaw_deg if yaw_deg is not None else 0.0),
            "mass": float(b["mass"]) if b.get("mass") is not None else _default_mass_for_size(size_mm, args.realism_tier),
            "roughness": float(b.get("roughness", 0.56)),
            "real_center_px": real_cpx,
            "top_center_px": top_center,
            "top_corners_px": top_corners,
            "bbox_px": bbox_px,
            "bottom_mid_px": bottom_mid,
            "solved_by": solved_by,
            "corner_rms_px": corner_rms_px,
        })

    is_stress = str(args.realism_tier).strip().lower() == "real_stress"
    sim_blocks = []
    for bm in normalized_req:
        blk_entry = {
            "name": bm["name"],
            "size_mm": list(bm["size_mm"]),
            "pos_m": list(bm["pos_m"]),
            "z_m": 0.0,
            "stack_on": "",
            "yaw_deg": float(bm["yaw_deg"]),
            "color": bm["color_hex"],
            "roughness": float(bm["roughness"]),
            "mass": float(bm["mass"]),
        }
        if is_stress:
            blk_entry["finish"] = "glossy_varnish"
            blk_entry["friction"] = C55_REAL_STRESS_BLOCK_FRICTION
        sim_blocks.append(blk_entry)

    def _push_blocks(blocks_list):
        cfg_patch = {"blocks": blocks_list, "targets": []}
        car_patch = {}
        if synced_arm_scale is not None:
            car_patch["arm_scale"] = synced_arm_scale
        if not args.no_arm_retract and args.arm_retract:
            axy = [float(v.strip()) for v in str(args.arm_retract).split(",")]
            if len(axy) == 3:
                car_patch["arm_xyz"] = axy
        if car_patch:
            cfg_patch["car"] = car_patch
        return _http_json(f"{sim_url}/api/scene/config", method="POST", body_dict=cfg_patch, timeout_s=15.0)

    first_frames = []

    def _fetch_sim_first_bgr():
        raw, image, meta = _fetch_native(sim_url)
        meta["file"] = f"native_{len(first_frames):03d}.png"
        (out_dir / meta["file"]).write_bytes(raw)
        first_frames.append(meta)
        return image

    _push_blocks(sim_blocks)
    sim_bgr = _fetch_sim_first_bgr()

    refine_history = []
    before_errs = None
    before_rms = None
    after_errs = None
    after_rms = None

    if real_bgr is not None:
        before_errs, before_rms = _measure_block_pixel_errors(real_bgr, sim_bgr, normalized_req)
        after_errs, after_rms = before_errs, before_rms
        refine_history.append({"round": 0, "rms_px": before_rms, "blocks": copy.deepcopy(before_errs)})

        # Mask-based --auto-refine ONLY applies to blocks that lacked top_corners_px (with cumulative shift cap)
        if args.auto_refine and any(bm["solved_by"] != "4corner_geom" for bm in normalized_req):
            fx = float(cam_intr.get("fx", DEFAULT_C55_INTRINSICS["fx"]))
            fy = float(cam_intr.get("fy", DEFAULT_C55_INTRINSICS["fy"]))
            pitch_rad = math.radians(eff_pitch)
            cam_x_m, cam_z_m = DEFAULT_C55_CAM_POS_M[0], DEFAULT_C55_CAM_POS_M[2]
            max_rounds = max(1, min(4, int(args.max_refine_rounds)))
            max_total_shift_m = 0.025  # Hard safety cap preventing runaway pushes
            for r_idx in range(1, max_rounds + 1):
                cur_errs, cur_rms = after_errs, after_rms
                changed = False
                for bm, sb, er in zip(normalized_req, sim_blocks, cur_errs):
                    if bm["solved_by"] == "4corner_geom":
                        continue  # Already geometrically locked via 4 corners; never corrupt with mask heuristic
                    if er["du_px"] is None or er["dv_px"] is None:
                        continue
                    du, dv = float(er["du_px"]), float(er["dv_px"])
                    if math.hypot(du, dv) <= 2.0:
                        continue
                    dx_cam = max(0.08, float(sb["pos_m"][0]) - cam_x_m)
                    dz_cam = max(0.05, cam_z_m)
                    slant_m = math.hypot(dx_cam, dz_cam)
                    step_y = max(-0.015, min(0.015, -0.70 * du * slant_m / max(200.0, fx)))
                    sin_eff = max(0.35, math.sin(pitch_rad))
                    step_x = max(-0.015, min(0.015, -0.60 * dv * (slant_m / max(200.0, fy)) / sin_eff))
                    init_x, init_y = bm["init_pos_m"]
                    new_x = float(np.clip(sb["pos_m"][0] + step_x, init_x - max_total_shift_m, init_x + max_total_shift_m))
                    new_y = float(np.clip(sb["pos_m"][1] + step_y, init_y - max_total_shift_m, init_y + max_total_shift_m))
                    sb["pos_m"] = [round(max(0.12, min(0.45, new_x)), 4), round(max(-0.22, min(0.22, new_y)), 4)]
                    bm["pos_m"] = list(sb["pos_m"])
                    changed = True
                if not changed:
                    break
                _push_blocks(sim_blocks)
                sim_bgr = _fetch_sim_first_bgr()
                after_errs, after_rms = _measure_block_pixel_errors(real_bgr, sim_bgr, normalized_req)
                refine_history.append({"round": r_idx, "rms_px": after_rms, "blocks": copy.deepcopy(after_errs)})

        geom_rms_vals = [float(bm["corner_rms_px"]) for bm in normalized_req if bm["corner_rms_px"] is not None]
        geom_rms = round(math.sqrt(sum(v * v for v in geom_rms_vals) / len(geom_rms_vals)), 2) if geom_rms_vals else None
        geom_cnt = len(geom_rms_vals)
        if geom_cnt == len(sim_blocks) and geom_rms is not None:
            ov_note = f"p={eff_pitch:.1f} y={eff_yaw:.2f} r={eff_roll:.1f} | 4c_RMS={geom_rms:.2f}px"
            sbs_note = f"pitch={eff_pitch:.2f} yaw={eff_yaw:.2f} roll={eff_roll:.2f} | 4-corner geometric fit ({geom_cnt}/{len(sim_blocks)}) RMS={geom_rms:.2f}px"
        else:
            ov_note = f"p={eff_pitch:.1f} y={eff_yaw:.2f} | RMS={before_rms}->{after_rms}px"
            sbs_note = f"pitch={eff_pitch:.2f} yaw={eff_yaw:.2f} roll={eff_roll:.2f} | 4corner={geom_cnt}/{len(sim_blocks)} | bot_RMS={before_rms}->{after_rms}px"
        rows_txt = []
        for bm, b_b, b_a, sb in zip(normalized_req, before_errs or [], after_errs or [], sim_blocks):
            if bm["corner_rms_px"] is not None:
                rows_txt.append(
                    f"  {sb['name']:10s} pos_m={sb['pos_m']} yaw={sb['yaw_deg']:+6.2f}deg | 4-corner RMS={bm['corner_rms_px']:.2f}px"
                )
            else:
                rows_txt.append(
                    f"  {sb['name']:10s} pos_m={sb['pos_m']} yaw={sb['yaw_deg']:+6.2f}deg [{bm['solved_by']}] | "
                    f"bot(du,dv)=({b_a['du_px']},{b_a['dv_px']}) err={b_a['err_px']}px"
                )
        ov_name = str(args.overlay_name or "init_overlay_real_vs_sim.png")
        ov_path, sbs_path = _build_overlay_and_sbs(
            real_bgr, sim_bgr, out_dir, header_note=ov_note, refinement_rows=rows_txt, overlay_name=ov_name
        )
        # Keep full sbs_note in report
        note = sbs_note
    else:
        ov_path = out_dir / "init_sim_first.png"
        cv2.imwrite(str(ov_path), sim_bgr)
        sbs_path = None

    geom_rms_vals_rep = [float(bm["corner_rms_px"]) for bm in normalized_req if bm["corner_rms_px"] is not None]
    corner_4c_rms_px = (
        round(math.sqrt(sum(v * v for v in geom_rms_vals_rep) / len(geom_rms_vals_rep)), 2)
        if geom_rms_vals_rep
        else None
    )
    primary_metric = "corner_4c_rms_px" if corner_4c_rms_px is not None else "bottom_contour_rms_px"
    arm_scale_sync_summary = {
        "source": (
            "in_situ_anchors" if arm_scale_fit is not None
            else ("profile_scaled" if synced_arm_scale is not None else "sim_default")
        ),
        "arm_scale": arm_scale,
        "anchor_fit": arm_scale_fit,
    }

    report = {
        "status": "SCENE_SYNCED",
        "camera_inputs": {"real": real_meta, "sim": first_frames},
        "sim_url": sim_url,
        "corner_4c_rms_px": corner_4c_rms_px,
        "primary_alignment_metric": primary_metric,
        "camera_pose_deg": {
            "pitch": eff_pitch,
            "yaw": eff_yaw,
            "roll": eff_roll,
            "profile_used": prof_info["path"] if prof_info else None,
        },
        "camera_pitch_deg": eff_pitch,
        "realism_tier": str(args.realism_tier),
        "arm_scale_sync": arm_scale_sync_summary,
        "blocks": sim_blocks,
        "block_solve_details": [
            {
                "name": bm["name"],
                "color": bm["color_key"],
                "size_mm": bm["size_mm"],
                "pos_m": bm["pos_m"],
                "yaw_deg": bm["yaw_deg"],
                "solved_by": bm["solved_by"],
                "corner_rms_px": bm["corner_rms_px"],
                "top_center_px": bm["top_center_px"],
            }
            for bm in normalized_req
        ],
        "overlay_png": str(ov_path.as_posix()) if ov_path else None,
        "side_by_side_png": str(sbs_path.as_posix()) if sbs_path else None,
        "before_rms_px": before_rms,
        "after_rms_px": after_rms,
        "hsv_fallback_before_rms_px": before_rms,
        "hsv_fallback_after_rms_px": after_rms,
        "before_blocks_px": before_errs,
        "after_blocks_px": after_errs,
        "refine_history": refine_history,
    }
    report_path = out_dir / "sync_scene_report.json"
    _atomic_write_json(report_path, report)
    report["report_json"] = str(report_path.as_posix())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: record (start | status | stop | _worker)
# ---------------------------------------------------------------------------
def _extract_compact_sim_state(st):
    if not isinstance(st, dict):
        return {}
    cup_obs = st.get("cup_observation") if isinstance(st.get("cup_observation"), dict) else {}
    state = {
        "arm_cmd_xyz": st.get("arm_cmd_xyz"),
        "arm_actual_xyz": st.get("arm_actual_xyz"),
        "pump_on": bool(st.get("pump_on", False)),
        "cup_seal_coverage": float(cup_obs.get("cup_seal_coverage", 0.0) or 0.0),
        "cup_seal_candidate": cup_obs.get("cup_seal_candidate"),
        "frame_seq": st.get("frame_seq"),
        "sim_cup_uv": cup_obs.get("cup_uv_640"),
        "sim_nut_uv": cup_obs.get("nut_uv_640"),
        "accepted_by_firmware": bool(st.get("accepted_by_firmware", True)),
        "dropped_reason": st.get("dropped_reason"),
        "arm_moving": bool(st.get("arm_moving", False)),
        "sim_time_s": st.get("sim_time_s"),
        "wall_time_s": st.get("wall_time_s"),
    }
    if "firmware_decided" in st:
        state["firmware_decided"] = st["firmware_decided"]
    if "attached_block" in st:
        state["attached_block"] = st["attached_block"]
    return state


def _fetch_and_save_shadow_report(sim_url, out_dir):
    rep_path = Path(out_dir) / "shadow_report.json"
    try:
        rep = _http_json(f"{str(sim_url).rstrip('/')}/api/shadow/report", method="GET", timeout_s=6.0)
        if isinstance(rep, dict):
            _atomic_write_json(rep_path, rep)
            return rep_path
    except Exception:
        pass
    return None


def _fresh_recording(directory):
    # Never erase a previous session or append to a truncated recording.
    for name in ("_sim_stream.jsonl", "_sim_stream.frames", "_sim_recorder_status.json",
                 "_sim_record.stop", "_sim_recorder.log", "shadow_report.json"):
        if (directory / name).exists():
            raise FileExistsError(f"{name} already exists. Select a fresh recording directory.")


class _FrameStore:
    """Append original encoded bytes once per digest. Flush payloads before publishing offsets."""

    def __init__(self, fp):
        self.fp = fp
        self.entries = {}
        self.digest = hashlib.sha256()

    def put(self, raw):
        digest = hashlib.sha256(raw).hexdigest()
        if digest not in self.entries:
            start = self.fp.tell()
            self.fp.write(raw)
            self.digest.update(raw)
            self.entries[digest] = dict(offset=start, size=len(raw), sha256=digest)
        return self.entries[digest]


def _record_worker(sim_url, out_dir, fps, max_sec, storage="packed"):
    sdir = _norm_path(out_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    _fresh_recording(sdir)
    status = sdir / "_sim_recorder_status.json"
    # An exclusive reservation also prevents two concurrent starts sharing a stream.
    with status.open("x", encoding="utf-8") as reservation:
        json.dump(dict(state="STARTING", pid=os.getpid(), frames=0), reservation)
    try:
        return _record_session(sim_url, sdir, fps, max_sec, storage)
    except Exception as exc:
        _atomic_write_json(status, dict(state="FAILED", pid=os.getpid(), reason=str(exc)))
        raise


def _record_session(sim_url, sdir, fps, max_sec, storage):
    stop_flag = sdir / "_sim_record.stop"
    stream_path = sdir / "_sim_stream.jsonl"
    status_path = sdir / "_sim_recorder_status.json"
    log_path = sdir / "_sim_recorder.log"
    blob_path = stream_path.with_suffix(".frames")
    index_hash = hashlib.sha256()
    base_url = str(sim_url).rstrip("/")
    fps_f = max(1.0, min(30.0, float(fps)))
    period_s = 1.0 / fps_f
    t0 = time.monotonic()
    deadline = t0 + max(1.0, float(max_sec))
    frames = 0
    errors = 0
    stop_reason = None

    _atomic_write_json(status_path, {
        "state": "STARTING",
        "storage": storage,
        "pid": os.getpid(),
        "sim_url": base_url,
        "fps": fps_f,
        "max_sec": float(max_sec),
        "frames": 0,
        "errors": 0,
        "started_ms": int(time.time() * 1000),
    })

    def _poll_one():
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_first = pool.submit(_fetch_native, base_url, 4.0)
            f_third = pool.submit(_http_bytes, f"{base_url}/api/view/third.jpg", "GET", None, 4.0)
            f_state = pool.submit(_http_json, f"{base_url}/api/state", "GET", None, 4.0)
            first_bytes, _, first_meta = f_first.result()
            third_bytes = f_third.result()
            state_dict = f_state.result()
        return first_bytes, first_meta, third_bytes, state_dict

    with log_path.open("x", encoding="utf-8") as logf, stream_path.open("xb") as sf, \
            (blob_path.open("xb") if storage == "packed" else nullcontext()) as blob:
        store = _FrameStore(blob) if blob else None
        last_frame = None
        logf.write(f"sim_record_worker start pid={os.getpid()} sim_url={base_url} fps={fps_f} max_sec={max_sec}\n")
        logf.flush()
        while True:
            if stop_flag.is_file():
                stop_reason = "stop_flag"
                break
            now_m = time.monotonic()
            if now_m >= deadline:
                stop_reason = "max_sec"
                break
            loop_t0 = now_m
            try:
                first_b, first_meta, third_b, st_raw = _poll_one()
            except Exception as exc:
                errors += 1
                logf.write(f"poll error #{errors}: {type(exc).__name__}: {exc}\n")
                logf.flush()
                if frames == 0 and errors >= 5:
                    stop_reason = f"poll_failed:{type(exc).__name__}"
                    break
            else:
                state_seq = st_raw.get("frame_seq")
                first_meta["state_seq"] = state_seq
                first_meta["same_state_seq"] = (
                    state_seq == first_meta["seq"] if None not in (state_seq, first_meta["seq"]) else None)
                ts_ms = int(time.time() * 1000)
                rec = {
                    "ts_ms": first_meta["received_unix_ns"] // 1_000_000,
                    "poll_complete_ms": ts_ms,
                    "first_meta": first_meta,
                    "state": _extract_compact_sim_state(st_raw),
                }
                if store:
                    rec["packed_v1"] = dict(first=store.put(first_b), third=store.put(third_b))
                    blob.flush()
                else:
                    rec.update(first_b64=base64.b64encode(first_b).decode("ascii"),
                               third_b64=base64.b64encode(third_b).decode("ascii"))
                line = (json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
                sf.write(line)
                sf.flush()
                index_hash.update(line)
                last_frame = dict(index=frames, ts_ms=rec["ts_ms"], first_meta=first_meta, state=rec["state"])
                frames += 1
                if frames == 1 or frames % 4 == 0:
                    _atomic_write_json(status_path, {
                        "state": "RECORDING",
                        "storage": storage,
                        "pid": os.getpid(),
                        "sim_url": base_url,
                        "fps": fps_f,
                        "max_sec": float(max_sec),
                        "frames": frames,
                        "errors": errors,
                        "last_ts_ms": rec["ts_ms"],
                    })
            elapsed_iter = time.monotonic() - loop_t0
            rem = period_s - elapsed_iter
            if rem > 0.005:
                end_sl = time.monotonic() + rem
                while time.monotonic() < end_sl:
                    if stop_flag.is_file():
                        break
                    time.sleep(min(0.05, max(0.0, end_sl - time.monotonic())))

        rep_path = _fetch_and_save_shadow_report(base_url, sdir)
        final_state = "STOPPED" if frames else "FAILED"
        os.fsync(sf.fileno())
        if blob:
            os.fsync(blob.fileno())
        _atomic_write_json(status_path, {
            "state": final_state,
            "storage": storage,
            "index_sha256": index_hash.hexdigest(),
            "index_bytes": sf.tell(),
            "payload_bytes": blob.tell() if blob else 0,
            "payload_sha256": store.digest.hexdigest() if store else None,
            "payload_file": blob_path.name if blob else None,
            "last_frame": last_frame,
            "pid": os.getpid(),
            "sim_url": base_url,
            "fps": fps_f,
            "max_sec": float(max_sec),
            "frames": frames,
            "errors": errors,
            "reason": stop_reason,
            "ended_ms": int(time.time() * 1000),
            "stream_file": str(stream_path.as_posix()),
            "shadow_report": str(rep_path.as_posix()) if rep_path else None,
        })
        logf.write(f"finished state={final_state} frames={frames} errors={errors} reason={stop_reason}\n")
    return 0 if frames > 0 else 1


def cmd_record_start(args):
    sdir = _norm_path(args.out_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    stop_flag = sdir / "_sim_record.stop"
    stream_path = sdir / "_sim_stream.jsonl"
    status_path = sdir / "_sim_recorder_status.json"
    log_path = sdir / "_sim_recorder.log"
    _fresh_recording(sdir)

    cmd = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "record",
        "_worker",
        "--sim-url",
        str(args.sim_url).rstrip("/"),
        "--out-dir",
        str(sdir),
        "--fps",
        str(args.fps),
        "--max-sec",
        str(args.max_sec),
        "--storage", args.storage,
    ]
    popen_kw = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if os.name == "nt":
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        popen_kw["creationflags"] = create_no_window | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kw["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kw)

    deadline = time.monotonic() + float(args.start_timeout)
    started = None
    while time.monotonic() < deadline:
        if status_path.is_file():
            try:
                st = json.loads(status_path.read_text(encoding="utf-8"))
                if int(st.get("frames", 0)) >= 1:
                    started = st
                    break
                if st.get("state") in ("FAILED", "STOPPED"):
                    break
            except Exception:
                pass
        if proc.poll() is not None:
            break
        time.sleep(0.08)

    if started is None:
        log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-600:] if log_path.is_file() else ""
        if proc.poll() is None:
            stop_flag.write_text("start_timeout\n", encoding="utf-8")
            try:
                proc.terminate()
            except Exception:
                pass
        sys.stderr.write(f"sim record start failed before first frame.\n{log_tail}\n")
        return 1

    out = {
        "status": "SIM_RECORDING_STARTED",
        "storage": args.storage,
        "payload_file": str(stream_path.with_suffix(".frames")) if args.storage == "packed" else None,
        "pid": proc.pid,
        "sim_url": str(args.sim_url).rstrip("/"),
        "fps": float(args.fps),
        "max_sec": float(args.max_sec),
        "frames": int(started.get("frames", 0)),
        "stream_file": str(stream_path.as_posix()),
        "status_file": str(status_path.as_posix()),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def cmd_record_status(args):
    sdir = _norm_path(args.out_dir)
    status_path = sdir / "_sim_recorder_status.json"
    stream_path = sdir / "_sim_stream.jsonl"
    if not status_path.is_file():
        print(json.dumps({"state": "IDLE", "out_dir": str(sdir.as_posix()), "frames": 0}, indent=2))
        return 0
    st = json.loads(status_path.read_text(encoding="utf-8"))
    st["alive"] = _is_pid_alive(st.get("pid"))
    if stream_path.is_file():
        st["stream_bytes"] = stream_path.stat().st_size
        blob = stream_path.with_suffix(".frames")
        st["total_stream_bytes"] = st["stream_bytes"] + (blob.stat().st_size if blob.is_file() else 0)
    print(json.dumps(st, ensure_ascii=False, indent=2))
    return 0


def cmd_record_stop(args):
    sdir = _norm_path(args.out_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    stop_flag = sdir / "_sim_record.stop"
    status_path = sdir / "_sim_recorder_status.json"
    if not status_path.is_file():
        print(json.dumps(dict(status="SIM_STOP_UNCONFIRMED", state="IDLE", verified_close=False)))
        return 1
    if not stop_flag.exists():
        stop_flag.write_text(f"stop {int(time.time() * 1000)}\n", encoding="utf-8")

    deadline = time.monotonic() + float(args.timeout)
    last_st = {}
    while True:
        if status_path.is_file():
            try:
                last_st = json.loads(status_path.read_text(encoding="utf-8"))
                if not isinstance(last_st, dict):
                    last_st = {}
            except (ValueError, OSError):
                last_st = {}
            if last_st.get("state") in ("STOPPED", "FAILED"):
                break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.1)
    if last_st.get("state") != "STOPPED" or not last_st.get("frames"):
        print(json.dumps(dict(status="SIM_STOP_UNCONFIRMED", state=last_st.get("state", "UNKNOWN"),
                              verified_close=False)))
        return 1

    # A STOPPED receipt alone says nothing about the files a caller can read.
    try:
        _, media = _media_index(sdir / "_sim_stream.jsonl", sim=True)
        if not media["verified_close"]:
            raise ValueError("Legacy stream is available for recovery only")
        if json.loads(status_path.read_bytes()) != last_st:
            raise ValueError("Recorder status changed during verification")
    except (ValueError, OSError) as exc:
        print(json.dumps(dict(status="SIM_STOP_UNCONFIRMED", state="STOPPED",
                              verified_close=False, reason=str(exc))))
        return 1

    rep_path = sdir / "shadow_report.json"
    sim_url = args.sim_url or last_st.get("sim_url")
    if not rep_path.is_file() and sim_url:
        _fetch_and_save_shadow_report(sim_url, sdir)
    out = {
        "status": "SIM_RECORDING_STOPPED",
        "verified_close": True,
        "errors": last_st.get("errors"),
        "reason": last_st.get("reason"),
        "state": last_st["state"],
        "last_frame": last_st.get("last_frame"),
        "storage": last_st.get("storage", "inline"),
        "frames": int(last_st.get("frames", 0)),
        "stream_file": str((sdir / "_sim_stream.jsonl").as_posix()),
        "shadow_report": str(rep_path.as_posix()) if rep_path.is_file() else None,
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Subcommand 3: compile (3-pane video + idle compression + cup UV fidelity)
# ---------------------------------------------------------------------------
def _load_jsonl(path):
    rows = []
    p = _norm_path(path)
    if not p.is_file():
        return rows
    with p.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except ValueError:
                continue
    return rows


def _nearest_index(ts_list, target_ts):
    pos = bisect.bisect_left(ts_list, target_ts)
    if pos <= 0:
        return 0
    if pos >= len(ts_list):
        return len(ts_list) - 1
    before = ts_list[pos - 1]
    after = ts_list[pos]
    return pos - 1 if abs(target_ts - before) <= abs(after - target_ts) else pos


def _latest_le_index(ts_list, target_ts):
    pos = bisect.bisect_right(ts_list, target_ts) - 1
    return pos if pos >= 0 else -1


def _resize_to_box(bgr, w, h):
    if bgr is None:
        return np.full((h, w, 3), 24, dtype=np.uint8)
    if bgr.shape[1] == w and bgr.shape[0] == h:
        return bgr
    return cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)


def _draw_pane_label(im_pil, x0, y0, text, font, accent=(56, 189, 248)):
    dr = ImageDraw.Draw(im_pil, "RGBA")
    tb = dr.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = 10, 5
    box = [x0 + 10, y0 + 10, x0 + 10 + tw + pad_x * 2 + 12, y0 + 10 + th + pad_y * 2]
    dr.rounded_rectangle(box, radius=8, fill=(14, 18, 26, 200), outline=(90, 104, 128, 170), width=1)
    dr.ellipse([box[0] + 8, box[1] + (box[3] - box[1]) // 2 - 4, box[0] + 16, box[1] + (box[3] - box[1]) // 2 + 4], fill=accent + (255,))
    dr.text((box[0] + 22, box[1] + pad_y - 1), text, fill=(242, 246, 255, 255), font=font)


def _draw_pill_badge(draw, x, y, text, font, bg, border, fg, h=36, pad_x=14):
    tb = draw.textbbox((0, 0), text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    w = tw + pad_x * 2
    draw.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=bg, outline=border, width=2)
    draw.text((x + pad_x, y + (h - th) // 2 - 1), text, fill=fg, font=font)
    return x + w


def _firmware_status(step):
    """Older records only contain the acceptance flag."""
    if step.get("firmware_decided") is False:
        return "pending"
    return "accepted" if step.get("accepted_by_firmware", True) else "dropped"


def _compose_3pane_frame(
    real_bgr,
    sim_fp_bgr,
    sim_tp_bgr,
    *,
    elapsed_s,
    cmd_xyz,
    pump_on,
    attached_block,
    seal_cov,
    sync_dt_ms,
    fw_dropped_reason,
    fw_status=None,
    attachment_known=True,
    fast_fwd_idle=False,
    fonts=None,
    pane_w=640,
    pane_h=480,
    bar_h=80,
):
    div_w = 2
    total_w = pane_w * 3 + div_w * 2
    total_h = bar_h + pane_h

    r_rs = _resize_to_box(real_bgr, pane_w, pane_h)
    sf_rs = _resize_to_box(sim_fp_bgr, pane_w, pane_h)
    st_rs = _resize_to_box(sim_tp_bgr, pane_w, pane_h)

    canvas = Image.new("RGB", (total_w, total_h), (16, 20, 28))
    canvas.paste(Image.fromarray(cv2.cvtColor(r_rs, cv2.COLOR_BGR2RGB)), (0, bar_h))
    canvas.paste(Image.fromarray(cv2.cvtColor(sf_rs, cv2.COLOR_BGR2RGB)), (pane_w + div_w, bar_h))
    canvas.paste(Image.fromarray(cv2.cvtColor(st_rs, cv2.COLOR_BGR2RGB)), (pane_w * 2 + div_w * 2, bar_h))

    dr = ImageDraw.Draw(canvas)
    dr.rectangle([pane_w, bar_h, pane_w + div_w - 1, total_h], fill=(42, 50, 66))
    dr.rectangle([pane_w * 2 + div_w, bar_h, pane_w * 2 + div_w * 2 - 1, total_h], fill=(42, 50, 66))
    dr.line([(0, bar_h - 1), (total_w, bar_h - 1)], fill=(54, 65, 84), width=2)

    x_cur = 18
    y_mid = (bar_h - 38) // 2
    x_cur = _draw_pill_badge(
        dr, x_cur, y_mid, ("ENDS" if elapsed_s is None else f"T+{elapsed_s:05.1f}s"), fonts["hud_big"],
        bg=(28, 36, 52), border=(84, 110, 150), fg=(240, 247, 255), h=38, pad_x=16,
    ) + 12

    if isinstance(cmd_xyz, (list, tuple)) and len(cmd_xyz) >= 3:
        cmd_txt = f"CMD ({float(cmd_xyz[0]):.1f}, {float(cmd_xyz[1]):.1f}, {float(cmd_xyz[2]):.1f})"
    else:
        cmd_txt = "CMD (--, --, --)"
    x_cur = _draw_pill_badge(
        dr, x_cur, y_mid, cmd_txt, fonts["hud_big"],
        bg=(24, 33, 46), border=(70, 96, 128), fg=(226, 238, 255), h=38, pad_x=16,
    ) + 12

    if pump_on:
        x_cur = _draw_pill_badge(
            dr, x_cur, y_mid, "PUMP ON", fonts["hud_val"],
            bg=(20, 72, 48), border=(52, 211, 153), fg=(167, 243, 208), h=38, pad_x=14,
        ) + 12
    else:
        x_cur = _draw_pill_badge(
            dr, x_cur, y_mid, "PUMP OFF", fonts["hud_val"],
            bg=(36, 42, 54), border=(92, 102, 120), fg=(186, 198, 216), h=38, pad_x=14,
        ) + 12

    att_str = str(attached_block) if attached_block is not None else ("NONE" if attachment_known else "UNKNOWN")
    att_bg = (22, 78, 99) if attached_block else (30, 36, 48)
    att_bd = (56, 189, 248) if attached_block else (76, 88, 108)
    att_fg = (224, 242, 254) if attached_block else (196, 206, 222)
    x_cur = _draw_pill_badge(
        dr, x_cur, y_mid, f"Sim Attached: {att_str}", fonts["hud_val"],
        bg=att_bg, border=att_bd, fg=att_fg, h=38, pad_x=14,
    ) + 12

    seal_pct = max(0.0, min(100.0, float(seal_cov) * 100.0))
    seal_bd = (52, 211, 153) if seal_pct >= 85.0 else ((250, 204, 21) if seal_pct >= 40.0 else (84, 96, 118))
    x_cur = _draw_pill_badge(
        dr, x_cur, y_mid, f"Seal: {seal_pct:5.1f}%", fonts["hud_big"],
        bg=(26, 34, 48), border=seal_bd, fg=(240, 246, 255), h=38, pad_x=14,
    ) + 12

    if fast_fwd_idle:
        x_cur = _draw_pill_badge(
            dr, x_cur, y_mid, "FAST-FWD IDLE", fonts["hud_val"],
            bg=(104, 62, 12), border=(251, 191, 36), fg=(254, 243, 199), h=38, pad_x=14,
        ) + 12

    if fw_status in ("pending", "accepted"):
        pending = fw_status == "pending"
        x_cur = _draw_pill_badge(
            dr, x_cur, y_mid, "FW PENDING" if pending else "FW ACCEPTED", fonts["hud_lbl"],
            bg=(36, 42, 54), border=(251, 191, 36) if pending else (52, 211, 153),
            fg=(240, 246, 255), h=38, pad_x=12,
        ) + 12
    elif fw_dropped_reason:
        x_cur = _draw_pill_badge(
            dr, x_cur, y_mid, f"FW DROP: {fw_dropped_reason}", fonts["hud_lbl"],
            bg=(92, 28, 34), border=(248, 113, 113), fg=(254, 226, 226), h=38, pad_x=12,
        ) + 12

    sync_txt = f"dt={sync_dt_ms:.0f}ms"
    tb_s = dr.textbbox((0, 0), sync_txt, font=fonts["small"])
    dr.text((total_w - (tb_s[2] - tb_s[0]) - 18, (bar_h - (tb_s[3] - tb_s[1])) // 2), sync_txt, fill=(148, 163, 184), font=fonts["small"])

    _draw_pane_label(canvas, 0, bar_h, "Real c55 FPV", fonts["badge"], accent=(248, 113, 113))
    _draw_pane_label(canvas, pane_w + div_w, bar_h, "Sim Twin FPV", fonts["badge"], accent=(56, 189, 248))
    _draw_pane_label(canvas, pane_w * 2 + div_w * 2, bar_h, "Sim Twin 3rd-Person", fonts["badge"], accent=(52, 211, 153))

    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def _basename_norm(raw_path):
    if not raw_path:
        return ""
    s = str(raw_path).replace("\\", "/").strip()
    return s.rsplit("/", 1)[-1].lower()


def _extract_cup_uv_from_obj(obj, block_top_centers=None, target_label=None):
    """Extract a 2D `[u, v]` real cup mouth pixel from real_meta or perceive_events entry.

    Supports both direct cup coordinates (`cup_uv`, `cup_mouth_px`, `cup_center_px`, `cup.center_px`)
    AND `perceive_events.jsonl` relative offsets (`cup_status == "OK"` + `du_dv = cup - block_top_center`).
    """
    if not isinstance(obj, dict):
        return None
    for key in ("cup_uv", "real_cup_uv", "cup_mouth_px", "cup_center_px", "cup_px", "cup_uv_640"):
        val = obj.get(key)
        if isinstance(val, (list, tuple)) and len(val) == 2 and all(v is not None for v in val):
            return [float(val[0]), float(val[1])]
    cup = obj.get("cup")
    if isinstance(cup, dict):
        for key in ("mouth_px", "cup_mouth_px", "center_px", "cup_center_px", "uv", "cup_uv"):
            val = cup.get(key)
            if isinstance(val, (list, tuple)) and len(val) == 2 and all(v is not None for v in val):
                return [float(val[0]), float(val[1])]

    # Reconstruct cup_uv = block_top_center_px + du_dv when cup_status == "OK"
    du_dv = obj.get("du_dv") or obj.get("pixel_offset_cup_minus_block")
    cup_st = str(obj.get("cup_status") or "").strip().upper()
    if (
        isinstance(du_dv, (list, tuple))
        and len(du_dv) == 2
        and all(v is not None for v in du_dv)
        and (not cup_st or cup_st == "OK")
    ):
        top_c = obj.get("top_center_px") or obj.get("effective_top_center_px")
        if top_c is None and isinstance(block_top_centers, dict):
            lbl = _normalize_color_key(obj.get("target_label") or target_label or "")
            top_c = block_top_centers.get(lbl)
        if isinstance(top_c, (list, tuple)) and len(top_c) == 2:
            return [round(float(top_c[0]) + float(du_dv[0]), 2), round(float(top_c[1]) + float(du_dv[1]), 2)]
    return None


def _discover_block_top_centers(search_dirs, explicit_perceive_jsons=None):
    """Auto-discover per-color `effective_top_center_px` / `top_center_px` from perceive.json / visual_memory.json."""
    centers = {}
    cand_files = []
    for ep in (explicit_perceive_jsons or []):
        for tok in str(ep).split(","):
            tok = tok.strip()
            if tok:
                cand_files.append(_norm_path(tok))

    seen_dirs = set()
    for sd in (search_dirs or []):
        if not sd:
            continue
        pdir = _norm_path(sd)
        if pdir.is_file():
            pdir = pdir.parent
        if not pdir.is_dir() or str(pdir).lower() in seen_dirs:
            continue
        seen_dirs.add(str(pdir).lower())
        for fn in ("perceive.json", "visual_memory.json", "sync_scene_report.json"):
            fp = pdir / fn
            if fp.is_file():
                cand_files.append(fp)
        try:
            for child in sorted(pdir.iterdir()):
                if child.is_dir():
                    for fn in ("perceive.json", "visual_memory.json"):
                        fp = child / fn
                        if fp.is_file():
                            cand_files.append(fp)
        except Exception:
            pass

    for fp in cand_files:
        if not fp.is_file():
            continue
        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("block_solve_details"), list):
            for bd in obj["block_solve_details"]:
                if isinstance(bd, dict) and bd.get("top_center_px") and bd.get("color"):
                    centers.setdefault(_normalize_color_key(bd["color"]), [float(bd["top_center_px"][0]), float(bd["top_center_px"][1])])
        # perceive.json or visual_memory.json
        extracted = _extract_coords_from_perceive_payload(obj)
        for ck, info in extracted.items():
            tc = info.get("top_center_px")
            if tc is not None and len(tc) == 2:
                centers[ck] = [float(tc[0]), float(tc[1])]
        if isinstance(obj, dict) and isinstance(obj.get("top_center_px"), list) and len(obj["top_center_px"]) == 2:
            lbl = ((obj.get("target_spec") or {}).get("label")) or ""
            if lbl:
                centers.setdefault(_normalize_color_key(lbl), [float(obj["top_center_px"][0]), float(obj["top_center_px"][1])])
    return centers


def _median_filter_1d(arr, k=5):
    """Pure-NumPy 1D median filter (odd window k) to reject single-frame flash/AE spikes."""
    arr = np.asarray(arr, dtype=np.float32)
    n = arr.size
    if n == 0 or k <= 1:
        return arr.copy()
    pad = k // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(windows, axis=1).astype(np.float32)


def _estimate_sim_time_offset_auto(
    real_recs,
    sim_recs,
    *,
    max_offset_ms=4000.0,
    step_ms=50.0,
    stride_ms=200.0,
    min_corr=0.25,
):
    """Estimate global sim_time_offset_ms in [-max_offset_ms, +max_offset_ms] via motion-energy cross-correlation.

    Convention: positive offset_ms means Sim lags behind Real (at render time t_cur, querying
    t_sim = t_cur + offset_ms advances delayed Sim frames to align with Real motion).
    """
    info = {
        "mode": "auto",
        "applied_ms": 0.0,
        "estimated_ms": None,
        "correlation": None,
        "fallback": True,
        "fallback_reason": None,
    }
    if len(real_recs) < 4 or len(sim_recs) < 4:
        info["fallback_reason"] = "insufficient_frames"
        return 0.0, info

    real_ts = [float(r["ts_ms"]) for r in real_recs]
    sim_ts = [float(r["ts_ms"]) for r in sim_recs]
    t_min = min(real_ts[0], sim_ts[0])
    t_max = max(real_ts[-1], sim_ts[-1])
    if t_max - t_min < 600.0:
        info["fallback_reason"] = "duration_too_short"
        return 0.0, info

    n_grid = int(math.floor((t_max - t_min) / step_ms)) + 1
    if n_grid < 12:
        info["fallback_reason"] = "grid_too_short"
        return 0.0, info
    # Guard against excessively long multi-hour logs by capping internal grid memory cleanly
    max_grid = 36000  # 30 minutes at 50ms
    if n_grid > max_grid:
        step_ms = (t_max - t_min) / float(max_grid - 1)
        n_grid = max_grid

    def _decode_small_blur(b64_str):
        img = _decode_frame(b64_str)
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
        blur = cv2.GaussianBlur(small, (5, 5), 1.2).astype(np.float32)
        # Subtract per-frame mean luminance so global AE/AWB flashes do not create fake motion spikes
        return blur - float(np.mean(blur))

    def _compute_grid_energy(recs, ts_list, key_b64):
        energy = np.zeros(n_grid, dtype=np.float32)
        valid = np.zeros(n_grid, dtype=bool)
        t0_s, t1_s = ts_list[0], ts_list[-1]
        cache = {}

        def _get_blur(idx):
            if idx not in cache:
                if len(cache) > 16:
                    cache.clear()
                cache[idx] = _decode_small_blur(recs[idx].get(key_b64))
            return cache[idx]

        for k in range(n_grid):
            t = t_min + k * step_ms
            if t < t0_s - 0.5 * step_ms or t > t1_s + 0.5 * step_ms:
                continue
            valid[k] = True
            t_prev = t - stride_ms
            if t_prev < t0_s - 0.5 * step_ms:
                continue
            i_now = _nearest_index(ts_list, t)
            i_prev = _nearest_index(ts_list, t_prev)
            if i_now == i_prev:
                continue
            f_now = _get_blur(i_now)
            f_prev = _get_blur(i_prev)
            if f_now is not None and f_prev is not None:
                # 3.5-gray deadzone suppresses static JPEG/sensor shimmer while amplifying localized arm/cup motion
                diff_abs = np.abs(f_now - f_prev)
                energy[k] = float(np.mean(np.maximum(0.0, diff_abs - 3.5)))

        if np.any(valid):
            e_v = _median_filter_1d(energy[valid], k=5)
            # Subtract median baseline floor (robust even when >95% of frames are static thinking pauses)
            floor_v = float(np.percentile(e_v, 50)) if e_v.size >= 8 else 0.0
            e_v = np.maximum(0.0, e_v - floor_v)
            energy[valid] = e_v
        return energy, valid

    e_real, v_real = _compute_grid_energy(real_recs, real_ts, "b64")
    e_sim, v_sim = _compute_grid_energy(sim_recs, sim_ts, "first_b64")

    if not np.any(v_real) or not np.any(v_sim):
        info["fallback_reason"] = "no_valid_frames"
        return 0.0, info

    # Use upper-tail (p99.5 / max) & active-bin count rather than p95 so sparse 2%-5% motion streams never false-fallback
    r_vals = e_real[v_real]
    s_vals = e_sim[v_sim]
    r_peak = float(np.percentile(r_vals, 99.5)) if r_vals.size else 0.0
    s_peak = float(np.percentile(s_vals, 99.5)) if s_vals.size else 0.0
    r_max = float(np.max(r_vals)) if r_vals.size else 0.0
    s_max = float(np.max(s_vals)) if s_vals.size else 0.0
    thr_r = max(0.015, 0.08 * max(r_peak, 0.5 * r_max))
    thr_s = max(0.015, 0.08 * max(s_peak, 0.5 * s_max))
    r_act_cnt = int(np.sum(r_vals > thr_r))
    s_act_cnt = int(np.sum(s_vals > thr_s))
    info["real_active_pct"] = round(100.0 * r_act_cnt / max(1, r_vals.size), 2)
    info["sim_active_pct"] = round(100.0 * s_act_cnt / max(1, s_vals.size), 2)
    if max(r_peak, r_max) < 0.03 or max(s_peak, s_max) < 0.03 or r_act_cnt < 4 or s_act_cnt < 4:
        info["fallback_reason"] = "low_motion_energy"
        return 0.0, info

    e_real_g = np.where(v_real & (e_real > thr_r), e_real, 0.0).astype(np.float64)
    e_sim_g = np.where(v_sim & (e_sim > thr_s), e_sim, 0.0).astype(np.float64)
    norm_r_full = float(np.linalg.norm(e_real_g))
    norm_s_full = float(np.linalg.norm(e_sim_g))
    if norm_r_full < 1e-6 or norm_s_full < 1e-6:
        info["fallback_reason"] = "low_motion_energy"
        return 0.0, info

    max_lag_bins = int(round(max_offset_ms / step_ms))

    best_corr = -1.0
    best_lag = 0
    for lag in range(-max_lag_bins, max_lag_bins + 1):
        if lag >= 0:
            if lag >= n_grid:
                continue
            vr = v_real[: n_grid - lag]
            vs = v_sim[lag:]
            ar = e_real_g[: n_grid - lag]
            bs = e_sim_g[lag:]
        else:
            alag = -lag
            if alag >= n_grid:
                continue
            vr = v_real[alag:]
            vs = v_sim[: n_grid - alag]
            ar = e_real_g[alag:]
            bs = e_sim_g[: n_grid - alag]

        ov = vr & vs
        if int(np.sum(ov)) < 8:
            continue
        # Full-energy-normalized cross-correlation on static-gated motion curves:
        # immune to static idle duration, constant-velocity ramps, and edge-lag shrinkage.
        dot_v = float(np.dot(ar[ov], bs[ov]))
        corr = dot_v / (norm_r_full * norm_s_full)
        if corr > best_corr + 1e-6 or (abs(corr - best_corr) <= 1e-6 and abs(lag) < abs(best_lag)):
            best_corr = corr
            best_lag = lag

    if best_corr < 0.0:
        info["fallback_reason"] = "no_overlapping_motion"
        return 0.0, info

    est_ms = round(float(best_lag * step_ms), 1)
    info["estimated_ms"] = est_ms
    info["correlation"] = round(float(best_corr), 4)
    if best_corr < float(min_corr):
        info["fallback"] = True
        info["fallback_reason"] = f"low_correlation({best_corr:.3f}<{min_corr:.2f})"
        info["applied_ms"] = 0.0
        return 0.0, info

    info["fallback"] = False
    info["fallback_reason"] = None
    info["applied_ms"] = est_ms
    return est_ms, info


def _build_timeline_samples(
    t_start,
    t_end,
    *,
    fps,
    speed,
    trim_idle_sec,
    real_recs,
    sim_recs,
    trace_recs,
    real_ts,
    sim_ts,
    sim_time_offset_ms=0.0,
):
    """Build output timeline `[(t_cur_ms, is_fast_fwd_idle), ...]` with optional Agent idle-gap compression."""
    step_ms = (1000.0 / fps) * speed
    if trim_idle_sec <= 1e-6 or t_end <= t_start + 1000.0:
        n_steps = max(1, int(math.floor((t_end - t_start) / max(1e-6, step_ms))) + 1)
        return [(min(t_end, t_start + k * step_ms), False) for k in range(n_steps)], {"idle_segments_trimmed": 0, "idle_seconds_saved": 0.0}

    # Build a 0.25s grid over [t_start, t_end] to classify ACTIVE vs IDLE windows
    grid_ms = 250.0
    n_grid = max(2, int(math.ceil((t_end - t_start) / grid_ms)) + 1)
    active = np.zeros(n_grid, dtype=bool)
    active[0] = True
    active[-1] = True

    # 1. Shadow commands mark activity (+/- 0.75s around every command, aligned to Real timeline)
    for rec in trace_recs:
        ts = rec.get("ts_ms")
        if ts is None:
            continue
        ts_f = float(ts) - float(sim_time_offset_ms)
        if ts_f < t_start - 1000.0 or ts_f > t_end + 1000.0:
            continue
        i0 = max(0, int(math.floor((ts_f - 750.0 - t_start) / grid_ms)))
        i1 = min(n_grid - 1, int(math.ceil((ts_f + 750.0 - t_start) / grid_ms)))
        active[i0 : i1 + 1] = True

    # 2. Sim stream state changes (arm motion, cmd change, pump or attachment change, aligned to Real timeline)
    prev_st = None
    for r in sim_recs:
        ts_f = float(r["ts_ms"]) - float(sim_time_offset_ms)
        st = r.get("state") or {}
        moved = bool(st.get("arm_moving", False))
        if prev_st is not None:
            if bool(st.get("pump_on")) != bool(prev_st.get("pump_on")):
                moved = True
            if (("attached_block" in st) != ("attached_block" in prev_st)
                    or st.get("attached_block") != prev_st.get("attached_block")):
                moved = True
            for k_xyz, tol in (("arm_cmd_xyz", 0.2), ("arm_actual_xyz", 0.6)):
                a, b = st.get(k_xyz), prev_st.get(k_xyz)
                if isinstance(a, list) and isinstance(b, list) and len(a) == 3 and len(b) == 3:
                    if max(abs(float(a[j]) - float(b[j])) for j in range(3)) > tol:
                        moved = True
        prev_st = st
        if moved and t_start - 500.0 <= ts_f <= t_end + 500.0:
            gi = int(np.clip(round((ts_f - t_start) / grid_ms), 0, n_grid - 1))
            active[max(0, gi - 1) : min(n_grid, gi + 2)] = True

    # 3. Extract maximal contiguous IDLE intervals > trim_idle_sec
    idle_runs = []
    i = 0
    while i < n_grid:
        if not active[i]:
            j = i
            while j < n_grid and not active[j]:
                j += 1
            seg_s = t_start + i * grid_ms
            seg_e = min(t_end, t_start + j * grid_ms)
            if (seg_e - seg_s) / 1000.0 > trim_idle_sec:
                idle_runs.append((seg_s, seg_e))
            i = j
        else:
            i += 1

    if not idle_runs:
        n_steps = max(1, int(math.floor((t_end - t_start) / max(1e-6, step_ms))) + 1)
        return [(min(t_end, t_start + k * step_ms), False) for k in range(n_steps)], {"idle_segments_trimmed": 0, "idle_seconds_saved": 0.0}

    # Build piecewise timeline: normal segments + (1.0s lead-in + 0.4s compressed middle + 1.0s lead-out)
    samples = []
    cur_t = t_start
    saved_s = 0.0
    ff_frames = max(1, int(round(0.4 * fps)))

    def _emit_normal(a_ms, b_ms):
        if b_ms <= a_ms:
            return
        n = max(1, int(math.floor((b_ms - a_ms) / max(1e-6, step_ms))) + 1)
        for k in range(n):
            t_v = a_ms + k * step_ms
            if t_v > b_ms:
                break
            samples.append((t_v, False))

    for idle_s, idle_e in idle_runs:
        dur_s = (idle_e - idle_s) / 1000.0
        edge_ms = min(1000.0, 0.35 * (idle_e - idle_s))
        mid_s = idle_s + edge_ms
        mid_e = idle_e - edge_ms
        _emit_normal(cur_t, mid_s)
        if mid_e > mid_s + 50.0:
            for m_i in range(ff_frames):
                frac = (m_i + 0.5) / float(ff_frames)
                samples.append((mid_s + frac * (mid_e - mid_s), True))
            saved_s += max(0.0, (mid_e - mid_s) / 1000.0 - 0.4 * speed)
            cur_t = mid_e
        else:
            cur_t = mid_s

    _emit_normal(cur_t, t_end)
    if not samples:
        samples = [(t_start, False)]
    return samples, {"idle_segments_trimmed": len(idle_runs), "idle_seconds_saved": round(saved_s, 2)}


def _build_fidelity_report(
    *,
    real_recs,
    sim_recs,
    trace_recs,
    shadow_report,
    perceive_events,
    block_top_centers,
    compiled_frames,
    duration_s,
    fps,
    speed,
    trim_idle_sec,
    idle_stats,
    timeline_mode,
    sync_dts,
    sim_time_offset_info=None,
    real_attached_arg=None,
    video_paths=None,
):
    by_cmd_type = {}
    ok_cnt = 0
    err_cnt = 0
    fw_acc = 0
    fw_drop = 0
    fw_pending = 0
    dropped_by_reason = {}

    trace_attached_seq = []
    trace_max_seal = 0.0
    capture_pairs = []

    # Index perceive_events by basename + timestamp for accurate multi-block matching
    pe_entries = []
    pe_by_name = {}
    for ev in (perceive_events or []):
        ts = ev.get("ts_ms")
        if ts is None:
            continue
        uv = _extract_cup_uv_from_obj(ev, block_top_centers=block_top_centers)
        if uv is None:
            continue
        bname = _basename_norm(ev.get("image"))
        item = (float(ts), bname, uv, ev)
        pe_entries.append(item)
        if bname:
            pe_by_name.setdefault(bname, []).append(item)
    pe_entries.sort(key=lambda x: x[0])
    pe_ts = [x[0] for x in pe_entries]

    sim_ts_all = [float(r["ts_ms"]) for r in sim_recs if r.get("ts_ms") is not None]

    for rec in trace_recs:
        ct = str(rec.get("cmd_type") or "unknown").lower()
        by_cmd_type[ct] = by_cmd_type.get(ct, 0) + 1
        sim = rec.get("sim") if isinstance(rec.get("sim"), dict) else {}
        if rec.get("ok", True):
            ok_cnt += 1
            decision = _firmware_status(sim)
            if decision == "pending":
                fw_pending += 1
            elif decision == "accepted":
                fw_acc += 1
            else:
                fw_drop += 1
                dr = str(sim.get("dropped_reason") or "unknown")
                dropped_by_reason[dr] = dropped_by_reason.get(dr, 0) + 1
        else:
            err_cnt += 1

        if sim.get("attached_block"):
            trace_attached_seq.append(str(sim["attached_block"]))
        if sim.get("cup_seal_coverage") is not None:
            trace_max_seal = max(trace_max_seal, float(sim["cup_seal_coverage"]))

        # Capture-frame cup UV consistency (basename + ts_ms <= 5000ms matching)
        if ct == "capture":
            tr_ts = float(rec["ts_ms"]) if rec.get("ts_ms") is not None else None
            sim_uv = sim.get("sim_cup_uv")
            if sim_uv is None and sim_ts_all and tr_ts is not None:
                si = _nearest_index(sim_ts_all, tr_ts)
                if abs(sim_ts_all[si] - tr_ts) <= 2000.0:
                    row = sim_recs[si]
                    meta = row.get("first_meta")
                    if meta is None or meta.get("same_state_seq") is True:
                        sim_uv = (row.get("state") or {}).get("sim_cup_uv")

            rm = rec.get("real_meta") if isinstance(rec.get("real_meta"), dict) else {}
            real_uv = _extract_cup_uv_from_obj(rm, block_top_centers=block_top_centers)
            matched_image = _basename_norm(rm.get("real_image") or rm.get("image"))
            match_dt_ms = 0.0

            if real_uv is None and tr_ts is not None:
                # 1) Primary match: exact basename + ts_ms window <= 5000 ms
                if matched_image and matched_image in pe_by_name:
                    best_pe = None
                    for ev_ts, _, ev_uv, _ in pe_by_name[matched_image]:
                        dt = abs(ev_ts - tr_ts)
                        if dt <= 5000.0 and (best_pe is None or dt < best_pe[0]):
                            best_pe = (dt, ev_uv)
                    if best_pe is not None:
                        match_dt_ms, real_uv = best_pe
                # 2) Fallback match: nearest perceive_event within <= 2500 ms if no basename
                if real_uv is None and not matched_image and pe_ts:
                    pi = _nearest_index(pe_ts, tr_ts)
                    dt = abs(pe_ts[pi] - tr_ts)
                    if dt <= 2500.0:
                        match_dt_ms = dt
                        real_uv = pe_entries[pi][2]
                        matched_image = pe_entries[pi][1]

            if (
                isinstance(sim_uv, (list, tuple)) and len(sim_uv) == 2
                and isinstance(real_uv, (list, tuple)) and len(real_uv) == 2
                and -100.0 <= float(sim_uv[0]) <= 740.0
                and -100.0 <= float(sim_uv[1]) <= 580.0
            ):
                du = float(real_uv[0]) - float(sim_uv[0])
                dv = float(real_uv[1]) - float(sim_uv[1])
                capture_pairs.append({
                    "seq": rec.get("seq"),
                    "ts_ms": rec.get("ts_ms"),
                    "image": matched_image or None,
                    "match_dt_ms": round(float(match_dt_ms), 1),
                    "real_cup_uv": [round(float(real_uv[0]), 2), round(float(real_uv[1]), 2)],
                    "sim_cup_uv": [round(float(sim_uv[0]), 2), round(float(sim_uv[1]), 2)],
                    "du_px": round(du, 2),
                    "dv_px": round(dv, 2),
                    "err_px": round(math.hypot(du, dv), 2),
                })

    sr_steps = (shadow_report.get("steps") if isinstance(shadow_report, dict) else None) or []
    total_cmds = len(trace_recs)
    if total_cmds == 0 and shadow_report:
        total_cmds = int(shadow_report.get("step_count", len(sr_steps)))
        ok_cnt = total_cmds
        fw_acc = int(shadow_report.get("accepted_count", 0))
        fw_drop = int(shadow_report.get("dropped_count", 0))
        fw_pending = int(shadow_report.get("pending_count", 0))
        dropped_by_reason = dict(shadow_report.get("dropped_by_reason") or {})
        for st in sr_steps:
            ct = str(st.get("cmd_type") or "unknown").lower()
            by_cmd_type[ct] = by_cmd_type.get(ct, 0) + 1
            if st.get("attached_block"):
                trace_attached_seq.append(str(st["attached_block"]))
            if st.get("cup_seal_coverage") is not None:
                trace_max_seal = max(trace_max_seal, float(st["cup_seal_coverage"]))

    sim_stream_attached = []
    sim_stream_max_seal = 0.0
    sim_pump_on_frames = 0
    for r in sim_recs:
        st = r.get("state") or {}
        if st.get("pump_on"):
            sim_pump_on_frames += 1
        if st.get("attached_block"):
            sim_stream_attached.append(str(st["attached_block"]))
        if st.get("cup_seal_coverage") is not None:
            sim_stream_max_seal = max(sim_stream_max_seal, float(st["cup_seal_coverage"]))

    all_attached = []
    for nm in (sim_stream_attached + trace_attached_seq):
        if nm not in all_attached:
            all_attached.append(nm)
    sim_max_seal = round(max(sim_stream_max_seal, trace_max_seal), 4)
    # A recorded release is explicit. Never substitute an earlier positive attachment.
    final_state = (sim_recs[-1].get("state") or {}) if sim_recs else (
        (trace_recs[-1].get("sim") or {}) if trace_recs else {})
    sim_final_attached = final_state.get("attached_block")

    real_outcome = real_attached_arg
    if not real_outcome:
        for rec in reversed(trace_recs):
            rm = rec.get("real_meta") if isinstance(rec.get("real_meta"), dict) else {}
            if rm.get("attached_block") or rm.get("grasp_result") or rm.get("picked"):
                real_outcome = rm.get("attached_block") or rm.get("grasp_result") or ("PICKED" if rm.get("picked") else None)
                break
    if not real_outcome and perceive_events:
        if any(bool(ev.get("contact")) for ev in perceive_events):
            real_outcome = "CONTACT_DETECTED"

    uv_errs = [p["err_px"] for p in capture_pairs]
    mean_uv_err = round(float(np.mean(uv_errs)), 2) if uv_errs else None
    med_uv_err = round(float(np.median(uv_errs)), 2) if uv_errs else None
    max_uv_err = round(float(np.max(uv_errs)), 2) if uv_errs else None

    fw_total = fw_acc + fw_drop
    fw_accept_rate = round(100.0 * fw_acc / fw_total, 2) if fw_total > 0 else None

    med_sync_dt = round(float(np.median(sync_dts)), 1) if sync_dts else None
    max_sync_dt = round(float(np.max(sync_dts)), 1) if sync_dts else None

    outcome_match = None
    if real_outcome is not None:
        r_yes = str(real_outcome).strip().lower() not in ("none", "false", "0", "failed", "miss", "")
        s_yes = bool(all_attached)
        outcome_match = bool(r_yes == s_yes)

    off_info = sim_time_offset_info if isinstance(sim_time_offset_info, dict) else {
        "mode": "manual",
        "applied_ms": 0.0,
        "estimated_ms": None,
        "correlation": None,
        "fallback": False,
        "fallback_reason": None,
    }

    return {
        "camera_inputs": {
            "original_wh": list(NATIVE_WH),
            "sim_endpoint": NATIVE_PATH,
            "native_png_records": sum(bool(r.get("first_meta")) for r in sim_recs),
            "source_header_missing": sum(bool(r.get("first_meta")) and r["first_meta"].get("source") is None
                                          for r in sim_recs),
            "legacy_unverified": sum(bool(r.get("first_b64")) and not r.get("first_meta") for r in sim_recs),
            "state_seq_mismatch": sum((r.get("first_meta") or {}).get("same_state_seq") is False for r in sim_recs),
            "exposure_verified": False,
        },
        "timeline": {
            "mode": timeline_mode,
            "real_stream_frames": len(real_recs),
            "sim_stream_frames": len(sim_recs),
            "compiled_frames": int(compiled_frames),
            "fps": float(fps),
            "speed": float(speed),
            "trim_idle_sec": float(trim_idle_sec),
            "idle_segments_trimmed": int((idle_stats or {}).get("idle_segments_trimmed", 0)),
            "idle_seconds_saved": float((idle_stats or {}).get("idle_seconds_saved", 0.0)),
            "sim_time_offset_mode": str(off_info.get("mode", "manual")),
            "sim_time_offset_ms": round(float(off_info.get("applied_ms", 0.0)), 1),
            "sim_time_offset_auto_estimated_ms": off_info.get("estimated_ms"),
            "sim_time_offset_auto_corr": off_info.get("correlation"),
            "sim_time_offset_auto_fallback": bool(off_info.get("fallback", False)),
            "sim_time_offset_auto_fallback_reason": off_info.get("fallback_reason"),
            "duration_s": round(float(duration_s), 2),
            "median_sync_dt_ms": med_sync_dt,
            "max_sync_dt_ms": max_sync_dt,
        },
        "shadow_commands": {
            "total_commands": int(total_cmds),
            "ok_commands": int(ok_cnt),
            "error_commands": int(err_cnt),
            "by_cmd_type": by_cmd_type,
            "firmware_accepted_count": int(fw_acc),
            "firmware_dropped_count": int(fw_drop),
            "firmware_pending_count": int(fw_pending),
            "firmware_accept_rate_pct": fw_accept_rate,
            "dropped_by_reason": dropped_by_reason,
            "shadow_report_step_count": int(shadow_report.get("step_count", len(sr_steps))) if isinstance(shadow_report, dict) else None,
        },
        "cup_uv_consistency": {
            "matched_capture_count": len(capture_pairs),
            "mean_err_px": mean_uv_err,
            "median_err_px": med_uv_err,
            "max_err_px": max_uv_err,
            "block_top_centers_used": block_top_centers,
            "samples": capture_pairs,
        },
        "suction_outcome": {
            "real_outcome": real_outcome if real_outcome is not None else "not_provided",
            "sim_ever_attached": bool(all_attached),
            "sim_attached_blocks": all_attached,
            "sim_final_attached_block": sim_final_attached,
            "sim_final_attachment_known": "attached_block" in final_state,
            "sim_final_attachment_status": _attachment_status(final_state),
            "sim_final_source": "last_state_poll" if sim_recs else ("last_trace" if trace_recs else None),
            "outcome_match_basis": "ever_attached",
            "sim_max_cup_seal_coverage": sim_max_seal,
            "sim_pump_on_frames": int(sim_pump_on_frames),
            "outcome_match": outcome_match,
        },
        "videos": video_paths or {},
    }


def _render_fidelity_markdown(rep):
    tl = rep["timeline"]
    sc = rep["shadow_commands"]
    rate = sc["firmware_accept_rate_pct"]
    rate_text = f"{rate}%" if rate is not None else "n/a"
    uv = rep["cup_uv_consistency"]
    so = rep["suction_outcome"]
    vids = rep.get("videos") or {}
    attachment = so["sim_final_attachment_status"]
    if attachment == "ATTACHED":
        attachment += f" ({so['sim_final_attached_block']})"

    off_mode = tl.get("sim_time_offset_mode", "manual")
    off_ms = tl.get("sim_time_offset_ms", 0.0)
    if off_mode == "auto":
        est_s = f"{tl.get('sim_time_offset_auto_estimated_ms')} ms" if tl.get("sim_time_offset_auto_estimated_ms") is not None else "n/a"
        corr_s = f"{tl.get('sim_time_offset_auto_corr')}" if tl.get("sim_time_offset_auto_corr") is not None else "n/a"
        fb_s = f", fallback={tl.get('sim_time_offset_auto_fallback_reason')}" if tl.get("sim_time_offset_auto_fallback") else ""
        off_desc = f"`{off_ms:+.1f} ms` (`mode=auto`, estimated=`{est_s}`, corr=`{corr_s}`{fb_s})"
    else:
        off_desc = f"`{off_ms:+.1f} ms` (`mode=manual`)"

    lines = [
        "# Real-to-Sim Shadow Fidelity Report",
        "",
        "## 1. Timeline & Synchronization",
        "",
        f"Native PNG records {rep['camera_inputs']['native_png_records']}. "
        f"Unverified legacy FPV records {rep['camera_inputs']['legacy_unverified']}. "
        "Presentation videos may be resampled. Exposure timing is unknown.",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Alignment Mode | `{tl['mode']}` |",
        f"| Real Stream Frames | `{tl['real_stream_frames']}` |",
        f"| Sim Stream Frames | `{tl['sim_stream_frames']}` |",
        f"| Compiled Output Frames | `{tl['compiled_frames']}` (`{tl['duration_s']} s` @ `{tl['fps']} FPS`, speed `{tl['speed']}x`) |",
        f"| Idle Compression | `trim_idle_sec={tl['trim_idle_sec']}s` (trimmed `{tl['idle_segments_trimmed']}` gaps, saved `{tl['idle_seconds_saved']}s`) |",
        f"| Sim Time Offset | {off_desc} |",
        f"| Sync Delta (median / max) | `{tl['median_sync_dt_ms']} ms` / `{tl['max_sync_dt_ms']} ms` |",
        "",
        "## 2. Shadow Command & Firmware Delivery",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Total Shadow Commands | `{sc['total_commands']}` (OK: `{sc['ok_commands']}`, Errors: `{sc['error_commands']}`) |",
        f"| By Command Type | `{json.dumps(sc['by_cmd_type'], ensure_ascii=False)}` |",
        f"| Firmware Accepted / Dropped / Pending | {sc['firmware_accepted_count']} / {sc['firmware_dropped_count']} / {sc.get('firmware_pending_count', 0)} |",
        f"| Acceptance rate among decided commands | {rate_text} |",
        f"| Dropped by Reason | `{json.dumps(sc['dropped_by_reason'], ensure_ascii=False)}` |",
        "",
        "## 3. Capture-Frame Cup Pixel Consistency (Real vs Sim `sim_cup_uv`)",
        "",
        f"- Matched capture pairs: **`{uv['matched_capture_count']}`**",
        f"- Median / Mean / Max pixel error: **`{uv['median_err_px']} px`** / **`{uv['mean_err_px']} px`** / **`{uv['max_err_px']} px`**",
        "",
    ]
    if uv["samples"]:
        lines.extend([
            "| Seq | Image | Real Cup UV (px) | Sim Cup UV (px) | du (px) | dv (px) | Error (px) |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ])
        for s in uv["samples"]:
            lines.append(
                f"| `{s['seq']}` | `{s.get('image') or '-'}` | `{s['real_cup_uv']}` | `{s['sim_cup_uv']}` | `{s['du_px']:+.1f}` | `{s['dv_px']:+.1f}` | `{s['err_px']:.2f}` |"
            )
        lines.append("")

    lines.extend([
        "## 4. Suction & Grasp Outcome Comparison",
        "",
        "| Metric | Real c55 | Sim Twin |",
        "| :--- | :--- | :--- |",
        f"| Grasp / Attached | `{so['real_outcome']}` | `{so['sim_attached_blocks'] or 'NONE'}` (final `{attachment}`) |",
        f"| Max Cup Seal Coverage | — | `{so['sim_max_cup_seal_coverage'] * 100.0:.1f}%` |",
        f"| Pump ON Frames | — | `{so['sim_pump_on_frames']}` |",
        f"| Outcome Match (ever attached) | `{so['outcome_match']}` | — |",
        "",
        "## 5. Output Video Artifacts",
        "",
    ])
    source = (rep.get("sources") or {}).get("sim")
    if source:
        lines.append("Recorder close verified." if source["verified_close"] else
                     "Recovery only. The recorder close could not be verified.")
        lines.append("Equal receive times do not establish simultaneous exposure.")
    for key, label in (("last_pair", "Last video pair"), ("last_exact_pair", "Last equal receive times")):
        item = rep.get(key)
        if item:
            where = f"at output {item['output_index']}" if item["output_index"] is not None else "in the sources"
            lines.append(f"{label} ({item['pair_kind']}) {where}. "
                         f"Real #{item['real_index']} at {item['real_ts_ms']} ms, "
                         f"sim #{item['sim_index']} at {item['sim_ts_ms']} ms. "
                         f"Corrected difference {item['sync_dt_ms']} ms.")
        else:
            lines.append(f"{label} unavailable.")
    end = rep.get("terminal")
    if end and end.get("separate_end_times"):
        lines.append(f"Independent endpoints, {end['sync_dt_ms']} ms apart after correction. "
                     f"Real #{end['real_index']} at {end['real_ts_ms']} ms (reused {end['real_reused']}). "
                     f"Sim #{end['sim_index']} at {end['sim_ts_ms']} ms (reused {end['sim_reused']}).")
    if end:
        lines.extend([
            f"Selected simulator record {end['sim_index']} at {end['sim_ts_ms']} ms. "
            f"Video index {end.get('output_index', 'n/a')}. Frame and state sequences match "
            f"`{end.get('same_state_seq')}`. The final state is the last selected poll.",
            f"FPV SHA-256 `{end.get('first_sha256')}`. Separate end times "
            f"`{end.get('separate_end_times', 'n/a')}`.", "",
        ])
    for k, vp in vids.items():
        lines.append(f"- **{k}**: `{vp}`")
    lines.append("")
    return "\n".join(lines)


class _FrameRef:
    """One immutable image in a binary sidecar or one field of a legacy JSON line."""

    __slots__ = ("path", "start", "length", "key", "sha256")

    def __init__(self, path, start, length, key, sha256):
        self.path, self.start, self.length = path, start, length
        self.key, self.sha256 = key, sha256

    def read(self):
        with self.path.open("rb") as stream:
            stream.seek(self.start)
            raw = stream.read(self.length)
        if len(raw) != self.length:
            raise ValueError(f"Truncated frame at {self.path}:{self.start}")
        if self.key:
            raw = base64.b64decode(json.loads(raw)[self.key], validate=True)
        if hashlib.sha256(raw).hexdigest() != self.sha256:
            raise ValueError(f"Frame SHA-256 mismatch at {self.path}:{self.start}")
        return raw


def _decode_frame(value):
    return _decode_img_bytes(value.read()) if isinstance(value, _FrameRef) else _decode_b64_bgr(value)


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _media_index(path, *, sim):
    """Validate each input before opening video outputs. Keep offsets and metadata only."""
    if not path:
        return [], None
    path = _norm_path(path)
    status_path = path.with_name("_sim_recorder_status.json")
    blob = path.with_suffix(".frames")
    status = {}
    if sim and path.name == "_sim_stream.jsonl" and status_path.is_file():
        status = json.loads(status_path.read_bytes())
        if not isinstance(status, dict):
            raise ValueError("Invalid recorder status")
        if status.get("state") != "STOPPED":
            raise ValueError(f"Recording is not STOPPED: {status.get('state')}")
    keys = ("first_b64", "third_b64") if sim else ("b64",)
    packed = False
    digest = hashlib.sha256()
    rows = []
    # Bound an individual malformed line or sidecar reference, even if a newline was lost.
    limit = 32 * 1024 * 1024
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline(limit + 1)
            if not line:
                break
            if len(line) > limit:
                raise ValueError(f"Media row exceeds 32 MiB at {path}:{offset}")
            digest.update(line)
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if not isinstance(data, dict) or not math.isfinite(float(data["ts_ms"])):
                    raise ValueError("Expected a timestamped media row")
                if not isinstance(data.get("state", {}), dict) and data.get("state") is not None:
                    raise ValueError("Invalid frame state")
                if not isinstance(data.get("first_meta", {}), dict) and data.get("first_meta") is not None:
                    raise ValueError("Invalid frame metadata")
                if rows and float(data["ts_ms"]) < float(rows[-1]["ts_ms"]):
                    raise ValueError("Timestamp moved backwards. Cannot infer terminal order")
                # Exclude arbitrary payloads (e.g. annotated images) from the resident index.
                row = {k: data[k] for k in ("ts_ms", "seq", "frame_seq", "received_mono_ns",
                                            "poll_complete_ms", "first_meta", "state") if k in data}
                if rows and packed != ("packed_v1" in data):
                    raise ValueError("Mixed recording formats")
                packed = "packed_v1" in data
                if packed and (not sim or not data.get("first_meta") or any(k in data for k in keys)):
                    raise ValueError("Invalid packed recording")
                for key in keys:
                    if packed:
                        item = data["packed_v1"][key.split("_")[0]]
                        start, size = item["offset"], item["size"]
                        if type(start) is not int or type(size) is not int or start < 0 or not 0 < size <= limit:
                            raise ValueError("Invalid payload range")
                        ref = _FrameRef(blob, start, size, None, item["sha256"])
                        raw = ref.read()
                    elif data.get(key):
                        raw = base64.b64decode(data[key], validate=True)
                        ref = _FrameRef(path, offset, len(line), key, hashlib.sha256(raw).hexdigest())
                    else:
                        continue
                    if key == "third_b64":
                        if _decode_img_bytes(raw) is None:
                            raise ValueError("Unreadable third-person image")
                    else:
                        _check_stream_frame(data, key, raw=raw)
                    row[key] = ref
                if not any(k in row for k in keys) or (row.get("first_meta") and "first_b64" not in row):
                    raise ValueError("Missing image payload")
                rows.append(row)
            except (TypeError, KeyError, ValueError, OSError, OverflowError, cv2.error) as exc:
                raise ValueError(f"Invalid media at {path}, byte {offset}: {exc}") from exc

    if not rows:
        raise ValueError(f"Empty recording: {path}")
    if packed and not status:
        raise ValueError("Packed media requires _sim_stream.jsonl and its STOPPED recorder status")
    if status and (type(status.get("frames")) is not int or status["frames"] != len(rows)):
        raise ValueError("Recorder frame count mismatch")
    if packed or "index_sha256" in status:
        if (status.get("index_sha256") != digest.hexdigest()
                or status.get("storage") != ("packed" if packed else "inline")
                or status.get("index_bytes") != path.stat().st_size):
            raise ValueError("Recorder index mismatch")
        tail = rows[-1]
        expected = dict(index=len(rows) - 1, ts_ms=tail["ts_ms"], first_meta=tail.get("first_meta"),
                        state=tail.get("state"))
        if status.get("last_frame") != expected:
            raise ValueError("Recorder terminal record mismatch")
        if packed and status.get("payload_file", blob.name) != blob.name:
            raise ValueError("Recorder payload filename mismatch")
        if not packed and (status.get("payload_file") is not None or status.get("payload_bytes", 0) != 0
                           or status.get("payload_sha256") is not None):
            raise ValueError("Inline receipt refers to an external payload")
    if packed and (blob.stat().st_size != status.get("payload_bytes")
                   or _file_sha256(blob) != status.get("payload_sha256")):
        raise ValueError("Recorder payload mismatch")
    info = dict(name=path.name, storage="packed" if packed else "inline", frames=len(rows),
                index_bytes=path.stat().st_size, index_sha256=digest.hexdigest(),
                payload_bytes=status.get("payload_bytes", 0), payload_sha256=status.get("payload_sha256"),
                recorder=status.get("state"), reason=status.get("reason"), poll_errors=status.get("errors"),
                verified_close=bool(status.get("index_sha256")))
    return rows, info


def _check_stream_frame(rec, key, *, raw=None):
    """Verify the input grid before alignment, measurement or presentation resizing."""
    if raw is None:
        if not rec.get(key):
            return
        raw = base64.b64decode(rec[key], validate=True)
    meta = rec.get("first_meta") if key == "first_b64" else None
    if meta is None:
        _require_native(_decode_img_bytes(raw), key)
        return
    if (meta.get("endpoint") != NATIVE_PATH or meta.get("original_wh") != list(NATIVE_WH)
            or meta.get("source") not in ("native", None) or meta.get("encoding") != "png"
            or meta.get("optics") == "remap-failed"
            or meta.get("sha256") != hashlib.sha256(raw).hexdigest()):
        raise ValueError("Invalid FPV source, dimensions or SHA-256 in first_meta")
    if meta.get("same_state_seq") is not None:
        seq = meta.get("seq")
        state_seq = (rec.get("state") or {}).get("frame_seq")
        if (seq is None or state_seq is None or state_seq != meta.get("state_seq")
                or meta["same_state_seq"] is not (seq == state_seq)):
            raise ValueError("Inconsistent FPV and state sequence numbers")
    _native_png(raw)


def _attachment_status(state):
    if not state or "attached_block" not in state:
        return "UNKNOWN"
    return "NONE" if state["attached_block"] is None else "ATTACHED"


def _end_record(sim, si):
    meta = sim.get("first_meta") or {}
    return dict(sim_index=si, sim_ts_ms=sim["ts_ms"],
                sim_seq=meta.get("seq", sim.get("seq", sim.get("frame_seq"))),
                sim_received_mono_ns=sim.get("received_mono_ns"),
                first_sha256=getattr(sim.get("first_b64"), "sha256", None),
                third_sha256=getattr(sim.get("third_b64"), "sha256", None),
                first_meta=meta or {"source": "legacy-unverified" if sim.get("first_b64") else "missing",
                                    "original_wh": list(NATIVE_WH) if sim.get("first_b64") else None},
                same_state_seq=meta.get("same_state_seq"), state=sim.get("state"),
                attachment_status=_attachment_status(sim.get("state")),
                poll_complete_ms=sim.get("poll_complete_ms"))


def _last_exact_indices(real_ts, sim_ts, offset):
    """Latest equal receive times after offset correction. Prefer the last duplicate."""
    ri, si = len(real_ts) - 1, len(sim_ts) - 1
    while ri >= 0 and si >= 0:
        delta = real_ts[ri] - (sim_ts[si] - offset)
        if delta == 0:
            return ri, si
        if delta > 0:
            ri -= 1
        else:
            si -= 1
    return None


def _pair_info(ri, si, real_ts, sim_ts, offset, output_index=None):
    delta = abs(real_ts[ri] - (sim_ts[si] - offset))
    return dict(real_index=ri, sim_index=si, real_ts_ms=real_ts[ri], sim_ts_ms=sim_ts[si],
                offset_ms=offset, sync_dt_ms=delta, output_index=output_index,
                pair_kind="exact" if delta == 0 else "nearest")


def _pin_terminal(samples, real_ts, sim_ts, offset, explicit):
    """Include the selected record by index, even when adjacent timestamps coincide."""
    si = len(sim_ts) - 1
    sim_end = sim_ts[si] - offset
    ri = _nearest_index(real_ts, sim_end) if explicit else len(real_ts) - 1
    if explicit and real_ts[ri] == sim_end:
        ri = bisect.bisect_right(real_ts, sim_end) - 1
    end = sim_end if explicit else max(real_ts[ri], sim_end)
    last = samples[-1][0]
    already_selected = (_nearest_index(real_ts, last) == ri and
                        _nearest_index(sim_ts, last + offset) == si)
    if already_selected:
        samples[-1] = (end, False)
    else:
        samples.append((end, False))
    return ri, si, not already_selected


def _video_samples(samples, real_ts, sim_ts, offset, explicit, disjoint, exact):
    """Keep the last exact source pair even if trimming or the FPS grid skipped it."""
    ri, si, appended = _pin_terminal(samples, real_ts, sim_ts, offset, explicit)
    endpoint = (*samples[-1], ri, si)
    if disjoint:
        return [endpoint], False, None, None
    plan = [(t, ff, _nearest_index(real_ts, t), _nearest_index(sim_ts, t + offset))
            for t, ff in samples[:-1]]
    plan.append(endpoint)
    exact_pos = None
    if exact is not None:
        exact_pos = next((i for i in reversed(range(len(plan))) if plan[i][2:] == exact), None)
        if exact_pos is None:
            t = real_ts[exact[0]]
            exact_pos = bisect.bisect_right(plan, t, key=lambda row: row[0])
            plan.insert(exact_pos, (t, False, *exact))
    # An unmatched endpoint has two clocks and contributes no synchronization sample.
    pair_pos = len(plan) - 1 - int(real_ts[ri] != sim_ts[si] - offset)
    return plan, appended, pair_pos if pair_pos >= 0 else None, exact_pos


def cmd_compile(args):
    out_dir = _norm_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    real_recs, real_info = _media_index(args.real_stream, sim=False)
    sim_recs, sim_info = _media_index(args.sim_stream, sim=True)
    requested = getattr(args, "end_sim_index", None)
    if requested is not None:
        if not 0 <= requested < len(sim_recs):
            raise ValueError("--end-sim-index must name a zero-based frame in the simulation stream")
        sim_recs = sim_recs[:requested + 1]

    if not args.report_only:
        if not real_recs:
            raise RuntimeError(f"no valid frames found in --real-stream: {args.real_stream}")
        if not sim_recs:
            raise RuntimeError(f"no valid frames found in --sim-stream: {args.sim_stream}")

    # Load & merge one or more shadow_trace.jsonl files
    trace_recs = []
    search_dirs = [out_dir]
    for raw_t in (args.shadow_trace or []):
        for item in str(raw_t).split(","):
            item = item.strip()
            if item:
                p_it = _norm_path(item)
                search_dirs.append(p_it.parent)
                trace_recs.extend(_load_jsonl(p_it))
    trace_recs.sort(key=lambda r: (float(r.get("ts_ms", 0.0)), int(r.get("seq", 0) or 0)))

    # Load optional shadow_report.json
    shadow_report = None
    sr_path = _norm_path(args.shadow_report) if args.shadow_report else (out_dir / "shadow_report.json")
    if sr_path.is_file():
        search_dirs.append(sr_path.parent)
        try:
            shadow_report = json.loads(sr_path.read_text(encoding="utf-8"))
        except Exception:
            shadow_report = None

    # Load optional perceive_events.jsonl files
    perceive_events = []
    for raw_pe in (args.perceive_events or []):
        for item in str(raw_pe).split(","):
            item = item.strip()
            if item:
                p_pe = _norm_path(item)
                search_dirs.append(p_pe.parent)
                perceive_events.extend(_load_jsonl(p_pe))
    perceive_events.sort(key=lambda r: float(r.get("ts_ms", 0.0)))

    block_top_centers = _discover_block_top_centers(search_dirs, explicit_perceive_jsons=args.perceive_json)

    fps = max(1.0, min(60.0, float(args.fps)))
    speed = max(0.1, min(16.0, float(args.speed)))
    trim_idle_sec = max(0.0, float(args.trim_idle_sec))

    raw_offset = str(getattr(args, "sim_time_offset_ms", "0.0") or "0.0").strip().lower()
    if raw_offset == "auto":
        sim_time_offset_ms, sim_time_offset_info = _estimate_sim_time_offset_auto(real_recs, sim_recs)
    else:
        try:
            sim_time_offset_ms = float(raw_offset)
        except ValueError as exc:
            raise RuntimeError(f"invalid --sim-time-offset-ms value: {args.sim_time_offset_ms!r} (expected float or 'auto')") from exc
        sim_time_offset_info = {
            "mode": "manual",
            "applied_ms": round(sim_time_offset_ms, 1),
            "estimated_ms": None,
            "correlation": None,
            "fallback": False,
            "fallback_reason": None,
        }

    if not math.isfinite(sim_time_offset_ms):
        raise ValueError("Non-finite simulation offset")
    if requested is not None:
        end_ms = float(sim_recs[-1]["ts_ms"])
        trace_recs = [r for r in trace_recs if float(r.get("ts_ms", 0)) <= end_ms]
        perceive_events = [r for r in perceive_events if float(r.get("ts_ms", 0)) <= end_ms - sim_time_offset_ms]

    sources = dict(real=real_info, sim=sim_info, requested_sim_index=requested)
    real_ts = [float(r["ts_ms"]) for r in real_recs]
    sim_ts = [float(r["ts_ms"]) for r in sim_recs]
    exact = _last_exact_indices(real_ts, sim_ts, sim_time_offset_ms)
    if args.report_only:
        rep = _build_fidelity_report(
            real_recs=real_recs,
            sim_recs=sim_recs,
            trace_recs=trace_recs,
            shadow_report=shadow_report,
            perceive_events=perceive_events,
            block_top_centers=block_top_centers,
            compiled_frames=0,
            duration_s=0.0,
            fps=fps,
            speed=speed,
            trim_idle_sec=trim_idle_sec,
            idle_stats={"idle_segments_trimmed": 0, "idle_seconds_saved": 0.0},
            timeline_mode="report_only",
            sync_dts=[],
            sim_time_offset_info=sim_time_offset_info,
            real_attached_arg=args.real_attached,
            video_paths={},
        )
        rep["sources"] = sources
        rep["terminal"] = _end_record(sim_recs[-1], len(sim_recs) - 1) if sim_recs else None
        rep["last_pair"] = None  # No output timeline in report-only mode.
        rep["last_exact_pair"] = _pair_info(*exact, real_ts, sim_ts, sim_time_offset_ms) if exact else None
        rep_json_path = out_dir / "fidelity_report.json"
        rep_md_path = out_dir / "fidelity_report.md"
        _atomic_write_json(rep_json_path, rep)
        rep_md_path.write_text(_render_fidelity_markdown(rep), encoding="utf-8")
        print(json.dumps({
            "status": "REPORT_COMPILED",
            "terminal": rep["terminal"],
            "last_exact_pair": rep["last_exact_pair"],
            "sim_time_offset": sim_time_offset_info,
            "fidelity_report_json": str(rep_json_path.as_posix()),
            "fidelity_report_md": str(rep_md_path.as_posix()),
            "shadow_commands": rep["shadow_commands"],
            "cup_uv_consistency": {k: v for k, v in rep["cup_uv_consistency"].items() if k != "samples"},
            "suction_outcome": rep["suction_outcome"],
        }, ensure_ascii=False, indent=2))
        return 0

    overlay_trace = trace_recs
    if not overlay_trace and shadow_report:
        overlay_trace = sorted(
            ({"ts_ms": step["ts_ms"], "sim": step} for step in shadow_report.get("steps") or []
             if step.get("ts_ms") is not None),
            key=lambda item: float(item["ts_ms"]),
        )
    trace_ts = [float(r.get("ts_ms", 0.0)) for r in overlay_trace]

    t_start = max(real_ts[0], sim_ts[0] - sim_time_offset_ms)
    t_end = min(real_ts[-1], sim_ts[-1] - sim_time_offset_ms)
    if t_end >= t_start:
        timeline_mode = "intersection"
    else:
        # No shared clock interval. Never synthesize an arbitrarily long gap.
        timeline_mode = "separate_endpoints"
        t_start = t_end = sim_ts[-1] - sim_time_offset_ms

    timeline_samples, idle_stats = _build_timeline_samples(
        t_start,
        t_end,
        fps=fps,
        speed=speed,
        trim_idle_sec=trim_idle_sec,
        real_recs=real_recs,
        sim_recs=sim_recs,
        trace_recs=trace_recs,
        real_ts=real_ts,
        sim_ts=sim_ts,
        sim_time_offset_ms=sim_time_offset_ms,
    )

    plan, appended, pair_pos, exact_pos = _video_samples(
        timeline_samples, real_ts, sim_ts, sim_time_offset_ms, requested is not None,
        timeline_mode == "separate_endpoints", exact)
    last_pair = last_exact = None
    prev_ri = prev_si = None
    pane_w, pane_h = 640, int(args.pane_height)
    bar_h = 80
    div_w = 2
    tri_w = pane_w * 3 + div_w * 2
    tri_h = bar_h + pane_h

    p_3pane = out_dir / "video_real_vs_sim_3pane.mp4"
    p_real = out_dir / "video_real_fpv.mp4"
    p_sim_dual = out_dir / "video_sim_dualview.mp4"
    p_sim_fp = out_dir / "video_sim_first.mp4"
    p_sim_tp = out_dir / "video_sim_third.mp4"

    fonts = _load_ui_fonts()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw_3 = cv2.VideoWriter(str(p_3pane), fourcc, fps, (tri_w, tri_h))
    vw_r = cv2.VideoWriter(str(p_real), fourcc, fps, (pane_w, pane_h))
    vw_d = cv2.VideoWriter(str(p_sim_dual), fourcc, fps, (pane_w * 2, pane_h))
    vw_sf = cv2.VideoWriter(str(p_sim_fp), fourcc, fps, (pane_w, pane_h))
    vw_st = cv2.VideoWriter(str(p_sim_tp), fourcc, fps, (pane_w, pane_h))
    writers = (vw_3, vw_r, vw_d, vw_sf, vw_st)
    if not all(w.isOpened() for w in writers):
        for w in writers:
            w.release()
        raise RuntimeError("failed to open one or more OpenCV VideoWriter(mp4v) outputs")

    # Output time moves forward. Only a repeated nearest frame needs reuse.
    @lru_cache(maxsize=1)
    def _get_real_bgr(idx):
        return _resize_to_box(_decode_frame(real_recs[idx].get("b64")), pane_w, pane_h)

    @lru_cache(maxsize=1)
    def _get_sim_pair(idx):
        rec = sim_recs[idx]
        fp = _resize_to_box(_decode_frame(rec.get("first_b64")), pane_w, pane_h)
        tp = _resize_to_box(_decode_frame(rec.get("third_b64")), pane_w, pane_h)
        return fp, tp

    sync_dts = []
    compiled_frames = 0

    index_path = out_dir / "camera_frames.jsonl"
    index = None
    try:
        index = index_path.open("w", encoding="utf-8")
        for t_cur, is_ff, ri, si in plan:
            terminal = compiled_frames == len(plan) - 1
            pair = _pair_info(ri, si, real_ts, sim_ts, sim_time_offset_ms, compiled_frames)
            sync_dt = pair["sync_dt_ms"]
            separate = terminal and sync_dt > 0
            t_sim_q = sim_ts[si] if separate else t_cur + sim_time_offset_ms
            if not separate:
                sync_dts.append(sync_dt)
            if compiled_frames == pair_pos:
                last_pair = pair
            if compiled_frames == exact_pos:
                last_exact = pair

            r_bgr = _get_real_bgr(ri)
            sf_bgr, st_bgr = _get_sim_pair(si)
            st_dict = sim_recs[si].get("state") or {}

            cmd_xyz = st_dict.get("arm_cmd_xyz")
            pump_on = bool(st_dict.get("pump_on", False))
            attached_block = st_dict.get("attached_block")
            seal_cov = float(st_dict.get("cup_seal_coverage", 0.0) or 0.0)
            fw_source = st_dict

            if trace_ts:
                ti = _latest_le_index(trace_ts, t_sim_q)
                if ti >= 0:
                    tr = overlay_trace[ti]
                    sim_tr = tr.get("sim") if isinstance(tr.get("sim"), dict) else {}
                    if not cmd_xyz and sim_tr.get("sim_cmd_xyz"):
                        cmd_xyz = sim_tr["sim_cmd_xyz"]
                    elif tr.get("cmd_type") == "arm" and isinstance(tr.get("payload"), dict):
                        pl = tr["payload"]
                        if all(kk in pl for kk in ("x", "y", "z")):
                            cmd_xyz = [pl["x"], pl["y"], pl["z"]]
                    if (tr.get("ok", True) and abs(t_sim_q - trace_ts[ti]) <= 1500.0
                            and ("firmware_decided" in sim_tr or "accepted_by_firmware" in sim_tr)):
                        fw_source = sim_tr

            fw_status = None
            if "firmware_decided" in fw_source or "accepted_by_firmware" in fw_source:
                fw_status = _firmware_status(fw_source)
            fw_drop_r = (fw_source.get("dropped_reason") or "unknown") if fw_status == "dropped" else None

            elapsed_s = (t_cur - t_start) / 1000.0
            tri_bgr = _compose_3pane_frame(
                r_bgr,
                sf_bgr,
                st_bgr,
                elapsed_s=None if separate else elapsed_s,
                cmd_xyz=cmd_xyz,
                pump_on=pump_on,
                attached_block=attached_block,
                attachment_known="attached_block" in st_dict,
                seal_cov=seal_cov,
                sync_dt_ms=sync_dt,
                fw_dropped_reason=fw_drop_r,
                fw_status=fw_status,
                fast_fwd_idle=is_ff,
                fonts=fonts,
                pane_w=pane_w,
                pane_h=pane_h,
                bar_h=bar_h,
            )
            real, sim = real_recs[ri], sim_recs[si]
            entry = _end_record(sim, si)
            notices = []
            if terminal:
                notices.append("END / SEPARATE TIMES" if separate else "END")
            if compiled_frames == exact_pos:
                notices.append("LAST EXACT PAIR")
            elif compiled_frames == pair_pos:
                notices.append("LAST NEAREST PAIR")
            if separate or compiled_frames in (pair_pos, exact_pos):
                notices.append(f"REAL #{ri} {real['ts_ms']}ms / SIM #{si} {sim['ts_ms']}ms")
            if ri == prev_ri:
                notices.append("REAL REUSED")
            if si == prev_si:
                notices.append("SIM REUSED")
            if entry["same_state_seq"] is not True:
                notices.append("STATE SEQ MISMATCH" if entry["same_state_seq"] is False else "STATE SYNC UNKNOWN")
            if notices:
                cv2.putText(tri_bgr, " | ".join(notices), (20, 16), cv2.FONT_HERSHEY_SIMPLEX,
                            0.48, (75, 202, 255), 1, cv2.LINE_AA)
            dual_bgr = np.hstack([sf_bgr, st_bgr])

            vw_3.write(tri_bgr)
            vw_r.write(r_bgr)
            vw_d.write(dual_bgr)
            vw_sf.write(sf_bgr)
            vw_st.write(st_bgr)
            entry.update(
                output_index=compiled_frames, timeline_ms=None if separate else t_cur, pane_wh=[pane_w, pane_h],
                pair_kind="separate_endpoints" if separate else pair["pair_kind"],
                last_pair=compiled_frames == pair_pos, last_exact_pair=compiled_frames == exact_pos,
                real_reused=ri == prev_ri, sim_reused=si == prev_si,
                real_endpoint=ri == len(real_ts) - 1, sim_endpoint=si == len(sim_ts) - 1,
                terminal=terminal, separate_end_times=separate, sync_dt_ms=sync_dt,
                real_index=ri, real_ts_ms=real["ts_ms"], real_original_wh=list(NATIVE_WH),
                real_seq=real.get("seq", real.get("frame_seq")), real_sha256=real["b64"].sha256,
                real_received_mono_ns=real.get("received_mono_ns"),
                real_stream=Path(args.real_stream).name, sim_stream=Path(args.sim_stream).name,
                offset_ms=sim_time_offset_ms)
            index.write(json.dumps(entry, ensure_ascii=False) + "\n")
            prev_ri, prev_si = ri, si
            compiled_frames += 1
    finally:
        for w in writers:
            w.release()
        if index is not None:
            index.close()

    video_paths = {
        "video_real_vs_sim_3pane": str(p_3pane.as_posix()),
        "video_real_fpv": str(p_real.as_posix()),
        "video_sim_dualview": str(p_sim_dual.as_posix()),
        "video_sim_first": str(p_sim_fp.as_posix()),
        "video_sim_third": str(p_sim_tp.as_posix()),
    }
    # A writer can silently drop frames. Confirm the muxed count and read back the tail.
    for path in video_paths.values():
        cap = cv2.VideoCapture(path)
        try:
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != compiled_frames:
                raise RuntimeError(f"Encoded frame count mismatch: {path}")
            if compiled_frames > 1 and not cap.set(cv2.CAP_PROP_POS_FRAMES, compiled_frames - 1):
                raise RuntimeError(f"Cannot seek to terminal frame: {path}")
            if not cap.read()[0]:
                raise RuntimeError(f"Cannot decode terminal frame: {path}")
        finally:
            cap.release()
    duration_s = compiled_frames / fps
    rep = _build_fidelity_report(
        real_recs=real_recs,
        sim_recs=sim_recs,
        trace_recs=trace_recs,
        shadow_report=shadow_report,
        perceive_events=perceive_events,
        block_top_centers=block_top_centers,
        compiled_frames=compiled_frames,
        duration_s=duration_s,
        fps=fps,
        speed=speed,
        trim_idle_sec=trim_idle_sec,
        idle_stats=idle_stats,
        timeline_mode=timeline_mode,
        sync_dts=sync_dts,
        sim_time_offset_info=sim_time_offset_info,
        real_attached_arg=args.real_attached,
        video_paths=video_paths,
    )
    rep["sources"] = sources
    rep["terminal"] = entry
    rep["last_pair"] = last_pair
    rep["last_exact_pair"] = last_exact
    rep["timeline"]["terminal_appended"] = appended
    rep["timeline"]["mux_count_and_tail_checked"] = True
    rep["camera_inputs"]["frame_index"] = index_path.name
    rep_json_path = out_dir / "fidelity_report.json"
    rep_md_path = out_dir / "fidelity_report.md"
    _atomic_write_json(rep_json_path, rep)
    rep_md_path.write_text(_render_fidelity_markdown(rep), encoding="utf-8")

    out_summary = {
        "status": "COMPILED",
        "terminal": entry,
        "last_pair": last_pair,
        "last_exact_pair": last_exact,
        "compiled_frames": compiled_frames,
        "duration_s": round(duration_s, 2),
        "timeline_mode": timeline_mode,
        "sim_time_offset": sim_time_offset_info,
        "idle_stats": idle_stats,
        "videos": video_paths,
        "fidelity_report_json": str(rep_json_path.as_posix()),
        "fidelity_report_md": str(rep_md_path.as_posix()),
        "shadow_commands": rep["shadow_commands"],
        "cup_uv_consistency": {
            k: v for k, v in rep["cup_uv_consistency"].items() if k != "samples"
        },
        "suction_outcome": rep["suction_outcome"],
    }
    print(json.dumps(out_summary, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(
        prog="shadow_video_studio.py",
        description="Real-car <-> MuJoCo digital-twin scene sync, dual-view recorder, and 3-pane video compiler.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 1. sync-scene
    p_sync = sub.add_parser("sync-scene", help="Sync real tabletop blocks into MuJoCo sim via 4-corner geometric solver & render overlay.")
    p_sync.add_argument("--sim-url", default="http://127.0.0.1:8765")
    p_sync.add_argument("--real-scene", default=None, help="Real c55 overview PNG for overlay & fallback --auto-refine")
    p_sync.add_argument("--out-dir", default=None, help="Output dir for init_overlay_real_vs_sim.png & sync_scene_report.json")
    p_sync.add_argument("--overlay-name", default="init_overlay_real_vs_sim.png", help="Filename for 50/50 overlay PNG")
    p_sync.add_argument("--blocks-spec", default=None, help="JSON file or inline JSON specifying blocks/coords")
    p_sync.add_argument("--block", action="append", default=[], help="Repeatable manual block spec: color:size[:x,y[,yaw]] e.g. yellow:40:260,25,0")
    p_sync.add_argument("--scan-json", action="append", default=[], help="Repeatable perceive.json / scan.json / sync_blocks.json path(s)")
    p_sync.add_argument("--profile", default=None, help="Real camera_arm_profile.json (auto-syncs pitch/yaw/roll & profile-scaled arm_scale)")
    p_sync.add_argument("--arm-anchors", default=None, help="JSON file or inline list of >=2 real {cmd_xyz, cup_uv} anchors for in-situ arm_scale fit")
    p_sync.add_argument("--perceive-py", default=None, help="Optional explicit path to local read-only perceive.py (else auto-discovered)")
    p_sync.add_argument("--use-perceive", action="store_true", help="Call read-only perceive.py on --real-scene when coords are omitted")
    p_sync.add_argument("--auto-refine", action="store_true", help="Fallback bottom-contour refine ONLY for blocks missing top_corners_px")
    p_sync.add_argument("--max-refine-rounds", type=int, default=2)
    p_sync.add_argument("--camera-pitch", type=float, default=None, help="Override camera pitch deg (default: profile or 31.3)")
    p_sync.add_argument("--camera-yaw", type=float, default=None, help="Override camera yaw deg (default: profile or 5.55)")
    p_sync.add_argument("--camera-roll", type=float, default=None, help="Override camera roll deg (default: profile or 0.15)")
    p_sync.add_argument("--lighting", default="c55_warm_wood_night")
    p_sync.add_argument("--arm-shadow-mode", default="realistic")
    p_sync.add_argument("--realism-tier", default="shadow_twin")
    p_sync.add_argument("--seed", type=int, default=2026)
    p_sync.add_argument("--arm-retract", default="160,0,135", help="Retract arm pose X,Y,Z for clean scene capture")
    p_sync.add_argument("--no-arm-retract", action="store_true")

    # 2. record
    p_rec = sub.add_parser("record", help="Background recorder for simulator 1st+3rd person views and live state.")
    rec_sub = p_rec.add_subparsers(dest="rec_cmd", required=True)

    p_rs = rec_sub.add_parser("start", help="Start detached background simulator recorder.")
    p_rs.add_argument("--sim-url", default="http://127.0.0.1:8765")
    p_rs.add_argument("--out-dir", required=True)
    p_rs.add_argument("--fps", type=float, default=10.0)
    p_rs.add_argument("--max-sec", type=float, default=900.0)
    p_rs.add_argument("--start-timeout", type=float, default=10.0)

    p_rst = rec_sub.add_parser("status", help="Inspect simulator recorder status.")
    p_rst.add_argument("--out-dir", required=True)

    p_rsp = rec_sub.add_parser("stop", help="Wait for a confirmed STOPPED recording with at least one frame.")
    p_rsp.add_argument("--out-dir", required=True)
    p_rsp.add_argument("--sim-url", default=None)
    p_rsp.add_argument("--timeout", type=float, default=8.0)

    p_rw = rec_sub.add_parser("_worker", help=argparse.SUPPRESS)
    p_rw.add_argument("--sim-url", required=True)
    p_rw.add_argument("--out-dir", required=True)
    p_rw.add_argument("--fps", type=float, default=10.0)
    p_rw.add_argument("--max-sec", type=float, default=900.0)

    for recorder in (p_rs, p_rw):
        recorder.add_argument("--storage", choices=("packed", "inline"), default="packed",
                              help="Store original frames in a deduplicated .frames sidecar or legacy Base64 JSONL.")

    # 3. compile
    p_cmp = sub.add_parser("compile", help="Align real & sim streams on UTC timeline, render 3-pane + solo MP4s & fidelity report.")
    p_cmp.add_argument("--real-stream", default=None, help="Path to real car _live_stream.jsonl")
    p_cmp.add_argument("--sim-stream", default=None, help="Path to simulator _sim_stream.jsonl")
    p_cmp.add_argument("--shadow-trace", nargs="+", action="extend", default=[], help="One or more shadow_trace.jsonl files to merge")
    p_cmp.add_argument("--shadow-report", default=None, help="Optional shadow_report.json path")
    p_cmp.add_argument("--perceive-events", nargs="+", action="extend", default=[], help="Optional perceive_events.jsonl path(s)")
    p_cmp.add_argument("--perceive-json", nargs="+", action="extend", default=[], help="Optional perceive.json path(s) for top_center_px lookup")
    p_cmp.add_argument("--real-attached", default=None, help="Optional real-car final grasp outcome label for comparison")
    p_cmp.add_argument("--out-dir", required=True)
    p_cmp.add_argument("--fps", type=float, default=10.0)
    p_cmp.add_argument("--speed", type=float, default=1.0)
    p_cmp.add_argument("--trim-idle-sec", type=float, default=0.0, help="Compress static Agent-thinking gaps longer than N sec (e.g. 4.0)")
    p_cmp.add_argument("--sim-time-offset-ms", default="0.0", help="Sim timestamp offset in ms (float or 'auto'; positive advances lagging sim frames)")
    p_cmp.add_argument("--report-only", action="store_true", help="Compute fidelity_report.md/.json without rendering MP4s")
    p_cmp.add_argument("--end-sim-index", type=int,
                       help="End on this zero-based simulation record (default: final captured record).")
    p_cmp.add_argument("--pane-height", type=int, default=480)

    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "sync-scene":
        return cmd_sync_scene(args)
    if args.cmd == "record":
        if args.rec_cmd == "start":
            return cmd_record_start(args)
        if args.rec_cmd == "status":
            return cmd_record_status(args)
        if args.rec_cmd == "stop":
            return cmd_record_stop(args)
        if args.rec_cmd == "_worker":
            return _record_worker(args.sim_url, args.out_dir, args.fps, args.max_sec, args.storage)
    if args.cmd == "compile":
        return cmd_compile(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
