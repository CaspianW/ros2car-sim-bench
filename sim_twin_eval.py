"""Real-to-Sim Digital Twin Quantitative Evaluator for Crobot c55.

Replays real c55 15-point calibration probe lattices and 5 real hardware/grasp
behaviors inside `ros2car_sim` (`c55_twin_31deg` / `c55_twin_23deg`), invokes
external `calibrate_probe.py` (`solve_calibration_v3`) unmodified on the
simulation-rendered frames, and outputs a structured similarity report.

Note: Never stores or commits real-car images or calibration JSONs in this repo;
all external real-car paths are supplied via CLI flags or environment variables.
"""
import argparse
import base64
import copy
import importlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.request

import numpy as np
from PIL import Image as PILImage

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import model_builder  # noqa: E402
import sim_server  # noqa: E402


DEFAULT_SKILL_SCRIPTS = os.environ.get(
    "ROS2CAR_SKILL_SCRIPTS",
    r"D:\Claude\.claude\skills\ros2-car-pick\scripts",
)
DEFAULT_REAL_31_PATH = os.environ.get(
    "ROS2CAR_REAL_C55_31",
    r"D:\ros2car_runs\drive_cache\c55_trial12\c55_trial12_a805538_highpitch_2runs_20261217\run2_20261216_162916\diagnostic_report.json",
)
DEFAULT_REAL_23_PATH = os.environ.get(
    "ROS2CAR_REAL_C55_23",
    r"D:\crobot-calib-catalog\car_profiles\car_home_c55.json",
)


def _http_post_json(base_url, path, payload, timeout=20.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _http_get_json(base_url, path, timeout=15.0):
    req = urllib.request.Request(f"{base_url}{path}", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _load_skill_modules(skill_scripts_dir):
    p = Path(skill_scripts_dir)
    if not p.is_dir():
        raise FileNotFoundError(f"skill scripts directory not found: {p}")
    sp = str(p.resolve())
    if sp not in sys.path:
        sys.path.insert(0, sp)
    calibrate_probe = importlib.import_module("calibrate_probe")
    calib_model = importlib.import_module("calib_model")
    return calibrate_probe, calib_model


def _load_real_profile(path_or_dir):
    p = Path(path_or_dir)
    if p.is_dir():
        for cand in ("diagnostic_report.json", "camera_arm_profile.json", "car_home_c55.json"):
            f = p / cand
            if f.is_file():
                p = f
                break
        else:
            jsons = sorted(p.glob("*.json"))
            if not jsons:
                raise FileNotFoundError(f"no calibration JSON found inside {p}")
            p = jsons[0]
    if not p.is_file():
        raise FileNotFoundError(f"real calibration file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    prof = raw["profile"] if isinstance(raw, dict) and isinstance(raw.get("profile"), dict) else raw
    if not isinstance(prof, dict) or not isinstance(prof.get("probes"), dict):
        raise ValueError(f"file does not contain a v3 calibration profile with probes: {p}")
    return prof, str(p)


def _decode_b64_png_to_bgr(b64_str):
    raw = base64.b64decode(b64_str)
    rgb = np.asarray(PILImage.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
    return rgb[:, :, ::-1].copy()


def _pearson_r(xs, ys):
    a = np.asarray(xs, dtype=np.float64)
    b = np.asarray(ys, dtype=np.float64)
    if a.size < 2 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _rel_diff_pct(sim_val, real_val):
    if sim_val is None or real_val is None:
        return None
    denom = max(1e-6, abs(float(real_val)))
    return round(abs(float(sim_val) - float(real_val)) / denom * 100.0, 2)


def _extract_profile_metrics(prof):
    ext = prof.get("extrinsics") or {}
    sx = ext.get("sx_mm_per_unit")
    n2c_mm = ext.get("nut_to_cup_mm")
    if n2c_mm is None and ext.get("nut_to_cup_au") is not None and sx is not None:
        n2c_mm = float(ext["nut_to_cup_au"]) * float(sx)
    d2 = prof.get("derived_2d") or {}
    diag = prof.get("calibration_diagnostics") or {}
    return {
        "camera_pitch_deg": prof.get("camera_pitch_deg"),
        "camera_yaw_deg": prof.get("camera_yaw_deg"),
        "camera_roll_deg": prof.get("camera_roll_deg"),
        "sy_ratio": ext.get("sy_ratio"),
        "sz_ratio": ext.get("sz_ratio"),
        "sx_mm_per_unit": sx,
        "nut_to_cup_mm": round(float(n2c_mm), 3) if n2c_mm is not None else None,
        "d_ground_mm": prof.get("d_ground_mm"),
        "recommended_approach_uv": d2.get("recommended_approach_uv"),
        "train_rms_px": diag.get("train_reproj_rms_px"),
        "holdout_err_px": diag.get("holdout_reproj_err_px"),
    }


def evaluate_calibration_twin(
    base_url,
    preset_name,
    real_profile_path,
    calibrate_probe,
    seed=2026,
    use_preload=True,
    sync_lighting=None,
):
    """Replay all probes from a real c55 profile in the digital twin & run solve_calibration_v3."""
    real_prof, resolved_path = _load_real_profile(real_profile_path)
    _http_post_json(base_url, "/api/scene/preset", {"preset": preset_name, "seed": int(seed)})
    if isinstance(sync_lighting, dict):
        _http_post_json(base_url, "/api/scene/config", sync_lighting)

    # 1. Capture clean background reference frame at retract [250, 0, 130]
    _, bg_step = _http_post_json(
        base_url,
        "/api/shadow/step",
        {
            "seq": 0,
            "cmd_type": "arm",
            "payload": {"x": 250.0, "y": 0.0, "z": 130.0},
            "wait_settle": True,
            "capture_frame": "full",
        },
    )
    bg_bgr = _decode_b64_png_to_bgr(bg_step["frame_png_b64"])

    # 2. Replay exact probe sequence from real profile in descending-Z order (hi -> holdout -> lo, matching calibrate_probe.sh)
    real_probes = real_prof["probes"]
    ordered_probe_items = sorted(
        real_probes.items(),
        key=lambda kv: (-float(kv[1]["pose_xyz"][2]), 0 if kv[1].get("role", "train") == "train" else 1, kv[0]),
    )
    samples = {}
    per_probe = []
    gt_errs = []
    det_errs = []
    gt_u_sim, gt_v_sim, gt_u_real, gt_v_real = [], [], [], []
    det_u_sim, det_v_sim, det_u_real, det_v_real = [], [], [], []

    seq = 1
    for label, pinfo in ordered_probe_items:
        pose = [float(v) for v in pinfo["pose_xyz"]]
        role = str(pinfo.get("role") or ("holdout" if label.startswith("holdout") else "train"))
        y_dir = int(pinfo.get("y_dir", 1))
        real_uv = [float(pinfo["nut_bottom_px"][0]), float(pinfo["nut_bottom_px"][1])]

        if use_preload and y_dir != 0:
            # Match real calibrate_probe preload approach direction (-12 along Y for y_dir=+1)
            y_pre = max(-80.0, min(80.0, pose[1] - 12.0 * float(y_dir)))
            _http_post_json(
                base_url,
                "/api/shadow/step",
                {
                    "seq": seq,
                    "cmd_type": "arm",
                    "payload": {"x": pose[0], "y": y_pre, "z": pose[2]},
                    "wait_settle": True,
                    "capture_frame": False,
                },
            )
            seq += 1

        _, step = _http_post_json(
            base_url,
            "/api/shadow/step",
            {
                "seq": seq,
                "cmd_type": "arm",
                "payload": {"x": pose[0], "y": pose[1], "z": pose[2]},
                "wait_settle": True,
                "capture_frame": "full",
            },
        )
        seq += 1
        bgr = _decode_b64_png_to_bgr(step["frame_png_b64"])
        samples[label] = {
            "pose": tuple(pose),
            "image": bgr,
            "role": role,
            "y_dir": y_dir,
        }

        sim_gt_uv = step.get("sim_nut_uv")
        gt_err = None
        if sim_gt_uv is not None:
            gt_err = math.hypot(float(sim_gt_uv[0]) - real_uv[0], float(sim_gt_uv[1]) - real_uv[1])
            gt_errs.append(gt_err)
            gt_u_sim.append(float(sim_gt_uv[0]))
            gt_v_sim.append(float(sim_gt_uv[1]))
            gt_u_real.append(real_uv[0])
            gt_v_real.append(real_uv[1])

        det = calibrate_probe.detect_nut_with_bg_ref(bgr, bg_bgr)
        det_uv = None
        det_err = None
        if det.get("ok") and det.get("nut_bottom_px"):
            det_uv = [round(float(det["nut_bottom_px"][0]), 2), round(float(det["nut_bottom_px"][1]), 2)]
            det_err = math.hypot(det_uv[0] - real_uv[0], det_uv[1] - real_uv[1])
            det_errs.append(det_err)
            det_u_sim.append(det_uv[0])
            det_v_sim.append(det_uv[1])
            det_u_real.append(real_uv[0])
            det_v_real.append(real_uv[1])

        per_probe.append({
            "label": label,
            "role": role,
            "pose_xyz": pose,
            "real_nut_uv": [round(real_uv[0], 2), round(real_uv[1], 2)],
            "sim_gt_nut_uv": sim_gt_uv,
            "sim_det_nut_uv": det_uv,
            "gt_err_px": round(gt_err, 2) if gt_err is not None else None,
            "det_err_px": round(det_err, 2) if det_err is not None else None,
            "det_ok": bool(det.get("ok")),
            "det_reason": None if det.get("ok") else det.get("reason"),
            "accepted_by_firmware": bool(step.get("accepted_by_firmware", True)),
        })

    def _summarize_errs(errs, us, ur, vs, vr):
        if not errs:
            return {"count": 0, "median_px": None, "mean_px": None, "p90_px": None, "max_px": None, "corr_u": 0.0, "corr_v": 0.0}
        arr = np.asarray(errs, dtype=np.float64)
        return {
            "count": int(arr.size),
            "median_px": round(float(np.median(arr)), 2),
            "mean_px": round(float(np.mean(arr)), 2),
            "p90_px": round(float(np.percentile(arr, 90)), 2),
            "max_px": round(float(np.max(arr)), 2),
            "corr_u": round(_pearson_r(us, ur), 5),
            "corr_v": round(_pearson_r(vs, vr), 5),
        }

    pixel_gt_summary = _summarize_errs(gt_errs, gt_u_sim, gt_u_real, gt_v_sim, gt_v_real)
    pixel_det_summary = _summarize_errs(det_errs, det_u_sim, det_u_real, det_v_sim, det_v_real)

    # 3. Run unmodified solve_calibration_v3 on simulation-rendered 15-frame lattice
    sim_calib_ok = False
    sim_calib_error = None
    sim_prof = None
    try:
        sim_prof = calibrate_probe.solve_calibration_v3(
            samples=samples,
            bg_ref=bg_bgr,
            host="sim_c55_twin",
            car_name="c55",
            x_sweet=float(real_prof.get("x_sweet", 250.0)),
            enable_ncc=True,
            z_table_cmd=float((real_prof.get("ground_plane") or {}).get("z_table_cmd", -22.0)),
            cup_lip_radius_mm=float((real_prof.get("extrinsics") or {}).get("cup_lip_radius_mm", 10.0)),
            allow_cluttered_bg=True,
        )
        sim_calib_ok = True
    except Exception as exc:
        sim_calib_error = str(exc)

    real_m = _extract_profile_metrics(real_prof)
    sim_m = _extract_profile_metrics(sim_prof) if isinstance(sim_prof, dict) else {}

    calib_cmp = {}
    if sim_m:
        for k in ("camera_pitch_deg", "sy_ratio", "sz_ratio", "sx_mm_per_unit", "nut_to_cup_mm", "d_ground_mm"):
            rv = real_m.get(k)
            sv = sim_m.get(k)
            calib_cmp[k] = {
                "real": rv,
                "sim": sv,
                "abs_diff": round(float(sv) - float(rv), 3) if (sv is not None and rv is not None) else None,
                "rel_diff_pct": _rel_diff_pct(sv, rv),
            }
        r_uv = real_m.get("recommended_approach_uv")
        s_uv = sim_m.get("recommended_approach_uv")
        app_px = (
            round(math.hypot(float(s_uv[0]) - float(r_uv[0]), float(s_uv[1]) - float(r_uv[1])), 2)
            if (isinstance(r_uv, list) and isinstance(s_uv, list) and len(r_uv) >= 2 and len(s_uv) >= 2)
            else None
        )
        calib_cmp["recommended_approach_uv"] = {
            "real": r_uv,
            "sim": s_uv,
            "dist_px": app_px,
            "rel_diag_pct": round(app_px / 800.0 * 100.0, 2) if app_px is not None else None,
        }
        calib_cmp["sim_train_rms_px"] = sim_m.get("train_rms_px")
        calib_cmp["sim_holdout_err_px"] = sim_m.get("holdout_err_px")
        calib_cmp["sim_blocking_warnings"] = list((sim_prof.get("quality") or {}).get("blocking_warnings") or [])

    # Compute transparent sub-scores (0..100)
    # Pixel score: 100% at 0px, 85% at 10px, linear decay 1.5%/px based on CV-detected median (or GT if det failed)
    ref_med = pixel_det_summary["median_px"] if pixel_det_summary["median_px"] is not None else pixel_gt_summary["median_px"]
    det_rate = (pixel_det_summary["count"] / max(1, len(real_probes)))
    if ref_med is None:
        pixel_score = 0.0
    else:
        pixel_score = round(max(0.0, min(100.0, (100.0 - 1.5 * float(ref_med)) * (0.4 + 0.6 * det_rate))), 2)

    calib_score = 0.0
    if calib_cmp:
        errs_pct = []
        for k in ("camera_pitch_deg", "sy_ratio", "nut_to_cup_mm"):
            v = calib_cmp.get(k, {}).get("rel_diff_pct")
            if v is not None:
                errs_pct.append(float(v))
        app_pct = calib_cmp.get("recommended_approach_uv", {}).get("rel_diag_pct")
        if app_pct is not None:
            errs_pct.append(float(app_pct))
        if errs_pct:
            mean_rel = float(np.mean(errs_pct))
            calib_score = round(max(0.0, min(100.0, 100.0 - mean_rel)), 2)

    return {
        "preset": preset_name,
        "real_profile_path": resolved_path,
        "probe_count": len(real_probes),
        "det_detected_count": pixel_det_summary["count"],
        "pixel_reproj_gt": pixel_gt_summary,
        "pixel_reproj_cv_det": pixel_det_summary,
        "calib_v3_ok": sim_calib_ok,
        "calib_v3_error": sim_calib_error,
        "calib_comparison": calib_cmp,
        "pixel_consistency_score": pixel_score,
        "calib_consistency_score": calib_score,
        "per_probe": per_probe,
    }


def evaluate_hardware_and_grasp_behaviors(base_url, preset_name="c55_twin_31deg", seed=2026):
    """Verify 5 real c55 hardware boundary & grasp behaviors against observed real-car ground truth."""
    checks = []

    def _get_arm_scale():
        _, st = _http_get_json(base_url, "/api/state")
        return ((st.get("scene_config") or {}).get("car") or {}).get("arm_scale")

    # Helper to place a block directly under a given c55 arm command (X, Y)
    def _place_block_at_arm_xy(x_cmd, y_cmd, h_mm=30.0, size_xy_mm=36.0, extra_cfg=None):
        _http_post_json(base_url, "/api/scene/preset", {"preset": preset_name, "seed": int(seed)})
        arm_scale = _get_arm_scale()
        # Use nominal target height Z=20 so z_drift matches grasp height closely
        lx, ly, _ = model_builder.arm_cmd_to_local_m([x_cmd, y_cmd, 0.0], arm_scale=arm_scale)
        patch = {
            "blocks": [
                {
                    "name": "test_blk",
                    "size_mm": [size_xy_mm, size_xy_mm, h_mm],
                    "pos_m": [round(lx, 4), round(ly, 4)],
                    "yaw_deg": 0.0,
                    "color": "#d83428",
                    "mass": 0.06,
                }
            ],
            "noise": {"arm_y_backlash_mm": 0.0, "arm_z_backlash_mm": 0.0, "arm_zero_drift_mm": 0.0},
        }
        if isinstance(extra_cfg, dict):
            patch.update(extra_cfg)
        _http_post_json(base_url, "/api/scene/config", patch)
        return arm_scale

    # Behavior 1: Sweet-spot reliable suction (X=280, Y=0, 30mm block -> double-send press & lift >= 40mm)
    arm_scale = _place_block_at_arm_xy(280.0, 0.0, h_mm=30.0, size_xy_mm=34.0)
    _, _, _, _, sz_m, z_phys, _, _ = model_builder.resolve_arm_scale(arm_scale)
    z_top_cmd = z_phys + (0.030 / sz_m)
    z_press_cmd = max(-19.5, z_top_cmd - 5.5)
    _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 280.0, "y": 0.0, "z": 50.0}, "wait_settle": True})
    _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "pump", "payload": {"on": True}, "wait_settle": True})
    # Double-send after pump toggle (1st dropped by post_pump_drop_first_move=True, 2nd executes)
    _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 280.0, "y": 0.0, "z": z_press_cmd}, "wait_settle": True})
    _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 280.0, "y": 0.0, "z": z_press_cmd}, "wait_settle": True})
    _, lift_sweet = _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 280.0, "y": 0.0, "z": 90.0}, "wait_settle": True})
    _, st_sweet = _http_get_json(base_url, "/api/state")
    b_bot = float(st_sweet["blocks"][0]["bottom_z_m"]) if st_sweet.get("blocks") else 0.0
    b1_pass = (lift_sweet.get("attached_block") == "test_blk") and (b_bot >= 0.040)
    checks.append({
        "name": "sweet_spot_grasp_seal",
        "real_expected": "sealed_and_lifted",
        "sim_observed": f"attached={lift_sweet.get('attached_block')}, bottom_z_mm={b_bot*1000:.1f}",
        "matched": bool(b1_pass),
    })

    # Behavior 2: Near-deadzone (X=212 < 235, low Z) leak/fail (reproduces trial08 A/B swap)
    arm_scale = _place_block_at_arm_xy(212.0, 0.0, h_mm=26.0, size_xy_mm=30.0)
    _, _, _, _, sz_m, z_phys, _, _ = model_builder.resolve_arm_scale(arm_scale)
    z_top_26 = z_phys + (0.026 / sz_m)
    z_press_26 = max(-19.5, z_top_26 - 5.0)
    _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 212.0, "y": 0.0, "z": 40.0}, "wait_settle": True})
    _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "pump", "payload": {"on": True}, "wait_settle": True})
    _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 212.0, "y": 0.0, "z": z_press_26}, "wait_settle": True})
    _, press_near = _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 212.0, "y": 0.0, "z": z_press_26}, "wait_settle": True})
    _, lift_near = _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 212.0, "y": 0.0, "z": 80.0}, "wait_settle": True})
    b2_pass = bool(press_near.get("near_deadzone_active")) and (lift_near.get("attached_block") is None)
    checks.append({
        "name": "near_deadzone_x_lt_235_leak",
        "real_expected": "unsealed_near_deadzone",
        "sim_observed": f"near_deadzone={press_near.get('near_deadzone_active')}, attached={lift_near.get('attached_block')}",
        "matched": bool(b2_pass),
    })

    # Behavior 3: Radial XY IK hard limit (R_xy > 345 silently dropped, arm stays stationary)
    _http_post_json(base_url, "/api/scene/preset", {"preset": preset_name, "seed": int(seed)})
    _, s_ref = _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": 25.0}, "wait_settle": True})
    pose_before = list(s_ref["sim_pose_xyz"])
    _, s_rad = _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 348.0, "y": 20.0, "z": 5.0}, "wait_settle": True})
    pose_after = list(s_rad["sim_pose_xyz"])
    moved_rad = math.hypot(pose_after[0] - pose_before[0], pose_after[1] - pose_before[1])
    b3_pass = (not s_rad.get("accepted_by_firmware", True)) and ("radial_ik_limit" in str(s_rad.get("dropped_reason"))) and (moved_rad < 2.0)
    checks.append({
        "name": "radial_xy_gt_345_silent_drop",
        "real_expected": "silent_drop_no_motion",
        "sim_observed": f"accepted={s_rad.get('accepted_by_firmware')}, reason={s_rad.get('dropped_reason')}, dxy={moved_rad:.2f}u",
        "matched": bool(b3_pass),
    })

    # Behavior 4: Firmware Z hard floor (Z < -20 silently dropped, arm stays stationary)
    pose_before_z = list(s_rad["sim_pose_xyz"])
    _, s_zfloor = _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 275.0, "y": 0.0, "z": -22.5}, "wait_settle": True})
    pose_after_z = list(s_zfloor["sim_pose_xyz"])
    dz_moved = abs(pose_after_z[2] - pose_before_z[2])
    b4_pass = (not s_zfloor.get("accepted_by_firmware", True)) and (s_zfloor.get("dropped_reason") == "z_floor_stop") and (dz_moved < 1.5)
    checks.append({
        "name": "z_floor_lt_neg20_silent_drop",
        "real_expected": "silent_drop_z_floor_stop",
        "sim_observed": f"accepted={s_zfloor.get('accepted_by_firmware')}, reason={s_zfloor.get('dropped_reason')}, dz={dz_moved:.2f}u",
        "matched": bool(b4_pass),
    })

    # Behavior 5: Post-pump UART 1st-move drop vs 2nd-move double-send recovery
    _http_post_json(base_url, "/api/scene/config", {"firmware": {"enabled": True, "post_pump_drop_first_move": True}})
    _, s_pre_p = _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": 45.0}, "wait_settle": True})
    z_pre_p = float(s_pre_p["sim_pose_xyz"][2])
    _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "pump", "payload": {"on": True}, "wait_settle": True})
    _, s_first = _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": 15.0}, "wait_settle": True})
    z_after_first = float(s_first["sim_pose_xyz"][2])
    _, s_second = _http_post_json(base_url, "/api/shadow/step", {"cmd_type": "arm", "payload": {"x": 260.0, "y": 0.0, "z": 15.0}, "wait_settle": True})
    z_after_second = float(s_second["sim_pose_xyz"][2])
    b5_pass = (
        (not s_first.get("accepted_by_firmware", True))
        and (s_first.get("dropped_reason") == "post_pump_uart_drop")
        and (abs(z_after_first - z_pre_p) < 2.0)
        and bool(s_second.get("accepted_by_firmware", False))
        and (abs(z_after_second - 15.0) < 4.5)
    )
    checks.append({
        "name": "post_pump_drop_first_vs_double_send",
        "real_expected": "1st_dropped_2nd_arrived",
        "sim_observed": f"1st_acc={s_first.get('accepted_by_firmware')}({s_first.get('dropped_reason')},z={z_after_first:.1f}), 2nd_acc={s_second.get('accepted_by_firmware')}(z={z_after_second:.1f})",
        "matched": bool(b5_pass),
    })

    matched_cnt = sum(1 for c in checks if c["matched"])
    rate_pct = round(matched_cnt / max(1, len(checks)) * 100.0, 2)
    return {
        "preset": preset_name,
        "matched_count": matched_cnt,
        "total_count": len(checks),
        "behavior_agreement_pct": rate_pct,
        "checks": checks,
    }


def _print_report(report):
    print("=" * 78)
    print("Crobot c55 Real-to-Sim Digital Twin Quantitative Evaluation Report")
    print("=" * 78)
    for sc in report["calibration_scenarios"]:
        print(f"\n[Scenario] preset={sc['preset']}  (real={Path(sc['real_profile_path']).name})")
        gt = sc["pixel_reproj_gt"]
        dt = sc["pixel_reproj_cv_det"]
        print(
            f"  1) Probe Pixel Reprojection ({sc['det_detected_count']}/{sc['probe_count']} CV detected):"
        )
        print(
            f"     - Analytical GT nut_uv : median={gt['median_px']} px | mean={gt['mean_px']} px | P90={gt['p90_px']} px | max={gt['max_px']} px | r_u={gt['corr_u']} r_v={gt['corr_v']}"
        )
        print(
            f"     - CV detect_nut_with_bg: median={dt['median_px']} px | mean={dt['mean_px']} px | P90={dt['p90_px']} px | max={dt['max_px']} px | r_u={dt['corr_u']} r_v={dt['corr_v']}"
        )
        print(f"     - Pixel Consistency Score: {sc['pixel_consistency_score']:.2f}%")
        print(f"  2) solve_calibration_v3 on Sim Frames (ok={sc['calib_v3_ok']}):")
        if sc.get("calib_v3_error"):
            print(f"     - ERROR: {sc['calib_v3_error']}")
        cmp_d = sc.get("calib_comparison") or {}
        for k in ("camera_pitch_deg", "sy_ratio", "sz_ratio", "nut_to_cup_mm", "d_ground_mm"):
            if k in cmp_d:
                item = cmp_d[k]
                print(f"     - {k:22s}: real={item['real']} | sim={item['sim']} | diff={item['abs_diff']} ({item['rel_diff_pct']}%)")
        if "recommended_approach_uv" in cmp_d:
            item = cmp_d["recommended_approach_uv"]
            print(f"     - {'recommended_approach_uv':22s}: real={item['real']} | sim={item['sim']} | dist={item['dist_px']} px ({item['rel_diag_pct']}%)")
        if cmp_d:
            print(
                f"     - sim train_rms={cmp_d.get('sim_train_rms_px')} px | holdout={cmp_d.get('sim_holdout_err_px')} px | blocking={cmp_d.get('sim_blocking_warnings')}"
            )
        print(f"     - Calib Consistency Score: {sc['calib_consistency_score']:.2f}%")

    bh = report["behavior_evaluation"]
    print(f"\n[Hardware & Grasp Behavior Agreement] {bh['matched_count']}/{bh['total_count']} ({bh['behavior_agreement_pct']:.2f}%)")
    for c in bh["checks"]:
        tag = "PASS" if c["matched"] else "FAIL"
        print(f"  [{tag}] {c['name']:36s} | expected={c['real_expected']} | sim={c['sim_observed']}")

    print("\n" + "-" * 78)
    ov = report["overall_summary"]
    print(
        f"OVERALL REAL-TO-SIM SIMILARITY SCORE: {ov['composite_similarity_pct']:.2f}% "
        f"(Pixel={ov['mean_pixel_score']:.2f}%, Calib={ov['mean_calib_score']:.2f}%, Behavior={ov['behavior_score']:.2f}%)"
    )
    print("-" * 78)


def main():
    parser = argparse.ArgumentParser(description="Real-to-Sim digital twin evaluator for Crobot c55")
    parser.add_argument("--skill-scripts", default=DEFAULT_SKILL_SCRIPTS, help="Path to ros2-car-pick/scripts")
    parser.add_argument("--real-31", default=DEFAULT_REAL_31_PATH, help="Real 31deg calibration JSON or directory")
    parser.add_argument("--real-23", default=DEFAULT_REAL_23_PATH, help="Real 23deg calibration JSON or directory")
    parser.add_argument("--only", choices=("all", "31deg", "23deg"), default="all", help="Which pitch scenario(s) to evaluate")
    parser.add_argument("--seed", type=int, default=2026, help="Simulation RNG seed")
    parser.add_argument("--no-preload", action="store_true", help="Disable Y preload step during probe replay")
    parser.add_argument("--output", default="", help="Optional path to write full JSON evaluation report")
    args = parser.parse_args()

    calibrate_probe, _ = _load_skill_modules(args.skill_scripts)

    httpd, engine = sim_server.start_server(
        host="127.0.0.1",
        port=0,
        preset="c55_twin_31deg",
        seed=args.seed,
        headless=True,
        record_dir=None,
    )
    base_url = f"http://127.0.0.1:{httpd.server_port}"
    try:
        dl = time.monotonic() + 20.0
        while time.monotonic() < dl:
            try:
                st, h = _http_get_json(base_url, "/api/health", timeout=2.0)
                if st == 200 and h.get("ok"):
                    break
            except Exception:
                time.sleep(0.05)

        scenarios = []
        if args.only in ("all", "31deg") and args.real_31 and Path(args.real_31).exists():
            scenarios.append(
                evaluate_calibration_twin(
                    base_url,
                    preset_name="c55_twin_31deg",
                    real_profile_path=args.real_31,
                    calibrate_probe=calibrate_probe,
                    seed=args.seed,
                    use_preload=not args.no_preload,
                )
            )
        if args.only in ("all", "23deg") and args.real_23 and Path(args.real_23).exists():
            scenarios.append(
                evaluate_calibration_twin(
                    base_url,
                    preset_name="c55_twin_23deg",
                    real_profile_path=args.real_23,
                    calibrate_probe=calibrate_probe,
                    seed=args.seed,
                    use_preload=not args.no_preload,
                )
            )

        behavior_res = evaluate_hardware_and_grasp_behaviors(base_url, preset_name="c55_twin_31deg", seed=args.seed)

        mean_px = round(float(np.mean([s["pixel_consistency_score"] for s in scenarios])), 2) if scenarios else 0.0
        mean_cal = round(float(np.mean([s["calib_consistency_score"] for s in scenarios])), 2) if scenarios else 0.0
        beh_sc = float(behavior_res["behavior_agreement_pct"])
        composite = round(0.35 * mean_px + 0.35 * mean_cal + 0.30 * beh_sc, 2) if scenarios else beh_sc

        report = {
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "seed": int(args.seed),
            "calibration_scenarios": scenarios,
            "behavior_evaluation": behavior_res,
            "overall_summary": {
                "mean_pixel_score": mean_px,
                "mean_calib_score": mean_cal,
                "behavior_score": beh_sc,
                "composite_similarity_pct": composite,
            },
        }
        _print_report(report)
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Saved JSON report to: {out_p}")
    finally:
        try:
            httpd.shutdown()
            httpd.server_close()
        finally:
            engine.stop()


if __name__ == "__main__":
    main()
