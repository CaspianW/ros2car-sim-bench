"""Thread-safe MuJoCo 4.0 simulation engine for the Crobot suction car and benchmark platform."""
import base64
import copy
from contextlib import contextmanager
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

import cad_arm_visual  # noqa: E402
from episode_recorder import EpisodeRecorder  # noqa: E402
from model_builder import (  # noqa: E402
    ARM_L1,
    ARM_L2,
    ARM_M2_MESH_PITCH,
    ARM_M3_MESH_PITCH,
    ARM_SHOULDER_DX,
    ARM_SHOULDER_DZ,
    ARM_X_BASE_M,
    ARM_X_REF,
    ARM_X_SCALE,
    ARM_Y_SCALE,
    ARM_Z_REF,
    ARM_Z_SCALE,
    CAM_FOVY_DEG,
    DISTORT_OVERSCAN_X,
    DISTORT_OVERSCAN_Y,
    C55_TUBE_SEGMENTS,
    C55_MEASURED_WRIST_RAISE_M,
    C55_Y_EL_TRI_L,
    C55_Y_FORE_MAIN,
    C55_Y_PAR_L,
    C55_Y_R_HORN,
    C55_Y_R_PUSHROD,
    C55_Y_UPPER_MAIN,
    PAR_BELL_Y,
    PAR_FORE_Y,
    PAR_FRONT_DR,
    PAR_FRONT_DZ,
    PAR_SH_MID_DR,
    PAR_SH_MID_DZ,
    PAR_SH_TOP_DR,
    PAR_SH_TOP_DZ,
    PAR_UPPER_Y,
    US_BUMPER_LOCAL,
    US_RAY_ORIGIN_X,
    apply_z_drift_to_local_m,
    arm_cmd_to_local_m,
    arm_local_m_to_turret_rz,
    arm_rz_to_sh_el,
    build_mjcf,
    cam_head_quat_for_pitch,
    camera_quat_for_pitch,
    camera_quat_from_rpy,
    compute_c55_linkage_keypoints,
    load_mesh_assets,
    local_m_to_arm_cmd,
    resolve_arm_scale,
)
from scene_presets import (  # noqa: E402
    BENCHMARK_TASKS,
    C55_BLOCK_POOL,
    DEFAULT_EVAL_RULES,
    PRESETS,
    build_c55_random_pick_config,
    eval_near_deadzone_x_limit,
    generate_batch_blocks,
    get_preset,
    load_config_file,
    normalize_scene_config,
    randomize_blocks_in_range,
)

FP_WIDTH = 640
FP_HEIGHT = 480
FP_HD_WIDTH = 1280
FP_HD_HEIGHT = 960
HD_SCALE_X, HD_SCALE_Y = FP_HD_WIDTH / FP_WIDTH, FP_HD_HEIGHT / FP_HEIGHT
HD_RAW_WIDTH = round((FP_WIDTH + 2 * DISTORT_OVERSCAN_X) * HD_SCALE_X)
HD_RAW_HEIGHT = round((FP_HEIGHT + 2 * DISTORT_OVERSCAN_Y) * HD_SCALE_Y)
TP_WIDTH = 1280
TP_HEIGHT = 960

ORBIT_PRESETS = {
    "iso": {"azimuth": 132.0, "elevation": -22.0, "distance": 0.92, "lookat": [0.16, 0.0, 0.14]},
    "side": {"azimuth": 90.0, "elevation": -14.0, "distance": 0.92, "lookat": [0.12, 0.0, 0.15]},
    "top": {"azimuth": 90.0, "elevation": -86.0, "distance": 1.05, "lookat": [0.18, 0.0, 0.02]},
    "front": {"azimuth": 180.0, "elevation": -18.0, "distance": 0.92, "lookat": [0.12, 0.0, 0.15]},
    "close": {"azimuth": 128.0, "elevation": -16.0, "distance": 0.64, "lookat": [0.06, 0.0, 0.16]},
}

_US_RAY_ANGLES_RAD = tuple(math.radians(deg) for deg in (-6.0, -3.0, 0.0, 3.0, 6.0))
_US_RAY_HEIGHTS_M = (0.020, 0.038)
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

    n_robot_qpos = int(model.nq)
    for jname in ("j_block_0", "j_target_0"):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if jid >= 0:
            n_robot_qpos = min(n_robot_qpos, int(model.jnt_qposadr[jid]))

    arm_collider_gids = set()
    for gname in ("cup_mouth", "cup_bellows", "cup_neck", "hex_nut", "wrist_clevis"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            arm_collider_gids.add(int(gid))

    chassis_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "chassis_main"))
    chassis_gids = set()
    for gname in ("chassis_main", "chassis_front_bumper"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
        if gid >= 0:
            chassis_gids.add(int(gid))
    wall_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "rear_wall"))
    table_gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop"))
    nut_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "nut_bottom_site")
    c55_nut_top_z = float(model.site_pos[nut_sid, 2]) + 0.00660 if nut_sid >= 0 else -0.04740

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
        "nut_site_id": nut_sid,
        "c55_nut_top_z": c55_nut_top_z,
        "cam_id": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "robot_cam"),
        "cam_wide_id": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "robot_cam_wide"),
        "spring_core_id": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "spring_core"),
        "spring_ring_ids": [
            gid
            for gid in (
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"spring_ring_{i}")
                for i in range(8)
            )
            if gid >= 0
        ],
        "fourbar_gids": {
            gname: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            for gname in (
                # Legacy 4-bar linkage geoms
                "par_up_top_l", "par_up_top_r",
                "par_up_mid_l", "par_up_mid_r",
                "el_bell_rear_l", "el_bell_rear_r",
                "el_bell_bot_l", "el_bell_bot_r",
                "el_bell_hyp_l", "el_bell_hyp_r",
                "bolt_e_top", "bolt_e_mid", "bolt_e_front",
                "par_fore_l", "par_fore_r",
                # c55_real_acrylic closed asymmetric double-parallelogram geoms
                "c55_up_main_l", "c55_up_main_r",
                "c55_up_hub_el", "c55_up_hub_er",
                "c55_up_brass_0", "c55_up_brass_1",
                "c55_up_scr_0l", "c55_up_scr_0r", "c55_up_scr_1l", "c55_up_scr_1r",
                "c55_fore_main_l", "c55_fore_main_r",
                "c55_fore_hub_el", "c55_fore_hub_er",
                "c55_fore_hub_wl", "c55_fore_hub_wr",
                "c55_crank_tail_l", "c55_crank_tail_r",
                "c55_crank_hub_l", "c55_crank_hub_r",
                "c55_fore_brass_0", "c55_fore_brass_1",
                "c55_fore_scr_0l", "c55_fore_scr_0r", "c55_fore_scr_1l", "c55_fore_scr_1r",
                "c55_el_tri_rear", "c55_el_tri_front", "c55_el_tri_top",
                "c55_el_hub_e", "c55_el_hub_peak", "c55_el_hub_rear",
                "c55_bolt_e_main", "c55_bolt_e_peak", "c55_bolt_e_rear", "c55_bolt_c_rear",
                "c55_par_up_l", "c55_par_fore_l",
                "c55_r_horn", "c55_r_pushrod", "c55_bolt_r_horn",
                *(f"arm_tube_{k}" for k in range(C55_TUBE_SEGMENTS)),
            )
        },
        "arm_collider_gids": arm_collider_gids,
        "chassis_gid": chassis_gid,
        "chassis_gids": chassis_gids,
        "wall_gid": wall_gid,
        "table_gid": table_gid,
        "is_c55_acrylic": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "c55_bot_plate") >= 0,
        "cad_arm_visual": cad_arm_visual.resolve(model),
        "measured_wrist_visual": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, "mesh_c55_wrist_plate_measured") >= 0,
    }


def _ry_quat(angle_rad):
    half = 0.5 * float(angle_rad)
    return (math.cos(half), 0.0, math.sin(half), 0.0)


def _place_rz_bar(model, gid, r0, z0, r1, z1, y_pos, set_half_len=False, end_pad=0.0):
    if gid < 0:
        return
    dr = r1 - r0
    dz = z1 - z0
    model.geom_sameframe[gid] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
    model.geom_pos[gid] = (0.5 * (r0 + r1), float(y_pos), 0.5 * (z0 + z1))
    model.geom_quat[gid] = _ry_quat(math.atan2(-dz, dr))
    if set_half_len:
        model.geom_size[gid, 0] = max(0.002, 0.5 * math.hypot(dr, dz) + float(end_pad))


def _place_3d_capsule(model, gid, p0, p1):
    if gid < 0:
        return
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    dz = float(p1[2] - p0[2])
    seg_len = math.sqrt(dx * dx + dy * dy + dz * dz)
    model.geom_sameframe[gid] = mujoco.mjtSameFrame.mjSAMEFRAME_NONE
    model.geom_pos[gid] = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.5 * (p0[2] + p1[2]))
    if seg_len > 1e-7:
        quat = np.zeros(4, dtype=np.float64)
        vec = np.array([dx / seg_len, dy / seg_len, dz / seg_len], dtype=np.float64)
        mujoco.mju_quatZ2Vec(quat, vec)
        model.geom_quat[gid] = quat
    # Tiny +2% half-length overlap on cylinders eliminates bend gaps without capsule hemispherical double-blend seams
    is_cyl = int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_CYLINDER)
    model.geom_size[gid, 1] = max(0.001, (0.515 if is_cyl else 0.5) * seg_len)


def _sample_catmull_rom_equal_arc(knots_rz, n_seg):
    """Evaluate a smooth centripetal Catmull-Rom spline in (r, z) and resample to `n_seg` equal-arc spans."""
    pts = [tuple(p) for p in knots_rz]
    if len(pts) < 2:
        return [(0.0, 0.0, 0.0)] * (n_seg + 1)
    # Phantom endpoints for natural start/end tangents (preserves vertical tube entry at wrist)
    ext = [
        (2.0 * pts[0][0] - pts[1][0], 2.0 * pts[0][1] - pts[1][1]),
        *pts,
        (2.0 * pts[-1][0] - pts[-2][0], 2.0 * pts[-1][1] - pts[-2][1]),
    ]
    dense = []
    sub = 8
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        d01 = max(1e-5, math.hypot(p1[0] - p0[0], p1[1] - p0[1])) ** 0.5
        d12 = max(1e-5, math.hypot(p2[0] - p1[0], p2[1] - p1[1])) ** 0.5
        d23 = max(1e-5, math.hypot(p3[0] - p2[0], p3[1] - p2[1])) ** 0.5
        t0 = 0.0
        t1 = t0 + d01
        t2 = t1 + d12
        t3 = t2 + d23
        j_start = 0 if i == 1 else 1
        for j in range(j_start, sub + 1):
            t = t1 + (t2 - t1) * (j / float(sub))
            a1r = ((t1 - t) * p0[0] + (t - t0) * p1[0]) / (t1 - t0)
            a1z = ((t1 - t) * p0[1] + (t - t0) * p1[1]) / (t1 - t0)
            a2r = ((t2 - t) * p1[0] + (t - t1) * p2[0]) / (t2 - t1)
            a2z = ((t2 - t) * p1[1] + (t - t1) * p2[1]) / (t2 - t1)
            a3r = ((t3 - t) * p2[0] + (t - t2) * p3[0]) / (t3 - t2)
            a3z = ((t3 - t) * p2[1] + (t - t2) * p3[1]) / (t3 - t2)
            b1r = ((t2 - t) * a1r + (t - t0) * a2r) / (t2 - t0)
            b1z = ((t2 - t) * a1z + (t - t0) * a2z) / (t2 - t0)
            b2r = ((t3 - t) * a2r + (t - t1) * a3r) / (t3 - t1)
            b2z = ((t3 - t) * a2z + (t - t1) * a3z) / (t3 - t1)
            cr = ((t2 - t) * b1r + (t - t1) * b2r) / (t2 - t1)
            cz = ((t2 - t) * b1z + (t - t1) * b2z) / (t2 - t1)
            dense.append((cr, cz))

    # Resample uniformly by arc length
    cum = [0.0]
    for k in range(1, len(dense)):
        cum.append(cum[-1] + math.hypot(dense[k][0] - dense[k - 1][0], dense[k][1] - dense[k - 1][1]))
    total = max(1e-6, cum[-1])
    out = []
    idx = 0
    for k in range(n_seg + 1):
        s = total * (k / float(n_seg))
        while idx + 1 < len(cum) - 1 and cum[idx + 1] < s:
            idx += 1
        span = max(1e-9, cum[idx + 1] - cum[idx])
        frac = max(0.0, min(1.0, (s - cum[idx]) / span))
        r = dense[idx][0] + frac * (dense[idx + 1][0] - dense[idx][0])
        z = dense[idx][1] + frac * (dense[idx + 1][1] - dense[idx][1])
        out.append((r, 0.0, z))
    return out


def _sync_fourbar_visual_links(model, data, ids=None):
    """Sync visual double-parallelogram 4-bar linkages, elbow bellcrank, air tube, and coil spring."""
    if ids is None:
        ids = _resolve_sim_ids(model)
    jq = ids["jnt_qpos"]
    jd = ids["jnt_dof"]
    r_w = float(data.qpos[jq["arm_r"]])
    z_rel = float(data.qpos[jq["arm_z"]])
    is_c55 = bool(ids.get("is_c55_acrylic"))
    if is_c55:
        kp = compute_c55_linkage_keypoints(r_w, z_rel)
        q_sh, q_el = kp["q_sh"], kp["q_el"]
    else:
        kp = None
        q_sh, q_el = arm_rz_to_sh_el(r_w, z_rel)
    data.qpos[jq["arm_sh"]] = q_sh
    data.qpos[jq["arm_el"]] = q_el
    data.qvel[jd["arm_sh"]] = 0.0
    data.qvel[jd["arm_el"]] = 0.0

    # Exact analytical double-parallelogram linkage sync in arm_turret (r, z) plane.
    # Align the visible linkage to the raised hinge. Keep joint qpos unchanged.
    measured = bool(ids.get("measured_wrist_visual"))
    if measured and is_c55:
        kp = compute_c55_linkage_keypoints(r_w, z_rel + C55_MEASURED_WRIST_RAISE_M)
    fb = ids.get("fourbar_gids") or {}
    if fb and is_c55 and kp is not None:
        sr, sz = kp["S"]
        s_rear_r, s_rear_z = kp["S_rear"]
        s_horn_r, s_horn_z = kp["S_horn"]
        er, ez = kp["E"]
        e_peak_r, e_peak_z = kp["E_peak"]
        e_rear_r, e_rear_z = kp["E_rear"]
        c_rear_r, c_rear_z = kp["C_rear"]
        w_rear_r, w_rear_z = kp["W_rear"]
        w_peak_r, w_peak_z = kp["W_peak"]
        pneu_r, pneu_z = kp["W_pneu"]
        q_fa = kp["q_fa"]

        def _set_pos(gname, r_v, y_v, z_v):
            gid = fb.get(gname, -1)
            if gid >= 0:
                model.geom_pos[gid] = (r_v, y_v, z_v)

        # 1. Main Upper Arm (S -> E) double acrylic plates (+/-7.7 mm) + elbow hubs + 2 brass spacers + 4 screws
        _place_rz_bar(model, fb.get("c55_up_main_l", -1), sr, sz, er, ez, C55_Y_UPPER_MAIN)
        _place_rz_bar(model, fb.get("c55_up_main_r", -1), sr, sz, er, ez, -C55_Y_UPPER_MAIN)
        _set_pos("c55_up_hub_el", er, C55_Y_UPPER_MAIN, ez)
        _set_pos("c55_up_hub_er", er, -C55_Y_UPPER_MAIN, ez)
        for idx_s, frac in enumerate((0.34, 0.68)):
            mr = sr + frac * (er - sr)
            mz = sz + frac * (ez - sz)
            _set_pos(f"c55_up_brass_{idx_s}", mr, 0.0, mz)
            _set_pos(f"c55_up_scr_{idx_s}l", mr, C55_Y_UPPER_MAIN + 0.00175, mz)
            _set_pos(f"c55_up_scr_{idx_s}r", mr, -(C55_Y_UPPER_MAIN + 0.00175), mz)

        # 2. Main Forearm (E -> W_rear) + Rear Crank Tail (E -> C_rear) double acrylic plates (+/-10.8 mm) + hubs + 2 brass spacers + 4 screws
        _place_rz_bar(model, fb.get("c55_fore_main_l", -1), er, ez, w_rear_r, w_rear_z, C55_Y_FORE_MAIN)
        _place_rz_bar(model, fb.get("c55_fore_main_r", -1), er, ez, w_rear_r, w_rear_z, -C55_Y_FORE_MAIN)
        _set_pos("c55_fore_hub_el", er, C55_Y_FORE_MAIN, ez)
        _set_pos("c55_fore_hub_er", er, -C55_Y_FORE_MAIN, ez)
        _set_pos("c55_fore_hub_wl", w_rear_r, C55_Y_FORE_MAIN, w_rear_z)
        _set_pos("c55_fore_hub_wr", w_rear_r, -C55_Y_FORE_MAIN, w_rear_z)
        _place_rz_bar(model, fb.get("c55_crank_tail_l", -1), er, ez, c_rear_r, c_rear_z, C55_Y_FORE_MAIN)
        _place_rz_bar(model, fb.get("c55_crank_tail_r", -1), er, ez, c_rear_r, c_rear_z, -C55_Y_FORE_MAIN)
        _set_pos("c55_crank_hub_l", c_rear_r, C55_Y_FORE_MAIN, c_rear_z)
        _set_pos("c55_crank_hub_r", c_rear_r, -C55_Y_FORE_MAIN, c_rear_z)
        for idx_s, frac in enumerate((0.35, 0.68)):
            mr = er + frac * (w_rear_r - er)
            mz = ez + frac * (w_rear_z - ez)
            _set_pos(f"c55_fore_brass_{idx_s}", mr, 0.0, mz)
            _set_pos(f"c55_fore_scr_{idx_s}l", mr, C55_Y_FORE_MAIN + 0.00175, mz)
            _set_pos(f"c55_fore_scr_{idx_s}r", mr, -(C55_Y_FORE_MAIN + 0.00175), mz)

        # 3. Left (+Y) ONLY compact elbow triangular rocker plate (E, E_peak, E_rear) with open triangle cutout + 3 vertex hubs & compact bolts
        _place_rz_bar(model, fb.get("c55_el_tri_rear", -1), er, ez, e_rear_r, e_rear_z, C55_Y_EL_TRI_L, True, 0.0015)
        _place_rz_bar(model, fb.get("c55_el_tri_front", -1), er, ez, e_peak_r, e_peak_z, C55_Y_EL_TRI_L, True, 0.0015)
        _place_rz_bar(model, fb.get("c55_el_tri_top", -1), e_rear_r, e_rear_z, e_peak_r, e_peak_z, C55_Y_EL_TRI_L, True, 0.0015)
        _set_pos("c55_el_hub_e", er, C55_Y_EL_TRI_L, ez)
        _set_pos("c55_el_hub_peak", e_peak_r, C55_Y_EL_TRI_L, e_peak_z)
        _set_pos("c55_el_hub_rear", e_rear_r, C55_Y_EL_TRI_L, e_rear_z)
        _set_pos("c55_bolt_e_main", er, 0.00170, ez)
        _set_pos("c55_bolt_e_peak", e_peak_r, 0.5 * (C55_Y_EL_TRI_L + C55_Y_PAR_L), e_peak_z)
        _set_pos("c55_bolt_e_rear", e_rear_r, 0.5 * (C55_Y_EL_TRI_L + C55_Y_PAR_L), e_rear_z)
        _set_pos("c55_bolt_c_rear", c_rear_r, -0.00160, c_rear_z)

        # 4. Left (+Y) ONLY dual-stage parallel links (S_rear -> E_rear & E_peak -> W_peak at Y=+18.0 mm)
        _place_rz_bar(model, fb.get("c55_par_up_l", -1), s_rear_r, s_rear_z, e_rear_r, e_rear_z, C55_Y_PAR_L)
        _place_rz_bar(model, fb.get("c55_par_fore_l", -1), e_peak_r, e_peak_z, w_peak_r, w_peak_z, C55_Y_PAR_L)

        # 5. Right (-Y) ONLY forearm drive servo horn (S -> S_horn) & pushrod (S_horn -> C_rear)
        _place_rz_bar(model, fb.get("c55_r_horn", -1), sr, sz, s_horn_r, s_horn_z, C55_Y_R_HORN)
        _place_rz_bar(model, fb.get("c55_r_pushrod", -1), s_horn_r, s_horn_z, c_rear_r, c_rear_z, C55_Y_R_PUSHROD)
        _set_pos("c55_bolt_r_horn", s_horn_r, 0.5 * (C55_Y_R_HORN + C55_Y_R_PUSHROD), s_horn_z)

        if ids.get("cad_arm_visual"):
            cad_arm_visual.sync(model, ids["cad_arm_visual"], kp,
                                ARM_M2_MESH_PITCH, ARM_M3_MESH_PITCH, _place_rz_bar)

        # 6. Full-path continuous milky-white silicone air tube: turret base -> between upper arm plates -> elbow arch -> between forearm plates -> red collar fitting
        u1_r, u1_z = math.cos(q_sh), -math.sin(q_sh)
        n1_r, n1_z = math.sin(q_sh), math.cos(q_sh)
        u2_r, u2_z = math.cos(q_fa), -math.sin(q_fa)
        n2_r, n2_z = math.sin(q_fa), math.cos(q_fa)
        ns_r, ns_z = n1_r + n2_r, n1_z + n2_z
        ns_len = max(0.35, math.hypot(ns_r, ns_z))
        knots_rz = [
            (sr - 0.020, 0.014),
            (sr + 0.16 * ARM_L1 * u1_r + 0.0055 * n1_r, sz + 0.16 * ARM_L1 * u1_z + 0.0055 * n1_z),
            (sr + 0.56 * ARM_L1 * u1_r + 0.0095 * n1_r, sz + 0.56 * ARM_L1 * u1_z + 0.0095 * n1_z),
            (er + 0.0200 * ns_r / ns_len, ez + 0.0200 * ns_z / ns_len),
            (er + 0.30 * ARM_L2 * u2_r + 0.0068 * n2_r, ez + 0.30 * ARM_L2 * u2_z + 0.0068 * n2_z),
            (er + 0.64 * ARM_L2 * u2_r + 0.0105 * n2_r, ez + 0.64 * ARM_L2 * u2_z + 0.0105 * n2_z),
            (pneu_r, pneu_z + 0.0135),
            (pneu_r, pneu_z),
        ]
        pts = _sample_catmull_rom_equal_arc(knots_rz, C55_TUBE_SEGMENTS)
        for k in range(C55_TUBE_SEGMENTS):
            _place_3d_capsule(model, fb.get(f"arm_tube_{k}", -1), pts[k], pts[k + 1])
    elif fb:
        sr, sz = ARM_SHOULDER_DX, ARM_SHOULDER_DZ
        er = sr + ARM_L1 * math.cos(q_sh)
        ez = sz - ARM_L1 * math.sin(q_sh)
        q_fa = q_sh + q_el
        wr = er + ARM_L2 * math.cos(q_fa)
        wz = ez - ARM_L2 * math.sin(q_fa)

        s_top_r, s_top_z = sr + PAR_SH_TOP_DR, sz + PAR_SH_TOP_DZ
        s_mid_r, s_mid_z = sr + PAR_SH_MID_DR, sz + PAR_SH_MID_DZ
        e_top_r, e_top_z = er + PAR_SH_TOP_DR, ez + PAR_SH_TOP_DZ
        e_mid_r, e_mid_z = er + PAR_SH_MID_DR, ez + PAR_SH_MID_DZ
        e_fr_r, e_fr_z = er + PAR_FRONT_DR, ez + PAR_FRONT_DZ
        w_fr_r, w_fr_z = wr + PAR_FRONT_DR, wz + PAR_FRONT_DZ

        # 1. Upper-arm dual parallel aluminum pushrods (S_top <-> E_top, S_mid <-> E_mid)
        _place_rz_bar(model, fb.get("par_up_top_l", -1), s_top_r, s_top_z, e_top_r, e_top_z, PAR_UPPER_Y)
        _place_rz_bar(model, fb.get("par_up_top_r", -1), s_top_r, s_top_z, e_top_r, e_top_z, -PAR_UPPER_Y)
        _place_rz_bar(model, fb.get("par_up_mid_l", -1), s_mid_r, s_mid_z, e_mid_r, e_mid_z, PAR_UPPER_Y)
        _place_rz_bar(model, fb.get("par_up_mid_r", -1), s_mid_r, s_mid_z, e_mid_r, e_mid_z, -PAR_UPPER_Y)

        # 2. Elbow vertical triangular bellcrank truss (E, E_top, E_front)
        _place_rz_bar(model, fb.get("el_bell_rear_l", -1), er, ez, e_top_r, e_top_z, PAR_BELL_Y, True, 0.004)
        _place_rz_bar(model, fb.get("el_bell_rear_r", -1), er, ez, e_top_r, e_top_z, -PAR_BELL_Y, True, 0.004)
        _place_rz_bar(model, fb.get("el_bell_bot_l", -1), er, ez, e_fr_r, e_fr_z, PAR_BELL_Y, True, 0.004)
        _place_rz_bar(model, fb.get("el_bell_bot_r", -1), er, ez, e_fr_r, e_fr_z, -PAR_BELL_Y, True, 0.004)
        _place_rz_bar(model, fb.get("el_bell_hyp_l", -1), e_top_r, e_top_z, e_fr_r, e_fr_z, PAR_BELL_Y, True, 0.004)
        _place_rz_bar(model, fb.get("el_bell_hyp_r", -1), e_top_r, e_top_z, e_fr_r, e_fr_z, -PAR_BELL_Y, True, 0.004)

        # 3. Elbow silver hex bolts (E_top, E_mid, E_front)
        for bname, br, bz in (
            ("bolt_e_top", e_top_r, e_top_z),
            ("bolt_e_mid", e_mid_r, e_mid_z),
            ("bolt_e_front", e_fr_r, e_fr_z),
        ):
            gid = fb.get(bname, -1)
            if gid >= 0:
                model.geom_pos[gid] = (br, 0.0, bz)

        # 4. Forearm front parallel pull-rod (E_front <-> W_front)
        _place_rz_bar(model, fb.get("par_fore_l", -1), e_fr_r, e_fr_z, w_fr_r, w_fr_z, PAR_FORE_Y)
        _place_rz_bar(model, fb.get("par_fore_r", -1), e_fr_r, e_fr_z, w_fr_r, w_fr_z, -PAR_FORE_Y)

        # 5. Soft curved translucent silicone air tube arching smoothly in 3D from elbow to wrist fitting
        p0 = (er - 0.006, 0.011, ez + 0.014)
        p2 = (wr + 0.028, 0.002, wz - 0.032)
        p1 = (0.5 * (p0[0] + p2[0]) + 0.022, 0.014, 0.5 * (p0[2] + p2[2]) + 0.042)
        n_seg = 6
        pts = []
        for k in range(n_seg + 1):
            t = k / float(n_seg)
            u = 1.0 - t
            pts.append((
                u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0],
                u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1],
                u * u * p0[2] + 2.0 * u * t * p1[2] + t * t * p2[2],
            ))
        for k in range(n_seg):
            _place_3d_capsule(model, fb.get(f"arm_tube_{k}", -1), pts[k], pts[k + 1])

    q_spring = _clamp(data.qpos[jq["cup_spring"]], 0.0, 0.014)
    ring_ids = ids["spring_ring_ids"]
    n_rings = len(ring_ids)
    core_id = ids["spring_core_id"]
    if ids.get("is_c55_acrylic"):
        z_wrist_bot = -0.03450 + (C55_MEASURED_WRIST_RAISE_M if measured else 0.)
        z_nut_top = float(ids.get("c55_nut_top_z", -0.04740)) + q_spring
        r_wire = 0.00052
        z_lo = z_nut_top + r_wire
        z_hi = max(z_lo + 0.0005, z_wrist_bot - r_wire)
        for i, gid in enumerate(ring_ids):
            if gid >= 0:
                frac = (i + 0.5) / float(max(1, n_rings))
                model.geom_pos[gid, 2] = z_lo + frac * (z_hi - z_lo)
        if core_id >= 0:
            z_core_top = -0.03150 + (C55_MEASURED_WRIST_RAISE_M if measured else 0.)
            z_core_bot = min(z_core_top - 0.0010, z_nut_top - 0.0004)
            model.geom_pos[core_id, 2] = 0.5 * (z_core_top + z_core_bot)
            model.geom_size[core_id, 1] = max(0.0005, 0.5 * (z_core_top - z_core_bot))
    else:
        z_wrist_bot = -0.0325
        z_nut_top = -0.0479 + q_spring
        for i, gid in enumerate(ring_ids):
            if gid >= 0:
                frac = (i + 0.5) / float(max(1, n_rings))
                model.geom_pos[gid, 2] = z_nut_top + frac * (z_wrist_bot - z_nut_top)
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


def _encode_jpg(rgb, quality=93, subsampling=0):
    buf = io.BytesIO()
    PILImage.fromarray(rgb, mode="RGB").save(
        buf, format="JPEG", quality=int(quality), subsampling=int(subsampling)
    )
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

    fl_tex = (cfg.get("floor") or {}).get("texture")
    ee_style = str(((cfg.get("car") or {}).get("end_effector_style")) or "legacy")
    if fl_tex == "matte_desk":
        _inject_tex("floor_tex", amp=3.0, low_res=24)
    elif fl_tex == "wood" and ee_style == "c55_real_acrylic":
        tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "floor_tex")
        if tid >= 0:
            adr = int(model.tex_adr[tid])
            h = int(model.tex_height[tid])
            w = int(model.tex_width[tid])
            nc = int(model.tex_nchannel[tid])
            if h > 0 and w > 0 and nc >= 3:
                sl = model.tex_data[adr : adr + h * w * nc].reshape(h, w, nc)
                base_rgb = sl[0, 0, :3].astype(np.float32)
                # Clean warm wood solid-color base (<= +/-2% plank tone & subtle <=2% grain) + soft parallel plank gaps
                yy = np.arange(h, dtype=np.float32)[:, None]
                xx = np.arange(w, dtype=np.float32)[None, :]
                n_planks = 4
                plank_w = float(h) / float(n_planks)
                plank_idx = np.floor(yy / plank_w).astype(np.int32)
                plank_tone = np.array([1.016, 0.986, 1.008, 0.990], dtype=np.float32)[plank_idx % n_planks]
                phase_y = (2.0 * math.pi / float(h)) * yy
                phase_x = (2.0 * math.pi / float(w)) * xx
                plank_phase = ((plank_idx % n_planks).astype(np.float32) * 1.91)
                grain_soft = (
                    0.60 * np.sin(6.0 * phase_y + 0.35 * np.sin(phase_x + plank_phase) + 0.4)
                    + 0.40 * np.sin(14.0 * phase_y - 0.25 * np.cos(2.0 * phase_x + plank_phase) + 1.5)
                )
                mod = plank_tone * (1.032 + 0.014 * grain_soft)
                # Subtle soft parallel longitudinal plank gap seams + sparse staggered cross-plank butt joints
                dist_seam = np.minimum(yy % plank_w, plank_w - (yy % plank_w))
                seam_y = np.exp(-0.5 * (dist_seam / 2.4) ** 2).astype(np.float32)
                x_joint = ((plank_idx * 317 + 184) % w).astype(np.float32)
                dist_x = np.minimum(np.abs(xx - x_joint), w - np.abs(xx - x_joint))
                seam_x = np.exp(-0.5 * (dist_x / 2.2) ** 2).astype(np.float32)
                seam_mask = np.maximum(seam_y, 0.72 * seam_x)
                mod = mod * (1.0 - 0.16 * seam_mask)
                wood_rgb = np.clip(base_rgb[None, None, :] * mod[:, :, None], 0.0, 255.0).astype(np.uint8)
                sl[:, :, :3] = wood_rgb
    for b in cfg.get("blocks") or []:
        if ee_style == "c55_real_acrylic":
            tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, f"tex_{b['name']}")
            if tid >= 0:
                adr = int(model.tex_adr[tid])
                h = int(model.tex_height[tid])
                w = int(model.tex_width[tid])
                nc = int(model.tex_nchannel[tid])
                if h > 0 and w > 0 and nc >= 3:
                    sl = model.tex_data[adr : adr + h * w * nc].reshape(h, w, nc)
                    yy = np.arange(h, dtype=np.float32)[:, None]
                    xx = np.arange(w, dtype=np.float32)[None, :]
                    py = (2.0 * math.pi / float(h)) * yy
                    px = (2.0 * math.pi / float(w)) * xx
                    wgrain = 0.6 * np.sin(10.0 * py + 0.4 * np.sin(px)) + 0.4 * np.sin(24.0 * py + 1.3)
                    micro = rng.normal(0.0, 0.9, size=(h, w)).astype(np.float32)
                    delta = np.rint(3.2 * wgrain + micro).astype(np.int16)[:, :, None]
                    sl[:, :, :3] = np.clip(sl[:, :, :3].astype(np.int16) + delta, 0, 255).astype(np.uint8)
        else:
            amp = 3.5 if float(b.get("roughness", 0.65)) <= 0.55 else 10.0
            _inject_tex(f"tex_{b['name']}", amp=amp, low_res=28)


class _PersistentOffscreenRenderer:
    """Single-GLContext / reusable-MjrContext HD MSAA renderer supporting static CAD STL meshes with zero leak."""

    def __init__(self, max_width=TP_WIDTH, max_height=TP_HEIGHT):
        self.max_width = int(max_width)
        self.max_height = int(max_height)
        self._gl = None
        self._mjr = None
        self._shadow_size = None
        self._offsamples = None
        self._offsamples_fallback = False
        self._ntex_cap = 0
        self._mesh_sig = None
        self._scene = None
        self._fp_buf = np.empty((FP_HEIGHT, FP_WIDTH, 3), dtype=np.uint8)
        self._wide_buffers = {}
        self._fp_hd_buf = np.empty((FP_HD_HEIGHT, FP_HD_WIDTH, 3), dtype=np.uint8)
        self._tp_buf = np.empty((TP_HEIGHT, TP_WIDTH, 3), dtype=np.uint8)
        self._fp_cam = mujoco.MjvCamera()
        self._fp_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._fp_wide_cam = mujoco.MjvCamera()
        self._fp_wide_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED

    def bind_model(self, model, cam_id):
        if self._gl is None:
            self._gl = mujoco.GLContext(self.max_width, self.max_height)
        self._gl.make_current()

        if self._offsamples_fallback and int(model.vis.quality.offsamples) > 0:
            model.vis.quality.offsamples = 0

        shadow_sz = int(model.vis.quality.shadowsize)
        offsamples = int(model.vis.quality.offsamples)
        mesh_sig = (int(model.nmesh), int(model.nmeshvert), int(model.nmeshface))
        can_reuse = (
            self._mjr is not None
            and shadow_sz == self._shadow_size
            and offsamples == self._offsamples
            and int(model.ntex) <= self._ntex_cap
            and mesh_sig == self._mesh_sig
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
            try:
                self._mjr = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
            except Exception:
                if int(model.vis.quality.offsamples) > 0:
                    model.vis.quality.offsamples = 0
                    offsamples = 0
                    self._offsamples_fallback = True
                    self._mjr = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
                else:
                    raise
            self._shadow_size = shadow_sz
            self._offsamples = offsamples
            self._ntex_cap = int(self._mjr.ntexture)
            self._mesh_sig = mesh_sig

        self._scene = mujoco.MjvScene(model, maxgeom=1800)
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

    def render_fp_wide(self, model, data, opt_fp, cam_wide_id, width, height):
        self._gl.make_current()
        self._fp_wide_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._fp_wide_cam.fixedcamid = int(cam_wide_id)
        mujoco.mjv_updateScene(
            model, data, opt_fp, None, self._fp_wide_cam, mujoco.mjtCatBit.mjCAT_ALL, self._scene
        )
        w_i, h_i = int(width), int(height)
        key = (h_i, w_i)
        if key not in self._wide_buffers:
            self._wide_buffers[key] = np.empty((h_i, w_i, 3), dtype=np.uint8)
        buf = self._wide_buffers[key]
        vp = mujoco.MjrRect(0, 0, w_i, h_i)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._mjr)
        mujoco.mjr_render(vp, self._scene, self._mjr)
        mujoco.mjr_readPixels(buf, None, vp, self._mjr)
        return buf[::-1].copy()

    def render_fp_hd(self, model, data, opt_fp):
        self._gl.make_current()
        mujoco.mjv_updateScene(
            model, data, opt_fp, None, self._fp_cam, mujoco.mjtCatBit.mjCAT_ALL, self._scene
        )
        vp = mujoco.MjrRect(0, 0, FP_HD_WIDTH, FP_HD_HEIGHT)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._mjr)
        mujoco.mjr_render(vp, self._scene, self._mjr)
        mujoco.mjr_readPixels(self._fp_hd_buf, None, vp, self._mjr)
        return self._fp_hd_buf[::-1].copy()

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
        self._offsamples = None
        self._ntex_cap = 0
        self._mesh_sig = None


class SimEngine:
    """Single-thread MuJoCo 4.0 simulation engine with thread-safe camera, agent, and eval snapshots."""

    def __init__(
        self,
        preset="yellow_green_cubes",
        pitch_deg=None,
        config=None,
        config_path=None,
        seed=2026,
        tag="",
        headless=False,
        expose_vacuum_sensor=False,
        expose_tactile_stall=False,
        enable_perceive_overlay=False,
        record_dir=None,
        hd_lens=False,
    ):
        self._hd_lens = bool(hd_lens)
        self._native_meta = self._viewer_meta = None
        self._headless = bool(headless)
        self._enable_perceive_overlay = bool(enable_perceive_overlay)
        self._recorder = EpisodeRecorder(record_dir)

        if config_path:
            loaded = load_config_file(config_path, base_dir=Path(__file__).resolve().parent)
            if seed is not None and seed != 2026:
                loaded["seed"] = int(seed)
            cfg = normalize_scene_config(config, base=loaded) if config else loaded
        elif config is not None:
            if isinstance(config, dict) and (config.get("preset") in PRESETS or config.get("task") in PRESETS):
                cfg = normalize_scene_config(config, base=None)
            else:
                base_cfg = get_preset(preset, seed=seed)
                cfg = normalize_scene_config(config, base=base_cfg)
        else:
            cfg = get_preset(preset, seed=seed)

        self._seed = int(cfg.get("seed", seed if seed is not None else 2026))
        cfg["seed"] = self._seed
        self._tag = str(tag if tag else cfg.get("tag", "")).strip()
        cfg["tag"] = self._tag

        if pitch_deg is not None:
            cfg = normalize_scene_config({"camera_pitch_deg": pitch_deg}, base=cfg)

        er = cfg.setdefault("eval_rules", copy.deepcopy(DEFAULT_EVAL_RULES))
        if expose_vacuum_sensor:
            er["expose_vacuum_sensor"] = True
        if expose_tactile_stall:
            er["expose_tactile_stall"] = True
        self._expose_vacuum_sensor = bool(er.get("expose_vacuum_sensor", False))
        self._expose_tactile_stall = bool(er.get("expose_tactile_stall", False))

        self._base_scene_config = copy.deepcopy(cfg)
        self._scene_config = copy.deepcopy(cfg)

        self._lock = threading.Lock()
        self._cmd_queue = queue.Queue()
        self._stop_evt = threading.Event()
        self._wake_evt = threading.Event()
        self._ready_evt = threading.Event()
        self._thread = None
        self._running = False
        self._error = None

        self._rng = np.random.default_rng(self._seed)

        # Latest rendered & physics snapshots (guarded by self._lock)
        self._frame_fp_rgb = None
        self._frame_yuy2 = b""
        self._frame_yuy2_seq = -1
        self._frame_png = b""
        self._frame_png_seq = -1
        self._frame_fp_jpg = b""
        self._frame_tp_jpg = b""
        self._frame_fp_hd_rgb = None
        self._frame_tp_rgb = None
        self._frame_seq = 0
        self._frame_ts = 0.0
        self._state = {}
        self._agent_obs = {}
        self._eval_status = {}

        # Interactive 3rd-person orbit fast-path & HQ auto-restore state
        self._last_orbit_interactive_t = 0.0
        self._tp_needs_hq_restore = False

        # Episode accounting & strict termination lock (guarded by self._lock)
        self._ep_observe_count = 0
        self._ep_action_count = 0
        self._ep_wall_start_t = None
        self._ep_wall_end_t = None
        self._ep_terminated = False
        self._ep_failed_reason = None
        self._ep_success = False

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

        # Shadow dual-dispatch replay/comparison history (guarded by self._lock)
        self._admission_lock = threading.Lock()
        self._scene_ready = None
        self._shadow_history = []
        self._shadow_seq = 0
        self._base_is_preset = config is None and not config_path
        self._base_spawn_meta = None
        self._c55_spawn_meta = None
        self._c55_pick_truth = {"ok": True, "has_block": False}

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
        self._wake_evt.set()
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=5.0)
        with self._lock:
            self._running = False
            if th is not None and not th.is_alive():
                self._thread = None

    def _enqueue_cmd(self, kind, payload, evt=None):
        if kind in ("reset_scene", "eval_reset", "import_config", "load_preset", "c55_random_pick"):
            with self._admission_lock:
                self._scene_ready = evt
                self._cmd_queue.put((kind, payload, evt))
        else:
            self._cmd_queue.put((kind, payload, evt))
        self._wake_evt.set()

    @contextmanager
    def _admit_action(self, shadow):
        # Serialize only admission and enqueue. The simulation thread publishes
        # the preceding reset without this lock. Never hold it during motion.
        with self._admission_lock:
            if self._scene_ready is not None:
                if not self._scene_ready.wait(timeout=10.0):
                    raise TimeoutError("Previous scene change has not been published")
                self._scene_ready = None
            if shadow is not None:
                with self._lock:
                    self._shadow_seq += 1
                    shadow["history"] = self._shadow_history
                    if shadow["seq"] is None:
                        shadow["seq"] = self._shadow_seq
            yield

    def get_health(self):
        with self._lock:
            return {
                "ok": bool(self._running and self._error is None and self._frame_seq > 0),
                "running": bool(self._running),
                "frame_seq": int(self._frame_seq),
                "fps": float(self._state.get("fps", 0.0)),
                "preset": self._scene_config.get("preset", "custom"),
                "task": self._scene_config.get("task", self._scene_config.get("preset", "custom")),
                "seed": int(self._seed),
                "tag": self._tag,
                "headless": bool(self._headless),
                "recording": bool(self._recorder.enabled),
                "episode_dir": self._recorder.episode_dir,
                "terminated": bool(self._ep_terminated),
                "failed_reason": self._ep_failed_reason,
                "error": self._error,
            }

    def get_state(self):
        with self._lock:
            return copy.deepcopy(self._state)

    def _current_wall_time_locked(self):
        if self._ep_wall_start_t is None:
            return 0.0
        end_t = self._ep_wall_end_t if self._ep_wall_end_t is not None else time.monotonic()
        return max(0.0, float(end_t - self._ep_wall_start_t))

    def _lock_veto_locked(self, reason):
        if self._ep_terminated or self._ep_success:
            return
        self._ep_terminated = True
        self._ep_failed_reason = str(reason)
        if self._ep_wall_start_t is not None and self._ep_wall_end_t is None:
            self._ep_wall_end_t = time.monotonic()
        if isinstance(self._eval_status, dict):
            self._eval_status["terminated"] = True
            self._eval_status["failed_reason"] = str(reason)
            self._eval_status["success"] = False
            self._eval_status["strict_score"] = 0
            self._eval_status["spl_score"] = 0.0
            self._eval_status["wall_time_s"] = round(self._current_wall_time_locked(), 3)
            if isinstance(self._eval_status.get("stage_detail"), dict):
                self._eval_status["stage_detail"]["reason"] = str(reason)

    def _gate_agent_call(self, kind):
        """Enforce strict_veto termination, max_calls budget, and max_wall_s timeout.

        Starts wall_time_s lazily on the first valid agent call.
        Returns `(allowed: bool, rejected_dict_or_None)`.
        """
        flush_eval = None
        flush_cfg = None
        with self._lock:
            er = self._scene_config.get("eval_rules") or DEFAULT_EVAL_RULES
            strict_veto = bool(er.get("strict_veto", False))
            max_calls = int(er.get("max_calls", 64))
            max_wall_s = float(er.get("max_wall_s", 600.0))

            if self._ep_terminated and not self._ep_success:
                reason = str(self._ep_failed_reason or "EPISODE_TERMINATED")
                return False, {
                    "ok": False,
                    "terminated": True,
                    "stop_now": True,
                    "failed_reason": reason,
                    "strict_score": 0,
                    "spl_score": 0.0,
                    "message": (
                        f"EPISODE TERMINATED ({reason}). STOP IMMEDIATELY - "
                        "do NOT call any more tools or retry commands."
                    ),
                    "_http_status": 409,
                }

            if strict_veto and not self._ep_success:
                wall_now = self._current_wall_time_locked()
                if self._ep_wall_start_t is not None and wall_now > max_wall_s:
                    self._lock_veto_locked("TIMEOUT")
                    flush_eval = copy.deepcopy(self._eval_status)
                    flush_cfg = copy.deepcopy(self._scene_config)
                elif (self._ep_observe_count + self._ep_action_count) >= max_calls:
                    self._lock_veto_locked("BUDGET_EXCEEDED")
                    flush_eval = copy.deepcopy(self._eval_status)
                    flush_cfg = copy.deepcopy(self._scene_config)

            if flush_eval is not None:
                reason = self._ep_failed_reason
            else:
                if self._ep_wall_start_t is None and not self._ep_success and not self._ep_terminated:
                    self._ep_wall_start_t = time.monotonic()
                if kind == "observe":
                    self._ep_observe_count += 1
                else:
                    self._ep_action_count += 1
                budget = self._call_budget_snapshot_locked()
                if isinstance(self._eval_status, dict):
                    self._eval_status["observe_count"] = int(self._ep_observe_count)
                    self._eval_status["action_count"] = int(self._ep_action_count)
                    self._eval_status["total_calls"] = budget["total_calls"]
                    self._eval_status["max_calls"] = budget["max_calls"]
                    self._eval_status["remaining_calls"] = budget["remaining_calls"]
                    self._eval_status["wall_time_s"] = budget["wall_time_s"]
                    self._eval_status["max_wall_s"] = budget["max_wall_s"]
                    self._eval_status["remaining_wall_s"] = budget["remaining_wall_s"]
                if isinstance(self._agent_obs, dict):
                    self._agent_obs["action_count"] = int(self._ep_action_count)
                    self._agent_obs.update(budget)
                return True, None

        self._recorder.update_final_eval(flush_eval, config_snapshot=flush_cfg)
        self._enqueue_cmd("sync_veto", reason, None)
        return False, {
            "ok": False,
            "terminated": True,
            "stop_now": True,
            "failed_reason": reason,
            "strict_score": 0,
            "spl_score": 0.0,
            "message": (
                f"EPISODE TERMINATED ({reason}). STOP IMMEDIATELY - "
                "do NOT call any more tools or retry commands."
            ),
            "_http_status": 409,
        }

    def _record_agent_step(self, endpoint, req_data, before_png=None, after_png=None):
        if not self._recorder.enabled:
            return
        with self._lock:
            wall_s = self._current_wall_time_locked()
            sim_s = float(self._eval_status.get("sim_time_s", 0.0))
            obs = copy.deepcopy(self._agent_obs)
            if not self._expose_vacuum_sensor:
                obs.pop("vacuum_sealed", None)
            ev = copy.deepcopy(self._eval_status)
            term = bool(self._ep_terminated)
            reason = self._ep_failed_reason
            cfg_snap = copy.deepcopy(self._scene_config)
        self._recorder.record_step(
            wall_time_s=wall_s,
            sim_time_s=sim_s,
            endpoint=endpoint,
            request_data=req_data,
            agent_obs=obs,
            eval_status=ev,
            terminated=term,
            failed_reason=reason,
            config_snapshot=cfg_snap,
            before_png=before_png,
            after_png=after_png,
        )

    def _call_budget_snapshot_locked(self):
        er = self._scene_config.get("eval_rules") or DEFAULT_EVAL_RULES
        max_calls = int(er.get("max_calls", 64))
        total_calls = int(self._ep_observe_count + self._ep_action_count)
        max_wall_s = round(float(er.get("max_wall_s", 600.0)), 1)
        wall_time_s = round(self._current_wall_time_locked(), 2)
        remaining_wall_s = round(max(0.0, max_wall_s - wall_time_s), 2)
        return {
            "total_calls": total_calls,
            "max_calls": max_calls,
            "remaining_calls": max(0, max_calls - total_calls),
            "wall_time_s": wall_time_s,
            "max_wall_s": max_wall_s,
            "remaining_wall_s": remaining_wall_s,
        }

    def get_agent_observation(self, count_call=True):
        """Anti-cheat observation for evaluated agents (never leaks block coords, odom, or block tactile stall)."""
        if count_call:
            allowed, rejected = self._gate_agent_call("observe")
            if not allowed:
                return rejected
        with self._lock:
            obs = copy.deepcopy(self._agent_obs)
            obs.update(self._call_budget_snapshot_locked())
            if not self._expose_vacuum_sensor:
                obs.pop("vacuum_sealed", None)
        if count_call:
            self._record_agent_step("GET /api/agent/observation", {}, before_png=None, after_png=None)
        return obs

    def get_eval_status(self):
        """Judge-only benchmark status with strict_score, spl_score, veto state, and full ground-truth state."""
        flush_eval = None
        flush_cfg = None
        with self._lock:
            er = self._scene_config.get("eval_rules") or DEFAULT_EVAL_RULES
            if (
                bool(er.get("strict_veto", False))
                and not self._ep_terminated
                and not self._ep_success
                and self._current_wall_time_locked() > float(er.get("max_wall_s", 600.0))
            ):
                self._lock_veto_locked("TIMEOUT")
                flush_eval = copy.deepcopy(self._eval_status)
                flush_cfg = copy.deepcopy(self._scene_config)
            ev = copy.deepcopy(self._eval_status)
            if isinstance(ev, dict):
                ev["wall_time_s"] = round(self._current_wall_time_locked(), 3)
                ev["observe_count"] = int(self._ep_observe_count)
                ev["action_count"] = int(self._ep_action_count)
                ev["total_calls"] = int(self._ep_observe_count + self._ep_action_count)
                ev["episode_dir"] = self._recorder.episode_dir
        if flush_eval is not None:
            self._recorder.update_final_eval(flush_eval, config_snapshot=flush_cfg)
            self._enqueue_cmd("sync_veto", "TIMEOUT", None)
        return ev

    def export_scene_config(self):
        """Export complete declarative scene + noise + eval_rules JSON config snapshot."""
        with self._lock:
            cfg = copy.deepcopy(self._scene_config)
            cfg["seed"] = int(self._seed)
            cfg["tag"] = self._tag
            cfg["task"] = str(cfg.get("task") or cfg.get("preset") or "custom")
            er = cfg.setdefault("eval_rules", copy.deepcopy(DEFAULT_EVAL_RULES))
            er["expose_vacuum_sensor"] = bool(self._expose_vacuum_sensor)
            er["expose_tactile_stall"] = bool(self._expose_tactile_stall)
            return cfg

    def import_scene_config(self, config_or_path, base_dir=None):
        """Atomically validate, load, and rebuild from a declarative config dict or file path."""
        evt = threading.Event()
        res_box = {}
        self._enqueue_cmd("import_config", (copy.deepcopy(config_or_path), base_dir, res_box), evt)
        evt.wait(timeout=10.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_state()

    def get_frame_yuy2(self):
        with self._lock:
            seq = int(self._frame_seq)
            ts = float(self._frame_ts)
            if self._frame_yuy2_seq == seq and self._frame_yuy2:
                return self._frame_yuy2, seq, ts, FP_WIDTH, FP_HEIGHT
            rgb_fp = self._frame_fp_rgb
            fallback = self._frame_yuy2
        if rgb_fp is None:
            return fallback, seq, ts, FP_WIDTH, FP_HEIGHT
        yuy2_bytes = rgb_to_yuy2_bytes(rgb_fp)
        with self._lock:
            if int(self._frame_seq) == seq:
                self._frame_yuy2 = yuy2_bytes
                self._frame_yuy2_seq = seq
        return yuy2_bytes, seq, ts, FP_WIDTH, FP_HEIGHT

    def get_frame_png(self):
        return self.camera_packet("native")[0]

    def camera_packet(self, source):
        """Snapshot pixels and their publication metadata together. Encode outside the lock."""
        with self._lock:
            if source == "viewer-jpg":
                return self._frame_fp_jpg, self._viewer_meta
            if source == "viewer-png" and self._frame_fp_hd_rgb is not None:
                rgb, meta = self._frame_fp_hd_rgb, self._viewer_meta
                native = False
            else:
                if source not in ("native", "viewer-png"):
                    raise ValueError("Unknown camera source")
                native = True
                rgb, meta = self._frame_fp_rgb, self._native_meta
                if source == "viewer-png" and meta:
                    meta = dict(meta, source="headless-native" if self._headless else "viewer-native-fallback")
                if self._frame_png_seq == self._frame_seq and self._frame_png:
                    return self._frame_png, meta
            seq = self._frame_seq
        if rgb is None:
            return b"", None
        png = _encode_png(rgb)
        if native:
            with self._lock:
                if self._frame_seq == seq:
                    self._frame_png, self._frame_png_seq = png, seq
        return png, meta

    def get_view_jpg(self, view):
        v = str(view or "").strip().lower()
        with self._lock:
            if v == "first":
                return self._frame_fp_jpg
            if v == "third":
                self._tp_render_requested = True
                return self._frame_tp_jpg
        raise ValueError(f"unknown view '{view}'; expected 'first' or 'third'")

    def get_view_png(self, view):
        """Return lossless HD PNG for Web UI / paper figures (encoded on demand)."""
        v = str(view or "").strip().lower()
        if v == "first":
            return self.camera_packet("viewer-png")[0]
        if v != "third":
            raise ValueError(f"unknown view '{view}'; expected 'first' or 'third'")
        with self._lock:
            self._tp_render_requested = True
            rgb = self._frame_tp_rgb
        return _encode_png(rgb) if rgb is not None else b""

    def set_cmd_vel(self, vx, wz, ttl_s=0.45, *, _shadow=None):
        vx_c = _clamp(vx, -0.8, 0.8)
        wz_c = _clamp(wz, -3.5, 3.5)
        ttl_c = _clamp(ttl_s, 0.01, 5.0)
        is_nonzero = abs(vx_c) > 1e-6 or abs(wz_c) > 1e-6
        with self._admit_action(_shadow):
            if is_nonzero:
                allowed, rejected = self._gate_agent_call("cmd_vel")
                if not allowed:
                    return rejected
            before_png = self.get_frame_png() if (is_nonzero and self._recorder.enabled) else None
            evt = threading.Event() if (is_nonzero and self._recorder.enabled) else None
            self._enqueue_cmd("cmd_vel", (vx_c, wz_c, ttl_c), evt)
        if evt is not None:
            evt.wait(timeout=0.5)
            after_png = self.get_frame_png()
            self._record_agent_step(
                "POST /api/cmd_vel",
                {"vx": round(vx_c, 4), "wz": round(wz_c, 4), "ttl_s": round(ttl_c, 3)},
                before_png=before_png,
                after_png=after_png,
            )
        with self._lock:
            budget = self._call_budget_snapshot_locked()
        return {"ok": True, "vx": round(vx_c, 4), "wz": round(wz_c, 4), "ttl_s": round(ttl_c, 3), **budget}

    def _arm_cmd_bounds_locked(self):
        car_cfg = self._scene_config.get("car") or {}
        asc = car_cfg.get("arm_scale") if isinstance(car_cfg.get("arm_scale"), dict) else None
        if not asc:
            return (100.0, 300.0, -40.0, 40.0, 0.0, 140.0)
        return (
            float(asc.get("x_min_cmd", 100.0)),
            float(asc.get("x_max_cmd", 360.0)),
            float(asc.get("y_min_cmd", -85.0)),
            float(asc.get("y_max_cmd", 85.0)),
            float(asc.get("z_min_cmd", -30.0)),
            float(asc.get("z_max_cmd", 140.0)),
        )

    def _published_arm_view(self):
        # Publications replace the state and RGB buffers together. Retain this
        # pair until the caller finishes encoding, even if another move starts.
        with self._lock:
            return self._state, self._frame_fp_rgb

    def _finish_arm(self, evt, box, status, phase):
        box.update(status)
        box["view"] = self._published_arm_view()
        box["frame_phase"] = phase
        evt.set()

    def _supersede_arm(self, ctx):
        for evt, box, _ in ctx.get("arm_waiters", ()):
            status = dict(arrived=False, stalled=False, stall_reason=None, receipt_status="superseded")
            self._finish_arm(evt, box, status, "before_replacement")
        ctx["arm_waiters"] = []

    def set_arm_position(self, x, y, z, wait=False, timeout_s=4.0, *, _shadow=None):
        with self._admit_action(_shadow):
            allowed, rejected = self._gate_agent_call("arm_position")
            if not allowed:
                return rejected
            with self._lock:
                x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = self._arm_cmd_bounds_locked()
            tx = _clamp(x, x_lo, x_hi)
            ty = _clamp(y, y_lo, y_hi)
            tz = _clamp(z, z_lo, z_hi)
            before_png = self.get_frame_png() if self._recorder.enabled else None
            evt = threading.Event() if wait else None
            res_box = {"shadow_sync": _shadow is not None and wait}
            view = self._published_arm_view()
            self._enqueue_cmd("arm_pos", (tx, ty, tz, res_box), evt)
        cmd_list = [round(tx, 2), round(ty, 2), round(tz, 2)]
        completed = wait and evt.wait(timeout=max(0.1, float(timeout_s)))
        # A queue receipt says nothing about a gate that may run later.
        decision = res_box.get("accepted_by_firmware") if wait else None
        timed_out = wait and not completed
        arrived = bool(completed and decision and res_box.get("arrived"))
        stalled = bool(timed_out or (completed and res_box.get("stalled")))
        phase = "before_enqueue"
        if completed and "view" in res_box:
            view, phase = res_box["view"], res_box["frame_phase"]
            status = res_box.get("receipt_status") or ("arrived" if arrived else "stalled")
        elif not wait:
            status = "queued"
        else:
            status = "timeout" if timed_out else "interrupted"
        if _shadow is not None:
            _shadow.update(view=view, frame_phase=phase)
        with self._lock:
            expose_tactile = bool(self._expose_tactile_stall)
            budget = self._call_budget_snapshot_locked()
        out = {
            "ok": True,
            "arrived": arrived,
            "stalled": stalled,
            "stall_reason": "timeout" if timed_out else res_box.get("stall_reason") if completed else None,
            "receipt_status": status,
            "firmware_decided": decision is not None,
            "accepted_by_firmware": decision is True,
            "dropped_reason": res_box.get("dropped_reason") if decision is False else None,
            "arm_cmd_xyz": cmd_list,
            **budget,
        }
        if wait:
            out["arm_actual_xyz"] = list(view[0].get("arm_actual_xyz", cmd_list)) if expose_tactile else cmd_list
        after_png = _encode_png(view[1]) if self._recorder.enabled and view[1] is not None else None
        self._record_agent_step(
            "POST /api/arm_position",
            {"x": cmd_list[0], "y": cmd_list[1], "z": cmd_list[2], "wait": bool(wait)},
            before_png=before_png,
            after_png=after_png,
        )
        return out

    def set_pump(self, on, *, _shadow=None):
        with self._admit_action(_shadow):
            allowed, rejected = self._gate_agent_call("pump")
            if not allowed:
                return rejected
            before_png = self.get_frame_png() if self._recorder.enabled else None
            evt = threading.Event()
            self._enqueue_cmd("pump", bool(on), evt)
        evt.wait(timeout=1.5)
        with self._lock:
            budget = self._call_budget_snapshot_locked()
            out = {
                "ok": True,
                "pump_on": bool(self._state.get("pump_on", False)),
                **budget,
            }
            if self._expose_vacuum_sensor:
                out["vacuum_sealed"] = bool(self._state.get("attached_block") is not None)
        after_png = self.get_frame_png() if self._recorder.enabled else None
        self._record_agent_step(
            "POST /api/pump",
            {"on": bool(on)},
            before_png=before_png,
            after_png=after_png,
        )
        return out

    def shadow_step(self, req):
        """Synchronous shadow dual-dispatch step for real-to-sim comparison and log replay.

        Accepts `{seq, ts_ms, cmd_type: "arm"|"pump"|"cmd_vel"|"capture", payload, wait_settle, capture_frame}`.
        """
        if not isinstance(req, dict):
            raise ValueError("shadow_step request must be a JSON object")
        cmd_type = str(req.get("cmd_type") or "capture").strip().lower()
        if cmd_type not in ("arm", "pump", "cmd_vel", "capture"):
            raise ValueError(f"unsupported shadow cmd_type '{cmd_type}'; expected arm|pump|cmd_vel|capture")
        payload = req.get("payload") if isinstance(req.get("payload"), dict) else {}
        wait_settle = bool(req.get("wait_settle", True))
        capture_frame = req.get("capture_frame", False)
        timeout_s = float(req.get("timeout_s", 5.0))

        snapshot = {"seq": int(req["seq"]) if req.get("seq") is not None else None}
        ts_ms = float(req["ts_ms"]) if "ts_ms" in req and req["ts_ms"] is not None else round(time.time() * 1000.0, 2)

        accepted_by_firmware = True
        dropped_reason = None
        arrived = True
        stalled = False
        stall_reason = None

        if cmd_type == "arm":
            if "xyz" in payload and isinstance(payload["xyz"], (list, tuple)) and len(payload["xyz"]) >= 3:
                ax, ay, az = float(payload["xyz"][0]), float(payload["xyz"][1]), float(payload["xyz"][2])
            elif all(k in payload for k in ("x", "y", "z")):
                ax, ay, az = float(payload["x"]), float(payload["y"]), float(payload["z"])
            else:
                raise ValueError("shadow cmd_type='arm' requires payload.x/y/z or payload.xyz")
            res = self.set_arm_position(ax, ay, az, wait=wait_settle, timeout_s=timeout_s, _shadow=snapshot)
            if isinstance(res, dict) and res.get("_http_status") == 409:
                return res
            accepted_by_firmware = bool(res.get("accepted_by_firmware", True))
            dropped_reason = res.get("dropped_reason")
            arrived = bool(res.get("arrived", True))
            stalled = bool(res.get("stalled", False))
            stall_reason = res.get("stall_reason")

        elif cmd_type == "pump":
            on = bool(payload.get("on", payload.get("pump_on", False)))
            res = self.set_pump(on, _shadow=snapshot)
            if isinstance(res, dict) and res.get("_http_status") == 409:
                return res
            if wait_settle:
                st0 = self.get_state()
                target_t = float(st0.get("sim_time_s", 0.0)) + 0.08
                dl = time.monotonic() + min(2.0, timeout_s)
                while time.monotonic() < dl:
                    if float(self.get_state().get("sim_time_s", 0.0)) >= target_t:
                        break
                    time.sleep(0.015)

        elif cmd_type == "cmd_vel":
            vx = float(payload.get("vx", 0.0))
            wz = float(payload.get("wz", 0.0))
            ttl_s = float(payload.get("ttl_s", 0.45))
            res = self.set_cmd_vel(vx, wz, ttl_s=ttl_s, _shadow=snapshot)
            if isinstance(res, dict) and res.get("_http_status") == 409:
                return res
            if wait_settle:
                st0 = self.get_state()
                target_t = float(st0.get("sim_time_s", 0.0)) + max(0.05, ttl_s + 0.25)
                dl = time.monotonic() + max(2.0, ttl_s + 3.0)
                while time.monotonic() < dl:
                    if float(self.get_state().get("sim_time_s", 0.0)) >= target_t:
                        break
                    time.sleep(0.02)

        else:  # "capture"
            evt_sync = threading.Event()
            with self._admit_action(snapshot):
                self._enqueue_cmd("shadow_sync", None, evt_sync)
            evt_sync.wait(timeout=1.5)

        history, seq = snapshot["history"], snapshot["seq"]
        st, rgb = snapshot["view"] if cmd_type == "arm" else self._published_arm_view()
        cup_obs = st.get("cup_observation") or {}
        record = {
            "ok": True,
            "seq": seq,
            "ts_ms": ts_ms,
            "cmd_type": cmd_type,
            "payload": copy.deepcopy(payload),
            "accepted_by_firmware": bool(accepted_by_firmware),
            "dropped_reason": dropped_reason,
            "sim_cmd_xyz": list(st.get("arm_cmd_xyz") or []),
            "sim_pose_xyz": list(st.get("arm_actual_xyz") or []),
            "sim_nut_uv": cup_obs.get("nut_uv_640"),
            "sim_cup_uv": cup_obs.get("cup_uv_640"),
            "sim_nut_cam_xyz_mm": cup_obs.get("nut_cam_xyz_mm"),
            "sim_cup_cam_xyz_mm": cup_obs.get("cup_cam_xyz_mm"),
            "cup_seal_coverage": float(cup_obs.get("cup_seal_coverage", 0.0)),
            "cup_seal_candidate": cup_obs.get("cup_seal_candidate"),
            "pump_on": bool(st.get("pump_on", False)),
            "attached_block": st.get("attached_block"),
            "near_deadzone_active": bool(st.get("near_deadzone_active", False)),
            "odom": st.get("odom"),
            "ultrasonic_m": st.get("ultrasonic_m"),
            "sim_time_s": st.get("sim_time_s"),
            "arrived": bool(arrived),
            "stalled": bool(stalled),
            "stall_reason": stall_reason,
        }
        record["frame_seq"] = st.get("frame_seq")
        if cmd_type == "arm":
            record.update(receipt_status=res["receipt_status"], firmware_decided=res["firmware_decided"],
                          frame_phase=snapshot["frame_phase"])
        with self._lock:
            if history is self._shadow_history:
                history.append(copy.deepcopy(record))
                del history[:-500]

        out_step = copy.deepcopy(record)
        if capture_frame:
            mode = str(capture_frame).strip().lower() if isinstance(capture_frame, str) else "full"
            if mode == "thumb":
                if rgb is not None:
                    pil_th = PILImage.fromarray(rgb, mode="RGB").resize((320, 240), PILImage.Resampling.BILINEAR)
                    buf = io.BytesIO()
                    pil_th.save(buf, format="JPEG", quality=82)
                    out_step["frame_thumb_jpg_b64"] = base64.b64encode(buf.getvalue()).decode("ascii")
            else:
                png_bytes = _encode_png(rgb) if rgb is not None else None
                if png_bytes:
                    out_step["frame_png_b64"] = base64.b64encode(png_bytes).decode("ascii")
        return out_step

    def get_shadow_report(self):
        """Return structured summary of all shadow steps executed in the current episode."""
        with self._lock:
            steps = copy.deepcopy(self._shadow_history)
            preset = str(self._scene_config.get("preset", "custom"))
            seed = int(self._seed)
        dropped_by_reason = {}
        accepted_cnt = 0
        dropped_cnt = 0
        pending_cnt = 0
        for s in steps:
            if not s.get("firmware_decided", True):
                pending_cnt += 1
            elif s.get("accepted_by_firmware", True):
                accepted_cnt += 1
            else:
                dropped_cnt += 1
                r = str(s.get("dropped_reason") or "unknown")
                dropped_by_reason[r] = dropped_by_reason.get(r, 0) + 1
        return {
            "ok": True,
            "preset": preset,
            "seed": seed,
            "step_count": len(steps),
            "accepted_count": accepted_cnt,
            "dropped_count": dropped_cnt,
            "pending_count": pending_cnt,
            "dropped_by_reason": dropped_by_reason,
            "last_step": steps[-1] if steps else None,
            "steps": steps,
        }

    def update_scene_config(self, partial_cfg):
        evt = threading.Event()
        res_box = {}
        self._enqueue_cmd("update_config", (copy.deepcopy(partial_cfg or {}), res_box), evt)
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_state()

    def load_preset(self, preset_name, seed=None):
        if str(preset_name) not in PRESETS:
            raise ValueError(f"unknown preset '{preset_name}'; expected one of {list(PRESETS.keys())}")
        evt = threading.Event()
        res_box = {}
        self._enqueue_cmd("load_preset", (str(preset_name), seed, res_box), evt)
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_state()

    def setup_c55_random_pick(self, params=None):
        """Generate & load a reproducible c55 multi-pitch empty-table or sweet-spot single-block pick scene."""
        evt = threading.Event()
        res_box = {}
        self._enqueue_cmd("c55_random_pick", (copy.deepcopy(params or {}), res_box), evt)
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        st = self.get_state()
        return {
            "ok": True,
            "spawn": copy.deepcopy(res_box.get("spawn_meta") or {}),
            "scene_config": st.get("scene_config", {}),
            "blocks": st.get("blocks", []),
            "targets": st.get("targets", []),
            "c55_pick_truth": st.get("c55_pick_truth", {}),
        }

    def get_c55_pick_truth(self):
        """Return read-only ground-truth verification metrics for c55 single-block pick & ultra-short alignment."""
        with self._lock:
            return copy.deepcopy(self._c55_pick_truth)

    def reset_scene(self, seed=None):
        evt = threading.Event()
        res_box = {}
        self._enqueue_cmd("reset_scene", (seed, res_box), evt)
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_state()

    def eval_reset(self, task=None, seed=None, tag=None, expose_vacuum_sensor=None, expose_tactile_stall=None):
        evt = threading.Event()
        res_box = {}
        self._enqueue_cmd(
            "eval_reset", (task, seed, tag, expose_vacuum_sensor, expose_tactile_stall, res_box), evt
        )
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_eval_status()

    def batch_add_blocks(self, spec=None):
        evt = threading.Event()
        res_box = {}
        self._enqueue_cmd("batch_blocks", (copy.deepcopy(spec or {}), res_box), evt)
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_state()

    def randomize_blocks(self, spec=None):
        evt = threading.Event()
        res_box = {}
        self._enqueue_cmd("randomize_blocks", (copy.deepcopy(spec or {}), res_box), evt)
        evt.wait(timeout=8.0)
        if "error" in res_box:
            raise ValueError(res_box["error"])
        return self.get_state()

    def set_camera_orbit(self, orbit_cfg):
        evt = threading.Event()
        self._enqueue_cmd("camera_orbit", copy.deepcopy(orbit_cfg or {}), evt)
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
            self._start_episode_recording_from_ctx(ctx)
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

        substeps_per_frame = 12  # 12 * 0.004s = 0.048s (~20.8 Hz nominal render, 250 Hz physics)
        max_substeps = 60        # cap catch-up to 60 * 0.004s = 0.24s per frame to prevent spiral-of-death
        phys_accum = 0.0
        last_physics_t = time.monotonic()
        last_render_t = last_physics_t
        last_tp_render_t = last_physics_t
        fps_ema = 20.0

        try:
            while not self._stop_evt.is_set():
                t0 = time.monotonic()
                force_render, post_render_evts, orbit_evts, has_orbit_update, orbit_interactive = self._drain_commands(ctx)
                if ctx.pop("_reset_phys_clock", False):
                    phys_accum = 0.0
                    last_physics_t = time.monotonic()

                # Ultra-fast 3rd-person orbit path: bypasses fp/fp_hd/realism/state snapshot (~15 ms full 1280x960 MSAA)
                if has_orbit_update and not force_render:
                    self._render_tp_only(ctx, interactive=orbit_interactive)
                    last_tp_render_t = time.monotonic()
                    for evt in orbit_evts:
                        evt.set()
                    orbit_evts = []
                elif orbit_evts:
                    post_render_evts.extend(orbit_evts)
                    orbit_evts = []

                dt_step = float(ctx["model"].opt.timestep)
                target_period = substeps_per_frame * dt_step
                max_catchup_s = max_substeps * dt_step
                now = time.monotonic()
                dt_wall_phys = max(0.0, now - last_physics_t)
                last_physics_t = now
                phys_accum = min(phys_accum + min(dt_wall_phys, max_catchup_s), max_catchup_s)

                did_physics = False
                if force_render or phys_accum >= target_period - 0.002:
                    if force_render:
                        n_sub = min(max_substeps, max(substeps_per_frame, int(phys_accum // dt_step)))
                    else:
                        n_sub = min(max_substeps, max(1, int(phys_accum // dt_step)))
                    phys_accum = max(0.0, phys_accum - n_sub * dt_step)
                    if n_sub >= max_substeps and phys_accum > dt_step:
                        phys_accum = dt_step
                    did_physics = True
                    for _ in range(n_sub):
                        if self._step_physics(ctx, dt_step):
                            force_render = True

                now = time.monotonic()
                # Auto-restore max-quality 4:4:4 JPEG once interactive drag/wheel has settled >= 0.18s
                if (
                    self._tp_needs_hq_restore
                    and not has_orbit_update
                    and (now - self._last_orbit_interactive_t) >= 0.18
                ):
                    self._render_tp_only(ctx, interactive=False)
                    last_tp_render_t = time.monotonic()

                now = time.monotonic()
                dt_wall = max(1e-4, now - last_render_t)
                if force_render or (did_physics and dt_wall >= 0.046):
                    inst_fps = 1.0 / dt_wall
                    fps_ema = 0.8 * fps_ema + 0.2 * min(60.0, inst_fps)
                    last_render_t = now
                    in_interactive_orbit = (now - self._last_orbit_interactive_t) < 0.20
                    scene_active = bool(
                        force_render
                        or ctx.get("vel_active", False)
                        or np.linalg.norm(ctx["arm_goal_m"] - ctx["arm_curr_m"]) > 1e-4
                        or (ctx["data"].qvel.size > 0 and float(np.max(np.abs(ctx["data"].qvel))) > 5e-3)
                    )
                    skip_fp_hd = bool(in_interactive_orbit and not scene_active)
                    skip_tp = bool(
                        in_interactive_orbit
                        and not scene_active
                        and (now - last_tp_render_t) < 0.025
                    )
                    self._render_and_publish(
                        ctx,
                        fps=fps_ema,
                        force_perceive=force_render,
                        skip_fp_hd=skip_fp_hd,
                        skip_tp=skip_tp,
                    )
                    if not skip_tp:
                        last_tp_render_t = time.monotonic()
                    if ctx.pop("_pending_start_recording", False):
                        self._start_episode_recording_from_ctx(ctx)
                    if ctx.pop("_pending_flush_final_eval", False):
                        with self._lock:
                            fev = copy.deepcopy(self._eval_status)
                            fcfg = copy.deepcopy(self._scene_config)
                        self._recorder.update_final_eval(fev, config_snapshot=fcfg)
                    for evt in post_render_evts:
                        evt.set()
                    for evt, res_box, status_info in ctx.pop("arm_ready_evts", []):
                        if res_box.pop("shadow_sync", False):
                            ctx.setdefault("shadow_publish", []).append((evt, res_box, status_info))
                        else:
                            phase = "after_drop" if status_info.get("receipt_status") == "rejected" else "settled"
                            self._finish_arm(evt, res_box, status_info, phase)
                elif post_render_evts:
                    for evt in post_render_evts:
                        evt.set()

                now = time.monotonic()
                next_phys_s = max(0.0, target_period - phys_accum) - max(0.0, now - last_physics_t)
                sleep_s = min(next_phys_s, 0.02)
                if self._tp_needs_hq_restore:
                    hq_rem = 0.185 - (now - self._last_orbit_interactive_t)
                    if hq_rem > 0.0:
                        sleep_s = min(sleep_s, hq_rem)
                if sleep_s > 0.001:
                    self._wake_evt.clear()
                    if not self._stop_evt.is_set() and self._cmd_queue.empty():
                        self._wake_evt.wait(sleep_s)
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

    def _start_episode_recording_from_ctx(self, ctx):
        if not self._recorder.enabled:
            return
        init_png = self.get_frame_png()
        with self._lock:
            ev = copy.deepcopy(self._eval_status)
            cfg_snap = copy.deepcopy(self._scene_config)
            seed = int(self._seed)
            tag = self._tag
        task = str(cfg_snap.get("task") or cfg_snap.get("preset") or "custom")
        ep_dir = self._recorder.start_episode(
            task=task,
            seed=seed,
            tag=tag,
            init_png=init_png,
            eval_status=ev,
            config_snapshot=cfg_snap,
        )
        with self._lock:
            if isinstance(self._eval_status, dict):
                self._eval_status["episode_dir"] = ep_dir
            if isinstance(self._state, dict):
                self._state["episode_dir"] = ep_dir

    def _init_eval_tracker(self, cfg):
        preset = str(cfg.get("task") or cfg.get("preset") or "custom")
        blocks = cfg.get("blocks") or []
        targets = cfg.get("targets") or []
        target_block = "red_block" if any(b["name"] == "red_block" for b in blocks) else (
            blocks[0]["name"] if blocks else None
        )
        base_block = "yellow_block" if any(b["name"] == "yellow_block" for b in blocks) else None
        target_zone = targets[0]["name"] if targets else None
        block_track = {}
        for b in blocks:
            block_track[b["name"]] = {
                "ever_lifted_35mm": False,
                "was_attached_high": False,
                "release_settle_t": 0.0,
            }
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
            "l6_red_placed": False,
            "l6_yellow_placed": False,
            "l6_red_settle_s": 0.0,
            "l6_yellow_settle_s": 0.0,
            "success": False,
            "terminated": False,
            "failed_reason": None,
            "strict_score": 0,
            "spl_score": 0.0,
            "stage_score": 0,
            "reason": "in_progress",
            "oob_blocks": set(),
            "in_collision_prev": False,
            "chassis_block_hits": 0,
            "chassis_hit_active_prev": set(),
            "chassis_hit_anchors": {},
            "budget_exhausted_idle_s": 0.0,
            "block_track": block_track,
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
        model = mujoco.MjModel.from_xml_string(xml, assets=load_mesh_assets())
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
            if self._hd_lens and not self._headless:
                model.vis.global_.offwidth = HD_RAW_WIDTH
                model.vis.global_.offheight = HD_RAW_HEIGHT
            renderer.bind_model(model, ids["cam_id"])

        opt_fp = mujoco.MjvOption()
        opt_fp.geomgroup[3] = 0
        opt_tp = mujoco.MjvOption()
        opt_tp.geomgroup[:] = 1

        blocks = []
        block_gids = set()
        block_gid_to_name = {}
        for idx, b in enumerate(cfg["blocks"]):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"block_{idx}")
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_block_{idx}")
            eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, f"suction_weld_{idx}")
            jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j_block_{idx}")
            dof_adr = int(model.jnt_dofadr[jnt_id]) if jnt_id >= 0 else -1
            if geom_id >= 0:
                block_gids.add(int(geom_id))
                block_gid_to_name[int(geom_id)] = b["name"]
            L_mm, W_mm, H_mm = b["size_mm"]
            p_init = data.xpos[body_id]
            blocks.append({
                "idx": idx,
                "name": b["name"],
                "color": b["color"],
                "size_mm": list(b["size_mm"]),
                "size_m": (L_mm / 1000.0, W_mm / 1000.0, H_mm / 1000.0),
                "init_pos_m": [float(p_init[0]), float(p_init[1])],
                "body_id": body_id,
                "geom_id": int(geom_id),
                "eq_id": eq_id,
                "dof_adr": dof_adr,
            })

        targets = []
        for idx, t in enumerate(cfg.get("targets") or []):
            L_mm, W_mm, H_mm = t["size_mm"]
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"target_{idx}")
            jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j_target_{idx}")
            p_init = data.xpos[body_id] if body_id >= 0 else [t["pos_m"][0], t["pos_m"][1], 0.0]
            targets.append({
                "idx": idx,
                "name": t["name"],
                "kind": t["kind"],
                "movable": bool(t.get("movable", t["kind"] == "bowl")),
                "mass": float(t.get("mass", 0.32)),
                "pos_m": [float(p_init[0]), float(p_init[1])],
                "init_pos_m": [float(p_init[0]), float(p_init[1])],
                "size_mm": list(t["size_mm"]),
                "size_m": (L_mm / 1000.0, W_mm / 1000.0, H_mm / 1000.0),
                "wall_m": float(t.get("wall_mm", 6.0)) / 1000.0,
                "yaw_deg": float(t.get("yaw_deg", 0.0)),
                "init_yaw_deg": float(t.get("yaw_deg", 0.0)),
                "color": t["color"],
                "body_id": int(body_id),
                "jnt_id": int(jnt_id),
                "disp_mm": 0.0,
                "tilt_deg": 0.0,
            })

        # Episode-fixed deterministic camera realism & chassis turn-asymmetry sign
        noise_cfg = cfg.get("noise") or {}
        color_shift = float(noise_cfg.get("cam_color_shift", 0.0))
        if color_shift > 0.0:
            bright = float(self._rng.uniform(-0.7 * color_shift, 0.7 * color_shift))
            temp = float(self._rng.uniform(-0.6 * color_shift, 0.6 * color_shift))
            ep_rgb_gain = np.array([1.0 + bright + temp, 1.0 + bright, 1.0 + bright - temp], dtype=np.float32)
        else:
            ep_rgb_gain = None
        sensor_sigma = float(noise_cfg.get("cam_sensor_noise", 0.0))
        if sensor_sigma > 0.0:
            ep_static_grain = self._rng.normal(0.0, sensor_sigma, size=(FP_HEIGHT, FP_WIDTH, 3)).astype(np.float32)
        else:
            ep_static_grain = None
        turn_asym_sign = 1.0 if float(self._rng.random()) < 0.5 else -1.0
        warp_asym_sign = 1.0 if float(self._rng.random()) < 0.5 else -1.0
        zero_drift_mm = float(noise_cfg.get("arm_zero_drift_mm", 0.0))
        if zero_drift_mm > 0.0:
            arm_zero_drift_xy_mm = (
                float(_clamp(self._rng.normal(0.0, 0.65 * zero_drift_mm), -zero_drift_mm, zero_drift_mm)),
                float(_clamp(self._rng.normal(0.0, 0.65 * zero_drift_mm), -zero_drift_mm, zero_drift_mm)),
            )
        else:
            arm_zero_drift_xy_mm = (0.0, 0.0)

        # Optional precomputed OpenCV radial/tangential distortion remap LUT (built once per scene)
        dist_maps = None
        dist_maps_wide = None
        hd_maps = None
        map_failed = False
        cam_intr = cfg.get("camera_intrinsics")
        if (
            isinstance(cam_intr, dict)
            and bool(cam_intr.get("apply_lens_distortion", True))
            and isinstance(cam_intr.get("dist_coeffs"), (list, tuple))
            and any(abs(float(v)) > 1e-7 for v in cam_intr["dist_coeffs"])
            and all(k in cam_intr for k in ("fx", "fy", "cx", "cy"))
        ):
            try:
                import cv2  # type: ignore

                K_mat = np.array(
                    [
                        [float(cam_intr["fx"]), 0.0, float(cam_intr["cx"])],
                        [0.0, float(cam_intr["fy"]), float(cam_intr["cy"])],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
                D_vec = np.array([float(v) for v in cam_intr["dist_coeffs"][:5]], dtype=np.float64)
                gx, gy = np.meshgrid(
                    np.arange(FP_WIDTH, dtype=np.float32),
                    np.arange(FP_HEIGHT, dtype=np.float32),
                )
                pts = np.stack([gx.ravel(), gy.ravel()], axis=1).reshape(-1, 1, 2).astype(np.float64)
                undist = cv2.undistortPoints(pts, K_mat, D_vec, P=K_mat).reshape(FP_HEIGHT, FP_WIDTH, 2)
                dist_maps = (undist[:, :, 0].astype(np.float32), undist[:, :, 1].astype(np.float32))
                if ids.get("cam_wide_id", -1) >= 0:
                    dist_maps_wide = (
                        (undist[:, :, 0] + float(DISTORT_OVERSCAN_X)).astype(np.float32),
                        (undist[:, :, 1] + float(DISTORT_OVERSCAN_Y)).astype(np.float32),
                    )
            except Exception:
                map_failed = True
                dist_maps = None
                dist_maps_wide = None

        mjv_cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, mjv_cam)
        mjv_cam.type = mujoco.mjtCamera.mjCAMERA_FREE

        car_cfg = cfg["car"]
        arm_scale = car_cfg.get("arm_scale") if isinstance(car_cfg.get("arm_scale"), dict) else None
        if reset_pose or prev_arm_m is None:
            arm_init_cmd = [float(v) for v in car_cfg["arm_xyz"]]
            z_drift_deg = float((cfg.get("noise") or {}).get("arm_z_drift_deg", 0.0))
            arm_init_m = np.array(
                apply_z_drift_to_local_m(
                    arm_cmd_to_local_m(arm_init_cmd, arm_scale=arm_scale),
                    drift_deg=z_drift_deg,
                ),
                dtype=np.float64,
            )
        else:
            arm_init_m = np.array(prev_arm_m, dtype=np.float64)
            arm_init_cmd = local_m_to_arm_cmd(arm_init_m, arm_scale=arm_scale)

        if reset_episode:
            with self._lock:
                self._ep_observe_count = 0
                self._ep_action_count = 0
                self._ep_wall_start_t = None
                self._ep_wall_end_t = None
                self._ep_terminated = False
                self._ep_failed_reason = None
                self._ep_success = False
                self._shadow_history = []
                self._shadow_seq = 0

        er = cfg.get("eval_rules") or DEFAULT_EVAL_RULES
        self._expose_vacuum_sensor = bool(er.get("expose_vacuum_sensor", self._expose_vacuum_sensor))
        self._expose_tactile_stall = bool(er.get("expose_tactile_stall", self._expose_tactile_stall))

        if self._hd_lens and not self._headless and dist_maps_wide is not None:
            # The HD viewport uses the same FOV. Scale focal lengths, principal point and margins.
            sx, sy = HD_SCALE_X, HD_SCALE_Y
            hd_k = np.diag([sx, sy, 1.0]) @ K_mat
            hy, hx = np.indices((FP_HD_HEIGHT, FP_HD_WIDTH), dtype=np.float64)
            points = np.stack((hx, hy), axis=-1).reshape(-1, 1, 2)
            rays = cv2.undistortPoints(points, hd_k, D_vec, P=hd_k).reshape(hy.shape + (2,))
            hd_maps = ((rays[..., 0] + sx * DISTORT_OVERSCAN_X).astype(np.float32),
                       (rays[..., 1] + sy * DISTORT_OVERSCAN_Y).astype(np.float32))

        self._supersede_arm(ctx)
        ctx.clear()
        ctx.update({
            "hd_maps": hd_maps, "map_failed": map_failed,
            "_renderer": renderer,
            "_rebuild_count": prev_rebuild_n,
            "_reset_phys_clock": True,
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
            "nut_site_id": ids["nut_site_id"],
            "cam_id": ids["cam_id"],
            "cam_wide_id": ids["cam_wide_id"],
            "blocks": blocks,
            "block_gids": block_gids,
            "block_gid_to_name": block_gid_to_name,
            "targets": targets,
            "ep_rgb_gain": ep_rgb_gain,
            "ep_static_grain": ep_static_grain,
            "dist_maps": dist_maps,
            "dist_maps_wide": dist_maps_wide,
            "turn_asym_sign": turn_asym_sign,
            "warp_asym_sign": warp_asym_sign,
            "arm_zero_drift_xy_mm": arm_zero_drift_xy_mm,
            "arm_move_seq": 0,
            "arm_press_descending": False,
            "overpress_kicked_keys": set(),
            "edge_grazed_keys": set(),
            "post_pump_drop_armed": False,
            "last_fw_accepted": True,
            "last_fw_dropped_reason": None,
            "near_deadzone_active": False,
            "car_target": np.array(data.qpos[ids["car_qpos"]], dtype=np.float64),
            "arm_cmd_xyz": [float(v) for v in arm_init_cmd],
            "arm_eff_cmd_xyz": [float(v) for v in arm_init_cmd],
            "arm_y_eff_mm": float(arm_init_m[1]) * 1000.0,
            "arm_z_eff_mm": float(arm_init_m[2]) * 1000.0,
            "arm_curr_m": arm_init_m.copy(),
            "arm_goal_m": arm_init_m.copy(),
            "arm_waiters": [],
            "arm_slew_done_sim_t": float(data.time),
            "arm_stalled": False,
            "arm_stall_reason": None,
            "arm_hard_stalled": False,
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

    def _install_scene(self, ctx, cfg, *, preset=False, spawn=None):
        """Keep generation metadata attached only to the layout it describes."""
        cfg["seed"] = self._seed
        self._base_is_preset = preset
        self._base_spawn_meta = copy.deepcopy(spawn)
        self._base_scene_config = copy.deepcopy(cfg)
        self._scene_config = copy.deepcopy(cfg)
        self._c55_spawn_meta = copy.deepcopy(spawn)
        self._init_context(ctx, cfg, reset_pose=True, reset_episode=True)

    def _drain_commands(self, ctx):
        # Keep the original post-settle shadow publication. Reserve it before
        # draining later mutations so its frame still belongs to this move.
        if ctx.get("shadow_publish"):
            ctx["arm_ready_evts"] = ctx.pop("shadow_publish")
            return True, [], [], False, False
        force_render = False
        post_render_evts = []
        orbit_evts = []
        has_orbit_update = False
        orbit_interactive = False
        while True:
            try:
                kind, payload, evt = self._cmd_queue.get_nowait()
            except queue.Empty:
                break

            try:
                if kind == "sync_veto":
                    reason = str(payload)
                    ev = ctx["eval"]
                    if not ev["terminated"] and not ev["success"]:
                        ev["terminated"] = True
                        ev["failed_reason"] = reason
                        ev["reason"] = reason
                        ev["strict_score"] = 0
                        ev["spl_score"] = 0.0
                    ctx["vel_active"] = False
                    self._cmd_vx = 0.0
                    self._cmd_wz = 0.0
                    ctx["car_target"][:] = ctx["data"].qpos[ctx["ids"]["car_qpos"]]
                    ctx["_pending_flush_final_eval"] = True
                    force_render = True

                elif kind == "cmd_vel":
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
                        ctx["vel_settle_end_sim_t"] = ctx["cmd_vel_end_sim_t"] + 0.45
                    else:
                        ctx["cmd_vel_end_sim_t"] = sim_now
                        ctx["vel_settle_end_sim_t"] = sim_now
                        ctx["car_target"][:] = ctx["data"].qpos[ctx["ids"]["car_qpos"]]
                    if evt is not None:
                        force_render = True
                        post_render_evts.append(evt)

                elif kind == "arm_pos":
                    tx, ty, tz, res_box = payload
                    ctx["action_count"] += 1
                    fw_ok, drop_reason = self._check_firmware_arm_gate(ctx, tx, ty, tz)
                    ctx["last_fw_accepted"] = bool(fw_ok)
                    ctx["last_fw_dropped_reason"] = drop_reason
                    if not fw_ok:
                        # STM32 silently drops out-of-envelope / post-pump command: arm stays in place
                        res_box.update(dropped_reason=drop_reason, accepted_by_firmware=False)
                        force_render = True
                        if evt is not None:
                            # Publish this rejection before consuming any later command.
                            status = dict(arrived=False, stalled=False, stall_reason=None,
                                          receipt_status="rejected")
                            ctx.setdefault("arm_ready_evts", []).append((evt, res_box, status))
                            break
                    else:
                        self._supersede_arm(ctx)
                        res_box["accepted_by_firmware"] = True
                        res_box["dropped_reason"] = None
                        arm_scale = (ctx["cfg"].get("car") or {}).get("arm_scale")
                        noisy_xyz = self._apply_arm_noise_and_deadband(ctx, [tx, ty, tz])
                        ctx["arm_cmd_xyz"] = [round(tx, 2), round(ty, 2), round(tz, 2)]
                        z_drift_deg = float((ctx["cfg"].get("noise") or {}).get("arm_z_drift_deg", 0.0))
                        prev_arm_z = float(ctx["arm_curr_m"][2])
                        new_goal_m = apply_z_drift_to_local_m(
                            arm_cmd_to_local_m(noisy_xyz, arm_scale=arm_scale),
                            drift_deg=z_drift_deg,
                        )
                        new_goal_m = self._apply_arm_nonlinear_warp(ctx, noisy_xyz, new_goal_m)
                        new_goal_m = self._apply_near_deadzone_kink(ctx, tx, tz, new_goal_m)
                        ctx["arm_move_seq"] = int(ctx.get("arm_move_seq", 0)) + 1
                        ctx["arm_press_descending"] = bool(float(new_goal_m[2]) < prev_arm_z - 1e-4)
                        ctx["overpress_kicked_keys"] = set()
                        ctx["edge_grazed_keys"] = set()
                        ctx["arm_goal_m"][:] = new_goal_m
                        ctx["arm_slew_done_sim_t"] = None
                        if evt is not None:
                            ctx["arm_waiters"].append((evt, res_box, float(ctx["data"].time)))

                elif kind == "pump":
                    on = bool(payload)
                    ctx["action_count"] += 1
                    ctx["pump_on"] = on
                    fw_cfg = ctx["cfg"].get("firmware") or {}
                    if bool(fw_cfg.get("enabled", False)) and bool(fw_cfg.get("post_pump_drop_first_move", False)):
                        ctx["post_pump_drop_armed"] = True
                    if not on:
                        self._detach_suction(ctx)
                    else:
                        self._try_attach_suction(ctx)
                    force_render = True
                    if evt is not None:
                        post_render_evts.append(evt)

                elif kind == "shadow_sync":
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
                        self._install_scene(ctx, new_cfg, preset=True)
                        force_render = True
                    except Exception as exc:
                        res_box["error"] = str(exc)
                    if evt is not None:
                        post_render_evts.append(evt)

                elif kind == "c55_random_pick":
                    params, res_box = payload
                    try:
                        new_cfg, spawn_meta = build_c55_random_pick_config(params)
                        self._seed = int(new_cfg.get("seed", self._seed))
                        self._rng = np.random.default_rng(self._seed)
                        self._install_scene(ctx, new_cfg, spawn=spawn_meta)
                        res_box["spawn_meta"] = spawn_meta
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
                            if self._base_is_preset and base_preset in PRESETS:
                                refreshed = get_preset(base_preset, seed=self._seed)
                                # Preserve explicit camera_pitch_deg override on base config if customized
                                if "camera_pitch_deg" in self._base_scene_config:
                                    refreshed["camera_pitch_deg"] = self._base_scene_config["camera_pitch_deg"]
                                self._base_scene_config = copy.deepcopy(refreshed)
                        self._rng = np.random.default_rng(self._seed)
                        self._base_scene_config["seed"] = self._seed
                        self._c55_spawn_meta = copy.deepcopy(self._base_spawn_meta)
                        self._scene_config = copy.deepcopy(self._base_scene_config)
                        self._init_context(ctx, self._base_scene_config, reset_pose=True, reset_episode=True)
                        force_render = True
                    except Exception as exc:
                        res_box["error"] = str(exc)
                    if evt is not None:
                        post_render_evts.append(evt)

                elif kind == "import_config":
                    cfg_or_path, base_dir, res_box = payload
                    try:
                        if isinstance(cfg_or_path, (str, Path)):
                            new_cfg = load_config_file(cfg_or_path, base_dir=base_dir or Path(__file__).resolve().parent)
                        elif isinstance(cfg_or_path, dict):
                            if "path" in cfg_or_path and not isinstance(cfg_or_path.get("config"), dict):
                                new_cfg = load_config_file(
                                    cfg_or_path["path"], base_dir=base_dir or Path(__file__).resolve().parent
                                )
                            else:
                                raw_obj = cfg_or_path.get("config") if isinstance(cfg_or_path.get("config"), dict) else cfg_or_path
                                new_cfg = normalize_scene_config(raw_obj, base=None)
                        else:
                            raise ValueError("import_config requires a JSON object or file path")
                        self._seed = int(new_cfg.get("seed", self._seed))
                        self._tag = str(new_cfg.get("tag", "")).strip()
                        new_cfg["seed"] = self._seed
                        new_cfg["tag"] = self._tag
                        er = new_cfg.setdefault("eval_rules", copy.deepcopy(DEFAULT_EVAL_RULES))
                        self._expose_vacuum_sensor = bool(er.get("expose_vacuum_sensor", False))
                        self._expose_tactile_stall = bool(er.get("expose_tactile_stall", False))
                        self._rng = np.random.default_rng(self._seed)
                        self._install_scene(ctx, new_cfg)
                        ctx["_pending_start_recording"] = True
                        force_render = True
                    except Exception as exc:
                        res_box["error"] = str(exc)
                    if evt is not None:
                        post_render_evts.append(evt)

                elif kind == "eval_reset":
                    task, seed, tag, expose_vac, expose_tactile, res_box = payload
                    try:
                        if seed is not None:
                            self._seed = int(seed)
                        if tag is not None:
                            self._tag = str(tag).strip()[:64]
                        self._rng = np.random.default_rng(self._seed)
                        target_preset = str(task).strip() if task else str(self._base_scene_config.get("task") or self._base_scene_config.get("preset") or "bench_l1_arm_pick")
                        if target_preset in PRESETS:
                            new_cfg = get_preset(target_preset, seed=self._seed)
                        elif target_preset == str(self._base_scene_config.get("task") or self._base_scene_config.get("preset")):
                            new_cfg = copy.deepcopy(self._base_scene_config)
                        else:
                            raise ValueError(f"unknown task/preset '{target_preset}'; expected one of {list(PRESETS.keys())}")
                        new_cfg["seed"] = int(self._seed)
                        new_cfg["tag"] = self._tag
                        er = new_cfg.setdefault("eval_rules", copy.deepcopy(DEFAULT_EVAL_RULES))
                        if expose_vac is not None:
                            er["expose_vacuum_sensor"] = bool(expose_vac)
                        if expose_tactile is not None:
                            er["expose_tactile_stall"] = bool(expose_tactile)
                        self._expose_vacuum_sensor = bool(er.get("expose_vacuum_sensor", False))
                        self._expose_tactile_stall = bool(er.get("expose_tactile_stall", False))
                        self._install_scene(ctx, new_cfg, preset=target_preset in PRESETS)
                        ctx["_pending_start_recording"] = True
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
                    has_orbit_update = True
                    if isinstance(payload, dict) and "interactive" in payload:
                        orbit_interactive = bool(payload["interactive"])
                    else:
                        orbit_interactive = False
                    if evt is not None:
                        orbit_evts.append(evt)
            except Exception:
                if evt is not None:
                    evt.set()
        return force_render, post_render_evts, orbit_evts, has_orbit_update, orbit_interactive

    def _check_firmware_arm_gate(self, ctx, tx, ty, tz):
        """Simulate real STM32 firmware silent-drop rules when `cfg.firmware.enabled` is True."""
        fw = ctx["cfg"].get("firmware") or {}
        if not bool(fw.get("enabled", False)):
            return True, None
        # 1. Optional post-pump UART 1st-move drop bug (validates downstream 0.3s double-send fix)
        if bool(fw.get("post_pump_drop_first_move", False)) and bool(ctx.get("post_pump_drop_armed", False)):
            ctx["post_pump_drop_armed"] = False
            return False, "post_pump_uart_drop"
        # 2. Hard Z floor limit (e.g. c55 Z < -20.0 silently ignored by STM32)
        z_floor = fw.get("z_floor_stop_cmd")
        if z_floor is not None and float(tz) < float(z_floor) - 1e-6:
            return False, "z_floor_stop"
        # 3. Radial XY IK hard limits (general and low-Z tight envelope)
        r_xy = math.hypot(float(tx), float(ty))
        r_hard = fw.get("max_radial_xy_hard")
        if r_hard is not None and r_xy > float(r_hard) + 1e-6:
            return False, "radial_ik_limit"
        r_low = fw.get("low_z_radial_xy_hard")
        z_thr = float(fw.get("low_z_radial_z_thresh", 10.0))
        if r_low is not None and float(tz) <= z_thr and r_xy > float(r_low) + 1e-6:
            return False, "radial_ik_limit_low_z"
        return True, None

    def _apply_arm_nonlinear_warp(self, ctx, cmd_xyz, pos_local_m):
        """Apply optional real-car polar waist nonlinearity, gravity sag, and low-Z forward/compression warp (mm)."""
        noise_cfg = ctx["cfg"].get("noise") or {}
        warp_mm = float(noise_cfg.get("arm_polar_warp_mm", 0.0))
        sag_mm = float(noise_cfg.get("arm_gravity_sag_mm", 0.0))
        low_z_fwd_mm = float(noise_cfg.get("arm_low_z_forward_mm", 0.0))
        low_z_comp_mm = float(noise_cfg.get("arm_low_z_compress_mm", 0.0))
        if (
            abs(warp_mm) <= 1e-6
            and abs(sag_mm) <= 1e-6
            and abs(low_z_fwd_mm) <= 1e-6
            and abs(low_z_comp_mm) <= 1e-6
        ):
            return pos_local_m
        x_cmd, y_cmd, z_cmd = (float(v) for v in cmd_xyz[:3])
        x_m, y_m, z_m = (float(v) for v in pos_local_m[:3])
        dx_mm = 0.0
        dy_mm = 0.0
        dz_mm = 0.0
        if abs(warp_mm) > 1e-6:
            yn = _clamp(y_cmd / 50.0, -1.8, 1.8)
            xn = _clamp((x_cmd - 250.0) / 50.0, -1.5, 1.5)
            asym = float(ctx.get("warp_asym_sign", 1.0))
            yn2 = yn * yn
            # Zero at sweet spot (x=250) and balanced across x=230..280/295 => zero net sx/sy_ratio bias
            x_bow = (xn - 0.20) ** 2 - 0.04
            # Real polar waist-turntable & 4-bar nonlinearity (strictly monotonic in Y everywhere up to |Y|=85):
            # - Pure polar inward arc (-Y^2) + zero-slope X bow (no linear sx/sy_ratio bias)
            # - Bounded saturating polar inward Y compression (-Y^3/(1+0.35*Y^2)) + even L/R asymmetry (zero global sy_ratio inflation)
            # - Lateral waist droop (-Y^2) + zero-slope 4-bar X-Z bow (no pitch/sz_ratio corruption)
            dx_mm += -0.86 * warp_mm * yn2 + 0.50 * warp_mm * x_bow
            dy_mm += warp_mm * (
                -0.28 * yn * yn2 / (1.0 + 0.35 * yn2)
                + 0.38 * asym * yn2 * (0.75 + 0.25 * xn)
                + 0.18 * asym * x_bow
            )
            dz_mm += -0.28 * warp_mm * yn2 + 0.50 * warp_mm * x_bow
        if abs(sag_mm) > 1e-6:
            u_ext = max(0.0, (x_cmd - 220.0) / 100.0)
            z_fac = 1.0 + 0.15 * _clamp((30.0 - z_cmd) / 50.0, -0.3, 1.0)
            sag_cur = sag_mm * (u_ext ** 1.6) * z_fac
            dz_mm += -sag_cur
            dx_mm += -0.06 * sag_cur
        if (abs(low_z_fwd_mm) > 1e-6 or abs(low_z_comp_mm) > 1e-6) and z_cmd < 4.5:
            # Low-Z (Z < 4.5) 4-bar stroke compression & forward extension creep (stronger on right -Y side,
            # strictly inactive on --high-pitch calibration z_lo=5 while Z=-18..-20 reproduces real trial20
            # -15..-28px upward/forward extrapolation bias without harsh Z=-16->-20 kickback)
            z_low = _clamp((4.5 - z_cmd) / 24.5, 0.0, 1.2)
            z_pow = z_low ** 1.05
            y_right_bias = _clamp(-y_cmd / 55.0, -1.0, 1.2)
            fwd_lat_scale = 1.0 + 0.50 * max(0.0, y_right_bias) - 0.15 * max(0.0, -y_right_bias)
            comp_lat_scale = 0.90 + 0.50 * max(0.0, y_right_bias)
            if abs(low_z_fwd_mm) > 1e-6:
                dx_mm += low_z_fwd_mm * z_pow * fwd_lat_scale
            if abs(low_z_comp_mm) > 1e-6:
                dz_mm += low_z_comp_mm * z_pow * comp_lat_scale
        return (
            max(0.05, x_m + dx_mm / 1000.0),
            y_m + dy_mm / 1000.0,
            max(0.0, z_m + dz_mm / 1000.0),
        )

    def _apply_near_deadzone_kink(self, ctx, tx, tz, pos_local_m):
        """Apply c55 4-bar near-elbow-fold low-Z sag/inward-retract bias when X < x_lim(Z)."""
        fw = ctx["cfg"].get("firmware") or {}
        if not bool(fw.get("enabled", False)):
            ctx["near_deadzone_active"] = False
            return pos_local_m
        x_lim = eval_near_deadzone_x_limit(fw, tz)
        z_lim = float(fw.get("near_deadzone_z", 22.0))
        if x_lim is None or float(tx) >= float(x_lim) or float(tz) > z_lim:
            ctx["near_deadzone_active"] = False
            return pos_local_m
        # Smooth severity factor in (0, 1] deepening as arm moves closer to chassis & lower in Z
        fx = _clamp((float(x_lim) - float(tx)) / 30.0, 0.25, 1.0)
        fz = _clamp((z_lim - float(tz)) / max(1.0, z_lim + 20.0), 0.25, 1.0)
        sev = 0.5 * fx + 0.5 * fz
        dx_m = (float(fw.get("near_deadzone_dx_mm", 0.0)) / 1000.0) * sev
        dz_m = (float(fw.get("near_deadzone_dz_mm", 0.0)) / 1000.0) * sev
        ctx["near_deadzone_active"] = True
        x_m, y_m, z_m = (float(v) for v in pos_local_m[:3])
        return (max(0.05, x_m + dx_m), y_m, max(0.0, z_m + dz_m))

    def _apply_arm_noise_and_deadband(self, ctx, cmd_xyz):
        noise_cfg = ctx["cfg"].get("noise") or {}
        car_cfg = ctx["cfg"].get("car") or {}
        arm_scale = car_cfg.get("arm_scale") if isinstance(car_cfg.get("arm_scale"), dict) else None
        _, _, sx_m, sy_m, sz_m, z_ref, _, _ = resolve_arm_scale(arm_scale)
        sx_mm = sx_m * 1000.0
        sy_mm = sy_m * 1000.0
        sz_mm = sz_m * 1000.0

        deadband_mm = float(noise_cfg.get("arm_deadband_mm", 0.0))
        y_backlash_mm = float(noise_cfg.get("arm_y_backlash_mm", 0.0))
        backlash_mm = float(noise_cfg.get("arm_z_backlash_mm", 0.0))
        noise_mm = float(noise_cfg.get("arm_noise_mm", 0.0))

        prev_eff = ctx.get("arm_eff_cmd_xyz") or ctx["arm_cmd_xyz"]
        eff = [float(cmd_xyz[0]), float(cmd_xyz[1]), float(cmd_xyz[2])]

        # 0. Waist-turret Y-axis directional backlash (gear hysteresis on Y reversals)
        if y_backlash_mm > 0.0:
            y_cmd_mm = eff[1] * sy_mm
            y_eff_mm = float(ctx.get("arm_y_eff_mm", y_cmd_mm))
            half_ylash = 0.5 * y_backlash_mm
            if y_cmd_mm > y_eff_mm + half_ylash:
                y_eff_mm = y_cmd_mm - half_ylash
            elif y_cmd_mm < y_eff_mm - half_ylash:
                y_eff_mm = y_cmd_mm + half_ylash
            ctx["arm_y_eff_mm"] = y_eff_mm
            eff[1] = y_eff_mm / max(1e-9, sy_mm)
        else:
            ctx["arm_y_eff_mm"] = eff[1] * sy_mm

        # 1. Mechanical Z-axis directional backlash (gear play operator)
        if backlash_mm > 0.0:
            z_cmd_mm = max(0.0, (eff[2] - z_ref) * sz_mm)
            z_eff_mm = float(ctx.get("arm_z_eff_mm", z_cmd_mm))
            half_lash = 0.5 * backlash_mm
            if z_cmd_mm > z_eff_mm + half_lash:
                z_eff_mm = z_cmd_mm - half_lash
            elif z_cmd_mm < z_eff_mm - half_lash:
                z_eff_mm = z_cmd_mm + half_lash
            ctx["arm_z_eff_mm"] = z_eff_mm
            eff[2] = z_ref + z_eff_mm / max(1e-9, sz_mm)
        else:
            ctx["arm_z_eff_mm"] = max(0.0, (eff[2] - z_ref) * sz_mm)

        # 2. Per-axis servo deadband
        if deadband_mm > 0.0:
            scales = (sx_mm, sy_mm, sz_mm)
            for i in range(3):
                if abs(eff[i] - prev_eff[i]) * scales[i] < deadband_mm:
                    eff[i] = float(prev_eff[i])
        ctx["arm_eff_cmd_xyz"] = list(eff)

        # 2b. Episode-level waist zero-point drift (small constant offset per run)
        zdrift_x, zdrift_y = ctx.get("arm_zero_drift_xy_mm") or (0.0, 0.0)
        if abs(zdrift_x) > 1e-6 or abs(zdrift_y) > 1e-6:
            eff[0] += float(zdrift_x) / max(1e-9, sx_mm)
            eff[1] += float(zdrift_y) / max(1e-9, sy_mm)

        # 3. Servo placement noise (supports both legacy arm_noise_mm and explicit XY/Z jitter)
        xy_jit = float(noise_cfg.get("arm_xy_jitter_mm", 0.0))
        z_jit = float(noise_cfg.get("arm_z_jitter_mm", 0.0))
        if noise_mm > 0.0:
            eff[0] += float(self._rng.normal(0.0, noise_mm * 0.72)) / max(1e-9, sx_mm)
            eff[1] += float(self._rng.normal(0.0, noise_mm * 0.72)) / max(1e-9, sy_mm)
            eff[2] += float(self._rng.normal(0.0, noise_mm * 0.55)) / max(1e-9, sz_mm)
        if xy_jit > 0.0:
            dx_mm = _clamp(float(self._rng.normal(0.0, 0.55 * xy_jit)), -xy_jit, xy_jit)
            dy_mm = _clamp(float(self._rng.normal(0.0, 0.55 * xy_jit)), -xy_jit, xy_jit)
            eff[0] += dx_mm / max(1e-9, sx_mm)
            eff[1] += dy_mm / max(1e-9, sy_mm)
        if z_jit > 0.0:
            dz_mm = _clamp(float(self._rng.normal(0.0, 0.55 * z_jit)), -z_jit, z_jit)
            eff[2] += dz_mm / max(1e-9, sz_mm)

        x_lo = float(arm_scale.get("x_min_cmd", 100.0)) if arm_scale else 100.0
        x_hi = float(arm_scale.get("x_max_cmd", 300.0)) if arm_scale else 300.0
        y_lo = float(arm_scale.get("y_min_cmd", -40.0)) if arm_scale else -40.0
        y_hi = float(arm_scale.get("y_max_cmd", 40.0)) if arm_scale else 40.0
        z_lo = float(arm_scale.get("z_min_cmd", 0.0)) if arm_scale else 0.0
        z_hi = float(arm_scale.get("z_max_cmd", 140.0)) if arm_scale else 140.0
        eff[0] = _clamp(eff[0], x_lo, x_hi)
        eff[1] = _clamp(eff[1], y_lo, y_hi)
        eff[2] = _clamp(eff[2], z_lo, z_hi)
        return eff

    def _handle_update_config(self, ctx, partial, res_box):
        try:
            old_cfg = ctx["cfg"]
            new_cfg = normalize_scene_config(partial, base=old_cfg)
        except Exception as exc:
            res_box["error"] = str(exc)
            return False

        self._scene_config = copy.deepcopy(new_cfg)
        er = new_cfg.get("eval_rules") or DEFAULT_EVAL_RULES
        self._expose_vacuum_sensor = bool(er.get("expose_vacuum_sensor", self._expose_vacuum_sensor))
        self._expose_tactile_stall = bool(er.get("expose_tactile_stall", self._expose_tactile_stall))
        changed_keys = {
            k for k in (
                "camera_pitch_deg", "camera_yaw_deg", "camera_roll_deg",
                "camera_offset_mm", "camera_intrinsics", "firmware",
                "floor", "wall", "lighting", "car", "blocks", "targets",
                "noise", "eval_rules", "preset", "task",
            )
            if new_cfg.get(k) != old_cfg.get(k)
        }
        if "car" in changed_keys:
            # Marking the inherited gap explicit changes future defaults only.
            old_car, new_car = dict(old_cfg["car"]), dict(new_cfg["car"])
            old_car.pop("nut_to_cup_default_mm", None)
            new_car.pop("nut_to_cup_default_mm", None)
            if old_car == new_car:
                changed_keys.remove("car")
                if not changed_keys:
                    ctx["cfg"] = copy.deepcopy(new_cfg)
                    return True
        if "blocks" in changed_keys:
            self._c55_spawn_meta = None
        if not changed_keys:
            return False

        # Fast path 1: noise / eval_rules / firmware only
        if changed_keys <= {"noise", "eval_rules", "firmware"}:
            ctx["cfg"] = copy.deepcopy(new_cfg)
            if "noise" in changed_keys:
                ctx.pop("_usb_ae_ref_luma", None)
                ctx.pop("_usb_awb_ref_rgb", None)
            return True

        # Fast path 2: camera orientation (and optionally noise/eval_rules/firmware) in-place
        if changed_keys <= {"camera_pitch_deg", "camera_yaw_deg", "camera_roll_deg", "noise", "eval_rules", "firmware"}:
            ctx["cfg"] = copy.deepcopy(new_cfg)
            ctx.pop("_usb_ae_ref_luma", None)
            ctx.pop("_usb_awb_ref_rgb", None)
            model = ctx["model"]
            data = ctx["data"]
            pitch = new_cfg["camera_pitch_deg"]
            yaw_d = float(new_cfg.get("camera_yaw_deg", 0.0))
            roll_d = float(new_cfg.get("camera_roll_deg", 0.0))
            orientation = camera_quat_from_rpy(pitch, yaw_deg=yaw_d, roll_deg=roll_d)
            model.cam_quat[ctx["cam_id"]] = orientation
            # The lens remap samples the overscan camera, which shares the optical axis.
            wide_id = ctx.get("cam_wide_id", -1)
            if wide_id >= 0:
                model.cam_quat[wide_id] = orientation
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
        """Inspect active MuJoCo contacts for arm-chassis, arm-wall, car-wall, and car-block hits."""
        data = ctx["data"]
        ids = ctx["ids"]
        arm_gids = ids["arm_collider_gids"]
        chassis_gids = ids.get("chassis_gids") or {ids["chassis_gid"]}
        wall_gid = ids["wall_gid"]
        table_gid = ids["table_gid"]
        block_gids = ctx["block_gids"]
        attached_idx = ctx.get("attached_idx")
        attached_gid = (
            int(ctx["blocks"][attached_idx]["geom_id"])
            if (attached_idx is not None and 0 <= attached_idx < len(ctx["blocks"]))
            else None
        )

        arm_hit_chassis = False
        arm_hit_wall = False
        arm_hit_table = False
        arm_hit_block = False
        car_hit_wall = False
        car_hit_blocks = set()
        block_gid_to_name = ctx.get("block_gid_to_name") or {}

        for i in range(int(data.ncon)):
            con = data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in arm_gids and g2 in chassis_gids) or (g2 in arm_gids and g1 in chassis_gids):
                arm_hit_chassis = True
            if (g1 in arm_gids and g2 == wall_gid) or (g2 in arm_gids and g1 == wall_gid):
                arm_hit_wall = True
            if (g1 in arm_gids and g2 == table_gid) or (g2 in arm_gids and g1 == table_gid):
                arm_hit_table = True
            if (g1 in arm_gids and g2 in block_gids) or (g2 in arm_gids and g1 in block_gids):
                arm_hit_block = True
            if (g1 in chassis_gids and g2 == wall_gid) or (g2 in chassis_gids and g1 == wall_gid):
                car_hit_wall = True
            if (g1 in chassis_gids and g2 in block_gids) or (g2 in chassis_gids and g1 in block_gids):
                blk_g = g2 if g1 in chassis_gids else g1
                if attached_gid is None or blk_g != attached_gid:
                    bname = block_gid_to_name.get(blk_g)
                    if bname is not None:
                        car_hit_blocks.add(bname)
        return arm_hit_chassis, arm_hit_wall, arm_hit_table, arm_hit_block, car_hit_wall, car_hit_blocks

    def _target_live_pose(self, ctx, t):
        """Return live (pos_m[3], R[3,3], yaw_deg, disp_m, tilt_deg) for a static or movable target."""
        data = ctx["data"]
        bid = int(t.get("body_id", -1))
        if bid >= 0:
            p = data.xpos[bid]
            R = data.xmat[bid].reshape(3, 3)
            q = data.xquat[bid]
            yaw_deg = _quat_to_yaw_deg(q)
            disp_m = math.hypot(float(p[0]) - t["init_pos_m"][0], float(p[1]) - t["init_pos_m"][1])
            tilt_deg = math.degrees(math.acos(_clamp(float(R[2, 2]), -1.0, 1.0)))
            return (float(p[0]), float(p[1]), float(p[2])), R, yaw_deg, disp_m, tilt_deg
        px, py = t["pos_m"]
        yaw_deg = float(t.get("yaw_deg", 0.0))
        return (float(px), float(py), 0.0), np.eye(3, dtype=np.float64), yaw_deg, 0.0, 0.0

    def _point_in_target_zone(self, ctx, p_world, t, extra_margin=0.0):
        """Check whether world XY of `p_world` lies inside target `t` (using live bowl pose)."""
        (zx, zy, _), _, z_yaw_deg, _, _ = self._target_live_pose(ctx, t)
        z_yaw = math.radians(z_yaw_deg)
        cz, sz = math.cos(-z_yaw), math.sin(-z_yaw)
        dx, dy = float(p_world[0]) - zx, float(p_world[1]) - zy
        lx = cz * dx - sz * dy
        ly = sz * dx + cz * dy
        zL, zW, _ = t["size_m"]
        wall_m = t["wall_m"] if t["kind"] == "bowl" else 0.0
        half_x = max(0.01, 0.5 * zL - wall_m + extra_margin)
        half_y = max(0.01, 0.5 * zW - wall_m + extra_margin)
        return (abs(lx) <= half_x) and (abs(ly) <= half_y)

    def _trigger_veto(self, ctx, reason):
        ev = ctx["eval"]
        er = ctx["cfg"].get("eval_rules") or DEFAULT_EVAL_RULES
        if not bool(er.get("strict_veto", False)):
            return False
        if ev["terminated"] or ev["success"]:
            return False
        ev["terminated"] = True
        ev["failed_reason"] = str(reason)
        ev["success"] = False
        ev["strict_score"] = 0
        ev["spl_score"] = 0.0
        ev["reason"] = str(reason)
        ctx["vel_active"] = False
        self._cmd_vx = 0.0
        self._cmd_wz = 0.0
        ctx["car_target"][:] = ctx["data"].qpos[ctx["ids"]["car_qpos"]]
        with self._lock:
            self._lock_veto_locked(str(reason))
        ctx["_pending_flush_final_eval"] = True
        return True

    def _mark_success(self, ctx, reason):
        ev = ctx["eval"]
        if ev["terminated"] or ev["success"]:
            return
        er = ctx["cfg"].get("eval_rules") or DEFAULT_EVAL_RULES
        n_opt = max(1, int(er.get("n_opt", 20)))
        with self._lock:
            total_calls = max(1, int(self._ep_observe_count + self._ep_action_count))
            self._ep_success = True
            if self._ep_wall_start_t is not None and self._ep_wall_end_t is None:
                self._ep_wall_end_t = time.monotonic()
        spl = round(min(1.0, float(n_opt) / float(max(n_opt, total_calls))), 4)
        ev["placed_or_stacked"] = True
        ev["success"] = True
        ev["strict_score"] = 100
        ev["spl_score"] = spl
        ev["stage_score"] = 100
        ev["reason"] = str(reason)
        ctx["_pending_flush_final_eval"] = True

    def _check_budget_auto_settle(self, ctx, dt, strict_veto, er):
        """Auto-settle BUDGET_EXCEEDED after 1.5s idle grace when remaining_calls == 0 without success."""
        ev = ctx["eval"]
        if not strict_veto or ev["terminated"] or ev["success"]:
            ev["budget_exhausted_idle_s"] = 0.0
            return
        with self._lock:
            ep_total_calls = int(self._ep_observe_count + self._ep_action_count)
        max_calls = int(er.get("max_calls", 64))
        if ep_total_calls >= max_calls:
            arm_moving = bool(
                np.linalg.norm(ctx["arm_goal_m"] - ctx["arm_curr_m"]) > 1e-4
                or bool(ctx.get("arm_waiters"))
            )
            car_moving = bool(ctx.get("vel_active", False))
            if not arm_moving and not car_moving:
                ev["budget_exhausted_idle_s"] = float(ev.get("budget_exhausted_idle_s", 0.0)) + dt
                if ev["budget_exhausted_idle_s"] >= 1.5:
                    self._trigger_veto(ctx, "BUDGET_EXCEEDED")
            else:
                ev["budget_exhausted_idle_s"] = 0.0
        else:
            ev["budget_exhausted_idle_s"] = 0.0

    def _update_eval_metrics(self, ctx, dt, abnormal_collision, car_hit_blocks=None):
        """Continuously update L1-L6 milestones, movable container state, and strict veto enforcement."""
        data = ctx["data"]
        ev = ctx["eval"]
        er = ctx["cfg"].get("eval_rules") or DEFAULT_EVAL_RULES
        strict_veto = bool(er.get("strict_veto", False))

        # Scheme 1A: track chassis-block grazes; veto only on knock-over (tilt > 25 deg) or hard push (> 80 mm)
        hit_set = set(car_hit_blocks or ())
        prev_hits = ev.setdefault("chassis_hit_active_prev", set())
        anchors = ev.setdefault("chassis_hit_anchors", {})
        new_hits = hit_set - prev_hits
        if new_hits:
            ev["chassis_block_hits"] = int(ev.get("chassis_block_hits", 0)) + len(new_hits)
            for bname in new_hits:
                if bname not in anchors:
                    for b in ctx["blocks"]:
                        if b["name"] == bname:
                            p_hit = data.xpos[b["body_id"]]
                            anchors[bname] = (float(p_hit[0]), float(p_hit[1]))
                            break
        ev["chassis_hit_active_prev"] = hit_set
        if strict_veto and anchors and not ev["terminated"] and not ev["success"]:
            for b in ctx["blocks"]:
                bname = b["name"]
                if bname not in anchors or ctx.get("attached_block") == bname:
                    continue
                ax, ay = anchors[bname]
                p_b = data.xpos[b["body_id"]]
                R_b = data.xmat[b["body_id"]].reshape(3, 3)
                disp_m = math.hypot(float(p_b[0]) - ax, float(p_b[1]) - ay)
                tilt_deg = math.degrees(math.acos(_clamp(float(R_b[2, 2]), -1.0, 1.0)))
                if tilt_deg > 25.0 or disp_m > 0.080:
                    self._trigger_veto(ctx, "CHASSIS_BLOCK_COLLISION")
                    break

        if abnormal_collision and not ev["in_collision_prev"]:
            ctx["collision_count"] += 1
        ev["in_collision_prev"] = bool(abnormal_collision)

        # Update movable target live metrics + CONTAINER_DISTURBED check
        targets_by_name = {t["name"]: t for t in ctx["targets"]}
        for t in ctx["targets"]:
            pos_t, _, yaw_t, disp_m, tilt_deg = self._target_live_pose(ctx, t)
            t["pos_m"] = [round(pos_t[0], 5), round(pos_t[1], 5)]
            t["yaw_deg"] = round(yaw_t, 2)
            t["disp_mm"] = round(disp_m * 1000.0, 2)
            t["tilt_deg"] = round(tilt_deg, 2)
            if t.get("movable") and (disp_m > 0.035 or tilt_deg > 18.0):
                self._trigger_veto(ctx, "CONTAINER_DISTURBED")

        # Out-of-bounds tracking + OUT_OF_BOUNDS veto
        for b in ctx["blocks"]:
            pos = data.xpos[b["body_id"]]
            if float(pos[2]) < -0.02 or abs(float(pos[0])) > 1.35 or abs(float(pos[1])) > 1.15:
                if b["name"] not in ev["oob_blocks"]:
                    ev["oob_blocks"].add(b["name"])
                    ctx["oob_count"] += 1
                self._trigger_veto(ctx, "OUT_OF_BOUNDS")

        # HARD_CRASH & TIMEOUT vetoes
        if ctx["collision_count"] >= 2:
            self._trigger_veto(ctx, "HARD_CRASH")
        if strict_veto and not ev["terminated"] and not ev["success"]:
            with self._lock:
                wall_s = self._current_wall_time_locked()
            if wall_s > float(er.get("max_wall_s", 600.0)):
                self._trigger_veto(ctx, "TIMEOUT")

        task = ev["task"]
        blocks_by_name = {b["name"]: b for b in ctx["blocks"]}
        if not blocks_by_name:
            self._check_budget_auto_settle(ctx, dt, strict_veto, er)
            return

        # Precompute per-block kinematics & check WRONG_OBJECT_GRASPED / BASE_BLOCK_KNOCKED / MID_AIR_DROP / MISSED_RELEASE
        blk_info = {}
        for b in ctx["blocks"]:
            bid = b["body_id"]
            p_b = data.xpos[bid]
            R_b = data.xmat[bid].reshape(3, 3)
            axis_i, sign_i, hh_i, hu_i, hv_i, align_i, u_i, v_i, whz_i = block_upward_face(R_b, b["size_m"])
            bot_z = float(p_b[2]) - whz_i
            dof = b["dof_adr"]
            spd = float(np.linalg.norm(data.qvel[dof : dof + 3])) if dof >= 0 else 0.0
            blk_info[b["name"]] = (b, p_b, R_b, axis_i, sign_i, hh_i, hu_i, hv_i, align_i, u_i, v_i, whz_i, bot_z, spd)

        if strict_veto and not ev["terminated"] and not ev["success"]:
            # 1. Distractor grasp check (WRONG_OBJECT_GRASPED)
            if task == "bench_l3_color_place":
                allowed_grasp = {"red_block"}
            elif task == "bench_l4_search_noisy":
                allowed_grasp = {"red_block"}
            elif task == "bench_l6_dual_sort":
                allowed_grasp = {"red_block", "yellow_block"}
            else:
                allowed_grasp = None
            if allowed_grasp is not None:
                for bname, info in blk_info.items():
                    if bname not in allowed_grasp and info[12] >= 0.025:
                        self._trigger_veto(ctx, "WRONG_OBJECT_GRASPED")
                        break

            # 2. L5 base block stability check (BASE_BLOCK_KNOCKED)
            if task == "bench_l5_stack_blocks" and "yellow_block" in blk_info and not ev["terminated"]:
                yb, yp, yR, *_ = blk_info["yellow_block"]
                y_disp = math.hypot(float(yp[0]) - yb["init_pos_m"][0], float(yp[1]) - yb["init_pos_m"][1])
                y_tilt = math.degrees(math.acos(_clamp(float(yR[2, 2]), -1.0, 1.0)))
                if y_disp > 0.040 or y_tilt > 18.0:
                    self._trigger_veto(ctx, "BASE_BLOCK_KNOCKED")

            # 3. Per-block MID_AIR_DROP and MISSED_RELEASE checks
            if not ev["terminated"]:
                for bname, info in blk_info.items():
                    b, p_b, R_b, _, _, _, _, _, align_i, _, _, _, bot_z, spd = info
                    tr = ev["block_track"].setdefault(
                        bname, {"ever_lifted_35mm": False, "was_attached_high": False, "release_settle_t": 0.0}
                    )
                    if bot_z >= 0.035:
                        tr["ever_lifted_35mm"] = True
                        if ctx["attached_block"] == bname:
                            tr["was_attached_high"] = True

                    # Check whether block XY is over its valid drop / stacking surface
                    over_drop = False
                    if task == "bench_l3_color_place" and bname == "red_block" and "green_bowl" in targets_by_name:
                        over_drop = self._point_in_target_zone(ctx, p_b, targets_by_name["green_bowl"], extra_margin=0.012)
                    elif task == "bench_l6_dual_sort":
                        if bname == "red_block" and "green_bowl" in targets_by_name:
                            over_drop = self._point_in_target_zone(ctx, p_b, targets_by_name["green_bowl"], extra_margin=0.012)
                        elif bname == "yellow_block" and "blue_bowl" in targets_by_name:
                            over_drop = self._point_in_target_zone(ctx, p_b, targets_by_name["blue_bowl"], extra_margin=0.012)
                    elif task == "bench_l5_stack_blocks" and bname == "red_block" and "yellow_block" in blk_info:
                        _, yp, _, _, _, _, y_hu, y_hv, *_ = blk_info["yellow_block"]
                        over_drop = math.hypot(float(p_b[0]) - float(yp[0]), float(p_b[1]) - float(yp[1])) <= min(y_hu, y_hv) + 0.015

                    if tr["was_attached_high"] and ctx["attached_block"] != bname:
                        if bot_z >= 0.035 and not over_drop:
                            self._trigger_veto(ctx, "MID_AIR_DROP")
                            break
                        if bot_z < 0.035:
                            tr["was_attached_high"] = False

                    # MISSED_RELEASE on placement / stacking tasks
                    if task in ("bench_l3_color_place", "bench_l5_stack_blocks", "bench_l6_dual_sort"):
                        is_goal_block = (
                            (task == "bench_l3_color_place" and bname == "red_block")
                            or (task == "bench_l5_stack_blocks" and bname == "red_block")
                            or (task == "bench_l6_dual_sort" and bname in ("red_block", "yellow_block"))
                        )
                        if is_goal_block and tr["ever_lifted_35mm"] and (not ctx["pump_on"]) and (ctx["attached_block"] is None):
                            in_goal = False
                            if task == "bench_l3_color_place" and "green_bowl" in targets_by_name:
                                in_goal = self._point_in_target_zone(ctx, p_b, targets_by_name["green_bowl"])
                            elif task == "bench_l6_dual_sort":
                                req_bowl = "green_bowl" if bname == "red_block" else "blue_bowl"
                                if req_bowl in targets_by_name:
                                    in_goal = self._point_in_target_zone(ctx, p_b, targets_by_name[req_bowl])
                            elif task == "bench_l5_stack_blocks" and "yellow_block" in blk_info:
                                _, yp, _, _, _, _, y_hu, y_hv, _, _, _, y_whz, _, _ = blk_info["yellow_block"]
                                base_top_z = float(yp[2]) + y_whz
                                h_off = math.hypot(float(p_b[0]) - float(yp[0]), float(p_b[1]) - float(yp[1]))
                                in_goal = (abs(bot_z - base_top_z) <= 0.010) and (h_off <= min(y_hu, y_hv) + 0.005)
                            if (not in_goal) and bot_z <= 0.025 and spd < 0.020:
                                tr["release_settle_t"] += dt
                                if tr["release_settle_t"] >= 0.25:
                                    self._trigger_veto(ctx, "MISSED_RELEASE")
                                    break
                            else:
                                tr["release_settle_t"] = 0.0

        if ev["terminated"]:
            return

        # Task-specific milestone & success grading
        p_car = data.xpos[ctx["car_base_id"]]
        R_car = data.xmat[ctx["car_base_id"]].reshape(3, 3)
        p_cup = data.site_xpos[ctx["cup_site_id"]]

        if task == "bench_l6_dual_sort":
            # Dual sort: red_block -> green_bowl, yellow_block -> blue_bowl, blue_block distractor
            for cname in ("red_block", "yellow_block"):
                if cname not in blk_info:
                    continue
                b, p_b, R_b, t_ax, t_sg, t_hh, t_hu, t_hv, t_al, t_u, t_v, _, bot_z, _ = blk_info[cname]
                b_in_car = R_car.T @ (p_b - p_car)
                if 0.11 <= float(b_in_car[0]) <= 0.255 and abs(float(b_in_car[1])) <= 0.055:
                    ev["reached_approach"] = True
                loc_cup = R_b.T @ (p_cup - p_b)
                dz_cup = t_sg * float(loc_cup[t_ax]) - t_hh
                cov = compute_cup_top_coverage(float(loc_cup[t_u]), float(loc_cup[t_v]), t_hu, t_hv)
                if ctx["attached_block"] == cname or (t_al >= 0.96 and cov >= 0.80 and -0.005 <= dz_cup <= 0.004):
                    ev["cup_aligned_contact"] = True
                if bot_z >= 0.040:
                    ev["lifted_40mm"] = True

            released = (not ctx["pump_on"]) and (ctx["attached_block"] is None)

            def _check_bowl_pair(bname, tname, settle_key):
                if bname not in blk_info or tname not in targets_by_name:
                    return False
                _, p_b, _, _, _, _, _, _, align_i, _, _, _, bot_z, spd = blk_info[bname]
                t_zone = targets_by_name[tname]
                in_z = self._point_in_target_zone(ctx, p_b, t_zone)
                other_in = False
                for obname, oinfo in blk_info.items():
                    if obname == bname:
                        continue
                    if self._point_in_target_zone(ctx, oinfo[1], t_zone, extra_margin=t_zone["wall_m"]):
                        other_in = True
                        break
                ok_now = in_z and (align_i >= 0.94) and (bot_z <= 0.015) and released and (spd < 0.015) and (not other_in)
                if ok_now:
                    ev[settle_key] += dt
                    return ev[settle_key] >= 0.3
                if not ev["success"]:
                    ev[settle_key] = 0.0
                return False

            red_ok = _check_bowl_pair("red_block", "green_bowl", "l6_red_settle_s")
            yel_ok = _check_bowl_pair("yellow_block", "blue_bowl", "l6_yellow_settle_s")
            if red_ok:
                ev["l6_red_placed"] = True
            if yel_ok:
                ev["l6_yellow_placed"] = True
            if red_ok and yel_ok:
                self._mark_success(ctx, "dual_sorted_in_bowls")

            score = 0
            if ev["reached_approach"]:
                score = 25
            if ev["lifted_40mm"] or ev["cup_aligned_contact"]:
                score = 50
            if ev["l6_red_placed"] or ev["l6_yellow_placed"]:
                score = 75
            if ev["success"]:
                score = 100
            ev["stage_score"] = max(ev["stage_score"], score)
            if not ev["success"]:
                if ev["l6_red_placed"] or ev["l6_yellow_placed"]:
                    ev["reason"] = "first_block_sorted"
                elif ev["lifted_40mm"]:
                    ev["reason"] = "lifted_40mm"
                elif ev["reached_approach"]:
                    ev["reason"] = "approached_reachable_zone"
                else:
                    ev["reason"] = "in_progress"
            return

        # L1 - L5 & custom tasks
        t_name = ev["target_block"]
        if t_name not in blk_info:
            return
        t_blk, p_blk, R_blk, t_axis, t_sign, t_hh, t_hu, t_hv, t_align, t_u, t_v, t_world_hz, bottom_z, blk_speed = blk_info[t_name]

        blk_in_car = R_car.T @ (p_blk - p_car)
        if 0.11 <= float(blk_in_car[0]) <= 0.255 and abs(float(blk_in_car[1])) <= 0.055:
            ev["reached_approach"] = True

        loc_cup = R_blk.T @ (p_cup - p_blk)
        dz_cup = t_sign * float(loc_cup[t_axis]) - t_hh
        cov = compute_cup_top_coverage(float(loc_cup[t_u]), float(loc_cup[t_v]), t_hu, t_hv)
        if ctx["attached_block"] == t_blk["name"] or (t_align >= 0.96 and cov >= 0.80 and -0.005 <= dz_cup <= 0.004):
            ev["cup_aligned_contact"] = True

        if bottom_z >= 0.040:
            ev["lifted_40mm"] = True
            ev["hold_time_s"] += dt
        else:
            if not ev["success"]:
                ev["hold_time_s"] = 0.0

        upright = t_align >= 0.94

        if task in ("bench_l1_arm_pick", "bench_l2_approach_pick", "bench_l4_search_noisy"):
            if bottom_z >= 0.040 and ev["hold_time_s"] >= 0.5:
                self._mark_success(ctx, "lifted_and_held_40mm")

        elif task == "bench_l3_color_place":
            t_zone = targets_by_name.get(ev["target_zone"])
            if t_zone is not None:
                inside_zone = self._point_in_target_zone(ctx, p_blk, t_zone)
                other_inside = False
                for obname, oinfo in blk_info.items():
                    if obname == t_blk["name"]:
                        continue
                    if self._point_in_target_zone(ctx, oinfo[1], t_zone, extra_margin=t_zone["wall_m"]):
                        other_inside = True
                        break
                released = (not ctx["pump_on"]) and (ctx["attached_block"] is None)
                if inside_zone and upright and bottom_z <= 0.015 and released and blk_speed < 0.015 and not other_inside:
                    ev["settle_time_s"] += dt
                    if ev["settle_time_s"] >= 0.3:
                        self._mark_success(ctx, "placed_in_target_zone")
                else:
                    if not ev["success"]:
                        ev["settle_time_s"] = 0.0

        elif task == "bench_l5_stack_blocks":
            b_name = ev["base_block"]
            if b_name in blk_info:
                _, p_base, _, _, _, _, b_hu, b_hv, b_align, _, _, b_world_hz, base_bottom_z, base_speed = blk_info[b_name]
                base_top_z = float(p_base[2]) + b_world_hz
                base_upright = b_align >= 0.95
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
                        self._mark_success(ctx, "stacked_stably")
                else:
                    if not ev["success"]:
                        ev["settle_time_s"] = 0.0
        else:
            if bottom_z >= 0.040 and ev["hold_time_s"] >= 0.5:
                self._mark_success(ctx, "lifted_and_held_40mm")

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

        self._check_budget_auto_settle(ctx, dt, strict_veto, er)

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
                turn_asym = float(noise_cfg.get("chassis_turn_asym", 1.0))
                vx = self._cmd_vx
                wz = self._cmd_wz
                if deadband_s > 0.0 and (sim_now - float(ctx.get("vel_start_sim_t", 0.0))) < deadband_s:
                    vx = 0.0
                    wz = 0.0
                else:
                    if turn_asym > 1.001 and abs(wz) > 1e-6:
                        asym_s = math.sqrt(turn_asym)
                        sign = float(ctx.get("turn_asym_sign", 1.0))
                        wz *= asym_s if (wz * sign > 0.0) else (1.0 / asym_s)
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

        # 2. Smooth task-space arm trajectory (default 260 mm/s for XY/lifts; configurable via car.arm_slew_speed_mps)
        #    Synchronize downward Z descent with the -2.2 N downward force cap (~140 mm/s) so touchdown/press windows never expire early.
        arm_slew_mps = float((ctx["cfg"].get("car") or {}).get("arm_slew_speed_mps") or 0.260)
        arm_slew_mps = _clamp(arm_slew_mps, 0.05, 1.0)
        diff = ctx["arm_goal_m"] - ctx["arm_curr_m"]
        dist = float(np.linalg.norm(diff))
        eff_speed = arm_slew_mps
        if diff[2] < -1e-6 and dist > 1e-9:
            max_down_z = min(arm_slew_mps, 0.140)
            frac_z = abs(float(diff[2])) / dist
            if eff_speed * frac_z > max_down_z:
                eff_speed = max_down_z / max(1e-6, frac_z)
        max_step = eff_speed * dt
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
        arm_hit_chassis, arm_hit_wall, arm_hit_table, arm_hit_block, car_hit_wall, car_hit_blocks = self._scan_contacts(ctx)
        if car_hit_wall:
            ctx["car_target"][0] = float(data.qpos[car_qpos[0]])
            ctx["car_target"][1] = float(data.qpos[car_qpos[1]])

        if ctx["pump_on"] and ctx["attached_idx"] is None:
            self._try_attach_suction(ctx)
        if ctx["attached_idx"] is None:
            self._apply_soft_cup_edge_graze(ctx)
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
        self._update_eval_metrics(ctx, dt, abnormal_collision, car_hit_blocks=car_hit_blocks)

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
                hard_hit = arm_hit_chassis or arm_hit_wall
                if hard_hit:
                    reason = "contact_stall"
                    status_info = {"arrived": False, "stalled": True, "stall_reason": reason}
                    ctx["arm_stalled"] = True
                    ctx["arm_hard_stalled"] = True
                    ctx["arm_stall_reason"] = reason
                elif converged or block_press_ok:
                    status_info = {"arrived": True, "stalled": False, "stall_reason": None}
                    ctx["arm_stalled"] = False
                    ctx["arm_hard_stalled"] = False
                    ctx["arm_stall_reason"] = None
                else:
                    if pos_err >= 0.006:
                        if self._expose_tactile_stall:
                            reason = "contact_stall"
                            status_info = {"arrived": False, "stalled": True, "stall_reason": reason}
                            ctx["arm_stalled"] = True
                            ctx["arm_hard_stalled"] = False
                            ctx["arm_stall_reason"] = reason
                        else:
                            # Open-loop servo: touching/stopping on a block does NOT grant free tactile stall feedback
                            status_info = {"arrived": True, "stalled": False, "stall_reason": None}
                            ctx["arm_stalled"] = False
                            ctx["arm_hard_stalled"] = False
                            ctx["arm_stall_reason"] = None
                    else:
                        status_info = {"arrived": True, "stalled": False, "stall_reason": None}
                        ctx["arm_stalled"] = False
                        ctx["arm_hard_stalled"] = False
                        ctx["arm_stall_reason"] = None
                waiters = ctx["arm_waiters"]
                ctx["arm_waiters"] = []
                ready = ctx.setdefault("arm_ready_evts", [])
                for evt, res_box, _ in waiters:
                    ready.append((evt, res_box, status_info))
                return True
        return False

    def _apply_soft_cup_edge_graze(self, ctx):
        """Reproduce real soft-silicone suction cup edge-press sliding/twisting of light wood blocks on smooth floor.

        Strictly gated on high cup friction (`car.cup_friction` sliding >= 0.20, e.g. real_stress=0.45);
        fires at most ONCE per downward move (`arm_move_seq`) on off-center edge presses (`raw_cov < 0.88`),
        never on centered presses and never when stationary.
        """
        if ctx["attached_idx"] is not None:
            return
        car_cfg = ctx["cfg"].get("car") or {}
        cup_fric_raw = car_cfg.get("cup_friction")
        if not cup_fric_raw:
            return
        try:
            cup_mu = float(str(cup_fric_raw).split()[0])
        except Exception:
            return
        if cup_mu < 0.20:
            return
        if not bool(ctx.get("arm_press_descending", False)):
            return
        data = ctx["data"]
        sim_now = float(data.time)
        slew_done_t = ctx.get("arm_slew_done_sim_t")
        if slew_done_t is not None and (sim_now - float(slew_done_t)) > 0.10:
            return
        arm_move_seq = int(ctx.get("arm_move_seq", 0))
        grazed = ctx.setdefault("edge_grazed_keys", set())
        cup_world = data.site_xpos[ctx["cup_site_id"]]
        cup_curr_z = float(ctx["arm_curr_m"][2])
        cup_goal_z = float(ctx["arm_goal_m"][2])
        cup_r_m = float(car_cfg.get("cup_lip_radius_mm", CUP_MOUTH_RADIUS_M * 1000.0)) / 1000.0

        for b in ctx["blocks"]:
            gkey = (arm_move_seq, b["name"])
            if gkey in grazed:
                continue
            dof = b["dof_adr"]
            if dof < 0:
                continue
            b_id = b["body_id"]
            p2 = data.xpos[b_id]
            R2 = data.xmat[b_id].reshape(3, 3)
            axis_idx, sign, half_h, half_u, half_v, align, u_idx, v_idx, world_hz = block_upward_face(R2, b["size_m"])
            if align < 0.90:
                continue
            local = R2.T @ (cup_world - p2)
            lu, lv = float(local[u_idx]), float(local[v_idx])
            dz = sign * float(local[axis_idx]) - half_h
            # Must be physically pressing against the top edge/rim (not hovering above)
            if not (-0.008 <= dz <= 0.0014):
                continue
            block_top_z = float(p2[2]) + world_hz
            press_m = block_top_z - min(cup_curr_z, cup_goal_z)
            if press_m < 0.0010:
                continue
            raw_cov = compute_cup_top_coverage(lu, lv, half_u, half_v, radius_m=cup_r_m)
            # Only off-center edge presses (cup rim overhangs block edge) induce lateral wedge-sliding; centered presses stay rock-solid
            if not (0.04 < raw_cov < 0.88):
                continue
            grazed.add(gkey)
            dx_w = float(p2[0] - cup_world[0])
            dy_w = float(p2[1] - cup_world[1])
            norm_xy = math.hypot(dx_w, dy_w)
            if norm_xy < 1e-4:
                continue
            ux, uy = dx_w / norm_xy, dy_w / norm_xy
            overhang = _clamp((0.88 - raw_cov) / 0.55, 0.25, 1.0)
            press_fac = _clamp(press_m / 0.005, 0.55, 1.30)
            fric_fac = _clamp(cup_mu / 0.45, 0.5, 1.4)
            m_scale = _clamp(0.028 / max(0.015, float(b.get("mass", 0.035))), 0.35, 1.35)
            slide_v = (0.34 + 0.28 * overhang) * press_fac * fric_fac * m_scale
            # Natural yaw torque when grazing near a corner or off-axis edge
            corner_asym = _clamp((lu * lv) / max(1e-6, half_u * half_v), -1.0, 1.0)
            if abs(corner_asym) < 0.08:
                corner_asym = 0.18 if (lu + lv) >= 0.0 else -0.18
            data.qvel[dof + 0] += ux * slide_v
            data.qvel[dof + 1] += uy * slide_v
            data.qvel[dof + 5] += corner_asym * 5.2 * overhang * m_scale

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
        overpress_limit_m = float(noise_cfg.get("overpress_reject_mm", 25.0)) / 1000.0
        cup_curr_z = float(ctx["arm_curr_m"][2])
        cup_goal_z = float(ctx["arm_goal_m"][2])
        sim_now = float(data.time)
        arm_move_seq = int(ctx.get("arm_move_seq", 0))
        arm_press_descending = bool(ctx.get("arm_press_descending", False))
        slew_done_t = ctx.get("arm_slew_done_sim_t")
        in_press_window = (slew_done_t is None) or ((sim_now - float(slew_done_t)) <= 0.10)
        kicked_keys = ctx.setdefault("overpress_kicked_keys", set())

        best = None
        for b in ctx["blocks"]:
            b_id = b["body_id"]
            p2 = data.xpos[b_id]
            R2 = data.xmat[b_id].reshape(3, 3)
            axis_idx, sign, half_h, half_u, half_v, align, u_idx, v_idx, world_hz = block_upward_face(R2, b["size_m"])
            if align < 0.96:
                continue
            local = R2.T @ (cup_world - p2)
            lu, lv = float(local[u_idx]), float(local[v_idx])
            dz = sign * float(local[axis_idx]) - half_h
            # Overpress side-slip / tipping penalty: extreme blind-slamming (> 25 mm below block top) rejects seal;
            # inject at most ONE visible lateral slip impulse during active downward press (never when stationary).
            block_top_z = float(p2[2]) + world_hz
            overpress_m = block_top_z - min(cup_curr_z, cup_goal_z)
            if (
                overpress_limit_m > 0.0
                and overpress_m > overpress_limit_m
                and dz <= 0.0025
                and math.hypot(lu, lv) <= max(half_u, half_v) + 0.012
            ):
                dof = b["dof_adr"]
                kick_key = (arm_move_seq, b["name"])
                if dof >= 0 and arm_press_descending and in_press_window and kick_key not in kicked_keys:
                    kicked_keys.add(kick_key)
                    dx_w = float(p2[0] - cup_world[0])
                    dy_w = float(p2[1] - cup_world[1])
                    norm_xy = math.hypot(dx_w, dy_w)
                    if norm_xy < 1e-4:
                        ang = float(self._rng.uniform(0.0, 2.0 * math.pi))
                        ux, uy = math.cos(ang), math.sin(ang)
                    else:
                        ux, uy = dx_w / norm_xy, dy_w / norm_xy
                    kick_v = min(0.65, 0.42 + 12.0 * (overpress_m - overpress_limit_m))
                    data.qvel[dof + 0] += ux * kick_v
                    data.qvel[dof + 1] += uy * kick_v
                    data.qvel[dof + 3] += -uy * 4.5
                    data.qvel[dof + 4] += ux * 4.5
                continue
            # Do not initiate a brand-new vacuum seal while actively retracting/lifting far above the block
            if cup_goal_z > block_top_z + 0.0025 and cup_goal_z > cup_curr_z + 1e-4:
                continue
            # Tightened physical contact envelope: rejects mid-air hover (> +1.0 mm)
            if not (-0.0045 <= dz <= 0.0010):
                continue
            car_cfg = ctx["cfg"].get("car") or {}
            cup_r_m = float(car_cfg.get("cup_lip_radius_mm", CUP_MOUTH_RADIUS_M * 1000.0)) / 1000.0
            cov = compute_cup_top_coverage(lu, lv, half_u, half_v, radius_m=cup_r_m)
            # Near-deadzone elbow-fold micro-tilt vacuum leak penalty (reproduces c55 trial08 A/B swap)
            if ctx.get("near_deadzone_active"):
                fw_cfg = ctx["cfg"].get("firmware") or {}
                seal_pen = float(fw_cfg.get("near_deadzone_seal_penalty", 0.0))
                if seal_pen > 0.0:
                    cov = max(0.0, cov - seal_pen)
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
        # Clear any prior light chassis-graze anchor once lawfully grasped by the arm
        if isinstance(ctx.get("eval"), dict):
            ctx["eval"].get("chassis_hit_anchors", {}).pop(blk["name"], None)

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
        """Cast dual-height horizontal ultrasonic cone rays (z=20mm & 38mm) and subtract bumper offset."""
        model = ctx["model"]
        data = ctx["data"]
        car_x, car_y, car_yaw = (float(v) for v in data.qpos[ctx["ids"]["car_qpos"]])
        c, s = math.cos(car_yaw), math.sin(car_yaw)
        ux_bumper, uy, _ = US_BUMPER_LOCAL
        ray_x = US_RAY_ORIGIN_X
        bumper_offset = max(0.0, ux_bumper - ray_x)
        px = car_x + c * ray_x - s * uy
        py = car_y + s * ray_x + c * uy
        geomid = np.zeros(1, dtype=np.int32)
        min_d = 4.0
        for uz in _US_RAY_HEIGHTS_M:
            pnt = np.array([px, py, uz], dtype=np.float64)
            for ang in _US_RAY_ANGLES_RAD:
                ray_yaw = car_yaw + ang
                vec = np.array([math.cos(ray_yaw), math.sin(ray_yaw), 0.0], dtype=np.float64)
                d = float(mujoco.mj_ray(model, data, pnt, vec, None, 1, ctx["car_base_id"], geomid))
                if d >= 0.0:
                    d_bumper = max(0.0, d - bumper_offset)
                    if d_bumper < min_d:
                        min_d = d_bumper
        return round(_clamp(min_d, 0.02, 4.0), 4)

    def _project_world_point_uv(self, ctx, p_world):
        """Project a 3D world point into robot_cam `(uv_640, cam_xyz_mm)` matching active intrinsics & distortion."""
        data = ctx["data"]
        cam_id = ctx["cam_id"]
        p_cam = data.cam_xpos[cam_id]
        R_wc = data.cam_xmat[cam_id].reshape(3, 3)
        p_mj = R_wc.T @ (np.asarray(p_world, dtype=np.float64) - p_cam)
        x_cv = float(p_mj[0])
        y_cv = float(-p_mj[1])
        z_cv = float(-p_mj[2])
        cam_xyz_mm = [round(x_cv * 1000.0, 1), round(y_cv * 1000.0, 1), round(z_cv * 1000.0, 1)]
        if z_cv <= 0.02:
            return None, cam_xyz_mm
        xn = x_cv / z_cv
        yn = y_cv / z_cv
        cam_intr = ctx["cfg"].get("camera_intrinsics")
        if isinstance(cam_intr, dict) and all(k in cam_intr for k in ("fx", "fy", "cx", "cy")):
            fx = float(cam_intr["fx"])
            fy = float(cam_intr["fy"])
            cx = float(cam_intr["cx"])
            cy = float(cam_intr["cy"])
            if bool(cam_intr.get("apply_lens_distortion", True)) and ctx.get("dist_maps") is not None:
                dc = cam_intr.get("dist_coeffs") or []
                k1 = float(dc[0]) if len(dc) > 0 else 0.0
                k2 = float(dc[1]) if len(dc) > 1 else 0.0
                p1 = float(dc[2]) if len(dc) > 2 else 0.0
                p2 = float(dc[3]) if len(dc) > 3 else 0.0
                k3 = float(dc[4]) if len(dc) > 4 else 0.0
                r2 = xn * xn + yn * yn
                rad = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
                xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
                yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
                u = cx + fx * xd
                v = cy + fy * yd
            else:
                u = cx + fx * xn
                v = cy + fy * yn
        else:
            fy = FP_HEIGHT / (2.0 * math.tan(math.radians(CAM_FOVY_DEG) * 0.5))
            u = 0.5 * FP_WIDTH + fy * xn
            v = 0.5 * FP_HEIGHT + fy * yn
        return [round(u, 2), round(v, 2)], cam_xyz_mm

    def _compute_cup_observation(self, ctx):
        """Compute exact analytical projection of cup_mouth_site & nut_bottom_site into robot_cam."""
        data = ctx["data"]
        cup_plunger_id = ctx["cup_plunger_id"]
        z_dot = float(data.xmat[cup_plunger_id].reshape(3, 3)[2, 2])
        cup_tilt_deg = round(math.degrees(math.acos(_clamp(z_dot, -1.0, 1.0))), 3)

        q_spring = max(0.0, float(data.qpos[ctx["ids"]["jnt_qpos"]["cup_spring"]]))
        spring_compression_mm = round(q_spring * 1000.0, 2)
        overpress = bool(q_spring >= 0.0115)

        p_cup = data.site_xpos[ctx["cup_site_id"]]
        car_cfg = ctx["cfg"].get("car") or {}
        cup_r_m = float(car_cfg.get("cup_lip_radius_mm", CUP_MOUTH_RADIUS_M * 1000.0)) / 1000.0
        best_cov = 0.0
        best_cov_blk = None
        for b in ctx["blocks"]:
            b_id = b["body_id"]
            p2 = data.xpos[b_id]
            R2 = data.xmat[b_id].reshape(3, 3)
            axis_idx, sign, half_h, half_u, half_v, align, u_idx, v_idx, _ = block_upward_face(R2, b["size_m"])
            if align < 0.96:
                continue
            loc = R2.T @ (p_cup - p2)
            # Only report non-zero seal coverage when attached to this block OR within vertical contact window [-15, +18] mm
            if ctx["attached_idx"] != b["idx"]:
                dz_top = sign * float(loc[axis_idx]) - half_h
                if not (-0.015 <= dz_top <= 0.018):
                    continue
            cov = compute_cup_top_coverage(float(loc[u_idx]), float(loc[v_idx]), half_u, half_v, radius_m=cup_r_m)
            if cov > best_cov:
                best_cov = cov
                best_cov_blk = b["name"]
        if ctx.get("near_deadzone_active"):
            fw_cfg = ctx["cfg"].get("firmware") or {}
            seal_pen = float(fw_cfg.get("near_deadzone_seal_penalty", 0.0))
            if seal_pen > 0.0:
                best_cov = max(0.0, best_cov - seal_pen)

        cup_uv, cam_xyz_mm = self._project_world_point_uv(ctx, p_cup)
        nut_site_id = int(ctx.get("nut_site_id", -1))
        if nut_site_id >= 0:
            nut_uv, nut_cam_xyz_mm = self._project_world_point_uv(ctx, data.site_xpos[nut_site_id])
        else:
            nut_uv, nut_cam_xyz_mm = None, None

        if cup_uv is None:
            return {
                "observable": False,
                "in_frame": False,
                "cup_uv_640": None,
                "cup_cam_xyz_mm": cam_xyz_mm,
                "nut_uv_640": nut_uv,
                "nut_cam_xyz_mm": nut_cam_xyz_mm,
                "cup_tilt_deg": cup_tilt_deg,
                "spring_compression_mm": spring_compression_mm,
                "overpress": overpress,
                "cup_seal_coverage": round(best_cov, 3),
                "cup_seal_candidate": best_cov_blk,
            }
        u, v = float(cup_uv[0]), float(cup_uv[1])
        in_frame = (0.0 <= u < FP_WIDTH) and (0.0 <= v < FP_HEIGHT)
        observable = in_frame and (12.0 <= u <= FP_WIDTH - 12.0) and (24.0 <= v <= FP_HEIGHT - 8.0)
        return {
            "observable": bool(observable),
            "in_frame": bool(in_frame),
            "cup_uv_640": [round(u, 1), round(v, 1)],
            "cup_cam_xyz_mm": cam_xyz_mm,
            "nut_uv_640": nut_uv,
            "nut_cam_xyz_mm": nut_cam_xyz_mm,
            "cup_tilt_deg": cup_tilt_deg,
            "spring_compression_mm": spring_compression_mm,
            "overpress": overpress,
            "cup_seal_coverage": round(best_cov, 3),
            "cup_seal_candidate": best_cov_blk,
        }

    def _compute_c55_pick_truth(self, ctx):
        """Read-only ground-truth verification metrics for c55 single-block pick & ultra-short alignment."""
        data = ctx["data"]
        blocks = ctx.get("blocks") or []
        with self._lock:
            spawn_meta = copy.deepcopy(self._c55_spawn_meta)
        p_cup = data.site_xpos[ctx["cup_site_id"]]
        cup_world = [round(float(p_cup[0]), 5), round(float(p_cup[1]), 5), round(float(p_cup[2]), 5)]
        arm_cmd_z = float((ctx.get("arm_cmd_xyz") or [250.0, 0.0, 130.0])[2])
        fw_cfg = ctx["cfg"].get("firmware") or {}
        z_floor = fw_cfg.get("z_floor_stop_cmd")
        at_z_floor = bool(z_floor is not None and arm_cmd_z <= float(z_floor) + 0.5)

        if not blocks:
            return {
                "ok": True,
                "has_block": False,
                "block_count": 0,
                "cup_mouth_world_m": cup_world,
                "arm_cmd_xyz": [round(float(v), 2) for v in ctx["arm_cmd_xyz"]],
                "at_z_floor_stop": at_z_floor,
                "camera_pitch_deg": float(ctx["cfg"].get("camera_pitch_deg", 30.0)),
                "camera_yaw_deg": float(ctx["cfg"].get("camera_yaw_deg", 0.0)),
                "camera_roll_deg": float(ctx["cfg"].get("camera_roll_deg", 0.0)),
                "episode_seed": self._seed,
                "spawn_meta": spawn_meta,
                "verdict": "EMPTY_TABLE",
            }

        b = blocks[0]
        bid = b["body_id"]
        p_blk = data.xpos[bid]
        R_blk = data.xmat[bid].reshape(3, 3)
        quat = data.xquat[bid]
        _, _, _, half_u, half_v, align, u_idx, v_idx, world_hz = block_upward_face(R_blk, b["size_m"])
        top_z_m = float(p_blk[2]) + world_hz
        bottom_z_m = float(p_blk[2]) - world_hz
        lifted_mm = max(0.0, bottom_z_m * 1000.0)
        lifted_25mm = bool(lifted_mm >= 25.0)
        attached = bool(ctx.get("attached_block") == b["name"])

        dx_mm = (float(p_cup[0]) - float(p_blk[0])) * 1000.0
        dy_mm = (float(p_cup[1]) - float(p_blk[1])) * 1000.0
        xy_err_mm = math.hypot(dx_mm, dy_mm)
        loc = R_blk.T @ (p_cup - p_blk)
        lu = float(loc[u_idx])
        lv = float(loc[v_idx])
        car_cfg = ctx["cfg"].get("car") or {}
        cup_r_m = float(car_cfg.get("cup_lip_radius_mm", CUP_MOUTH_RADIUS_M * 1000.0)) / 1000.0
        raw_cov = compute_cup_top_coverage(lu, lv, half_u, half_v, radius_m=cup_r_m) if align >= 0.90 else 0.0
        edge_clear_mm = min(half_u - abs(lu) - cup_r_m, half_v - abs(lv) - cup_r_m) * 1000.0

        h_mm = float(b["size_mm"][2])
        is_ultra_short = bool(h_mm <= 20.5)
        max_center_tol_mm = max(4.0, min(half_u, half_v) * 1000.0 - cup_r_m * 1000.0 + 1.0)
        ultra_short_centered_ok = bool(
            is_ultra_short
            and at_z_floor
            and align >= 0.95
            and raw_cov >= 0.99
            and edge_clear_mm >= 0.0
            and xy_err_mm <= max_center_tol_mm
        )
        bowl_t = None
        for t in ctx.get("targets") or []:
            if t.get("kind") == "bowl":
                bowl_t = t
                break
        in_bowl_xy = bool(bowl_t is not None and self._point_in_target_zone(ctx, p_blk, bowl_t))
        dropped_in_bowl = bool(in_bowl_xy and (not attached) and bottom_z_m <= 0.025)
        bowl_center = None
        if bowl_t is not None:
            (bx_w, by_w, _), _, _, _, _ = self._target_live_pose(ctx, bowl_t)
            bowl_center = [round(float(bx_w), 5), round(float(by_w), 5)]

        if dropped_in_bowl:
            verdict = "DROPPED_IN_BOWL_OK"
        elif lifted_25mm and attached:
            verdict = "LIFTED_OK"
        elif ultra_short_centered_ok:
            verdict = "ULTRA_SHORT_CENTERED_OK"
        else:
            verdict = "NOT_YET"

        return {
            "ok": True,
            "has_block": True,
            "block_count": len(blocks),
            "block_name": b["name"],
            "block_size_mm": list(b["size_mm"]),
            "is_ultra_short": is_ultra_short,
            "block_center_world_m": [round(float(p_blk[0]), 5), round(float(p_blk[1]), 5), round(float(p_blk[2]), 5)],
            "block_top_z_m": round(top_z_m, 5),
            "block_bottom_z_m": round(bottom_z_m, 5),
            "block_yaw_deg": round(_quat_to_yaw_deg(quat), 2),
            "cup_mouth_world_m": cup_world,
            "cup_offset_world_mm": [round(dx_mm, 2), round(dy_mm, 2)],
            "cup_offset_block_local_mm": [round(lu * 1000.0, 2), round(lv * 1000.0, 2)],
            "cup_xy_error_mm": round(xy_err_mm, 2),
            "cup_z_above_top_mm": round((float(p_cup[2]) - top_z_m) * 1000.0, 2),
            "lifted_mm": round(lifted_mm, 2),
            "lifted_25mm": lifted_25mm,
            "attached": attached,
            "pump_on": bool(ctx.get("pump_on", False)),
            "cup_top_coverage": round(raw_cov, 4),
            "edge_clearance_mm": round(edge_clear_mm, 2),
            "at_z_floor_stop": at_z_floor,
            "ultra_short_centered_ok": ultra_short_centered_ok,
            "has_bowl": bool(bowl_t is not None),
            "bowl_name": bowl_t["name"] if bowl_t is not None else None,
            "bowl_center_world_m": bowl_center,
            "dropped_in_bowl": dropped_in_bowl,
            "camera_pitch_deg": float(ctx["cfg"].get("camera_pitch_deg", 30.0)),
            "camera_yaw_deg": float(ctx["cfg"].get("camera_yaw_deg", 0.0)),
            "camera_roll_deg": float(ctx["cfg"].get("camera_roll_deg", 0.0)),
            "episode_seed": self._seed,
            "spawn_meta": spawn_meta,
            "verdict": verdict,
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
        """Apply episode-fixed color/grain realism with ZERO per-frame jitter when stationary."""
        noise_cfg = ctx["cfg"].get("noise") or {}
        jitter_px = float(noise_cfg.get("cam_jitter_px", 0.0))
        ep_gain = ctx.get("ep_rgb_gain")
        ep_grain = ctx.get("ep_static_grain")

        # Only vibrate when cam_jitter_px > 0 AND chassis is actively moving
        data = ctx["data"]
        car_dof = ctx["ids"]["car_dof"]
        car_moving = bool(
            ctx.get("vel_active")
            or abs(float(data.qvel[car_dof[0]])) > 0.01
            or abs(float(data.qvel[car_dof[1]])) > 0.01
            or abs(float(data.qvel[car_dof[2]])) > 0.02
        )
        img = rgb_fp
        if jitter_px > 0.0 and car_moving:
            dx = float(self._rng.normal(0.0, 0.45 * jitter_px))
            dy = float(self._rng.normal(0.0, 0.45 * jitter_px))
            ang = float(self._rng.normal(0.0, 0.14 * jitter_px))
            pil_img = PILImage.fromarray(img, mode="RGB").rotate(
                ang,
                resample=PILImage.Resampling.BILINEAR,
                translate=(dx, dy),
            )
            img = np.asarray(pil_img, dtype=np.uint8)

        brightness_bias = float(noise_cfg.get("usb_cam_brightness_bias", 0.0))
        gamma = float(noise_cfg.get("usb_cam_gamma", 1.0))
        contrast = float(noise_cfg.get("usb_cam_contrast", 1.0))
        s_curve = float(noise_cfg.get("usb_cam_s_curve", 0.0))
        saturation = float(noise_cfg.get("usb_cam_saturation", 1.0))
        lens_blur_sigma = float(noise_cfg.get("usb_cam_lens_blur_sigma", 0.0))
        near_defocus_sigma = float(noise_cfg.get("usb_cam_near_defocus_sigma", 0.0))
        usb_luma_noise = float(noise_cfg.get("usb_cam_sensor_noise_std", 0.0))
        usb_chroma_noise = float(noise_cfg.get("usb_cam_chroma_noise_std", 0.0))
        usb_jpeg_q = int(noise_cfg.get("usb_cam_jpeg_quality", 0) or 0)
        dyn_ae_str = float(noise_cfg.get("usb_cam_dynamic_ae_strength", 0.0))
        dyn_awb_str = float(noise_cfg.get("usb_cam_dynamic_awb_strength", 0.0))
        wb_raw = noise_cfg.get("usb_cam_wb_gains")
        wb_gains = None
        if isinstance(wb_raw, (list, tuple)) and len(wb_raw) == 3:
            wb_arr = np.array([float(wb_raw[0]), float(wb_raw[1]), float(wb_raw[2])], dtype=np.float32)
            if np.any(np.abs(wb_arr - 1.0) > 1e-4):
                wb_gains = wb_arr
        ccm_raw = noise_cfg.get("usb_cam_ccm")
        ccm_mat = None
        if isinstance(ccm_raw, (list, tuple)):
            try:
                ccm_arr = np.asarray(ccm_raw, dtype=np.float32).reshape(3, 3)
                if np.any(np.abs(ccm_arr - np.eye(3, dtype=np.float32)) > 1e-4):
                    ccm_mat = ccm_arr
            except Exception:
                ccm_mat = None
        bl_raw = noise_cfg.get("usb_cam_black_lift_rgb")
        black_lift = None
        if isinstance(bl_raw, (list, tuple)) and len(bl_raw) == 3:
            bl_arr = np.array([float(bl_raw[0]), float(bl_raw[1]), float(bl_raw[2])], dtype=np.float32)
            if np.any(np.abs(bl_arr) > 1e-4):
                black_lift = bl_arr

        ctx["_frame_optics"] = "pinhole"
        dist_maps_wide = ctx.get("dist_maps_wide")
        dist_maps = ctx.get("dist_maps")
        if ctx.get("hd_maps") is not None and img.shape[:2] == (
            HD_RAW_HEIGHT, HD_RAW_WIDTH
        ):
            import cv2
            try:
                img = cv2.remap(img, *ctx["hd_maps"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                ctx["_frame_optics"] = "lens-hd"
            except cv2.error:
                ctx["_frame_optics"] = "remap-failed"
                y, x = (HD_RAW_HEIGHT - FP_HD_HEIGHT) // 2, (HD_RAW_WIDTH - FP_HD_WIDTH) // 2
                img = img[y:y + FP_HD_HEIGHT, x:x + FP_HD_WIDTH]
        elif (
            dist_maps_wide is not None
            and img.shape[0] == FP_HEIGHT + 2 * DISTORT_OVERSCAN_Y
            and img.shape[1] == FP_WIDTH + 2 * DISTORT_OVERSCAN_X
        ):
            try:
                import cv2  # type: ignore

                img = cv2.remap(
                    img,
                    dist_maps_wide[0],
                    dist_maps_wide[1],
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                ctx["_frame_optics"] = "lens-native"
            except Exception:
                ctx["_frame_optics"] = "remap-failed"
                img = img[
                    DISTORT_OVERSCAN_Y : DISTORT_OVERSCAN_Y + FP_HEIGHT,
                    DISTORT_OVERSCAN_X : DISTORT_OVERSCAN_X + FP_WIDTH,
                ]
        elif dist_maps is not None and img.shape[0] == FP_HEIGHT and img.shape[1] == FP_WIDTH:
            try:
                import cv2  # type: ignore

                img = cv2.remap(
                    img,
                    dist_maps[0],
                    dist_maps[1],
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                ctx["_frame_optics"] = "lens-native"
            except Exception:
                ctx["_frame_optics"] = "remap-failed"

        has_isp = (
            abs(brightness_bias) > 1e-4
            or abs(gamma - 1.0) > 1e-4
            or abs(contrast - 1.0) > 1e-4
            or abs(s_curve) > 1e-4
            or abs(saturation - 1.0) > 1e-4
            or wb_gains is not None
            or ccm_mat is not None
            or black_lift is not None
            or lens_blur_sigma > 1e-4
            or near_defocus_sigma > 1e-4
            or usb_luma_noise > 1e-4
            or usb_chroma_noise > 1e-4
            or (40 <= usb_jpeg_q < 100)
            or dyn_ae_str > 1e-4
            or dyn_awb_str > 1e-4
        )
        if ep_gain is None and ep_grain is None and not has_isp:
            return img

        out = img.astype(np.float32)
        if ep_gain is not None:
            out = out * ep_gain[None, None, :]
        if wb_gains is not None:
            out = out * wb_gains[None, None, :]
        if dyn_ae_str > 1e-4 or dyn_awb_str > 1e-4:
            # Simulates cheap UVC webcam dynamic Auto-Exposure & Auto-White-Balance reacting when dark arm enters FOV
            sample = out[::4, ::4, :]
            mr = float(sample[:, :, 0].mean())
            mg = float(sample[:, :, 1].mean())
            mb = float(sample[:, :, 2].mean())
            cur_luma = max(12.0, 0.299 * mr + 0.587 * mg + 0.114 * mb)
            ref_luma = ctx.get("_usb_ae_ref_luma")
            ref_rgb = ctx.get("_usb_awb_ref_rgb")
            arm_z_cmd = float((ctx.get("arm_cmd_xyz") or [250.0, 0.0, 130.0])[2])
            if ref_luma is None or ref_rgb is None or (arm_z_cmd >= 115.0 and cur_luma > float(ref_luma) + 0.5):
                ref_luma = max(cur_luma, 105.0)
                ref_rgb = (max(10.0, mr), max(10.0, mg), max(10.0, mb))
                ctx["_usb_ae_ref_luma"] = ref_luma
                ctx["_usb_awb_ref_rgb"] = ref_rgb
            ae_gain = 1.0
            if dyn_ae_str > 1e-4:
                ratio = float(ref_luma) / max(24.0, cur_luma)
                ae_gain = _clamp(1.0 + dyn_ae_str * (ratio - 1.0), 0.82, 1.32)
            awb_g = np.array([1.0, 1.0, 1.0], dtype=np.float32)
            if dyn_awb_str > 1e-4:
                rr, rg, rb = ref_rgb
                rl = max(12.0, 0.299 * rr + 0.587 * rg + 0.114 * rb)
                cr_ref, cb_ref = rr / rl, rb / rl
                cr_cur, cb_cur = mr / cur_luma, mb / cur_luma
                dr = _clamp((cr_ref / max(0.25, cr_cur) - 1.0) * 1.4 - 0.52 * (ae_gain - 1.0), -0.18, 0.18)
                db = _clamp((cb_ref / max(0.25, cb_cur) - 1.0) * 1.4 + 0.54 * (ae_gain - 1.0), -0.18, 0.18)
                g_r = 1.0 + dyn_awb_str * dr
                g_b = 1.0 + dyn_awb_str * db
                g_norm = max(0.5, 0.299 * g_r + 0.587 + 0.114 * g_b)
                awb_g = np.array([g_r / g_norm, 1.0 / g_norm, g_b / g_norm], dtype=np.float32)
            out = np.clip(out * (np.float32(ae_gain) * awb_g[None, None, :]), 0.0, 255.0)
            ctx["_usb_ae_last_meta"] = {
                "ae_gain": round(float(ae_gain), 4),
                "awb_gains": [round(float(v), 4) for v in awb_g],
                "raw_luma": round(float(cur_luma), 2),
                "ref_luma": round(float(ref_luma), 2),
            }
        if abs(brightness_bias) > 1e-4:
            # Simulates factory usb_cam V4L2 brightness=+50 lift & highlight washout on sunlit targets
            gain_b = 1.0 + 0.0042 * brightness_bias
            out = out * gain_b + 0.92 * brightness_bias
        if ccm_mat is not None:
            # 3x3 USB camera sensor Color Correction Matrix (FPV robot_cam only)
            out = np.clip(out @ ccm_mat.T, 0.0, 255.0)

        if abs(gamma - 1.0) > 1e-4 or abs(contrast - 1.0) > 1e-4 or abs(s_curve) > 1e-4:
            # Cached 256-entry 1D tone LUT (~0.25 ms vs ~25 ms per-pixel exp/pow!)
            tone_key = (round(gamma, 4), round(contrast, 4), round(s_curve, 4))
            lut = ctx.get("_usb_tone_lut") if ctx.get("_usb_tone_key") == tone_key else None
            if lut is None:
                x_l = np.linspace(0.0, 1.0, 256, dtype=np.float32)
                if abs(gamma - 1.0) > 1e-4:
                    x_l = np.power(x_l, np.float32(1.0 / max(0.2, gamma)))
                if abs(contrast - 1.0) > 1e-4:
                    x_l = np.clip(0.5 + (x_l - 0.5) * np.float32(contrast), 0.0, 1.0)
                if abs(s_curve) > 1e-4:
                    a = np.float32(4.0 * abs(s_curve))
                    sig_0 = 1.0 / (1.0 + math.exp(0.5 * float(a)))
                    sig_1 = 1.0 / (1.0 + math.exp(-0.5 * float(a)))
                    denom = max(1e-6, sig_1 - sig_0)
                    sig_x = 1.0 / (1.0 + np.exp(-a * (x_l - np.float32(0.5))))
                    y_sig = (sig_x - np.float32(sig_0)) * np.float32(1.0 / denom)
                    x_l = np.clip(y_sig if s_curve > 0.0 else (np.float32(2.0) * x_l - y_sig), 0.0, 1.0)
                lut = (x_l * np.float32(255.0)).astype(np.float32)
                ctx["_usb_tone_key"] = tone_key
                ctx["_usb_tone_lut"] = lut
            out = lut[np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)]
        if black_lift is not None:
            # USB camera sensor dark-level pedestal lift (FPV robot_cam only)
            out = np.clip(out + black_lift[None, None, :], 0.0, 255.0)

        if abs(saturation - 1.0) > 1e-4:
            luma = (
                np.float32(0.299) * out[:, :, 0]
                + np.float32(0.587) * out[:, :, 1]
                + np.float32(0.114) * out[:, :, 2]
            )[:, :, None]
            out = np.clip(luma + (out - luma) * np.float32(saturation), 0.0, 255.0)

        # Lightweight (<0.6 ms) frosted silicone cup subsurface translucency + near-field optical defocus (FPV only)
        is_c55_ee = str(((ctx.get("cfg") or {}).get("car") or {}).get("end_effector_style", "legacy")) == "c55_real_acrylic"
        if is_c55_ee or near_defocus_sigma > 1e-4:
            out = self._apply_c55_frosted_cup_sss(
                ctx, out, apply_sss=is_c55_ee, near_defocus_sigma=near_defocus_sigma
            )

        # Optional UVC fixed-focus lens gentle softening + 4:2:2 chroma softening (FPV only, ~0.8 ms)
        if lens_blur_sigma > 1e-4:
            try:
                import cv2  # type: ignore

                s_scale = float(out.shape[1]) / float(FP_WIDTH)
                sig_l = max(0.15, lens_blur_sigma * s_scale)
                out_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)
                out_u8 = cv2.GaussianBlur(out_u8, (0, 0), sigmaX=sig_l, sigmaY=sig_l, borderType=cv2.BORDER_REPLICATE)
                # Fast YUV 4:2:2 horizontal chroma softening typical of UVC webcams
                ycrcb = cv2.cvtColor(out_u8, cv2.COLOR_RGB2YCrCb)
                sig_c = max(0.65, 1.45 * sig_l)
                ycrcb[:, :, 1] = cv2.GaussianBlur(ycrcb[:, :, 1], (0, 0), sigmaX=sig_c, sigmaY=sig_c, borderType=cv2.BORDER_REPLICATE)
                ycrcb[:, :, 2] = cv2.GaussianBlur(ycrcb[:, :, 2], (0, 0), sigmaX=sig_c, sigmaY=sig_c, borderType=cv2.BORDER_REPLICATE)
                out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB).astype(np.float32)
            except Exception:
                pass

        if ep_grain is not None and ep_grain.shape == out.shape:
            out = out + ep_grain

        # Optional realistic CMOS luma + chroma sensor micro-noise (zero-copy padded buffer slice -> ~0.2 ms!)
        if usb_luma_noise > 1e-4 or usb_chroma_noise > 1e-4:
            n_key = (round(usb_luma_noise, 3), round(usb_chroma_noise, 3))
            n_pad = ctx.get("_usb_noise_pad") if ctx.get("_usb_noise_key") == n_key else None
            if n_pad is None:
                n_rng = np.random.default_rng(int(((ctx.get("cfg") or {}).get("seed") or 2026)) + 7919)
                ph, pw = FP_HEIGHT + 64, FP_WIDTH + 64
                n_pad = np.zeros((ph, pw, 3), dtype=np.float32)
                if usb_luma_noise > 1e-4:
                    n_pad += np.float32(usb_luma_noise) * n_rng.normal(0.0, 1.0, size=(ph, pw, 1)).astype(np.float32)
                if usb_chroma_noise > 1e-4:
                    dr = n_rng.normal(0.0, 1.0, size=(ph, pw)).astype(np.float32)
                    db = n_rng.normal(0.0, 1.0, size=(ph, pw)).astype(np.float32)
                    dg = -(0.299 * dr + 0.114 * db) * (1.0 / 0.587)
                    n_pad += np.float32(usb_chroma_noise) * np.stack([dr, dg, db], axis=2)
                ctx["_usb_noise_key"] = n_key
                ctx["_usb_noise_pad"] = n_pad
            seq_idx = int(getattr(self, "_frame_seq", 0))
            oy = (seq_idx * 17) % 64
            ox = (seq_idx * 29) % 64
            noise_slice = n_pad[oy : oy + FP_HEIGHT, ox : ox + FP_WIDTH]
            if out.shape[0] == FP_HEIGHT and out.shape[1] == FP_WIDTH:
                out = out + noise_slice
            else:
                try:
                    import cv2  # type: ignore

                    out = out + cv2.resize(noise_slice, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)
                except Exception:
                    pass

        res_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)
        if 40 <= usb_jpeg_q < 100:
            try:
                import cv2  # type: ignore

                ok_enc, enc = cv2.imencode(".jpg", res_u8[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), int(usb_jpeg_q)])
                if ok_enc:
                    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                    if dec is not None and dec.shape == res_u8.shape:
                        res_u8 = dec[:, :, ::-1]
            except Exception:
                pass
        return res_u8

    def _apply_c55_frosted_cup_sss(self, ctx, out_f32, apply_sss=True, near_defocus_sigma=0.0):
        """Sub-millisecond localized frosted silicone subsurface scattering + near-field optical cup defocus (zero cheat, FPV only)."""
        try:
            data = ctx.get("data")
            ids = ctx.get("ids") or {}
            cup_sid = int(ids.get("cup_site_id", -1))
            nut_sid = int(ids.get("nut_site_id", -1))
            if data is None or cup_sid < 0 or nut_sid < 0:
                return out_f32
            cup_uv, _ = self._project_world_point_uv(ctx, data.site_xpos[cup_sid])
            nut_uv, _ = self._project_world_point_uv(ctx, data.site_xpos[nut_sid])
            if cup_uv is None or nut_uv is None:
                return out_f32
            H, W = out_f32.shape[:2]
            sx = W / float(FP_WIDTH)
            sy = H / float(FP_HEIGHT)
            cu, cv = float(cup_uv[0]) * sx, float(cup_uv[1]) * sy
            nu, nv = float(nut_uv[0]) * sx, float(nut_uv[1]) * sy
            h_cup = max(10.0 * sy, cv - nv)
            # Skip if cup is outside image frame
            if cv < 4 or nv > H - 4 or cu < -40 * sx or cu > W + 40 * sx:
                return out_f32
            rx_lip = max(14.0 * sx, 0.85 * h_cup)

            if apply_sss:
                # Tight bell-cup ROI from just below nut_bottom down to slightly below cup_mouth
                y0 = max(0, int(round(nv + 0.10 * h_cup)))
                y1 = min(H, int(round(cv + 0.24 * h_cup)))
                x0 = max(0, int(round(min(cu, nu) - 1.35 * rx_lip)))
                x1 = min(W, int(round(max(cu, nu) + 1.35 * rx_lip)))
                if y1 - y0 >= 6 and x1 - x0 >= 6:
                    # Sample ambient transmitted background color from a narrow band immediately below & beside the cup skirt
                    sy0 = min(H - 1, int(round(cv + 0.16 * h_cup)))
                    sy1 = min(H, int(round(cv + 0.55 * h_cup)))
                    sx0 = max(0, int(round(cu - 1.15 * rx_lip)))
                    sx1 = min(W, int(round(cu + 1.15 * rx_lip)))
                    if sy1 > sy0 + 2 and sx1 > sx0 + 4:
                        bg_patch = out_f32[sy0:sy1, sx0:sx1]
                        bg_tint = np.median(bg_patch.reshape(-1, 3), axis=0).astype(np.float32)
                    else:
                        bg_tint = np.array([210.0, 178.0, 152.0], dtype=np.float32)

                    roi = out_f32[y0:y1, x0:x1]
                    yy = np.arange(y0, y1, dtype=np.float32)[:, None]
                    xx = np.arange(x0, x1, dtype=np.float32)[None, :]
                    t_y = np.clip((yy - nv) / max(1.0, h_cup), 0.0, 1.25)
                    cx_y = nu + (cu - nu) * np.clip(t_y, 0.0, 1.0)
                    hw_y = rx_lip * (0.44 + 0.62 * np.clip(t_y, 0.0, 1.0) ** 1.15)
                    dx_n = np.abs(xx - cx_y) / np.maximum(4.0, hw_y)
                    env_x = np.clip((1.05 - dx_n) / 0.25, 0.0, 1.0)
                    env_top = np.clip((yy - (nv + 0.14 * h_cup)) / max(2.0, 0.14 * h_cup), 0.0, 1.0)
                    env_bot = np.clip(((cv + 0.18 * h_cup) - yy) / max(2.0, 0.18 * h_cup), 0.0, 1.0)
                    bell_w = env_x * env_top * env_bot

                    luma = 0.299 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 2]
                    chroma = np.max(roi, axis=2) - np.min(roi, axis=2)
                    silicone_gate = np.clip((luma - 54.0) / 36.0, 0.0, 1.0) * np.clip((108.0 - chroma) / 48.0, 0.0, 1.0)
                    alpha = (0.68 * bell_w * silicone_gate)[:, :, None]

                    milky = np.array([248.0, 245.0, 240.0], dtype=np.float32)
                    rim_boost = (0.28 + 0.34 * np.clip(t_y, 0.0, 1.0))[:, :, None]
                    sss_col = (1.0 - rim_boost) * milky[None, None, :] + rim_boost * np.clip(bg_tint * 1.15, 65.0, 255.0)[None, None, :]
                    out_f32[y0:y1, x0:x1] = roi * (1.0 - alpha) + sss_col * alpha

            # Near-field fixed-focus depth-of-field bokeh on close-up translucent suction cup (~10-15cm from lens)
            # + gentler near-field softening on close-up upper wrist bracket while preserving nut_bottom_site seam crispness!
            if near_defocus_sigma > 1e-4:
                import cv2  # type: ignore

                sig_d = max(0.35, float(near_defocus_sigma) * sx)
                pad = max(4, int(round(3.0 * sig_d)))
                # 1. Translucent frosted silicone bell cup (full neck + belly + lip edge creamy optical bokeh)
                dy0 = max(0, int(round(nv + 0.03 * h_cup)) - pad)
                dy1 = min(H, int(round(cv + 0.38 * h_cup)) + pad)
                dx0 = max(0, int(round(min(cu, nu) - 1.55 * rx_lip)) - pad)
                dx1 = min(W, int(round(max(cu, nu) + 1.55 * rx_lip)) + pad)
                if dy1 - dy0 >= 8 and dx1 - dx0 >= 8:
                    sub = out_f32[dy0:dy1, dx0:dx1]
                    blurred = cv2.GaussianBlur(sub, (0, 0), sigmaX=sig_d, sigmaY=sig_d, borderType=cv2.BORDER_REPLICATE)
                    yy_d = np.arange(dy0, dy1, dtype=np.float32)[:, None]
                    xx_d = np.arange(dx0, dx1, dtype=np.float32)[None, :]
                    ty_d = np.clip((yy_d - nv) / max(1.0, h_cup), 0.0, 1.35)
                    cx_d = nu + (cu - nu) * np.clip(ty_d, 0.0, 1.0)
                    hw_d = rx_lip * (0.56 + 0.72 * np.clip(ty_d, 0.0, 1.0) ** 1.05)
                    dn_x = np.abs(xx_d - cx_d) / np.maximum(4.0, hw_d)
                    wx = np.clip((1.20 - dn_x) / 0.40, 0.0, 1.0)
                    wt = np.clip((yy_d - (nv + 0.04 * h_cup)) / max(2.0, 0.14 * h_cup), 0.0, 1.0)
                    wb = np.clip(((cv + 0.32 * h_cup) - yy_d) / max(2.0, 0.28 * h_cup), 0.0, 1.0)
                    w_def = (0.90 * wx * wt * wb)[:, :, None]
                    out_f32[dy0:dy1, dx0:dx1] = sub * (1.0 - w_def) + blurred * w_def

                # 2. Gentler near-field defocus on close-up upper wrist bracket/spring above nut (leaves nut_bottom_site crisp!)
                wy0 = max(0, int(round(nv - 3.6 * h_cup)))
                wy1 = max(0, int(round(nv - 0.22 * h_cup)))
                wx0 = max(0, int(round(nu - 2.3 * rx_lip)))
                wx1 = min(W, int(round(nu + 2.3 * rx_lip)))
                if wy1 - wy0 >= 10 and wx1 - wx0 >= 10:
                    sig_w = max(0.35, 0.58 * sig_d)
                    w_sub = out_f32[wy0:wy1, wx0:wx1]
                    w_blur = cv2.GaussianBlur(w_sub, (0, 0), sigmaX=sig_w, sigmaY=sig_w, borderType=cv2.BORDER_REPLICATE)
                    yy_w = np.arange(wy0, wy1, dtype=np.float32)[:, None]
                    xx_w = np.arange(wx0, wx1, dtype=np.float32)[None, :]
                    wx_m = np.clip((1.0 - np.abs(xx_w - nu) / max(8.0, 2.2 * rx_lip)) / 0.30, 0.0, 1.0)
                    wb_m = np.clip(((nv - 0.22 * h_cup) - yy_w) / max(4.0, 0.55 * h_cup), 0.0, 1.0)
                    w_blend = (0.72 * wx_m * wb_m)[:, :, None]
                    out_f32[wy0:wy1, wx0:wx1] = w_sub * (1.0 - w_blend) + w_blur * w_blend
            return out_f32
        except Exception:
            return out_f32

    def _sync_tp_camera(self, ctx):
        data = ctx["data"]
        car_qpos = ctx["ids"]["car_qpos"]
        mjv_cam = ctx["mjv_cam"]
        mjv_cam.azimuth = float(self._orbit["azimuth"])
        mjv_cam.elevation = float(self._orbit["elevation"])
        mjv_cam.distance = float(self._orbit["distance"])
        lx, ly, lz = self._orbit["lookat"]
        if self._orbit["follow_car"]:
            lx += float(data.qpos[car_qpos[0]])
            ly += float(data.qpos[car_qpos[1]])
        mjv_cam.lookat[:] = [lx, ly, lz]
        return mjv_cam

    def _render_tp_only(self, ctx, interactive=False):
        """Fast 3rd-person-only full 1280x960 4x MSAA render path for silky interactive orbit/pan/zoom."""
        model = ctx["model"]
        data = ctx["data"]
        renderer = ctx["_renderer"]
        mjv_cam = self._sync_tp_camera(ctx)
        rgb_tp = renderer.render_tp(model, data, mjv_cam, ctx["opt_tp"])
        if interactive:
            tp_jpg_bytes = _encode_jpg(rgb_tp, quality=84, subsampling=2)
        else:
            tp_jpg_bytes = _encode_jpg(rgb_tp, quality=93, subsampling=0)
        now = time.monotonic()
        with self._lock:
            self._frame_tp_jpg = tp_jpg_bytes
            self._frame_tp_rgb = rgb_tp
            if isinstance(self._state, dict):
                self._state["camera_orbit"] = copy.deepcopy(self._orbit)
        if interactive:
            self._last_orbit_interactive_t = now
            self._tp_needs_hq_restore = True
        else:
            self._tp_needs_hq_restore = False

    def _render_and_publish(self, ctx, fps, force_perceive=False, skip_fp_hd=False, skip_tp=False):
        model = ctx["model"]
        data = ctx["data"]
        renderer = ctx["_renderer"]
        now = time.monotonic()

        # 1st-person robot camera (640x480 calibrated RGB cached; overscan render eliminates distortion edge clamping)
        if ctx.get("dist_maps_wide") is not None and int(ctx.get("cam_wide_id", -1)) >= 0:
            raw_fp = renderer.render_fp_wide(
                model,
                data,
                ctx["opt_fp"],
                ctx["cam_wide_id"],
                FP_WIDTH + 2 * DISTORT_OVERSCAN_X,
                FP_HEIGHT + 2 * DISTORT_OVERSCAN_Y,
            )
        else:
            raw_fp = renderer.render_fp(model, data, ctx["opt_fp"])
        rgb_fp = self._apply_camera_realism(ctx, raw_fp)
        native_optics = "remap-failed" if ctx["map_failed"] else ctx["_frame_optics"]
        native_camera = "robot_cam_wide" if raw_fp.shape[1] != FP_WIDTH else "robot_cam"

        # HD Web UI 1st-person view (1280x960 in GUI mode; skipped in --headless or idle interactive orbit drag)
        rgb_fp_hd = None
        fp_jpg_bytes = None
        if not self._headless:
            if not (skip_fp_hd and self._frame_fp_jpg):
                if ctx["hd_maps"] is not None:
                    hd_raw = renderer.render_fp_wide(
                        model, data, ctx["opt_fp"], ctx["cam_wide_id"],
                        HD_RAW_WIDTH, HD_RAW_HEIGHT)
                else:
                    hd_raw = renderer.render_fp_hd(model, data, ctx["opt_fp"])
                rgb_fp_hd = self._apply_camera_realism(ctx, hd_raw)
                fp_jpg_bytes = _encode_jpg(rgb_fp_hd, quality=93, subsampling=0)
        else:
            fp_jpg_bytes = _encode_jpg(rgb_fp, quality=93, subsampling=0)

        # 3rd-person HD orbit camera (1280x960; skipped in --headless unless requested, or if fast-path just rendered)
        rgb_tp = None
        tp_jpg_bytes = None
        if (not skip_tp) and ((not self._headless) or self._tp_render_requested):
            mjv_cam = self._sync_tp_camera(ctx)
            rgb_tp = renderer.render_tp(model, data, mjv_cam, ctx["opt_tp"])
            if self._tp_needs_hq_restore and (now - self._last_orbit_interactive_t) < 0.18:
                tp_jpg_bytes = _encode_jpg(rgb_tp, quality=84, subsampling=2)
            else:
                tp_jpg_bytes = _encode_jpg(rgb_tp, quality=93, subsampling=0)
                self._tp_needs_hq_restore = False

        # Build live state, anti-cheat agent observation, and judge eval snapshots
        ids = ctx["ids"]
        car_qpos = ids["car_qpos"]
        car_x, car_y, car_yaw = (float(v) for v in data.qpos[car_qpos])
        arm_scale = (ctx["cfg"].get("car") or {}).get("arm_scale")
        arm_actual = local_m_to_arm_cmd(self._cup_local_m(ctx), arm_scale=arm_scale)
        arm_moving = bool(
            np.linalg.norm(ctx["arm_goal_m"] - ctx["arm_curr_m"]) > 1e-4
            or np.linalg.norm(data.qvel[ids["arm_motion_dof"]]) > 0.02
        )
        us_m = self._measure_ultrasonic_m(ctx)
        cup_obs = self._compute_cup_observation(ctx)
        c55_pick_truth = self._compute_c55_pick_truth(ctx)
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
                "movable": bool(t.get("movable", False)),
                "pos_m": list(t["pos_m"]),
                "init_pos_m": list(t.get("init_pos_m", t["pos_m"])),
                "size_mm": list(t["size_mm"]),
                "yaw_deg": float(t["yaw_deg"]),
                "disp_mm": float(t.get("disp_mm", 0.0)),
                "tilt_deg": float(t.get("tilt_deg", 0.0)),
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

        er = ctx["cfg"].get("eval_rules") or DEFAULT_EVAL_RULES
        with self._lock:
            ep_obs_cnt = int(self._ep_observe_count)
            ep_act_cnt = int(self._ep_action_count)
            ep_wall_s = round(self._current_wall_time_locked(), 3)
            ep_term = bool(self._ep_terminated or ctx["eval"]["terminated"])
            ep_fail = self._ep_failed_reason or ctx["eval"]["failed_reason"]
            ep_dir = self._recorder.episode_dir
        ep_total_calls = ep_obs_cnt + ep_act_cnt

        arm_cmd_snap = [round(float(v), 2) for v in ctx["arm_cmd_xyz"]]
        arm_actual_snap = [round(float(v), 2) for v in arm_actual]

        state_snap = {
            "odom": odom_snap,
            "arm_cmd_xyz": arm_cmd_snap,
            "arm_actual_xyz": arm_actual_snap,
            "arm_moving": arm_moving,
            "stalled": bool(ctx.get("arm_stalled", False)),
            "stall_reason": ctx.get("arm_stall_reason"),
            "accepted_by_firmware": bool(ctx.get("last_fw_accepted", True)),
            "dropped_reason": ctx.get("last_fw_dropped_reason"),
            "near_deadzone_active": bool(ctx.get("near_deadzone_active", False)),
            "pump_on": bool(ctx["pump_on"]),
            "attached_block": ctx["attached_block"],
            "ultrasonic_m": us_m,
            "sim_time_s": sim_time_s,
            "wall_time_s": ep_wall_s,
            "action_count": ep_act_cnt,
            "observe_count": ep_obs_cnt,
            "total_calls": ep_total_calls,
            "collision_count": int(ctx.get("collision_count", 0)),
            "chassis_block_hits": int(ctx["eval"].get("chassis_block_hits", 0)),
            "oob_count": int(ctx.get("oob_count", 0)),
            "seed": int(self._seed),
            "tag": self._tag,
            "recording": bool(self._recorder.enabled),
            "episode_dir": ep_dir,
            "cup_observation": cup_obs,
            "c55_pick_truth": c55_pick_truth,
            "perceive_cup": perceive_cup,
            "blocks": blocks_state,
            "targets": targets_state,
            "scene_config": copy.deepcopy(ctx["cfg"]),
            "camera_orbit": copy.deepcopy(self._orbit),
            "fps": round(float(fps), 1),
            "presets": list(PRESETS.keys()),
            "benchmark_tasks": list(BENCHMARK_TASKS),
        }

        ep_max_calls = int(er.get("max_calls", 64))
        ep_remaining_calls = max(0, ep_max_calls - ep_total_calls)
        ep_max_wall_s = round(float(er.get("max_wall_s", 600.0)), 1)
        ep_remaining_wall_s = round(max(0.0, ep_max_wall_s - ep_wall_s), 2)
        obs_stalled = bool(ctx.get("arm_stalled", False)) if self._expose_tactile_stall else bool(ctx.get("arm_hard_stalled", False))
        obs_stall_reason = ctx.get("arm_stall_reason") if obs_stalled else None
        agent_obs = {
            "arm_cmd_xyz": arm_cmd_snap,
            "arm_actual_xyz": arm_actual_snap if self._expose_tactile_stall else arm_cmd_snap,
            "pump_on": bool(ctx["pump_on"]),
            "ultrasonic_m": us_m,
            "sim_time_s": sim_time_s,
            "action_count": ep_act_cnt,
            "total_calls": ep_total_calls,
            "max_calls": ep_max_calls,
            "remaining_calls": ep_remaining_calls,
            "wall_time_s": round(ep_wall_s, 2),
            "max_wall_s": ep_max_wall_s,
            "remaining_wall_s": ep_remaining_wall_s,
            "stalled": obs_stalled,
            "stall_reason": obs_stall_reason,
        }
        if self._expose_vacuum_sensor:
            agent_obs["vacuum_sealed"] = bool(ctx["attached_block"] is not None)

        ev = ctx["eval"]
        strict_score = 100 if (ev["success"] and not ep_term) else 0
        spl_score = float(ev["spl_score"]) if (ev["success"] and not ep_term) else 0.0
        eval_snap = {
            "task": ev["task"],
            "preset": ctx["cfg"].get("preset", "custom"),
            "seed": int(self._seed),
            "tag": self._tag,
            "terminated": ep_term,
            "failed_reason": ep_fail,
            "success": bool(ev["success"] and not ep_term),
            "strict_score": int(strict_score),
            "spl_score": round(spl_score, 4),
            "diagnostic_stage_score": int(ev["stage_score"]),
            "stage_score": int(ev["stage_score"]),
            "total_calls": int(ep_total_calls),
            "observe_count": int(ep_obs_cnt),
            "action_count": int(ep_act_cnt),
            "max_calls": int(er.get("max_calls", 64)),
            "wall_time_s": ep_wall_s,
            "max_wall_s": float(er.get("max_wall_s", 600.0)),
            "n_opt": int(er.get("n_opt", 20)),
            "sim_time_s": sim_time_s,
            "collision_count": int(ctx.get("collision_count", 0)),
            "chassis_block_hits": int(ev.get("chassis_block_hits", 0)),
            "oob_count": int(ctx.get("oob_count", 0)),
            "episode_dir": ep_dir,
            "recording": bool(self._recorder.enabled),
            "eval_rules": copy.deepcopy(er),
            "stage_detail": {
                "reached_approach": bool(ev["reached_approach"]),
                "cup_aligned_contact": bool(ev["cup_aligned_contact"]),
                "lifted_40mm": bool(ev["lifted_40mm"]),
                "hold_time_s": round(float(ev["hold_time_s"]), 3),
                "settle_time_s": round(float(ev["settle_time_s"]), 3),
                "placed_or_stacked": bool(ev["placed_or_stacked"]),
                "l6_red_placed": bool(ev.get("l6_red_placed", False)),
                "l6_yellow_placed": bool(ev.get("l6_yellow_placed", False)),
                "reason": ep_fail if ep_term else ev["reason"],
            },
            "blocks": blocks_state,
            "targets": targets_state,
            "odom": odom_snap,
            "attached_block": ctx["attached_block"],
            "pump_on": bool(ctx["pump_on"]),
            "expose_vacuum_sensor": bool(self._expose_vacuum_sensor),
            "expose_tactile_stall": bool(self._expose_tactile_stall),
        }
        state_snap["eval"] = {
            "task": eval_snap["task"],
            "terminated": eval_snap["terminated"],
            "failed_reason": eval_snap["failed_reason"],
            "success": eval_snap["success"],
            "strict_score": eval_snap["strict_score"],
            "spl_score": eval_snap["spl_score"],
            "diagnostic_stage_score": eval_snap["diagnostic_stage_score"],
            "total_calls": eval_snap["total_calls"],
            "max_calls": eval_snap["max_calls"],
            "wall_time_s": eval_snap["wall_time_s"],
            "max_wall_s": eval_snap["max_wall_s"],
            "n_opt": eval_snap["n_opt"],
        }

        ts = time.monotonic()
        with self._lock:
            self._frame_seq += 1
            seq = self._frame_seq
            self._frame_ts = ts
            self._frame_fp_rgb = rgb_fp
            self._native_meta = dict(
                seq=seq, ts=ts, sim_s=float(data.time), source="native", camera=native_camera,
                width=FP_WIDTH, height=FP_HEIGHT, optics=native_optics)
            if fp_jpg_bytes is not None:
                # An orbit-only update can leave the viewer on an earlier frame.
                if self._headless:
                    self._viewer_meta = dict(self._native_meta, source="headless-native")
                else:
                    wide = ctx["hd_maps"] is not None
                    self._viewer_meta = dict(
                        self._native_meta, width=FP_HD_WIDTH, height=FP_HD_HEIGHT,
                        source="gui-hd" if wide or not self._hd_lens else "gui-hd-no-map",
                        camera="robot_cam_wide" if wide else "robot_cam", optics=ctx["_frame_optics"])
                self._frame_fp_jpg = fp_jpg_bytes
                self._frame_fp_hd_rgb = rgb_fp_hd
            if tp_jpg_bytes is not None:
                self._frame_tp_jpg = tp_jpg_bytes
                self._frame_tp_rgb = rgb_tp
            state_snap["frame_seq"] = seq
            self._state = state_snap
            self._agent_obs = agent_obs
            self._eval_status = eval_snap
            self._c55_pick_truth = c55_pick_truth
