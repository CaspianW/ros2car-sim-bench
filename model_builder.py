"""Procedural MuJoCo 4.0 MJCF builder for the official CAD Crobot suction rover and configurable scenes."""
from html import escape
import copy
import xml.etree.ElementTree as ET
import math
from pathlib import Path

import mujoco
import numpy as np

from scene_presets import hex_to_rgb01, normalize_scene_config, resolve_block_poses

# Kinematic & visual constants aligned with Crobot hardware and perceive.py K_640
ARM_X_REF = 250.0
ARM_X_BASE_M = 0.185
ARM_X_SCALE = 0.0010      # 1 arm X unit = 1.0 mm
ARM_Y_SCALE = 0.00055     # 1 arm Y unit = 0.55 mm (+Y moves cup left in image)
ARM_Z_REF = 4.0           # Z=4 sits cup mouth at z=0.0 m (desktop level)
ARM_Z_SCALE = 0.0016      # 1 arm Z unit = 1.6 mm

# Official Crobot XACRO arm kinematics (m) in car_base (base_footprint, tabletop z=0) frame:
#   base_link      = (0, 0, 0.0405)
#   arm_base_link  = (-0.0063708, 0, 0.1355)
#   motor1_link    = (+0.0018694, 0, 0.1925)  [turret yaw origin]
#   motor2_joint   = (+0.017404,  0, +0.040)  relative to motor1_link
#   motor3_joint   = (+0.0090204, 0, +0.14772) relative to motor2_link -> L1 = 0.14800 m
#   end_joint      = (+0.155,     0, -0.039676) relative to motor3_link -> L2 = 0.16000 m
ARM_TURRET_X = 0.00187
ARM_TURRET_Z = 0.1925
ARM_SHOULDER_DX = 0.017404
ARM_SHOULDER_DZ = 0.040
ARM_L1 = math.hypot(0.0090204, 0.14772)      # 0.14800 m
ARM_L2 = math.hypot(0.155, -0.039676)        # 0.16000 m
ARM_M2_MESH_PITCH = math.atan2(0.14772, 0.0090204)   # +1.50980 rad aligns motor2_link along +X
ARM_M3_MESH_PITCH = math.atan2(-0.039676, 0.155)     # -0.25061 rad aligns motor3_link along +X

# End-effector offsets inside arm_ee (cup_mouth_site sits directly at (0, 0, -WRIST_DROP_M))
WRIST_DROP_M = 0.068      # arm_ee origin to cup_mouth_site bottom
WRIST_PIN_DX = -0.030     # end_link.STL (0,0,0) wrist pivot relative to suction cup center axis
WRIST_PIN_DZ = 0.0085     # end_link.STL bottom flange (-0.0405) sits at z=-0.0320 above silver spring

# Double-parallelogram 4-bar linkage geometry offsets (m) in arm_turret (r, z) plane:
#   Shoulder main pivot S = (ARM_SHOULDER_DX, ARM_SHOULDER_DZ)
#   Upper rocker ears: S_top = S + (PAR_SH_TOP_DR, PAR_SH_TOP_DZ), S_mid = S + (PAR_SH_MID_DR, PAR_SH_MID_DZ)
#   Elbow bellcrank stays vertical in turret frame:
#     E_top = E + (PAR_SH_TOP_DR, PAR_SH_TOP_DZ), E_mid = E + (PAR_SH_MID_DR, PAR_SH_MID_DZ)
#     E_front = E + (PAR_FRONT_DR, PAR_FRONT_DZ)
#   Wrist front ear on cad_end_link: W_front = W + (PAR_FRONT_DR, PAR_FRONT_DZ)
PAR_SH_TOP_DR = -0.022
PAR_SH_TOP_DZ = 0.0355
PAR_SH_MID_DR = -0.013
PAR_SH_MID_DZ = 0.0210
PAR_FRONT_DR = 0.052     # Matches real CAD front clevis pin lobe on end_link.STL (+52 mm ahead of wrist pin W)
PAR_FRONT_DZ = 0.000
PAR_UPPER_Y = 0.0285     # Outside cad_motor2 (+/-26.3 mm shoulder cheek) for unobstructed parallel upper rods
PAR_BELL_Y = 0.0240      # Outside cad_motor2 (+21.0 mm elbow boss) for clean vertical elbow bellcrank truss
PAR_FORE_Y = 0.0195      # Outside end_link (+/-15 mm front lobe) & inside elbow bellcrank (+/-24 mm)

# c55_real_acrylic exact closed asymmetric double-parallelogram geometry (m) in arm_turret / arm_ee frames:
#   - Wrist lower rear-heel main hinge W_rear = (-28.5, -25.5 mm) in arm_ee (driven by 2-link IK S -> E -> W_rear)
#   - Wrist upper triangular peak hinge W_peak = (-12.0, -11.5 mm) in arm_ee (W_peak - W_rear = (+16.5, +14.0 mm))
#   - Left (+Y) compact elbow triangle vertices: E, E_peak = E + (+16.5, +14.0 mm), E_rear = E + (-24.0, +21.0 mm)
#   - Left (+Y) parallel links: S_rear -> E_rear (length L1) and E_peak -> W_peak (length L2) — ZERO gap at any pose
#   - Right (-Y) forearm drive: servo horn S -> S_horn (L_crank) & pushrod S_horn -> C_rear (L1) driving crank E -> C_rear
C55_WRIST_PEAK_DX = -0.01200
C55_WRIST_PEAK_DZ = -0.01150
C55_WRIST_REAR_DX = -0.02850
C55_WRIST_REAR_DZ = -0.02550
# C55 visual dimensions in metres. Arm commands and contact geometry stay unchanged.
C55_MEASURED_WRIST_RAISE_M = 0.01150  # 45mm measured span vs baseline 33.5mm
C55_MEASURED_FRONT_DX_M = C55_WRIST_REAR_DX + math.sqrt(0.055**2 - (0.0033)**2)
C55_MEASURED_FRONT_EXT_M = C55_MEASURED_FRONT_DX_M - 0.01850
C55_MEASURED_POST_HALF_M = 0.00400
C55_MEASURED_POST_AF_M = 0.00500
C55_EL_PEAK_DR = C55_WRIST_PEAK_DX - C55_WRIST_REAR_DX    # +0.01650 m
C55_EL_PEAK_DZ = C55_WRIST_PEAK_DZ - C55_WRIST_REAR_DZ    # +0.01400 m
C55_SH_REAR_DR = -0.02400
C55_SH_REAR_DZ = 0.02100
C55_CRANK_LEN = 0.04400
C55_CRANK_UP_RAD = math.radians(8.0)

# Exact non-overlapping Y stack-up (m) matching real c55 photos (01/02/03_arm_*.jpg):
C55_Y_UPPER_MAIN = 0.00770    # Main upper arm double acrylic plates (+/-7.7 mm, inner to main forearm at E)
C55_Y_FORE_MAIN = 0.01080     # Main forearm double acrylic plates (+/-10.8 mm, straddles outside upper arm & wrist)
C55_Y_EL_TRI_L = 0.01420      # Left (+Y) elbow triangular rocker plate & shoulder rear ear (outside left forearm)
C55_Y_PAR_L = 0.01800         # Left (+Y) parallel bars S_rear->E_rear & E_peak->W_peak (outside white nylon spacer!)
C55_Y_R_PUSHROD = -0.01390    # Right (-Y) forearm drive pushrod S_horn->C_rear (outside right crank tail)
C55_Y_R_HORN = -0.01700       # Right (-Y) shoulder servo horn S->S_horn (between pushrod & right 25kg blue servo)
C55_TUBE_SEGMENTS = 32        # Continuous turret -> upper arm -> elbow -> forearm -> wrist fitting silicone tube

CAM_POS_LOCAL = (0.030, 0.0, 0.164)
CAM_VISUAL_POS = (0.075, 0.0, 0.1585)  # Legacy front-mounted USB camera on top deck ahead of arm_base
C55_CAM_POS_LOCAL = (0.0859, 0.0, 0.1550)  # Real c55 ruler-measured optical center & fixed pitch pivot (top deck front 110.9mm - 25.0mm, H=155.0mm)
DISTORT_OVERSCAN_X = 48   # Extra horizontal render margin (px/side) for lens-distortion remap without edge clamping
DISTORT_OVERSCAN_Y = 36   # Extra vertical render margin (px/side) for lens-distortion remap without edge clamping
CAM_FOVY_DEG = 51.69      # Matches K_640 fy=495.424 px at 480px height
US_BUMPER_LOCAL = (0.112, 0.0, 0.050)
US_RAY_ORIGIN_X = 0.040   # Strictly inside chassis_main so ray never starts inside a wall
MIN_TEX_SLOTS = 24        # Stable texture slot pool to reuse MjrContext with zero leak

MESH_DIR = Path(__file__).resolve().parent / "assets" / "meshes"
CAD_MESH_FILES = (
    ("mesh_base_link", "base_link.STL"),
    ("mesh_left_wheel", "left_wheel_link.STL"),
    ("mesh_right_wheel", "right_wheel_link.STL"),
    ("mesh_back_wheel", "back_wheel_link.STL"),
    ("mesh_laser", "laser_link.STL"),
    ("mesh_ultrasonic", "ultrasonic_link.STL"),
    ("mesh_camera", "camera_link.STL"),
    ("mesh_arm_base", "arm_base_link.STL"),
    ("mesh_motor1", "motor1_link.STL"),
    ("mesh_motor2", "motor2_link.STL"),
    ("mesh_motor3", "motor3_link.STL"),
    ("mesh_end_link", "end_link.STL"),
)
_MESH_ASSETS_CACHE = None


def load_mesh_assets():
    """Load official Crobot STL meshes once from local ./assets/meshes/ for CWD-independent MuJoCo loading."""
    global _MESH_ASSETS_CACHE
    if _MESH_ASSETS_CACHE is None:
        assets = {}
        for _, fname in CAD_MESH_FILES:
            fpath = MESH_DIR / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"missing Crobot CAD mesh: {fpath}")
            assets[fname] = fpath.read_bytes()
        _MESH_ASSETS_CACHE = assets
    return _MESH_ASSETS_CACHE


def resolve_arm_scale(arm_scale=None):
    """Return `(x_ref, x_base_m, sx_m, sy_m, sz_m, z_ref, z_drift, z_drift_ref)` in meters/unit."""
    if not isinstance(arm_scale, dict):
        return (ARM_X_REF, ARM_X_BASE_M, ARM_X_SCALE, ARM_Y_SCALE, ARM_Z_SCALE, ARM_Z_REF, 0.0, 31.0)
    sx_mm = float(arm_scale.get("sx_mm_per_unit", ARM_X_SCALE * 1000.0))
    sx_m = sx_mm / 1000.0
    sy_m = sx_m * float(arm_scale.get("sy_ratio", ARM_Y_SCALE / max(1e-9, sx_m)))
    sz_m = sx_m * float(arm_scale.get("sz_ratio", ARM_Z_SCALE / max(1e-9, sx_m)))
    x_ref = float(arm_scale.get("x_ref", ARM_X_REF))
    x_base_m = float(arm_scale.get("x_base_m", ARM_X_BASE_M))
    z_ref = float(arm_scale.get("z_phys_table_cmd", arm_scale.get("z_table_cmd", ARM_Z_REF)))
    z_drift = float(arm_scale.get("arm_z_drift", 0.0))
    z_drift_ref = float(arm_scale.get("z_drift_ref", 31.0))
    return (x_ref, x_base_m, sx_m, sy_m, sz_m, z_ref, z_drift, z_drift_ref)


def arm_cmd_to_local_m(arm_xyz, arm_scale=None):
    x_arm, y_arm, z_arm = (float(v) for v in arm_xyz[:3])
    if not isinstance(arm_scale, dict):
        return (
            ARM_X_BASE_M + ARM_X_SCALE * (x_arm - ARM_X_REF),
            ARM_Y_SCALE * y_arm,
            max(0.0, (z_arm - ARM_Z_REF) * ARM_Z_SCALE),
        )
    x_ref, x_base_m, sx_m, sy_m, sz_m, z_ref, z_drift, z_drift_ref = resolve_arm_scale(arm_scale)
    y_offset_m = float(arm_scale.get("y_offset_m", 0.0))
    x_m = x_base_m + sx_m * ((x_arm - x_ref) + z_drift * (z_arm - z_drift_ref))
    y_m = y_offset_m + sy_m * y_arm
    z_m = max(0.0, (z_arm - z_ref) * sz_m)
    return (x_m, y_m, z_m)


def apply_z_drift_to_local_m(pos_local_m, drift_deg=0.0):
    """Apply real 4-bar linkage Z-descent X coupling (deg) anchored near working mid-height."""
    x_m, y_m, z_m = (float(v) for v in pos_local_m[:3])
    d_deg = float(drift_deg or 0.0)
    if abs(d_deg) > 1e-4:
        z_ref_m = 0.056
        z_eff = min(z_m, 0.100)
        x_m = max(0.06, min(0.31, x_m + math.tan(math.radians(d_deg)) * (z_eff - z_ref_m)))
    return (x_m, y_m, z_m)


def local_m_to_arm_cmd(pos_local_m, arm_scale=None):
    x_m, y_m, z_m = (float(v) for v in pos_local_m[:3])
    if not isinstance(arm_scale, dict):
        return [
            round(ARM_X_REF + (x_m - ARM_X_BASE_M) / ARM_X_SCALE, 2),
            round(y_m / ARM_Y_SCALE, 2),
            round(ARM_Z_REF + z_m / ARM_Z_SCALE, 2),
        ]
    x_ref, x_base_m, sx_m, sy_m, sz_m, z_ref, z_drift, z_drift_ref = resolve_arm_scale(arm_scale)
    y_offset_m = float(arm_scale.get("y_offset_m", 0.0))
    z_cmd = z_ref + z_m / max(1e-9, sz_m)
    x_cmd = x_ref + (x_m - x_base_m) / max(1e-9, sx_m) - z_drift * (z_cmd - z_drift_ref)
    y_cmd = (y_m - y_offset_m) / max(1e-9, sy_m)
    return [round(x_cmd, 2), round(y_cmd, 2), round(z_cmd, 2)]


def arm_rz_to_sh_el(r_w, z_rel, wrist_pin_dx=WRIST_PIN_DX, wrist_pin_dz=WRIST_PIN_DZ):
    """Solve elbow-up 2-link IK `(q_sh, q_el)` connecting shoulder pivot to wrist main hinge."""
    dr = (float(r_w) + float(wrist_pin_dx)) - ARM_SHOULDER_DX
    dz_w = (float(z_rel) + float(wrist_pin_dz)) - ARM_SHOULDER_DZ
    d_min = abs(ARM_L1 - ARM_L2) + 0.002
    d_max = (ARM_L1 + ARM_L2) - 0.002
    d = math.hypot(dr, dz_w)
    if d < d_min and d > 1e-9:
        s = d_min / d
        dr *= s
        dz_w *= s
        d = d_min
    elif d > d_max and d > 1e-9:
        s = d_max / d
        dr *= s
        dz_w *= s
        d = d_max

    cos_el = (d * d - ARM_L1 * ARM_L1 - ARM_L2 * ARM_L2) / (2.0 * ARM_L1 * ARM_L2)
    cos_el = max(-1.0, min(1.0, cos_el))
    q_el = math.acos(cos_el)  # >= 0 (elbow-up bends forearm downward)
    phi = math.atan2(-dz_w, dr)
    alpha = math.atan2(ARM_L2 * math.sin(q_el), ARM_L1 + ARM_L2 * math.cos(q_el))
    q_sh = phi - alpha
    return (q_sh, q_el)


def compute_c55_linkage_keypoints(r_w, z_rel):
    """Return exact closed 4-bar linkage pivot coordinates (r, z) in `arm_turret` frame for `c55_real_acrylic`."""
    r_wf = float(r_w)
    z_rf = float(z_rel)
    q_sh, q_el = arm_rz_to_sh_el(
        r_wf, z_rf, wrist_pin_dx=C55_WRIST_REAR_DX, wrist_pin_dz=C55_WRIST_REAR_DZ
    )
    sr, sz = ARM_SHOULDER_DX, ARM_SHOULDER_DZ
    er = sr + ARM_L1 * math.cos(q_sh)
    ez = sz - ARM_L1 * math.sin(q_sh)
    q_fa = q_sh + q_el
    w_rear_r = er + ARM_L2 * math.cos(q_fa)
    w_rear_z = ez - ARM_L2 * math.sin(q_fa)
    w_peak_r = w_rear_r + C55_EL_PEAK_DR
    w_peak_z = w_rear_z + C55_EL_PEAK_DZ
    e_peak_r = er + C55_EL_PEAK_DR
    e_peak_z = ez + C55_EL_PEAK_DZ
    s_rear_r = sr + C55_SH_REAR_DR
    s_rear_z = sz + C55_SH_REAR_DZ
    e_rear_r = er + C55_SH_REAR_DR
    e_rear_z = ez + C55_SH_REAR_DZ
    q_tail = q_fa - C55_CRANK_UP_RAD
    crank_dr = -C55_CRANK_LEN * math.cos(q_tail)
    crank_dz = C55_CRANK_LEN * math.sin(q_tail)
    c_rear_r = er + crank_dr
    c_rear_z = ez + crank_dz
    s_horn_r = sr + crank_dr
    s_horn_z = sz + crank_dz
    return {
        "q_sh": q_sh,
        "q_el": q_el,
        "q_fa": q_fa,
        "S": (sr, sz),
        "S_rear": (s_rear_r, s_rear_z),
        "S_horn": (s_horn_r, s_horn_z),
        "E": (er, ez),
        "E_peak": (e_peak_r, e_peak_z),
        "E_rear": (e_rear_r, e_rear_z),
        "C_rear": (c_rear_r, c_rear_z),
        "W_rear": (w_rear_r, w_rear_z),
        "W_peak": (w_peak_r, w_peak_z),
        "W_rear_ee": (r_wf + C55_WRIST_REAR_DX, z_rf + C55_WRIST_REAR_DZ),
        "W_peak_ee": (r_wf + C55_WRIST_PEAK_DX, z_rf + C55_WRIST_PEAK_DZ),
        "W_pneu": (r_wf + 0.00400, z_rf - 0.01880),
    }


def arm_local_m_to_turret_rz(pos_local_m):
    """Convert cup_mouth car-local `(x, y, z)` m to workspace-clamped `(q_yaw, r_w, z_rel)`."""
    x_m, y_m, z_m = (float(v) for v in pos_local_m[:3])
    dx_t = x_m - ARM_TURRET_X
    if dx_t < 0.02:
        dx_t = 0.02
    q_yaw = math.atan2(y_m, dx_t)
    r_w = math.hypot(dx_t, y_m)
    z_rel = (z_m + WRIST_DROP_M) - ARM_TURRET_Z

    dr = (r_w + WRIST_PIN_DX) - ARM_SHOULDER_DX
    dz_w = (z_rel + WRIST_PIN_DZ) - ARM_SHOULDER_DZ
    d_min = abs(ARM_L1 - ARM_L2) + 0.002
    d_max = (ARM_L1 + ARM_L2) - 0.002
    d = math.hypot(dr, dz_w)
    if d < d_min and d > 1e-9:
        s = d_min / d
        dr *= s
        dz_w *= s
        r_w = ARM_SHOULDER_DX - WRIST_PIN_DX + dr
        z_rel = ARM_SHOULDER_DZ - WRIST_PIN_DZ + dz_w
    elif d > d_max and d > 1e-9:
        s = d_max / d
        dr *= s
        dz_w *= s
        r_w = ARM_SHOULDER_DX - WRIST_PIN_DX + dr
        z_rel = ARM_SHOULDER_DZ - WRIST_PIN_DZ + dz_w
    return (q_yaw, r_w, z_rel)


def arm_ik_from_local_m(pos_local_m):
    """Analytical 3-DOF elbow-up IK from cup_mouth local (x, y, z) m to (q_yaw, q_sh, q_el, q_wrist)."""
    q_yaw, r_w, z_rel = arm_local_m_to_turret_rz(pos_local_m)
    q_sh, q_el = arm_rz_to_sh_el(r_w, z_rel)
    q_wrist = -(q_sh + q_el)
    return (q_yaw, q_sh, q_el, q_wrist)


def camera_cv_rot_from_rpy(pitch_deg, yaw_deg=0.0, roll_deg=0.0):
    """3x3 matrix mapping car_base (X_fwd, Y_left, Z_up) -> OpenCV camera (X_right, Y_down, Z_fwd).

    Matches `calibrate_probe._compose_arm_cam_R(pitch, yaw, roll)` identically.
    """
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


def camera_xyaxes_from_rpy(pitch_deg, yaw_deg=0.0, roll_deg=0.0):
    """Return MuJoCo 6-element camera `xyaxes` matching OpenCV `(pitch, yaw, roll)` in car_base frame."""
    R_cv = camera_cv_rot_from_rpy(pitch_deg, yaw_deg=yaw_deg, roll_deg=roll_deg)
    x_mj = R_cv[0]
    y_mj = -R_cv[1]
    return [float(x_mj[0]), float(x_mj[1]), float(x_mj[2]), float(y_mj[0]), float(y_mj[1]), float(y_mj[2])]


def camera_quat_from_rpy(pitch_deg, yaw_deg=0.0, roll_deg=0.0):
    """Compute MuJoCo camera quaternion `[w, x, y, z]` for `(pitch_deg, yaw_deg, roll_deg)`."""
    R_cv = camera_cv_rot_from_rpy(pitch_deg, yaw_deg=yaw_deg, roll_deg=roll_deg)
    # Columns of R_car_from_mj are [x_mj, y_mj, z_mj] = [R_cv[0], -R_cv[1], -R_cv[2]]
    mat = np.column_stack([R_cv[0], -R_cv[1], -R_cv[2]]).astype(np.float64).ravel()
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, mat)
    return quat


def camera_quat_for_pitch(pitch_deg):
    """Compute MuJoCo camera quaternion `[w, x, y, z]` looking forward & down by `pitch_deg`."""
    return camera_quat_from_rpy(pitch_deg, yaw_deg=0.0, roll_deg=0.0)


def cam_head_quat_for_pitch(pitch_deg):
    """Compute body quaternion for visual cam_head mesh pitched down by `pitch_deg` around +Y."""
    half = 0.5 * math.radians(float(pitch_deg))
    return np.array([math.cos(half), 0.0, math.sin(half), 0.0], dtype=np.float64)


def light_params_from_config(lighting):
    """Compute key light world position, unit direction, diffuse RGB, and ambient RGB.

    When optional `ambient_direct` / `light_target_xyz` keys are omitted, output is
    byte-for-byte identical to the frozen DASE7506 lighting model.
    """
    az = math.radians(float(lighting.get("azimuth_deg", 35.0)))
    el = math.radians(float(lighting.get("elevation_deg", 52.0)))
    dist = float(lighting.get("light_dist", 1.15))
    tgt = lighting.get("light_target_xyz")
    if isinstance(tgt, (list, tuple)) and len(tgt) == 3:
        tx, ty, tz = float(tgt[0]), float(tgt[1]), float(tgt[2])
    else:
        tx, ty, tz = 0.35, 0.0, 0.0
    lx = min(1.18, tx + dist * math.cos(el) * math.cos(az))
    ly = ty + dist * math.cos(el) * math.sin(az)
    lz = max(0.85, tz + dist * math.sin(el))
    dx, dy, dz = tx - lx, ty - ly, tz - lz
    norm = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
    dx, dy, dz = dx / norm, dy / norm, dz / norm

    intensity = float(lighting.get("intensity", 0.95))
    raw_ambient = float(lighting.get("ambient", 0.30))
    if lighting.get("ambient_direct") is not None:
        ambient = max(0.02, min(0.90, float(lighting["ambient_direct"])))
    else:
        ambient = max(0.36, min(0.88, 0.36 + max(0.0, raw_ambient - 0.22) * 2.5))
    tint = lighting.get("tint_rgb", [1.0, 1.0, 1.0])
    key_scale = float(lighting.get("key_diffuse_scale", 0.20))
    diffuse = [round(max(0.0, min(2.0, float(t) * intensity * key_scale)), 4) for t in tint]
    amb_rgb = [round(max(0.0, min(1.0, float(t) * ambient)), 4) for t in tint]
    return {
        "pos": [round(lx, 4), round(ly, 4), round(lz, 4)],
        "dir": [round(dx, 4), round(dy, 4), round(dz, 4)],
        "diffuse": diffuse,
        "ambient": amb_rgb,
        "castshadow": bool(lighting.get("cast_shadow", True)),
        "shadow_size": int(lighting.get("shadow_size", 2048)),
    }


def floor_texture_colors(floor_cfg):
    base = hex_to_rgb01(floor_cfg.get("color", "#e2e2e2"))
    tex = floor_cfg.get("texture", "matte_desk")
    if tex == "matte_desk":
        rgb2 = [round(max(0.0, c * 0.995), 4) for c in base]
    elif tex == "solid":
        rgb2 = [round(max(0.0, c * 0.985), 4) for c in base]
    elif tex == "wood":
        rgb2 = [round(max(0.0, c * (0.88 if i != 2 else 0.84)), 4) for i, c in enumerate(base)]
    else:  # matte_grid
        rgb2 = [round(max(0.0, c * 0.94), 4) for c in base]
    return base, rgb2


def _fmt(vals):
    return " ".join(f"{float(v):.5f}" for v in vals)


def _cad_mesh_assets_xml():
    return "\n".join(
        f'    <mesh name="{mname}" file="{fname}"/>' for mname, fname in CAD_MESH_FILES
    )


def _brass_standoffs_xml():
    """6 visible brass hex standoffs (#b8984c) between tiers + top-deck silver flat-head cap screws."""
    angles_deg = (38.0, -38.0, 102.0, -102.0, 148.0, -148.0)
    r_stand = 0.083
    cx = 0.002
    lines = []
    for idx, deg in enumerate(angles_deg):
        rad = math.radians(deg)
        sx = cx + r_stand * math.cos(rad)
        sy = r_stand * math.sin(rad)
        lines.append(
            f'      <geom name="brass_standoff_{idx}" type="cylinder" pos="{sx:.5f} {sy:.5f} 0.07950" '
            f'size="0.00360 0.05550" material="mat_brass_hex" group="3" contype="0" conaffinity="0"/>'
        )
        lines.append(
            f'      <geom name="deck_screw_{idx}" type="cylinder" pos="{sx:.5f} {sy:.5f} 0.13800" '
            f'size="0.00310 0.00080" material="mat_bolt_silver" group="3" contype="0" conaffinity="0"/>'
        )
    return "\n".join(lines)


def _c55_fourbar_linkage_geoms_xml():
    """Exact asymmetric closed glossy-black-acrylic double-parallelogram linkage for `c55_real_acrylic`."""
    sr, sz = ARM_SHOULDER_DX, ARM_SHOULDER_DZ
    s_rear_r, s_rear_z = sr + C55_SH_REAR_DR, sz + C55_SH_REAR_DZ
    ear_len = math.hypot(C55_SH_REAR_DR, C55_SH_REAR_DZ)
    ear_ang = math.atan2(-C55_SH_REAR_DZ, C55_SH_REAR_DR)
    y_up = C55_Y_UPPER_MAIN
    y_fo = C55_Y_FORE_MAIN
    y_tri = C55_Y_EL_TRI_L
    y_par = C55_Y_PAR_L
    y_rpr = C55_Y_R_PUSHROD
    y_rhn = C55_Y_R_HORN

    lines = [
        # 1. Left (+Y) shoulder fixed rear-upper turret ear plate (S -> S_rear, group="3") + compact bolt at S_rear
        f'        <geom name="c55_sh_ear_l" type="box" pos="{0.5 * (sr + s_rear_r):.5f} {y_tri:.5f} {0.5 * (sz + s_rear_z):.5f}" '
        f'euler="0 {ear_ang:.5f} 0" size="{0.5 * ear_len + 0.0040:.5f} 0.00145 0.00520" material="mat_c55_acrylic" group="3" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_sh_ear_base_l" type="box" pos="{0.5 * (sr + s_rear_r):.5f} {y_tri:.5f} 0.02800" '
        f'size="0.01500 0.00145 0.02000" material="mat_c55_acrylic" group="3" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_sh_ear_hub_l" type="cylinder" pos="{s_rear_r:.5f} {y_tri:.5f} {s_rear_z:.5f}" euler="1.5708 0 0" '
        f'size="0.00460 0.00145" material="mat_c55_acrylic" group="3" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_bolt_s_rear" type="cylinder" pos="{s_rear_r:.5f} {0.5 * (y_tri + y_par):.5f} {s_rear_z:.5f}" euler="1.5708 0 0" '
        f'size="0.00260 0.00410" material="mat_bolt_silver" group="3" contype="0" conaffinity="0"/>',

        # 2. Main Upper Arm (S -> E): glossy black acrylic double plates (+/-7.7 mm) + rounded end bosses + 2 internal brass spacers + 4 Phillips screws
        f'        <geom name="c55_up_main_l" type="box" pos="{sr:.5f} {y_up:.5f} {sz:.5f}" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L1 + 0.0020:.5f} 0.00145 0.01020" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_up_main_r" type="box" pos="{sr:.5f} {-y_up:.5f} {sz:.5f}" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L1 + 0.0020:.5f} 0.00145 0.01020" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_up_hub_sl" type="cylinder" pos="{sr:.5f} {y_up:.5f} {sz:.5f}" euler="1.5708 0 0" '
        f'size="0.01020 0.00145" material="mat_c55_acrylic" group="3" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_up_hub_sr" type="cylinder" pos="{sr:.5f} {-y_up:.5f} {sz:.5f}" euler="1.5708 0 0" '
        f'size="0.01020 0.00145" material="mat_c55_acrylic" group="3" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_up_hub_el" type="cylinder" pos="0.10 {y_up:.5f} 0.10" euler="1.5708 0 0" '
        f'size="0.00980 0.00145" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_up_hub_er" type="cylinder" pos="0.10 {-y_up:.5f} 0.10" euler="1.5708 0 0" '
        f'size="0.00980 0.00145" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        '        <geom name="c55_up_brass_0" type="cylinder" pos="0.05 0.00000 0.08" euler="1.5708 0 0" size="0.00250 0.00625" material="mat_c55_brass" contype="0" conaffinity="0"/>',
        '        <geom name="c55_up_brass_1" type="cylinder" pos="0.08 0.00000 0.12" euler="1.5708 0 0" size="0.00250 0.00625" material="mat_c55_brass" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_up_scr_0l" type="cylinder" pos="0.05 {y_up + 0.00175:.5f} 0.08" euler="1.5708 0 0" size="0.00230 0.00060" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_up_scr_0r" type="cylinder" pos="0.05 {-(y_up + 0.00175):.5f} 0.08" euler="1.5708 0 0" size="0.00230 0.00060" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_up_scr_1l" type="cylinder" pos="0.08 {y_up + 0.00175:.5f} 0.12" euler="1.5708 0 0" size="0.00230 0.00060" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_up_scr_1r" type="cylinder" pos="0.08 {-(y_up + 0.00175):.5f} 0.12" euler="1.5708 0 0" size="0.00230 0.00060" material="mat_bolt_silver" contype="0" conaffinity="0"/>',

        # 3. Main Forearm (E -> W_rear) + Rear Crank Tail (E -> C_rear): glossy black acrylic double plates (+/-10.8 mm) straddling outside upper arm & wrist
        f'        <geom name="c55_fore_main_l" type="box" pos="0.15 {y_fo:.5f} 0.05" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L2 + 0.0015:.5f} 0.00145 0.00880" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_fore_main_r" type="box" pos="0.15 {-y_fo:.5f} 0.05" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L2 + 0.0015:.5f} 0.00145 0.00880" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_fore_hub_el" type="cylinder" pos="0.10 {y_fo:.5f} 0.10" euler="1.5708 0 0" '
        f'size="0.00880 0.00145" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_fore_hub_er" type="cylinder" pos="0.10 {-y_fo:.5f} 0.10" euler="1.5708 0 0" '
        f'size="0.00880 0.00145" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_fore_hub_wl" type="cylinder" pos="0.18 {y_fo:.5f} 0.02" euler="1.5708 0 0" '
        f'size="0.00720 0.00145" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_fore_hub_wr" type="cylinder" pos="0.18 {-y_fo:.5f} 0.02" euler="1.5708 0 0" '
        f'size="0.00720 0.00145" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_crank_tail_l" type="box" pos="0.08 {y_fo:.5f} 0.12" euler="0 0.05 0" '
        f'size="{0.5 * C55_CRANK_LEN + 0.0020:.5f} 0.00145 0.00680" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_crank_tail_r" type="box" pos="0.08 {-y_fo:.5f} 0.12" euler="0 0.05 0" '
        f'size="{0.5 * C55_CRANK_LEN + 0.0020:.5f} 0.00145 0.00680" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_crank_hub_l" type="cylinder" pos="0.06 {y_fo:.5f} 0.14" euler="1.5708 0 0" '
        f'size="0.00520 0.00145" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_crank_hub_r" type="cylinder" pos="0.06 {-y_fo:.5f} 0.14" euler="1.5708 0 0" '
        f'size="0.00520 0.00145" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        '        <geom name="c55_fore_brass_0" type="cylinder" pos="0.13 0.00000 0.07" euler="1.5708 0 0" size="0.00250 0.00935" material="mat_c55_brass" contype="0" conaffinity="0"/>',
        '        <geom name="c55_fore_brass_1" type="cylinder" pos="0.16 0.00000 0.04" euler="1.5708 0 0" size="0.00250 0.00935" material="mat_c55_brass" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_fore_scr_0l" type="cylinder" pos="0.13 {y_fo + 0.00175:.5f} 0.07" euler="1.5708 0 0" size="0.00230 0.00060" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_fore_scr_0r" type="cylinder" pos="0.13 {-(y_fo + 0.00175):.5f} 0.07" euler="1.5708 0 0" size="0.00230 0.00060" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_fore_scr_1l" type="cylinder" pos="0.16 {y_fo + 0.00175:.5f} 0.04" euler="1.5708 0 0" size="0.00230 0.00060" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_fore_scr_1r" type="cylinder" pos="0.16 {-(y_fo + 0.00175):.5f} 0.04" euler="1.5708 0 0" size="0.00230 0.00060" material="mat_bolt_silver" contype="0" conaffinity="0"/>',

        # 4. Left (+Y) ONLY compact elbow triangular rocker plate (E, E_peak, E_rear) with genuine open triangular cutout + rounded corner bosses
        f'        <geom name="c55_el_tri_rear" type="box" pos="0.10 {y_tri:.5f} 0.11" euler="0 0.05 0" size="0.01600 0.00145 0.00245" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_el_tri_front" type="box" pos="0.11 {y_tri:.5f} 0.11" euler="0 0.05 0" size="0.01100 0.00145 0.00245" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_el_tri_top" type="box" pos="0.10 {y_tri:.5f} 0.12" euler="0 0.05 0" size="0.02050 0.00145 0.00245" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_el_hub_e" type="cylinder" pos="0.10 {y_tri:.5f} 0.10" euler="1.5708 0 0" size="0.00480 0.00145" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_el_hub_peak" type="cylinder" pos="0.11 {y_tri:.5f} 0.11" euler="1.5708 0 0" size="0.00440 0.00145" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_el_hub_rear" type="cylinder" pos="0.08 {y_tri:.5f} 0.12" euler="1.5708 0 0" size="0.00440 0.00145" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',

        # Compact flush silver hex pivot bolts at E, E_peak, E_rear, C_rear, S_horn (ZERO protruding overhang!)
        '        <geom name="c55_bolt_e_main" type="cylinder" pos="0.10 0.00170 0.10" euler="1.5708 0 0" size="0.00290 0.01510" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_bolt_e_peak" type="cylinder" pos="0.11 {0.5 * (y_tri + y_par):.5f} 0.11" euler="1.5708 0 0" size="0.00255 0.00410" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_bolt_e_rear" type="cylinder" pos="0.08 {0.5 * (y_tri + y_par):.5f} 0.12" euler="1.5708 0 0" size="0.00255 0.00410" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        '        <geom name="c55_bolt_c_rear" type="cylinder" pos="0.06 -0.00160 0.14" euler="1.5708 0 0" size="0.00255 0.01470" material="mat_bolt_silver" contype="0" conaffinity="0"/>',

        # 5. Left (+Y) ONLY dual-stage parallel links (S_rear -> E_rear & E_peak -> W_peak at Y=+18.0 mm outside white nylon spacer!)
        f'        <geom name="c55_par_up_l" type="box" pos="{s_rear_r:.5f} {y_par:.5f} {s_rear_z:.5f}" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L1 + 0.0042:.5f} 0.00145 0.00360" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_par_fore_l" type="box" pos="0.15 {y_par:.5f} 0.05" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L2 + 0.0042:.5f} 0.00145 0.00340" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',

        # 6. Right (-Y) ONLY forearm servo horn (S -> S_horn) & drive pushrod (S_horn -> C_rear)
        f'        <geom name="c55_r_horn" type="box" pos="{sr:.5f} {y_rhn:.5f} {sz:.5f}" euler="0 0.05 0" '
        f'size="{0.5 * C55_CRANK_LEN + 0.0048:.5f} 0.00145 0.00520" material="mat_c55_acrylic" group="3" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_r_pushrod" type="box" pos="0.06 {y_rpr:.5f} 0.10" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L1 + 0.0042:.5f} 0.00145 0.00360" material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'        <geom name="c55_bolt_r_horn" type="cylinder" pos="0.01 {0.5 * (y_rhn + y_rpr):.5f} 0.08" euler="1.5708 0 0" '
        f'size="0.00245 0.00380" material="mat_bolt_silver" group="3" contype="0" conaffinity="0"/>',

        # 7. Full-path continuous milky-white translucent silicone air tube (turret -> upper arm -> elbow arch -> forearm -> wrist fitting)
        *(
            f'        <geom name="arm_tube_{k}" type="cylinder" pos="0.14 0.000 0.08" euler="0 0.05 0" '
            'size="0.00205 0.005" material="mat_c55_tube" contype="0" conaffinity="0"/>'
            for k in range(C55_TUBE_SEGMENTS)
        ),
    ]
    return "\n".join(lines)


def _fourbar_linkage_geoms_xml(end_effector_style="legacy"):
    """Pure-visual double-parallelogram linkage geoms inside arm_turret, synced analytically each step."""
    if str(end_effector_style or "legacy") == "c55_real_acrylic":
        return _c55_fourbar_linkage_geoms_xml()
    tube_mat = "mat_tube"
    link_mat = "mat_linkage_alu"
    sr = ARM_SHOULDER_DX
    sz = ARM_SHOULDER_DZ
    stop_r, stop_z = sr + PAR_SH_TOP_DR, sz + PAR_SH_TOP_DZ
    smid_r, smid_z = sr + PAR_SH_MID_DR, sz + PAR_SH_MID_DZ
    # Non-zero initial euler forces geom_sameframe=mjSAMEFRAME_NONE so runtime geom_quat updates apply cleanly
    sh_len = math.hypot(PAR_SH_TOP_DR, PAR_SH_TOP_DZ)
    sh_ang = math.atan2(-PAR_SH_TOP_DZ, PAR_SH_TOP_DR)

    lines = [
        # Shoulder fixed rear-upper rocker ear plates (connecting S -> S_mid -> S_top) + silver bolts
        f'        <geom name="sh_rocker_l" type="box" pos="{0.5 * (sr + stop_r):.5f} {PAR_BELL_Y:.5f} {0.5 * (sz + stop_z):.5f}" '
        f'euler="0 {sh_ang:.5f} 0" size="{0.5 * sh_len + 0.0055:.5f} 0.00190 0.00520" material="{link_mat}" group="3" contype="0" conaffinity="0"/>',
        f'        <geom name="sh_rocker_r" type="box" pos="{0.5 * (sr + stop_r):.5f} {-PAR_BELL_Y:.5f} {0.5 * (sz + stop_z):.5f}" '
        f'euler="0 {sh_ang:.5f} 0" size="{0.5 * sh_len + 0.0055:.5f} 0.00190 0.00520" material="{link_mat}" group="3" contype="0" conaffinity="0"/>',
        f'        <geom name="bolt_s_top" type="cylinder" pos="{stop_r:.5f} 0.00000 {stop_z:.5f}" euler="1.5708 0 0" '
        f'size="0.00320 {PAR_UPPER_Y + 0.0035:.5f}" material="mat_bolt_silver" group="3" contype="0" conaffinity="0"/>',
        f'        <geom name="bolt_s_mid" type="cylinder" pos="{smid_r:.5f} 0.00000 {smid_z:.5f}" euler="1.5708 0 0" '
        f'size="0.00300 {PAR_UPPER_Y + 0.0035:.5f}" material="mat_bolt_silver" group="3" contype="0" conaffinity="0"/>',

        # Upper-arm dual parallel pushrods (S_top <-> E_top & S_mid <-> E_mid, L/R symmetric)
        f'        <geom name="par_up_top_l" type="box" pos="{stop_r:.5f} {PAR_UPPER_Y:.5f} {stop_z:.5f}" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L1 + 0.0045:.5f} 0.00160 0.00340" material="{link_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="par_up_top_r" type="box" pos="{stop_r:.5f} {-PAR_UPPER_Y:.5f} {stop_z:.5f}" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L1 + 0.0045:.5f} 0.00160 0.00340" material="{link_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="par_up_mid_l" type="box" pos="{smid_r:.5f} {PAR_UPPER_Y:.5f} {smid_z:.5f}" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L1 + 0.0045:.5f} 0.00150 0.00300" material="{link_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="par_up_mid_r" type="box" pos="{smid_r:.5f} {-PAR_UPPER_Y:.5f} {smid_z:.5f}" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L1 + 0.0045:.5f} 0.00150 0.00300" material="{link_mat}" contype="0" conaffinity="0"/>',

        # Elbow vertical triangular bellcrank plates (E, E_top, E_front) — hollow truss (3 perimeter bars per side)
        f'        <geom name="el_bell_rear_l" type="box" pos="0.10 {PAR_BELL_Y:.5f} 0.10" euler="0 0.05 0" size="0.01900 0.00180 0.00400" material="{link_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="el_bell_rear_r" type="box" pos="0.10 {-PAR_BELL_Y:.5f} 0.10" euler="0 0.05 0" size="0.01900 0.00180 0.00400" material="{link_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="el_bell_bot_l" type="box" pos="0.10 {PAR_BELL_Y:.5f} 0.10" euler="0 0.05 0" size="0.02800 0.00180 0.00400" material="{link_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="el_bell_bot_r" type="box" pos="0.10 {-PAR_BELL_Y:.5f} 0.10" euler="0 0.05 0" size="0.02800 0.00180 0.00400" material="{link_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="el_bell_hyp_l" type="box" pos="0.10 {PAR_BELL_Y:.5f} 0.10" euler="0 0.05 0" size="0.03900 0.00180 0.00400" material="{link_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="el_bell_hyp_r" type="box" pos="0.10 {-PAR_BELL_Y:.5f} 0.10" euler="0 0.05 0" size="0.03900 0.00180 0.00400" material="{link_mat}" contype="0" conaffinity="0"/>',

        # Silver hex pivot bolts at E_top, E_mid, E_front
        f'        <geom name="bolt_e_top" type="cylinder" pos="0.10 0.00000 0.10" euler="1.5708 0 0" '
        f'size="0.00330 {PAR_UPPER_Y + 0.0038:.5f}" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'        <geom name="bolt_e_mid" type="cylinder" pos="0.10 0.00000 0.10" euler="1.5708 0 0" '
        f'size="0.00310 {PAR_UPPER_Y + 0.0038:.5f}" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'        <geom name="bolt_e_front" type="cylinder" pos="0.10 0.00000 0.10" euler="1.5708 0 0" '
        f'size="0.00330 {PAR_BELL_Y + 0.0038:.5f}" material="mat_bolt_silver" contype="0" conaffinity="0"/>',

        # Forearm parallel linkage bar(s) — aluminum in legacy
        f'        <geom name="par_fore_l" type="box" pos="0.15 {PAR_FORE_Y:.5f} 0.05" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L2 + 0.0045:.5f} 0.00170 0.00340" material="{link_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="par_fore_r" type="box" pos="0.15 {-PAR_FORE_Y:.5f} 0.05" euler="0 0.05 0" '
        f'size="{0.5 * ARM_L2 + 0.0045:.5f} 0.00170 0.00340" material="{link_mat}" contype="0" conaffinity="0"/>',

        # Soft translucent silicone pneumatic air tube arching smoothly from elbow to wrist fitting
        f'        <geom name="arm_tube_0" type="capsule" pos="0.12 0.008 0.10" euler="0 0.05 0" size="0.00225 0.016" material="{tube_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="arm_tube_1" type="capsule" pos="0.13 0.008 0.09" euler="0 0.05 0" size="0.00225 0.016" material="{tube_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="arm_tube_2" type="capsule" pos="0.14 0.008 0.08" euler="0 0.05 0" size="0.00225 0.016" material="{tube_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="arm_tube_3" type="capsule" pos="0.15 0.008 0.07" euler="0 0.05 0" size="0.00225 0.016" material="{tube_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="arm_tube_4" type="capsule" pos="0.16 0.008 0.06" euler="0 0.05 0" size="0.00225 0.016" material="{tube_mat}" contype="0" conaffinity="0"/>',
        f'        <geom name="arm_tube_5" type="capsule" pos="0.17 0.008 0.05" euler="0 0.05 0" size="0.00225 0.016" material="{tube_mat}" contype="0" conaffinity="0"/>',
    ]
    return "\n".join(lines)


def _rev_mesh_xml(name, profile_rz, n_seg=36, smoothnormal=False):
    """Build a watertight surface-of-revolution inline MuJoCo `<mesh>` with outward CCW normals."""
    verts = []
    faces = []
    m = len(profile_rz)
    for r, z in profile_rz:
        for j in range(n_seg):
            a = 2.0 * math.pi * j / float(n_seg)
            verts.extend((r * math.cos(a), r * math.sin(a), z))
    for i in range(m - 1):
        row0 = i * n_seg
        row1 = (i + 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            faces.extend((row0 + j, row1 + j, row0 + jn, row1 + j, row1 + jn, row0 + jn))
    vstr = " ".join(f"{v:.5f}" for v in verts)
    fstr = " ".join(str(idx) for idx in faces)
    sm = ' smoothnormal="true"' if smoothnormal else ""
    return f'    <mesh name="{name}" vertex="{vstr}" face="{fstr}"{sm}/>'


def _c55_reference_cup_mesh_xml(nut_to_cup_mm):
    """Opt-in visual silhouette of the uncompressed 21 mm silicone cup.

    The user supplies total height and lip OD; intermediate profile proportions
    are approximate visual hypotheses, not measured contact dimensions.
    Build around the existing mouth site so neither contact height nor collision
    radius is changed by this visual switch.
    """
    h = float(nut_to_cup_mm) / 1000.0
    z_top = -WRIST_DROP_M + h
    # (radius in mm, normalized distance downward from nut bottom).
    # Rounded upper sleeve, first throat, broad bellows, second waist and
    # a thin outward-flared lip. No fictitious extra bellows.
    outer = [
        (7.15, 0.000), (7.55, 0.018), (7.65, 0.045),
        (7.65, 0.390), (7.50, 0.440), (6.65, 0.468),
        (6.35, 0.497), (6.40, 0.525), (7.20, 0.553),
        (8.55, 0.590), (9.65, 0.628), (10.00, 0.660),
        (9.98, 0.687), (9.55, 0.713), (8.40, 0.749),
        (7.20, 0.787), (6.98, 0.807), (7.20, 0.827),
        (8.15, 0.865), (9.45, 0.909), (10.30, 0.952),
        (10.50, 0.975), (10.50, 0.988), (10.28, 1.000),
    ]
    # Split the very thin translucent sealing lip from the frosted body.
    # MuJoCo's per-geom alpha does not model volumetric silicone scattering;
    # rendering the entire hollow mesh transparent causes visible inner-face
    # sorting artifacts. The opaque diffuse body approximates the frosted bulk.
    cut = 20  # t=.952, shared ring between body and lip
    body_outer = outer[:cut+1]
    body_inner = [
        (9.45, 0.952), (8.55, 0.904),
        (6.05, 0.815), (6.00, 0.786), (8.15, 0.700),
        (8.45, 0.653), (7.45, 0.598), (5.45, 0.522),
        (5.40, 0.465), (5.60, 0.390), (5.60, 0.060),
        (6.65, 0.000), body_outer[0],
    ]
    lip_outer = outer[cut:]
    lip_inner = [(9.70, 1.000), (9.45, 0.958), (9.45, 0.952), lip_outer[0]]

    def make(name, profile):
        return _rev_mesh_xml(name, [(r / 1000.0, z_top - t*h) for r, t in profile],
                             n_seg=64, smoothnormal=True)
    return make("mesh_c55_reference_cup", body_outer + body_inner) + "\n" + make(
        "mesh_c55_reference_lip", lip_outer + lip_inner)


def _extruded_xz_plate_mesh_xml(name, poly_mm, center_mm, half_thick_m=0.00150):
    """Build watertight extruded 2D X-Z polygon mesh along Y with split flat-face & perimeter normals."""
    n = len(poly_mm)
    cx, cz = center_mm[0] / 1000.0, center_mm[1] / 1000.0
    ht = float(half_thick_m)
    verts = []
    faces = []
    # Group A (0..n): flat +Y face (strictly +Y normal)
    for x, z in poly_mm:
        verts.extend((x / 1000.0, +ht, z / 1000.0))
    verts.extend((cx, +ht, cz))
    c_pos = n
    # Group B (n+1..2n+1): flat -Y face (strictly -Y normal)
    off_b = n + 1
    for x, z in poly_mm:
        verts.extend((x / 1000.0, -ht, z / 1000.0))
    verts.extend((cx, -ht, cz))
    c_neg = off_b + n
    # Group C (2n+2..4n+1): perimeter side wall (crisp edge normals, unblended with flat acrylic faces!)
    off_c_pos = off_b + n + 1
    for x, z in poly_mm:
        verts.extend((x / 1000.0, +ht, z / 1000.0))
    off_c_neg = off_c_pos + n
    for x, z in poly_mm:
        verts.extend((x / 1000.0, -ht, z / 1000.0))

    for i in range(n):
        inext = (i + 1) % n
        faces.extend((c_pos, inext, i))
        faces.extend((c_neg, off_b + i, off_b + inext))
        faces.extend((off_c_pos + i, off_c_pos + inext, off_c_neg + inext,
                      off_c_pos + i, off_c_neg + inext, off_c_neg + i))
    vstr = " ".join(f"{v:.5f}" for v in verts)
    fstr = " ".join(str(k) for k in faces)
    return f'    <mesh name="{name}" vertex="{vstr}" face="{fstr}"/>'


def _c55_procedural_meshes_xml(nut_to_cup_mm=14.0, cup_mouth_r_m=0.0100, measured=False):
    """Generate smooth inline procedural meshes for c55_real_acrylic: 2-bellows accordion cup, continuous chrome helical spring, warm-silver hex nut, triangular shark-fin wrist plate."""
    z_bot = -WRIST_DROP_M
    h_cup = max(0.0085, float(nut_to_cup_mm) / 1000.0)
    z_top = z_bot + h_cup
    r_lip = max(0.0096, min(0.0106, float(cup_mouth_r_m) * 1.025))
    r_sleeve = 0.00695
    r_bellows1 = min(r_lip - 0.00075, max(0.0091, r_lip * 0.92))
    # 1. Watertight 2-bellows accordion frosted silicone suction cup (strict outward CCW normals):
    #    - t=0.00..0.40: wide smooth straight cylindrical upper sleeve (OD 13.9mm > hex nut AF 12.6mm)
    #    - t=0.40..0.48: rounded Waist 1 neck groove (r ~ 5.95 mm)
    #    - t=0.48..0.71: rounded 1st bellows convex ring (r ~ 9.43 mm)
    #    - t=0.71..0.77: deep crisp horizontal shadow groove Waist 2 (r ~ 6.35 mm)
    #    - t=0.77..1.00: wider 2nd bellows & bottom sealing lip (r_lip ~ 10.25 mm) tapering into hollow seal cavity
    outer_pts = [
        (0.00655, 0.000),
        (0.00690, 0.014),
        (r_sleeve, 0.036),
        (r_sleeve, 0.215),
        (r_sleeve, 0.388),
        (0.00660, 0.415),
        (0.00605, 0.440),
        (0.00595, 0.460),
        (0.00640, 0.482),
        (0.00775, 0.518),
        (0.00890, 0.560),
        (r_bellows1, 0.602),
        (r_bellows1 - 0.00008, 0.638),
        (0.00865, 0.674),
        (0.00735, 0.706),
        (0.00645, 0.730),
        (0.00635, 0.748),
        (0.00665, 0.768),
        (0.00805, 0.802),
        (0.00940, 0.846),
        (r_lip - 0.00010, 0.894),
        (r_lip + 0.00008, 0.938),
        (r_lip - 0.00015, 0.976),
        (r_lip - 0.00060, 1.000),
    ]
    inner_pts = [
        (r_lip - 0.00180, 1.000),
        (r_lip - 0.00175, 0.922),
        (0.00560, 0.758),
        (0.00720, 0.610),
        (0.00465, 0.452),
        (0.00385, 0.160),
        (0.00385, 0.024),
        (0.00615, 0.000),
    ]
    cup_prof = [(r, z_top - t * h_cup) for r, t in (outer_pts + inner_pts)]
    cup_mesh = _rev_mesh_xml("mesh_c55_bell_cup", cup_prof, n_seg=48)

    # 2. Bright polished chrome helical spring single-turn open-helix mesh (R=5.00 mm, wire r=0.52 mm, 6 seamless turns)
    #    Starts/ends at u=-pi/2 (back side away from macro profile) with left-hand front slope matching real photo.
    nu, nv = 32, 10
    R_coil, r_wire, pitch = 0.00500, 0.00052, 0.00198
    u0 = -0.5 * math.pi
    s_verts, s_faces = [], []
    tx_dz = -pitch / (2.0 * math.pi)
    t_len = math.hypot(R_coil, tx_dz)
    for iu in range(nu + 1):
        frac = iu / float(nu)
        u = u0 + 2.0 * math.pi * frac
        cu, su = math.cos(u), math.sin(u)
        cx, cy, cz = R_coil * cu, R_coil * su, (0.5 - frac) * pitch
        # Orthonormal cross-section basis (N = radial outward, B = T x N)
        tx, ty, tz = (-R_coil * su) / t_len, (R_coil * cu) / t_len, tx_dz / t_len
        nx, ny, nz = cu, su, 0.0
        bx = ty * nz - tz * ny
        by = tz * nx - tx * nz
        bz = tx * ny - ty * nx
        for iv in range(nv):
            v = 2.0 * math.pi * iv / float(nv)
            cv, sv = math.cos(v), math.sin(v)
            s_verts.extend((
                cx + r_wire * (cv * nx + sv * bx),
                cy + r_wire * (cv * ny + sv * by),
                cz + r_wire * (cv * nz + sv * bz),
            ))
    for iu in range(nu):
        for iv in range(nv):
            ivn = (iv + 1) % nv
            a = iu * nv + iv
            b = (iu + 1) * nv + iv
            c = (iu + 1) * nv + ivn
            d = iu * nv + ivn
            s_faces.extend((a, b, c, a, c, d))
    # Watertight end caps at s=0 and s=1
    c0_idx = len(s_verts) // 3
    s_verts.extend((R_coil * math.cos(u0), R_coil * math.sin(u0), 0.5 * pitch))
    c1_idx = c0_idx + 1
    s_verts.extend((R_coil * math.cos(u0), R_coil * math.sin(u0), -0.5 * pitch))
    for iv in range(nv):
        ivn = (iv + 1) % nv
        s_faces.extend((c0_idx, ivn, iv))
        s_faces.extend((c1_idx, nu * nv + iv, nu * nv + ivn))
    spring_mesh = (
        f'    <mesh name="mesh_c55_spring_coil" '
        f'vertex="{" ".join(f"{v:.5f}" for v in s_verts)}" '
        f'face="{" ".join(str(idx) for idx in s_faces)}"/>'
    )

    # 3. Crisp split-normal 6-faceted brushed warm-silver/nickel hex nut (~12.6 mm AF, 6.6 mm height; narrower than 13.8 mm silicone sleeve OD)
    h_nut = 0.00660
    r_hex = 0.01260 / math.sqrt(3.0)
    r_top = 0.00580
    r_wash = 0.00625
    r_in = 0.00315
    z_hi = z_top + h_nut
    z_sh = z_top + h_nut - 0.00090
    z_lo = z_top + 0.00085
    z_bot = z_top
    nv_verts, nv_faces = [], []

    def _add_quad(p0, p1, p2, p3):
        base = len(nv_verts) // 3
        for pt in (p0, p1, p2, p3):
            nv_verts.extend(pt)
        nv_faces.extend((base, base + 1, base + 2, base, base + 2, base + 3))

    for k in range(6):
        a0 = 2.0 * math.pi * k / 6.0
        a1 = 2.0 * math.pi * (k + 1) / 6.0
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        # Flat vertical hex facet (independent vertices -> razor-sharp metallic facet specular!)
        _add_quad((r_hex * c0, r_hex * s0, z_lo), (r_hex * c1, r_hex * s1, z_lo),
                  (r_hex * c1, r_hex * s1, z_sh), (r_hex * c0, r_hex * s0, z_sh))
        # Top machined conical bevel
        _add_quad((r_hex * c0, r_hex * s0, z_sh), (r_hex * c1, r_hex * s1, z_sh),
                  (r_top * c1, r_top * s1, z_hi), (r_top * c0, r_top * s0, z_hi))
        # Bottom chamfer & stepped washer rim
        _add_quad((r_wash * c0, r_wash * s0, z_bot), (r_wash * c1, r_wash * s1, z_bot),
                  (r_hex * c1, r_hex * s1, z_lo), (r_hex * c0, r_hex * s0, z_lo))
        # Top flat shoulder ring
        _add_quad((r_top * c0, r_top * s0, z_hi), (r_top * c1, r_top * s1, z_hi),
                  (r_in * c1, r_in * s1, z_hi), (r_in * c0, r_in * s0, z_hi))
        # Bottom flat ring
        _add_quad((r_in * c0, r_in * s0, z_bot), (r_in * c1, r_in * s1, z_bot),
                  (r_wash * c1, r_wash * s1, z_bot), (r_wash * c0, r_wash * s0, z_bot))
    nut_mesh = (
        f'    <mesh name="mesh_c55_hex_nut" '
        f'vertex="{" ".join(f"{v:.5f}" for v in nv_verts)}" '
        f'face="{" ".join(str(idx) for idx in nv_faces)}"/>'
    )

    # 4. Compact real-proportion single-peak triangular shark-fin glossy black acrylic wrist side plate (matches c55_wrist_left_side.jpg)
    # Upper peak at (-12.0, -11.5 mm) & rear heel at (-28.5, -25.5 mm) -> 21.5 mm forearm bar separation & BOTH stacked brass visible in 30.3 deg FPV!
    shark_poly_mm = [
        (-30.0, -34.5), (19.5, -34.5), (24.0, -32.2), (24.8, -28.5), (23.2, -24.8),
        (18.5, -23.6), (11.5, -25.0), (4.5, -19.5), (-3.5, -9.5), (-8.5, -5.2),
        (-12.0, -4.5), (-17.5, -6.5), (-25.5, -13.5), (-33.5, -22.5), (-33.0, -31.0),
    ]
    plate_mesh = _extruded_xz_plate_mesh_xml("mesh_c55_wrist_plate", shark_poly_mm, center_mm=(3.0, -33.0), half_thick_m=0.00150)
    assets = [cup_mesh, spring_mesh, nut_mesh, plate_mesh]
    if measured:
        # The visible lip has a 21 mm outer diameter. Retain the original inertial mesh.
        new_lip = 0.01050 - 0.00008
        delta = new_lip - r_lip
        new_outer = [(r, t) for r, t in outer_pts]
        for k in (20, 21, 22, 23):
            new_outer[k] = (new_outer[k][0] + delta, new_outer[k][1])
        new_inner = [(r + delta if k < 2 else r, t) for k, (r, t) in enumerate(inner_pts)]
        assets.append(_rev_mesh_xml("mesh_c55_bell_cup_measured",
                                    [(r, z_top - t * h_cup) for r, t in new_outer + new_inner],
                                    n_seg=48))
        # Preserve measured rear/peak positions in the bracket and extend the
        # front nose around the longer 55mm rear-to-front screw distance.
        nose_poly = [(x + C55_MEASURED_FRONT_EXT_M * 1000.0 if x >= 11.5 else x, z)
                     for x, z in shark_poly_mm]
        assets.append(_extruded_xz_plate_mesh_xml("mesh_c55_wrist_plate_measured", nose_poly,
                                                  center_mm=(3.0, -33.0), half_thick_m=0.00150))
        # The forearm post measures 5 mm across flats and 8 mm along Y.
        rr = C55_MEASURED_POST_AF_M * 1000.0 / math.sqrt(3.)
        hex_poly = [(rr * math.cos(k * math.pi / 3.), rr * math.sin(k * math.pi / 3.))
                    for k in range(6)]
        assets.append(_extruded_xz_plate_mesh_xml("mesh_c55_fore_post_measured", hex_poly,
                                                  center_mm=(0.0, 0.0),
                                                  half_thick_m=C55_MEASURED_POST_HALF_M))
        # Spread the existing six visual turns over the new span. Turn count is unverified.
        z_nut_top = z_top + h_nut
        free_pitch = max(0.0005, (-0.03450 + C55_MEASURED_WRIST_RAISE_M - r_wire)
                         - (z_nut_top + r_wire)) / 6.0
        stretched = list(s_verts)
        for iu in range(nu + 1):
            shift = (0.5 - iu / float(nu)) * (free_pitch - pitch)
            for iv in range(nv):
                stretched[3 * (iu * nv + iv) + 2] += shift
        stretched[3 * c0_idx + 2] += 0.5 * (free_pitch - pitch)
        stretched[3 * c1_idx + 2] -= 0.5 * (free_pitch - pitch)
        assets.append(f'    <mesh name="mesh_c55_spring_coil_measured" '
                      f'vertex="{" ".join(f"{v:.5f}" for v in stretched)}" '
                      f'face="{" ".join(str(idx) for idx in s_faces)}"/>')
    return "\n".join(assets)


def _c55_brass_hex_standoff_geoms(prefix, x_m, z_m, half_len_y=0.00620, af_m=0.00440):
    """Build a crisp slim M3 6-faceted metallic golden brass hex standoff spanning along Y between narrow acrylic wrist plates."""
    hx = af_m / math.sqrt(3.0) * 0.8660254
    hz = af_m * 0.50
    lines = []
    for k, ang in enumerate((0.0, 1.04720, 2.09440)):
        lines.append(
            f'          <geom name="{prefix}_h{k}" type="box" pos="{x_m:.5f} 0.00000 {z_m:.5f}" '
            f'euler="0 {ang:.5f} 0" size="{hx:.5f} {half_len_y:.5f} {hz:.5f}" '
            'material="mat_c55_brass" contype="0" conaffinity="0"/>'
        )
    return lines


def _c55_wrist_assembly_xml():
    """v2.3 high-fidelity narrow-spacing triangular shark-fin black acrylic wrist, slim M3 brass standoffs, flush screws & left white spacer."""
    peak_x, peak_z = -0.01200, -0.01150          # single triangular peak upper hinge (well inside 30.3 deg FPV -> both brass + white spacer visible!)
    rear_x, rear_z = -0.02850, -0.02550          # lower rear-heel hinge (16.5mm aft, 14mm below -> 21.5mm perpendicular gap between forearm bars!)
    front_x, front_z = 0.01850, -0.02880         # front low-nose M3 brass standoff tucked cleanly inside rounded nose
    yl, yr = 0.00770, -0.00770                   # 3.0 mm acrylic plates -> 12.4 mm inner gap, 18.4 mm outer wrist width
    lines = [
        # Invisible structural collider matching legacy wrist_clevis + cad_end_link total mass (~0.102 kg) for identical settling dynamics
        '          <geom name="wrist_clevis" type="box" pos="-0.002 0 -0.0138" size="0.0070 0.0098 0.0175" '
        'rgba="0 0 0 0" mass="0.086" contype="4" conaffinity="1"/>',

        # Dual narrow-spacing extruded triangular single-peak shark-fin glossy black acrylic side plates
        f'          <geom name="c55_plate_l" type="mesh" mesh="mesh_c55_wrist_plate" pos="0.00000 {yl:.5f} 0.00000" '
        'material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        f'          <geom name="c55_plate_r" type="mesh" mesh="mesh_c55_wrist_plate" pos="0.00000 {yr:.5f} 0.00000" '
        'material="mat_c55_acrylic" contype="0" conaffinity="0"/>',

        # Subtle lightening-hole trim accents on side plate webs
        f'          <geom name="c55_hole_l1" type="cylinder" pos="-0.01150 {yl + 0.00148:.5f} -0.01750" euler="1.5708 0 0" '
        'size="0.00250 0.00012" material="mat_c55_acrylic_edge" contype="0" conaffinity="0"/>',
        f'          <geom name="c55_hole_r1" type="cylinder" pos="-0.01150 {yr - 0.00148:.5f} -0.01750" euler="1.5708 0 0" '
        'size="0.00250 0.00012" material="mat_c55_acrylic_edge" contype="0" conaffinity="0"/>',

        # Horizontal glossy black acrylic bottom plate (z=-0.0345..-0.0315), leaving 13.4 mm exposed spring underneath!
        '          <geom name="c55_bot_plate" type="box" pos="-0.00650 0.00000 -0.03300" size="0.01700 0.00620 0.00150" '
        'material="mat_c55_acrylic" contype="0" conaffinity="0"/>',
        # Mortise-and-tenon tabs keyed into left/right triangular side plates
        '          <geom name="c55_bot_tab_r" type="box" pos="-0.01550 0.00000 -0.03300" size="0.00360 0.00930 0.00145" '
        'material="mat_c55_acrylic_edge" contype="0" conaffinity="0"/>',
        '          <geom name="c55_bot_tab_f" type="box" pos="0.00450 0.00000 -0.03300" size="0.00360 0.00930 0.00145" '
        'material="mat_c55_acrylic_edge" contype="0" conaffinity="0"/>',

        # Upper triangular peak bolt (asymmetric span y=-9.5..+19.8 mm: right side flush on wrist plate with NO right bar; left spans white spacer + c55_par_fore_l)
        f'          <geom name="wrist_pin_bolt" type="cylinder" pos="{peak_x:.5f} 0.00515 {peak_z:.5f}" euler="1.5708 0 0" '
        'size="0.00160 0.01465" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'          <geom name="bolt_w_front" type="cylinder" pos="{peak_x:.5f} 0.00515 {peak_z:.5f}" euler="1.5708 0 0" '
        'size="0.00155 0.01465" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'          <geom name="c55_white_spacer_l" type="cylinder" pos="{peak_x:.5f} 0.01300 {peak_z:.5f}" euler="1.5708 0 0" '
        'size="0.00440 0.00360" material="mat_c55_spacer" contype="0" conaffinity="0"/>',
        f'          <geom name="c55_peak_screw_l" type="cylinder" pos="{peak_x:.5f} 0.02010 {peak_z:.5f}" euler="1.5708 0 0" '
        'size="0.00260 0.00075" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'          <geom name="c55_peak_screw_r" type="cylinder" pos="{peak_x:.5f} -0.00985 {peak_z:.5f}" euler="1.5708 0 0" '
        'size="0.00250 0.00070" material="mat_bolt_silver" contype="0" conaffinity="0"/>',

        # Flush compact silver cap screws + thin washers at lower rear-heel brass standoff (-28.5, -25.5 mm)
        f'          <geom name="c55_rear_washer_l" type="cylinder" pos="{rear_x:.5f} 0.01260 {rear_z:.5f}" euler="1.5708 0 0" '
        'size="0.00320 0.00040" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'          <geom name="c55_rear_washer_r" type="cylinder" pos="{rear_x:.5f} -0.01260 {rear_z:.5f}" euler="1.5708 0 0" '
        'size="0.00320 0.00040" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'          <geom name="c55_rear_screw_l" type="cylinder" pos="{rear_x:.5f} 0.01340 {rear_z:.5f}" euler="1.5708 0 0" '
        'size="0.00230 0.00075" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'          <geom name="c55_rear_screw_r" type="cylinder" pos="{rear_x:.5f} -0.01340 {rear_z:.5f}" euler="1.5708 0 0" '
        'size="0.00230 0.00075" material="mat_bolt_silver" contype="0" conaffinity="0"/>',

        # Flush compact silver Phillips pan-head screws at front low-nose brass standoff (+18.5, -28.8 mm)
        f'          <geom name="c55_front_screw_l" type="cylinder" pos="{front_x:.5f} 0.00960 {front_z:.5f}" euler="1.5708 0 0" '
        'size="0.00240 0.00070" material="mat_bolt_silver" contype="0" conaffinity="0"/>',
        f'          <geom name="c55_front_screw_r" type="cylinder" pos="{front_x:.5f} -0.00960 {front_z:.5f}" euler="1.5708 0 0" '
        'size="0.00240 0.00070" material="mat_bolt_silver" contype="0" conaffinity="0"/>',

        # Full pneumatic push-to-connect fitting mounted on bottom plate (x=+4mm, z=-31.5mm upward): hex base + stem + coral-red collar + collet
        '          <geom name="ee_fitting" type="cylinder" pos="0.00400 0.00000 -0.02985" size="0.00540 0.00165" '
        'material="mat_c55_nut_bevel" contype="0" conaffinity="0"/>',
        '          <geom name="c55_pneu_stem" type="cylinder" pos="0.00400 0.00000 -0.02680" size="0.00415 0.00165" '
        'material="mat_spring_steel" contype="0" conaffinity="0"/>',
        '          <geom name="c55_pneu_red_collar" type="cylinder" pos="0.00400 0.00000 -0.02410" size="0.00470 0.00130" '
        'material="mat_c55_red_collar" contype="0" conaffinity="0"/>',
        '          <geom name="c55_pneu_collet" type="cylinder" pos="0.00400 0.00000 -0.02210" size="0.00315 0.00090" '
        'material="mat_c55_spacer" contype="0" conaffinity="0"/>',
        '          <geom name="c55_pneu_tube_stub" type="cylinder" pos="0.00400 0.00000 -0.01980" size="0.00210 0.00190" '
        'material="mat_c55_tube" contype="0" conaffinity="0"/>',
    ]
    # 3x slim M3 6-faceted metallic golden brass hex standoffs (L=12.4 mm, AF=4.4 mm):
    # 1. Upper peak (-12.0, -11.5 mm), 2. Lower rear-heel (-28.5, -25.5 mm), 3. Front nose (+18.5, -28.8 mm)
    lines.extend(_c55_brass_hex_standoff_geoms("c55_brass_top", peak_x, peak_z, half_len_y=0.00620, af_m=0.00440))
    lines.extend(_c55_brass_hex_standoff_geoms("c55_brass_rear", rear_x, rear_z, half_len_y=0.00620, af_m=0.00440))
    lines.extend(_c55_brass_hex_standoff_geoms("c55_brass_front", front_x, front_z, half_len_y=0.00620, af_m=0.00440))
    return "\n".join(lines)


def _measured_visual_copies(fragment, transform):
    """Keep original invisible inertial geometry, add mass-zero noncolliding visual copy.

    Only visual geoms selected by transform are touched. Runtime uses existing
    names for visible copies; original inertial copies never affect collision.
    """
    root = ET.fromstring("<parts>" + fragment + "</parts>")
    for elem in list(root):
        if elem.tag != "geom":
            continue
        vis = copy.deepcopy(elem)
        if not transform(vis):
            continue
        name = elem.attrib["name"]
        elem.set("name", name + "_baseline_inertia")
        elem.attrib.pop("material", None)
        elem.set("rgba", "0 0 0 0")
        vis.set("mass", "0")
        vis.set("contype", "0")
        vis.set("conaffinity", "0")
        root.append(vis)
    return "\n".join(ET.tostring(e, encoding="unicode") for e in root)


def _c55_measured_wrist_visual_xml():
    def transform(g):
        name = g.attrib.get("name", "")
        if name == "wrist_clevis":  # unchanged physical collider
            return False
        x, y, z = map(float, g.attrib["pos"].split())
        if name.startswith(("c55_front_screw_", "c55_brass_front_")):
            x += C55_MEASURED_FRONT_EXT_M
        g.set("pos", f"{x:.8f} {y:.8f} {z + C55_MEASURED_WRIST_RAISE_M:.8f}")
        if g.attrib.get("mesh") == "mesh_c55_wrist_plate":
            g.set("mesh", "mesh_c55_wrist_plate_measured")
        return True
    return _measured_visual_copies(_c55_wrist_assembly_xml(), transform)


def _c55_measured_forearm_visual_xml(fragment):
    def transform(g):
        if g.attrib.get("name") not in ("c55_fore_brass_0", "c55_fore_brass_1"):
            return False
        g.set("type", "mesh")
        g.set("mesh", "mesh_c55_fore_post_measured")
        g.attrib.pop("size", None)
        g.attrib.pop("euler", None)
        return True
    # The spacing of the plates and screw heads is unverified. Leave it unchanged.
    return _measured_visual_copies(fragment, transform)


def _c55_measured_spring_visual_xml(fragment, nut_to_cup_mm):
    lo = -WRIST_DROP_M + float(nut_to_cup_mm)/1000. + 0.00660 + 0.00052
    hi = max(lo + 0.0005, -0.03450 + C55_MEASURED_WRIST_RAISE_M - 0.00052)
    def transform(g):
        name = g.attrib.get("name", "")
        if name.startswith("spring_ring_"):
            i = int(name.rsplit("_", 1)[-1])
            g.set("mesh", "mesh_c55_spring_coil_measured")
            g.set("pos", f"0 0 {lo + (hi-lo)*(i+0.5)/6.:.8f}")
        elif name == "spring_core":
            top = -0.03150 + C55_MEASURED_WRIST_RAISE_M
            bot = min(top - 0.0010, lo - 0.00052 - 0.0004)
            g.set("pos", f"0 0 {0.5*(bot+top):.8f}")
            g.set("size", f"0.00320 {0.5*(top-bot):.8f}")
        else:
            return False
        return True
    return _measured_visual_copies(fragment, transform)


def _spring_coil_geoms(end_effector_style="legacy", nut_to_cup_mm=14.0):
    """Exposed coil spring rings around central chrome steel plunger rod inside arm_ee."""
    if str(end_effector_style or "legacy") == "c55_real_acrylic":
        z_nut_top = -WRIST_DROP_M + float(nut_to_cup_mm) / 1000.0 + 0.00660
        r_wire = 0.00052
        z_wrist_bot = -0.03450
        # 6 continuous turns strictly bounded within [z_nut_top + r_wire, z_wrist_bot - r_wire] (zero nut clip, zero top stub)
        z_lo = z_nut_top + r_wire
        z_hi = max(z_lo + 0.0005, z_wrist_bot - r_wire)
        n_coils = 6
        zs = [z_lo + (z_hi - z_lo) * ((i + 0.5) / float(n_coils)) for i in range(n_coils)]
        z_core_top = -0.03150
        z_core_bot = min(z_core_top - 0.0010, z_nut_top - 0.0004)
        z_mid = 0.5 * (z_core_top + z_core_bot)
        hz_rod = max(0.0040, 0.5 * (z_core_top - z_core_bot))
        lines = [
            f'          <geom name="spring_core" type="cylinder" pos="0 0 {z_mid:.5f}" size="0.00320 {hz_rod:.5f}" '
            'material="mat_spring_steel" contype="0" conaffinity="0"/>'
        ]
        for i, zv in enumerate(zs):
            lines.append(
                f'          <geom name="spring_ring_{i}" type="mesh" mesh="mesh_c55_spring_coil" '
                f'pos="0 0 {zv:.5f}" material="mat_spring_steel" contype="0" conaffinity="0"/>'
            )
        return "\n".join(lines)
    zs = (-0.0466, -0.0434, -0.0402, -0.0370, -0.0338)
    lines = [
        '          <geom name="spring_core" type="cylinder" pos="0 0 -0.04000" size="0.00240 0.00900" '
        'material="mat_shaft" contype="0" conaffinity="0"/>'
    ]
    for i, zv in enumerate(zs):
        lines.append(
            f'          <geom name="spring_ring_{i}" type="cylinder" pos="0 0 {zv:.5f}" '
            f'size="0.00380 0.00035" material="mat_silver" contype="0" conaffinity="0"/>'
        )
    return "\n".join(lines)


def _target_zone_geoms(targets):
    """Build MJCF assets, worldbody geoms (static mats or movable rigid-body bowls), and init qpos."""
    assets = []
    bodies = []
    target_qpos_parts = []
    for idx, t in enumerate(targets or []):
        kind = str(t.get("kind", "mat"))
        movable = bool(t.get("movable", kind == "bowl"))
        mass = max(0.08, float(t.get("mass", 0.32)))
        px, py = t["pos_m"]
        L_mm, W_mm, H_mm = t["size_mm"]
        hx, hy, hh = L_mm / 2000.0, W_mm / 2000.0, H_mm / 2000.0
        wall_m = float(t.get("wall_mm", 6.0)) / 1000.0
        yaw_r = math.radians(float(t.get("yaw_deg", 0.0)))
        rgb = hex_to_rgb01(t.get("color", "#3ea868"))
        rim_rgb = [round(min(1.0, c * 1.12), 4) for c in rgb]
        mat_base = f"mat_target_{idx}"
        mat_rim = f"mat_target_rim_{idx}"
        assets.append(
            f'    <material name="{mat_base}" rgba="{_fmt(rgb)} 1.0" specular="0.06" shininess="0.12" reflectance="0.0"/>\n'
            f'    <material name="{mat_rim}" rgba="{_fmt(rim_rgb)} 1.0" specular="0.10" shininess="0.18" reflectance="0.0"/>'
        )
        if kind == "bowl":
            base_h = 0.0030
            rim_h = max(0.006, hh * 2.0)
            rim_hz = 0.5 * rim_h
            rim_cz = base_h + rim_hz
            wt = min(wall_m, 0.25 * min(hx, hy))
            m_base = round(mass * 0.56, 4)
            m_wall = round(mass * 0.11, 4)
            joint_xml = f'\n      <freejoint name="j_target_{idx}"/>' if movable else ""
            bz = 0.0
            fric = "1.10 0.008 0.0005" if movable else "0.95 0.005 0.0001"
            bodies.append(
                f'''    <body name="target_{idx}" pos="{px:.5f} {py:.5f} {bz:.5f}" euler="0 0 {yaw_r:.5f}">{joint_xml}
      <geom name="target_{idx}_base" type="box" pos="0 0 {0.5 * base_h:.5f}" size="{hx:.5f} {hy:.5f} {0.5 * base_h:.5f}"
            material="{mat_base}" mass="{m_base:.4f}" friction="{fric}" condim="4" contype="1" conaffinity="1"/>
      <geom name="target_{idx}_wall_px" type="box" pos="{hx - 0.5 * wt:.5f} 0 {rim_cz:.5f}" size="{0.5 * wt:.5f} {hy:.5f} {rim_hz:.5f}"
            material="{mat_rim}" mass="{m_wall:.4f}" friction="0.85 0.005 0.0001" condim="4" contype="1" conaffinity="1"/>
      <geom name="target_{idx}_wall_nx" type="box" pos="{-(hx - 0.5 * wt):.5f} 0 {rim_cz:.5f}" size="{0.5 * wt:.5f} {hy:.5f} {rim_hz:.5f}"
            material="{mat_rim}" mass="{m_wall:.4f}" friction="0.85 0.005 0.0001" condim="4" contype="1" conaffinity="1"/>
      <geom name="target_{idx}_wall_py" type="box" pos="0 {hy - 0.5 * wt:.5f} {rim_cz:.5f}" size="{max(0.004, hx - wt):.5f} {0.5 * wt:.5f} {rim_hz:.5f}"
            material="{mat_rim}" mass="{m_wall:.4f}" friction="0.85 0.005 0.0001" condim="4" contype="1" conaffinity="1"/>
      <geom name="target_{idx}_wall_ny" type="box" pos="0 {-(hy - 0.5 * wt):.5f} {rim_cz:.5f}" size="{max(0.004, hx - wt):.5f} {0.5 * wt:.5f} {rim_hz:.5f}"
            material="{mat_rim}" mass="{m_wall:.4f}" friction="0.85 0.005 0.0001" condim="4" contype="1" conaffinity="1"/>
    </body>'''
            )
            if movable:
                half_yaw = 0.5 * yaw_r
                target_qpos_parts.append(
                    f"{px:.5f} {py:.5f} {bz:.5f} {math.cos(half_yaw):.6f} 0.0 0.0 {math.sin(half_yaw):.6f}"
                )
        else:
            mat_hz = max(0.0008, min(0.002, hh))
            bodies.append(
                f'''    <body name="target_{idx}" pos="{px:.5f} {py:.5f} 0.00000" euler="0 0 {yaw_r:.5f}">
      <geom name="target_{idx}_mat" type="box" pos="0 0 {mat_hz:.5f}" size="{hx:.5f} {hy:.5f} {mat_hz:.5f}"
            material="{mat_base}" contype="0" conaffinity="0"/>
    </body>'''
            )
    return "\n".join(assets), "\n".join(bodies), target_qpos_parts


def _hex_nut_geoms(nut_style="matte_cyl", nut_to_cup_mm=13.5, end_effector_style="legacy"):
    """Build legacy nut or high-fidelity c55 machined chamfered metallic hex nut with exact nut_bottom_site."""
    nut_bottom_z = -WRIST_DROP_M + float(nut_to_cup_mm) / 1000.0
    nut_center_z = nut_bottom_z + 0.00300
    chamfer_z = nut_center_z + 0.00295
    site_line = (
        f'            <site name="nut_bottom_site" pos="0 0.00025 {nut_bottom_z:.5f}" '
        f'size="0.0015" rgba="0 0 0 0"/>'
    )
    if str(end_effector_style or "legacy") == "c55_real_acrylic":
        nut_mid_z = nut_bottom_z + 0.00370
        top_bevel_z = nut_bottom_z + 0.00630
        lines = [
            # Preserve exact collision geom name/footprint while rendering high-fidelity chamfered 6-sided warm-silver hex nut (~12.6 mm AF, 6.6 mm H)
            f'            <geom name="hex_nut" type="cylinder" pos="0 0.00025 {nut_mid_z:.5f}" '
            'size="0.00740 0.00370" rgba="0 0 0 0" mass="0.025" contype="4" conaffinity="1"/>',
            '            <geom name="hex_nut_vis" type="mesh" mesh="mesh_c55_hex_nut" pos="0 0.00025 0.00000" '
            'material="mat_c55_nut_metal" contype="0" conaffinity="0"/>',
            f'            <geom name="hex_nut_chamfer" type="cylinder" pos="0 0.00025 {top_bevel_z:.5f}" '
            'size="0.00565 0.00028" material="mat_c55_nut_bevel" contype="0" conaffinity="0"/>',
            site_line,
        ]
        return "\n".join(lines)
    if str(nut_style or "matte_cyl") == "metallic_hex":
        lines = [
            f'            <geom name="hex_nut" type="box" pos="0 0.00025 {nut_center_z:.5f}" euler="0 0 0.00000" '
            'size="0.00537 0.00310 0.00300" material="mat_nut_metal" mass="0.010" contype="4" conaffinity="1"/>',
            f'            <geom name="hex_nut_f1" type="box" pos="0 0.00025 {nut_center_z:.5f}" euler="0 0 1.04720" '
            'size="0.00537 0.00310 0.00300" material="mat_nut_metal" mass="0.008" contype="0" conaffinity="0"/>',
            f'            <geom name="hex_nut_f2" type="box" pos="0 0.00025 {nut_center_z:.5f}" euler="0 0 2.09440" '
            'size="0.00537 0.00310 0.00300" material="mat_nut_metal" mass="0.007" contype="0" conaffinity="0"/>',
            f'            <geom name="hex_nut_chamfer" type="cylinder" pos="0 0.00025 {chamfer_z:.5f}" '
            'size="0.00515 0.00025" material="mat_nut_glint" contype="0" conaffinity="0"/>',
            f'            <geom name="hex_nut_glint" type="box" pos="-0.0045 -0.0022 {nut_center_z:.5f}" euler="0 0 0.52360" '
            'size="0.00028 0.00180 0.00240" material="mat_nut_glint" contype="0" conaffinity="0"/>',
            f'            <geom name="hex_nut_shade" type="box" pos="-0.0044 0.0026 {nut_center_z:.5f}" euler="0 0 -0.52360" '
            'size="0.00028 0.00190 0.00245" material="mat_nut" contype="0" conaffinity="0"/>',
            site_line,
        ]
        return "\n".join(lines)
    return (
        '            <!-- Dark metallic hex nut (z_from_cup = 0.0135 .. 0.0195 -> z_local = -0.0545 .. -0.0485, diameter 12.4 mm) -->\n'
        f'            <geom name="hex_nut" type="cylinder" pos="0 0.00025 {nut_center_z:.5f}" size="0.00620 0.00300"\n'
        '                  material="mat_nut" mass="0.025" contype="4" conaffinity="1"/>\n'
        + site_line
    )


def _lights_xml(lp, fill_diffuse, soft_shadow=False, metallic_nut=False, side_fill_diffuse=None, c55_metal_glint=False, varnish_glare=False):
    """Build world lighting XML; soft_shadow casts a clean single key-light shadow + shadowless secondary fill."""
    cs = "true" if lp["castshadow"] else "false"
    lines = []
    if soft_shadow and lp["castshadow"]:
        px, py, pz = lp["pos"]
        offsets = (
            ("key_light", (0.0, 0.0, 0.0), 0.65, cs),
            ("key_light_s", (-0.04, 0.055, 0.01), 0.35, "false"),
        )
        for name, (ox, oy, oz), wt, light_cs in offsets:
            lx, ly, lz = px + ox, py + oy, pz + oz
            dx, dy, dz = 0.35 - lx, 0.0 - ly, 0.0 - lz
            nrm = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
            sub_diff = [round(v * wt, 4) for v in lp["diffuse"]]
            spec_v = 0.24 if metallic_nut else 0.10
            lines.append(
                f'    <light name="{name}" pos="{_fmt((lx, ly, lz))}" dir="{_fmt((dx / nrm, dy / nrm, dz / nrm))}" '
                f'directional="true" castshadow="{light_cs}" diffuse="{_fmt(sub_diff)}" ambient="0 0 0" '
                f'specular="{spec_v:.2f} {spec_v:.2f} {spec_v:.2f}"/>'
            )
    else:
        spec_v = 0.36 if metallic_nut else (0.52 if varnish_glare else 0.14)
        lines.append(
            f'    <light name="key_light" pos="{_fmt(lp["pos"])}" dir="{_fmt(lp["dir"])}" directional="true"\n'
            f'           castshadow="{cs}" diffuse="{_fmt(lp["diffuse"])}"\n'
            f'           ambient="0 0 0" specular="{spec_v:.2f} {spec_v:.2f} {spec_v:.2f}"/>'
        )
    lines.append(
        f'    <light name="fill_light" pos="0.0 0.0 2.0" dir="0.0 0.0 -1.0" directional="true"\n'
        f'           castshadow="false" diffuse="{_fmt(fill_diffuse)}" ambient="0 0 0" specular="0 0 0"/>'
    )
    if side_fill_diffuse is not None and any(v > 1e-4 for v in side_fill_diffuse):
        # Shadowless low-elevation indoor room/floor bounce fill lifting block vertical faces to real 51-57% top ratio
        sf_r = [round(v * 0.85, 4) for v in side_fill_diffuse]
        lines.append(
            f'    <light name="room_bounce_front" pos="-1.2 -0.3 0.45" dir="0.91 0.22 -0.35" directional="true"\n'
            f'           castshadow="false" diffuse="{_fmt(side_fill_diffuse)}" ambient="0 0 0" specular="0.04 0.04 0.04"/>'
        )
        lines.append(
            f'    <light name="room_bounce_side" pos="-0.6 1.1 0.40" dir="0.52 -0.80 -0.30" directional="true"\n'
            f'           castshadow="false" diffuse="{_fmt(sf_r)}" ambient="0 0 0" specular="0.04 0.04 0.04"/>'
        )
    if metallic_nut:
        lines.append(
            '    <light name="nut_spec_light" pos="0.10 -0.22 0.72" dir="0.14 0.30 -0.94" directional="false"\n'
            '           cutoff="100" exponent="0.5" attenuation="1 0 0" castshadow="false"\n'
            '           diffuse="0 0 0" ambient="0 0 0" specular="0.34 0.34 0.34"/>'
        )
    if c55_metal_glint:
        # Front-right & left-side specular-only metallic glint lights (zero diffuse impact; gleaming chrome nut & gold brass in 3/4 + side while keeping rear USB nut dark/high-contrast!)
        lines.append(
            '    <light name="c55_glint_fr" pos="0.80 -0.75 0.65" dir="-0.58 0.62 -0.53" directional="true"\n'
            '           castshadow="false" diffuse="0 0 0" ambient="0 0 0" specular="0.82 0.80 0.76"/>'
        )
        lines.append(
            '    <light name="c55_glint_side" pos="0.45 0.90 0.62" dir="-0.30 -0.82 -0.48" directional="true"\n'
            '           castshadow="false" diffuse="0 0 0" ambient="0 0 0" specular="0.72 0.72 0.74"/>'
        )
    if varnish_glare:
        # Specular-only overhead ceiling-lamp reflection sheen targeting glossy-varnish block clear-coat top faces (zero diffuse impact on matte floor/sides)
        lines.append(
            '    <light name="c55_varnish_glare" pos="1.35 0.14 2.15" dir="-0.53 -0.05 -0.85" directional="true"\n'
            '           castshadow="false" diffuse="0 0 0" ambient="0 0 0" specular="0.92 0.90 0.84"/>'
        )
    return "\n".join(lines)


def build_mjcf(cfg=None):
    """Generate complete MuJoCo 4.0 MJCF XML string with official CAD Crobot STL meshes."""
    c = normalize_scene_config(cfg)
    pitch = float(c["camera_pitch_deg"])
    yaw_deg = float(c.get("camera_yaw_deg", 0.0))
    roll_deg = float(c.get("camera_roll_deg", 0.0))
    th = math.radians(pitch)
    cam_xyaxes = camera_xyaxes_from_rpy(pitch, yaw_deg=yaw_deg, roll_deg=roll_deg)
    cam_off_mm = c.get("camera_offset_mm") or [0.0, 0.0, 0.0]
    cam_pos = (
        CAM_POS_LOCAL[0] + float(cam_off_mm[0]) / 1000.0,
        CAM_POS_LOCAL[1] + float(cam_off_mm[1]) / 1000.0,
        CAM_POS_LOCAL[2] + float(cam_off_mm[2]) / 1000.0,
    )
    cam_intr = c.get("camera_intrinsics")
    if isinstance(cam_intr, dict) and all(k in cam_intr for k in ("fx", "fy", "cx", "cy")):
        iw, ih = (int(cam_intr.get("image_wh", [640, 480])[0]), int(cam_intr.get("image_wh", [640, 480])[1]))
        fx_v = float(cam_intr["fx"])
        fy_v = float(cam_intr["fy"])
        ppx = 0.5 * iw - float(cam_intr["cx"])
        ppy = 0.5 * ih - float(cam_intr["cy"])
        robot_cam_xml = (
            f'<camera name="robot_cam" pos="{_fmt(cam_pos)}" xyaxes="{_fmt(cam_xyaxes)}" '
            f'resolution="{iw} {ih}" sensorsize="{iw * 1e-5:.5f} {ih * 1e-5:.5f}" '
            f'focalpixel="{fx_v:.6f} {fy_v:.6f}" principalpixel="{ppx:.6f} {ppy:.6f}"/>'
        )
        if (
            bool(cam_intr.get("apply_lens_distortion", True))
            and isinstance(cam_intr.get("dist_coeffs"), (list, tuple))
            and any(abs(float(v)) > 1e-7 for v in cam_intr["dist_coeffs"])
        ):
            ow = iw + 2 * DISTORT_OVERSCAN_X
            oh = ih + 2 * DISTORT_OVERSCAN_Y
            robot_cam_xml += (
                f'\n      <camera name="robot_cam_wide" pos="{_fmt(cam_pos)}" xyaxes="{_fmt(cam_xyaxes)}" '
                f'resolution="{ow} {oh}" sensorsize="{ow * 1e-5:.5f} {oh * 1e-5:.5f}" '
                f'focalpixel="{fx_v:.6f} {fy_v:.6f}" principalpixel="{ppx:.6f} {ppy:.6f}"/>'
            )
    else:
        robot_cam_xml = (
            f'<camera name="robot_cam" pos="{_fmt(cam_pos)}" xyaxes="{_fmt(cam_xyaxes)}" '
            f'fovy="{CAM_FOVY_DEG:.4f}"/>'
        )

    fl_cfg = c["floor"]
    fl_rgb1, fl_rgb2 = floor_texture_colors(fl_cfg)
    fl_refl = float(fl_cfg.get("reflectance", 0.0))
    fl_spec = float(fl_cfg.get("specular", 0.03))
    fl_shin = 0.24 if fl_spec > 0.08 else 0.08
    fl_tex = fl_cfg.get("texture", "matte_desk")
    car_cfg = c["car"]
    ee_style = str(car_cfg.get("end_effector_style", "legacy"))
    cad_arm = ee_style == "c55_real_acrylic" and car_cfg.get("c55_cad_arm_visual") is True
    measured_wrist = cad_arm or (ee_style == "c55_real_acrylic" and car_cfg.get("c55_measured_wrist_visual") is True)
    reference_cup = ee_style == "c55_real_acrylic" and car_cfg.get("c55_reference_cup_visual") is True
    wall_cfg = c.get("wall") or {}
    wall_rgb = hex_to_rgb01(wall_cfg.get("color", "#ededeb"), default=(0.93, 0.93, 0.91))
    wall_x = float(wall_cfg.get("x_m", 1.35))
    extended_floor = (ee_style == "c55_real_acrylic") or (wall_x >= 2.4)
    if fl_tex == "wood" and ee_style == "c55_real_acrylic":
        tex_repeat = "4 8"
        floor_tex_xml = f'<texture name="floor_tex" type="2d" builtin="flat" rgb1="{_fmt(fl_rgb1)}" width="1024" height="1024"/>'
    elif fl_tex == "wood":
        tex_repeat = "60 12"
        floor_tex_xml = f'<texture name="floor_tex" type="2d" builtin="checker" rgb1="{_fmt(fl_rgb1)}" rgb2="{_fmt(fl_rgb2)}" width="512" height="512"/>'
    elif fl_tex == "matte_grid":
        tex_repeat = "36 36"
        floor_tex_xml = f'<texture name="floor_tex" type="2d" builtin="checker" rgb1="{_fmt(fl_rgb1)}" rgb2="{_fmt(fl_rgb2)}" width="512" height="512"/>'
    elif fl_tex == "matte_desk":
        tex_repeat = "6 6"
        floor_tex_xml = f'<texture name="floor_tex" type="2d" builtin="flat" rgb1="{_fmt(fl_rgb1)}" width="512" height="512"/>'
    else:
        tex_repeat = "40 40"
        floor_tex_xml = f'<texture name="floor_tex" type="2d" builtin="checker" rgb1="{_fmt(fl_rgb1)}" rgb2="{_fmt(fl_rgb2)}" width="512" height="512"/>'

    lp = light_params_from_config(c["lighting"])
    shadow_clip = float(c["lighting"].get("shadow_clip", 0.60))
    fill_scale = float(c["lighting"].get("fill_intensity", 0.42))
    fill_diffuse = [round(v * fill_scale, 4) for v in c["lighting"]["tint_rgb"]]
    side_fill_scale = float(c["lighting"].get("side_fill_intensity", 0.0))
    side_fill_diffuse = [round(v * side_fill_scale, 4) for v in c["lighting"]["tint_rgb"]] if side_fill_scale > 1e-4 else None
    soft_shadow = bool(c["lighting"].get("soft_shadow", False))

    car_x = float(car_cfg.get("x", 0.0))
    car_y = float(car_cfg.get("y", 0.0))
    car_yaw_rad = math.radians(float(car_cfg.get("yaw_deg", 0.0)))
    nut_style = str(car_cfg.get("nut_style", "matte_cyl"))
    nut_to_cup_mm = float(car_cfg.get("nut_to_cup_mm", 13.5))
    cup_lip_radius_mm = float(car_cfg.get("cup_lip_radius_mm", 10.5))
    cup_mouth_r_m = 0.01100 if abs(cup_lip_radius_mm - 10.5) < 1e-6 else (cup_lip_radius_mm / 1000.0)
    cup_mouth_rim_r_m = cup_mouth_r_m + 0.00040
    arm_scale = car_cfg.get("arm_scale") if isinstance(car_cfg.get("arm_scale"), dict) else None
    z_drift_deg = float((c.get("noise") or {}).get("arm_z_drift_deg", 0.0))
    arm_local_m = apply_z_drift_to_local_m(
        arm_cmd_to_local_m(car_cfg.get("arm_xyz", [250.0, 0.0, 62.0]), arm_scale=arm_scale),
        drift_deg=z_drift_deg,
    )
    q_yaw, r_w, z_rel = arm_local_m_to_turret_rz(arm_local_m)
    if ee_style == "c55_real_acrylic":
        q_sh, q_el = arm_rz_to_sh_el(
            r_w, z_rel, wrist_pin_dx=C55_WRIST_REAR_DX, wrist_pin_dz=C55_WRIST_REAR_DZ
        )
    else:
        q_sh, q_el = arm_rz_to_sh_el(r_w, z_rel)
    resolved_blocks = resolve_block_poses(c["blocks"])
    has_varnish_blocks = any(str(b.get("finish") or "matte").strip().lower() == "glossy_varnish" for b in resolved_blocks)
    lights_xml = _lights_xml(
        lp, fill_diffuse, soft_shadow=soft_shadow,
        metallic_nut=(nut_style == "metallic_hex" and ee_style != "c55_real_acrylic"),
        side_fill_diffuse=side_fill_diffuse,
        c55_metal_glint=(ee_style == "c55_real_acrylic"),
        varnish_glare=has_varnish_blocks,
    )
    hex_nut_xml = _hex_nut_geoms(nut_style, nut_to_cup_mm=nut_to_cup_mm, end_effector_style=ee_style)
    cad_meshes_xml = _cad_mesh_assets_xml()
    if ee_style == "c55_real_acrylic":
        cad_meshes_xml = cad_meshes_xml + "\n" + _c55_procedural_meshes_xml(nut_to_cup_mm=nut_to_cup_mm, cup_mouth_r_m=cup_mouth_r_m, measured=measured_wrist)
        if reference_cup:
            cad_meshes_xml += "\n" + _c55_reference_cup_mesh_xml(nut_to_cup_mm)

    block_assets = []
    block_bodies = []
    weld_lines = []
    block_qpos_parts = []
    for idx, b in enumerate(resolved_blocks):
        bname = escape(b["name"])
        mat_name = f"mat_{bname}"
        b_rgb = hex_to_rgb01(b["color"])
        L_mm, W_mm, H_mm = b["size_mm"]
        hx, hy, hz = L_mm / 2000.0, W_mm / 2000.0, H_mm / 2000.0
        px, py = b["pos_m"]
        bottom_z = float(b.get("bottom_z", b.get("z_m", 0.0)))
        pz = bottom_z + hz + 0.0004
        yaw_r = math.radians(float(b["yaw_deg"]))
        finish = str(b.get("finish") or "matte").strip().lower()
        rough = float(b.get("roughness", 0.65))
        if finish == "glossy_varnish":
            spec = round(float(b["specular"]), 3) if b.get("specular") is not None else 0.96
            shin = round(float(b["shininess"]), 3) if b.get("shininess") is not None else 0.16
            refl = round(float(b["reflectance"]), 3) if b.get("reflectance") is not None else 0.06
        else:
            spec = round(float(b["specular"]), 3) if b.get("specular") is not None else round(max(0.05, min(0.6, 1.0 - rough)) * 0.5, 3)
            shin = round(float(b["shininess"]), 3) if b.get("shininess") is not None else round(max(0.05, min(0.8, 1.0 - rough)) * 0.6, 3)
            refl = round(float(b["reflectance"]), 3) if b.get("reflectance") is not None else 0.02

        tex_name = f"tex_{bname}"
        blk_tex_dim = 128 if ee_style == "c55_real_acrylic" else 64
        block_assets.append(
            f'    <texture name="{tex_name}" type="2d" builtin="flat" rgb1="{_fmt(b_rgb)}" width="{blk_tex_dim}" height="{blk_tex_dim}"/>\n'
            f'    <material name="{mat_name}" texture="{tex_name}" texuniform="true" texrepeat="16 16" specular="{spec}" shininess="{shin}" reflectance="{refl}"/>'
        )
        varnish_cap_xml = ""
        if finish == "glossy_varnish":
            # Thin visual-only Fresnel clear-coat polyurethane top sheen (controlled satin-varnish glare without chalky pastel washout)
            luma_b = 0.299 * b_rgb[0] + 0.587 * b_rgb[1] + 0.114 * b_rgb[2]
            coat_alpha = round(min(0.24, max(0.06, 0.04 + 0.18 * luma_b)), 3)
            coat_mat = f"mat_{bname}_varnish"
            block_assets.append(
                f'    <material name="{coat_mat}" rgba="1.00 0.99 0.94 {coat_alpha:.3f}" emission="{round(0.015 + 0.08 * luma_b, 3):.3f}" '
                f'specular="1.00" shininess="{shin}" reflectance="0.14"/>'
            )
            varnish_cap_xml = (
                f'\n      <geom name="geom_block_{idx}_varnish" type="box" pos="0 0 {hz + 0.00012:.5f}" '
                f'size="{max(0.002, hx - 0.0006):.5f} {max(0.002, hy - 0.0006):.5f} 0.00008" '
                f'material="{coat_mat}" contype="0" conaffinity="0"/>'
            )
        blk_fric = str(b.get("friction") or "0.95 0.005 0.0001")
        blk_prio_xml = ' priority="1"' if b.get("friction") is not None else ""
        block_bodies.append(
            f'''    <body name="block_{idx}" pos="{px:.5f} {py:.5f} {pz:.5f}" euler="0 0 {yaw_r:.5f}">
      <freejoint name="j_block_{idx}"/>
      <geom name="geom_block_{idx}" type="box" size="{hx:.5f} {hy:.5f} {hz:.5f}" material="{mat_name}"
            mass="{float(b.get("mass", 0.08)):.4f}" friction="{blk_fric}"{blk_prio_xml} condim="4"
            solimp="0.95 0.99 0.001" solref="0.004 1"/>{varnish_cap_xml}
    </body>'''
        )
        weld_lines.append(
            f'    <weld name="suction_weld_{idx}" body1="cup_plunger" body2="block_{idx}" active="false" '
            f'solref="0.008 1" solimp="0.95 0.995 0.001"/>'
        )
        half_yaw = 0.5 * yaw_r
        block_qpos_parts.append(
            f"{px:.5f} {py:.5f} {pz:.5f} {math.cos(half_yaw):.6f} 0.0 0.0 {math.sin(half_yaw):.6f}"
        )

    # Pad texture pool to MIN_TEX_SLOTS so MjrContext can be reused across presets with zero leak
    cur_tex_count = 2 + len(resolved_blocks)  # sky_tex + floor_tex + block textures
    for pad_i in range(max(0, MIN_TEX_SLOTS - cur_tex_count)):
        block_assets.append(
            f'    <texture name="pad_tex_{pad_i}" type="2d" builtin="flat" rgb1="0.5 0.5 0.5" width="4" height="4"/>'
        )
    target_assets_xml, target_bodies_xml, target_qpos_parts = _target_zone_geoms(c.get("targets") or [])

    blocks_asset_xml = "\n".join(block_assets) + ("\n" + target_assets_xml if target_assets_xml else "")
    blocks_body_xml = "\n".join(block_bodies) + ("\n" + target_bodies_xml if target_bodies_xml else "")
    welds_xml = "\n".join(weld_lines)
    spring_xml = _spring_coil_geoms(end_effector_style=ee_style, nut_to_cup_mm=nut_to_cup_mm)
    standoffs_xml = _brass_standoffs_xml()
    fourbar_xml = _fourbar_linkage_geoms_xml(end_effector_style=ee_style)
    if measured_wrist:
        fourbar_xml = _c55_measured_forearm_visual_xml(fourbar_xml)
        spring_xml = _c55_measured_spring_visual_xml(spring_xml, nut_to_cup_mm)
    extra_qpos_parts = block_qpos_parts + target_qpos_parts
    if ee_style == "c55_real_acrylic":
        stat_xml = '<statistic center="0.20 0.0 0.08" extent="0.62"/>'
        arm_mat_xml = '<material name="mat_cad_arm" rgba="0.0920 0.1000 0.1160 1.0" specular="0.82" shininess="0.88" reflectance="0.10"/>'
        c55_ee_materials_xml = (
            '\n    <material name="mat_c55_acrylic" rgba="0.0950 0.1030 0.1200 1.0" specular="0.88" shininess="0.92" reflectance="0.12"/>'
            '\n    <material name="mat_c55_acrylic_edge" rgba="0.2200 0.2300 0.2500 1.0" specular="0.52" shininess="0.60"/>'
            '\n    <material name="mat_c55_brass" rgba="0.8200 0.6400 0.2100 1.0" specular="1.00" shininess="0.96" reflectance="0.42"/>'
            '\n    <material name="mat_c55_spacer" rgba="0.9850 0.9820 0.9650 1.0" emission="0.34" specular="0.24" shininess="0.32"/>'
            '\n    <material name="mat_c55_red_collar" rgba="0.9400 0.2400 0.1400 1.0" specular="0.38" shininess="0.48"/>'
            '\n    <material name="mat_c55_tube" rgba="0.9650 0.9650 0.9550 0.88" emission="0.16" specular="0.30" shininess="0.38"/>'
            '\n    <material name="mat_spring_steel" rgba="0.8800 0.9000 0.9250 1.0" specular="1.00" shininess="0.72" reflectance="0.65"/>'
            '\n    <material name="mat_c55_thread_rod" rgba="0.7800 0.8000 0.8250 1.0" specular="0.96" shininess="0.72" reflectance="0.50"/>'
            '\n    <material name="mat_c55_nut_metal" rgba="0.5200 0.5050 0.4750 1.0" specular="1.00" shininess="0.52" reflectance="0.52"/>'
            '\n    <material name="mat_c55_nut_bevel" rgba="0.8800 0.8650 0.8350 1.0" specular="1.00" shininess="0.88" reflectance="0.64"/>'
            '\n    <material name="mat_c55_cup" rgba="0.9850 0.9620 0.9200 1.0" emission="0.0" specular="0.20" shininess="0.24" reflectance="0.02"/>'
            '\n    <material name="mat_c55_cup_bore" rgba="0.4400 0.4400 0.4600 0.18" emission="0.0" specular="0.08" shininess="0.12"/>'
            '\n    <material name="mat_c55_servo_blue" rgba="0.0950 0.3900 0.8000 1.0" specular="0.72" shininess="0.80" reflectance="0.10"/>'
        )
        if reference_cup:
            c55_ee_materials_xml += (
                '\n    <material name="mat_c55_reference_cup" rgba="0.9900 0.9780 0.9400 1.0" '
                'emission="0.18" specular="0.22" shininess="0.28" reflectance="0.02"/>'
                '\n    <material name="mat_c55_reference_lip" rgba="0.9900 0.9780 0.9400 0.84" '
                'emission="0.18" specular="0.22" shininess="0.28" reflectance="0.02"/>'
            )
        wrist_visual_xml = _c55_measured_wrist_visual_xml() if measured_wrist else _c55_wrist_assembly_xml()
        if cad_arm:
            import cad_arm_visual
            arm_assets, fourbar_xml, wrist_visual_xml = cad_arm_visual.build(
                load_mesh_assets(), fourbar_xml, wrist_visual_xml,
                C55_WRIST_REAR_DX, C55_WRIST_REAR_DZ + C55_MEASURED_WRIST_RAISE_M)
            cad_meshes_xml += "\n" + arm_assets
        z_cup_top = -WRIST_DROP_M + float(nut_to_cup_mm) / 1000.0
        cup_fric = str(car_cfg.get("cup_friction") or "0.02 0.001 0.0001")
        cup_prio_xml = ' priority="2"' if car_cfg.get("cup_friction") is not None else ""
        cup_visual_xml = (
            '            <!-- Invisible physics colliders identical to legacy + smooth translucent frosted silicone bell cup -->\n'
            '            <geom name="cup_neck" type="cylinder" pos="0 0 -0.05680" size="0.00650 0.00230"\n'
            '                  rgba="0 0 0 0" mass="0.01" contype="4" conaffinity="1"/>\n'
            '            <geom name="cup_bellows" type="cylinder" pos="0 0 -0.06130" size="0.00900 0.00230"\n'
            '                  rgba="0 0 0 0" mass="0.01" contype="4" conaffinity="1"/>\n'
            f'            <geom name="cup_mouth" type="cylinder" pos="0 0 -0.06575" size="{cup_mouth_r_m:.5f} 0.00225"\n'
            f'                  rgba="0 0 0 0" mass="0.02" friction="{cup_fric}"{cup_prio_xml} condim="4"\n'
            '                  contype="4" conaffinity="1" solimp="0.95 0.99 0.001" solref="0.01 1"/>\n'
            f'            <geom name="cup_bore_vis" type="cylinder" pos="0 0 {z_cup_top - 0.00265:.5f}" size="0.00310 0.00255"\n'
            '                  material="mat_c55_cup_bore" contype="0" conaffinity="0"/>\n'
            '            <geom name="cup_bell_vis" type="mesh" mesh="mesh_c55_bell_cup" pos="0 0 0"\n'
            '                  material="mat_c55_cup" contype="0" conaffinity="0"/>\n'
            '            <site name="cup_mouth_site" pos="0 0 -0.06800" size="0.002" rgba="0 0 0 0"/>'
        )
        if reference_cup:
            def reference_cup_transform(g):
                if g.attrib.get("name") != "cup_bell_vis":
                    return False
                g.set("mesh", "mesh_c55_reference_cup")
                g.set("material", "mat_c55_reference_cup")
                return True
            # Keep the original hidden inertial mesh. Do not stack this on the
            # measured-wrist copy, which already retains that same inertial mesh.
            cup_visual_xml = _measured_visual_copies(cup_visual_xml, reference_cup_transform)
            cup_visual_xml += (
                '\n<geom name="cup_reference_lip_vis" type="mesh" mesh="mesh_c55_reference_lip" '
                'pos="0 0 0" material="mat_c55_reference_lip" mass="0" contype="0" conaffinity="0"/>'
            )
        elif measured_wrist:
            def cup_transform(g):
                if g.attrib.get("name") == "cup_bell_vis":
                    g.set("mesh", "mesh_c55_bell_cup_measured")
                    return True
                return False
            cup_visual_xml = _measured_visual_copies(cup_visual_xml, cup_transform)
    else:
        stat_xml = '<statistic center="0.28 0.0 0.10" extent="1.05"/>'
        arm_mat_xml = '<material name="mat_cad_arm" rgba="0.1180 0.1320 0.1550 1.0" specular="0.36" shininess="0.46" reflectance="0.02"/>'
        c55_ee_materials_xml = ""
        wrist_visual_xml = (
            '          <!-- Official CAD end_link visual aligned so its (0,0,0) wrist pin meets forearm tip and flange sits at z=-0.0320 -->\n'
            f'          <geom name="cad_end_link" type="mesh" mesh="mesh_end_link" pos="{WRIST_PIN_DX:.5f} 0.00000 {WRIST_PIN_DZ:.5f}"\n'
            '                material="mat_cad_arm" contype="0" conaffinity="0"/>\n'
            '          <geom name="wrist_clevis" type="box" pos="-0.002 0 -0.0138" size="0.0070 0.0098 0.0175"\n'
            '                rgba="0 0 0 0" mass="0.02" contype="4" conaffinity="1"/>\n'
            f'          <geom name="wrist_pin_bolt" type="cylinder" pos="{WRIST_PIN_DX:.5f} 0.00000 {WRIST_PIN_DZ:.5f}" euler="1.5708 0 0"\n'
            '                size="0.00360 0.01850" material="mat_bolt_silver" contype="0" conaffinity="0"/>\n'
            '          <!-- Silver hex pin through real CAD front clevis lobe on end_link.STL (W_front = W + (PAR_FRONT_DR, PAR_FRONT_DZ)) -->\n'
            f'          <geom name="bolt_w_front" type="cylinder" pos="{WRIST_PIN_DX + PAR_FRONT_DR:.5f} 0.00000 {WRIST_PIN_DZ + PAR_FRONT_DZ:.5f}" euler="1.5708 0 0"\n'
            f'                size="0.00330 {PAR_FORE_Y + 0.0036:.5f}" material="mat_bolt_silver" contype="0" conaffinity="0"/>\n'
            '          <geom name="ee_fitting" type="cylinder" pos="0.00000 0.00000 -0.02750" size="0.00420 0.00420"\n'
            '                material="mat_bolt_silver" contype="0" conaffinity="0"/>'
        )
        cup_fric_leg = str(car_cfg.get("cup_friction") or "0.02 0.001 0.0001")
        cup_prio_leg = ' priority="2"' if car_cfg.get("cup_friction") is not None else ""
        cup_visual_xml = (
            '            <!-- Translucent white dual-bellows silicone suction cup flush with cup_mouth_site at z=-0.0680 -->\n'
            '            <geom name="cup_neck" type="cylinder" pos="0 0 -0.05680" size="0.00650 0.00230"\n'
            '                  material="mat_cup" mass="0.01" contype="4" conaffinity="1"/>\n'
            '            <geom name="cup_bellows" type="cylinder" pos="0 0 -0.06130" size="0.00900 0.00230"\n'
            '                  material="mat_cup" mass="0.01" contype="4" conaffinity="1"/>\n'
            '            <geom name="cup_bellows_rim" type="cylinder" pos="0 0 -0.06130" size="0.00940 0.00055"\n'
            '                  material="mat_cup_rim" mass="0.001" contype="0" conaffinity="0"/>\n'
            f'            <geom name="cup_mouth" type="cylinder" pos="0 0 -0.06575" size="{cup_mouth_r_m:.5f} 0.00225"\n'
            f'                  material="mat_cup" mass="0.02" friction="{cup_fric_leg}"{cup_prio_leg} condim="4"\n'
            '                  contype="4" conaffinity="1" solimp="0.95 0.99 0.001" solref="0.01 1"/>\n'
            f'            <geom name="cup_mouth_rim" type="cylinder" pos="0 0 -0.06720" size="{cup_mouth_rim_r_m:.5f} 0.00055"\n'
            '                  material="mat_cup_rim" mass="0.001" contype="0" conaffinity="0"/>\n'
            '            <site name="cup_mouth_site" pos="0 0 -0.06800" size="0.002" rgba="0 0 0 0"/>'
        )

    floor_fric = str(c["floor"].get("friction") or "0.85 0.005 0.0001")
    xml = f'''<mujoco model="crobot_suction_sim">
  <compiler angle="radian" coordinate="local" inertiafromgeom="auto"/>
  <option timestep="0.004" integrator="implicitfast" iterations="50" cone="pyramidal"/>

  {stat_xml}

  <visual>
    <global offwidth="1280" offheight="960"/>
    <headlight active="1" ambient="{_fmt(lp['ambient'])}" diffuse="0 0 0" specular="0 0 0"/>
    <quality shadowsize="{max(int(lp['shadow_size']), 4096)}" offsamples="4"/>
    <map znear="0.01" zfar="14.0" shadowclip="{shadow_clip:.2f}"/>
  </visual>

  <asset>
{cad_meshes_xml}
    <texture name="sky_tex" type="skybox" builtin="gradient" rgb1="0.88 0.90 0.93" rgb2="0.82 0.85 0.89" width="64" height="64"/>
    {floor_tex_xml}
    <material name="mat_floor" texture="floor_tex" texrepeat="{tex_repeat}" specular="{fl_spec:.3f}" shininess="{fl_shin:.3f}" reflectance="{fl_refl:.3f}"/>
    <material name="mat_room_floor" rgba="0.72 0.73 0.75 1.0" specular="0.02" shininess="0.05" reflectance="0.0"/>
    <material name="mat_wall" rgba="{_fmt(wall_rgb)} 1.0" specular="0.02" shininess="0.05" reflectance="0.0"/>
    <material name="mat_desk_edge" rgba="0.72 0.72 0.73 1.0" specular="0.05" shininess="0.10" reflectance="0.0"/>

    <!-- Official Crobot hardware palette -->
    <material name="mat_cad_black" rgba="0.1098 0.1216 0.1412 1.0" specular="0.28" shininess="0.38" reflectance="0.02"/>
    {arm_mat_xml}
    <material name="mat_linkage_alu" rgba="0.4000 0.4350 0.4850 1.0" specular="0.65" shininess="0.72" reflectance="0.04"/>
    <material name="mat_acrylic_top" rgba="0.0863 0.0980 0.1255 1.0" specular="0.45" shininess="0.65" reflectance="0.03"/>
    <material name="mat_anodized" rgba="0.075 0.082 0.098 1.0" specular="0.35" shininess="0.46"/>
    <material name="mat_servo_teal" rgba="0.1137 0.5412 0.6000 1.0" specular="0.46" shininess="0.58"/>
    <material name="mat_tire" rgba="0.075 0.078 0.088 1.0" specular="0.10" shininess="0.18"/>
    <material name="mat_lidar" rgba="0.085 0.092 0.105 1.0" specular="0.42" shininess="0.55"/>
    <material name="mat_us_body" rgba="0.12 0.42 0.68 1.0" specular="0.38" shininess="0.48"/>
    <material name="mat_cam_body" rgba="0.115 0.122 0.140 1.0" specular="0.34" shininess="0.46"/>
    <material name="mat_silver" rgba="0.78 0.80 0.83 1.0" specular="0.68" shininess="0.72"/>
    <material name="mat_bolt_silver" rgba="0.8118 0.8353 0.8667 1.0" specular="0.78" shininess="0.78"/>
    <material name="mat_shaft" rgba="0.24 0.25 0.28 1.0" specular="0.35" shininess="0.45"/>
    <material name="mat_brass_hex" rgba="0.7216 0.5961 0.2980 1.0" specular="0.72" shininess="0.70"/>
    <material name="mat_tube" rgba="0.88 0.90 0.92 0.72" specular="0.22" shininess="0.30"/>
    <material name="mat_led_blue" rgba="0.14 0.58 1.00 1.0" emission="0.65" specular="0.50" shininess="0.70"/>
    <material name="mat_led_red" rgba="0.96 0.20 0.18 1.0" emission="0.65" specular="0.50" shininess="0.70"/>
    <material name="mat_led_green" rgba="0.16 0.90 0.36 1.0" emission="0.65" specular="0.50" shininess="0.70"/>
    <material name="mat_lens_glass" rgba="0.05 0.08 0.14 1.0" specular="0.80" shininess="0.90"/>

    <material name="mat_nut" rgba="0.10 0.10 0.12 1.0" specular="0.32" shininess="0.45"/>
    <material name="mat_nut_metal" rgba="0.14 0.145 0.16 1.0" specular="0.82" shininess="0.84" reflectance="0.10"/>
    <material name="mat_nut_glint" rgba="0.46 0.48 0.52 1.0" specular="0.92" shininess="0.92" reflectance="0.18"/>
    <material name="mat_cup" rgba="0.92 0.94 0.96 0.88" emission="0.42" specular="0.24" shininess="0.32"/>
    <material name="mat_cup_rim" rgba="0.78 0.82 0.87 0.92" emission="0.44" specular="0.28" shininess="0.36"/>{c55_ee_materials_xml}
{blocks_asset_xml}
  </asset>

  <worldbody>
{lights_xml}

    <!-- Finite matte tabletop slab (top surface z=0.0) + outer lower room floor + rear wall -->
    <geom name="tabletop" type="box" pos="{"0.80" if extended_floor else "0.0"} 0.0 -0.020" size="{"2.40 2.20" if extended_floor else "1.40 1.20"} 0.020" material="mat_floor"
          friction="{floor_fric}" contype="1" conaffinity="1"/>
    <geom name="tabletop_trim" type="box" pos="{"0.80" if extended_floor else "0.0"} 0.0 -0.046" size="{"2.402 2.202" if extended_floor else "1.402 1.202"} 0.006" material="mat_desk_edge"
          contype="0" conaffinity="0"/>
    <geom name="room_floor" type="plane" pos="0.0 0.0 -0.740" size="8.0 8.0 0.1" material="mat_room_floor"
          contype="0" conaffinity="0"/>
    <geom name="rear_wall" type="box" pos="{wall_x:.3f} 0.0 0.450" size="0.030 2.400 1.200" material="mat_wall"
          contype="1" conaffinity="1"/>{"" if ee_style != "c55_real_acrylic" else f'\n    <geom name="rear_baseboard" type="box" pos="{wall_x - 0.032:.3f} 0.0 0.022" size="0.008 2.400 0.022" rgba="0.54 0.50 0.46 1.0" contype="0" conaffinity="0"/>'}

    <body name="car_base" pos="0 0 0">
      <inertial pos="0.005 0.0 0.068" mass="2.5" diaginertia="0.020 0.020 0.032"/>
      <joint name="car_x" type="slide" axis="1 0 0" damping="18"/>
      <joint name="car_y" type="slide" axis="0 1 0" damping="18"/>
      <joint name="car_yaw" type="hinge" axis="0 0 1" damping="4"/>

      <!-- Composite CAD-fitted primitive colliders for chassis & front nose (group 3 hidden from robot_cam, Z_min=8 mm) -->
      <geom name="chassis_main" type="cylinder" pos="-0.003 0.0 0.0725" size="0.098 0.0645"
            rgba="0 0 0 0" mass="2.3" group="3" contype="1" conaffinity="1"/>
      <geom name="chassis_front_bumper" type="box" pos="0.085 0.0 0.036" size="0.0325 0.056 0.028"
            rgba="0 0 0 0" mass="0.2" group="3" contype="1" conaffinity="1"/>

      <!-- Official CAD Crobot chassis, wheels, lidar, ultrasonic, arm base (pure visual, group 3) -->
      <geom name="cad_base_link" type="mesh" mesh="mesh_base_link" pos="0.00000 0.00000 0.01550"
            material="mat_cad_black" group="3" contype="0" conaffinity="0"/>
      <geom name="cad_left_wheel" type="mesh" mesh="mesh_left_wheel" pos="0.03618 0.08600 0.03250"
            material="mat_tire" group="3" contype="0" conaffinity="0"/>
      <geom name="cad_right_wheel" type="mesh" mesh="mesh_right_wheel" pos="0.03618 -0.08600 0.03250"
            material="mat_tire" group="3" contype="0" conaffinity="0"/>
      <geom name="cad_back_wheel" type="mesh" mesh="mesh_back_wheel" pos="-0.07883 0.00000 0.00750"
            material="mat_tire" group="3" contype="0" conaffinity="0"/>
      <geom name="back_caster_fork" type="cylinder" pos="-0.07883 0.00000 0.01200"
            size="0.00650 0.00550" material="mat_silver" group="3" contype="0" conaffinity="0"/>
      <geom name="wheel_hub_l" type="cylinder" pos="0.03618 0.09720 0.03250" euler="1.5708 0 0"
            size="0.00950 0.00120" material="mat_silver" group="3" contype="0" conaffinity="0"/>
      <geom name="wheel_hub_r" type="cylinder" pos="0.03618 -0.09720 0.03250" euler="1.5708 0 0"
            size="0.00950 0.00120" material="mat_silver" group="3" contype="0" conaffinity="0"/>

      <!-- Semi-matte black acrylic top deck (#161920) + 6 brass hex standoffs + silver screws + glowing LEDs -->
      <geom name="black_top_plate" type="cylinder" pos="0.00200 0.00000 0.13620" size="0.09300 0.00140"
            material="mat_acrylic_top" group="3" contype="0" conaffinity="0"/>
{standoffs_xml}
      <geom name="power_led_blue" type="cylinder" pos="0.01200 -0.07400 0.13880" size="0.00540 0.00180"
            material="mat_led_blue" group="3" contype="0" conaffinity="0"/>
      <geom name="power_led_ring" type="cylinder" pos="0.01200 -0.07400 0.13780" size="0.00700 0.00100"
            material="mat_bolt_silver" group="3" contype="0" conaffinity="0"/>
      <geom name="front_led_red" type="cylinder" pos="0.06800 0.03600 0.13840" size="0.00320 0.00140"
            material="mat_led_red" group="3" contype="0" conaffinity="0"/>
      <geom name="front_led_green" type="cylinder" pos="0.06800 -0.03600 0.13840" size="0.00320 0.00140"
            material="mat_led_green" group="3" contype="0" conaffinity="0"/>

      <!-- Official CAD Lidar, Ultrasonic, and Arm Base Pedestal -->
      <geom name="cad_laser" type="mesh" mesh="mesh_laser" pos="0.03000 0.00000 0.12550"
            material="mat_lidar" group="3" contype="0" conaffinity="0"/>
      <geom name="cad_ultrasonic" type="mesh" mesh="mesh_ultrasonic" pos="0.10915 -0.02000 0.04075"
            material="mat_us_body" group="3" contype="0" conaffinity="0"/>
      <geom name="us_transducer_l" type="cylinder" pos="0.10980 0.01150 0.04075" euler="0 1.5708 0"
            size="0.00680 0.00200" material="mat_bolt_silver" group="3" contype="0" conaffinity="0"/>
      <geom name="us_transducer_r" type="cylinder" pos="0.10980 -0.01150 0.04075" euler="0 1.5708 0"
            size="0.00680 0.00200" material="mat_bolt_silver" group="3" contype="0" conaffinity="0"/>
      <geom name="cad_arm_base" type="mesh" mesh="mesh_arm_base" pos="-0.00637 0.00000 0.13550"
            material="mat_cad_black" group="3" contype="0" conaffinity="0"/>

      <!-- Visible Front-Mounted Upright U-Bracket + Dynamically Pitched USB Camera (group 3 hidden from robot_cam) -->
      <geom name="cam_bracket_foot" type="box" pos="{"0.08490 0.00000 0.13800" if ee_style == "c55_real_acrylic" else "0.07400 0.00000 0.13900"}" size="0.01100 0.02250 0.00180"
            material="mat_anodized" group="3" contype="0" conaffinity="0"/>
      <geom name="cam_bracket_ear_l" type="box" pos="{"0.08590 0.02050 0.14750" if ee_style == "c55_real_acrylic" else "0.07500 0.02050 0.15100"}" size="{"0.00650 0.00200 0.01050" if ee_style == "c55_real_acrylic" else "0.00650 0.00200 0.01250"}"
            material="mat_anodized" group="3" contype="0" conaffinity="0"/>
      <geom name="cam_bracket_ear_r" type="box" pos="{"0.08590 -0.02050 0.14750" if ee_style == "c55_real_acrylic" else "0.07500 -0.02050 0.15100"}" size="{"0.00650 0.00200 0.01050" if ee_style == "c55_real_acrylic" else "0.00650 0.00200 0.01250"}"
            material="mat_anodized" group="3" contype="0" conaffinity="0"/>
      <geom name="cam_pivot_screw_l" type="cylinder" pos="{"0.08590 0.02300 0.15500" if ee_style == "c55_real_acrylic" else "0.07500 0.02300 0.15850"}" euler="1.5708 0 0"
            size="0.00280 0.00150" material="mat_bolt_silver" group="3" contype="0" conaffinity="0"/>
      <geom name="cam_pivot_screw_r" type="cylinder" pos="{"0.08590 -0.02300 0.15500" if ee_style == "c55_real_acrylic" else "0.07500 -0.02300 0.15850"}" euler="1.5708 0 0"
            size="0.00280 0.00150" material="mat_bolt_silver" group="3" contype="0" conaffinity="0"/>
      <body name="cam_head" pos="{_fmt(C55_CAM_POS_LOCAL if ee_style == 'c55_real_acrylic' else CAM_VISUAL_POS)}" euler="0 {th:.5f} 0">
        <geom name="cam_housing" type="box" pos="0.00000 0.00000 0.00000" size="0.00700 0.01700 0.01700"
              material="mat_cam_body" group="3" contype="0" conaffinity="0"/>
        <geom name="cam_bezel" type="box" pos="0.00680 0.00000 0.00000" size="0.00060 0.01500 0.01500"
              material="mat_anodized" group="3" contype="0" conaffinity="0"/>
        <geom name="cam_lens_barrel" type="cylinder" pos="0.01100 0.00000 0.00000" euler="0 1.5708 0"
              size="0.00700 0.00400" material="mat_anodized" group="3" contype="0" conaffinity="0"/>
        <geom name="cam_lens_ring" type="cylinder" pos="0.01500 0.00000 0.00000" euler="0 1.5708 0"
              size="0.00610 0.00080" material="mat_bolt_silver" group="3" contype="0" conaffinity="0"/>
        <geom name="cam_lens_glass" type="cylinder" pos="0.01580 0.00000 0.00000" euler="0 1.5708 0"
              size="0.00450 0.00050" material="mat_lens_glass" group="3" contype="0" conaffinity="0"/>
        <geom name="cam_usb_strain" type="cylinder" pos="-0.00950 0.00000 -0.00400" euler="0 1.5708 0"
              size="0.00240 0.00300" material="mat_anodized" group="3" contype="0" conaffinity="0"/>
      </body>
      <!-- Optical robot_cam stays fixed at calibrated CAM_POS_LOCAL unless camera_offset_mm / intrinsics specified -->
      {robot_cam_xml}

      <!-- Articulated Waist-Yaw + Official CAD Double-Parallelogram 4-Bar Linkage + Spring/Hex-Nut/Bellows Cup -->
      <body name="arm_turret" pos="{ARM_TURRET_X:.5f} 0.00000 {ARM_TURRET_Z:.5f}" gravcomp="1">
        <joint name="arm_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57" damping="1.8"/>

        <!-- Official CAD waist turret + shoulder 25kg servo accents (group 3 hidden from robot_cam) -->
        <geom name="cad_motor1" type="mesh" mesh="mesh_motor1" pos="0.00000 0.00000 0.00000"
              material="mat_cad_arm" group="3" contype="0" conaffinity="0"/>
        <geom name="servo_accent_l" type="box" pos="{"0.00650 0.03650 0.03850" if ee_style == "c55_real_acrylic" else "0.01740 0.03650 0.03950"}" size="{"0.01900 0.00950 0.01300" if ee_style == "c55_real_acrylic" else "0.01450 0.00650 0.01250"}"
              material="{"mat_c55_servo_blue" if ee_style == "c55_real_acrylic" else "mat_servo_teal"}" group="3" contype="0" conaffinity="0"/>
        <geom name="servo_accent_r" type="box" pos="{"0.00650 -0.03650 0.03850" if ee_style == "c55_real_acrylic" else "0.01740 -0.03650 0.03950"}" size="{"0.01900 0.00950 0.01300" if ee_style == "c55_real_acrylic" else "0.01450 0.00650 0.01250"}"
              material="{"mat_c55_servo_blue" if ee_style == "c55_real_acrylic" else "mat_servo_teal"}" group="3" contype="0" conaffinity="0"/>
        <geom name="sh_axle_bolt" type="cylinder" pos="0.01740 0.00000 0.04000" euler="1.5708 0 0"
              size="{"0.00340 0.02450" if ee_style == "c55_real_acrylic" else "0.00420 0.04500"}" material="mat_bolt_silver" group="3" contype="0" conaffinity="0"/>

        <!-- Double-parallelogram upper pushrods, elbow triangular bellcrank, forearm pull-rod & air tube -->
{fourbar_xml}

        <!-- Structurally vertical wrist + spring/hex-nut/bellows suction cup driven in (r, z) under turret -->
        <body name="arm_ee" pos="0 0 0" gravcomp="1">
          <joint name="arm_r" type="slide" axis="1 0 0" range="0.025 0.34" damping="12.0"/>
          <joint name="arm_z" type="slide" axis="0 0 1" range="-0.16 0.15" damping="12.0"/>

{wrist_visual_xml}

          <!-- Exposed coil spring -->
{spring_xml}

          <!-- Spring-loaded vertical suction plunger (zero pitch/roll tilt) -->
          <body name="cup_plunger" pos="0 0 0" gravcomp="1">
            <joint name="cup_spring" type="slide" axis="0 0 1" range="0.0 0.014" stiffness="180" damping="6.0" springref="0.0"/>

{hex_nut_xml}

{cup_visual_xml}
          </body>
        </body>

        <!-- Official CAD 4-bar upper & forearm visual links synced via exact analytical IK -->
        <body name="arm_upper" pos="{ARM_SHOULDER_DX:.5f} 0.00000 {ARM_SHOULDER_DZ:.5f}" gravcomp="1">
          <joint name="arm_sh" type="hinge" axis="0 1 0" range="-2.80 1.20" damping="1.0"/>
          <geom name="cad_motor2" type="mesh" mesh="mesh_motor2" pos="0.00000 0.00000 0.00000"
                euler="0 {ARM_M2_MESH_PITCH:.5f} 0" {"rgba=\"0 0 0 0\"" if ee_style == "c55_real_acrylic" else "material=\"mat_cad_arm\""} mass="0.001" contype="0" conaffinity="0"/>
          <geom name="el_axle_bolt" type="cylinder" pos="{ARM_L1:.5f} 0.00000 0.00000" euler="1.5708 0 0"
                size="0.00400 {PAR_BELL_Y + 0.0045:.5f}" {"rgba=\"0 0 0 0\"" if ee_style == "c55_real_acrylic" else "material=\"mat_bolt_silver\""} contype="0" conaffinity="0"/>

          <body name="arm_forearm" pos="{ARM_L1:.5f} 0.00000 0.00000" gravcomp="1">
            <joint name="arm_el" type="hinge" axis="0 1 0" range="0.05 3.00" damping="1.0"/>
            <geom name="cad_motor3" type="mesh" mesh="mesh_motor3" pos="0.00000 0.00000 0.00000"
                  euler="0 {ARM_M3_MESH_PITCH:.5f} 0" {"rgba=\"0 0 0 0\"" if ee_style == "c55_real_acrylic" else "material=\"mat_cad_arm\""} mass="0.001" contype="0" conaffinity="0"/>
          </body>
        </body>
      </body>
    </body>

{blocks_body_xml}
  </worldbody>

  <equality>
{welds_xml}
  </equality>

  <actuator>
    <position name="act_car_x" joint="car_x" kp="450" kv="45" ctrlrange="-3.0 3.0"/>
    <position name="act_car_y" joint="car_y" kp="450" kv="45" ctrlrange="-3.0 3.0"/>
    <position name="act_car_yaw" joint="car_yaw" kp="180" kv="22" ctrlrange="-100 100"/>
    <position name="act_arm_yaw" joint="arm_yaw" kp="120" kv="8.0" ctrlrange="-1.57 1.57" forcerange="-3.0 3.0"/>
    <position name="act_arm_r" joint="arm_r" kp="900" kv="45.0" ctrlrange="0.025 0.34" forcerange="-8.0 8.0"/>
    <position name="act_arm_z" joint="arm_z" kp="900" kv="45.0" ctrlrange="-0.16 0.15" forcerange="-2.2 4.8"/>
  </actuator>

  <keyframe>
    <key name="init" qpos="{car_x:.5f} {car_y:.5f} {car_yaw_rad:.5f} {q_yaw:.6f} {r_w:.6f} {z_rel:.6f} 0.00000 {q_sh:.6f} {q_el:.6f}{' ' + ' '.join(extra_qpos_parts) if extra_qpos_parts else ''}"/>
  </keyframe>
</mujoco>'''
    return xml
