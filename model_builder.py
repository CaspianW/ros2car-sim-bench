"""Procedural MuJoCo 4.0 MJCF builder for the Crobot suction car and configurable tabletop scenes."""
from html import escape
import math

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

# 4-bar articulated arm dimensions (m) in car_base frame
ARM_TURRET_X = -0.022
ARM_TURRET_Z = 0.164
ARM_SHOULDER_DZ = 0.042   # shoulder pivot z = 0.164 + 0.042 = 0.206 m
ARM_L1 = 0.155
ARM_L2 = 0.165
WRIST_DROP_M = 0.068      # wrist pivot to cup_mouth bottom

CAM_POS_LOCAL = (0.030, 0.0, 0.164)
CAM_FOVY_DEG = 51.69      # Matches K_640 fy=495.424 px at 480px height
US_BUMPER_LOCAL = (0.087, 0.0, 0.050)
US_RAY_ORIGIN_X = 0.040   # Strictly inside chassis_main so ray never starts inside a wall
MIN_TEX_SLOTS = 20        # Stable texture slot pool to reuse MjrContext with zero leak


def arm_cmd_to_local_m(arm_xyz):
    x_arm, y_arm, z_arm = (float(v) for v in arm_xyz[:3])
    return (
        ARM_X_BASE_M + ARM_X_SCALE * (x_arm - ARM_X_REF),
        ARM_Y_SCALE * y_arm,
        max(0.0, (z_arm - ARM_Z_REF) * ARM_Z_SCALE),
    )


def apply_z_drift_to_local_m(pos_local_m, drift_deg=0.0):
    """Apply real 4-bar linkage Z-descent X coupling (deg) anchored near working mid-height."""
    x_m, y_m, z_m = (float(v) for v in pos_local_m[:3])
    d_deg = float(drift_deg or 0.0)
    if abs(d_deg) > 1e-4:
        z_ref_m = 0.056
        z_eff = min(z_m, 0.100)
        x_m = max(0.06, min(0.31, x_m + math.tan(math.radians(d_deg)) * (z_eff - z_ref_m)))
    return (x_m, y_m, z_m)


def local_m_to_arm_cmd(pos_local_m):
    x_m, y_m, z_m = (float(v) for v in pos_local_m[:3])
    return [
        round(ARM_X_REF + (x_m - ARM_X_BASE_M) / ARM_X_SCALE, 2),
        round(y_m / ARM_Y_SCALE, 2),
        round(ARM_Z_REF + z_m / ARM_Z_SCALE, 2),
    ]


def arm_rz_to_sh_el(r_w, z_rel):
    """Solve elbow-up 2-link IK `(q_sh, q_el)` for turret-frame wrist `(r_w, z_rel)`."""
    dz_w = float(z_rel) - ARM_SHOULDER_DZ
    r_val = float(r_w)
    d_min = abs(ARM_L1 - ARM_L2) + 0.002
    d_max = (ARM_L1 + ARM_L2) - 0.002
    d = math.hypot(r_val, dz_w)
    if d < d_min and d > 1e-9:
        s = d_min / d
        r_val *= s
        dz_w *= s
        d = d_min
    elif d > d_max and d > 1e-9:
        s = d_max / d
        r_val *= s
        dz_w *= s
        d = d_max

    cos_el = (d * d - ARM_L1 * ARM_L1 - ARM_L2 * ARM_L2) / (2.0 * ARM_L1 * ARM_L2)
    cos_el = max(-1.0, min(1.0, cos_el))
    q_el = math.acos(cos_el)  # >= 0 (elbow-up bends forearm downward)
    phi = math.atan2(-dz_w, r_val)
    alpha = math.atan2(ARM_L2 * math.sin(q_el), ARM_L1 + ARM_L2 * math.cos(q_el))
    q_sh = phi - alpha
    return (q_sh, q_el)


def arm_local_m_to_turret_rz(pos_local_m):
    """Convert cup_mouth car-local `(x, y, z)` m to workspace-clamped `(q_yaw, r_w, z_rel)`."""
    x_m, y_m, z_m = (float(v) for v in pos_local_m[:3])
    dx_t = x_m - ARM_TURRET_X
    if dx_t < 0.02:
        dx_t = 0.02
    q_yaw = math.atan2(y_m, dx_t)
    r_w = math.hypot(dx_t, y_m)
    z_rel = (z_m + WRIST_DROP_M) - ARM_TURRET_Z

    dz_w = z_rel - ARM_SHOULDER_DZ
    d_min = abs(ARM_L1 - ARM_L2) + 0.002
    d_max = (ARM_L1 + ARM_L2) - 0.002
    d = math.hypot(r_w, dz_w)
    if d < d_min and d > 1e-9:
        s = d_min / d
        r_w *= s
        z_rel = ARM_SHOULDER_DZ + dz_w * s
    elif d > d_max and d > 1e-9:
        s = d_max / d
        r_w *= s
        z_rel = ARM_SHOULDER_DZ + dz_w * s
    return (q_yaw, r_w, z_rel)


def arm_ik_from_local_m(pos_local_m):
    """Analytical 3-DOF elbow-up IK from cup_mouth local (x, y, z) m to (q_yaw, q_sh, q_el, q_wrist)."""
    q_yaw, r_w, z_rel = arm_local_m_to_turret_rz(pos_local_m)
    q_sh, q_el = arm_rz_to_sh_el(r_w, z_rel)
    q_wrist = -(q_sh + q_el)
    return (q_yaw, q_sh, q_el, q_wrist)


def camera_quat_for_pitch(pitch_deg):
    """Compute MuJoCo camera quaternion `[w, x, y, z]` looking forward & down by `pitch_deg`."""
    th = math.radians(float(pitch_deg))
    mat = np.array([
        [0.0, math.sin(th), -math.cos(th)],
        [-1.0, 0.0, 0.0],
        [0.0, math.cos(th), math.sin(th)],
    ], dtype=np.float64).ravel()
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, mat)
    return quat


def cam_head_quat_for_pitch(pitch_deg):
    """Compute body quaternion for visual cam_head mesh pitched down by `pitch_deg` around +Y."""
    half = 0.5 * math.radians(float(pitch_deg))
    return np.array([math.cos(half), 0.0, math.sin(half), 0.0], dtype=np.float64)


def light_params_from_config(lighting):
    """Compute key light world position, unit direction, diffuse RGB, and ambient RGB."""
    az = math.radians(float(lighting.get("azimuth_deg", 35.0)))
    el = math.radians(float(lighting.get("elevation_deg", 52.0)))
    dist = 1.15
    lx = min(1.18, 0.35 + dist * math.cos(el) * math.cos(az))
    ly = dist * math.cos(el) * math.sin(az)
    lz = max(0.85, dist * math.sin(el))
    dx, dy, dz = 0.35 - lx, 0.0 - ly, 0.0 - lz
    norm = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
    dx, dy, dz = dx / norm, dy / norm, dz / norm

    intensity = float(lighting.get("intensity", 0.95))
    raw_ambient = float(lighting.get("ambient", 0.30))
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
        "shadow_size": int(lighting.get("shadow_size", 4096)),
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


def _standoff_and_screw_geoms():
    """6 vertical brass hex standoffs + silver top-deck cap screws around the 3-tier acrylic decks."""
    angles_deg = (34.0, -34.0, 114.0, -114.0, 148.0, -148.0)
    r_stand = 0.088
    cx = -0.015
    lines = []
    for idx, deg in enumerate(angles_deg):
        rad = math.radians(deg)
        sx = cx + r_stand * math.cos(rad)
        sy = r_stand * math.sin(rad)
        lines.append(
            f'      <geom name="standoff_{idx}" type="cylinder" pos="{sx:.5f} {sy:.5f} 0.07400" '
            f'size="0.00320 0.03800" material="mat_brass" group="3" contype="0" conaffinity="0"/>'
        )
        lines.append(
            f'      <geom name="top_screw_{idx}" type="cylinder" pos="{sx:.5f} {sy:.5f} 0.11480" '
            f'size="0.00290 0.00110" material="mat_silver" group="3" contype="0" conaffinity="0"/>'
        )
    return "\n".join(lines)


def _wheel_detail_geoms(side_tag, y_pos):
    """Wide-tread rubber wheel with multi-spoke inner hub and silver axle cap."""
    sign = 1.0 if y_pos >= 0 else -1.0
    y_hub = y_pos + sign * 0.0132
    y_cap = y_pos + sign * 0.0145
    lines = [
        f'      <geom name="wheel_{side_tag}" type="cylinder" pos="-0.01500 {y_pos:.5f} 0.03200" '
        f'euler="1.5708 0 0" size="0.03200 0.01400" material="mat_tire" group="3" contype="0" conaffinity="0"/>',
        f'      <geom name="wheel_{side_tag}_rim" type="cylinder" pos="-0.01500 {y_hub:.5f} 0.03200" '
        f'euler="1.5708 0 0" size="0.02250 0.00120" material="mat_wheel_rim" group="3" contype="0" conaffinity="0"/>',
        f'      <geom name="wheel_{side_tag}_axle" type="cylinder" pos="-0.01500 {y_cap:.5f} 0.03200" '
        f'euler="1.5708 0 0" size="0.00620 0.00150" material="mat_silver" group="3" contype="0" conaffinity="0"/>',
    ]
    for s_idx in range(6):
        ang = s_idx * (math.pi / 6.0)
        lines.append(
            f'      <geom name="wheel_{side_tag}_spoke_{s_idx}" type="box" pos="-0.01500 {y_cap:.5f} 0.03200" '
            f'euler="0 {ang:.5f} 0" size="0.02100 0.00080 0.00160" material="mat_anodized" '
            f'group="3" contype="0" conaffinity="0"/>'
        )
    return "\n".join(lines)


def _spring_coil_geoms():
    """Exposed thin silver coil spring rings around dark steel plunger rod inside arm_ee (z_local = -0.0480 .. -0.0315)."""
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
    """Build MJCF assets and worldbody geoms for colored target mats and shallow bowls/trays."""
    assets = []
    bodies = []
    for idx, t in enumerate(targets or []):
        tname = escape(t["name"])
        kind = str(t.get("kind", "mat"))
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
            base_h = 0.0025
            rim_h = max(0.006, hh * 2.0)
            rim_hz = 0.5 * rim_h
            rim_cz = base_h + rim_hz
            wt = min(wall_m, 0.25 * min(hx, hy))
            bodies.append(
                f'''    <body name="target_{idx}" pos="{px:.5f} {py:.5f} 0.00000" euler="0 0 {yaw_r:.5f}">
      <geom name="target_{idx}_base" type="box" pos="0 0 {0.5 * base_h:.5f}" size="{hx:.5f} {hy:.5f} {0.5 * base_h:.5f}"
            material="{mat_base}" friction="0.95 0.005 0.0001" contype="1" conaffinity="1"/>
      <geom name="target_{idx}_wall_px" type="box" pos="{hx - 0.5 * wt:.5f} 0 {rim_cz:.5f}" size="{0.5 * wt:.5f} {hy:.5f} {rim_hz:.5f}"
            material="{mat_rim}" friction="0.85 0.005 0.0001" contype="1" conaffinity="1"/>
      <geom name="target_{idx}_wall_nx" type="box" pos="{-(hx - 0.5 * wt):.5f} 0 {rim_cz:.5f}" size="{0.5 * wt:.5f} {hy:.5f} {rim_hz:.5f}"
            material="{mat_rim}" friction="0.85 0.005 0.0001" contype="1" conaffinity="1"/>
      <geom name="target_{idx}_wall_py" type="box" pos="0 {hy - 0.5 * wt:.5f} {rim_cz:.5f}" size="{max(0.004, hx - wt):.5f} {0.5 * wt:.5f} {rim_hz:.5f}"
            material="{mat_rim}" friction="0.85 0.005 0.0001" contype="1" conaffinity="1"/>
      <geom name="target_{idx}_wall_ny" type="box" pos="0 {-(hy - 0.5 * wt):.5f} {rim_cz:.5f}" size="{max(0.004, hx - wt):.5f} {0.5 * wt:.5f} {rim_hz:.5f}"
            material="{mat_rim}" friction="0.85 0.005 0.0001" contype="1" conaffinity="1"/>
    </body>'''
            )
        else:
            mat_hz = max(0.0008, min(0.002, hh))
            bodies.append(
                f'''    <body name="target_{idx}" pos="{px:.5f} {py:.5f} 0.00000" euler="0 0 {yaw_r:.5f}">
      <geom name="target_{idx}_mat" type="box" pos="0 0 {mat_hz:.5f}" size="{hx:.5f} {hy:.5f} {mat_hz:.5f}"
            material="{mat_base}" contype="0" conaffinity="0"/>
    </body>'''
            )
    return "\n".join(assets), "\n".join(bodies)


def _hex_nut_geoms(nut_style="matte_cyl"):
    """Build either legacy matte dark cylinder nut or realistic specular metallic 6-faceted hex nut."""
    if str(nut_style or "matte_cyl") == "metallic_hex":
        # Exact regular hexagon of circumradius 6.20 mm (across-flats 10.74 mm, diameter 12.4 mm)
        lines = [
            '            <geom name="hex_nut" type="box" pos="0 0.00025 -0.05150" euler="0 0 0.00000" '
            'size="0.00537 0.00310 0.00300" material="mat_nut_metal" mass="0.010" contype="4" conaffinity="1"/>',
            '            <geom name="hex_nut_f1" type="box" pos="0 0.00025 -0.05150" euler="0 0 1.04720" '
            'size="0.00537 0.00310 0.00300" material="mat_nut_metal" mass="0.008" contype="0" conaffinity="0"/>',
            '            <geom name="hex_nut_f2" type="box" pos="0 0.00025 -0.05150" euler="0 0 2.09440" '
            'size="0.00537 0.00310 0.00300" material="mat_nut_metal" mass="0.007" contype="0" conaffinity="0"/>',
            '            <geom name="hex_nut_chamfer" type="cylinder" pos="0 0.00025 -0.04855" '
            'size="0.00515 0.00025" material="mat_nut_glint" contype="0" conaffinity="0"/>',
            '            <geom name="hex_nut_glint" type="box" pos="-0.0045 -0.0022 -0.05150" euler="0 0 0.52360" '
            'size="0.00028 0.00180 0.00240" material="mat_nut_glint" contype="0" conaffinity="0"/>',
        ]
        return "\n".join(lines)
    return (
        '            <!-- Dark metallic hex nut (z_from_cup = 0.0135 .. 0.0195 -> z_local = -0.0545 .. -0.0485, diameter 12.4 mm) -->\n'
        '            <geom name="hex_nut" type="cylinder" pos="0 0.00025 -0.05150" size="0.00620 0.00300"\n'
        '                  material="mat_nut" mass="0.025" contype="4" conaffinity="1"/>'
    )


def _lights_xml(lp, fill_diffuse, soft_shadow=False, metallic_nut=False):
    """Build world lighting XML; soft_shadow uses 2 tightly-offset focused ceiling lamps for smooth penumbra."""
    cs = "true" if lp["castshadow"] else "false"
    lines = []
    if soft_shadow and lp["castshadow"]:
        px, py, pz = lp["pos"]
        offsets = (
            ("key_light", (0.0, 0.0, 0.0), 0.55),
            ("key_light_s", (-0.04, 0.055, 0.01), 0.45),
        )
        for name, (ox, oy, oz), wt in offsets:
            lx, ly, lz = px + ox, py + oy, pz + oz
            dx, dy, dz = 0.35 - lx, 0.0 - ly, 0.0 - lz
            nrm = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
            sub_diff = [round(v * wt, 4) for v in lp["diffuse"]]
            spec_v = 0.24 if metallic_nut else 0.10
            lines.append(
                f'    <light name="{name}" pos="{_fmt((lx, ly, lz))}" dir="{_fmt((dx / nrm, dy / nrm, dz / nrm))}" '
                f'directional="false" cutoff="48" exponent="0.5" attenuation="1 0 0" bulbradius="0.08" '
                f'castshadow="{cs}" diffuse="{_fmt(sub_diff)}" ambient="0 0 0" '
                f'specular="{spec_v:.2f} {spec_v:.2f} {spec_v:.2f}"/>'
            )
    else:
        spec_v = 0.36 if metallic_nut else 0.14
        lines.append(
            f'    <light name="key_light" pos="{_fmt(lp["pos"])}" dir="{_fmt(lp["dir"])}" directional="false"\n'
            f'           cutoff="115" exponent="0.5" attenuation="1 0 0"\n'
            f'           castshadow="{cs}" diffuse="{_fmt(lp["diffuse"])}"\n'
            f'           ambient="0 0 0" specular="{spec_v:.2f} {spec_v:.2f} {spec_v:.2f}"/>'
        )
    lines.append(
        f'    <light name="fill_light" pos="0.0 0.0 2.0" dir="0.0 0.0 -1.0" directional="true"\n'
        f'           castshadow="false" diffuse="{_fmt(fill_diffuse)}" ambient="0 0 0" specular="0 0 0"/>'
    )
    if metallic_nut:
        lines.append(
            '    <light name="nut_spec_light" pos="0.10 -0.22 0.72" dir="0.14 0.30 -0.94" directional="false"\n'
            '           cutoff="100" exponent="0.5" attenuation="1 0 0" castshadow="false"\n'
            '           diffuse="0 0 0" ambient="0 0 0" specular="0.34 0.34 0.34"/>'
        )
    return "\n".join(lines)


def _air_tube_arc_geoms():
    """Curved translucent white silicone air tube from rear of C3 box up toward the arm."""
    pts = [
        (-0.080, 0.004, 0.136),
        (-0.104, 0.004, 0.142),
        (-0.122, 0.004, 0.158),
        (-0.128, 0.004, 0.180),
        (-0.120, 0.004, 0.204),
        (-0.102, 0.004, 0.222),
        (-0.075, 0.004, 0.230),
        (-0.044, 0.004, 0.226),
    ]
    lines = []
    for i in range(len(pts) - 1):
        p0 = pts[i]
        p1 = pts[i + 1]
        lines.append(
            f'      <geom name="rear_tube_{i}" type="capsule" fromto="{_fmt(p0)} {_fmt(p1)}" '
            f'size="0.00260" material="mat_tube" group="3" contype="0" conaffinity="0"/>'
        )
    return "\n".join(lines)


def build_mjcf(cfg=None):
    """Generate complete MuJoCo 4.0 MJCF XML string from a normalized scene config."""
    c = normalize_scene_config(cfg)
    pitch = float(c["camera_pitch_deg"])
    th = math.radians(pitch)
    cam_xyaxes = [0.0, -1.0, 0.0, math.sin(th), 0.0, math.cos(th)]

    fl_cfg = c["floor"]
    fl_rgb1, fl_rgb2 = floor_texture_colors(fl_cfg)
    fl_refl = float(fl_cfg.get("reflectance", 0.0))
    fl_spec = float(fl_cfg.get("specular", 0.03))
    fl_shin = 0.24 if fl_spec > 0.08 else 0.08
    fl_tex = fl_cfg.get("texture", "matte_desk")
    wall_cfg = c.get("wall") or {}
    wall_rgb = hex_to_rgb01(wall_cfg.get("color", "#ededeb"), default=(0.93, 0.93, 0.91))
    wall_x = float(wall_cfg.get("x_m", 1.35))
    if fl_tex == "wood":
        tex_repeat = "60 12"
        floor_tex_xml = f'<texture name="floor_tex" type="2d" builtin="checker" rgb1="{_fmt(fl_rgb1)}" rgb2="{_fmt(fl_rgb2)}" width="128" height="128"/>'
    elif fl_tex == "matte_grid":
        tex_repeat = "36 36"
        floor_tex_xml = f'<texture name="floor_tex" type="2d" builtin="checker" rgb1="{_fmt(fl_rgb1)}" rgb2="{_fmt(fl_rgb2)}" width="128" height="128"/>'
    elif fl_tex == "matte_desk":
        tex_repeat = "6 6"
        floor_tex_xml = f'<texture name="floor_tex" type="2d" builtin="flat" rgb1="{_fmt(fl_rgb1)}" width="128" height="128"/>'
    else:
        tex_repeat = "40 40"
        floor_tex_xml = f'<texture name="floor_tex" type="2d" builtin="checker" rgb1="{_fmt(fl_rgb1)}" rgb2="{_fmt(fl_rgb2)}" width="128" height="128"/>'

    lp = light_params_from_config(c["lighting"])
    fill_scale = float(c["lighting"].get("fill_intensity", 0.42))
    fill_diffuse = [round(v * fill_scale, 4) for v in c["lighting"]["tint_rgb"]]
    soft_shadow = bool(c["lighting"].get("soft_shadow", False))

    car_cfg = c["car"]
    car_x = float(car_cfg.get("x", 0.0))
    car_y = float(car_cfg.get("y", 0.0))
    car_yaw_rad = math.radians(float(car_cfg.get("yaw_deg", 0.0)))
    nut_style = str(car_cfg.get("nut_style", "matte_cyl"))
    z_drift_deg = float((c.get("noise") or {}).get("arm_z_drift_deg", 0.0))
    arm_local_m = apply_z_drift_to_local_m(
        arm_cmd_to_local_m(car_cfg.get("arm_xyz", [250.0, 0.0, 62.0])),
        drift_deg=z_drift_deg,
    )
    q_yaw, r_w, z_rel = arm_local_m_to_turret_rz(arm_local_m)
    q_sh, q_el = arm_rz_to_sh_el(r_w, z_rel)
    lights_xml = _lights_xml(lp, fill_diffuse, soft_shadow=soft_shadow, metallic_nut=(nut_style == "metallic_hex"))
    hex_nut_xml = _hex_nut_geoms(nut_style)

    block_assets = []
    block_bodies = []
    weld_lines = []
    block_qpos_parts = []
    resolved_blocks = resolve_block_poses(c["blocks"])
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
        rough = float(b.get("roughness", 0.65))
        spec = round(max(0.05, min(0.6, 1.0 - rough)) * 0.5, 3)
        shin = round(max(0.05, min(0.8, 1.0 - rough)) * 0.6, 3)

        tex_name = f"tex_{bname}"
        block_assets.append(
            f'    <texture name="{tex_name}" type="2d" builtin="flat" rgb1="{_fmt(b_rgb)}" width="64" height="64"/>\n'
            f'    <material name="{mat_name}" texture="{tex_name}" texuniform="true" texrepeat="16 16" specular="{spec}" shininess="{shin}" reflectance="0.02"/>'
        )
        block_bodies.append(
            f'''    <body name="block_{idx}" pos="{px:.5f} {py:.5f} {pz:.5f}" euler="0 0 {yaw_r:.5f}">
      <freejoint name="j_block_{idx}"/>
      <geom name="geom_block_{idx}" type="box" size="{hx:.5f} {hy:.5f} {hz:.5f}" material="{mat_name}"
            mass="{float(b.get("mass", 0.08)):.4f}" friction="0.95 0.005 0.0001" condim="4"
            solimp="0.95 0.99 0.001" solref="0.004 1"/>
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
    target_assets_xml, target_bodies_xml = _target_zone_geoms(c.get("targets") or [])

    blocks_asset_xml = "\n".join(block_assets) + ("\n" + target_assets_xml if target_assets_xml else "")
    blocks_body_xml = "\n".join(block_bodies) + ("\n" + target_bodies_xml if target_bodies_xml else "")
    welds_xml = "\n".join(weld_lines)
    standoff_xml = _standoff_and_screw_geoms()
    wheels_xml = _wheel_detail_geoms("l", 0.098) + "\n" + _wheel_detail_geoms("r", -0.098)
    spring_xml = _spring_coil_geoms()
    rear_tube_xml = _air_tube_arc_geoms()

    xml = f'''<mujoco model="crobot_suction_sim">
  <compiler angle="radian" coordinate="local" inertiafromgeom="true"/>
  <option timestep="0.004" integrator="implicitfast" iterations="50" cone="pyramidal"/>

  <visual>
    <global offwidth="800" offheight="600"/>
    <headlight active="1" ambient="{_fmt(lp['ambient'])}" diffuse="0 0 0" specular="0 0 0"/>
    <quality shadowsize="{min(lp['shadow_size'], 2048) if soft_shadow else lp['shadow_size']}"/>
    <map znear="0.01" zfar="14.0"/>
  </visual>

  <asset>
    <texture name="sky_tex" type="skybox" builtin="gradient" rgb1="0.88 0.90 0.93" rgb2="0.82 0.85 0.89" width="64" height="64"/>
    {floor_tex_xml}
    <material name="mat_floor" texture="floor_tex" texrepeat="{tex_repeat}" specular="{fl_spec:.3f}" shininess="{fl_shin:.3f}" reflectance="{fl_refl:.3f}"/>
    <material name="mat_room_floor" rgba="0.72 0.73 0.75 1.0" specular="0.02" shininess="0.05" reflectance="0.0"/>
    <material name="mat_wall" rgba="{_fmt(wall_rgb)} 1.0" specular="0.02" shininess="0.05" reflectance="0.0"/>
    <material name="mat_desk_edge" rgba="0.72 0.72 0.73 1.0" specular="0.05" shininess="0.10" reflectance="0.0"/>

    <material name="mat_acrylic" rgba="0.06 0.06 0.07 1.0" specular="0.55" shininess="0.75" reflectance="0.04"/>
    <material name="mat_matte_black" rgba="0.09 0.09 0.10 1.0" specular="0.22" shininess="0.30"/>
    <material name="mat_anodized" rgba="0.07 0.07 0.085 1.0" specular="0.30" shininess="0.40"/>
    <material name="mat_brass" rgba="0.78 0.62 0.28 1.0" specular="0.65" shininess="0.65"/>
    <material name="mat_silver" rgba="0.76 0.78 0.80 1.0" specular="0.60" shininess="0.65"/>
    <material name="mat_silver_bright" rgba="0.84 0.86 0.89 1.0" specular="0.75" shininess="0.75"/>
    <material name="mat_shaft" rgba="0.24 0.24 0.26 1.0" specular="0.35" shininess="0.45"/>
    <material name="mat_tire" rgba="0.07 0.07 0.08 1.0" specular="0.08" shininess="0.15"/>
    <material name="mat_wheel_rim" rgba="0.14 0.14 0.16 1.0" specular="0.20" shininess="0.30"/>

    <material name="mat_pcb" rgba="0.08 0.42 0.20 1.0" specular="0.30" shininess="0.40"/>
    <material name="mat_blue_batt" rgba="0.10 0.34 0.76 1.0" specular="0.25" shininess="0.35"/>
    <material name="mat_blue_servo" rgba="0.08 0.36 0.68 1.0" specular="0.45" shininess="0.55"/>
    <material name="mat_blue_led" rgba="0.16 0.56 1.00 1.0" emission="0.35" specular="0.50" shininess="0.70"/>
    <material name="mat_label" rgba="0.93 0.93 0.91 1.0" specular="0.05" shininess="0.10"/>
    <material name="mat_tube" rgba="0.90 0.92 0.94 0.72" specular="0.22" shininess="0.30"/>
    <material name="mat_collar_red" rgba="0.42 0.14 0.14 1.0" specular="0.20" shininess="0.25"/>
    <material name="mat_lens_glass" rgba="0.05 0.08 0.14 1.0" specular="0.80" shininess="0.90"/>

    <material name="mat_wire_red" rgba="0.72 0.16 0.14 1.0" specular="0.20"/>
    <material name="mat_wire_grn" rgba="0.14 0.54 0.22 1.0" specular="0.20"/>
    <material name="mat_wire_yel" rgba="0.82 0.68 0.16 1.0" specular="0.20"/>

    <material name="mat_nut" rgba="0.10 0.10 0.12 1.0" specular="0.32" shininess="0.45"/>
    <material name="mat_nut_metal" rgba="0.14 0.145 0.16 1.0" specular="0.82" shininess="0.84" reflectance="0.10"/>
    <material name="mat_nut_glint" rgba="0.46 0.48 0.52 1.0" specular="0.92" shininess="0.92" reflectance="0.18"/>
    <material name="mat_cup" rgba="0.88 0.90 0.93 1.0" emission="0.44" specular="0.22" shininess="0.30"/>
    <material name="mat_cup_rim" rgba="0.74 0.78 0.84 1.0" emission="0.46" specular="0.26" shininess="0.35"/>
{blocks_asset_xml}
  </asset>

  <worldbody>
{lights_xml}

    <!-- Finite matte tabletop slab (top surface z=0.0) + outer lower room floor + subtle matte rear wall -->
    <geom name="tabletop" type="box" pos="0.0 0.0 -0.020" size="1.40 1.20 0.020" material="mat_floor"
          friction="0.85 0.005 0.0001" contype="1" conaffinity="1"/>
    <geom name="tabletop_trim" type="box" pos="0.0 0.0 -0.046" size="1.402 1.202 0.006" material="mat_desk_edge"
          contype="0" conaffinity="0"/>
    <geom name="room_floor" type="plane" pos="0.0 0.0 -0.740" size="8.0 8.0 0.1" material="mat_room_floor"
          contype="0" conaffinity="0"/>
    <geom name="rear_wall" type="box" pos="{wall_x:.3f} 0.0 0.450" size="0.030 2.400 1.200" material="mat_wall"
          contype="1" conaffinity="1"/>

    <body name="car_base" pos="0 0 0">
      <joint name="car_x" type="slide" axis="1 0 0" damping="18"/>
      <joint name="car_y" type="slide" axis="0 1 0" damping="18"/>
      <joint name="car_yaw" type="hinge" axis="0 0 1" damping="4"/>

      <!-- Clean collider for chassis-to-block physics (group 3 kept out of robot_cam view) -->
      <geom name="chassis_main" type="cylinder" pos="-0.015 0.0 0.068" size="0.102 0.048"
            rgba="0 0 0 0" mass="2.1" group="3" contype="1" conaffinity="1"/>

      <!-- 3 circular black acrylic deck plates -->
      <geom name="deck_bot" type="cylinder" pos="-0.015 0.0 0.036" size="0.105 0.002"
            material="mat_acrylic" mass="0.15" group="3" contype="0" conaffinity="0"/>
      <geom name="deck_mid" type="cylinder" pos="-0.015 0.0 0.074" size="0.105 0.002"
            material="mat_acrylic" mass="0.15" group="3" contype="0" conaffinity="0"/>
      <geom name="deck_top" type="cylinder" pos="-0.015 0.0 0.112" size="0.105 0.002"
            material="mat_acrylic" mass="0.15" group="3" contype="0" conaffinity="0"/>

      <!-- 6 vertical brass hex standoffs & silver top-deck cap screws -->
{standoff_xml}

      <!-- Internal deck hardware (controller PCB, power bank, battery pack, LED button, wire bundles) -->
      <geom name="ctrl_pcb" type="box" pos="-0.015 0.002 0.080" size="0.046 0.038 0.002"
            material="mat_pcb" group="3" contype="0" conaffinity="0"/>
      <geom name="pcb_ic" type="box" pos="-0.005 0.004 0.0835" size="0.012 0.012 0.002"
            material="mat_matte_black" group="3" contype="0" conaffinity="0"/>
      <geom name="pcb_hdr" type="box" pos="-0.042 0.018 0.085" size="0.006 0.016 0.004"
            material="mat_matte_black" group="3" contype="0" conaffinity="0"/>
      <geom name="power_bank" type="cylinder" pos="-0.018 -0.056 0.055" euler="0 1.5708 0" size="0.011 0.046"
            material="mat_silver" group="3" contype="0" conaffinity="0"/>
      <geom name="power_bank_cap" type="box" pos="0.030 -0.056 0.055" size="0.004 0.009 0.007"
            material="mat_matte_black" group="3" contype="0" conaffinity="0"/>
      <geom name="battery_pack" type="box" pos="-0.022 0.012 0.052" size="0.036 0.026 0.013"
            material="mat_blue_batt" group="3" contype="0" conaffinity="0"/>
      <geom name="blue_led_btn" type="cylinder" pos="0.018 -0.068 0.1165" size="0.0065 0.003"
            material="mat_blue_led" group="3" contype="0" conaffinity="0"/>
      <geom name="blue_led_collar" type="cylinder" pos="0.018 -0.068 0.106" size="0.005 0.006"
            material="mat_blue_servo" group="3" contype="0" conaffinity="0"/>
      <geom name="wire_bundle_1" type="capsule" fromto="-0.045 0.022 0.085 -0.075 0.032 0.108" size="0.0024"
            material="mat_wire_grn" group="3" contype="0" conaffinity="0"/>
      <geom name="wire_bundle_2" type="capsule" fromto="-0.045 0.016 0.085 -0.078 0.026 0.110" size="0.0022"
            material="mat_wire_red" group="3" contype="0" conaffinity="0"/>
      <geom name="wire_bundle_3" type="capsule" fromto="-0.072 -0.032 0.084 -0.076 -0.022 0.125" size="0.0022"
            material="mat_wire_yel" group="3" contype="0" conaffinity="0"/>

      <!-- Wide-tread drive wheels & front/rear support casters -->
{wheels_xml}
      <geom name="caster_front" type="cylinder" pos="0.068 0.0 0.014" euler="1.5708 0 0" size="0.014 0.006"
            material="mat_matte_black" group="3" contype="0" conaffinity="0"/>
      <geom name="caster_front_mount" type="box" pos="0.068 0.0 0.026" size="0.008 0.008 0.008"
            material="mat_silver" group="3" contype="0" conaffinity="0"/>
      <geom name="caster_rear" type="cylinder" pos="-0.095 0.0 0.014" euler="1.5708 0 0" size="0.014 0.006"
            material="mat_matte_black" group="3" contype="0" conaffinity="0"/>
      <geom name="caster_rear_mount" type="box" pos="-0.095 0.0 0.026" size="0.008 0.008 0.008"
            material="mat_silver" group="3" contype="0" conaffinity="0"/>

      <!-- C3 electronics/pump box on rear-center top deck + white side label + waist turntable platter -->
      <geom name="c3_pump_box" type="box" pos="-0.032 0.0 0.136" size="0.048 0.052 0.022"
            material="mat_matte_black" mass="0.22" group="3" contype="0" conaffinity="0"/>
      <geom name="c3_label_l" type="box" pos="-0.032 0.0525 0.136" size="0.016 0.0006 0.009"
            material="mat_label" group="3" contype="0" conaffinity="0"/>
      <geom name="c3_label_r" type="box" pos="-0.032 -0.0525 0.136" size="0.016 0.0006 0.009"
            material="mat_label" group="3" contype="0" conaffinity="0"/>
      <geom name="turntable_platter" type="cylinder" pos="-0.022 0.0 0.161" size="0.040 0.004"
            material="mat_matte_black" group="3" contype="0" conaffinity="0"/>
{rear_tube_xml}

      <!-- Ultrasonic twin-cylinder module on front deck (below robot_cam FOV) -->
      <geom name="us_pcb" type="box" pos="0.086 0.0 0.054" size="0.003 0.023 0.011"
            material="mat_blue_servo" group="3" contype="0" conaffinity="0"/>
      <geom name="us_cyl_l" type="cylinder" pos="0.092 0.012 0.054" euler="0 1.5708 0" size="0.0075 0.005"
            material="mat_silver" group="3" contype="0" conaffinity="0"/>
      <geom name="us_cyl_r" type="cylinder" pos="0.092 -0.012 0.054" euler="0 1.5708 0" size="0.0075 0.005"
            material="mat_silver" group="3" contype="0" conaffinity="0"/>

      <!-- L-shaped front camera bracket + dynamically pitched square camera housing & lens -->
      <geom name="cam_bracket_foot" type="box" pos="0.028 0.0 0.1155" size="0.012 0.020 0.002"
            material="mat_anodized" group="3" contype="0" conaffinity="0"/>
      <geom name="cam_bracket_l" type="box" pos="0.022 0.018 0.133" size="0.006 0.002 0.017"
            material="mat_anodized" group="3" contype="0" conaffinity="0"/>
      <geom name="cam_bracket_r" type="box" pos="0.022 -0.018 0.133" size="0.006 0.002 0.017"
            material="mat_anodized" group="3" contype="0" conaffinity="0"/>
      <body name="cam_head" pos="{_fmt(CAM_POS_LOCAL)}" euler="0 {th:.5f} 0">
        <geom name="cam_housing" type="box" pos="-0.004 0.0 0.0" size="0.007 0.017 0.017"
              material="mat_matte_black" group="3" contype="0" conaffinity="0"/>
        <geom name="cam_lens_barrel" type="cylinder" pos="0.005 0.0 0.0" euler="0 1.5708 0" size="0.0085 0.004"
              material="mat_anodized" group="3" contype="0" conaffinity="0"/>
        <geom name="cam_lens_ring" type="cylinder" pos="0.009 0.0 0.0" euler="0 1.5708 0" size="0.0072 0.001"
              material="mat_silver" group="3" contype="0" conaffinity="0"/>
        <geom name="cam_lens_glass" type="cylinder" pos="0.0098 0.0 0.0" euler="0 1.5708 0" size="0.0048 0.0005"
              material="mat_lens_glass" group="3" contype="0" conaffinity="0"/>
      </body>
      <camera name="robot_cam" pos="{_fmt(CAM_POS_LOCAL)}" xyaxes="{_fmt(cam_xyaxes)}" fovy="{CAM_FOVY_DEG:.4f}"/>

      <!-- Articulated Waist-Yaw + 4-Bar Style Parallel Arm + Real End-Effector -->
      <body name="arm_turret" pos="{ARM_TURRET_X:.5f} 0 {ARM_TURRET_Z:.5f}" gravcomp="1">
        <joint name="arm_yaw" type="hinge" axis="0 0 1" range="-1.57 1.57" damping="1.8"/>

        <!-- Black U-shaped shoulder plates + cross spacers -->
        <geom name="turret_base" type="cylinder" pos="0 0 0.004" size="0.036 0.004"
              material="mat_anodized" mass="0.04" contype="0" conaffinity="0"/>
        <geom name="turret_plate_l" type="box" pos="0.004 0.027 0.029" size="0.030 0.0025 0.025"
              material="mat_anodized" mass="0.03" contype="0" conaffinity="0"/>
        <geom name="turret_plate_r" type="box" pos="0.004 -0.027 0.029" size="0.030 0.0025 0.025"
              material="mat_anodized" mass="0.03" contype="0" conaffinity="0"/>
        <geom name="turret_spacer" type="cylinder" pos="-0.020 0 0.025" euler="1.5708 0 0" size="0.0035 0.027"
              material="mat_brass" contype="0" conaffinity="0"/>
        <!-- Blue 25kg servo box + mounting screws + servo wire -->
        <geom name="servo_sh_box" type="box" pos="0.008 0.038 0.034" size="0.020 0.010 0.014"
              material="mat_blue_servo" mass="0.04" contype="0" conaffinity="0"/>
        <geom name="servo_sh_cap" type="box" pos="-0.003 0.038 0.034" size="0.010 0.0105 0.0142"
              material="mat_matte_black" contype="0" conaffinity="0"/>
        <geom name="servo_screw_1" type="cylinder" pos="0.022 0.0485 0.042" euler="1.5708 0 0" size="0.0018 0.001"
              material="mat_silver" contype="0" conaffinity="0"/>
        <geom name="servo_screw_2" type="cylinder" pos="0.022 0.0485 0.026" euler="1.5708 0 0" size="0.0018 0.001"
              material="mat_silver" contype="0" conaffinity="0"/>
        <geom name="servo_wire_a" type="capsule" fromto="-0.010 0.038 0.024 -0.024 0.034 0.006" size="0.0016"
              material="mat_wire_red" contype="0" conaffinity="0"/>
        <geom name="servo_wire_b" type="capsule" fromto="-0.010 0.036 0.024 -0.026 0.030 0.006" size="0.0016"
              material="mat_wire_yel" contype="0" conaffinity="0"/>

        <!-- Structurally vertical wrist + spring/nut/bellows cup assembly driven in (r, z) under turret -->
        <body name="arm_ee" pos="0 0 0" gravcomp="1">
          <joint name="arm_r" type="slide" axis="1 0 0" range="0.04 0.34" damping="12.0"/>
          <joint name="arm_z" type="slide" axis="0 0 1" range="-0.16 0.15" damping="12.0"/>

          <!-- Slim dual-rail black anodized wrist bracket + central dark clevis (z_from_cup = 0.0365 .. 0.072) -->
          <geom name="wrist_rail_l" type="box" pos="0 0.0108 -0.0138" size="0.0105 0.0024 0.0178"
                material="mat_anodized" mass="0.02" contype="0" conaffinity="0"/>
          <geom name="wrist_rail_r" type="box" pos="0 -0.0108 -0.0138" size="0.0105 0.0024 0.0178"
                material="mat_anodized" mass="0.02" contype="0" conaffinity="0"/>
          <geom name="wrist_clevis" type="box" pos="-0.001 0 -0.0138" size="0.0070 0.0098 0.0175"
                material="mat_anodized" mass="0.02" contype="4" conaffinity="1"/>
          <geom name="wrist_bolt_l" type="cylinder" pos="0 0.0148 -0.0235" euler="1.5708 0 0" size="0.0034 0.0020"
                material="mat_silver" contype="0" conaffinity="0"/>
          <geom name="wrist_bolt_r" type="cylinder" pos="0 -0.0148 -0.0235" euler="1.5708 0 0" size="0.0034 0.0020"
                material="mat_silver" contype="0" conaffinity="0"/>
          <geom name="wrist_brass_block" type="box" pos="-0.0080 0 -0.0235" size="0.0016 0.0062 0.0022"
                material="mat_brass" contype="0" conaffinity="0"/>

          <!-- Center pneumatic fitting + subtle maroon collar + translucent tube -->
          <geom name="ee_fitting" type="cylinder" pos="-0.005 0 -0.0125" size="0.0042 0.0042"
                material="mat_silver" contype="0" conaffinity="0"/>
          <geom name="ee_red_collar" type="cylinder" pos="-0.005 0 -0.0075" size="0.0038 0.0010"
                material="mat_collar_red" contype="0" conaffinity="0"/>
          <geom name="ee_tube" type="cylinder" pos="-0.005 0 0.0035" size="0.0026 0.0100"
                material="mat_tube" contype="0" conaffinity="0"/>

          <!-- Silver exposed coil spring (z_from_cup = 0.020 .. 0.035 -> z_local = -0.048 .. -0.033) -->
{spring_xml}

          <!-- Spring-loaded vertical suction plunger (zero pitch/roll tilt) -->
          <body name="cup_plunger" pos="0 0 0" gravcomp="1">
            <joint name="cup_spring" type="slide" axis="0 0 1" range="0.0 0.014" stiffness="180" damping="6.0" springref="0.0"/>

{hex_nut_xml}

            <!-- Stepped cool translucent silicone bellows cup + subtle contour rim rings -->
            <geom name="cup_neck" type="cylinder" pos="0 0 -0.05680" size="0.00650 0.00230"
                  material="mat_cup" mass="0.01" contype="4" conaffinity="1"/>
            <geom name="cup_bellows" type="cylinder" pos="0 0 -0.06130" size="0.00900 0.00230"
                  material="mat_cup" mass="0.01" contype="4" conaffinity="1"/>
            <geom name="cup_bellows_rim" type="cylinder" pos="0 0 -0.06130" size="0.00920 0.00055"
                  material="mat_cup_rim" mass="0.001" contype="0" conaffinity="0"/>
            <geom name="cup_mouth" type="cylinder" pos="0 0 -0.06575" size="0.01100 0.00225"
                  material="mat_cup" mass="0.02" friction="0.02 0.001 0.0001" condim="4"
                  contype="4" conaffinity="1" solimp="0.95 0.99 0.001" solref="0.01 1"/>
            <geom name="cup_mouth_rim" type="cylinder" pos="0 0 -0.06720" size="0.01120 0.00055"
                  material="mat_cup_rim" mass="0.001" contype="0" conaffinity="0"/>
            <site name="cup_mouth_site" pos="0 0 -0.06800" size="0.002" rgba="0 0 0 0"/>
          </body>
        </body>

        <!-- Visual 4-bar linkage struts synced to arm_ee wrist pin via exact analytical IK -->
        <body name="arm_upper" pos="0 0 {ARM_SHOULDER_DZ:.5f}" gravcomp="1">
          <joint name="arm_sh" type="hinge" axis="0 1 0" range="-2.45 0.85" damping="1.0"/>

          <!-- Twin parallel black anodized upper struts + upper parallel link bar + silver pivot bolts -->
          <geom name="upper_strut_l" type="box" pos="0.0775 0.022 0" size="0.082 0.0025 0.010"
                material="mat_anodized" mass="0.001" contype="0" conaffinity="0"/>
          <geom name="upper_strut_r" type="box" pos="0.0775 -0.022 0" size="0.082 0.0025 0.010"
                material="mat_anodized" mass="0.001" contype="0" conaffinity="0"/>
          <geom name="upper_link_l" type="box" pos="0.0775 0.017 0.024" size="0.078 0.0022 0.0042"
                material="mat_anodized" mass="0.001" contype="0" conaffinity="0"/>
          <geom name="upper_link_r" type="box" pos="0.0775 -0.017 0.024" size="0.078 0.0022 0.0042"
                material="mat_anodized" mass="0.001" contype="0" conaffinity="0"/>
          <geom name="upper_spacer_1" type="cylinder" pos="0.055 0 0" euler="1.5708 0 0" size="0.0025 0.022"
                material="mat_silver" contype="0" conaffinity="0"/>
          <geom name="upper_spacer_2" type="cylinder" pos="0.110 0 0" euler="1.5708 0 0" size="0.0025 0.022"
                material="mat_silver" contype="0" conaffinity="0"/>
          <geom name="sh_pivot_bolt_l" type="cylinder" pos="0 0.029 0" euler="1.5708 0 0" size="0.0042 0.003"
                material="mat_silver" contype="0" conaffinity="0"/>
          <geom name="sh_pivot_bolt_r" type="cylinder" pos="0 -0.029 0" euler="1.5708 0 0" size="0.0042 0.003"
                material="mat_silver" contype="0" conaffinity="0"/>
          <geom name="el_pivot_bolt_l" type="cylinder" pos="{ARM_L1:.5f} 0.027 0" euler="1.5708 0 0" size="0.0042 0.003"
                material="mat_silver" contype="0" conaffinity="0"/>
          <geom name="el_pivot_bolt_r" type="cylinder" pos="{ARM_L1:.5f} -0.027 0" euler="1.5708 0 0" size="0.0042 0.003"
                material="mat_silver" contype="0" conaffinity="0"/>

          <body name="arm_forearm" pos="{ARM_L1:.5f} 0 0" gravcomp="1">
            <joint name="arm_el" type="hinge" axis="0 1 0" range="0.10 2.85" damping="1.0"/>

            <!-- Twin parallel black forearm bars + parallel linkage rod + air tube -->
            <geom name="forearm_bar_l" type="box" pos="0.0825 0.017 0" size="0.087 0.0025 0.0085"
                  material="mat_anodized" mass="0.001" contype="0" conaffinity="0"/>
            <geom name="forearm_bar_r" type="box" pos="0.0825 -0.017 0" size="0.087 0.0025 0.0085"
                  material="mat_anodized" mass="0.001" contype="0" conaffinity="0"/>
            <geom name="forearm_link_l" type="box" pos="0.0825 0.012 0.019" size="0.082 0.0020 0.0038"
                  material="mat_anodized" mass="0.001" contype="0" conaffinity="0"/>
            <geom name="forearm_link_r" type="box" pos="0.0825 -0.012 0.019" size="0.082 0.0020 0.0038"
                  material="mat_anodized" mass="0.001" contype="0" conaffinity="0"/>
            <geom name="forearm_bolt_1" type="cylinder" pos="0.055 0 0" euler="1.5708 0 0" size="0.0024 0.020"
                  material="mat_silver" contype="0" conaffinity="0"/>
            <geom name="forearm_bolt_2" type="cylinder" pos="0.115 0 0" euler="1.5708 0 0" size="0.0024 0.020"
                  material="mat_silver" contype="0" conaffinity="0"/>
            <geom name="forearm_air_tube" type="capsule" fromto="0.010 0 -0.012 0.155 0 -0.012" size="0.0024"
                  material="mat_tube" contype="0" conaffinity="0"/>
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
    <position name="act_arm_r" joint="arm_r" kp="900" kv="45.0" ctrlrange="0.04 0.34" forcerange="-8.0 8.0"/>
    <position name="act_arm_z" joint="arm_z" kp="900" kv="45.0" ctrlrange="-0.16 0.15" forcerange="-2.2 2.2"/>
  </actuator>

  <keyframe>
    <key name="init" qpos="{car_x:.5f} {car_y:.5f} {car_yaw_rad:.5f} {q_yaw:.6f} {r_w:.6f} {z_rel:.6f} 0.00000 {q_sh:.6f} {q_el:.6f}{' ' + ' '.join(block_qpos_parts) if block_qpos_parts else ''}"/>
  </keyframe>
</mujoco>'''
    return xml
