"""Configurable scene presets, L1-L6 benchmark tasks, and declarative config schema for ros2car_sim."""
import copy
import json
import math
from pathlib import Path
import random
import re

LIGHTING_PRESETS = {
    "neutral": {
        "azimuth_deg": 35.0,
        "elevation_deg": 52.0,
        "intensity": 0.95,
        "ambient": 0.30,
        "tint_rgb": [1.0, 1.0, 1.0],
        "cast_shadow": True,
        "shadow_size": 2048,
    },
    "warm": {
        "azimuth_deg": 42.0,
        "elevation_deg": 48.0,
        "intensity": 0.95,
        "ambient": 0.28,
        "tint_rgb": [1.05, 0.92, 0.72],
        "cast_shadow": True,
        "shadow_size": 2048,
    },
    "cool": {
        "azimuth_deg": -35.0,
        "elevation_deg": 55.0,
        "intensity": 0.95,
        "ambient": 0.30,
        "tint_rgb": [0.80, 0.92, 1.05],
        "cast_shadow": True,
        "shadow_size": 2048,
    },
    "harsh_side": {
        "azimuth_deg": 65.0,
        "elevation_deg": 32.0,
        "intensity": 1.05,
        "ambient": 0.22,
        "tint_rgb": [1.05, 0.92, 0.72],
        "cast_shadow": True,
        "shadow_size": 2048,
    },
    "lab_overhead_right": {
        "azimuth_deg": -174.0,
        "elevation_deg": 59.0,
        "intensity": 1.00,
        "ambient": 0.31,
        "tint_rgb": [0.99, 0.99, 1.00],
        "cast_shadow": True,
        "shadow_size": 2048,
        "key_diffuse_scale": 0.22,
        "fill_intensity": 0.24,
        "soft_shadow": True,
    },
    "lab_shadow_close": {
        "azimuth_deg": -173.0,
        "elevation_deg": 58.0,
        "intensity": 1.02,
        "ambient": 0.30,
        "tint_rgb": [0.99, 0.99, 1.00],
        "cast_shadow": True,
        "shadow_size": 2048,
        "key_diffuse_scale": 0.28,
        "fill_intensity": 0.20,
        "soft_shadow": True,
    },
    "c55_warm_wood_night": {
        "azimuth_deg": 12.0,
        "elevation_deg": 79.5,
        "intensity": 1.00,
        "ambient": 0.24,
        "ambient_direct": 0.25,
        "tint_rgb": [1.04, 0.98, 0.91],
        "cast_shadow": True,
        "shadow_size": 4096,
        "key_diffuse_scale": 0.45,
        "fill_intensity": 0.21,
        "side_fill_intensity": 0.26,
        "soft_shadow": False,
        "light_dist": 2.5,
        "light_target_xyz": [0.24, 0.0, 0.0],
        "shadow_clip": 0.48,
    },
    "c55_bright_daylight_wood": {
        "azimuth_deg": 12.0,
        "elevation_deg": 79.5,
        "intensity": 1.00,
        "ambient": 0.28,
        "ambient_direct": 0.28,
        "tint_rgb": [1.03, 0.99, 0.94],
        "cast_shadow": True,
        "shadow_size": 4096,
        "key_diffuse_scale": 0.42,
        "fill_intensity": 0.20,
        "side_fill_intensity": 0.22,
        "soft_shadow": False,
        "light_dist": 2.5,
        "light_target_xyz": [0.20, 0.0, 0.0],
        "shadow_clip": 0.48,
    },
    "c55_dim_wood": {
        "azimuth_deg": 12.0,
        "elevation_deg": 79.5,
        "intensity": 0.85,
        "ambient": 0.16,
        "ambient_direct": 0.19,
        "tint_rgb": [0.99, 0.95, 0.90],
        "cast_shadow": True,
        "shadow_size": 4096,
        "key_diffuse_scale": 0.38,
        "fill_intensity": 0.15,
        "side_fill_intensity": 0.15,
        "soft_shadow": False,
        "light_dist": 2.5,
        "light_target_xyz": [0.20, 0.0, 0.0],
        "shadow_clip": 0.48,
    },
}

C55_ARM_SHADOW_MODES = ("none", "realistic", "harsh_overhead")
C55_REALISM_TIERS = ("standard", "real_stress", "shadow_twin")
BLOCK_FINISHES = ("matte", "glossy_varnish")
C55_EDGE_ZONES = ("any", "left", "right", "near_left", "near_right", "far_left", "far_right")

# Real-car trial15-20 stress perturbation profile (ONLY enabled under realism_tier="real_stress" or explicit overrides)
C55_REAL_STRESS_NOISE = {
    "arm_polar_warp_mm": 8.8,
    "arm_gravity_sag_mm": 3.0,
    "arm_low_z_forward_mm": 6.2,
    "arm_low_z_compress_mm": 4.6,
    "arm_xy_jitter_mm": 1.00,
    "arm_z_jitter_mm": 1.00,
    "arm_deadband_mm": 0.65,
    "usb_cam_dynamic_ae_strength": 0.85,
    "usb_cam_dynamic_awb_strength": 0.60,
}

# Real-car trial20 smooth laminated wood floor & soft silicone cup friction (ONLY applied under realism_tier="real_stress")
C55_REAL_STRESS_FLOOR_FRICTION = "0.34 0.004 0.0001"
C55_REAL_STRESS_BLOCK_FRICTION = "0.34 0.004 0.0001"
C55_REAL_STRESS_CUP_FRICTION = "0.45 0.004 0.0001"

DEFAULT_FIRMWARE_CONFIG = {
    "enabled": False,
    "z_floor_stop_cmd": None,
    "max_radial_xy_hard": None,
    "low_z_radial_xy_hard": None,
    "low_z_radial_z_thresh": 10.0,
    "near_deadzone_x": None,
    "near_deadzone_x_by_z": None,
    "near_deadzone_z": 22.0,
    "near_deadzone_dx_mm": 0.0,
    "near_deadzone_dz_mm": 0.0,
    "near_deadzone_seal_penalty": 0.0,
    "post_pump_drop_first_move": False,
}

C55_CAMERA_INTRINSICS = {
    "image_wh": [640, 480],
    "fx": 492.111152,
    "fy": 495.423991,
    "cx": 315.249085,
    "cy": 243.659192,
    "dist_coeffs": [0.016344, -0.08881, 0.007675, -0.020158, 0.0],
    "apply_lens_distortion": True,
}

C55_FIRMWARE_CONFIG = {
    "enabled": True,
    "z_floor_stop_cmd": -20.0,
    "max_radial_xy_hard": 345.0,
    "low_z_radial_xy_hard": 334.0,
    "low_z_radial_z_thresh": 10.0,
    "near_deadzone_x": 235.0,
    "near_deadzone_x_by_z": [[-18.0, 230.0], [-10.0, 220.0], [0.0, 210.0]],
    "near_deadzone_z": 16.0,
    "near_deadzone_dx_mm": -5.5,
    "near_deadzone_dz_mm": -3.5,
    "near_deadzone_seal_penalty": 0.35,
    "post_pump_drop_first_move": True,
}


def eval_near_deadzone_x_limit(fw, tz):
    """Evaluate c55 near-elbow-fold X threshold (cmd units) at height `tz`.

    Uses piecewise-linear `near_deadzone_x_by_z` (`[[z, x], ...]`, clamped at endpoints)
    when present and non-empty; otherwise falls back to scalar `near_deadzone_x`.
    """
    if not isinstance(fw, dict):
        return None
    curve = fw.get("near_deadzone_x_by_z")
    if isinstance(curve, (list, tuple)) and len(curve) > 0:
        pts = []
        for item in curve:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                pts.append((float(item[0]), float(item[1])))
        if pts:
            pts.sort(key=lambda p: p[0])
            zf = float(tz)
            if zf <= pts[0][0]:
                return pts[0][1]
            if zf >= pts[-1][0]:
                return pts[-1][1]
            for (z0, x0), (z1, x1) in zip(pts[:-1], pts[1:]):
                if z0 <= zf <= z1:
                    if abs(z1 - z0) < 1e-9:
                        return x1
                    t = (zf - z0) / (z1 - z0)
                    return x0 + t * (x1 - x0)
            return pts[-1][1]
    x_lim = fw.get("near_deadzone_x")
    return None if x_lim is None else float(x_lim)

# Real-car c55 fixed camera optical center & pitch rotation pivot relative to legacy CAM_POS_LOCAL (30.0, 0.0, 164.0) mm:
#   X_cam = 85.9 mm (top deck front 110.9 mm - 25.0 mm), Y_cam = 0.0 mm, Z_cam = 155.0 mm (inclinometer pitch = 31.3 +/- 0.1 deg)
C55_FIXED_CAM_OFFSET_MM = [55.9, 0.0, -9.0]
C55_DEFAULT_PITCH_DEG = 31.3

C55_ARM_SCALE_TRIAL15 = {
    "sx_mm_per_unit": 0.675,
    "sy_ratio": 1.665,
    "sz_ratio": 1.863,
    "x_ref": 250.0,
    "x_base_m": 0.241,
    "z_table_cmd": -22.0,
    "z_phys_table_cmd": -38.0,
    "arm_z_drift": 0.0322,
    "z_drift_ref": 31.0,
    "x_min_cmd": 100.0,
    "x_max_cmd": 360.0,
    "y_min_cmd": -85.0,
    "y_max_cmd": 85.0,
    "z_min_cmd": -30.0,
    "z_max_cmd": 140.0,
}

C55_TRUE_COLORS = ("#d31e26", "#009e77", "#007ee1", "#d6b037")

C55_BLOCK_POOL = {
    "cube_30": {
        "block_type": "cube_30",
        "size_mm": [30.0, 30.0, 30.0],
        "colors": C55_TRUE_COLORS,
        "is_ultra_short": False,
        "mass": 0.035,
        "stress_mass": 0.025,
        "roughness": 0.56,
    },
    "cube_40": {
        "block_type": "cube_40",
        "size_mm": [40.0, 40.0, 40.0],
        "colors": C55_TRUE_COLORS,
        "is_ultra_short": False,
        "mass": 0.060,
        "roughness": 0.56,
    },
    "cube_50": {
        "block_type": "cube_50",
        "size_mm": [50.0, 50.0, 50.0],
        "colors": C55_TRUE_COLORS,
        "is_ultra_short": False,
        "mass": 0.095,
        "roughness": 0.58,
    },
    "flat_40x40x20": {
        "block_type": "flat_40x40x20",
        "size_mm": [40.0, 40.0, 20.0],
        "colors": C55_TRUE_COLORS,
        "is_ultra_short": True,
        "mass": 0.042,
        "roughness": 0.52,
    },
}

C55_COLOR_NAMES = {
    "red": "#d31e26",
    "green": "#009e77",
    "blue": "#007ee1",
    "yellow": "#d6b037",
}

C55_USB_CAM_CCM = [
    [0.9550, 0.2350, 0.0820],
    [0.1420, 0.7780, 0.1900],
    [0.2180, -0.1580, 1.0350],
]

C55_ISP_PROFILES = {
    "c55_warm_wood_night": {
        "usb_cam_brightness_bias": 0.0,
        "usb_cam_gamma": 1.19,
        "usb_cam_contrast": 1.00,
        "usb_cam_s_curve": 0.42,
        "usb_cam_saturation": 1.00,
        "usb_cam_wb_gains": [1.00, 1.00, 1.00],
        "usb_cam_ccm": copy.deepcopy(C55_USB_CAM_CCM),
        "usb_cam_black_lift_rgb": [22.0, 10.0, 10.0],
        "usb_cam_lens_blur_sigma": 0.08,
        "usb_cam_near_defocus_sigma": 1.55,
        "usb_cam_sensor_noise_std": 3.2,
        "usb_cam_chroma_noise_std": 1.05,
        "usb_cam_jpeg_quality": 0,
    },
    "c55_bright_daylight_wood": {
        "usb_cam_brightness_bias": 0.0,
        "usb_cam_gamma": 1.10,
        "usb_cam_contrast": 1.00,
        "usb_cam_s_curve": 0.40,
        "usb_cam_saturation": 1.00,
        "usb_cam_wb_gains": [1.00, 1.00, 1.00],
        "usb_cam_ccm": copy.deepcopy(C55_USB_CAM_CCM),
        "usb_cam_black_lift_rgb": [20.0, 10.0, 10.0],
        "usb_cam_lens_blur_sigma": 0.30,
        "usb_cam_near_defocus_sigma": 1.45,
        "usb_cam_sensor_noise_std": 2.6,
        "usb_cam_chroma_noise_std": 0.85,
        "usb_cam_jpeg_quality": 0,
    },
    "c55_dim_wood": {
        "usb_cam_brightness_bias": -2.0,
        "usb_cam_gamma": 1.12,
        "usb_cam_contrast": 1.00,
        "usb_cam_s_curve": 0.40,
        "usb_cam_saturation": 1.00,
        "usb_cam_wb_gains": [1.00, 1.00, 1.00],
        "usb_cam_ccm": copy.deepcopy(C55_USB_CAM_CCM),
        "usb_cam_black_lift_rgb": [18.0, 9.0, 10.0],
        "usb_cam_lens_blur_sigma": 0.34,
        "usb_cam_near_defocus_sigma": 1.55,
        "usb_cam_sensor_noise_std": 3.8,
        "usb_cam_chroma_noise_std": 1.20,
        "usb_cam_jpeg_quality": 0,
    },
}

C55_DEFAULT_PITCHES_DEG = (25.0, 27.5, 30.0, 32.5, 35.0)

NUT_STYLES = ("matte_cyl", "metallic_hex")
END_EFFECTOR_STYLES = ("legacy", "c55_real_acrylic")

REAL_CAR_NOISE = {
    "arm_noise_mm": 3.2,
    "arm_xy_jitter_mm": 0.0,
    "arm_z_jitter_mm": 0.0,
    "arm_deadband_mm": 2.0,
    "arm_z_backlash_mm": 3.5,
    "arm_z_drift_deg": 32.5,
    "chassis_slip": 0.12,
    "chassis_deadband_s": 0.07,
    "chassis_yaw_drift": 0.18,
    "chassis_turn_asym": 1.0,
    "cam_jitter_px": 0.0,
    "cam_color_shift": 0.0,
    "cam_sensor_noise": 0.0,
    "strict_suction_seal": True,
    "suction_min_coverage": 0.92,
    "overpress_reject_mm": 25.0,
}

REAL_CAR_FULL_NOISE = {
    "arm_noise_mm": 0.0,
    "arm_xy_jitter_mm": 1.8,
    "arm_z_jitter_mm": 1.5,
    "arm_deadband_mm": 1.0,
    "arm_z_backlash_mm": 2.0,
    "arm_z_drift_deg": 27.0,
    "chassis_slip": 0.10,
    "chassis_deadband_s": 0.07,
    "chassis_yaw_drift": 0.15,
    "chassis_turn_asym": 1.70,
    "cam_jitter_px": 0.0,
    "cam_color_shift": 0.08,
    "cam_sensor_noise": 1.2,
    "strict_suction_seal": True,
    "suction_min_coverage": 0.92,
    "overpress_reject_mm": 25.0,
}

ZERO_NOISE = {
    "arm_noise_mm": 0.0,
    "arm_xy_jitter_mm": 0.0,
    "arm_z_jitter_mm": 0.0,
    "arm_deadband_mm": 0.0,
    "arm_z_backlash_mm": 0.0,
    "arm_z_drift_deg": 0.0,
    "chassis_slip": 0.0,
    "chassis_deadband_s": 0.0,
    "chassis_yaw_drift": 0.0,
    "chassis_turn_asym": 1.0,
    "cam_jitter_px": 0.0,
    "cam_color_shift": 0.0,
    "cam_sensor_noise": 0.0,
    "strict_suction_seal": True,
    "suction_min_coverage": 0.92,
    "overpress_reject_mm": 25.0,
}

DEFAULT_EVAL_RULES = {
    "max_calls": 64,
    "max_wall_s": 600.0,
    "n_opt": 20,
    "expose_vacuum_sensor": False,
    "expose_tactile_stall": False,
    "strict_veto": False,
}

BENCHMARK_EVAL_RULES = {
    "bench_l1_arm_pick": {
        "max_calls": 24,
        "max_wall_s": 480.0,
        "n_opt": 8,
        "expose_vacuum_sensor": False,
        "expose_tactile_stall": False,
        "strict_veto": True,
    },
    "bench_l2_approach_pick": {
        "max_calls": 35,
        "max_wall_s": 700.0,
        "n_opt": 12,
        "expose_vacuum_sensor": False,
        "expose_tactile_stall": False,
        "strict_veto": True,
    },
    "bench_l3_color_place": {
        "max_calls": 52,
        "max_wall_s": 1020.0,
        "n_opt": 20,
        "expose_vacuum_sensor": False,
        "expose_tactile_stall": False,
        "strict_veto": True,
    },
    "bench_l4_search_noisy": {
        "max_calls": 52,
        "max_wall_s": 1020.0,
        "n_opt": 18,
        "expose_vacuum_sensor": False,
        "expose_tactile_stall": False,
        "strict_veto": True,
    },
    "bench_l5_stack_blocks": {
        "max_calls": 61,
        "max_wall_s": 1200.0,
        "n_opt": 24,
        "expose_vacuum_sensor": False,
        "expose_tactile_stall": False,
        "strict_veto": True,
    },
    "bench_l6_dual_sort": {
        "max_calls": 91,
        "max_wall_s": 1800.0,
        "n_opt": 38,
        "expose_vacuum_sensor": False,
        "expose_tactile_stall": False,
        "strict_veto": True,
    },
}

FLOOR_TEXTURES = ("matte_desk", "matte_grid", "solid", "wood")


def hex_to_rgb01(value, default=(0.88, 0.88, 0.88)):
    """Convert `#rrggbb` or 3-element RGB into normalized `[r, g, b]` floats in [0, 1]."""
    if isinstance(value, (list, tuple)) and len(value) == 3:
        vals = [float(v) for v in value]
        scale = 255.0 if max(vals) > 1.05 else 1.0
        return [round(max(0.0, min(1.0, v / scale)), 4) for v in vals]
    s = str(value or "").strip().lstrip("#")
    if len(s) == 6 and re.fullmatch(r"[0-9a-fA-F]{6}", s):
        return [round(int(s[i : i + 2], 16) / 255.0, 4) for i in (0, 2, 4)]
    return list(default)


def rgb01_to_hex(rgb):
    r, g, b = [max(0, min(255, int(round(float(v) * 255.0)))) for v in rgb[:3]]
    return f"#{r:02x}{g:02x}{b:02x}"


def normalize_hex(value, default="#e2e2e2"):
    return rgb01_to_hex(hex_to_rgb01(value, default=hex_to_rgb01(default)))


DEFAULT_SCENE_CONFIG = {
    "task": "yellow_green_cubes",
    "preset": "yellow_green_cubes",
    "seed": 2026,
    "tag": "",
    "camera_pitch_deg": 30.0,
    "floor": {
        "color": "#e2e2e2",
        "texture": "matte_desk",
        "reflectance": 0.0,
        "specular": 0.03,
    },
    "wall": {
        "color": "#ededeb",
        "x_m": 1.35,
    },
    "lighting": {
        "preset": "neutral",
        **LIGHTING_PRESETS["neutral"],
    },
    "car": {
        "x": 0.0,
        "y": 0.0,
        "yaw_deg": 0.0,
        "arm_xyz": [250.0, 0.0, 62.0],
        "nut_style": "matte_cyl",
    },
    "blocks": [],
    "targets": [],
    "noise": copy.deepcopy(ZERO_NOISE),
    "eval_rules": copy.deepcopy(DEFAULT_EVAL_RULES),
}

PRESETS = {
    "default_red": {
        "preset": "default_red",
        "camera_pitch_deg": 30.0,
        "floor": {"color": "#e2e2e2", "texture": "matte_desk", "reflectance": 0.0},
        "lighting": {"preset": "neutral", **LIGHTING_PRESETS["neutral"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 62.0]},
        "blocks": [
            {
                "name": "red_block",
                "size_mm": [46.0, 31.0, 30.0],
                "pos_m": [0.36, 0.02],
                "yaw_deg": 8.0,
                "color": "#d83428",
                "roughness": 0.65,
                "mass": 0.06,
            }
        ],
        "noise": {"arm_noise_mm": 0.0, "arm_deadband_mm": 0.0, "chassis_slip": 0.0, "strict_suction_seal": True},
    },
    "yellow_green_cubes": {
        "preset": "yellow_green_cubes",
        "camera_pitch_deg": 30.0,
        "floor": {"color": "#e2e2e2", "texture": "matte_desk", "reflectance": 0.0},
        "lighting": {"preset": "neutral", **LIGHTING_PRESETS["neutral"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 62.0]},
        "blocks": [
            {
                "name": "yellow_cube",
                "size_mm": [60.0, 60.0, 60.0],
                "pos_m": [0.38, 0.075],
                "yaw_deg": 12.0,
                "color": "#e8d048",
                "roughness": 0.65,
                "mass": 0.09,
            },
            {
                "name": "green_cube",
                "size_mm": [60.0, 60.0, 60.0],
                "pos_m": [0.40, -0.08],
                "yaw_deg": 35.0,
                "color": "#68aa6a",
                "roughness": 0.65,
                "mass": 0.09,
            },
        ],
        "noise": {"arm_noise_mm": 0.0, "arm_deadband_mm": 0.0, "chassis_slip": 0.0, "strict_suction_seal": True},
    },
    "multi_shape_blocks": {
        "preset": "multi_shape_blocks",
        "camera_pitch_deg": 30.0,
        "floor": {"color": "#e4e4e4", "texture": "matte_desk", "reflectance": 0.0},
        "lighting": {"preset": "neutral", **LIGHTING_PRESETS["neutral"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 62.0]},
        "blocks": [
            {
                "name": "orange_tile",
                "size_mm": [42.0, 34.0, 14.0],
                "pos_m": [0.35, 0.07],
                "yaw_deg": 5.0,
                "color": "#ea7c28",
                "roughness": 0.65,
                "mass": 0.04,
            },
            {
                "name": "blue_bar",
                "size_mm": [36.0, 70.0, 52.0],
                "pos_m": [0.42, -0.07],
                "yaw_deg": 22.0,
                "color": "#2c6cd6",
                "roughness": 0.65,
                "mass": 0.08,
            },
            {
                "name": "purple_cube",
                "size_mm": [50.0, 50.0, 50.0],
                "pos_m": [0.50, 0.01],
                "yaw_deg": 42.0,
                "color": "#9448b8",
                "roughness": 0.65,
                "mass": 0.08,
            },
        ],
        "noise": {"arm_noise_mm": 0.0, "arm_deadband_mm": 0.0, "chassis_slip": 0.0, "strict_suction_seal": True},
    },
    "harsh_shadow_warm": {
        "preset": "harsh_shadow_warm",
        "camera_pitch_deg": 30.0,
        "floor": {"color": "#c9b18f", "texture": "wood", "reflectance": 0.0},
        "lighting": {"preset": "harsh_side", **LIGHTING_PRESETS["harsh_side"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 62.0]},
        "blocks": [
            {
                "name": "yellow_cube",
                "size_mm": [58.0, 58.0, 58.0],
                "pos_m": [0.37, 0.05],
                "yaw_deg": 15.0,
                "color": "#e8d048",
                "roughness": 0.65,
                "mass": 0.08,
            },
            {
                "name": "red_block",
                "size_mm": [46.0, 31.0, 30.0],
                "pos_m": [0.41, -0.06],
                "yaw_deg": -18.0,
                "color": "#d83428",
                "roughness": 0.65,
                "mass": 0.06,
            },
        ],
        "noise": {"arm_noise_mm": 0.0, "arm_deadband_mm": 0.0, "chassis_slip": 0.0, "strict_suction_seal": True},
    },
    "empty_calibration": {
        "preset": "empty_calibration",
        "camera_pitch_deg": 30.0,
        "floor": {"color": "#e2e2e2", "texture": "matte_desk", "reflectance": 0.0},
        "lighting": {"preset": "neutral", **LIGHTING_PRESETS["neutral"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0]},
        "blocks": [],
        "noise": {"arm_noise_mm": 0.0, "arm_deadband_mm": 0.0, "chassis_slip": 0.0, "strict_suction_seal": True},
    },
    "red3_gray2": {
        "preset": "red3_gray2",
        "camera_pitch_deg": 30.0,
        "floor": {"color": "#e2e2e2", "texture": "matte_desk", "reflectance": 0.0},
        "lighting": {"preset": "neutral", **LIGHTING_PRESETS["neutral"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 62.0]},
        "blocks": [
            {
                "name": "red_1",
                "size_mm": [48.0, 48.0, 48.0],
                "pos_m": [0.34, 0.14],
                "yaw_deg": 10.0,
                "color": "#d83428",
                "roughness": 0.65,
                "mass": 0.08,
            },
            {
                "name": "gray_1",
                "size_mm": [48.0, 48.0, 48.0],
                "pos_m": [0.35, -0.10],
                "yaw_deg": -14.0,
                "color": "#747474",
                "roughness": 0.78,
                "mass": 0.08,
            },
            {
                "name": "red_2",
                "size_mm": [48.0, 48.0, 48.0],
                "pos_m": [0.40, 0.01],
                "yaw_deg": 24.0,
                "color": "#d83428",
                "roughness": 0.65,
                "mass": 0.08,
            },
            {
                "name": "gray_2",
                "size_mm": [48.0, 48.0, 48.0],
                "pos_m": [0.47, 0.11],
                "yaw_deg": 8.0,
                "color": "#747474",
                "roughness": 0.78,
                "mass": 0.08,
            },
            {
                "name": "red_3",
                "size_mm": [48.0, 48.0, 48.0],
                "pos_m": [0.49, -0.07],
                "yaw_deg": -22.0,
                "color": "#d83428",
                "roughness": 0.65,
                "mass": 0.08,
            },
        ],
        "noise": {"arm_noise_mm": 0.0, "arm_deadband_mm": 0.0, "chassis_slip": 0.0, "strict_suction_seal": True},
    },
    "real_20261129_ryg_sort": {
        "preset": "real_20261129_ryg_sort",
        "camera_pitch_deg": 29.5,
        "floor": {"color": "#e4ddd8", "texture": "matte_desk", "reflectance": 0.0, "specular": 0.10},
        "wall": {"color": "#b5aca8", "x_m": 0.88},
        "lighting": {"preset": "lab_overhead_right", **LIGHTING_PRESETS["lab_overhead_right"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 62.0], "nut_style": "metallic_hex"},
        "blocks": [
            {
                "name": "red_cube",
                "size_mm": [56.0, 56.0, 56.0],
                "pos_m": [0.395, 0.112],
                "yaw_deg": -10.0,
                "color": "#f04b58",
                "roughness": 0.45,
                "mass": 0.09,
            },
            {
                "name": "green_cube",
                "size_mm": [56.0, 56.0, 56.0],
                "pos_m": [0.485, 0.015],
                "yaw_deg": 26.0,
                "color": "#56ad8c",
                "roughness": 0.50,
                "mass": 0.09,
            },
            {
                "name": "yellow_cube",
                "size_mm": [56.0, 56.0, 56.0],
                "pos_m": [0.360, -0.032],
                "yaw_deg": -8.0,
                "color": "#f7e868",
                "roughness": 0.45,
                "mass": 0.09,
            },
        ],
        "noise": copy.deepcopy(REAL_CAR_NOISE),
    },
    "real_20261129_ryg_shadow_close": {
        "preset": "real_20261129_ryg_shadow_close",
        "camera_pitch_deg": 29.5,
        "floor": {"color": "#ebe5e1", "texture": "matte_desk", "reflectance": 0.0, "specular": 0.12},
        "wall": {"color": "#c2b8b3", "x_m": 0.62},
        "lighting": {"preset": "lab_shadow_close", **LIGHTING_PRESETS["lab_shadow_close"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0], "nut_style": "metallic_hex"},
        "blocks": [
            {
                "name": "red_cube",
                "size_mm": [56.0, 56.0, 56.0],
                "pos_m": [0.220, -0.002],
                "yaw_deg": -15.0,
                "color": "#f04b58",
                "roughness": 0.45,
                "mass": 0.09,
            },
            {
                "name": "green_cube",
                "size_mm": [56.0, 56.0, 56.0],
                "pos_m": [0.265, -0.105],
                "yaw_deg": 28.0,
                "color": "#56ad8c",
                "roughness": 0.50,
                "mass": 0.09,
            },
            {
                "name": "yellow_cube",
                "size_mm": [56.0, 56.0, 56.0],
                "pos_m": [0.156, -0.109],
                "yaw_deg": -15.0,
                "color": "#f7e868",
                "roughness": 0.45,
                "mass": 0.09,
            },
        ],
        "noise": copy.deepcopy(REAL_CAR_NOISE),
    },
    "real_20261129_mixed_heights_eccentric": {
        "preset": "real_20261129_mixed_heights_eccentric",
        "camera_pitch_deg": 29.5,
        "floor": {"color": "#e6e0dc", "texture": "matte_desk", "reflectance": 0.0, "specular": 0.12},
        "wall": {"color": "#b8afa9", "x_m": 0.88},
        "lighting": {"preset": "lab_overhead_right", **LIGHTING_PRESETS["lab_overhead_right"]},
        "car": {"x": -0.02, "y": -0.045, "yaw_deg": 11.5, "arm_xyz": [250.0, 0.0, 62.0], "nut_style": "metallic_hex"},
        "blocks": [
            {
                "name": "red_short_tile",
                "size_mm": [52.0, 44.0, 16.0],
                "pos_m": [0.355, 0.075],
                "yaw_deg": -14.0,
                "color": "#f04b58",
                "roughness": 0.45,
                "mass": 0.05,
            },
            {
                "name": "yellow_short_block",
                "size_mm": [48.0, 42.0, 19.0],
                "pos_m": [0.385, -0.085],
                "yaw_deg": 18.0,
                "color": "#f7e868",
                "roughness": 0.45,
                "mass": 0.05,
            },
            {
                "name": "green_tall_cube",
                "size_mm": [58.0, 58.0, 58.0],
                "pos_m": [0.475, 0.025],
                "yaw_deg": 24.0,
                "color": "#56ad8c",
                "roughness": 0.50,
                "mass": 0.09,
            },
            {
                "name": "blue_tall_cube",
                "size_mm": [56.0, 56.0, 56.0],
                "pos_m": [0.445, 0.145],
                "yaw_deg": -22.0,
                "color": "#3b78d8",
                "roughness": 0.48,
                "mass": 0.09,
            },
        ],
        "noise": copy.deepcopy(REAL_CAR_NOISE),
    },
    "bench_l1_arm_pick": {
        "task": "bench_l1_arm_pick",
        "preset": "bench_l1_arm_pick",
        "camera_pitch_deg": 24.0,
        "floor": {"color": "#e4e2df", "texture": "matte_desk", "reflectance": 0.0, "specular": 0.05},
        "wall": {"color": "#c8c4c0", "x_m": 1.15},
        "lighting": {"preset": "neutral", **LIGHTING_PRESETS["neutral"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0], "nut_style": "matte_cyl"},
        "blocks": [
            {
                "name": "red_block",
                "size_mm": [52.0, 52.0, 48.0],
                "pos_m": [0.185, 0.0],
                "yaw_deg": 6.0,
                "color": "#e23c42",
                "roughness": 0.55,
                "mass": 0.08,
            },
        ],
        "targets": [],
        "noise": copy.deepcopy(ZERO_NOISE),
        "eval_rules": copy.deepcopy(BENCHMARK_EVAL_RULES["bench_l1_arm_pick"]),
    },
    "bench_l2_approach_pick": {
        "task": "bench_l2_approach_pick",
        "preset": "bench_l2_approach_pick",
        "camera_pitch_deg": 24.0,
        "floor": {"color": "#e4e2df", "texture": "matte_desk", "reflectance": 0.0, "specular": 0.05},
        "wall": {"color": "#c8c4c0", "x_m": 1.15},
        "lighting": {"preset": "neutral", **LIGHTING_PRESETS["neutral"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0], "nut_style": "matte_cyl"},
        "blocks": [
            {
                "name": "red_block",
                "size_mm": [54.0, 54.0, 50.0],
                "pos_m": [0.39, 0.04],
                "yaw_deg": -10.0,
                "color": "#e23c42",
                "roughness": 0.55,
                "mass": 0.08,
            },
        ],
        "targets": [],
        "noise": copy.deepcopy(ZERO_NOISE),
        "eval_rules": copy.deepcopy(BENCHMARK_EVAL_RULES["bench_l2_approach_pick"]),
    },
    "bench_l3_color_place": {
        "task": "bench_l3_color_place",
        "preset": "bench_l3_color_place",
        "camera_pitch_deg": 24.0,
        "floor": {"color": "#e6e0dc", "texture": "matte_desk", "reflectance": 0.0, "specular": 0.10},
        "wall": {"color": "#b8afa9", "x_m": 1.10},
        "lighting": {"preset": "lab_overhead_right", **LIGHTING_PRESETS["lab_overhead_right"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0], "nut_style": "metallic_hex"},
        "blocks": [
            {
                "name": "red_block",
                "size_mm": [50.0, 50.0, 50.0],
                "pos_m": [0.36, 0.08],
                "yaw_deg": -8.0,
                "color": "#e23c42",
                "roughness": 0.50,
                "mass": 0.08,
            },
            {
                "name": "yellow_block",
                "size_mm": [50.0, 50.0, 50.0],
                "pos_m": [0.43, -0.02],
                "yaw_deg": 14.0,
                "color": "#ebd448",
                "roughness": 0.50,
                "mass": 0.08,
            },
            {
                "name": "blue_block",
                "size_mm": [50.0, 50.0, 50.0],
                "pos_m": [0.46, 0.14],
                "yaw_deg": -18.0,
                "color": "#3474d6",
                "roughness": 0.50,
                "mass": 0.08,
            },
        ],
        "targets": [
            {
                "name": "green_bowl",
                "kind": "bowl",
                "pos_m": [0.30, -0.18],
                "size_mm": [116.0, 116.0, 18.0],
                "wall_mm": 6.0,
                "yaw_deg": 0.0,
                "color": "#3ea868",
                "movable": True,
                "mass": 0.32,
            },
        ],
        "noise": copy.deepcopy(REAL_CAR_FULL_NOISE),
        "eval_rules": copy.deepcopy(BENCHMARK_EVAL_RULES["bench_l3_color_place"]),
    },
    "bench_l4_search_noisy": {
        "task": "bench_l4_search_noisy",
        "preset": "bench_l4_search_noisy",
        "camera_pitch_deg": 24.0,
        "floor": {"color": "#e6e0dc", "texture": "matte_desk", "reflectance": 0.0, "specular": 0.11},
        "wall": {"color": "#b8afa9", "x_m": 0.98},
        "lighting": {"preset": "lab_shadow_close", **LIGHTING_PRESETS["lab_shadow_close"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0], "nut_style": "metallic_hex"},
        "blocks": [
            {
                "name": "red_block",
                "size_mm": [48.0, 44.0, 28.0],
                "pos_m": [0.27, 0.30],
                "yaw_deg": 22.0,
                "color": "#e23c42",
                "roughness": 0.48,
                "mass": 0.06,
            },
            {
                "name": "yellow_distractor",
                "size_mm": [54.0, 54.0, 54.0],
                "pos_m": [0.42, -0.05],
                "yaw_deg": -12.0,
                "color": "#ebd448",
                "roughness": 0.50,
                "mass": 0.09,
            },
        ],
        "targets": [],
        "noise": copy.deepcopy(REAL_CAR_FULL_NOISE),
        "eval_rules": copy.deepcopy(BENCHMARK_EVAL_RULES["bench_l4_search_noisy"]),
    },
    "bench_l5_stack_blocks": {
        "task": "bench_l5_stack_blocks",
        "preset": "bench_l5_stack_blocks",
        "camera_pitch_deg": 24.0,
        "floor": {"color": "#e6e0dc", "texture": "matte_desk", "reflectance": 0.0, "specular": 0.11},
        "wall": {"color": "#b8afa9", "x_m": 1.10},
        "lighting": {"preset": "lab_shadow_close", **LIGHTING_PRESETS["lab_shadow_close"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0], "nut_style": "metallic_hex"},
        "blocks": [
            {
                "name": "red_block",
                "size_mm": [48.0, 48.0, 48.0],
                "pos_m": [0.36, 0.09],
                "yaw_deg": 8.0,
                "color": "#e23c42",
                "roughness": 0.50,
                "mass": 0.075,
            },
            {
                "name": "yellow_block",
                "size_mm": [56.0, 56.0, 54.0],
                "pos_m": [0.39, -0.09],
                "yaw_deg": -6.0,
                "color": "#ebd448",
                "roughness": 0.50,
                "mass": 0.10,
            },
        ],
        "targets": [],
        "noise": copy.deepcopy(REAL_CAR_FULL_NOISE),
        "eval_rules": copy.deepcopy(BENCHMARK_EVAL_RULES["bench_l5_stack_blocks"]),
    },
    "bench_l6_dual_sort": {
        "task": "bench_l6_dual_sort",
        "preset": "bench_l6_dual_sort",
        "camera_pitch_deg": 24.0,
        "floor": {"color": "#e6e0dc", "texture": "matte_desk", "reflectance": 0.0, "specular": 0.11},
        "wall": {"color": "#b8afa9", "x_m": 1.12},
        "lighting": {"preset": "lab_shadow_close", **LIGHTING_PRESETS["lab_shadow_close"]},
        "car": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0, "arm_xyz": [250.0, 0.0, 110.0], "nut_style": "metallic_hex"},
        "blocks": [
            {
                "name": "red_block",
                "size_mm": [50.0, 50.0, 50.0],
                "pos_m": [0.37, 0.075],
                "yaw_deg": -10.0,
                "color": "#e23c42",
                "roughness": 0.50,
                "mass": 0.08,
            },
            {
                "name": "yellow_block",
                "size_mm": [50.0, 50.0, 50.0],
                "pos_m": [0.40, -0.065],
                "yaw_deg": 14.0,
                "color": "#ebd448",
                "roughness": 0.50,
                "mass": 0.08,
            },
            {
                "name": "blue_block",
                "size_mm": [50.0, 50.0, 50.0],
                "pos_m": [0.47, 0.00],
                "yaw_deg": -18.0,
                "color": "#3474d6",
                "roughness": 0.50,
                "mass": 0.08,
            },
        ],
        "targets": [
            {
                "name": "green_bowl",
                "kind": "bowl",
                "pos_m": [0.30, -0.20],
                "size_mm": [116.0, 116.0, 18.0],
                "wall_mm": 6.0,
                "yaw_deg": 0.0,
                "color": "#3ea868",
                "movable": True,
                "mass": 0.32,
            },
            {
                "name": "blue_bowl",
                "kind": "bowl",
                "pos_m": [0.30, 0.20],
                "size_mm": [116.0, 116.0, 18.0],
                "wall_mm": 6.0,
                "yaw_deg": 0.0,
                "color": "#3474d6",
                "movable": True,
                "mass": 0.32,
            },
        ],
        "noise": copy.deepcopy(REAL_CAR_FULL_NOISE),
        "eval_rules": copy.deepcopy(BENCHMARK_EVAL_RULES["bench_l6_dual_sort"]),
    },
    "c55_twin_31deg": {
        "preset": "c55_twin_31deg",
        "task": "c55_twin_31deg",
        "camera_pitch_deg": C55_DEFAULT_PITCH_DEG,
        "camera_yaw_deg": 5.55,
        "camera_roll_deg": 0.15,
        "camera_offset_mm": list(C55_FIXED_CAM_OFFSET_MM),
        "camera_intrinsics": copy.deepcopy(C55_CAMERA_INTRINSICS),
        "floor": {"color": "#8e7b65", "texture": "wood", "reflectance": 0.05, "specular": 0.14},
        "wall": {"color": "#c2b8aa", "x_m": 1.68},
        "lighting": {"preset": "c55_warm_wood_night", **LIGHTING_PRESETS["c55_warm_wood_night"]},
        "car": {
            "x": 0.0,
            "y": 0.0,
            "yaw_deg": 0.0,
            "arm_xyz": [250.0, 0.0, 130.0],
            "nut_style": "metallic_hex",
            "end_effector_style": "c55_real_acrylic",
            "nut_to_cup_mm": 14.0,
            "nut_to_cup_default_mm": 14.0,
            "cup_lip_radius_mm": 10.0,
            "arm_scale": copy.deepcopy(C55_ARM_SCALE_TRIAL15),
        },
        "blocks": [],
        "targets": [],
        "firmware": copy.deepcopy(C55_FIRMWARE_CONFIG),
        "noise": {
            **copy.deepcopy(ZERO_NOISE),
            **copy.deepcopy(C55_ISP_PROFILES["c55_warm_wood_night"]),
            "arm_y_backlash_mm": 2.8,
            "arm_z_backlash_mm": 5.5,
            "arm_zero_drift_mm": 0.4,
            "strict_suction_seal": True,
            "suction_min_coverage": 0.92,
            "overpress_reject_mm": 25.0,
        },
        "eval_rules": copy.deepcopy(DEFAULT_EVAL_RULES),
    },
    "c55_twin_23deg": {
        "preset": "c55_twin_23deg",
        "task": "c55_twin_23deg",
        "camera_pitch_deg": 23.26,
        "camera_yaw_deg": 5.55,
        "camera_roll_deg": -0.08,
        "camera_offset_mm": list(C55_FIXED_CAM_OFFSET_MM),
        "camera_intrinsics": copy.deepcopy(C55_CAMERA_INTRINSICS),
        "floor": {"color": "#9f8c75", "texture": "wood", "reflectance": 0.06, "specular": 0.14},
        "wall": {"color": "#cfc6b9", "x_m": 2.80},
        "lighting": {"preset": "c55_bright_daylight_wood", **LIGHTING_PRESETS["c55_bright_daylight_wood"]},
        "car": {
            "x": 0.0,
            "y": 0.0,
            "yaw_deg": 0.0,
            "arm_xyz": [250.0, 0.0, 130.0],
            "nut_style": "metallic_hex",
            "end_effector_style": "c55_real_acrylic",
            "nut_to_cup_mm": 14.0,
            "nut_to_cup_default_mm": 14.0,
            "cup_lip_radius_mm": 10.0,
            "arm_scale": {
                **copy.deepcopy(C55_ARM_SCALE_TRIAL15),
                "arm_z_drift": 0.0164,
                "z_drift_ref": 34.0,
            },
        },
        "blocks": [],
        "targets": [],
        "firmware": copy.deepcopy(C55_FIRMWARE_CONFIG),
        "noise": {
            **copy.deepcopy(ZERO_NOISE),
            **copy.deepcopy(C55_ISP_PROFILES["c55_bright_daylight_wood"]),
            "arm_y_backlash_mm": 2.8,
            "arm_z_backlash_mm": 5.5,
            "arm_zero_drift_mm": 0.4,
            "strict_suction_seal": True,
            "suction_min_coverage": 0.92,
            "overpress_reject_mm": 25.0,
        },
        "eval_rules": copy.deepcopy(DEFAULT_EVAL_RULES),
    },
}

PRESETS["c55_twin"] = {
    **copy.deepcopy(PRESETS["c55_twin_31deg"]),
    "preset": "c55_twin",
    "task": "c55_twin",
}

BENCHMARK_TASKS = (
    "bench_l1_arm_pick",
    "bench_l2_approach_pick",
    "bench_l3_color_place",
    "bench_l4_search_noisy",
    "bench_l5_stack_blocks",
    "bench_l6_dual_sort",
)

TARGET_KINDS = ("mat", "bowl")


def _apply_benchmark_seed_perturbation(cfg, seed):
    """Apply deterministic bounded pose & real-car noise perturbation for L1-L6 benchmark presets."""
    preset = str(cfg.get("preset") or "")
    if preset not in BENCHMARK_TASKS or seed is None:
        return cfg
    rng = random.Random(int(seed))
    blocks = cfg.get("blocks") or []
    targets = cfg.get("targets") or []

    if preset == "bench_l1_arm_pick" and len(blocks) >= 1:
        blocks[0]["pos_m"] = [
            round(0.185 + rng.uniform(-0.015, 0.015), 4),
            round(rng.uniform(-0.012, 0.012), 4),
        ]
        blocks[0]["yaw_deg"] = round(rng.uniform(-15.0, 15.0), 2)

    elif preset == "bench_l2_approach_pick" and len(blocks) >= 1:
        dist = rng.uniform(0.34, 0.48)
        ang = math.radians(rng.uniform(-18.0, 18.0))
        blocks[0]["pos_m"] = [round(dist * math.cos(ang), 4), round(dist * math.sin(ang), 4)]
        blocks[0]["yaw_deg"] = round(rng.uniform(-25.0, 25.0), 2)

    elif preset == "bench_l3_color_place" and len(blocks) >= 3:
        blocks[0]["pos_m"] = [round(0.36 + rng.uniform(-0.025, 0.025), 4), round(0.08 + rng.uniform(-0.025, 0.025), 4)]
        blocks[1]["pos_m"] = [round(0.43 + rng.uniform(-0.025, 0.025), 4), round(-0.02 + rng.uniform(-0.02, 0.02), 4)]
        blocks[2]["pos_m"] = [round(0.46 + rng.uniform(-0.02, 0.025), 4), round(0.15 + rng.uniform(-0.02, 0.02), 4)]
        for b in blocks[:3]:
            b["yaw_deg"] = round(rng.uniform(-22.0, 22.0), 2)
        if targets:
            targets[0]["pos_m"] = [round(0.30 + rng.uniform(-0.02, 0.02), 4), round(-0.185 + rng.uniform(-0.02, 0.015), 4)]

    elif preset == "bench_l4_search_noisy" and len(blocks) >= 2:
        side = 1.0 if rng.random() < 0.5 else -1.0
        dist = rng.uniform(0.37, 0.45)
        ang = math.radians(side * rng.uniform(38.0, 50.0))
        blocks[0]["pos_m"] = [round(dist * math.cos(ang), 4), round(dist * math.sin(ang), 4)]
        blocks[0]["yaw_deg"] = round(rng.uniform(-25.0, 25.0), 2)
        blocks[1]["pos_m"] = [
            round(0.41 + rng.uniform(-0.03, 0.03), 4),
            round(-side * rng.uniform(0.03, 0.08), 4),
        ]
        blocks[1]["yaw_deg"] = round(rng.uniform(-25.0, 25.0), 2)

    elif preset == "bench_l5_stack_blocks" and len(blocks) >= 2:
        blocks[0]["pos_m"] = [round(0.36 + rng.uniform(-0.025, 0.025), 4), round(0.095 + rng.uniform(-0.02, 0.02), 4)]
        blocks[1]["pos_m"] = [round(0.39 + rng.uniform(-0.025, 0.025), 4), round(-0.095 + rng.uniform(-0.02, 0.02), 4)]
        for b in blocks[:2]:
            b["yaw_deg"] = round(rng.uniform(-20.0, 20.0), 2)

    elif preset == "bench_l6_dual_sort" and len(blocks) >= 3:
        blocks[0]["pos_m"] = [round(0.37 + rng.uniform(-0.018, 0.018), 4), round(0.075 + rng.uniform(-0.015, 0.015), 4)]
        blocks[1]["pos_m"] = [round(0.40 + rng.uniform(-0.018, 0.018), 4), round(-0.065 + rng.uniform(-0.015, 0.015), 4)]
        blocks[2]["pos_m"] = [round(0.47 + rng.uniform(-0.018, 0.018), 4), round(0.00 + rng.uniform(-0.018, 0.018), 4)]
        for b in blocks[:3]:
            b["yaw_deg"] = round(rng.uniform(-22.0, 22.0), 2)
        if len(targets) >= 2:
            targets[0]["pos_m"] = [round(0.30 + rng.uniform(-0.015, 0.015), 4), round(-0.20 + rng.uniform(-0.015, 0.015), 4)]
            targets[1]["pos_m"] = [round(0.30 + rng.uniform(-0.015, 0.015), 4), round(0.20 + rng.uniform(-0.015, 0.015), 4)]

    # Seeded real-car full noise parameters for L3-L6
    if preset in ("bench_l3_color_place", "bench_l4_search_noisy", "bench_l5_stack_blocks", "bench_l6_dual_sort"):
        nz = cfg.setdefault("noise", copy.deepcopy(REAL_CAR_FULL_NOISE))
        nz["chassis_turn_asym"] = round(rng.uniform(1.50, 1.90), 3)
        nz["chassis_deadband_s"] = round(rng.uniform(0.06, 0.08), 3)
        nz["chassis_yaw_drift"] = round(rng.choice((-1.0, 1.0)) * rng.uniform(0.11, 0.19), 3)
        nz["arm_z_drift_deg"] = round(rng.uniform(24.0, 30.0), 2)
        nz["cam_jitter_px"] = 0.0

    cfg["seed"] = int(seed)
    return cfg


def get_preset(name="yellow_green_cubes", seed=None):
    key = str(name or "yellow_green_cubes").strip()
    if key not in PRESETS:
        raise ValueError(f"unknown preset '{key}'; expected one of {list(PRESETS.keys())}")
    cfg = copy.deepcopy(PRESETS[key])
    if seed is not None:
        _apply_benchmark_seed_perturbation(cfg, seed)
    return normalize_scene_config(cfg, base=DEFAULT_SCENE_CONFIG)


def _normalize_friction_str(raw):
    """Normalize MuJoCo 3-float friction string/sequence (`sliding torsional rolling`) or return None."""
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = raw.strip().split()
    elif isinstance(raw, (list, tuple)):
        parts = list(raw)
    else:
        return None
    if len(parts) < 3:
        return None
    try:
        f0 = round(_clamp(float(parts[0]), 0.01, 2.5), 4)
        f1 = round(_clamp(float(parts[1]), 0.0001, 0.5), 5)
        f2 = round(_clamp(float(parts[2]), 0.00001, 0.1), 5)
        return f"{f0} {f1} {f2}"
    except Exception:
        return None


def _clamp(v, lo, hi):
    return max(lo, min(hi, float(v)))


def normalize_scene_config(cfg=None, base=None):
    """Merge and validate a partial or full declarative scene & benchmark configuration dict."""
    out = copy.deepcopy(base if base is not None else DEFAULT_SCENE_CONFIG)
    if not cfg:
        out.setdefault("task", out.get("preset", "custom"))
        out.setdefault("seed", 2026)
        out.setdefault("tag", "")
        out.setdefault("eval_rules", copy.deepcopy(DEFAULT_EVAL_RULES))
        return out

    req_preset = cfg.get("preset") or cfg.get("task")
    if req_preset in PRESETS and base is None:
        out = get_preset(req_preset, seed=cfg.get("seed"))
    if "preset" in cfg or "task" in cfg:
        name_val = str(cfg.get("task") or cfg.get("preset") or out.get("preset") or "custom").strip() or "custom"
        out["preset"] = str(cfg.get("preset") or name_val).strip() or name_val
        out["task"] = str(cfg.get("task") or out["preset"]).strip() or out["preset"]
    else:
        out.setdefault("task", out.get("preset", "custom"))
    if "seed" in cfg and cfg["seed"] is not None:
        out["seed"] = int(cfg["seed"])
    else:
        out.setdefault("seed", 2026)
    if "tag" in cfg and cfg["tag"] is not None:
        out["tag"] = str(cfg["tag"]).strip()[:64]
    else:
        out.setdefault("tag", "")
    if "camera_pitch_deg" in cfg:
        out["camera_pitch_deg"] = round(_clamp(cfg["camera_pitch_deg"], 10.0, 55.0), 2)
    if "camera_yaw_deg" in cfg:
        out["camera_yaw_deg"] = round(_clamp(cfg["camera_yaw_deg"], -25.0, 25.0), 3)
    if "camera_roll_deg" in cfg:
        out["camera_roll_deg"] = round(_clamp(cfg["camera_roll_deg"], -15.0, 15.0), 3)
    if isinstance(cfg.get("camera_offset_mm"), (list, tuple)) and len(cfg["camera_offset_mm"]) == 3:
        out["camera_offset_mm"] = [
            round(_clamp(cfg["camera_offset_mm"][0], -120.0, 120.0), 3),
            round(_clamp(cfg["camera_offset_mm"][1], -80.0, 80.0), 3),
            round(_clamp(cfg["camera_offset_mm"][2], -120.0, 120.0), 3),
        ]
    if "camera_intrinsics" in cfg:
        ci = cfg.get("camera_intrinsics")
        if isinstance(ci, dict):
            prev_ci = copy.deepcopy(out.get("camera_intrinsics")) if isinstance(out.get("camera_intrinsics"), dict) else {}
            wh = ci.get("image_wh", prev_ci.get("image_wh", [640, 480]))
            prev_ci["image_wh"] = [int(wh[0]), int(wh[1])] if isinstance(wh, (list, tuple)) and len(wh) >= 2 else [640, 480]
            if "fx" in ci:
                prev_ci["fx"] = round(_clamp(ci["fx"], 100.0, 2500.0), 6)
            if "fy" in ci:
                prev_ci["fy"] = round(_clamp(ci["fy"], 100.0, 2500.0), 6)
            if "cx" in ci:
                prev_ci["cx"] = round(_clamp(ci["cx"], 0.0, 2500.0), 6)
            if "cy" in ci:
                prev_ci["cy"] = round(_clamp(ci["cy"], 0.0, 2500.0), 6)
            if isinstance(ci.get("dist_coeffs"), (list, tuple)) and len(ci["dist_coeffs"]) >= 4:
                prev_ci["dist_coeffs"] = [round(_clamp(v, -2.0, 2.0), 6) for v in ci["dist_coeffs"][:5]]
            if "apply_lens_distortion" in ci:
                prev_ci["apply_lens_distortion"] = bool(ci["apply_lens_distortion"])
            prev_ci.setdefault("apply_lens_distortion", True)
            out["camera_intrinsics"] = prev_ci
        elif ci is None:
            out.pop("camera_intrinsics", None)

    if isinstance(cfg.get("floor"), dict):
        fl = cfg["floor"]
        if "color" in fl:
            out["floor"]["color"] = normalize_hex(fl["color"], out["floor"]["color"])
        if fl.get("texture") in FLOOR_TEXTURES:
            out["floor"]["texture"] = fl["texture"]
        if "reflectance" in fl:
            out["floor"]["reflectance"] = round(_clamp(fl["reflectance"], 0.0, 0.4), 3)
        if "specular" in fl:
            out["floor"]["specular"] = round(_clamp(fl["specular"], 0.0, 0.5), 3)
        if "friction" in fl:
            f_str = _normalize_friction_str(fl["friction"])
            if f_str is not None:
                out["floor"]["friction"] = f_str
            elif fl["friction"] is None:
                out["floor"].pop("friction", None)

    if isinstance(cfg.get("wall"), dict):
        wl = cfg["wall"]
        out.setdefault("wall", copy.deepcopy(DEFAULT_SCENE_CONFIG["wall"]))
        if "color" in wl:
            out["wall"]["color"] = normalize_hex(wl["color"], out["wall"]["color"])
        if "x_m" in wl:
            out["wall"]["x_m"] = round(_clamp(wl["x_m"], 0.55, 4.50), 3)
    elif "wall" not in out:
        out["wall"] = copy.deepcopy(DEFAULT_SCENE_CONFIG["wall"])

    if isinstance(cfg.get("lighting"), dict):
        lt = dict(cfg["lighting"])
        lp_name = lt.get("preset")
        if lp_name in LIGHTING_PRESETS and lp_name != out["lighting"].get("preset"):
            out["lighting"] = {"preset": lp_name, **copy.deepcopy(LIGHTING_PRESETS[lp_name])}
        elif lp_name in LIGHTING_PRESETS:
            out["lighting"]["preset"] = lp_name
        elif lp_name is not None:
            out["lighting"]["preset"] = str(lp_name)
        if "azimuth_deg" in lt:
            out["lighting"]["azimuth_deg"] = round(_clamp(lt["azimuth_deg"], -180.0, 180.0), 1)
        if "elevation_deg" in lt:
            out["lighting"]["elevation_deg"] = round(_clamp(lt["elevation_deg"], 10.0, 88.0), 1)
        if "intensity" in lt:
            out["lighting"]["intensity"] = round(_clamp(lt["intensity"], 0.1, 2.0), 3)
        if "ambient" in lt:
            out["lighting"]["ambient"] = round(_clamp(lt["ambient"], 0.02, 0.8), 3)
        if isinstance(lt.get("tint_rgb"), (list, tuple)) and len(lt["tint_rgb"]) == 3:
            out["lighting"]["tint_rgb"] = [round(_clamp(v, 0.1, 1.8), 3) for v in lt["tint_rgb"]]
        if "cast_shadow" in lt:
            out["lighting"]["cast_shadow"] = bool(lt["cast_shadow"])
        if "shadow_size" in lt:
            ss = int(lt["shadow_size"])
            out["lighting"]["shadow_size"] = ss if ss in (1024, 2048, 4096) else 4096
        if "key_diffuse_scale" in lt:
            out["lighting"]["key_diffuse_scale"] = round(_clamp(lt["key_diffuse_scale"], 0.05, 1.5), 3)
        if "fill_intensity" in lt:
            out["lighting"]["fill_intensity"] = round(_clamp(lt["fill_intensity"], 0.0, 1.0), 3)
        if "side_fill_intensity" in lt:
            out["lighting"]["side_fill_intensity"] = round(_clamp(lt["side_fill_intensity"], 0.0, 1.0), 3)
        if "soft_shadow" in lt:
            out["lighting"]["soft_shadow"] = bool(lt["soft_shadow"])
        if "ambient_direct" in lt:
            if lt["ambient_direct"] is None:
                out["lighting"].pop("ambient_direct", None)
            else:
                out["lighting"]["ambient_direct"] = round(_clamp(lt["ambient_direct"], 0.02, 0.90), 3)
        if isinstance(lt.get("light_target_xyz"), (list, tuple)) and len(lt["light_target_xyz"]) == 3:
            out["lighting"]["light_target_xyz"] = [round(_clamp(v, -2.0, 2.0), 4) for v in lt["light_target_xyz"]]
        if "light_dist" in lt and lt["light_dist"] is not None:
            out["lighting"]["light_dist"] = round(_clamp(lt["light_dist"], 0.4, 4.0), 3)
        if "shadow_clip" in lt and lt["shadow_clip"] is not None:
            out["lighting"]["shadow_clip"] = round(_clamp(lt["shadow_clip"], 0.15, 2.0), 3)

    if isinstance(cfg.get("car"), dict):
        car = cfg["car"]
        if "x" in car:
            out["car"]["x"] = round(_clamp(car["x"], -2.5, 2.5), 4)
        if "y" in car:
            out["car"]["y"] = round(_clamp(car["y"], -2.5, 2.5), 4)
        if "yaw_deg" in car:
            out["car"]["yaw_deg"] = round(float(car["yaw_deg"]), 2)
        if "arm_scale" in car:
            asc = car.get("arm_scale")
            if isinstance(asc, dict):
                prev_asc = copy.deepcopy(out["car"].get("arm_scale")) if isinstance(out["car"].get("arm_scale"), dict) else {}
                for k_f, lo, hi, nd in (
                    ("sx_mm_per_unit", 0.20, 2.50, 5),
                    ("sy_ratio", 0.30, 3.00, 5),
                    ("sz_ratio", 0.30, 3.00, 5),
                    ("x_ref", 100.0, 350.0, 3),
                    ("x_base_m", 0.05, 0.35, 5),
                    ("y_offset_m", -0.10, 0.10, 5),
                    ("z_table_cmd", -80.0, 40.0, 3),
                    ("z_phys_table_cmd", -80.0, 40.0, 3),
                    ("arm_z_drift", -0.5, 0.5, 5),
                    ("z_drift_ref", -40.0, 120.0, 3),
                    ("x_min_cmd", 50.0, 250.0, 2),
                    ("x_max_cmd", 250.0, 420.0, 2),
                    ("y_min_cmd", -120.0, 0.0, 2),
                    ("y_max_cmd", 0.0, 120.0, 2),
                    ("z_min_cmd", -60.0, 20.0, 2),
                    ("z_max_cmd", 80.0, 200.0, 2),
                ):
                    if k_f in asc and asc[k_f] is not None:
                        prev_asc[k_f] = round(_clamp(asc[k_f], lo, hi), nd)
                out["car"]["arm_scale"] = prev_asc
            elif asc is None:
                out["car"].pop("arm_scale", None)
        if "nut_to_cup_mm" in car and car["nut_to_cup_mm"] is not None:
            gap = round(_clamp(car["nut_to_cup_mm"], 8.0, 35.0), 3)
            out["car"]["nut_to_cup_mm"] = gap
            # Full exports carry the original preset value. A dimension-only
            # patch is explicit even if it happens to equal that default.
            if car.get("nut_to_cup_default_mm") == gap:
                out["car"]["nut_to_cup_default_mm"] = gap
            else:
                out["car"].pop("nut_to_cup_default_mm", None)
        if "cup_lip_radius_mm" in car and car["cup_lip_radius_mm"] is not None:
            out["car"]["cup_lip_radius_mm"] = round(_clamp(car["cup_lip_radius_mm"], 5.0, 20.0), 3)
        if "arm_slew_speed_mps" in car:
            if car["arm_slew_speed_mps"] is not None:
                out["car"]["arm_slew_speed_mps"] = round(_clamp(car["arm_slew_speed_mps"], 0.05, 1.0), 4)
            else:
                out["car"].pop("arm_slew_speed_mps", None)
        if isinstance(car.get("arm_xyz"), (list, tuple)) and len(car["arm_xyz"]) == 3:
            ax, ay, az = (float(v) for v in car["arm_xyz"])
            asc_cur = out["car"].get("arm_scale") if isinstance(out["car"].get("arm_scale"), dict) else None
            x_lo = float(asc_cur.get("x_min_cmd", 100.0)) if asc_cur else 100.0
            x_hi = float(asc_cur.get("x_max_cmd", 300.0)) if asc_cur else 300.0
            y_lo = float(asc_cur.get("y_min_cmd", -40.0)) if asc_cur else -40.0
            y_hi = float(asc_cur.get("y_max_cmd", 40.0)) if asc_cur else 40.0
            z_lo = float(asc_cur.get("z_min_cmd", 0.0)) if asc_cur else 0.0
            z_hi = float(asc_cur.get("z_max_cmd", 140.0)) if asc_cur else 140.0
            out["car"]["arm_xyz"] = [
                round(_clamp(ax, x_lo, x_hi), 2),
                round(_clamp(ay, y_lo, y_hi), 2),
                round(_clamp(az, z_lo, z_hi), 2),
            ]
        if car.get("nut_style") in NUT_STYLES:
            out["car"]["nut_style"] = car["nut_style"]
        if car.get("end_effector_style") in END_EFFECTOR_STYLES:
            out["car"]["end_effector_style"] = car["end_effector_style"]
        # Optional measured-geometry visual hypothesis. Never enable implicitly.
        if isinstance(car.get("c55_cad_arm_visual"), bool):
            out["car"]["c55_cad_arm_visual"] = car["c55_cad_arm_visual"]
        if isinstance(car.get("c55_measured_wrist_visual"), bool):
            out["car"]["c55_measured_wrist_visual"] = car["c55_measured_wrist_visual"]
        if isinstance(car.get("c55_reference_cup_visual"), bool):
            was_enabled = out["car"].get("c55_reference_cup_visual") is True
            out["car"]["c55_reference_cup_visual"] = car["c55_reference_cup_visual"]
            # Only the opt-in transition supplies the user's nominal 17 mm;
            # explicit nested dimensions and already-configured values win.
            if (car["c55_reference_cup_visual"] and not was_enabled
                    and out["car"].get("end_effector_style") == "c55_real_acrylic"
                    and car.get("nut_to_cup_mm") is None
                    and out["car"].get("nut_to_cup_mm") == out["car"].get("nut_to_cup_default_mm")):
                out["car"].pop("nut_to_cup_default_mm", None)
                out["car"]["nut_to_cup_mm"] = 17.0
        if "cup_friction" in car:
            cf_str = _normalize_friction_str(car["cup_friction"])
            if cf_str is not None:
                out["car"]["cup_friction"] = cf_str
            elif car["cup_friction"] is None:
                out["car"].pop("cup_friction", None)
    out["car"].setdefault("nut_style", "matte_cyl")
    out["car"].setdefault("end_effector_style", "legacy")

    if isinstance(cfg.get("blocks"), list):
        used = set()
        norm_blocks = []
        explicit_pos_flags = []
        for idx, b in enumerate(cfg["blocks"]):
            if not isinstance(b, dict):
                continue
            raw_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(b.get("name") or f"block_{idx}")).strip("_") or f"block_{idx}"
            name = raw_name
            suffix = 1
            while name in used:
                suffix += 1
                name = f"{raw_name}_{suffix}"
            used.add(name)
            sz = b.get("size_mm") or [50.0, 50.0, 50.0]
            has_pos = isinstance(b.get("pos_m"), (list, tuple)) and len(b["pos_m"]) >= 2
            pos = b["pos_m"] if has_pos else [0.38, 0.0]
            z_raw = b.get("z_m")
            z_m = round(_clamp(0.0 if z_raw is None else z_raw, 0.0, 0.60), 4)
            stack_on = str(b.get("stack_on") or "").strip()
            b_entry = {
                "name": name,
                "size_mm": [round(_clamp(v, 12.0, 220.0), 2) for v in sz[:3]],
                "pos_m": [round(_clamp(pos[0], -2.2, 2.2), 4), round(_clamp(pos[1], -2.2, 2.2), 4)] if has_pos else None,
                "z_m": z_m,
                "stack_on": stack_on,
                "yaw_deg": round(float(b.get("yaw_deg", 0.0)), 2),
                "color": normalize_hex(b.get("color", "#e8d048"), "#e8d048"),
                "roughness": round(_clamp(b.get("roughness", 0.65), 0.05, 1.0), 2),
                "mass": round(_clamp(b.get("mass", 0.08), 0.01, 2.0), 3),
            }
            if b.get("finish") is not None:
                fin = str(b.get("finish") or "matte").strip().lower()
                b_entry["finish"] = fin if fin in BLOCK_FINISHES else "matte"
            for k_opt, lo, hi in (("specular", 0.0, 1.0), ("shininess", 0.02, 1.0), ("reflectance", 0.0, 0.5)):
                if b.get(k_opt) is not None:
                    b_entry[k_opt] = round(_clamp(b[k_opt], lo, hi), 3)
            if b.get("friction") is not None:
                bf_str = _normalize_friction_str(b["friction"])
                if bf_str is not None:
                    b_entry["friction"] = bf_str
            norm_blocks.append(b_entry)
            explicit_pos_flags.append(has_pos)
        if any(not flag for flag in explicit_pos_flags):
            resolved = resolve_block_poses(norm_blocks)
            for nb, rb in zip(norm_blocks, resolved):
                nb["pos_m"] = [round(_clamp(rb["pos_m"][0], -2.2, 2.2), 4), round(_clamp(rb["pos_m"][1], -2.2, 2.2), 4)]
        out["blocks"] = norm_blocks

    if isinstance(cfg.get("targets"), list):
        used_t = set()
        norm_targets = []
        for idx, t in enumerate(cfg["targets"]):
            if not isinstance(t, dict):
                continue
            raw_name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(t.get("name") or f"target_{idx}")).strip("_") or f"target_{idx}"
            tname = raw_name
            suf = 1
            while tname in used_t:
                suf += 1
                tname = f"{raw_name}_{suf}"
            used_t.add(tname)
            kind = str(t.get("kind") or "mat").strip().lower()
            if kind not in TARGET_KINDS:
                kind = "mat"
            pos = t.get("pos_m") if isinstance(t.get("pos_m"), (list, tuple)) and len(t["pos_m"]) >= 2 else [0.32, -0.16]
            sz = t.get("size_mm") if isinstance(t.get("size_mm"), (list, tuple)) and len(t["size_mm"]) >= 2 else [120.0, 120.0, 18.0]
            h_default = 2.0 if kind == "mat" else 18.0
            h_val = float(sz[2]) if len(sz) >= 3 else h_default
            norm_targets.append({
                "name": tname,
                "kind": kind,
                "pos_m": [round(_clamp(pos[0], -2.0, 2.0), 4), round(_clamp(pos[1], -2.0, 2.0), 4)],
                "size_mm": [
                    round(_clamp(sz[0], 40.0, 400.0), 2),
                    round(_clamp(sz[1], 40.0, 400.0), 2),
                    round(_clamp(h_val, 1.0, 60.0), 2),
                ],
                "wall_mm": round(_clamp(t.get("wall_mm", 6.0), 3.0, 20.0), 2),
                "yaw_deg": round(float(t.get("yaw_deg", 0.0)), 2),
                "color": normalize_hex(t.get("color", "#3ea868"), "#3ea868"),
                "movable": bool(t.get("movable", kind == "bowl")),
                "mass": round(_clamp(t.get("mass", 0.32), 0.05, 5.0), 3),
            })
        out["targets"] = norm_targets
    elif "targets" not in out:
        out["targets"] = []

    if isinstance(cfg.get("noise"), dict):
        nz = cfg["noise"]
        if "arm_noise_mm" in nz:
            out["noise"]["arm_noise_mm"] = round(_clamp(nz["arm_noise_mm"], 0.0, 15.0), 2)
        if "arm_xy_jitter_mm" in nz:
            out["noise"]["arm_xy_jitter_mm"] = round(_clamp(nz["arm_xy_jitter_mm"], 0.0, 15.0), 2)
        if "arm_z_jitter_mm" in nz:
            out["noise"]["arm_z_jitter_mm"] = round(_clamp(nz["arm_z_jitter_mm"], 0.0, 15.0), 2)
        if "arm_deadband_mm" in nz:
            out["noise"]["arm_deadband_mm"] = round(_clamp(nz["arm_deadband_mm"], 0.0, 8.0), 2)
        if "arm_z_backlash_mm" in nz:
            out["noise"]["arm_z_backlash_mm"] = round(_clamp(nz["arm_z_backlash_mm"], 0.0, 10.0), 2)
        if "arm_z_drift_deg" in nz:
            out["noise"]["arm_z_drift_deg"] = round(_clamp(nz["arm_z_drift_deg"], -45.0, 45.0), 2)
        if "chassis_slip" in nz:
            out["noise"]["chassis_slip"] = round(_clamp(nz["chassis_slip"], 0.0, 0.6), 3)
        if "chassis_deadband_s" in nz:
            out["noise"]["chassis_deadband_s"] = round(_clamp(nz["chassis_deadband_s"], 0.0, 0.30), 3)
        if "chassis_yaw_drift" in nz:
            out["noise"]["chassis_yaw_drift"] = round(_clamp(nz["chassis_yaw_drift"], -1.0, 1.0), 3)
        if "chassis_turn_asym" in nz:
            out["noise"]["chassis_turn_asym"] = round(_clamp(nz["chassis_turn_asym"], 1.0, 3.5), 3)
        if "cam_jitter_px" in nz:
            out["noise"]["cam_jitter_px"] = round(_clamp(nz["cam_jitter_px"], 0.0, 6.0), 2)
        if "cam_color_shift" in nz:
            out["noise"]["cam_color_shift"] = round(_clamp(nz["cam_color_shift"], 0.0, 0.30), 3)
        if "cam_sensor_noise" in nz:
            out["noise"]["cam_sensor_noise"] = round(_clamp(nz["cam_sensor_noise"], 0.0, 12.0), 2)
        if "strict_suction_seal" in nz:
            out["noise"]["strict_suction_seal"] = bool(nz["strict_suction_seal"])
        if "suction_min_coverage" in nz:
            out["noise"]["suction_min_coverage"] = round(_clamp(nz["suction_min_coverage"], 0.35, 1.0), 3)
        if "overpress_reject_mm" in nz:
            out["noise"]["overpress_reject_mm"] = round(_clamp(nz["overpress_reject_mm"], 0.0, 50.0), 2)
        if "arm_y_backlash_mm" in nz:
            out["noise"]["arm_y_backlash_mm"] = round(_clamp(nz["arm_y_backlash_mm"], 0.0, 15.0), 2)
        if "arm_zero_drift_mm" in nz:
            out["noise"]["arm_zero_drift_mm"] = round(_clamp(nz["arm_zero_drift_mm"], 0.0, 10.0), 3)
        if "arm_polar_warp_mm" in nz:
            out["noise"]["arm_polar_warp_mm"] = round(_clamp(nz["arm_polar_warp_mm"], 0.0, 20.0), 3)
        if "arm_gravity_sag_mm" in nz:
            out["noise"]["arm_gravity_sag_mm"] = round(_clamp(nz["arm_gravity_sag_mm"], 0.0, 15.0), 3)
        if "arm_low_z_forward_mm" in nz:
            out["noise"]["arm_low_z_forward_mm"] = round(_clamp(nz["arm_low_z_forward_mm"], 0.0, 20.0), 3)
        if "arm_low_z_compress_mm" in nz:
            out["noise"]["arm_low_z_compress_mm"] = round(_clamp(nz["arm_low_z_compress_mm"], 0.0, 15.0), 3)
        if "usb_cam_brightness_bias" in nz:
            out["noise"]["usb_cam_brightness_bias"] = round(_clamp(nz["usb_cam_brightness_bias"], -64.0, 64.0), 2)
        if "usb_cam_gamma" in nz:
            out["noise"]["usb_cam_gamma"] = round(_clamp(nz["usb_cam_gamma"], 0.4, 2.5), 3)
        if "usb_cam_contrast" in nz:
            out["noise"]["usb_cam_contrast"] = round(_clamp(nz["usb_cam_contrast"], 0.5, 2.5), 3)
        if "usb_cam_s_curve" in nz:
            out["noise"]["usb_cam_s_curve"] = round(_clamp(nz["usb_cam_s_curve"], -1.0, 1.5), 3)
        if "usb_cam_saturation" in nz:
            out["noise"]["usb_cam_saturation"] = round(_clamp(nz["usb_cam_saturation"], 0.2, 2.2), 3)
        if "usb_cam_lens_blur_sigma" in nz:
            out["noise"]["usb_cam_lens_blur_sigma"] = round(_clamp(nz["usb_cam_lens_blur_sigma"], 0.0, 2.5), 3)
        if "usb_cam_near_defocus_sigma" in nz:
            out["noise"]["usb_cam_near_defocus_sigma"] = round(_clamp(nz["usb_cam_near_defocus_sigma"], 0.0, 4.0), 3)
        if "usb_cam_sensor_noise_std" in nz:
            out["noise"]["usb_cam_sensor_noise_std"] = round(_clamp(nz["usb_cam_sensor_noise_std"], 0.0, 15.0), 3)
        if "usb_cam_chroma_noise_std" in nz:
            out["noise"]["usb_cam_chroma_noise_std"] = round(_clamp(nz["usb_cam_chroma_noise_std"], 0.0, 10.0), 3)
        if "usb_cam_dynamic_ae_strength" in nz:
            out["noise"]["usb_cam_dynamic_ae_strength"] = round(_clamp(nz["usb_cam_dynamic_ae_strength"], 0.0, 1.0), 3)
        if "usb_cam_dynamic_awb_strength" in nz:
            out["noise"]["usb_cam_dynamic_awb_strength"] = round(_clamp(nz["usb_cam_dynamic_awb_strength"], 0.0, 1.0), 3)
        if "usb_cam_jpeg_quality" in nz:
            q_raw = int(nz["usb_cam_jpeg_quality"] or 0)
            out["noise"]["usb_cam_jpeg_quality"] = 0 if q_raw <= 0 else int(_clamp(q_raw, 40, 100))
        if "usb_cam_wb_gains" in nz:
            wbg = nz["usb_cam_wb_gains"]
            if wbg is None:
                out["noise"].pop("usb_cam_wb_gains", None)
            elif isinstance(wbg, (list, tuple)) and len(wbg) == 3:
                out["noise"]["usb_cam_wb_gains"] = [round(_clamp(v, 0.5, 1.8), 3) for v in wbg]
        if "usb_cam_ccm" in nz:
            ccm_in = nz["usb_cam_ccm"]
            if ccm_in is None:
                out["noise"].pop("usb_cam_ccm", None)
            elif isinstance(ccm_in, (list, tuple)):
                if len(ccm_in) == 3 and all(isinstance(r, (list, tuple)) and len(r) == 3 for r in ccm_in):
                    out["noise"]["usb_cam_ccm"] = [
                        [round(_clamp(v, -2.0, 2.5), 4) for v in row] for row in ccm_in
                    ]
                elif len(ccm_in) == 9:
                    out["noise"]["usb_cam_ccm"] = [
                        [round(_clamp(ccm_in[r * 3 + c], -2.0, 2.5), 4) for c in range(3)] for r in range(3)
                    ]
        if "usb_cam_black_lift_rgb" in nz:
            bl_in = nz["usb_cam_black_lift_rgb"]
            if bl_in is None:
                out["noise"].pop("usb_cam_black_lift_rgb", None)
            elif isinstance(bl_in, (list, tuple)) and len(bl_in) == 3:
                out["noise"]["usb_cam_black_lift_rgb"] = [round(_clamp(v, -64.0, 80.0), 2) for v in bl_in]
    for k, v in ZERO_NOISE.items():
        out["noise"].setdefault(k, v)

    if isinstance(cfg.get("firmware"), dict):
        fw_in = cfg["firmware"]
        fw_out = copy.deepcopy(out.get("firmware")) if isinstance(out.get("firmware"), dict) else copy.deepcopy(DEFAULT_FIRMWARE_CONFIG)
        if "enabled" in fw_in:
            fw_out["enabled"] = bool(fw_in["enabled"])
        for k_opt, lo, hi in (
            ("z_floor_stop_cmd", -60.0, 40.0),
            ("max_radial_xy_hard", 150.0, 450.0),
            ("low_z_radial_xy_hard", 150.0, 450.0),
            ("near_deadzone_x", 100.0, 300.0),
        ):
            if k_opt in fw_in:
                fw_out[k_opt] = None if fw_in[k_opt] is None else round(_clamp(fw_in[k_opt], lo, hi), 2)
        for k_num, lo, hi, nd in (
            ("low_z_radial_z_thresh", -30.0, 80.0, 2),
            ("near_deadzone_z", -30.0, 80.0, 2),
            ("near_deadzone_dx_mm", -25.0, 25.0, 2),
            ("near_deadzone_dz_mm", -25.0, 25.0, 2),
            ("near_deadzone_seal_penalty", 0.0, 1.0, 3),
        ):
            if k_num in fw_in and fw_in[k_num] is not None:
                fw_out[k_num] = round(_clamp(fw_in[k_num], lo, hi), nd)
        if "near_deadzone_x_by_z" in fw_in:
            raw_curve = fw_in["near_deadzone_x_by_z"]
            if raw_curve is None or (isinstance(raw_curve, (list, tuple)) and len(raw_curve) == 0):
                fw_out["near_deadzone_x_by_z"] = None
            elif isinstance(raw_curve, (list, tuple)):
                pts = []
                for pair in raw_curve:
                    if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                        pts.append([
                            round(_clamp(pair[0], -60.0, 80.0), 2),
                            round(_clamp(pair[1], 100.0, 300.0), 2),
                        ])
                if pts:
                    pts.sort(key=lambda p: p[0])
                    fw_out["near_deadzone_x_by_z"] = pts
                else:
                    fw_out["near_deadzone_x_by_z"] = None
        if "post_pump_drop_first_move" in fw_in:
            fw_out["post_pump_drop_first_move"] = bool(fw_in["post_pump_drop_first_move"])
        for k_def, v_def in DEFAULT_FIRMWARE_CONFIG.items():
            fw_out.setdefault(k_def, copy.deepcopy(v_def))
        out["firmware"] = fw_out

    out.setdefault("eval_rules", copy.deepcopy(BENCHMARK_EVAL_RULES.get(out.get("preset", ""), DEFAULT_EVAL_RULES)))
    if isinstance(cfg.get("eval_rules"), dict):
        er = cfg["eval_rules"]
        if "max_calls" in er:
            out["eval_rules"]["max_calls"] = max(1, min(10000, int(er["max_calls"])))
        if "max_wall_s" in er:
            out["eval_rules"]["max_wall_s"] = round(_clamp(er["max_wall_s"], 5.0, 86400.0), 2)
        if "n_opt" in er:
            out["eval_rules"]["n_opt"] = max(1, min(1000, int(er["n_opt"])))
        if "expose_vacuum_sensor" in er:
            out["eval_rules"]["expose_vacuum_sensor"] = bool(er["expose_vacuum_sensor"])
        if "expose_tactile_stall" in er:
            out["eval_rules"]["expose_tactile_stall"] = bool(er["expose_tactile_stall"])
        if "strict_veto" in er:
            out["eval_rules"]["strict_veto"] = bool(er["strict_veto"])
    for k, v in DEFAULT_EVAL_RULES.items():
        out["eval_rules"].setdefault(k, v)

    return out


def load_config_file(path, base_dir=None):
    """Load a declarative scene/benchmark config file (.json, or .yaml/.yml if PyYAML is installed)."""
    p = Path(str(path))
    if not p.is_absolute() and base_dir is not None:
        cand = Path(base_dir) / p
        if cand.is_file():
            p = cand
    if not p.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    text = p.read_text(encoding="utf-8")
    suf = p.suffix.lower()
    if suf in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ValueError("YAML config requested but PyYAML is not installed; use .json or pip install pyyaml") from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("config file root must be a JSON/YAML object")
    return normalize_scene_config(data, base=None)


def resolve_block_poses(blocks):
    """Resolve `stack_on` chains (with cycle detection) into world XY and `bottom_z` poses."""
    if not blocks:
        return []

    by_name = {}
    for idx, b in enumerate(blocks):
        if isinstance(b, dict):
            name = str(b.get("name") or f"block_{idx}").strip()
            if name and name not in by_name:
                by_name[name] = idx

    cache = {}

    def _resolve(idx, visiting):
        if idx in cache:
            return cache[idx]
        b = blocks[idx] if isinstance(blocks[idx], dict) else {}
        sz = b.get("size_mm") or [50.0, 50.0, 50.0]
        H_m = float(sz[2]) / 1000.0
        has_pos = isinstance(b.get("pos_m"), (list, tuple)) and len(b["pos_m"]) >= 2
        explicit_xy = [float(b["pos_m"][0]), float(b["pos_m"][1])] if has_pos else None
        z_raw = b.get("z_m")
        z_base = _clamp(0.0 if z_raw is None else z_raw, 0.0, 0.60)
        stack_on = str(b.get("stack_on") or "").strip()

        if stack_on and stack_on in by_name:
            parent_idx = by_name[stack_on]
            if parent_idx == idx or parent_idx in visiting:
                # Cycle detected: break cleanly back to ground/explicit z_m
                xy = explicit_xy if explicit_xy is not None else [0.38, 0.0]
                res = (round(xy[0], 5), round(xy[1], 5), round(z_base, 5), H_m)
                cache[idx] = res
                return res
            visiting.add(idx)
            px, py, p_bottom_z, p_H_m = _resolve(parent_idx, visiting)
            visiting.remove(idx)
            bottom_z = round(min(0.60, p_bottom_z + p_H_m), 5)
            xy = explicit_xy if explicit_xy is not None else [px, py]
        else:
            bottom_z = round(z_base, 5)
            xy = explicit_xy if explicit_xy is not None else [0.38, 0.0]

        res = (round(float(xy[0]), 5), round(float(xy[1]), 5), bottom_z, H_m)
        cache[idx] = res
        return res

    out = []
    for idx, b in enumerate(blocks):
        item = copy.deepcopy(b) if isinstance(b, dict) else {}
        px, py, bottom_z, H_m = _resolve(idx, set())
        item["pos_m"] = [px, py]
        item["bottom_z"] = bottom_z
        item["z_m"] = bottom_z
        item["pz_m"] = round(bottom_z + 0.5 * H_m + 0.0004, 5)
        out.append(item)
    return out


def _block_radius_m(b):
    sz = b.get("size_mm") or [48.0, 48.0, 48.0]
    return 0.5 * math.hypot(float(sz[0]) / 1000.0, float(sz[1]) / 1000.0)


def _norm_blocks_only(blocks):
    return normalize_scene_config({"blocks": blocks})["blocks"]


def randomize_blocks_in_range(
    blocks,
    x_min=0.32,
    x_max=0.50,
    y_min=-0.14,
    y_max=0.14,
    yaw_min=-30.0,
    yaw_max=30.0,
    min_gap_m=0.020,
    allow_stack=False,
    seed=None,
    fixed_obstacles=None,
):
    """Scatter `blocks` collision-free inside `[x_min, x_max] x [y_min, y_max]`, optionally stacking a subset."""
    if not blocks:
        return []

    x_lo, x_hi = sorted((_clamp(x_min, -2.0, 2.0), _clamp(x_max, -2.0, 2.0)))
    y_lo, y_hi = sorted((_clamp(y_min, -2.0, 2.0), _clamp(y_max, -2.0, 2.0)))
    yaw_lo, yaw_hi = sorted((float(yaw_min), float(yaw_max)))
    gap_req = max(0.002, float(min_gap_m))
    rng = random.Random(seed)

    work = [copy.deepcopy(b) for b in blocks]
    n = len(work)
    radii = [_block_radius_m(b) for b in work]

    obstacles = []
    if fixed_obstacles:
        for ob in fixed_obstacles:
            if isinstance(ob, dict) and isinstance(ob.get("pos_m"), (list, tuple)) and len(ob["pos_m"]) >= 2:
                obstacles.append((float(ob["pos_m"][0]), float(ob["pos_m"][1]), _block_radius_m(ob)))

    # Partition into ground blocks and optional stacked subset
    indices = list(range(n))
    rng.shuffle(indices)
    if allow_stack and n >= 2:
        n_stack = rng.randint(1, max(1, n // 2))
        n_ground = n - n_stack
        ground_indices = indices[:n_ground]
        stack_indices = indices[n_ground:]
    else:
        ground_indices = indices
        stack_indices = []

    # Sort ground indices largest-first for higher packing success
    ground_sorted = sorted(ground_indices, key=lambda i: radii[i], reverse=True)

    def _try_place(gap):
        for _restart in range(12):
            placed = {}
            occ = list(obstacles)
            ok = True
            for i in ground_sorted:
                ri = radii[i]
                found = None
                for _attempt in range(360):
                    cx = rng.uniform(x_lo, x_hi)
                    cy = rng.uniform(y_lo, y_hi)
                    if all(math.hypot(cx - ox, cy - oy) >= (ri + ro + gap) for ox, oy, ro in occ):
                        found = (cx, cy)
                        break
                if found is None:
                    ok = False
                    break
                placed[i] = found
                occ.append((found[0], found[1], ri))
            if ok:
                return placed
        return None

    placements = None
    for g_try in (gap_req, max(0.004, gap_req * 0.6), max(0.003, gap_req * 0.3), 0.002):
        placements = _try_place(g_try)
        if placements is not None:
            break

    if placements is None:
        # Deterministic grid fallback inside bounds (or expanded slightly if needed)
        placements = {}
        cols = max(1, int(math.ceil(math.sqrt(len(ground_sorted)))))
        rows = max(1, int(math.ceil(len(ground_sorted) / float(cols))))
        for k, i in enumerate(ground_sorted):
            r_idx = k // cols
            c_idx = k % cols
            fx = 0.5 if rows == 1 else r_idx / float(rows - 1)
            fy = 0.5 if cols == 1 else c_idx / float(cols - 1)
            placements[i] = (x_lo + fx * (x_hi - x_lo), y_lo + fy * (y_hi - y_lo))

    for i in ground_indices:
        cx, cy = placements[i]
        work[i]["pos_m"] = [round(cx, 4), round(cy, 4)]
        work[i]["z_m"] = 0.0
        work[i]["stack_on"] = ""
        work[i]["yaw_deg"] = round(rng.uniform(yaw_lo, yaw_hi), 2)

    # Stack remaining subset cleanly onto distinct ground blocks
    available_bases = list(ground_indices)
    rng.shuffle(available_bases)
    for k, i in enumerate(stack_indices):
        base_idx = available_bases[k % len(available_bases)]
        base_blk = work[base_idx]
        work[i]["pos_m"] = list(base_blk["pos_m"])
        work[i]["z_m"] = 0.0
        work[i]["stack_on"] = str(base_blk.get("name") or f"block_{base_idx}")
        work[i]["yaw_deg"] = round(rng.uniform(yaw_lo, yaw_hi), 2)

    return _norm_blocks_only(work)


def generate_batch_blocks(
    existing_blocks=None,
    *,
    count=1,
    prefix="block",
    color="#d83428",
    size_mm=(48.0, 48.0, 48.0),
    mass=0.08,
    roughness=0.65,
    groups=None,
    mode="grid",
    replace=False,
    pos_m=None,
    stack_on="",
    x_min=0.33,
    x_max=0.50,
    y_min=-0.14,
    y_max=0.14,
    yaw_min=-20.0,
    yaw_max=20.0,
    yaw_deg=0.0,
    min_gap_m=0.020,
    allow_stack=False,
    seed=None,
):
    """Generate a batch of blocks (single group or multi-group) in `grid`, `random`, or `stack` layout."""
    if isinstance(existing_blocks, int):
        count = existing_blocks
        existing_blocks = None

    base_blocks = [] if replace or not existing_blocks else copy.deepcopy(list(existing_blocks))
    used = {str(b.get("name", "")) for b in base_blocks if isinstance(b, dict)}

    if groups and isinstance(groups, (list, tuple)):
        spec_list = [dict(g) for g in groups if isinstance(g, dict)]
    else:
        spec_list = [
            {
                "count": count,
                "prefix": prefix,
                "color": color,
                "size_mm": size_mm,
                "mass": mass,
                "roughness": roughness,
                "yaw_deg": yaw_deg,
            }
        ]

    new_blocks = []
    for g in spec_list:
        g_count = max(1, min(24, int(g.get("count", 1))))
        raw_pref = re.sub(r"[^A-Za-z0-9_-]+", "_", str(g.get("prefix") or "block")).strip("_") or "block"
        g_color = normalize_hex(g.get("color", color), "#d83428")
        g_sz = list(g.get("size_mm") or size_mm)[:3]
        g_mass = float(g.get("mass", mass))
        g_rough = float(g.get("roughness", roughness))
        g_yaw = float(g.get("yaw_deg", yaw_deg))

        num = 1
        for _ in range(g_count):
            while f"{raw_pref}_{num}" in used:
                num += 1
            bname = f"{raw_pref}_{num}"
            used.add(bname)
            num += 1
            new_blocks.append({
                "name": bname,
                "size_mm": [round(_clamp(v, 12.0, 220.0), 2) for v in g_sz],
                "pos_m": [0.40, 0.0],
                "z_m": 0.0,
                "stack_on": "",
                "yaw_deg": round(g_yaw, 2),
                "color": g_color,
                "roughness": round(_clamp(g_rough, 0.05, 1.0), 2),
                "mass": round(_clamp(g_mass, 0.01, 2.0), 3),
            })

    if not new_blocks:
        return _norm_blocks_only(base_blocks)

    layout = str(mode or "grid").strip().lower()
    if layout == "random":
        placed = randomize_blocks_in_range(
            new_blocks,
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            yaw_min=yaw_min,
            yaw_max=yaw_max,
            min_gap_m=min_gap_m,
            allow_stack=allow_stack,
            seed=seed,
            fixed_obstacles=(None if replace else base_blocks),
        )
        return _norm_blocks_only(base_blocks + placed)

    if layout == "stack":
        base_xy = None
        init_stack_on = str(stack_on or "").strip()
        if isinstance(pos_m, (list, tuple)) and len(pos_m) >= 2:
            base_xy = [float(pos_m[0]), float(pos_m[1])]
        elif init_stack_on:
            for ob in base_blocks:
                if ob.get("name") == init_stack_on and isinstance(ob.get("pos_m"), (list, tuple)):
                    base_xy = [float(ob["pos_m"][0]), float(ob["pos_m"][1])]
                    break
        if base_xy is None:
            cand_xy = [0.40, 0.0]
            if base_blocks:
                r0 = max(_block_radius_m(b) for b in new_blocks)
                occ = [
                    (float(ob["pos_m"][0]), float(ob["pos_m"][1]), _block_radius_m(ob))
                    for ob in base_blocks
                    if isinstance(ob.get("pos_m"), (list, tuple)) and len(ob["pos_m"]) >= 2
                ]
                x_lo, x_hi = sorted((_clamp(x_min, -2.0, 2.0), _clamp(x_max, -2.0, 2.0)))
                y_lo, y_hi = sorted((_clamp(y_min, -2.0, 2.0), _clamp(y_max, -2.0, 2.0)))
                if any(math.hypot(cand_xy[0] - ox, cand_xy[1] - oy) < (r0 + ro + 0.015) for ox, oy, ro in occ):
                    rng = random.Random(seed)
                    for _ in range(300):
                        tx = rng.uniform(x_lo, x_hi)
                        ty = rng.uniform(y_lo, y_hi)
                        if all(math.hypot(tx - ox, ty - oy) >= (r0 + ro + 0.015) for ox, oy, ro in occ):
                            cand_xy = [round(tx, 4), round(ty, 4)]
                            break
            base_xy = cand_xy

        for i, blk in enumerate(new_blocks):
            blk["pos_m"] = [round(base_xy[0], 4), round(base_xy[1], 4)]
            blk["z_m"] = 0.0
            blk["stack_on"] = init_stack_on if i == 0 else new_blocks[i - 1]["name"]
        return _norm_blocks_only(base_blocks + new_blocks)

    # Default: "grid" layout
    x_lo, x_hi = sorted((_clamp(x_min, -2.0, 2.0), _clamp(x_max, -2.0, 2.0)))
    y_lo, y_hi = sorted((_clamp(y_min, -2.0, 2.0), _clamp(y_max, -2.0, 2.0)))
    max_dia = max(2.0 * _block_radius_m(b) for b in new_blocks)
    pitch = max_dia + max(0.012, float(min_gap_m))

    occ = []
    if not replace:
        for ob in base_blocks:
            if isinstance(ob.get("pos_m"), (list, tuple)) and len(ob["pos_m"]) >= 2:
                occ.append((float(ob["pos_m"][0]), float(ob["pos_m"][1]), _block_radius_m(ob)))

    n_need = len(new_blocks)
    span_x = max(0.05, x_hi - x_lo)
    span_y = max(0.05, y_hi - y_lo)
    cols = max(1, int(math.floor(span_y / pitch)) + 1)
    rows = max(1, int(math.ceil(n_need / float(cols))))
    if (rows - 1) * pitch > span_x:
        # Try fitting more columns if needed or gently expand x_hi
        cols = max(cols, min(n_need, int(math.ceil(math.sqrt(n_need)))))
        rows = max(1, int(math.ceil(n_need / float(cols))))

    cells = []
    # Generate enough candidate grid cells, expanding X forward if crowded
    extra_rows = 4 if occ else 0
    for r in range(rows + extra_rows):
        cx = x_lo + r * pitch if rows > 1 or occ else 0.5 * (x_lo + x_hi)
        if cols == 1:
            ys = [0.5 * (y_lo + y_hi)]
        else:
            ys = [y_lo + c * (max(span_y, (cols - 1) * pitch) / float(cols - 1)) for c in range(cols)]
            y_center_shift = 0.5 * (y_lo + y_hi) - 0.5 * (ys[0] + ys[-1])
            ys = [y + y_center_shift for y in ys]
        for cy in ys:
            cells.append((round(cx, 4), round(cy, 4)))

    free_cells = []
    req_r = 0.5 * max_dia
    for cx, cy in cells:
        if all(math.hypot(cx - ox, cy - oy) >= (req_r + ro + 0.010) for ox, oy, ro in occ):
            free_cells.append((cx, cy))
        if len(free_cells) >= n_need:
            break

    while len(free_cells) < n_need:
        cx = (free_cells[-1][0] + pitch) if free_cells else x_lo
        free_cells.append((round(cx, 4), round(0.5 * (y_lo + y_hi), 4)))

    for blk, (cx, cy) in zip(new_blocks, free_cells):
        blk["pos_m"] = [cx, cy]
        blk["z_m"] = 0.0
        blk["stack_on"] = ""

    return _norm_blocks_only(base_blocks + new_blocks)


def _c55_arm_xy_to_world_m(x_cmd, y_cmd, z_cmd, arm_scale):
    """Map c55 arm command `(X, Y, Z)` to car-local/world `(x_m, y_m)` meters (stationary car at origin)."""
    sx_m = float(arm_scale.get("sx_mm_per_unit", 0.567)) / 1000.0
    sy_m = sx_m * float(arm_scale.get("sy_ratio", 1.665))
    x_ref = float(arm_scale.get("x_ref", 250.0))
    x_base_m = float(arm_scale.get("x_base_m", 0.185))
    y_offset_m = float(arm_scale.get("y_offset_m", 0.0))
    z_drift = float(arm_scale.get("arm_z_drift", 0.0322))
    z_drift_ref = float(arm_scale.get("z_drift_ref", 31.0))
    x_m = x_base_m + sx_m * ((float(x_cmd) - x_ref) + z_drift * (float(z_cmd) - z_drift_ref))
    y_m = y_offset_m + sy_m * float(y_cmd)
    return round(x_m, 4), round(y_m, 4)


def _c55_reachable_bowl_grid(arm_scale):
    """Build zero-chassis arm-reachable bowl candidate grid (X in [245, 315], |Y| in [45, 74], R_xy <= 326)."""
    grid = []
    for abs_y in (74.0, 70.0, 65.0, 58.0, 52.0, 45.0):
        for cx_b in (315.0, 305.0, 295.0, 285.0, 275.0, 265.0, 255.0, 245.0):
            if math.hypot(cx_b, abs_y) > 326.0:
                continue
            for sgn in (1.0, -1.0):
                cy_b = round(sgn * abs_y, 2)
                bx_c, by_c = _c55_arm_xy_to_world_m(cx_b, cy_b, -12.0, arm_scale)
                grid.append((cx_b, cy_b, bx_c, by_c))
    return grid


def _c55_pick_reachable_bowl(wx_m, wy_m, arm_scale, min_clear_m=0.090, pref_clear_m=0.098):
    """Pick an arm-reachable bowl pose (|Y| <= 74, R_xy <= 326) staying >= min_clear_m from target (wx_m, wy_m)."""
    pref_sign = 1.0 if wy_m <= 0.0 else -1.0
    grid = _c55_reachable_bowl_grid(arm_scale)
    # Order: opposite-Y candidates first, then same-Y front/rear staggered candidates
    ordered = [g for g in grid if g[1] * pref_sign > 0.0] + [g for g in grid if g[1] * pref_sign < 0.0]
    best_pref = None
    best_pref_score = -1.0
    best_min = None
    best_min_d = -1.0
    best_any = None
    best_any_d = -1.0
    for cx_b, cy_b, bx_c, by_c in ordered:
        d_t = math.hypot(bx_c - wx_m, by_c - wy_m)
        same_side_pen = 0.0 if (cy_b * pref_sign > 0.0) else -0.015
        if d_t >= pref_clear_m:
            # Prefer comfortable mid-reach X in [255, 310] & generous clearance
            comfort = 0.008 if (255.0 <= cx_b <= 310.0) else 0.0
            score = d_t + same_side_pen + comfort
            if score > best_pref_score:
                best_pref_score = score
                best_pref = ([bx_c, by_c], [cx_b, cy_b], d_t)
        elif d_t >= min_clear_m:
            if d_t + same_side_pen > best_min_d:
                best_min_d = d_t + same_side_pen
                best_min = ([bx_c, by_c], [cx_b, cy_b], d_t)
        if d_t > best_any_d:
            best_any_d = d_t
            best_any = ([bx_c, by_c], [cx_b, cy_b], d_t)
    if best_pref is not None:
        return best_pref
    if best_min is not None:
        return best_min
    return best_any


def _c55_sample_edge_xy(rng, edge_zone, feasible_fn):
    """Sample target (x_cmd, y_cmd) within specified sweet-spot edge zone (all R_xy <= 324)."""
    zones = ("left", "right", "near_left", "near_right", "far_left", "far_right")
    z_pick = rng.choice(zones) if edge_zone == "any" else edge_zone
    bounds = {
        "left": (242.0, 312.0, 42.0, 62.0),
        "right": (242.0, 312.0, -62.0, -42.0),
        "near_left": (232.0, 248.0, 40.0, 62.0),
        "near_right": (232.0, 248.0, -62.0, -40.0),
        "far_left": (300.0, 318.0, 40.0, 62.0),
        "far_right": (300.0, 318.0, -62.0, -40.0),
    }
    x_lo, x_hi, y_lo, y_hi = bounds[z_pick]
    for _ in range(300):
        cx = rng.uniform(x_lo, x_hi)
        cy = rng.uniform(y_lo, y_hi)
        if math.hypot(cx, cy) <= 324.0 and feasible_fn(cx, cy):
            return round(cx, 2), round(cy, 2), z_pick
    cx_fb = round(0.5 * (x_lo + x_hi), 2)
    cy_fb = round(0.5 * (y_lo + y_hi), 2)
    return cx_fb, cy_fb, z_pick


def build_c55_trial20_replay_config(params=None):
    """Build exact real-car trial20 3-block desktop replay scene (no bowl, default real_stress v2).

    Blocks:
      - `green_left`:  30x30x30 mm bright green cube, yaw=+30 deg, arm XY (230, +51)
      - `pink_center`: 40x40x20 mm pink/magenta ultra-short block, yaw=0 deg, arm XY (246, +6)
      - `blue_right`:  30x30x30 mm blue cube, yaw=+8 deg, arm XY (228, -55) [variant='trial20']
                       or (230, -51) [variant='retest']
    """
    p = params if isinstance(params, dict) else {}
    seed = int(p.get("seed", 2026))
    raw_pitch = p.get("camera_pitch_deg") if p.get("camera_pitch_deg") is not None else p.get("pitch_deg")
    pitch_deg = C55_DEFAULT_PITCH_DEG if raw_pitch is None else round(_clamp(raw_pitch, 18.0, 38.0), 2)
    raw_tier = p.get("realism_tier")
    realism_tier = "real_stress" if raw_tier is None else str(raw_tier).strip().lower()
    if realism_tier not in C55_REALISM_TIERS:
        raise ValueError(f"unknown realism_tier '{realism_tier}'; expected one of {C55_REALISM_TIERS}")

    variant = str(p.get("variant") or "trial20").strip().lower()
    if variant not in ("trial20", "retest"):
        raise ValueError(f"unknown c55_trial20_replay variant '{variant}'; expected 'trial20' or 'retest'")

    target_key = str(p.get("target_block") or "blue").strip().lower()
    target_map = {
        "green": "green_left",
        "green_left": "green_left",
        "red": "pink_center",
        "red_center": "pink_center",
        "pink": "pink_center",
        "pink_center": "pink_center",
        "blue": "blue_right",
        "blue_right": "blue_right",
    }
    if target_key not in target_map:
        raise ValueError(f"unknown target_block '{target_key}'; expected 'green', 'red'/'pink', or 'blue'")
    target_name = target_map[target_key]

    base_params = {
        "seed": seed,
        "empty_table": True,
        "realism_tier": realism_tier,
        "camera_pitch_deg": pitch_deg,
        "camera_yaw_deg": float(p.get("camera_yaw_deg", 6.96)),
        "camera_roll_deg": float(p.get("camera_roll_deg", 0.98)),
        "lighting": p.get("lighting", "c55_warm_wood_night"),
        "arm_shadow_mode": p.get("arm_shadow_mode", "realistic"),
        "end_effector_style": p.get("end_effector_style", "c55_real_acrylic"),
        "include_bowl": False,
    }
    for k_pass in (
        "c55_cad_arm_visual",
        "c55_reference_cup_visual", "nut_to_cup_mm",
        "post_pump_drop_first_move",
        "arm_polar_warp_mm",
        "arm_gravity_sag_mm",
        "arm_low_z_forward_mm",
        "arm_low_z_compress_mm",
        "arm_xy_jitter_mm",
        "arm_z_jitter_mm",
        "arm_deadband_mm",
        "usb_cam_dynamic_ae_strength",
        "usb_cam_dynamic_awb_strength",
        "cup_friction",
        "floor_friction",
    ):
        if p.get(k_pass) is not None:
            base_params[k_pass] = p[k_pass]

    cfg, spawn_meta = build_c55_random_pick_config(base_params)
    arm_scale = cfg["car"]["arm_scale"]
    sz_mm = float(arm_scale["sx_mm_per_unit"]) * float(arm_scale["sz_ratio"])
    z_phys = float(arm_scale.get("z_phys_table_cmd", arm_scale.get("z_table_cmd", -22.0)))

    is_stress = realism_tier == "real_stress"
    block_finish = str(p.get("block_finish") or ("glossy_varnish" if is_stress else "matte")).strip().lower()
    if block_finish not in BLOCK_FINISHES:
        block_finish = "matte"
    blue_xy = (230.0, -51.0) if variant == "retest" else (228.0, -55.0)

    specs = [
        {
            "name": "green_left",
            "block_type": "cube_30",
            "size_mm": [30.0, 30.0, 30.0],
            "arm_xy": (228.0, 54.0),
            "yaw_deg": 44.0,
            "color": "#009e77",
            "mass": 0.025 if is_stress else 0.035,
            "roughness": 0.54,
            "is_ultra_short": False,
        },
        {
            "name": "pink_center",
            "block_type": "flat_40x40x20",
            "size_mm": [40.0, 40.0, 20.0],
            "arm_xy": (254.0, 6.0),
            "yaw_deg": 0.0,
            "color": "#d31e26",
            "mass": 0.036 if is_stress else 0.042,
            "roughness": 0.50,
            "is_ultra_short": True,
        },
        {
            "name": "blue_right",
            "block_type": "cube_30",
            "size_mm": [30.0, 30.0, 30.0],
            "arm_xy": blue_xy,
            "yaw_deg": 8.0,
            "color": "#007ee1",
            "mass": 0.025 if is_stress else 0.035,
            "roughness": 0.54,
            "is_ultra_short": False,
        },
    ]

    # Put selected target block at blocks[0] so c55_pick_truth automatically evaluates it
    specs.sort(key=lambda s: 0 if s["name"] == target_name else 1)
    blocks_out = []
    layout_meta = {}
    for sp in specs:
        z_top_est = max(-20.0, z_phys + float(sp["size_mm"][2]) / max(1e-6, sz_mm))
        wx, wy = _c55_arm_xy_to_world_m(sp["arm_xy"][0], sp["arm_xy"][1], z_top_est, arm_scale)
        blk = {
            "name": sp["name"],
            "size_mm": list(sp["size_mm"]),
            "pos_m": [wx, wy],
            "z_m": 0.0,
            "stack_on": "",
            "yaw_deg": float(sp["yaw_deg"]),
            "color": sp["color"],
            "roughness": float(sp["roughness"]),
            "mass": float(sp["mass"]),
        }
        if block_finish != "matte":
            blk["finish"] = block_finish
        if p.get("block_friction") is not None:
            blk["friction"] = p["block_friction"]
        elif is_stress:
            blk["friction"] = C55_REAL_STRESS_BLOCK_FRICTION
        blocks_out.append(blk)
        layout_meta[sp["name"]] = {
            "arm_xy_cmd": [sp["arm_xy"][0], sp["arm_xy"][1]],
            "world_xy_m": [wx, wy],
            "size_mm": list(sp["size_mm"]),
            "yaw_deg": float(sp["yaw_deg"]),
            "color": sp["color"],
        }

    target_sp = specs[0]
    cfg["blocks"] = blocks_out
    cfg["targets"] = []
    cfg["preset"] = "c55_trial20_replay"
    cfg["task"] = "c55_trial20_replay"

    spawn_meta.update({
        "empty_table": False,
        "preset": "c55_trial20_replay",
        "variant": variant,
        "target_block": target_key,
        "target_block_name": target_name,
        "block_type": target_sp["block_type"],
        "is_ultra_short": bool(target_sp["is_ultra_short"]),
        "spawn_arm_xy_cmd": list(target_sp["arm_xy"]),
        "spawn_world_xy_m": list(blocks_out[0]["pos_m"]),
        "block_yaw_deg": float(target_sp["yaw_deg"]),
        "block_size_mm": list(target_sp["size_mm"]),
        "block_color": target_sp["color"],
        "distractor_count": len(blocks_out) - 1,
        "include_bowl": False,
        "layout": layout_meta,
    })
    return normalize_scene_config(cfg, base=DEFAULT_SCENE_CONFIG), spawn_meta


def build_c55_yellow50_green30_config(params=None):
    """Build reusable real-car bench verification scene: 50mm yellow cube facing car + adjacent 30mm green cube, no bowl.

    Supports:
      - `camera_pitch_deg` (or `pitch_deg`): default 31.3 deg (inclinometer 58.7 deg -> 90 - 58.7 = 31.3 deg)
      - `yellow_dist_mm`: horizontal distance from camera optical center X_cam=85.9mm (default 105.0 mm)
      - `dist_mode`: `"front_edge"` (default: yellow front face at X_cam + 105mm = 190.9mm -> center at X_cam + 130mm = 215.9mm)
                     or `"center"` (yellow center at X_cam + 105mm = 190.9mm)
      - `green_side`: `"right"` (default, -Y) or `"left"` (+Y)
      - `green_align`: `"front_flush"` (default: 30mm green front face coplanar with 50mm yellow front face -> green_cx = yellow_cx - 10mm)
                       or `"center"` (green center aligned in X with yellow center)
      - `green_gap_mm`: edge-to-edge gap between yellow 50mm and green 30mm (default 1.0 mm, snug adjacent)
      - `green_x_offset_mm`: extra X shift of green block (default 0.0 mm)
      - `realism_tier`: `"real_stress"` (default) or `"standard"`
    """
    p = params if isinstance(params, dict) else {}
    seed = int(p.get("seed", 2026))
    raw_pitch = p.get("camera_pitch_deg") if p.get("camera_pitch_deg") is not None else p.get("pitch_deg")
    pitch_deg = C55_DEFAULT_PITCH_DEG if raw_pitch is None else round(_clamp(raw_pitch, 18.0, 38.0), 2)
    raw_tier = p.get("realism_tier")
    realism_tier = "real_stress" if raw_tier is None else str(raw_tier).strip().lower()
    if realism_tier not in C55_REALISM_TIERS:
        raise ValueError(f"unknown realism_tier '{realism_tier}'; expected one of {C55_REALISM_TIERS}")

    dist_mode = str(p.get("dist_mode") or "front_edge").strip().lower()
    if dist_mode not in ("front_edge", "center"):
        raise ValueError(f"unknown dist_mode '{dist_mode}'; expected 'front_edge' or 'center'")
    yellow_dist_mm = float(p.get("yellow_dist_mm", 105.0))
    green_side = str(p.get("green_side") or "right").strip().lower()
    if green_side not in ("right", "left"):
        raise ValueError(f"unknown green_side '{green_side}'; expected 'right' or 'left'")
    green_align = str(p.get("green_align") or "front_flush").strip().lower()
    if green_align not in ("front_flush", "center"):
        raise ValueError(f"unknown green_align '{green_align}'; expected 'front_flush' or 'center'")
    green_gap_mm = max(0.0, float(p.get("green_gap_mm", 1.0)))
    green_x_off_mm = float(p.get("green_x_offset_mm", 0.0))
    yellow_yaw_deg = float(p.get("yellow_yaw_deg", 0.0))
    green_yaw_deg = float(p.get("green_yaw_deg", 0.0))

    base_params = {
        "seed": seed,
        "empty_table": True,
        "realism_tier": realism_tier,
        "camera_pitch_deg": pitch_deg,
        "camera_yaw_deg": float(p.get("camera_yaw_deg", 5.55)),
        "camera_roll_deg": float(p.get("camera_roll_deg", 0.15)),
        "lighting": p.get("lighting", "c55_warm_wood_night"),
        "arm_shadow_mode": p.get("arm_shadow_mode", "realistic"),
        "end_effector_style": p.get("end_effector_style", "c55_real_acrylic"),
        "include_bowl": False,
    }
    for k_pass in (
        "c55_cad_arm_visual",
        "c55_reference_cup_visual", "nut_to_cup_mm",
        "camera_offset_mm",
        "post_pump_drop_first_move",
        "arm_polar_warp_mm",
        "arm_gravity_sag_mm",
        "arm_low_z_forward_mm",
        "arm_low_z_compress_mm",
        "arm_xy_jitter_mm",
        "arm_z_jitter_mm",
        "arm_deadband_mm",
        "usb_cam_dynamic_ae_strength",
        "usb_cam_dynamic_awb_strength",
        "cup_friction",
        "floor_friction",
    ):
        if p.get(k_pass) is not None:
            base_params[k_pass] = p[k_pass]

    cfg, spawn_meta = build_c55_random_pick_config(base_params)
    cam_off = cfg.get("camera_offset_mm") or list(C55_FIXED_CAM_OFFSET_MM)
    cam_x_mm = 30.0 + float(cam_off[0])
    cam_y_mm = float(cam_off[1])
    cam_z_mm = 164.0 + float(cam_off[2])

    y_half_mm = 25.0
    g_half_mm = 15.0
    yellow_cx_mm = cam_x_mm + yellow_dist_mm + (y_half_mm if dist_mode == "front_edge" else 0.0)
    yellow_cy_mm = float(p.get("yellow_y_mm", 0.0))
    side_sign = -1.0 if green_side == "right" else 1.0
    if green_align == "front_flush":
        green_cx_mm = (yellow_cx_mm - y_half_mm) + g_half_mm + green_x_off_mm
    else:
        green_cx_mm = yellow_cx_mm + green_x_off_mm
    green_cy_mm = yellow_cy_mm + side_sign * (y_half_mm + g_half_mm + green_gap_mm)

    is_stress = realism_tier == "real_stress"
    block_finish = str(p.get("block_finish") or ("glossy_varnish" if is_stress else "matte")).strip().lower()
    if block_finish not in BLOCK_FINISHES:
        block_finish = "matte"

    blocks_out = []
    for nm, sz_mm, cx_mm, cy_mm, yw_deg, col, mass_v in (
        ("yellow_50", [50.0, 50.0, 50.0], yellow_cx_mm, yellow_cy_mm, yellow_yaw_deg, "#d6b037", 0.095),
        ("green_30", [30.0, 30.0, 30.0], green_cx_mm, green_cy_mm, green_yaw_deg, "#009e77", 0.025 if is_stress else 0.035),
    ):
        blk = {
            "name": nm,
            "size_mm": list(sz_mm),
            "pos_m": [round(cx_mm / 1000.0, 5), round(cy_mm / 1000.0, 5)],
            "z_m": 0.0,
            "stack_on": "",
            "yaw_deg": float(yw_deg),
            "color": col,
            "roughness": 0.56,
            "mass": float(mass_v),
        }
        if block_finish != "matte":
            blk["finish"] = block_finish
        if p.get("block_friction") is not None:
            blk["friction"] = p["block_friction"]
        elif is_stress:
            blk["friction"] = C55_REAL_STRESS_BLOCK_FRICTION
        blocks_out.append(blk)

    cfg["blocks"] = blocks_out
    cfg["targets"] = []
    cfg["preset"] = "c55_yellow50_green30"
    cfg["task"] = "c55_yellow50_green30"
    spawn_meta.update({
        "empty_table": False,
        "preset": "c55_yellow50_green30",
        "dist_mode": dist_mode,
        "yellow_dist_mm": yellow_dist_mm,
        "yellow_front_edge_dist_from_cam_mm": round(yellow_cx_mm - y_half_mm - cam_x_mm, 2),
        "yellow_center_dist_from_cam_mm": round(yellow_cx_mm - cam_x_mm, 2),
        "camera_pos_mm": [round(cam_x_mm, 2), round(cam_y_mm, 2), round(cam_z_mm, 2)],
        "green_side": green_side,
        "green_align": green_align,
        "green_gap_mm": green_gap_mm,
        "target_block_name": "yellow_50",
        "block_type": "cube_50",
        "is_ultra_short": False,
        "spawn_world_xy_m": list(blocks_out[0]["pos_m"]),
        "block_size_mm": [50.0, 50.0, 50.0],
        "block_color": "#d6b037",
        "distractor_count": 1,
        "include_bowl": False,
    })
    return normalize_scene_config(cfg, base=DEFAULT_SCENE_CONFIG), spawn_meta


def build_c55_random_pick_config(params=None):
    """Build a reproducible c55 digital-twin config for arbitrary pitch + empty-table or sweet-spot single-block pick.

    Supports:
      - `preset="c55_trial20_replay"` dispatch (delegates to `build_c55_trial20_replay_config`)
      - `camera_pitch_deg` (or alias `pitch_deg`) in [18.0, 38.0] (or sampled from C55_DEFAULT_PITCHES_DEG)
      - `camera_yaw_deg` (default seeded in [4.0, 7.0]) & `camera_roll_deg` (default seeded in [-1.0, 1.0])
      - `lighting`: "c55_warm_wood_night" | "c55_bright_daylight_wood" | "c55_dim_wood" | "random" | dict
      - `realism_tier`: "standard" (default, 100% v3 compatible) | "real_stress" (low-Z warp/compress + polar warp/sag + wood/silicone friction + varnish + dynamic AE/AWB)
      - `edge_bias`: False | True + `edge_zone`: "any"|"left"|"right"|"near_left"|"near_right"|"far_left"|"far_right"
      - `empty_table`: True -> `blocks=[]` (clean wood tabletop for calibrate_probe.sh --force)
      - Single sweet-spot random block (`X in [245, 315], Y in [-60, 60], hypot(X, Y) <= 315`, `yaw_deg in [-45, +45]`)
        from `C55_BLOCK_POOL` (`cube_30`, `cube_40`, `cube_50`, `flat_40x40x20`).
    """
    p = params if isinstance(params, dict) else {}
    preset_req = str(p.get("preset") or "").strip().lower()
    if preset_req == "c55_trial20_replay":
        return build_c55_trial20_replay_config(p)
    if preset_req == "c55_yellow50_green30":
        return build_c55_yellow50_green30_config(p)
    seed = int(p.get("seed", 2026))
    rng = random.Random(seed)

    cfg = copy.deepcopy(PRESETS["c55_twin_31deg"])
    cfg["seed"] = seed
    if p.get("c55_cad_arm_visual") is True:
        cfg["car"]["c55_cad_arm_visual"] = True
    if p.get("nut_to_cup_mm") is not None:
        cfg["car"]["nut_to_cup_mm"] = p["nut_to_cup_mm"]
        cfg["car"].pop("nut_to_cup_default_mm", None)
    if p.get("c55_reference_cup_visual") is True:
        cfg["car"]["c55_reference_cup_visual"] = True
        if p.get("end_effector_style") != "legacy" and p.get("nut_to_cup_mm") is None:
            cfg["car"]["nut_to_cup_mm"] = 17.0
    if p.get("c55_measured_wrist_visual") is True:
        cfg["car"]["c55_measured_wrist_visual"] = True

    # 1. Camera orientation (arbitrary pitch in [18, 38] + realistic small yaw & roll)
    raw_pitch = p.get("camera_pitch_deg") if p.get("camera_pitch_deg") is not None else p.get("pitch_deg")
    if raw_pitch is None:
        pitch_deg = float(rng.choice(C55_DEFAULT_PITCHES_DEG))
    else:
        pitch_deg = round(_clamp(raw_pitch, 18.0, 38.0), 2)
    cfg["camera_pitch_deg"] = pitch_deg

    raw_yaw = p.get("camera_yaw_deg")
    cfg["camera_yaw_deg"] = round(_clamp(raw_yaw, -25.0, 25.0), 2) if raw_yaw is not None else round(rng.uniform(4.0, 7.0), 2)

    raw_roll = p.get("camera_roll_deg")
    cfg["camera_roll_deg"] = round(_clamp(raw_roll, -15.0, 15.0), 2) if raw_roll is not None else round(rng.uniform(-1.0, 1.0), 2)

    # Strict fixed camera optical center & rotation pivot at real c55 (X=85.9, Y=0.0, Z=155.0 mm) across ALL pitches
    cfg["camera_offset_mm"] = list(C55_FIXED_CAM_OFFSET_MM)
    if isinstance(p.get("camera_offset_mm"), (list, tuple)) and len(p["camera_offset_mm"]) == 3:
        cfg["camera_offset_mm"] = [float(v) for v in p["camera_offset_mm"]]
    # Keep distant wall on shallow pitches (<27 deg) so 20-23 deg empty wood-table calibration stays pure wood,
    # and bring room boundary wall to 1.68 m on steep pitches (>=27 deg) so top v=0..18 shows natural room horizon.
    if pitch_deg < 27.0:
        cfg["wall"] = {"color": "#cfc6b9", "x_m": 2.80}
    else:
        cfg["wall"] = {"color": "#c2b8aa", "x_m": 1.68}

    # 2. Lighting preset & matched wood floor tone / optional brightness bias
    raw_light = p.get("lighting")
    if isinstance(raw_light, dict):
        cfg["lighting"] = copy.deepcopy(raw_light)
        lp_name = str(raw_light.get("preset") or "custom")
    else:
        if raw_light is None:
            lp_name = "c55_bright_daylight_wood" if pitch_deg <= 24.5 else "c55_warm_wood_night"
        elif str(raw_light).strip().lower() == "random":
            lp_name = rng.choice(("c55_warm_wood_night", "c55_bright_daylight_wood", "c55_dim_wood"))
        else:
            lp_name = str(raw_light).strip()
            if lp_name not in LIGHTING_PRESETS:
                raise ValueError(f"unknown lighting preset '{lp_name}'; expected one of {list(LIGHTING_PRESETS.keys())}")
        cfg["lighting"] = {"preset": lp_name, **copy.deepcopy(LIGHTING_PRESETS[lp_name])}

    if lp_name == "c55_bright_daylight_wood":
        cfg["floor"] = {"color": "#9f8c75", "texture": "wood", "reflectance": 0.0, "specular": 0.08}
        isp_prof = copy.deepcopy(C55_ISP_PROFILES["c55_bright_daylight_wood"])
    elif lp_name == "c55_dim_wood":
        cfg["floor"] = {"color": "#7c6a56", "texture": "wood", "reflectance": 0.0, "specular": 0.06}
        isp_prof = copy.deepcopy(C55_ISP_PROFILES["c55_dim_wood"])
    else:
        cfg["floor"] = {"color": "#8e7b65", "texture": "wood", "reflectance": 0.0, "specular": 0.08}
        isp_prof = copy.deepcopy(C55_ISP_PROFILES["c55_warm_wood_night"])
    default_bias = float(isp_prof.get("usb_cam_brightness_bias", 0.0))

    # 2b. Optional arm_shadow_mode: "none" | "realistic" (default) | "harsh_overhead"
    raw_shadow_mode = p.get("arm_shadow_mode")
    shadow_mode = "realistic" if raw_shadow_mode is None else str(raw_shadow_mode).strip().lower()
    if shadow_mode not in C55_ARM_SHADOW_MODES:
        raise ValueError(f"unknown arm_shadow_mode '{shadow_mode}'; expected one of {C55_ARM_SHADOW_MODES}")

    lt_cur = cfg["lighting"]
    if not isinstance(raw_light, dict):
        if shadow_mode == "none":
            lt_cur["cast_shadow"] = False
            lt_cur["azimuth_deg"] = 12.0
            lt_cur["elevation_deg"] = 79.5
            lt_cur["light_dist"] = 2.5
            lt_cur["light_target_xyz"] = [0.20, 0.0, 0.0]
            lt_cur["shadow_clip"] = 0.38
            if lp_name == "c55_bright_daylight_wood":
                lt_cur["ambient_direct"] = 0.42
                lt_cur["fill_intensity"] = 0.34
                lt_cur["key_diffuse_scale"] = 0.16
                lt_cur["side_fill_intensity"] = 0.30
            elif lp_name == "c55_dim_wood":
                lt_cur["ambient_direct"] = 0.28
                lt_cur["fill_intensity"] = 0.22
                lt_cur["key_diffuse_scale"] = 0.14
                lt_cur["side_fill_intensity"] = 0.22
            else:
                lt_cur["ambient_direct"] = 0.38
                lt_cur["fill_intensity"] = 0.30
                lt_cur["key_diffuse_scale"] = 0.16
                lt_cur["side_fill_intensity"] = 0.28
        elif shadow_mode == "realistic":
            # Steep near-overhead ceiling lamp (~2.5 m height) + indoor wall/floor bounce fill (~35-44% shadow atten, vertical ratio ~0.50-0.57)
            lt_cur["cast_shadow"] = True
            lt_cur["shadow_size"] = 4096
            lt_cur["azimuth_deg"] = 12.0
            lt_cur["elevation_deg"] = 79.5
            lt_cur["light_dist"] = 2.5
            lt_cur["light_target_xyz"] = [0.20, 0.0, 0.0]
            lt_cur["shadow_clip"] = 0.48
            if lp_name == "c55_bright_daylight_wood":
                lt_cur["ambient_direct"] = 0.28
                lt_cur["fill_intensity"] = 0.20
                lt_cur["key_diffuse_scale"] = 0.42
                lt_cur["side_fill_intensity"] = 0.22
            elif lp_name == "c55_dim_wood":
                lt_cur["ambient_direct"] = 0.19
                lt_cur["fill_intensity"] = 0.15
                lt_cur["key_diffuse_scale"] = 0.38
                lt_cur["side_fill_intensity"] = 0.15
            else:
                lt_cur["ambient_direct"] = 0.25
                lt_cur["fill_intensity"] = 0.21
                lt_cur["key_diffuse_scale"] = 0.45
                lt_cur["side_fill_intensity"] = 0.26
        elif shadow_mode == "harsh_overhead":
            # High-contrast directional overhead ceiling lamp for hard-shadow stress testing (~55-65% shadow atten)
            lt_cur["cast_shadow"] = True
            lt_cur["shadow_size"] = 4096
            lt_cur["azimuth_deg"] = 12.0
            lt_cur["elevation_deg"] = 79.5
            lt_cur["light_dist"] = 2.5
            lt_cur["light_target_xyz"] = [0.20, 0.0, 0.0]
            lt_cur["shadow_clip"] = 0.48
            if lp_name == "c55_bright_daylight_wood":
                lt_cur["ambient_direct"] = 0.20
                lt_cur["fill_intensity"] = 0.13
                lt_cur["key_diffuse_scale"] = 0.58
                lt_cur["side_fill_intensity"] = 0.12
            elif lp_name == "c55_dim_wood":
                lt_cur["ambient_direct"] = 0.14
                lt_cur["fill_intensity"] = 0.08
                lt_cur["key_diffuse_scale"] = 0.49
                lt_cur["side_fill_intensity"] = 0.08
            else:
                lt_cur["ambient_direct"] = 0.195
                lt_cur["fill_intensity"] = 0.125
                lt_cur["key_diffuse_scale"] = 0.54
                lt_cur["side_fill_intensity"] = 0.11

    # Apply matched UVC camera ISP profile (allows explicit caller overrides including None to disable CCM/black lift)
    for k_isp, v_isp in isp_prof.items():
        if k_isp in p:
            if p[k_isp] is None:
                cfg["noise"].pop(k_isp, None)
            else:
                cfg["noise"][k_isp] = copy.deepcopy(p[k_isp])
        else:
            cfg["noise"][k_isp] = copy.deepcopy(v_isp)
    if p.get("usb_cam_brightness_bias") is not None:
        cfg["noise"]["usb_cam_brightness_bias"] = round(_clamp(p["usb_cam_brightness_bias"], -64.0, 64.0), 2)
    else:
        cfg["noise"]["usb_cam_brightness_bias"] = default_bias

    if p.get("post_pump_drop_first_move") is not None:
        cfg["firmware"]["post_pump_drop_first_move"] = bool(p["post_pump_drop_first_move"])

    # 2c. Realism tier ("standard" default; "real_stress": full synthetic perturbations; "shadow_twin": pure zero-secondary-noise digital twin for live real-car shadowing)
    raw_tier = p.get("realism_tier")
    realism_tier = "standard" if raw_tier is None else str(raw_tier).strip().lower()
    if realism_tier not in C55_REALISM_TIERS:
        raise ValueError(f"unknown realism_tier '{realism_tier}'; expected one of {C55_REALISM_TIERS}")
    if realism_tier == "real_stress":
        for k_st, v_st in C55_REAL_STRESS_NOISE.items():
            cfg["noise"][k_st] = v_st
        cfg["floor"]["friction"] = C55_REAL_STRESS_FLOOR_FRICTION
        cfg["car"]["cup_friction"] = C55_REAL_STRESS_CUP_FRICTION
    elif realism_tier == "shadow_twin":
        # Pure shadow twin: keep c55 visual domain (acrylic bellows cup, lighting, USB ISP) & strict suction seal,
        # while zeroing all secondary synthetic arm noise & post-pump UART drops so real-car commands replay cleanly.
        for k_zero in (
            "arm_polar_warp_mm",
            "arm_gravity_sag_mm",
            "arm_low_z_forward_mm",
            "arm_low_z_compress_mm",
            "arm_xy_jitter_mm",
            "arm_z_jitter_mm",
            "arm_y_backlash_mm",
            "arm_z_backlash_mm",
            "arm_z_drift_deg",
            "arm_zero_drift_mm",
            "arm_deadband_mm",
            "arm_noise_mm",
            "usb_cam_dynamic_ae_strength",
            "usb_cam_dynamic_awb_strength",
        ):
            cfg["noise"][k_zero] = 0.0
        cfg["noise"]["strict_suction_seal"] = True
        cfg["noise"]["suction_min_coverage"] = 0.92
        cfg["noise"]["overpress_reject_mm"] = 25.0
        if p.get("post_pump_drop_first_move") is None:
            cfg["firmware"]["post_pump_drop_first_move"] = False
    if isinstance(p.get("arm_scale"), dict):
        cfg["car"]["arm_scale"] = {**(cfg["car"].get("arm_scale") or {}), **copy.deepcopy(p["arm_scale"])}
    for k_override in (
        "arm_polar_warp_mm",
        "arm_gravity_sag_mm",
        "arm_low_z_forward_mm",
        "arm_low_z_compress_mm",
        "arm_xy_jitter_mm",
        "arm_z_jitter_mm",
        "arm_deadband_mm",
        "usb_cam_dynamic_ae_strength",
        "usb_cam_dynamic_awb_strength",
    ):
        if p.get(k_override) is not None:
            cfg["noise"][k_override] = float(p[k_override])
    if p.get("cup_friction") is not None:
        cfg["car"]["cup_friction"] = p["cup_friction"]
    if p.get("floor_friction") is not None:
        cfg["floor"]["friction"] = p["floor_friction"]

    raw_finish = p.get("block_finish")
    if raw_finish is not None:
        fin_str = str(raw_finish).strip().lower()
        block_finish = fin_str if fin_str in BLOCK_FINISHES else "matte"
    else:
        block_finish = "glossy_varnish" if realism_tier == "real_stress" else "matte"

    raw_edge_zone = p.get("edge_zone")
    edge_zone = "any" if raw_edge_zone is None else str(raw_edge_zone).strip().lower()
    if edge_zone not in C55_EDGE_ZONES:
        raise ValueError(f"unknown edge_zone '{edge_zone}'; expected one of {C55_EDGE_ZONES}")
    edge_bias = bool(p.get("edge_bias", False)) or (raw_edge_zone is not None and edge_zone != "any")
    distractor_count = int(_clamp(p.get("distractor_count", 0) or 0, 0, 2))
    include_bowl = bool(p.get("include_bowl", False))

    # Stationary chassis at origin, arm retracted for clean observation / calibration
    cfg["car"]["x"] = 0.0
    cfg["car"]["y"] = 0.0
    cfg["car"]["yaw_deg"] = 0.0
    cfg["car"]["arm_xyz"] = [250.0, 0.0, 130.0]
    if p.get("end_effector_style") in END_EFFECTOR_STYLES:
        cfg["car"]["end_effector_style"] = p["end_effector_style"]
    else:
        cfg["car"]["end_effector_style"] = "c55_real_acrylic"

    # 3. Empty-table calibration mode vs sweet-spot / edge-biased single or multi-block pick mode (+ optional light-green drop bowl)
    empty_table = bool(p.get("empty_table", False))
    spawn_meta = {
        "seed": seed,
        "empty_table": empty_table,
        "realism_tier": realism_tier,
        "edge_bias": edge_bias,
        "edge_zone": edge_zone,
        "resolved_edge_zone": None,
        "distractor_count": 0 if empty_table else distractor_count,
        "include_bowl": include_bowl,
        "block_finish": block_finish,
        "camera_pitch_deg": cfg["camera_pitch_deg"],
        "camera_yaw_deg": cfg["camera_yaw_deg"],
        "camera_roll_deg": cfg["camera_roll_deg"],
        "lighting_preset": lp_name,
        "arm_shadow_mode": shadow_mode,
        "block_type": None,
        "is_ultra_short": False,
        "spawn_arm_xy_cmd": None,
        "spawn_world_xy_m": None,
        "block_yaw_deg": None,
        "block_size_mm": None,
        "block_color": None,
        "distractors": [],
        "bowl_pos_m": None,
        "bowl_arm_xy_cmd": None,
        "bowl_size_mm": None,
    }

    if empty_table:
        cfg["blocks"] = []
        cfg["targets"] = []
        cfg["preset"] = "c55_twin_empty"
        cfg["task"] = "c55_twin_empty"
    else:
        req_btype = p.get("block_type")
        if req_btype is None or str(req_btype).strip().lower() in ("", "random"):
            btype = rng.choice(list(C55_BLOCK_POOL.keys()))
        else:
            btype = str(req_btype).strip()
            if btype not in C55_BLOCK_POOL:
                raise ValueError(f"unknown c55 block_type '{btype}'; expected one of {list(C55_BLOCK_POOL.keys())}")
        spec = C55_BLOCK_POOL[btype]
        size_mm = list(spec["size_mm"])

        # Compute approximate contact Z for accurate arm_z_drift world placement
        arm_scale = cfg["car"]["arm_scale"]
        sz_mm = float(arm_scale["sx_mm_per_unit"]) * float(arm_scale["sz_ratio"])
        z_phys = float(arm_scale.get("z_phys_table_cmd", arm_scale.get("z_table_cmd", -22.0)))
        z_top_est = max(-20.0, z_phys + float(size_mm[2]) / max(1e-6, sz_mm))

        def _bowl_feasible_for_target(cx_cand, cy_cand):
            if not include_bowl or p.get("bowl_pos_m") is not None or p.get("bowl_arm_xy_cmd") is not None:
                return True
            twx, twy = _c55_arm_xy_to_world_m(cx_cand, cy_cand, z_top_est, arm_scale)
            picked = _c55_pick_reachable_bowl(twx, twy, arm_scale, min_clear_m=0.090, pref_clear_m=0.098)
            return bool(picked is not None and picked[2] >= 0.090)

        # Command XY sampling:
        #   - edge_bias=False (default): exact original sweet-spot X in [245, 315], Y in [-60, 60], hypot <= 315
        #   - edge_bias=True: biases toward lateral |Y| in [35, 65] (70%) or near/far X edges (30%)
        #   - include_bowl=True (without explicit arm_xy_cmd): ensures an arm-reachable bowl (|Y|<=74, R<=326) fits >=90mm clear
        resolved_edge_zone = None
        arm_xy_override = p.get("arm_xy_cmd") or p.get("arm_xyz_cmd")
        if isinstance(arm_xy_override, (list, tuple)) and len(arm_xy_override) >= 2:
            x_cmd = round(_clamp(arm_xy_override[0], 220.0, 325.0), 2)
            y_cmd = round(_clamp(arm_xy_override[1], -70.0, 70.0), 2)
        elif edge_bias:
            x_cmd, y_cmd, resolved_edge_zone = _c55_sample_edge_xy(rng, edge_zone, _bowl_feasible_for_target)
        else:
            x_cmd, y_cmd = 275.0, (32.0 if include_bowl else 0.0)
            for _ in range(250):
                cx = rng.uniform(245.0, 315.0)
                cy = rng.uniform(-60.0, 60.0)
                if math.hypot(cx, cy) <= 315.0 and _bowl_feasible_for_target(cx, cy):
                    x_cmd, y_cmd = round(cx, 2), round(cy, 2)
                    break

        wx_m, wy_m = _c55_arm_xy_to_world_m(x_cmd, y_cmd, z_top_est, arm_scale)

        raw_byaw = p.get("yaw_deg")
        byaw_deg = round(_clamp(raw_byaw, -180.0, 180.0), 2) if raw_byaw is not None else round(rng.uniform(-45.0, 45.0), 2)

        raw_col = p.get("color")
        if raw_col is None or str(raw_col).strip() == "":
            bcolor = rng.choice(spec["colors"])
        else:
            cs = str(raw_col).strip().lower()
            bcolor = C55_COLOR_NAMES.get(cs, normalize_hex(raw_col, spec["colors"][0]))

        blk_mass = float(spec.get("stress_mass", spec["mass"])) if realism_tier == "real_stress" else float(spec["mass"])
        target_blk = {
            "name": f"c55_{btype}",
            "size_mm": size_mm,
            "pos_m": [wx_m, wy_m],
            "z_m": 0.0,
            "stack_on": "",
            "yaw_deg": byaw_deg,
            "color": bcolor,
            "roughness": float(spec["roughness"]),
            "mass": blk_mass,
        }
        if block_finish != "matte":
            target_blk["finish"] = block_finish
        if p.get("block_friction") is not None:
            target_blk["friction"] = p["block_friction"]
        elif realism_tier == "real_stress":
            target_blk["friction"] = C55_REAL_STRESS_BLOCK_FRICTION

        blocks_out = [target_blk]
        placed_xy = [(wx_m, wy_m)]

        # Optional light-green drop bowl placed safely on the opposite Y side inside reachable workspace
        bowl_pos_m = None
        bowl_arm_xy = None
        bowl_size_mm = [96.0, 96.0, 20.0]
        if include_bowl:
            raw_bowl_pos = p.get("bowl_pos_m")
            raw_bowl_arm = p.get("bowl_arm_xy_cmd")
            if isinstance(raw_bowl_pos, (list, tuple)) and len(raw_bowl_pos) >= 2:
                bx, by = round(float(raw_bowl_pos[0]), 4), round(float(raw_bowl_pos[1]), 4)
                bowl_pos_m = [bx, by]
            elif isinstance(raw_bowl_arm, (list, tuple)) and len(raw_bowl_arm) >= 2:
                bax = round(_clamp(raw_bowl_arm[0], 240.0, 325.0), 2)
                bay = round(_clamp(raw_bowl_arm[1], -78.0, 78.0), 2)
                bx, by = _c55_arm_xy_to_world_m(bax, bay, -12.0, arm_scale)
                bowl_pos_m = [bx, by]
                bowl_arm_xy = [bax, bay]
            else:
                picked_bowl = _c55_pick_reachable_bowl(wx_m, wy_m, arm_scale, min_clear_m=0.090, pref_clear_m=0.098)
                min_phys_clear = 0.5 * (bowl_size_mm[0] / 1000.0) + 0.5 * math.hypot(size_mm[0], size_mm[1]) / 1000.0 + 0.004
                if picked_bowl is not None and picked_bowl[2] >= 0.090:
                    bowl_pos_m, bowl_arm_xy = picked_bowl[0], picked_bowl[1]
                elif picked_bowl is not None and picked_bowl[2] >= min_phys_clear:
                    bowl_pos_m, bowl_arm_xy = picked_bowl[0], picked_bowl[1]
                else:
                    # Only reachable if caller explicitly forced a large 50mm block dead-center (Y~0): keep collision-free fallback
                    pref_sign = 1.0 if wy_m <= 0.0 else -1.0
                    bx_fb = round(max(0.18, min(0.26, wx_m + (0.04 if wx_m < 0.21 else -0.03))), 4)
                    by_fb = round(pref_sign * max(0.088, abs(wy_m) + 0.095 if abs(wy_m) < 0.02 else 0.088), 4)
                    bowl_pos_m = [bx_fb, by_fb]
            cfg["targets"] = [
                {
                    "name": "green_bowl",
                    "kind": "bowl",
                    "pos_m": bowl_pos_m,
                    "size_mm": list(bowl_size_mm),
                    "wall_mm": 6.0,
                    "yaw_deg": 0.0,
                    "color": "#8ce09b",
                    "movable": True,
                    "mass": 0.32,
                }
            ]
        else:
            cfg["targets"] = []

        # Optional 1-2 collision-free distractor blocks (center spacing >= 85 mm from target/distractors & >= 102 mm from bowl)
        distractors_meta = []
        if distractor_count > 0:
            used_colors = {bcolor.lower()}
            all_btypes = list(C55_BLOCK_POOL.keys())
            all_colors = list(C55_COLOR_NAMES.values())
            for d_idx in range(distractor_count):
                other_types = [bt for bt in all_btypes if bt != btype]
                d_btype = rng.choice(other_types) if other_types else btype
                d_spec = C55_BLOCK_POOL[d_btype]
                d_size = list(d_spec["size_mm"])
                cand_cols = [c for c in d_spec["colors"] if c.lower() not in used_colors]
                if not cand_cols:
                    cand_cols = [c for c in all_colors if c.lower() not in used_colors]
                d_color = rng.choice(cand_cols) if cand_cols else d_spec["colors"][0]
                d_z_top = max(-20.0, z_phys + float(d_size[2]) / max(1e-6, sz_mm))

                d_placed = None
                # Search inside arm workspace first, then wider visible tabletop FOV so distractor_count<=2 + bowl ALWAYS succeeds
                for rad_lim, y_lim, x_lo, x_hi in (
                    (324.0, 72.0, 240.0, 322.0),
                    (360.0, 102.0, 220.0, 355.0),
                ):
                    for _ in range(300):
                        dcx = rng.uniform(x_lo, x_hi)
                        dcy = rng.uniform(-y_lim, y_lim)
                        if math.hypot(dcx, dcy) > rad_lim:
                            continue
                        dwx, dwy = _c55_arm_xy_to_world_m(dcx, dcy, d_z_top, arm_scale)
                        if any(math.hypot(dwx - px, dwy - py) < 0.088 for px, py in placed_xy):
                            continue
                        if bowl_pos_m is not None and math.hypot(dwx - bowl_pos_m[0], dwy - bowl_pos_m[1]) < 0.095:
                            continue
                        d_placed = (round(dcx, 2), round(dcy, 2), dwx, dwy)
                        break
                    if d_placed is not None:
                        break
                if d_placed is None:
                    # Direct world-space visible tabletop search anchored to arm_scale x_base_m (fully visible in 25-35 deg FPV)
                    xb_m = float(arm_scale.get("x_base_m", 0.241))
                    for _ in range(500):
                        dwx = round(rng.uniform(xb_m - 0.045, xb_m + 0.125), 4)
                        dwy = round(rng.uniform(-0.140, 0.140), 4)
                        if any(math.hypot(dwx - px, dwy - py) < 0.088 for px, py in placed_xy):
                            continue
                        if bowl_pos_m is not None and math.hypot(dwx - bowl_pos_m[0], dwy - bowl_pos_m[1]) < 0.095:
                            continue
                        dcx = round(250.0 + (dwx - xb_m) / max(1e-6, float(arm_scale["sx_mm_per_unit"]) / 1000.0), 2)
                        dcy = round(dwy / max(1e-6, float(arm_scale["sx_mm_per_unit"]) * float(arm_scale["sy_ratio"]) / 1000.0), 2)
                        d_placed = (dcx, dcy, dwx, dwy)
                        break
                if d_placed is not None:
                    dcx, dcy, dwx, dwy = d_placed
                    dyaw = round(rng.uniform(-45.0, 45.0), 2)
                    d_mass = float(d_spec.get("stress_mass", d_spec["mass"])) if realism_tier == "real_stress" else float(d_spec["mass"])
                    d_blk = {
                        "name": f"c55_distractor_{d_idx + 1}_{d_btype}",
                        "size_mm": d_size,
                        "pos_m": [dwx, dwy],
                        "z_m": 0.0,
                        "stack_on": "",
                        "yaw_deg": dyaw,
                        "color": d_color,
                        "roughness": float(d_spec["roughness"]),
                        "mass": d_mass,
                    }
                    if block_finish != "matte":
                        d_blk["finish"] = block_finish
                    if p.get("block_friction") is not None:
                        d_blk["friction"] = p["block_friction"]
                    elif realism_tier == "real_stress":
                        d_blk["friction"] = C55_REAL_STRESS_BLOCK_FRICTION
                    blocks_out.append(d_blk)
                    placed_xy.append((dwx, dwy))
                    used_colors.add(d_color.lower())
                    distractors_meta.append({
                        "name": d_blk["name"],
                        "block_type": d_btype,
                        "size_mm": d_size,
                        "color": d_color,
                        "spawn_arm_xy_cmd": [dcx, dcy],
                        "spawn_world_xy_m": [dwx, dwy],
                        "yaw_deg": dyaw,
                    })

        cfg["blocks"] = blocks_out
        cfg["preset"] = "c55_twin_random_pick"
        cfg["task"] = "c55_twin_random_pick"
        spawn_meta.update({
            "block_type": btype,
            "resolved_edge_zone": resolved_edge_zone,
            "is_ultra_short": bool(spec["is_ultra_short"]),
            "spawn_arm_xy_cmd": [x_cmd, y_cmd],
            "spawn_world_xy_m": [wx_m, wy_m],
            "block_yaw_deg": byaw_deg,
            "block_size_mm": size_mm,
            "block_color": bcolor,
            "distractor_count": len(distractors_meta),
            "distractors": distractors_meta,
            "bowl_pos_m": bowl_pos_m,
            "bowl_arm_xy_cmd": bowl_arm_xy,
            "bowl_size_mm": list(bowl_size_mm) if include_bowl else None,
        })

    norm_cfg = normalize_scene_config(cfg, base=DEFAULT_SCENE_CONFIG)
    return norm_cfg, spawn_meta


# Register exact real-car trial20 3-block desktop replay & yellow50+green30 verification presets into PRESETS
PRESETS["c55_trial20_replay"] = build_c55_trial20_replay_config({"seed": 2026})[0]
PRESETS["c55_yellow50_green30"] = build_c55_yellow50_green30_config({"seed": 2026})[0]
