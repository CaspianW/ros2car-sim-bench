"""Offline camera contract. Millimetres in car axes, distorted OpenCV pixels.

The car is stationary at the origin on z=0. A paper rectangle determines
height and the plane normal, not the car's horizontal origin or heading.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

import model_builder as mb
import scene_presets as scenes


def quad(points):
    p = np.asarray(points, dtype=float)
    if (p.shape != (4, 2) or not np.isfinite(p).all()
            or (p < 0).any() or (p >= [640, 480]).any()
            or not cv2.isContourConvex(p.astype('f'))
            or cv2.contourArea(p.astype('f'), oriented=True) <= 1):
        raise ValueError("expected four distinct, visible, clockwise corners")
    return p


@dataclass
class Camera:
    K: np.ndarray
    D: np.ndarray
    center: np.ndarray
    angles: np.ndarray  # pitch, yaw, roll
    source: str

    @classmethod
    def from_profile(cls, profile, *, height_mm, source):
        cam = profile["camera"]
        K = np.asarray(cam["K"], float)
        D = np.asarray(cam["D"], float)
        if (list(cam["image_wh"]) != [640, 480] or K.shape != (3, 3)
                or K[0, 1] or K[1, 0] or not np.array_equal(K[2], [0, 0, 1])
                or min(K[0, 0], K[1, 1]) <= 0 or D.shape not in ((4,), (5,))):
            raise ValueError("expected 640x480 pinhole K and OpenCV D4/D5")
        if not cam.get("apply_lens_distortion", True):
            D = np.zeros_like(D)
        angles = np.array([profile[f"camera_{k}_deg"] for k in ("pitch", "yaw", "roll")], float)
        center = np.array(mb.C55_CAM_POS_LOCAL) * 1000
        center[2] = height_mm
        if not source or center[2] <= 0 or not np.isfinite(np.r_[K.ravel(), D, center, angles]).all():
            raise ValueError("finite calibration and explicit table height source required")
        return cls(K, D, center, angles, source)

    @property
    def R(self):
        return mb.camera_cv_rot_from_rpy(*self.angles)

    def project(self, xyz_mm):
        xyz = (np.asarray(xyz_mm, float).reshape(-1, 3) - self.center) @ self.R.T
        if not np.isfinite(xyz).all() or np.any(xyz[:, 2] <= 0):
            raise ValueError("invalid camera depth")
        z = np.zeros(3)
        return cv2.projectPoints(xyz, z, z, self.K, self.D)[0].reshape(-1, 2)

    def rays(self, uv):
        points = np.asarray(uv, float).reshape(-1, 1, 2)
        xy = cv2.undistortPoints(points, self.K, self.D).reshape(-1, 2)
        return np.column_stack([xy, np.ones(len(xy))]) @ self.R

    def intersect(self, uv, height_mm=0.):
        rays = self.rays(uv)
        if np.any(rays[:, 2] >= -1e-6) or not 0 <= height_mm < self.center[2]:
            raise ValueError("no forward intersection with support plane")
        return self.center + rays * ((height_mm - self.center[2]) / rays[:, 2:])

    def scene(self):
        """Return config and effective camera, including existing preset rounding."""
        p, y, r = self.angles
        cfg, _ = scenes.build_c55_random_pick_config(dict(
            seed=2026, empty_table=True, camera_pitch_deg=p,
            camera_yaw_deg=y, camera_roll_deg=r))
        intr = dict(image_wh=[640, 480], fx=self.K[0, 0], fy=self.K[1, 1],
                    cx=self.K[0, 2], cy=self.K[1, 2], dist_coeffs=self.D.tolist(),
                    apply_lens_distortion=bool(np.any(self.D)))
        origin = np.array(mb.CAM_POS_LOCAL) * 1000
        cfg = scenes.normalize_scene_config(dict(
            camera_intrinsics=intr, camera_offset_mm=(self.center-origin).tolist()), base=cfg)
        ci = cfg["camera_intrinsics"]
        K = np.array([[ci["fx"], 0, ci["cx"]], [0, ci["fy"], ci["cy"]], [0, 0, 1]])
        actual = Camera(K, np.array(ci["dist_coeffs"]), origin + cfg["camera_offset_mm"],
                        np.array([cfg[f"camera_{k}_deg"] for k in ("pitch", "yaw", "roll")]),
                        self.source)
        for requested, used, tol in ((self.center, actual.center, .00051),
                                     (self.angles, actual.angles, .00501),
                                     (self.K, K, 5.1e-7), (self.D, actual.D, 5.1e-7)):
            if not np.allclose(requested, used, atol=tol, rtol=0):
                raise ValueError("camera clipped by scene limits")
        return cfg, actual

    def plane_candidates(self, corners, size_mm):
        """IPPE hypotheses, in order of reprojection RMS. No automatic selection.

        Paper frame +x goes along 0->1, +y opposite 0->3, +z up. Fix
        the yaw parameter at its profile value. Recover tilt from the normal.
        """
        uv = quad(corners)
        a, b = size_mm
        if not np.isfinite(size_mm).all() or min(a, b) <= 0:
            raise ValueError("positive paper dimensions required")
        xyz = np.array([[0, 0, 0], [a, 0, 0], [a, -b, 0], [0, -b, 0]], float)
        _, rv, tv, _ = cv2.solvePnPGeneric(xyz, uv, self.K, self.D, flags=cv2.SOLVEPNP_IPPE)
        results = []
        pitch, yaw, roll = self.angles
        for r, t in zip(rv, tv):
            rot = cv2.Rodrigues(r)[0]
            height = float((-rot.T @ t.ravel())[2])
            if height <= 0 or np.min((xyz @ rot.T + t.ravel())[:, 2]) <= 0:
                continue
            def normal_error(x):
                return mb.camera_cv_rot_from_rpy(x[0], yaw, x[1])[:, 2] - rot[:, 2]
            fit = least_squares(normal_error, [pitch, roll])
            if np.linalg.norm(fit.fun) > 1e-6:
                continue
            proj = cv2.projectPoints(xyz, r, t, self.K, self.D)[0].reshape(-1, 2)
            rms = float(np.sqrt(np.mean(np.sum((proj - uv)**2, axis=1))))
            results.append(dict(height_mm=height, pitch_deg=float(fit.x[0]),
                                yaw_deg=float(yaw), roll_deg=float(fit.x[1]), rms_px=rms))
        return sorted(results, key=lambda row: row["rms_px"])
