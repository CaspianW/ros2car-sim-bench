"""Unknown-size mode for a single upright cuboid resting on the table.

Inputs are labeled image features only. No color, catalog, name, object
dimensions or gripper commands enter this estimator. Axis order follows
fit95_scene.corners. A missing or occluded base point is None.
"""
import numpy as np
from scipy.optimize import least_squares

from fit95_camera import quad
from fit95_scene import corners, initial_pose, summarize


def estimate(camera, top_px, bottom_px, *, sigma_px=2.):
    """Report local uncertainty conditional on exact calibration and pixel noise.

    The top alone admits a continuum of similar solids. A paired ground
    corner fixes scale, a second pair can check the first. Single-pair
    estimates and inconsistent landmarks are retained only for review.
    """
    out = dict(mode="blind-size", status="unobservable", confidence="none")

    def reject(reason):
        return dict(out, reason=reason)

    if camera is None:
        return reject("missing_table_calibration")
    if not np.isfinite(sigma_px) or sigma_px <= 0:
        raise ValueError("positive pixel noise required")
    try:
        top = quad(top_px)
    except (TypeError, ValueError):
        return reject("missing_clipped_or_degenerate_top")
    if not isinstance(bottom_px, (tuple, list)) or len(bottom_px) != 4:
        return reject("four_base_slots_required")
    slots = [i for i, item in enumerate(bottom_px) if item is not None]
    out.update(base_indices=slots, camera_source=camera.source, sigma_px=float(sigma_px))
    if not slots:
        return reject("top_only_scale_ambiguous")
    try:
        base = np.asarray([bottom_px[i] for i in slots], float)
    except (TypeError, ValueError):
        return reject("invalid_base_points")
    if (base.shape != (len(slots), 2) or not np.isfinite(base).all()
            or (base < 0).any() or (base >= [640, 480]).any()):
        return reject("invalid_base_points")

    # Ray intersection with z=h is table_xy + h * ray_xy / ray_z.
    try:
        table = camera.intersect(top)[:, :2]
        feet = camera.intersect(base)[:, :2]
    except ValueError:
        return reject("rays_miss_plane")
    rays = camera.rays(top)
    slopes = rays[:, :2] / rays[:, 2:]
    g = slopes[slots]
    denom = np.sum(g*g, axis=1)
    if min(denom) < 1e-10:
        return reject("vertical_ray")
    heights = np.sum((feet - table[slots])*g, axis=1) / denom
    out["pair_heights_mm"] = heights.tolist()
    h = float(np.median(heights))
    if min(heights) <= 0 or max(heights) >= camera.center[2]:
        return reject("invalid_vertical_correspondence")
    xy = table + h*slopes
    edges = np.linalg.norm(xy - np.roll(xy, 1, axis=0), axis=1)
    guess = np.r_[initial_pose(xy), edges[::2].mean(), edges[1::2].mean(), h]
    idx = np.r_[np.arange(4), np.array(slots)+4]
    observed = np.vstack([top, base])

    def residual(v):
        predicted = camera.project(corners(v[:2], v[2], v[3:])[idx])
        return (predicted - observed).ravel()

    try:
        fit = least_squares(residual, guess, x_scale="jac", bounds=(
            [-np.inf]*3 + [0.]*3, [np.inf]*5 + [camera.center[2]]))
    except ValueError:
        return reject("infeasible_projection")
    if not fit.success or np.linalg.matrix_rank(fit.jac) < 6:
        return reject("rank_deficient_fit")
    # Local linearized covariance. Do not infer calibration accuracy from this.
    inv = np.linalg.pinv(fit.jac)
    sd = np.linalg.norm(inv[3:], axis=1) * sigma_px
    dims = fit.x[3:]
    result = summarize(camera, fit.x, dims, observed, idx)
    reasons = []
    if len(slots) == 1:
        reasons.append("single_base_point")
    if result["rms_px"] > 3 or max(result["residual_px"]) > 3*sigma_px:
        reasons.append("inconsistent_keypoints")
    if max(sd / dims) > .05:
        reasons.append("pixel_uncertainty_over_5pct")
    if min(dims) < 12 or max(dims) > 220:
        reasons.append("outside_scene_limits")
    out.update(result)
    out.update(status="review" if reasons else "estimated",
               confidence="low" if reasons else "conditional",
               reason=reasons, conditional_std_mm=sd.tolist())
    return out
