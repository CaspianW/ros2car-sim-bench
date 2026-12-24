"""Offline cuboid geometry. No default blocks, color lookup or server calls."""
import cv2
import mujoco
import numpy as np
from scipy.optimize import least_squares

from fit95_camera import quad
import model_builder as mb
import scene_presets as scenes


def corners(xy_mm, yaw_rad, size_mm):
    """Clockwise from local (+X,+Y), top then corresponding base."""
    x, y, h = np.asarray(size_mm, float)
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    xy = np.array([[x, y], [x, -y], [-x, -y], [-x, y]]) @ np.array([[c, s], [-s, c]]) / 2
    return np.column_stack([np.tile(xy + xy_mm, (2, 1)), np.repeat([h, 0.], 4)])


def initial_pose(xy):
    dx, dy = (xy[0] - xy[3]) + (xy[1] - xy[2])
    return np.r_[xy.mean(axis=0), np.arctan2(dy, dx)]


def summarize(cam, pose, dims, observed, indices):
    uv = cam.project(corners(pose[:2], pose[2], dims))
    error = np.linalg.norm(uv[indices] - observed, axis=1)
    return dict(size_mm=np.asarray(dims).tolist(), xy_mm=pose[:2].tolist(),
                yaw_deg=float((np.rad2deg(pose[2]) + 180) % 360 - 180),
                corners_px=uv.tolist(), residual_px=error.tolist(),
                rms_px=float(np.sqrt(np.mean(error**2))), camera_source=cam.source)


def known_size(cam, top_px, measured_mm):
    """Fit XY and yaw only. Axis X follows corner 3->0 and Y follows 1->0."""
    top = quad(top_px)
    dims = np.asarray(measured_mm, float)
    if dims.shape != (3,) or not np.isfinite(dims).all() or min(dims) <= 0:
        raise ValueError("three positive measured lengths required")
    guess = initial_pose(cam.intersect(top, dims[2])[:, :2])

    def residual(p):
        return (cam.project(corners(p[:2], p[2], dims)[:4]) - top).ravel()

    fit = least_squares(residual, guess)
    if not fit.success:
        raise ValueError("pose solve did not converge")
    return dict(mode="known-size", status="fitted",
                **summarize(cam, fit.x, dims, top, np.arange(4)))


def scene_for(camera, estimates):
    """Map only explicitly resolved instances. Reject clipping and duplicate geometry."""
    cfg, cam = camera.scene()
    blocks, footprints = [], []
    for row in estimates:
        if row["status"] not in ("fitted", "estimated"):
            raise ValueError("unresolved observation")
        dims = np.asarray(row["size_mm"], float)
        xy = np.asarray(row["xy_mm"], float)
        yaw = float(row["yaw_deg"])
        if (dims.shape != (3,) or xy.shape != (2,) or not np.isfinite(np.r_[xy, dims, yaw]).all()
                or min(dims) < 12 or max(dims) > 220 or max(abs(xy)) > 2200):
            raise ValueError("outside scene limits")
        polygon = corners(xy, np.deg2rad(yaw), dims)[:4, :2].astype('f')
        if any(cv2.intersectConvexConvex(polygon, other)[0] > 0 for other in footprints):
            raise ValueError("overlapping footprints")
        footprints.append(polygon)
        blocks.append(dict(name=f"observed_{len(blocks)}", size_mm=dims.tolist(),
                           pos_m=(xy/1000).tolist(), z_m=0., yaw_deg=yaw,
                           color=row.get("display_color", "#aaaaaa")))
    cfg = scenes.normalize_scene_config({"blocks": blocks, "targets": []}, base=cfg)
    if len(cfg["blocks"]) != len(blocks):
        raise ValueError("instance count changed")
    for raw, used in zip(blocks, cfg["blocks"]):
        for key, tol in (("pos_m", .000051), ("size_mm", .0051), ("yaw_deg", .0051)):
            if not np.allclose(raw[key], used[key], atol=tol, rtol=0):
                raise ValueError("scene changed requested geometry")
    return cfg, cam


def render_masks(cfg):
    """Actual MuJoCo first-person geometry masks, warped once into raw pixels."""
    model = mujoco.MjModel.from_xml_string(mb.build_mjcf(cfg), assets=mb.load_mesh_assets())
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    ci = cfg["camera_intrinsics"]
    wide = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "robot_cam_wide") >= 0
    dx, dy = (mb.DISTORT_OVERSCAN_X, mb.DISTORT_OVERSCAN_Y) if wide else (0, 0)
    with mujoco.Renderer(model, height=480+2*dy, width=640+2*dx) as renderer:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="robot_cam_wide" if wide else "robot_cam")
        labels = renderer.render()
    if wide:
        K = np.array([[ci["fx"], 0, ci["cx"]], [0, ci["fy"], ci["cy"]], [0, 0, 1]])
        pixels = np.indices((480, 640))[::-1].transpose(1, 2, 0).astype(float)
        uv = cv2.undistortPoints(pixels.reshape(-1, 1, 2), K, np.array(ci["dist_coeffs"]), P=K)
        remap = (uv.reshape(480, 640, 2) + [dx, dy]).astype('f')
        labels = cv2.remap(labels.astype('f'), remap, None, cv2.INTER_NEAREST, borderValue=(-1, -1))
    return [(labels[:, :, 0] == model.geom(f"geom_block_{i}").id)
            & (labels[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
            for i in range(len(cfg["blocks"]))]
