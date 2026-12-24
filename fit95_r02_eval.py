"""同一帧内比较实物轮廓、MuJoCo 分割和回读的几何角点。"""
import cv2
import mujoco
import numpy as np

import model_builder as mb
from fit95_r02 import save
from fit95_scene import render_masks


def encode(path, arr):
    if not cv2.imwrite(str(path), arr):
        raise IOError(path)


def as_mask(poly):
    # 两侧均在 640×480 原始畸变像素中心计数，边界取整后含端点。
    return cv2.fillPoly(np.zeros((480, 640), np.uint8),
                        [np.rint(poly).astype('i')], 1).astype(bool)


def lengths(q):
    return np.linalg.norm(np.roll(q, -1, axis=0)-q, axis=1)


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def compare(uv, mask, sample, outline):
    ref = as_mask(outline)
    if not mask.any() or not ref.any():
        raise ValueError('实例不可见')
    target = cv2.boundingRect(ref.astype('uint8'))
    box = cv2.boundingRect(mask.astype('uint8'))
    wh = np.array(box[2:])
    wh0 = np.array(target[2:])
    ref_top = np.array(sample['top'])
    top = np.linalg.norm(uv[:4]-ref_top, axis=1)
    bot = [None if p is None else float(np.linalg.norm(uv[i+4]-p))
           for i, p in enumerate(sample['bottom'])]
    visible = [x for x in bot if x is not None]
    edges = lengths(uv[:4])
    edges0 = lengths(ref_top)
    m = np.r_[wh, edges]
    t = np.r_[wh0, edges0]
    delta = (m-t)*100/t
    flags = (np.abs(delta) <= 5 + 1.e-9)
    return dict(real_xywh=target, sim_xywh=box,
                real_top_edges_px=edges0.tolist(), sim_top_edges_px=edges.tolist(),
                signed_pct_wh_ab_bc_cd_da=delta.tolist(), pass_5pct=flags.tolist(),
                all_six_pass=bool(flags.all()),
                center_delta_px=(np.subtract(box[:2], target[:2])+(wh-wh0)*.5).tolist(),
                top_error_px=top.tolist(), bottom_error_px=bot, top_rms_px=rms(top),
                bottom_rms_px=rms(visible) if visible else None,
                visible_iou=float((mask & ref).sum()/(mask | ref).sum()),
                real_area_px=int(ref.sum()), sim_area_px=int(mask.sum()))


def render_state(cfg, cam, pose):
    """仅在离线副本加一张不参与碰撞的纸，原 XML 和物理参数不落盘。"""
    xml = mb.build_mjcf(cfg)
    x, y, angle = pose
    paper = (f'<geom name="paper_reference" type="box" size=".030 .076 .000025" '
             f'pos="{x/1000:.9f} {y/1000:.9f} .00005" euler="0 0 {angle:.9f}" '
             'rgba=".99 .99 .99 1" contype="0" conaffinity="0" mass="0"/>')
    xml = xml.replace('<worldbody>', '<worldbody>'+paper, 1)
    model = mujoco.MjModel.from_xml_string(xml, assets=mb.load_mesh_assets())
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    wide = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, 'robot_cam_wide') >= 0
    dx, dy = (mb.DISTORT_OVERSCAN_X, mb.DISTORT_OVERSCAN_Y) if wide else (0, 0)
    name = 'robot_cam_wide' if wide else 'robot_cam'
    with mujoco.Renderer(model, height=480+2*dy, width=640+2*dx) as renderer:
        renderer.update_scene(data, camera=name)
        rgb = renderer.render().copy()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera=name)
        labels = renderer.render()
    if wide:
        grid = np.indices((480, 640))[::-1].transpose(1, 2, 0).astype(float)
        xy = cv2.undistortPoints(grid.reshape(-1, 1, 2), cam.K, cam.D, P=cam.K)
        lut = (xy.reshape(480, 640, 2) + [dx, dy]).astype('f')
        rgb = cv2.remap(rgb, lut, None, cv2.INTER_LINEAR)
        labels = cv2.remap(labels.astype('f'), lut, None, cv2.INTER_NEAREST, borderValue=(-1,-1))
    cid = model.camera(name).id
    cv_rot = np.diag([1., -1., -1.]) @ data.cam_xmat[cid].reshape(3, 3).T
    eye = data.cam_xpos[cid]*1000
    if np.max(abs(eye-cam.center)) > .01 or np.max(abs(cv_rot-cam.R)) > .00002:
        raise AssertionError('相机回读不一致')
    out = []
    # 以 MJCF 真实初始化状态计分，包括侧面、0.4 mm 初始间隙和姿态取整。
    signs = np.array([[1,1,1], [1,-1,1], [-1,-1,1], [-1,1,1],
                      [1,1,-1], [1,-1,-1], [-1,-1,-1], [-1,1,-1]])
    for i, block in enumerate(cfg['blocks']):
        g = model.geom(f'geom_block_{i}')
        if not np.allclose(2000*g.size, block['size_mm'], atol=.011):
            raise AssertionError('尺寸被改写')
        world = (data.geom_xpos[g.id] + (signs*g.size) @ data.geom_xmat[g.id].reshape(3,3).T)*1000
        camera_points = (world-eye) @ cv_rot.T
        uv = cv2.projectPoints(camera_points, np.zeros(3), np.zeros(3), cam.K, cam.D)[0].reshape(-1,2)
        mask = (labels[:, :, 0] == g.id) & (labels[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        out.append((uv, mask, world))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), out


def evaluate(path, cfg, cam, paper_pose, estimates, samples, outlines, old=None):
    path.mkdir(parents=True, exist_ok=False)
    bgr, measured = render_state(cfg, cam, paper_pose)
    encode(path/'first_view.png', bgr)
    save(path/'scene.json', cfg)
    scores = []
    scoring_masks = render_masks(cfg)
    for i, (row, actual, sample, outline) in enumerate(zip(
            estimates, measured, samples, outlines, strict=True)):
        uv, display_mask, xyz = actual
        mask = scoring_masks[i]
        if old is not None and not np.array_equal(
                mask, cv2.imread(str(old/f'mask{i}.png'), 0)>0):
            raise AssertionError('与封存掩膜不符')
        score = compare(uv, mask, sample, outline)
        score.update(display_mask_changed_px=int(np.sum(mask != display_mask)),
                     name=sample['name'], xyz_mm=xyz.tolist(), rendered_px=uv.tolist(),
                     solver=row, initial_bottom_mm=float(xyz[4, 2]),
                     ideal_to_render_max_px=float(np.linalg.norm(
                         uv-row['corners_px'], axis=1).max()))
        scores.append(score)
        encode(path/f'mask{i}.png', mask.astype('uint8')*255)
        encode(path/f'real{i}.png', as_mask(outline).astype('uint8')*255)
    save(path/'metrics.json', scores)
    return scores
