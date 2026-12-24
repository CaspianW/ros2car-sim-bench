"""封存之后的静态回放。几何只来自锁文件，没有纸张、车端或规格表。"""
import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

import model_builder as mb
from fit95_r02 import edge_line, load, read_camera, save, sha
from fit95_r02_eval import as_mask, encode, rms
from fit95_r03_lock import order
from fit95_scene import render_masks, scene_for


def geometry(instance, photo, top):
    fit = instance['estimate']
    if fit['decision'] not in ('estimated', 'review_conditional'):
        return None
    # 封存后才取顶面中心颜色。场景接口只接受已有几何的条目，最终判定仍读原锁。
    u, v = np.rint(np.mean(top, axis=0)).astype(int)
    rgb = np.median(photo[v-2:v+3, u-2:u+3, ::-1], axis=(0, 1))
    return dict(status='fitted', display_color='#%02x%02x%02x' % tuple(map(int, rgb)),
                **{field: fit[field] for field in ('size_mm', 'xy_mm', 'yaw_deg')})


def render(cam, blocks):
    cfg, actual = scene_for(cam, blocks)
    for key in ['K', 'D', 'angles', 'center']:
        np.testing.assert_allclose(getattr(cam, key), getattr(actual, key), atol=1.e-9, rtol=0)
    model = mujoco.MjModel.from_xml_string(mb.build_mjcf(cfg), assets=mb.load_mesh_assets())
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    dx, dy = mb.DISTORT_OVERSCAN_X, mb.DISTORT_OVERSCAN_Y
    with mujoco.Renderer(model, height=480+2*dy, width=640+2*dx) as renderer:
        renderer.update_scene(data, camera='robot_cam_wide')
        rgb = renderer.render().copy()
    grid = np.indices((480, 640))[::-1].transpose(1, 2, 0).astype(float)
    xy = cv2.undistortPoints(grid.reshape(-1, 1, 2), cam.K, cam.D, P=cam.K)
    lut = (xy.reshape(480, 640, 2) + [dx, dy]).astype('f')
    bgr = cv2.remap(rgb[:, :, ::-1], lut, None, cv2.INTER_LINEAR)
    cid = model.camera('robot_cam_wide').id
    eye = data.cam_xpos[cid]*1000
    rot = np.diag([1., -1., -1.]) @ data.cam_xmat[cid].reshape(3, 3).T
    np.testing.assert_allclose(eye, cam.center, atol=.01)
    np.testing.assert_allclose(rot, cam.R, atol=2.e-5)
    signs = np.array([[1,1,1],[1,-1,1],[-1,-1,1],[-1,1,1],
                      [1,1,-1],[1,-1,-1],[-1,-1,-1],[-1,1,-1]])
    actuals = []
    for i, row in enumerate(blocks):
        g = model.geom(f'geom_block_{i}')
        mm = g.size*2000
        delta = mm-row['size_mm']
        if np.max(np.abs(delta)) > .016:
            raise ValueError('场景几何偏离锁定输入')
        R = data.geom_xmat[g.id].reshape(3,3)
        center = data.geom_xpos[g.id]*1000
        world = center + (signs*g.size) @ R.T*1000
        uv = cv2.projectPoints((world-eye) @ rot.T, np.zeros(3), np.zeros(3),
                               cam.K, cam.D)[0].reshape(-1, 2)
        actuals.append(dict(size_mm=mm.tolist(), rounding_mm=delta.tolist(), xyz_mm=center.tolist(),
                            yaw_deg=float(np.degrees(np.arctan2(R[1,0], R[0,0]))),
                            bottom_mm=float(world[4,2]), uv=uv.tolist()))
    return cfg, bgr, render_masks(cfg), actuals


def internal_edges(photo, runs, mask):
    # 从手读外轮廓的内部边段独立取证。按预选区段均匀采样，避开角点。
    edge = mask & ~cv2.erode(mask.astype('uint8'), np.ones((3,3),np.uint8)).astype(bool)
    distances = cv2.distanceTransform((~edge).astype('uint8'), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    samples = []
    for a,b in runs:
        line, info = edge_line(photo, a, b)
        pts = np.linspace(a, b, 13)[1:-1]
        pts -= ((pts @ line[:2]+line[2])[:,None]*line[None,:2])
        d = cv2.remap(distances, pts.reshape(-1,1,2).astype('f'), None, cv2.INTER_LINEAR)
        samples.append(dict(raw=info, points_px=pts.tolist(), distance_px=d.ravel().tolist()))
    values = np.concatenate([s['distance_px'] for s in samples])
    return dict(n=len(values), mean_px=float(values.mean()), rms_px=rms(values),
                p90_px=float(np.percentile(values,90)), samples=samples)


def held_errors(instance, obs):
    result = []
    for row in instance['holdout']:
        k = row['slot']
        if k in row['fit'].get('base_indices', []):
            raise ValueError('留出点进入估计')
        predicted = row['predicted']
        target = obs['bottom'][k]
        error = None if predicted is None else float(np.linalg.norm(np.subtract(predicted, target)))
        result.append(dict(slot=k, predicted=predicted, target=target, distance_px=error,
                           status=row['fit']['status']))
    return result


def run(inputs, frozen, out, digest):
    if sha(frozen/'lock.json') != digest:
        raise ValueError('预测锁有变')
    lock = load(frozen/'lock.json')
    for rel, expected in lock['inputs'].items():
        if sha(inputs/rel) != expected:
            raise ValueError(rel)
    src = load(inputs/'source.json')
    img = cv2.imread(str(inputs/src['frame']))
    outline = load(inputs/'outline.json')
    if src['frame_sha256'] != outline['frame_sha256']:
        raise ValueError('轮廓和原图不符')
    observed = order(load(inputs/'points.json'))
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for key in ['R01', 'R02']:
        path = frozen/f'{key}.json'
        if sha(path) != lock['prediction'][key]:
            raise ValueError(key)
        pred = load(path)
        cam = read_camera(pred['camera'])
        display, ids, scores = [], [], {}
        for item, obs in zip(pred['instances'], observed, strict=True):
            name = item['id']
            geom = geometry(item, img, obs['top'])
            scores[name] = dict(decision=item['estimate']['decision'],
                                held_out=held_errors(item, obs), rendered=geom is not None)
            if geom is not None:
                display.append(geom)
                ids.append(name)
        cfg, image, masks, states = render(cam, display)
        encode(out/f'{key}.png', image)
        save(out/f'{key}_scene.json', dict(ids=ids, config=cfg))
        for name, m, state in zip(ids, masks, states, strict=True):
            ref = as_mask(outline['polygons'][name])
            encode(out/f'{key}_{name}.png', m.astype('uint8')*255)
            score = scores[name]
            score.update(state=state, real_xywh=cv2.boundingRect(ref.astype('uint8')),
                         sim_xywh=cv2.boundingRect(m.astype('uint8')),
                         visible_iou=float((ref&m).sum()/(ref|m).sum()),
                         edge=internal_edges(img, outline['boundary_runs'][name], m))
        results[key] = scores
    save(out/'measurements.json', results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['inputs','frozen','out']:
        p.add_argument(name, type=Path)
    p.add_argument('digest')
    run(**vars(p.parse_args()))
