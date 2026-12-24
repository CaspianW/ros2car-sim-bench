"""离线联合标定。锁定 K、D、偏航和光心水平位置，不改腕部或预设。"""
import csv
from dataclasses import replace

import cv2
import numpy as np
from scipy.optimize import least_squares

from fit95_r02 import load
from fit95_scene import corners, initial_pose, summarize


def camera_at(cam, param, source):
    h, pitch, roll = param
    return replace(cam, center=np.r_[cam.center[:2], h],
                   angles=np.array([pitch, cam.angles[1], roll]), source=source)


def params(cam):
    return np.array([cam.center[2], cam.angles[0], cam.angles[2]])


def paper_observations(folder):
    old = load(folder/'R01/paper_corners.json')
    new = load(folder/'labels/paper_corners.json')
    if old['size_mm'] != [152, 60] or new['size_mm'] != old['size_mm']:
        raise ValueError('参考物规格不匹配')
    if new['corners_px'][1] is not None:
        raise ValueError('R02 右上角必须保持未观测')
    runs = {}
    with (folder/'labels/paper_edges.csv').open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            if row['scene'] != 'R02' or row['frame'] != 'f001':
                raise ValueError('边线帧号不符')
            k = ('AB_far', 'BC_right', 'CD_near', 'DA_left').index(row['edge'])
            runs.setdefault((k, int(row['run'])), []).append(
                [float(row['u_px']), float(row['v_px'])])
    return [(old['corners_px'], {}), (new['corners_px'], runs)]


def ideal(cam, points):
    uv = np.array(points, float).reshape(-1, 1, 2)
    return cv2.undistortPoints(uv, cam.K, cam.D, P=cam.K).reshape(-1, 2)


def paper_world(pose):
    # A→B 为长边，A→D 为短边。
    return corners(pose[:2], pose[2], [60, 152, 0])[:4]


def paper_seed(cam, pts):
    ids = [i for i, pt in enumerate(pts) if pt is not None]
    if len(ids) < 3:
        raise ValueError('初值需要三个可见角')
    table = cam.intersect([pts[i] for i in ids])[:, :2]
    local = paper_world([0, 0, 0])[ids, :2]
    u, _, vt = np.linalg.svd((local-local.mean(0)).T @ (table-table.mean(0)))
    rot = u @ vt
    if np.linalg.det(rot) <= 0:
        raise ValueError('纸角顺序不一致')
    return np.r_[table.mean(0) - local.mean(0) @ rot, np.arctan2(rot[0, 1], rot[0, 0])]


def paper_residual(cam, pose, sheet):
    pts, runs = sheet
    uv = cam.project(paper_world(pose))
    visible = [uv[i]-pt for i, pt in enumerate(pts) if pt is not None]
    edges = {}
    plane = ideal(cam, uv)
    for (k, run), segment in runs.items():
        x, y = plane[(k+1) % 4]-plane[k]
        normal = np.array([-y, x])/np.hypot(x, y)
        # 只计算实际可见采样点到同一实体边的距离，不插值遮挡区域。
        edges[(k, run)] = (ideal(cam, segment)-plane[k]) @ normal
    return np.array(visible), edges


def sheet_loss(cam, pose, sheet):
    points, edges = paper_residual(cam, pose, sheet)
    terms = [points.ravel()/2]
    for k in range(4):
        groups = [v for (side, _), v in edges.items() if side == k]
        # 同一条边上密集采样高度相关，整条边按两个独立标量计权。
        if groups:
            a = np.concatenate(groups)
            terms.append(a * np.sqrt(2/len(a))/2)
    return np.concatenate(terms)


def fixed_sheet(cam, sheet):
    sol = least_squares(lambda v: sheet_loss(cam, v, sheet),
                        paper_seed(cam, sheet[0]), loss='soft_l1', x_scale='jac')
    if not sol.success:
        raise ValueError(sol.message)
    return sol.x


def paper_report(cam, pose, sheet):
    observed, runs = sheet
    diff, errors = paper_residual(cam, pose, sheet)
    uv = cam.project(paper_world(pose))
    distances = [None if p is None else float(np.linalg.norm(uv[i]-p))
                 for i, p in enumerate(observed)]
    edge = {f'{i}.{n}': dict(n=len(v), rms=float(np.sqrt(np.mean(v**2))),
                             max_abs=float(np.max(np.abs(v)))) for (i, n), v in errors.items()}
    out = dict(pose_mm_rad=pose.tolist(), observed=observed, predicted_px=uv.tolist(),
               corner_errors_px=distances, visible_corner_rms_px=float(np.sqrt((diff**2).sum()/len(diff))),
               edge_undistorted_px=edge)
    if errors:
        out['point_line_rms_px'] = float(np.sqrt(np.mean(np.concatenate(list(errors.values()))**2)))
        # 固定相机，逐段删除只用于检查 B 点外推敏感性。
        subset = [cam.project(paper_world(fixed_sheet(cam, (observed, {
            j: v for j, v in runs.items() if j != key}))))[1] for key in runs]
        out['B_leave_run_out_range_px'] = np.array([np.min(subset, 0), np.max(subset, 0)]).tolist()
    return out


def training_points(folder):
    spec = load(folder/'R01/blocks_visual_annotation.json')
    base = load(folder/'pixels_R01.json')
    new = load(folder/'labels/blocks_visual_annotation.json')
    rows = []
    for scene, labels in [('R01', spec), ('R02', new)]:
        for i, (s, row) in enumerate(zip(spec, labels, strict=True)):
            if row['name'] != s['name'] or row['size_mm'] != s['size_mm']:
                raise ValueError('实测规格与实例不匹配')
            top = row['top_corners_px']
            bottom = base[i]['bottom'] if scene == 'R01' else row['bottom_corners_px']
            ids = [k for k, pt in enumerate(top+bottom) if pt is not None]
            xyz = np.array([(top+bottom)[k] for k in ids])
            rows.append(dict(scene=scene, dims=s['size_mm'], top=top, bottom=bottom,
                             ids=ids, points=xyz, name=s['name']))
    return rows


def joint(cam, sheets, rows=()):
    """只调 H、俯仰、滚转。每张纸和每个积木有独立平移与平面角。"""
    guesses = [params(cam)] + [paper_seed(cam, s[0]) for s in sheets]
    for row in rows:
        guesses.append(initial_pose(cam.intersect(row['top'], row['dims'][2])[:, :2]))
    n = 1 + len(sheets)

    def residual(v):
        p = v.reshape(-1, 3)
        candidate = camera_at(cam, p[0], 'training')
        terms = [sheet_loss(candidate, q, sheet) for q, sheet in zip(p[1:n], sheets)]
        for q, row in zip(p[n:], rows, strict=True):
            uv = candidate.project(corners(q[:2], q[2], row['dims'])[row['ids']])
            sigma = np.where(np.array(row['ids'])[:, None] < 4, 2., 3.)
            terms.append(((uv-row['points'])/sigma).ravel())
        return np.concatenate(terms)

    initial = np.concatenate(guesses)
    bounds = (np.r_[80, 10, -14, np.full(len(initial)-3, -np.inf)],
              np.r_[220, 55, 14, np.full(len(initial)-3, np.inf)])
    sol = least_squares(residual, initial, x_scale='jac', loss='soft_l1', bounds=bounds)
    if not sol.success or np.linalg.matrix_rank(sol.jac) < len(initial):
        raise ValueError('联合拟合未收敛或欠约束')
    p = sol.x.reshape(-1, 3)
    fit = camera_at(cam, p[0], 'R01+R02 training' if rows else 'paper only training')
    effective = fit.scene()[1]
    poses = [dict(status='fitted', mode='joint-training',
                  **summarize(effective, q, r['dims'], r['points'], r['ids']))
             for q, r in zip(p[n:], rows, strict=True)]
    return effective, poses, dict(unrounded=p[0].tolist(), effective=params(effective).tolist(),
                                  paper_poses=p[1:n].tolist(), cost=float(sol.cost),
                                  evaluations=sol.nfev, optimality=float(sol.optimality))
