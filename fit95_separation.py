"""仅对相交的单件首选组合做局部约束拟合，不在这里判断规格证据。"""
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import minimize

from fit95_scene import corners


def footprint(row, published=False):
    xy, angle = row['xy_mm'], row['yaw_deg']
    if published:
        # 与 scene_presets 的 Python round 完全相同，十进制半格处不能换用 np.round。
        xy = [round(float(x)/1000., 4)*1000. for x in xy]
        angle = round(float(angle), 2)
    return corners(xy, np.deg2rad(angle), row['size_mm'])[:4,:2]


def separating_axis(a, b):
    """矩形的四组边法线也是边方向。正值为分离，负值为穿入。"""
    axes = np.vstack([np.diff(q[:3], axis=0) for q in (a,b)])
    axes /= np.linalg.norm(axes, axis=1)[:,None]
    axes = np.vstack((axes, -axes))
    gaps = (b @ axes.T).min(0) - (a @ axes.T).max(0)
    i = np.argmax(gaps)
    return float(gaps[i]), axes[i]


def pair_check(left, right):
    out = dict(indices=[left.index, right.index])
    for prefix, field in [('continuous','footprint'), ('published','rounded_footprint')]:
        a, b = getattr(left,field), getattr(right,field)
        out[prefix+'_gap_mm'] = separating_axis(a,b)[0]
        out[prefix+'_area_mm2'] = float(cv2.intersectConvexConvex(b.astype('f'), a.astype('f'))[0])
    out['area_mm2'] = max(out['continuous_area_mm2'], out['published_area_mm2'])
    out['overlap'] = (out['area_mm2'] > 0 or min(out['continuous_gap_mm'], out['published_gap_mm']) < 0)
    return out


def rounding_radius(size):
    # 单个顶点因坐标和偏航取整可能移动的上界。
    return float(.05*np.sqrt(2) + np.linalg.norm(size[:2])/2*np.deg2rad(.005))


def refit(combo, overlaps, errors, rebuild, max_move_px):
    """固定每对最近的分离轴，联合优化参与冲突件的 XY 和偏航，其他件不动。"""
    by_index = {obj.index:obj for obj in combo}
    moved = sorted({i for pair in overlaps for i in pair['indices']})
    info = dict(initial=overlaps, indices=moved, status='outside_local_range')
    shapes = {i:by_index[i].row['size_mm'] for i in moved}
    radii = {i:rounding_radius(v) for i,v in shapes.items()}
    constraints = []
    for pair in overlaps:
        i,j = pair['indices']
        # 只尝试窄相交。两件周长乘各自顶点取整位移上界，作为局部搜索的面积预算。
        # 这仅限定启动求解的范围，绝不用于放行相交结果。
        limit = sum(2*sum(shapes[k][:2])*radii[k] for k in (i,j))
        if pair['area_mm2'] > limit:
            return None, info
        _, axis = separating_axis(footprint(by_index[i].row),footprint(by_index[j].row))
        constraints.append((i,j,axis))

    # 用弧长缩放角度，使三个优化自由度都按 mm 计。
    scale = np.array([[1.,1.,np.linalg.norm(shapes[i][:2])/2] for i in moved])
    initial = np.array([[*by_index[i].row['xy_mm'], np.deg2rad(by_index[i].row['yaw_deg'])] for i in moved])
    def unpack(delta):
        return dict(zip(moved, initial+delta.reshape(-1,3)/scale))
    def objective(delta):
        r = np.concatenate([errors[i](x) for i,x in unpack(delta).items()])
        return float(r @ r)
    def slack(delta):
        q = {i:corners(x[:2],x[2],shapes[i])[:4,:2] for i,x in unpack(delta).items()}
        # 在固定轴上，右件的每个顶点都必须在左件全部顶点之外。
        return np.concatenate([((q[j]@u)[:,None] - (q[i]@u) - radii[i]-radii[j]).ravel()
                               for i,j,u in constraints])

    start = np.zeros(initial.size)
    run = minimize(objective, start, method='SLSQP', constraints=dict(type='ineq', fun=slack),
                   options=dict(ftol=1.e-9, maxiter=80))
    info.update(status='solver_failed', iterations=run.nit, cost_before_px2=objective(start))
    if not run.success or not np.isfinite(run.x).all():
        return None, info
    info.update(cost_after_px2=float(run.fun), changes=[])
    fixed = by_index.copy()
    for i,x in unpack(run.x).items():
        old = by_index[i]
        try:
            new = rebuild(old,x)
        except (ValueError, FloatingPointError):
            info['status'] = 'invalid_pose'
            return None, info
        shift = np.subtract(new.row['projection'],old.row['projection'])
        motion = float(np.linalg.norm(shift,axis=1).max())
        info['changes'].append(dict(index=i, before_xy_mm=old.row['xy_mm'], after_xy_mm=new.row['xy_mm'],
                                    before_yaw_deg=old.row['yaw_deg'], after_yaw_deg=new.row['yaw_deg'],
                                    max_move_px=motion, before_fit_px=old.row['fit_px'], after_fit_px=new.row['fit_px']))
        if not np.isfinite(motion) or motion > max_move_px:
            info['status'] = 'outside_pixel_range'
            return None, info
        fixed[i] = new
    result = tuple(fixed[item.index] for item in combo)
    info['final'] = [pair_check(a,b) for a,b in combinations(result,2)]
    if any(item['overlap'] for item in info['final']):
        info['status'] = 'still_overlapping'
        return None, info
    info['status'] = 'feasible'
    return result, info
