"""规格枚举和首视角深度检查。求解器只接收像素和几何约束。"""
from dataclasses import dataclass
from itertools import islice, product
from math import prod

import cv2
import numpy as np
from scipy.optimize import least_squares

from fit95_estimate import estimate
from fit95_separation import footprint, pair_check, refit
from fit95_scene import corners, known_size

SIZES = ((30, 30, 30), (40, 40, 20), (40, 40, 40))
# 以手读顶角约 2 px 的误差为参考。这些是复核提示，非概率或验收阈值。
GAP_PX = 2.
MAX_FIT_PX = 4.
MAX_SEARCH = 729


@dataclass
class Proposal:
    index: int
    label: str
    row: dict
    footprint: np.ndarray
    rounded_footprint: np.ndarray
    depth: np.ndarray
    outside_top: np.ndarray
    region: tuple
    observed: np.ndarray


def segment_distance(samples, a, b):
    v = b-a
    t = np.clip((samples-a) @ v / max(v @ v, 1.e-12), 0, 1)
    return samples - (a + t[:, None]*v)


def pose_errors(cam, dims, top, bottom, sides):
    bases = [i for i, v in enumerate(bottom) if v is not None]
    runs = [(i, np.array(seq)) for i, seq in enumerate(sides) if seq is not None]

    def residual(pose):
        uv = cam.project(corners(pose[:2], pose[2], dims))
        items = [(uv[:4]-top).ravel()]
        # 底角约 3 px，顶角约 2 px。每条竖边按两个端点计权。
        for j in bases:
            items.append((uv[j+4]-bottom[j])*(2/3))
        for j, pts in runs:
            d = segment_distance(pts, uv[j], uv[j+4])
            items.append(d.ravel() * np.sqrt(2/len(pts)) * (2/3))
        return np.concatenate(items)

    return residual, bases, runs


def build_pose(cam, dims, top, bottom, sides, pose=None):
    residual, bases, runs = pose_errors(cam, dims, top, bottom, sides)
    if pose is None:
        seed = known_size(cam, top, dims)
        pose = np.r_[seed['xy_mm'], np.deg2rad(seed['yaw_deg'])]
        if bases or runs:
            fit = least_squares(residual, pose, x_scale='jac', loss='soft_l1', f_scale=2.)
            if not fit.success:
                raise ValueError('位姿不收敛')
            pose = fit.x
    xyz = corners(pose[:2], pose[2], dims)
    uv = cam.project(xyz)
    obs = np.vstack([top]+[bottom[j] for j in bases]+[a for _,a in runs])
    dist = np.linalg.norm(uv[:4]-top, axis=1).tolist()
    base = [None]*4
    side = [None]*4
    for j in bases:
        base[j] = float(np.linalg.norm(uv[j+4]-bottom[j]))
    for j, pts in runs:
        d = segment_distance(pts, uv[j], uv[j+4])
        side[j] = float(np.sqrt(np.mean(np.sum(d*d, axis=1))))
    # 保留未截断的几何残差。底边定位弱时不允许用顶面小残差掩盖冲突。
    cost = float(np.linalg.norm(residual(pose))/np.sqrt(4+len(bases)+2*len(runs)))
    return dict(size_mm=list(dims), xy_mm=pose[:2].tolist(), yaw_deg=float(np.degrees(pose[2])),
                fit_px=cost, top_rms_px=float(np.sqrt(np.mean(np.square(dist)))),
                fit_top_px=dist, fit_bottom_px=base, fit_side_rms_px=side,
                projection=uv.tolist()), xyz, obs


def raster(cam, rays, row):
    """在畸变像素的反投影射线上求长方体的首个交点，保留真实遮挡顺序。"""
    uv = np.array(row['projection'])
    left, up = np.maximum(np.floor(uv.min(0)).astype(int)-4, 0)
    right, down = np.minimum(np.ceil(uv.max(0)).astype(int)+5, [640,480])
    r = rays[up:down,left:right]
    a = np.deg2rad(row['yaw_deg'])
    c, s = np.cos(a), np.sin(a)
    rotation = np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    half = np.array(row['size_mm'])/2
    origin = (cam.center-np.r_[row['xy_mm'],half[2]]) @ rotation
    direction = r @ rotation
    direction[abs(direction)<1.e-12] = 1.e-12
    near = (-half-origin)/direction
    far = (half-origin)/direction
    enter = np.minimum(near,far).max(axis=2)
    leave = np.maximum(near,far).min(axis=2)
    depth = np.where((enter>0)&(leave>=enter), enter, np.inf).astype('f')
    top = cv2.fillConvexPoly(np.zeros(depth.shape, np.uint8),
                             np.rint(uv[:4]-[left,up]).astype('i'), 1)
    outside = cv2.dilate(top,np.ones((7,7),np.uint8)) == 0
    return depth, outside, (slice(up,down),slice(left,right))


def image_distances(image):
    if image is None:
        return None
    # 只用各通道的局部梯度，不判断颜色类别。
    edges = cv2.Canny(cv2.GaussianBlur(image,(3,3),0), 32, 80, L2gradient=True)
    return cv2.distanceTransform(255-edges,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)


def proposal(cam, rays, k, label, dims, obs, pose=None):
    row, xyz, samples = build_pose(cam, dims, obs['top'], obs['bottom'], obs['sides'], pose)
    if max(abs(v) for v in row['xy_mm']) > 2200:
        raise ValueError('超出场景坐标范围')
    depth, outside, region = raster(cam, rays, row)
    if not np.isfinite(depth).any():
        raise ValueError('无可见投影')
    return Proposal(k,label,row,xyz[:4,:2],footprint(row,True),
                    depth,outside,region,samples)


def candidates(cam, rays, k, obs):
    options, invalid = [], []
    for i, dims in enumerate(SIZES):
        label = 'ABC'[i]
        try:
            options.append(proposal(cam,rays,k,label,dims,obs))
        except (ValueError, FloatingPointError) as exc:
            invalid.append(dict(label=label, size_mm=dims, reason=str(exc)))
    return options, invalid


def conflict(a,b):
    return pair_check(b,a)['area_mm2']


def visibility(items, distances):
    # 以最近可见面分配实例。仅用未被遮挡且不贴近顶面和遮挡物的外缘验证侧面。
    depth = np.full((480,640),np.inf,'f')
    owner = np.full((480,640),-1,np.int32)
    for obj in items:
        here = depth[obj.region]
        win = obj.depth < here
        here[win] = obj.depth[win]
        owner[obj.region][win] = obj.index
    stats = {}
    for obj in items:
        own = owner[obj.region]
        vis = own == obj.index
        valid = np.isfinite(obj.depth)
        hidden = valid & ~vis
        ids, counts = np.unique(own[hidden],return_counts=True)
        above = {int(k):int(v) for k,v in zip(ids,counts)}
        rim = vis & ~(cv2.erode(vis.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool))
        pure = rim & obj.outside_top & (cv2.dilate(hidden.astype('uint8'),np.ones((5,5),np.uint8))==0)
        pts = np.rint(obj.observed).astype(int)
        pts = np.clip(pts,[0,0],[639,479])
        wrongly_hidden = 0
        for x,y in pts:
            patch = owner[max(y-3,0):y+4,max(x-3,0):x+4]
            if not (patch==obj.index).any() and (patch>=0).all():
                wrongly_hidden += 1
        edge_cost, support = None, None
        if distances is not None and rim.any():
            dist = distances[obj.region]
            edge_cost = float(np.minimum(dist[rim],8).mean())
            if pure.any():
                support = float(np.mean(dist[pure]<=2))
        ratio = float(hidden.sum()/valid.sum())
        penalty = 6*wrongly_hidden/len(pts) + (0.6*edge_cost if edge_cost is not None else 0.)
        if not vis.any():
            penalty += 20.
        stats[obj.index] = dict(occluded_pixels_by_index=above, hidden_fraction=ratio,
                                hidden_markers=wrongly_hidden, edge_cost_px=edge_cost,
                                non_top_edge_px=int(pure.sum()), side_support=support,
                                contribution_px=obj.row['fit_px']+penalty)
    return stats


def direct_evidence(obs):
    # 竖棱上的点若都紧挨顶角，则不能当成独立的侧面证据。
    for top, bottom, side in zip(obs['top'],obs['bottom'],obs['sides'],strict=True):
        samples = ([] if bottom is None else [bottom]) + (side or [])
        if any(np.linalg.norm(np.subtract(point,top)) > 2*GAP_PX for point in samples):
            return True
    return False


def image_supported(stats):
    return stats['non_top_edge_px'] >= 12 and (stats['side_support'] or 0.) >= .4


def neighbor_evidence(obs, choices, winners, win):
    """单件排序仅用标注几何。检查把该件换回首选会与哪些全场候选相交。"""
    local = choices[0] if choices else None
    bottoms = [j for j, p in enumerate(obs['bottom']) if p is not None]
    reach = [max(float(np.linalg.norm(np.subtract(p, top))) for p in side) if side else 0.
             for top, side in zip(obs['top'], obs['sides'])]
    gap = choices[1].row['fit_px'] - local.row['fit_px'] if len(choices) > 1 else None
    evidence = dict(independent=local.label if local else None, independent_gap_px=gap,
                    joint=win['label'] if win else None,
                    bottom_indices=bottoms, side_reach_px=reach, conflicts=[],
                    conflict_review=False, suggested_bottom=None,
                    image_supported=image_supported(win['visibility']) if win else False)
    if not win or local.label == win['label']:
        return evidence

    for peer in winners:
        if peer.index == local.index:
            continue
        # 与枚举时保持相同的凸多边形参数顺序，包括场景坐标取整后的复查。
        pair = pair_check(local, peer) if peer.index > local.index else pair_check(peer, local)
        if pair['overlap']:
            evidence['conflicts'].append(dict(index=peer.index, label=peer.label, **pair))
    # 短竖棱可以同时落在两种规格上。比较同一棱对两种规格的区分能力。
    advantage = [a-b if a is not None else None for a, b in
                 zip(local.row['fit_side_rms_px'], win['fit_side_rms_px'])]
    side_favors_joint = any(r > 2*GAP_PX and v is not None and v >= GAP_PX
                            for r, v in zip(reach, advantage))
    loss = win['fit_px'] - local.row['fit_px']
    evidence.update(fit_loss_px=loss, side_advantage_px=advantage, side_favors_joint=side_favors_joint)
    # 底角按同一索引逐点比较。补充更多侧棱不能抵消该点与替代规格的矛盾。
    comparisons = [dict(index=j, independent_px=local.row['fit_bottom_px'][j],
                        joint_px=win['fit_bottom_px'][j]) for j in bottoms]
    contrary = [p for p in comparisons if p['joint_px'] > MAX_FIT_PX
                and p['joint_px'] - p['independent_px'] >= GAP_PX]
    # 轮廓附近有边并不证明改选后的高度。仍允许有区分力的竖棱支持改选。
    evidence.update(bottom_comparison=comparisons, contrary_bottom=[p['index'] for p in contrary])
    evidence['conflict_review'] = bool(evidence['conflicts'] and
                                       (contrary or (not bottoms and not side_favors_joint)))
    if evidence['conflict_review'] and contrary:
        evidence['suggested_bottom'] = max(contrary, key=lambda p:p['joint_px'])['index']
    elif evidence['conflict_review']:
        # 优先补已看见的竖棱。没有竖棱时建议从最靠近画面下方的顶角检查。
        evidence['suggested_bottom'] = max(range(4), key=lambda j: (reach[j], obs['top'][j][1]))
    return evidence


def assess(fit, gap, stats, direct, incomplete=False):
    reasons = []
    if incomplete:
        reasons.append('搜索截断，未证实全局最优')
    if fit > MAX_FIT_PX:
        reasons.append('几何残差较大')
    if gap is not None and gap < GAP_PX:
        reasons.append('候选并列或分差不足')
    if stats['hidden_markers'] or stats['hidden_fraction'] >= 1:
        reasons.append('可见标注与前后遮挡冲突')
    if not direct and not image_supported(stats):
        reasons.append('缺少可靠底角或侧面证据')
    return reasons


def solve(cam, observations, image):
    if not observations:
        return [], dict(combinations=0, evaluated=0, rejected_overlap=0, ranked=[])
    grid = np.indices((480,640))[::-1].transpose(1,2,0)
    rays = cam.rays(grid).reshape(480,640,3)
    options, invalid = zip(*(candidates(cam,rays,i,o) for i,o in enumerate(observations)))
    for choices in options:
        choices.sort(key=lambda x:x.row['fit_px'])
    active = [choices for choices in options if choices]
    total = prod(map(len,active)) if active else 0
    distances = image_distances(image)
    ranked, rejected = [], []
    checks = {}
    repair = None
    for n,combo in enumerate(islice(product(*active), min(MAX_SEARCH,total))):
        overlaps = []
        for j,obj in enumerate(combo):
            for other in combo[:j]:
                key = (other.index,other.label,obj.index,obj.label)
                if key not in checks:
                    checks[key] = pair_check(other,obj)
                if checks[key]['overlap']:
                    overlaps.append(checks[key])
        code = ''.join(c.label for c in combo)
        # 只重拟合每件单独首选组成的第一组。原有候选留给其他组合，不共享修正后的位姿。
        if n == 0 and overlaps and total <= MAX_SEARCH:
            def rebuild(item,pose):
                return proposal(cam,rays,item.index,item.label,item.row['size_mm'],observations[item.index],pose)
            residuals = {p.index:pose_errors(cam,p.row['size_mm'],observations[p.index]['top'],
                                        observations[p.index]['bottom'],observations[p.index]['sides'])[0]
                      for p in combo}
            fixed, repair = refit(combo,overlaps,residuals,rebuild,GAP_PX)
            repair['code'] = code
            if fixed:
                combo, overlaps = fixed, []
        if overlaps:
            rejected.append(dict(code=code, overlap=overlaps))
            continue
        stats = visibility(combo,distances)
        cost = sum(s['contribution_px'] for s in stats.values())
        ranked.append(dict(code=code, score_px=cost, stats=stats,
                           poses={obj.index:obj for obj in combo},
                           labels={obj.index:obj.label for obj in combo}))
    ranked.sort(key=lambda item:item['score_px'])
    best = ranked[0] if ranked else None
    winners = list(best['poses'].values()) if best else []
    incomplete = total>MAX_SEARCH
    search = dict(combinations=total, evaluated=len(ranked)+len(rejected), refit=repair,
                  exhaustive=not incomplete, rejected_overlap=len(rejected), conflicts=rejected,
                  order=[o[0].index for o in active], ranked=[
                      dict(code=r['code'],score_px=r['score_px']) for r in ranked],
                  best_stats=best['stats'] if best else None)
    outputs = []
    for i, (choices, errors, obs) in enumerate(zip(options,invalid,observations)):
        scores = []
        for choice in choices:
            feasible = next((r for r in ranked if r['labels'][i]==choice.label),None)
            fitted = feasible['poses'][i] if feasible else choice
            scores.append(dict(label=choice.label, **fitted.row,
                               scene_score_px=feasible['score_px'] if feasible else None,
                               best_combination=feasible['code'] if feasible else None,
                               visibility=feasible['stats'][i] if feasible else None))
        scores.sort(key=lambda x:float('inf') if x['scene_score_px'] is None else x['scene_score_px'])
        feasible = [s for s in scores if s['scene_score_px'] is not None]
        gap = None if len(feasible)<2 else feasible[1]['scene_score_px']-feasible[0]['scene_score_px']
        direct = direct_evidence(obs)
        evidence = neighbor_evidence(obs, choices, winners, feasible[0] if feasible else None)
        if repair and i in repair['indices']:
            evidence['refit'] = repair['status']
            evidence['independent_pose'] = choices[0].row
            evidence['refit_used'] = bool(best and best['code'] == repair['code'])
            # 重拟合不能把远离顶角的一小簇点当成测得的竖棱长度。
            if evidence['refit_used'] and not evidence['bottom_indices']:
                span = max((float(np.linalg.norm(np.ptp(s,axis=0))) for s in obs['sides'] if s),default=0.)
                evidence['side_span_px'] = span
                direct = direct and span >= GAP_PX
        if not feasible:
            reasons = ['没有可行位姿' if not choices else '组合存在实体重叠或搜索未完成']
        else:
            win = feasible[0]
            reasons = assess(win['fit_px'],gap,win['visibility'],direct,incomplete)
            if evidence['conflict_review']:
                reasons.append('替代规格与可见底角矛盾' if evidence['contrary_bottom']
                               else '替代规格缺少独立证据')
        if reasons and evidence['suggested_bottom'] is None:
            missing = [j for j,b in enumerate(obs['bottom']) if b is None]
            if missing:
                evidence['suggested_bottom'] = max(missing, key=lambda j: (evidence['side_reach_px'][j],
                                                                           obs['top'][j][1]))
        # 连续尺寸解只作诊断，不能覆盖库内规格。
        diagnostic = estimate(cam, obs['top'], obs['bottom'], sigma_px=2.)
        outputs.append(dict(status='review' if reasons else 'resolved', reasons=reasons,
                            confidence='review' if reasons else ('direct' if direct else 'image_supported'),
                            selected=feasible[0]['label'] if not reasons else None,
                            gap_px=gap, candidates=scores, infeasible=errors, evidence=evidence,
                            free_size_diagnostic=diagnostic))
    return outputs, search
