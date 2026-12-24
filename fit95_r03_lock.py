"""R03 冻结入口。预测阶段只读取匿名像素、相机与输入清单。"""
import argparse
from pathlib import Path

import numpy as np

from fit95_estimate import estimate
from fit95_r02 import load, read_camera, save, sha


CAMERAS_SHA = '76ff4d41f63791bb6a630eb702134b775cbd151d1d99acdc75a059fc673d6e55'
BASELINE = 'c2d707ed7d8cad0a0fcd248f87bd379b503c89f7'


def solve(cam, top, bottom):
    result = estimate(cam, top, bottom, sigma_px=2.)
    if 'size_mm' not in result:
        result['decision'] = 'review_no_estimate'
    elif len(result['base_indices']) < 2:
        result['decision'] = 'review_single_pair'
    elif result['status'] == 'review':
        result['decision'] = 'review_conditional'
    else:
        result['decision'] = 'estimated'
    return result


def leave_out(cam, top, bottom):
    """逐个留出底角，移除后重新估计。禁止读取被移除点的值来定姿。"""
    if sum(p is not None for p in bottom) < 2:
        return []
    rows = []
    for j, point in enumerate(bottom):
        if point is None:
            continue
        partial = list(bottom)
        partial[j] = None
        fit = solve(cam, top, partial)
        uv = fit.get('corners_px')
        rows.append(dict(slot=j, predicted=None if uv is None else uv[4+j], fit=fit))
    return rows


def order(points):
    if not points:
        raise ValueError('没有实例')
    def horizontal(p):
        if set(p) != {'top', 'bottom'} or len(p['top']) != 4 or len(p['bottom']) != 4:
            raise ValueError('只允许匿名四顶角和四底角槽位')
        xs = [v[0] for v in p['top'] if v is not None]
        if not xs:
            xs = [v[0] for v in p['bottom'] if v is not None]
        if not xs:
            raise ValueError('无法排序的空实例')
        return np.mean(xs)
    return sorted(points, key=horizontal)


def freeze(inputs, dest):
    cams = inputs/'cameras.json'
    protocol = load(inputs/'protocol.json')
    if sha(cams) != CAMERAS_SHA or protocol['baseline'] != BASELINE:
        raise ValueError('冻结版本不一致')
    if protocol['order'] != ['R01', 'R02']:
        raise ValueError('必须先算 R01')
    rows = order(load(inputs/'points.json'))
    source = load(inputs/'source.json')
    if sha(inputs/source['frame']) != source['frame_sha256']:
        raise ValueError('原图不匹配')
    if source['points_sha256'] != sha(inputs/'points.json'):
        raise ValueError('观测有变')
    dest.mkdir(parents=True, exist_ok=False)
    cameras = load(cams)
    for key in ('R01', 'R02'):
        cam = read_camera(cameras[key])
        out = []
        for i, row in enumerate(rows):
            top, bottom = row['top'], row['bottom']
            out.append(dict(id=f'I{i+1:02d}', estimate=solve(cam, top, bottom),
                            holdout=leave_out(cam, top, bottom)))
        save(dest/f'{key}.json', dict(camera=cameras[key], instances=out))
    manifest = dict(baseline=BASELINE,
                    inputs={s: sha(inputs/s) for s in
                            ('cameras.json', 'protocol.json', 'points.json', 'source.json', source['frame'])},
                    prediction={key: sha(dest/f'{key}.json') for key in ('R01', 'R02')})
    save(dest/'lock.json', manifest)
    print(sha(dest/'lock.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('dest', type=Path)
    freeze(**vars(parser.parse_args()))
