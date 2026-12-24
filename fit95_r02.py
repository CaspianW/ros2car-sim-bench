"""FIT95 的静态离线重建。原始图像用畸变像素，车体坐标用毫米。"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from fit95_camera import Camera
from fit95_scene import known_size, scene_for, render_masks


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
                          + '\n', encoding='utf8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def edge_line(bgr, a, b, width=4, trim=.16):
    """沿人工粗选的边段，在法向上找彩色梯度。返回直线及局部读数离散度。"""
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    length = np.linalg.norm(d)
    n = np.array([-d[1], d[0]]) / length
    t = np.linspace(trim, 1-trim, max(12, int(length*(1-2*trim))))
    offsets = np.arange(-width-1, width+1.01, .25)
    xy = a + t[:, None, None]*d + offsets[:, None]*n
    z = cv2.remap(bgr.astype('f'), xy.astype('f'), None, cv2.INTER_LINEAR)
    g = np.linalg.norm(z[:, 8:] - z[:, :-8], axis=2)
    # 各条扫描线上最强梯度附近的重心，用稳健回归抑制木纹和反光。
    delta = offsets[4:-4]
    peak = delta[g.argmax(1)]
    w = np.square(g) * (abs(delta-peak[:, None]) <= 1.5)
    keep = w.sum(1) > 0
    if keep.sum() < 6:
        raise ValueError('边段对比度不足')
    v = (w[keep] @ delta) / w[keep].sum(1)
    pts = a + d*t[keep, None] + n*v[:, None]
    u, v, x, y = cv2.fitLine(pts.astype('f'), cv2.DIST_HUBER, 0, .001, .001).ravel()
    line = np.array([-v, u, v*x-u*y], float)
    dist = pts @ line[:2] + line[2]
    return line, dict(ends=[a.tolist(), b.tolist()], samples=len(pts),
                      rms_px=float(np.sqrt(np.mean(dist**2))),
                      normal_p90_px=float(np.percentile(abs(dist), 90)))


def crossing(p, q):
    a = np.cross(p, q)
    if abs(a[2]) < 1.e-5:
        raise ValueError('边线近似平行')
    return (a[:2]/a[2]).tolist()


def locate_top(image, seed):
    fits = [edge_line(image, a, b) for a, b in zip(seed, seed[1:]+seed[:1])]
    return dict(top=[crossing(fits[i-1][0], fits[i][0]) for i in range(4)],
                lines=[x[0].tolist() for x in fits], diagnostics=[x[1] for x in fits])


def read_camera(lock):
    return Camera(*(np.array(lock[k], float) for k in
                    ('K', 'D', 'center_mm', 'angles_pitch_yaw_roll_deg')), lock['source'])


def predict(folder, lockfile, seeds, out):
    """只读原图、旧标定及 R01 实测规格。封存后再载入评分文件。"""
    lock = load(lockfile)
    for path, expected in lock['hashes'].items():
        if sha(folder/path) != expected:
            raise ValueError(path)
    camera = read_camera(lock)
    spec = load(folder/'R01/blocks_visual_annotation.json')
    frame = load(folder/'R02/capture.json')['preliminary_reference']
    bgr = cv2.imread(str(folder/'R02'/frame))
    if len(spec) != len(seeds):
        raise ValueError('实例数量不一致')
    obs = [locate_top(bgr, seed) for seed in seeds]
    estimates = [known_size(camera, sample['top'], s['size_mm']) for sample, s in zip(obs, spec)]
    for est, color in zip(estimates, ['#ffe478', '#3dc189', '#3988dd'], strict=True):
        est['display_color'] = color
    config, _ = scene_for(camera, estimates)
    out.mkdir(parents=True, exist_ok=False)
    save(out/'prediction.json', dict(lock=sha(lockfile), frame=frame, seeds=seeds,
                                    observed=obs, estimates=estimates))
    save(out/'scene.json', config)
    for i, mask in enumerate(render_masks(config)):
        if not cv2.imwrite(str(out/f'mask{i}.png'), mask.astype('uint8')*255):
            raise IOError(out)
    save(out/'prediction.lock.json', {p.name: sha(p) for p in sorted(out.iterdir())})
