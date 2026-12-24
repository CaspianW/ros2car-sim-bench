"""固定标定、像素坐标和可选边线校正。"""
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np

from fit95_camera import quad
from fit95_r02 import locate_top, read_camera, sha

DEFAULT_CAMERA = Path(__file__).resolve().parent / 'configs/fit95_r02_camera.json'
SNAPSHOT = '3b0e832263522652cf3fcec60f97e7933e10c2ef754da7aa7f8592fced0c5a78'
PARENT = '508e29aec1439ac1a6691db0e2820871182fe4b086de54d0c823fbd45ee874af'


def read_json(path):
    def reject(value):
        raise ValueError(f'不允许非有限数值 {value}')
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'), parse_constant=reject)
    except (OSError, ValueError) as err:
        raise ValueError(f'{path} 读取失败，{err}') from err


def calibration(path=DEFAULT_CAMERA, profile=None):
    ref = read_json(DEFAULT_CAMERA)
    payload = json.dumps(ref, sort_keys=True, separators=(',', ':')).encode()
    if hashlib.sha256(payload).hexdigest() != SNAPSHOT:
        raise ValueError('内置相机快照与已冻结版本不符')
    cfg = read_json(path)
    if not isinstance(cfg, dict):
        raise ValueError('camera 必须是冻结候选或含 camera.K/D 的 C55 档案')
    if 'camera' in cfg and 'center_mm' not in cfg:
        if profile is not None:
            raise ValueError('重复指定车辆档案')
        profile, cfg = path, ref
    fields = ['K', 'D', 'center_mm', 'angles_pitch_yaw_roll_deg']
    if any(cfg.get(k) != ref[k] for k in fields) or ref['sha256'] != PARENT:
        raise ValueError('camera 与 508e29ae 冻结参数不符，禁止重标定')
    if profile is not None:
        raw = read_json(profile)
        intr = raw.get('camera') if isinstance(raw, dict) else None
        if (not isinstance(intr, dict) or any(intr.get(k) != ref[k] for k in ['K','D'])
                or intr.get('image_wh') != [640, 480] or not intr.get('apply_lens_distortion', True)
                or raw.get('car_id', 'car_home_c55') != 'car_home_c55'):
            raise ValueError('profile 车辆、像素分辨率或 K/D 与冻结相机不符')
    record = dict(ref, file_sha256=sha(DEFAULT_CAMERA if path == profile else path),
                  profile_sha256=sha(profile) if profile else None, car_id='car_home_c55',
                  extrinsics_source='R02', image_wh=[640,480])
    return read_camera(ref), record


def read_image(path):
    if path is None:
        return None
    buf = Path(path).read_bytes()
    if not buf:
        raise ValueError(f'image 为空文件 {path}')
    image = cv2.imdecode(np.frombuffer(buf, np.uint8),
                         cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None or image.shape != (480, 640, 3):
        raise ValueError('image 必须是 640×480 原始畸变图片，不能自动缩放或旋转')
    return image


def point(p, field):
    if (not isinstance(p, list) or len(p) != 2 or
            any(type(v) not in (int, float) for v in p) or
            not (0 <= p[0] < 640 and 0 <= p[1] < 480)):
        raise ValueError(f'{field} 需要图内 [u,v]，范围 [0,640) × [0,480)')
    return p


def four(values, field):
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError(f'{field} 必须恰有四个槽位')
    return values


def parse(raw):
    if isinstance(raw, dict):
        if set(raw) != {'objects'}:
            raise ValueError('根对象只接受 objects 数组，空场请传 {"objects":[]}')
        raw = raw['objects']
    if not isinstance(raw, list):
        raise ValueError('observations 应为数组或含 objects 的对象')
    seen, records = set(), []
    for i, obj in enumerate(raw):
        field = f'objects[{i}]'
        if not isinstance(obj, dict):
            raise ValueError(f'{field} 需要对象')
        unknown = set(obj)-{'id','top','bottom','sides','color','outline','check_bottom'}
        if unknown:
            raise ValueError(f'{field} 不支持字段 {sorted(unknown)}')
        name = obj.get('id', f'I{i+1:02d}')
        if type(name) not in (str, int) or not str(name).strip() or str(name) in seen:
            raise ValueError(f'{field}.id 为空、类型无效或重复')
        seen.add(str(name))
        prefix = f'{field} ({name})'
        top = four(obj.get('top'), prefix+'.top')
        for j, q in enumerate(top):
            point(q, f'{prefix}.top[{j}]')
        try:
            quad(top)
        except ValueError as err:
            raise ValueError(f'{prefix}.top 必须按顺时针给出四个互异凸顶角，不能交叉') from err
        values = {}
        for k in ('bottom', 'check_bottom', 'sides'):
            vals = obj.get(k)
            vals = [None]*4 if vals is None else four(vals, prefix+'.'+k)
            for j, q in enumerate(vals):
                if q is None:
                    continue
                label = f'{prefix}.{k}[{j}]'
                if k == 'sides':
                    if not isinstance(q, list) or len(q) < 2:
                        raise ValueError(f'{label} 需要同一条竖棱上至少两点')
                    for a in q:
                        point(a, label)
                    if len(set(map(tuple,q))) < 2:
                        raise ValueError(f'{label} 侧边采样点不能全部重复')
                else:
                    point(q, label)
            values[k] = vals
        for j, held in enumerate(values['check_bottom']):
            if held is not None and (values['bottom'][j] is not None or values['sides'][j] is not None):
                raise ValueError(f'{prefix}.check_bottom[{j}] 不能同时用于求解或侧边约束')
        outline = obj.get('outline')
        if outline is not None:
            if not isinstance(outline, list) or len(outline) < 3:
                raise ValueError(f'{prefix}.outline 需要按边界顺序输入至少三点')
            for q in outline:
                point(q, prefix+'.outline')
            if cv2.contourArea(np.array(outline,'f')) < 1:
                raise ValueError(f'{prefix}.outline 面积无效')
        color = obj.get('color')
        if color is not None and (not isinstance(color,str) or not re.fullmatch('#[0-9a-fA-F]{6}',color)):
            raise ValueError(f'{prefix}.color 需要 #RRGGBB')
        records.append(dict(id=name, top=top, color=color, outline=outline, **values))
    return records


def _strength(image, polygon, subset):
    """仅用预留扫描线评价候选位置处的梯度。"""
    values = []
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        delta = b-a
        normal = delta[::-1]*[-1,1]/np.linalg.norm(delta)
        xy = a+subset[:,None,None]*delta + np.array([[-1.],[1.]])*normal
        z = cv2.remap(image.astype('f'), xy.astype('f'), None, cv2.INTER_LINEAR)
        values.append(float(np.median(np.linalg.norm(z[:,0]-z[:,1],axis=1))))
    return values


def refine(image, top, requested):
    audit = dict(requested=requested, raw=top, used=top, accepted=False)
    if not requested or image is None:
        return dict(audit, reason='无图' if image is None else '未启用')
    try:
        fit = locate_top(image, top)
        uv = quad(fit['top'])
        shift = float(np.max(np.linalg.norm(uv-np.array(top),axis=1)))
        # locate_top 只用中间 68%，两端内侧另取八个位置作检查。
        section = np.r_[np.linspace(.07,.13,4),np.linspace(.87,.93,4)]
        old = np.array(_strength(image, np.array(top),section))
        new = np.array(_strength(image, uv,section))
        audit.update(proposal=fit['top'], diagnostics=fit['diagnostics'],
                     edge_before=old.tolist(), edge_after=new.tolist(), max_shift_px=shift)
        if (shift <= 2 and max(d['rms_px'] for d in fit['diagnostics']) <= .75
                and np.min(new) >= 12 and np.all(new >= old) and np.mean(new-old) >= 2):
            return dict(audit, accepted=True, used=fit['top'], reason='端部梯度复核通过')
        return dict(audit, reason='位移、离散度或端部梯度未通过，使用原点')
    except (ValueError, cv2.error) as exc:
        return dict(audit, reason=str(exc))
