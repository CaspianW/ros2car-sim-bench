"""从一帧 C55 观测重建离线 MuJoCo 场景。"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from fit95_catalog import GAP_PX, MAX_FIT_PX, MAX_SEARCH, SIZES, solve
from fit95_r02 import save, sha
from fit95_r02_eval import encode
from fit95_r03_render import render
from fit95_tool_input import DEFAULT_CAMERA, calibration, parse, read_image, read_json, refine
from fit95_tool_report import comparison, metrics, overlay, receipt
from scene_presets import load_config_file


def display_color(obj, image):
    if obj['color']:
        return obj['color']
    if image is None:
        return '#a9b8c4'
    x,y = np.rint(np.mean(obj['top'],axis=0)).astype(int)
    sample = image[max(0,y-2):y+3, max(0,x-2):x+3, ::-1]
    return '#%02x%02x%02x' % tuple(map(int,np.median(sample,axis=(0,1))))


def prepare(objects, image, use_refine):
    records, geometry = [], []
    for obs in objects:
        quality = refine(image, obs['top'], use_refine)
        records.append(dict(id=obs['id'], observation=obs, refinement=quality))
        # 轮廓、留出角点、颜色和实例名不进入几何求解器。
        geometry.append(dict(top=quality['used'], bottom=obs['bottom'], sides=obs['sides']))
    return records, geometry


def attach(records, findings, image):
    blocks, indices = [], []
    for i, (r, f) in enumerate(zip(records, findings, strict=True)):
        r.update(f)
        r.update(occluded_by=[], state=None, block_name=None, metrics=None)
        if not f['selected']:
            continue
        best = f['candidates'][0]
        hidden = best['visibility']['occluded_pixels_by_index']
        r['occluded_by'] = [dict(id=records[k]['id'],pixels=v) for k,v in hidden.items()]
        r['block_name'] = f'observed_{len(blocks)}'
        blocks.append(dict(status='fitted', size_mm=best['size_mm'], xy_mm=best['xy_mm'],
                           yaw_deg=best['yaw_deg'], display_color=display_color(r['observation'],image)))
        indices.append(i)
    return blocks, indices


def check_scene(path, config):
    # 使用仿真服务器同一配置加载函数，验证载入时不会回落到其他预设。
    restored = load_config_file(str(path.resolve()))
    keys = ['camera_intrinsics', 'camera_offset_mm', 'camera_pitch_deg',
            'camera_roll_deg', 'camera_yaw_deg', 'blocks', 'targets']
    for key in keys:
        if restored[key] != config[key]:
            raise RuntimeError(f'仿真入口改写了 {key}')


def reconstruct(observations, output, image=None, camera=DEFAULT_CAMERA,
                profile=None, refine_edges=False):
    started = time.perf_counter()
    out = Path(output)
    out.mkdir(exist_ok=True,parents=True)
    cam, camera_meta = calibration(camera,profile)
    bgr = read_image(image)
    objects = parse(read_json(observations))
    rows, geometry = prepare(objects,bgr,refine_edges)
    t0 = time.perf_counter()
    findings, search = solve(cam,geometry,bgr)
    blocks, indices = attach(rows,findings,bgr)
    t1 = time.perf_counter()
    cfg, fpv, masks, states = render(cam,blocks)
    t2 = time.perf_counter()
    all_masks = [None]*len(rows)
    for i,mask,state in zip(indices,masks,states,strict=True):
        row = rows[i]
        all_masks[i] = mask
        row['state'] = state
        row['metrics'] = metrics(row['observation'], state, mask, bool(row['occluded_by']),
                                 row['refinement']['used'])
        encode(out/f"mask_{row['block_name']}.png", mask.astype('uint8')*255)

    count = len(rows)
    counts = dict(input=count, resolved=len(indices), review=count-len(indices),
                  resolved_fraction=len(indices)/count if count else None,
                  outline_evaluated=sum(r['observation']['outline'] is not None for r in rows if r['state']),
                  held_bottom_points=sum(r['metrics']['held_bottom']['count'] for r in rows if r['state']))
    status = 'empty' if not count else ('review' if len(indices)<count else 'resolved')
    meta = dict(schema_version=1, status=status, camera=camera_meta, coverage=counts,
                frame='C55, +X forward, +Y left, +Z up; yaw CCW from +X along D to A',
                units=dict(size_mm='mm',pos_m='m',xy_mm='mm',yaw_deg='deg',pixels='640x480 distorted'),
                axis_order='top 0,1,2,3 clockwise; yaw along 3->0, square symmetry 90 deg',
                table_plane_mm=0., dimensions_source='fixed_catalog', catalog=dict(zip('ABC', SIZES)),
                mapping=[dict(id=r['id'], block_name=r['block_name'], selected=r['selected'],
                              status=r['status'], gap_px=r['gap_px'], confidence=r['confidence'],
                              xy_mm=r['state']['xyz_mm'][:2] if r['state'] else None,
                              size_mm=r['state']['size_mm'] if r['state'] else None,
                              yaw_deg=r['state']['yaw_deg'] if r['state'] else None,
                              evidence=r['evidence'],
                              candidates=[dict(label=c['label'],scene_score_px=c['scene_score_px'],
                                               top_rms_px=c['top_rms_px'],
                                               fit_px=c['fit_px']) for c in r['candidates']]) for r in rows])
    cfg['reconstruction'] = meta
    save(out/'scene.json',cfg)
    check_scene(out/'scene.json',cfg)
    encode(out/'fpv.png',fpv)
    report = dict(**meta, objects=rows, search=search, limits=dict(gap_px=GAP_PX,fit_px=MAX_FIT_PX,max_search=MAX_SEARCH),
                  image_sha256=sha(image) if image else None, observations_sha256=sha(observations),
                  scene_sha256=sha(out/'scene.json'), scene_loader_verified=True)
    comparison(out/'compare.png', bgr, fpv, report)
    if bgr is not None:
        overlay(out/'overlay.png',bgr,all_masks,rows)
    (out/'receipt.md').write_text(receipt(report),encoding='utf8')
    report['timing_s'] = dict(input=t0-started,solve=t1-t0,render=t2-t1,
                              files_before_result=time.perf_counter()-t2)
    save(out/'result.json',report)
    return report


def new_folder(requested):
    dest = requested
    # 重复手工修正时保留上一次结果，打印本轮实际目录。
    if dest.exists() and not dest.is_dir():
        raise ValueError(f'输出路径是文件 {dest}')
    if dest.exists() and any(dest.iterdir()):
        n=2
        while True:
            dest=requested.with_name(f'{requested.name}-{n:03d}')
            try:
                dest.mkdir()
                break
            except FileExistsError:
                n+=1
    else:
        dest.mkdir(parents=True,exist_ok=True)
    return dest


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,help='640×480 实车原图，省略时只用几何')
    parser.add_argument('--observations',type=Path,required=True,help='匿名实例及有序顶底角 JSON')
    parser.add_argument('--camera',type=Path,default=DEFAULT_CAMERA,help='已冻结的 R02 候选或 C55 档案')
    parser.add_argument('--profile',type=Path,help='额外核对 C55 车辆档案的 K、D')
    parser.add_argument('--refine',action='store_true',dest='refine_edges',help='仅在保守检查通过时使用亚像素边线')
    parser.add_argument('--output',type=Path,required=True,help='输出目录，已有内容时自动另编号')
    args=parser.parse_args(argv)
    out=None
    try:
        out=new_folder(args.output)
        args.output=out
        data=reconstruct(**vars(args))
    except (ValueError, OSError, cv2.error, RuntimeError, AssertionError, FloatingPointError) as exc:
        message=f'{type(exc).__name__} {exc}'
        if out is not None:
            try:
                save(out/'error.json',dict(status='error',message=message))
            except OSError:
                pass
        print(f'重建失败  {message}  {out or args.output}',file=sys.stderr)
        return 2
    counts=data['coverage']
    print(f"已建模 {counts['resolved']}/{counts['input']} 件，待复核 {counts['review']} 件。{out.resolve()}")
    return 3 if counts['review'] else 0


if __name__=='__main__':
    sys.exit(main())
