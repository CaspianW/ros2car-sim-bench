"""从冻结的原始输入与事后标注分别复算预测、评分和联合拟合。"""
import argparse
from pathlib import Path

import numpy as np

from fit95_estimate import estimate
from fit95_joint import (fixed_sheet, joint, paper_observations, paper_report,
                         params, training_points)
from fit95_r02 import load, predict, read_camera, save, sha
from fit95_r02_eval import evaluate
from fit95_scene import known_size, scene_for


def score_anonymous(cam, pixels, destination):
    # 估计函数只接收像素、相机和预先固定的读数误差。
    predictions = [estimate(cam, pair['top'], pair['bottom'], sigma_px=2.) for pair in pixels]
    save(destination, predictions)
    return sha(destination)


def evaluate_anonymous(path, sizes):
    results = []
    for est, dims in zip(load(path), sizes, strict=True):
        row = dict(status=est['status'], reason=est['reason'], measured_mm=dims)
        if 'size_mm' in est:
            err = 100*(np.array(est['size_mm'])-dims)/dims
            row.update(estimated_mm=est['size_mm'], signed_pct=err.tolist(),
                       conditional_std_mm=est['conditional_std_mm'],
                       pass_5pct=(abs(err) <= 5+1.e-9).tolist())
        results.append(row)
    return dict(digest=sha(path), rows=results)


def verify_lock(folder, lockfile, frozen):
    lock = load(lockfile)
    for rel, expected in lock['hashes'].items():
        if sha(folder/rel) != expected:
            raise ValueError(rel)
    for rel, expected in load(frozen/'prediction.lock.json').items():
        if sha(frozen/rel) != expected:
            raise ValueError(rel)
    pred = load(frozen/'prediction.json')
    if pred['lock'] != sha(lockfile):
        raise ValueError('相机清单有变')
    labels = folder/'labels'
    for line in (labels/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        checksum, rel = line.split(maxsplit=1)
        path = folder/'R02'/rel
        if sha(path if path.exists() else labels/rel) != checksum:
            raise ValueError(rel)
    if load(labels/'paper_corners.json')['image_sha256'] != sha(folder/'R02'/pred['frame']):
        raise ValueError('标注图不匹配')
    return pred


def summarize_cases(cases):
    baseline = cases['frozen']
    for scores in cases.values():
        for item, ref in zip(scores, baseline, strict=True):
            current = np.array(item['signed_pct_wh_ab_bc_cd_da'])
            previous = np.array(ref['signed_pct_wh_ab_bc_cd_da'])
            item['change_vs_frozen'] = dict(
                abs_error_pp=(abs(current)-abs(previous)).tolist(),
                iou=item['visible_iou']-ref['visible_iou'],
                top_rms_px=item['top_rms_px']-ref['top_rms_px'],
                bottom_rms_px=item['bottom_rms_px']-ref['bottom_rms_px'])
    return cases


def run(folder, lockfile, frozen, dest):
    pred = verify_lock(folder, lockfile, frozen)
    cam = read_camera(load(lockfile))
    dest.mkdir(parents=True, exist_ok=False)
    dev = load(folder/'R02_dev_reading.json')
    if dev['frame'] != pred['frame']:
        raise ValueError('手读帧不符')
    outline = [o['silhouette'] for o in dev['objects']]
    rows = training_points(folder)
    samples = rows[3:]
    dims = [r['dims'] for r in samples]
    sheets = paper_observations(folder)
    sheet = sheets[1]
    result, reports = {}, {}

    def render(tag, c, estimates, preset=None):
        cfg = preset if preset is not None else scene_for(c, estimates)[0]
        pose = fixed_sheet(c, sheet)
        reports[tag] = paper_report(c, pose, sheet)
        result[tag] = evaluate(dest/tag, cfg, c, pose, estimates, samples, outline,
                               old=frozen if tag == 'frozen' else None)
        for row in result[tag]:
            print(tag, row['name'], row['sim_xywh'], 'IoU %.4f RMS %.2f/%.2f' %
                  (row['visible_iou'], row['top_rms_px'], row['bottom_rms_px']),
                  np.round(row['signed_pct_wh_ab_bc_cd_da'], 2), 'display', row['display_mask_changed_px'])

    def predicted(c):
        estimates = []
        for obs, row, size in zip(pred['observed'], pred['estimates'], dims, strict=True):
            estimates.append(dict(known_size(c, obs['top'], size), display_color=row['display_color']))
        return estimates

    render('frozen', cam, pred['estimates'], load(frozen/'scene.json'))
    # 先落盘初次评分，再允许使用两幅图联合拟合。
    save(dest/'frozen_scores.lock.json', {key: sha(dest/'frozen'/key) for key in
                                          ('metrics.json', 'scene.json', 'first_view.png')})
    anonymous = {}
    def infer(tag, c, points):
        path = dest/(tag+'.json')
        score_anonymous(c, [dict(top=p['top'], bottom=p['bottom']) for p in points], path)
        anonymous[tag] = evaluate_anonymous(path, dims)
    infer('anon_dev', cam, dev['objects'])
    infer('anon_field', cam, samples)
    paper_cam, _, paper_fit = joint(cam, sheets)
    render('sheets', paper_cam, predicted(paper_cam))
    candidate, poses, fit = joint(cam, sheets, rows)
    render('camera', candidate, predicted(candidate))
    for old, new in zip(pred['estimates'], poses[3:], strict=True):
        new['display_color'] = old['display_color']
    render('joint', candidate, poses[3:])
    infer('anon_in_sample', candidate, samples)
    save(dest/'candidate.json', dict(
        source='R01+R02 training only', K=candidate.K.tolist(), D=candidate.D.tolist(),
        angles_pitch_yaw_roll_deg=candidate.angles.tolist(), center_mm=candidate.center.tolist(),
        fixed_yaw_deg=float(candidate.angles[1]), baseline=params(cam).tolist(),
        parameter_order=['height_mm', 'pitch_deg', 'roll_deg'],
        sheets_only=paper_fit, joint=fit, training_poses=poses,
        R01_paper=paper_report(candidate, fixed_sheet(candidate, sheets[0]), sheets[0]),
        R02_paper=reports, training_top_and_base='R01 field top, archived development bottom, R02 field top and bottom',
        camera_sha=sha(lockfile), prediction_sha=sha(frozen/'prediction.lock.json'),
        dev_read_sha=sha(folder/'R02_dev_reading.json'), field_sha=sha(folder/'labels/SHA256SUMS.txt')))
    save(dest/'anonymous_scores.json', anonymous)
    save(dest/'cases.json', summarize_cases(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('lock', type=Path)
    parser.add_argument('frozen', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--repeat-prediction', action='store_true')
    args = parser.parse_args()
    source = args.frozen
    if args.repeat_prediction:
        source = args.output.with_name(args.output.name+'_predict')
        predict(args.inputs, args.lock, load(args.frozen/'prediction.json')['seeds'], source)
        for filename in ('prediction.json', 'scene.json', 'mask0.png', 'mask1.png', 'mask2.png'):
            if sha(source/filename) != sha(args.frozen/filename):
                raise ValueError(f'跨环境复测出现差异 {filename}')
    run(args.inputs, args.lock, source, args.output)
