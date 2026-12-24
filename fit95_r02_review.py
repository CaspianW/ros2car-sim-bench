"""R01 回查与同坐标系对比图。禁止用绘图输出反算指标。"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fit95_joint import fixed_sheet, paper_observations, training_points
from fit95_r02 import load, read_camera, save
from fit95_r02_eval import evaluate
from fit95_scene import scene_for, known_size

NAMES = ['黄', '绿', '蓝']
INK, TEAL = '#183448', '#006f68'


def regression(inputs, lock, result, out):
    obs = training_points(inputs)[:3]
    sheet = paper_observations(inputs)[0]
    polys = []
    for o in obs:
        # R01 无独立轮廓文件，历史手读可辨角点凸包只作回查代理。
        points = np.array(o['top']+[p for p in o['bottom'] if p is not None], 'f')
        polys.append(cv2.convexHull(points).reshape(-1, 2))
    fit = load(result/'candidate.json')
    original = read_camera(load(lock))
    trained = read_camera(fit)
    scores = {}
    for tag, cam in [('original', original), ('camera', trained), ('joint', trained)]:
        estimates = ([known_size(cam, r['top'], r['dims']) for r in obs] if tag != 'joint'
                     else fit['training_poses'][:3])
        for e, color in zip(estimates, ['#ffe478', '#3dc189', '#3988dd']):
            e['display_color'] = color
        cfg, _ = scene_for(cam, estimates)
        scores[tag] = evaluate(out/tag, cfg, cam, fixed_sheet(cam, sheet), estimates, obs, polys)
    save(out/'R01_check.json', scores)


def text(draw, pos, label, size=20, color=INK, bold=False):
    name = 'msyhbd.ttc' if bold else 'msyh.ttc'
    path = Path('C:/Windows/Fonts')/name
    if not path.is_file():
        path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    draw.text(pos, label, fill=color, font=ImageFont.truetype(str(path), size), anchor='lt')


def comparison(real, result, out, cases):
    canvas = Image.new('RGB', (1360, 1250), '#f3f6f7')
    d = ImageDraw.Draw(canvas)
    text(d, (28, 24), 'R02   |   实车与 MuJoCo 第一视角', 32, bold=True)
    text(d, (28, 76), '同一摆位，原始分辨率 640 × 480。宽高取自扣除阴影的实体轮廓，单位为像素。', 20)
    for i, tag in enumerate(['real', 'frozen', 'camera', 'joint']):
        x = 28 + (i % 2)*664
        y = 116 + (i//2)*562
        im = real if i == 0 else Image.open(result/tag/'first_view.png')
        label = ['实车主帧  f001', 'R01 冻结预测  ·  积木新摆位', '联合外参  ·  仍从顶边定位', '联合重建  ·  训练场景'][i]
        text(d, (x, y), label, 22, TEAL if i >= 2 else INK, True)
        canvas.paste(im, (x, y+34))
        scores = cases[tag if i else 'frozen']
        sizes = [row['sim_xywh' if i else 'real_xywh'][2:] for row in scores]
        text(d, (x, y+526), '       '.join(f'{n}  {w} × {h}' for n, (w, h) in zip(NAMES, sizes)), 19)
    canvas.save(out/'R02_first_view.png')


def boundary(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea).reshape(-1, 2)


def overlay(real, result, out, cases, inputs):
    canvas = Image.new('RGB', (1340, 1472), '#f3f6f7')
    d = ImageDraw.Draw(canvas)
    text(d, (30, 24), '三块积木的可见轮廓与角点', 32, bold=True)
    text(d, (30, 75), '白线为实物手读边界，粉线为仿真掩膜。白圈为实车席角点，粉点为模型投影。遮挡底角留空。', 20)
    for j, label in enumerate(['R01 冻结预测', '联合外参，原顶边定位', '联合重建，训练场景']):
        text(d, (30 + 430*j, 126), label, 23, bold=True)
    truth = load(inputs/'labels/blocks_visual_annotation.json')
    for i, (x0, y0) in enumerate([(150, 247), (256, 191), (440, 179)]):
        for j, tag in enumerate(['frozen', 'camera', 'joint']):
            x, y = 30+j*430, 165+i*432
            score = cases[tag][i]
            frame = real.crop((x0, y0, x0+138, y0+138)).resize((359,359))
            scale = 359/138
            f = ImageDraw.Draw(frame)
            def point(p):
                return ((p[0]-x0)*scale+1, (p[1]-y0)*scale+1)
            for prefix, color in [('real','#ffffff'), ('mask','#ff287a')]:
                m = cv2.imread(str(result/tag/f'{prefix}{i}.png'), 0)
                pts = [point(p) for p in boundary(m)]
                f.line(pts+[pts[0]], fill='#1d2a31', width=4)
                f.line(pts+[pts[0]], fill=color, width=2)
            obs = truth[i]['top_corners_px']+truth[i]['bottom_corners_px']
            for p, q in zip(obs, score['rendered_px']):
                if p is None:
                    continue
                u, v = point(p)
                s, t = point(q)
                f.line([(u,v),(s,t)],fill='#253548',width=2)
                f.ellipse((u-6,v-6,u+6,v+6),outline='black',width=4)
                f.ellipse((u-5,v-5,u+5,v+5),outline='white',width=2)
                f.ellipse((s-4,t-4,s+4,t+4),fill='#ff287a',outline='black')
            canvas.paste(frame, (x+24, y))
            text(d,(x,y+371), f"{NAMES[i]}   IoU {score['visible_iou']:.3f}     顶 / 底 RMS {score['top_rms_px']:.2f} / {score['bottom_rms_px']:.2f} px",17)
    canvas.save(out/'R02_contours.png')


def measurements(cases, out, out_truth):
    columns = ['阶段', '积木', '项目', '实拍_px', '仿真_px', '差值_px',
               '有符号误差_pct', '绝对误差变化_百分点', '误差不超过5pct']
    with (out/'R02_dimensions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(columns)
        for tag, rows in cases.items():
            for name, r in zip(NAMES, rows):
                ref = r['real_xywh'][2:]+r['real_top_edges_px']
                sim = r['sim_xywh'][2:]+r['sim_top_edges_px']
                for i, feature in enumerate(('可见宽', '可见高', 'AB', 'BC', 'CD', 'DA')):
                    w.writerow([tag, name, feature, ref[i], sim[i], sim[i]-ref[i],
                                r['signed_pct_wh_ab_bc_cd_da'][i],
                                r['change_vs_frozen']['abs_error_pp'][i], int(r['pass_5pct'][i])])
    with (out/'R02_corners.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['阶段', '积木', '面', '角点', '实拍u', '实拍v', '仿真u', '仿真v',
                    'du_px', 'dv_px', '距离_px', '相对冻结变化_px'])
        for tag, rows in cases.items():
            for name, r, base, obs in zip(NAMES, rows, cases['frozen'], out_truth):
                for i, p in enumerate(obs['top_corners_px'] + obs['bottom_corners_px']):
                    u, v = r['rendered_px'][i]
                    ck = 'top_error_px' if i < 4 else 'bottom_error_px'
                    d = r[ck][i%4]
                    w.writerow([tag, name, '顶' if i < 4 else '底', 'ABCD'[i%4],
                                *(p or ['', '']), u, v,
                                *([u-p[0], v-p[1], d, d-base[ck][i%4]] if p else ['']*4)])


def main(inputs, lock, result, out):
    out.mkdir(parents=True, exist_ok=False)
    regression(inputs, lock, result, out/'R01')
    raw = load(inputs/'R02/capture.json')['preliminary_reference']
    real = Image.open(inputs/'R02'/raw).convert('RGB')
    cases = load(result/'cases.json')
    measurements(cases, out, load(inputs/'labels/blocks_visual_annotation.json'))
    comparison(real, result, out, cases)
    overlay(real, result, out, cases, inputs)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['inputs', 'lock', 'result', 'out']:
        p.add_argument(key, type=Path)
    main(**vars(p.parse_args()))
