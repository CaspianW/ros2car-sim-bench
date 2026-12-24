"""从锁定输出与原始 PNG 生成并列图和独立边线读数。"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from fit95_r02 import load
from fit95_r02_review import text, boundary
from fit95_r02_eval import as_mask


def compose(inputs, frozen, out):
    real = Image.open(inputs/load(inputs/'source.json')['frame']).convert('RGB')
    obs = load(inputs/'outline.json')['polygons']
    data = load(out/'measurements.json')
    canvas = Image.new('RGB',(1360,1280),'#f2f6f7')
    draw = ImageDraw.Draw(canvas)
    text(draw,(28,24),'R03   |   新摆位，无尺寸输入',32,bold=True)
    text(draw,(28,74),'640 × 480 原始视角。尺寸从可见角点估计，颜色只用于展示。没有足够底角的实例留空。',20)
    for index, tag in enumerate(['real','R02','R01','overlay']):
        x,y = 28+664*(index%2), 114+555*(index//2)
        titles = ['实车主帧  f001','R02 联合相机  ·  冻结候选','R01 旧相机  ·  对照','R02 与实车可见外沿']
        text(draw,(x,y),titles[index],22,bold=True)
        panel = real.copy() if tag in ['real','overlay'] else Image.open(out/f'{tag}.png')
        d = ImageDraw.Draw(panel)
        if tag in ['real','overlay']:
            for name,poly in obs.items():
                a = np.array(poly)
                if tag == 'real':
                    px = int(a[:,0].mean()) - 17
                    if name == 'I03':
                        py = int(a[:,1].max())+10
                    else:
                        py = int(a[:,1].min())-34
                    d.rounded_rectangle((px,py,px+39,py+25),radius=5,fill='#132e40')
                    text(d,(px+7,py+5),name,16,'#ffffff',True)
                else:
                    for k, color in [('real','#ffffff'),('sim','#ff2674')]:
                        if k=='real':
                            mask=as_mask(poly).astype('uint8')
                        elif data['R02'][name]['rendered']:
                            mask=cv2.imread(str(out/f'R02_{name}.png'),0)
                        else:
                            continue
                        pts=list(map(tuple,boundary(mask).tolist()))
                        d.line(pts+[pts[0]],fill='#192738',width=3)
                        d.line(pts+[pts[0]],fill=color,width=1)
        canvas.paste(panel,(x,y+34))
        if tag=='overlay':
            desc='白线为实车可见外沿，粉线为仿真实例。'
        elif tag=='real':
            desc='按顶面中心从左至右编号，排除桌面投影。'
        else:
            status = {'estimated':'估计','review_conditional':'待复核','review_single_pair':'单底角，未画',
                      'review_no_estimate':'拒估，未画'}
            desc='     '.join(name+'  '+status[s['decision']] for name,s in data[tag].items())
        text(draw,(x,y+524),desc,18)
    text(draw,(28,1234),'投影吻合度只反映画面几何。物理尺寸误差待实测，未验证拾取。',18,'#386070')
    canvas.save(out/'R03_first_view.png')
    zoom = Image.new('RGB',(1352,855),'#f2f6f7')
    draw = ImageDraw.Draw(zoom)
    text(draw,(26,22),'可见边线与留出底角',30,bold=True)
    text(draw,(26,73),'青色为未参与求解的实拍边段，粉色为模型轮廓。白圈为实车底角，黑色十字为去掉该角后的预测。',19)
    for j,key in enumerate(('R01','R02')):
        x=26+660*j
        text(draw,(x,120),key+('  旧相机' if j==0 else '  冻结候选'),22,bold=True)
        panel=real.crop((135,150,455,370)).resize((640,440))
        d=ImageDraw.Draw(panel)
        def pt(p):
            return (round((p[0]-135)*2+.5),round((p[1]-150)*2+.5))
        for k,(name,row) in enumerate(data[key].items()):
            y=632+54*k
            if not row['rendered']:
                text(draw,(x,y),f'{name}    底角不足，未绘制模型或计入轮廓分数',18)
                continue
            contour=boundary(cv2.imread(str(out/f'{key}_{name}.png'),0))
            trace=[pt(p) for p in contour]
            d.line(trace+[trace[0]],fill='#ff126c',width=3)
            for item in row['edge']['samples']:
                seg=[pt(p) for p in item['points_px']]
                d.line(seg,fill='#003c4a',width=5)
                d.line(seg,fill='#00ffeb',width=3)
            for item in row['held_out']:
                if item['predicted'] is None:
                    continue
                a,b=pt(item['target'])
                u,v=pt(item['predicted'])
                d.line([(a,b),(u,v)],fill='white',width=2)
                d.ellipse((a-6,b-6,a+6,b+6),outline='white',width=3)
                d.line([(u-6,v),(u+6,v)],fill='black',width=3)
                d.line([(u,v-6),(u,v+6)],fill='black',width=3)
            text(draw,(x,y),f"{name}    IoU  {row['visible_iou']:.4f}      边段到轮廓的 RMS  {row['edge']['rms_px']:.2f} px",18)
        zoom.paste(panel,(x,161))
    text(draw,(26,803),'每个十字来自单独的一次留角预测，与使用全部可见角点的轮廓分开计分。',18,'#386070')
    zoom.save(out/'R03_contours.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['inputs','frozen','out']:
        p.add_argument(arg,type=Path)
    compose(**vars(p.parse_args()))
