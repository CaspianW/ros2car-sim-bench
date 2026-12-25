"""把选型、模型读数、拟合和未参与求解的标注分开呈现。"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fit95_r02_eval import as_mask, rms


def point_errors(uv, targets):
    values = [None if p is None else float(np.linalg.norm(q-p)) for q,p in zip(uv,targets)]
    visible = [v for v in values if v is not None]
    return dict(count=len(visible), distance_px=values, rms_px=rms(visible) if visible else None)


def metrics(item, state, mask, occluded, used_top):
    uv = np.array(state['uv'])
    result = dict(fit_top=point_errors(uv[:4],used_top),
                  raw_top=point_errors(uv[:4],item['top']),
                  fit_bottom=point_errors(uv[4:],item['bottom']),
                  held_bottom=point_errors(uv[4:],item['check_bottom']),
                  simulated_xywh=cv2.boundingRect(mask.astype('uint8')), visible_iou=None,
                  reference_xywh=None, wh_signed_pct=None, reference='missing')
    outline = item['outline']
    if outline is not None:
        result['reference'] = 'outline_not_used_by_solver'
    else:
        base = [p for p in item['bottom'] if p is not None]
        if occluded or len(base)<2:
            return result
        outline = cv2.convexHull(np.array(item['top']+base, 'f')).reshape(-1,2)
        result['reference'] = 'fit_points_hull_proxy'
    ref = as_mask(outline)
    box = cv2.boundingRect(ref.astype('uint8'))
    if min(box[2:]) <= 0:
        raise ValueError(f"实例 {item['id']} 的轮廓取整后无面积")
    wh = np.array(result['simulated_xywh'][2:])
    result.update(reference_xywh=box, visible_iou=float((ref & mask).sum()/(ref | mask).sum()),
                  wh_signed_pct=(100*(wh-box[2:])/box[2:]).tolist())
    return result


def size_text(size):
    return '×'.join(str(int(x)) for x in size)


def number(x, places=2):
    return '未提供' if x is None else f'{x:.{places}f}'


def label(name):
    return ' '.join(str(name).split()).replace('|','｜').replace('<','〈').replace('>','〉').replace('`','｀')


def receipt(report):
    counts = report['coverage']
    search = report['search']
    lines = ['# 静态场景重建', '',
             f"已建模 {counts['resolved']}/{counts['input']} 件，待复核 {counts['review']} 件。"
             f"检查 {search['evaluated']} 种组合，排除 {search['rejected_overlap']} 种底面重叠。", '',
             '[第一视角](fpv.png) · [并列图](compare.png) · [场景](scene.json) · [读数](result.json)', '',
             '| ID | 规格 mm | X / Y mm | 偏航 | 分差 px | 仿真宽×高 px | IoU | 顶角拟合 RMS px | 留出底角 RMS px |',
             '|---|---|---|---|---|---|---|---|---|']
    notes = []
    for r in report['objects']:
        name = label(r['id'])
        gap = number(r['gap_px']) if r['gap_px'] is not None else '无可比分支'
        evidence = r['evidence']
        if evidence['joint']:
            win = r['candidates'][0]
            notes.append(f"- {name} 单件首选 {evidence['independent']}，全场候选 {evidence['joint']}。"
                         f"求解时顶角 RMS {number(win['top_rms_px'])} px，混合残差 {number(win['fit_px'])} px。")
        if evidence.get('refit_used'):
            notes.append(f"- {name} 参与了联合位姿修正，连续和写入场景后的足迹均已检查。")
        if evidence['conflict_review']:
            peers = '、'.join(f"{label(report['objects'][p['index']]['id'])}（{number(p['area_mm2'])} mm²）"
                             for p in evidence['conflicts'])
            j = evidence['suggested_bottom']
            if evidence['contrary_bottom']:
                point = next(p for p in evidence['bottom_comparison'] if p['index']==j)
                hint = (f"请核对 bottom[{j}] 与 top[{j}] 的对应关系。该底角的单件误差为"
                        f" {number(point['independent_px'])} px，改选后为 {number(point['joint_px'])} px。")
            else:
                hint = f"若可见，请沿 top[{j}] 补标 bottom[{j}]。若被挡住，留空并改用可见竖棱或另一视角。"
            notes.append(f"- {name} 的单件首选与以下邻件的候选足迹相交，{peers}。{hint}")
        if r['status'] != 'resolved':
            j = evidence['suggested_bottom']
            if not evidence['conflict_review'] and j is not None:
                notes.append(f"- {name} 若能看清 top[{j}] 下方的底角，请补标 bottom[{j}]。遮挡时留空，改用其他可见棱或视角。")
            lines.append(f'| {name} | 待复核 | 空 | 空 | {gap} | 空 | 空 | 空 | 空 |')
            detail = '，'.join(f"{v['label']} {size_text(v['size_mm'])}（{number(v['scene_score_px'])}）"
                               for v in r['candidates'] if v['scene_score_px'] is not None)
            notes.append(f"- {name} {'、'.join(r['reasons'])}。"+('可行候选及全场代价为 '+detail+'。' if detail else ''))
            continue
        m = r['metrics']
        x,y = r['state']['xyz_mm'][:2]
        iou = number(m['visible_iou'],4)
        if m['reference']=='fit_points_hull_proxy':
            iou += '（拟合点近似）'
        rows = [name, size_text(r['state']['size_mm']), f'{x:.1f} / {y:.1f}',
                number(r['state']['yaw_deg'])+'°', gap, size_text(m['simulated_xywh'][2:]), iou,
                number(m['fit_top']['rms_px']), number(m['held_bottom']['rms_px'])]
        lines.append('| '+' | '.join(rows)+' |')
        if r['confidence']=='image_supported':
            notes.append(f'- {name} 没有直接底角或竖棱约束，依赖整幅图像的可见侧面边缘与规格库。')
        for obj in r['occluded_by']:
            notes.append(f"- {name} 的预测投影有 {obj['pixels']} 个像素被 {label(obj['id'])} 挡住。")
    if not report['objects']:
        notes.append('显式空场，未添加默认积木。')
    if report['status']=='review':
        notes.append('待复核实例未写进场景。图中只显示已选件，部分遮挡关系可能因此变化。')
    return '\n'.join(lines+['']+notes+['',
        '相机固定为 R02 联合候选 508e29ae。规格来自允许重复的三种实测规格库。坐标取车体前方为 +X、左方为 +Y。',
        '求解按桌面高度 0 mm 计算。原仿真初始帧留有 0.4 mm 间隙，表中误差按实际渲染位置计算。',
        '全场代价越低越好。分差是强制该实例改用其他规格时的最小代价增量，不代表概率。',
        '顶角与输入底角用于求解。仅 check_bottom 和额外提供的 outline 从未参与选型。未做实物尺量、拾取或独立验收。',''])


@lru_cache(maxsize=12)
def font(size, bold=False):
    options = ['C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc',
               '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
               '/System/Library/Fonts/PingFang.ttc']
    for path in options:
        if Path(path).exists():
            return ImageFont.truetype(path,size)
    return ImageFont.load_default(size=size)


def comparison(path, image, fpv, report):
    n = len(report['objects'])
    width = 1352 if image is not None else 688
    canvas = Image.new('RGB',(width, 690+max(n,1)*47),'#f3f6f6')
    d = ImageDraw.Draw(canvas)

    def text(x,y,content,sz=19,ink='#15394a',bold=False):
        d.text((x,y),content,fill=ink,font=font(sz,bold),anchor='lt')

    text(24,22,'积木场景重建',30,bold=True)
    c = report['coverage']
    text(268,28,f"已建模 {c['resolved']} / {n}    ·    待复核 {c['review']}",20,'#026960',True)
    if image is not None:
        text(24,78,'实车   /   640 × 480',22,bold=True)
        canvas.paste(Image.fromarray(image[:,:,::-1]),(24,112))
    x = width-664
    text(x,78,'MuJoCo   /   固定相机第一视角',22,bold=True)
    canvas.paste(Image.fromarray(fpv[:,:,::-1]),(x,112))
    text(24,616,'实例',17,bold=True)
    text(178,616,'规格假设  mm',17,bold=True)
    text(358,616,'X / Y  mm',17,bold=True)
    text(538,616,'偏航角',17,bold=True)
    if image is not None:
        text(690,616,'仿真宽高  px',17,bold=True)
        text(868,616,'轮廓 IoU',17,bold=True)
        text(1110,616,'规格依据',17,bold=True)
    if not n:
        text(24,666,'空场景',19)
    for i, r in enumerate(report['objects']):
        y = 660+i*47
        d.line((24,y-13,width-24,y-13),fill='#d4dfe1')
        title = label(r['id'])
        if len(title)>7:
            title=title[:6]+'…'
        text(26,y,title,18,bold=True)
        if r['status']!='resolved':
            text(178,y,'待复核，未建模',18,'#a63624',True)
            text(358,y,r['reasons'][0][:15],16,'#a63624')
            continue
        row = r['state']
        text(178,y,size_text(row['size_mm']))
        text(358,y,' / '.join(f'{k:.1f}' for k in row['xyz_mm'][:2]))
        text(538,y,f"{row['yaw_deg']:.2f}°")
        if image is not None:
            m=r['metrics']
            text(690,y,size_text(m['simulated_xywh'][2:]))
            suffix='  拟合点近似' if m['reference']=='fit_points_hull_proxy' else ''
            text(868,y,number(m['visible_iou'],4)+suffix,17)
            text(1110,y,'顶角及图像侧边' if r['confidence']=='image_supported' else '底角或竖棱约束',18)
    canvas.save(path)


def overlay(path, image, masks, rows):
    drawing = image.copy()
    for mask, r in zip(masks,rows,strict=True):
        if mask is not None:
            contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(drawing,contours,-1,(24,38,55),3)
            cv2.drawContours(drawing,contours,-1,(184,245,34),1)
        outline=r['observation']['outline']
        if outline is not None:
            cv2.polylines(drawing,[np.rint(outline).astype('i')],True,(255,255,255),1)
        for p in r['observation']['check_bottom']:
            if p is not None:
                cv2.circle(drawing,tuple(np.rint(p).astype(int)),4,(47,29,249),2)
    Image.fromarray(drawing[:,:,::-1]).save(path)
