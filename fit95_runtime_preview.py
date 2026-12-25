"""只读已发布场景，或先运行原场景工具，再输出 SimEngine 的 640×480 首帧。

已有场景
    python -B fit95_runtime_preview.py --scene out/scene.json --output preview

从匿名角点开始
    python -B fit95_runtime_preview.py --observations corners.json --image scene.png --output out

两种入口均生成 runtime_fpv.png 和 runtime_preview.json。第二种还生成原工具的全部文件
和 runtime_compare.png。退出码 3 表示存在待复核件，预览仅显示已发布的块。
"""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from fit95_r02 import save, sha
from fit95_tool_input import DEFAULT_CAMERA, read_json
from fit95_tool_report import font
from reconstruct_scene import new_folder, reconstruct
from sim_engine import SimEngine, _PersistentOffscreenRenderer


def first_frame(scene):
    """同步执行 _run_loop 的首次发布，不启动线程、服务或物理步进。"""
    cfg = read_json(scene)
    if not isinstance(cfg, dict) or not isinstance(cfg.get('blocks'), list):
        raise ValueError('需要完整的场景 JSON')
    meta = cfg.pop('reconstruction', {})
    if not isinstance(meta, dict):
        raise ValueError('场景的 reconstruction 字段无效')
    engine = SimEngine(config_path=str(scene.resolve()), headless=True, record_dir=None)
    if engine._scene_config != cfg:
        raise ValueError('引擎载入后配置有变化，请使用场景工具原样发布的 scene.json')
    renderer = _PersistentOffscreenRenderer()
    ctx = {'_renderer': renderer}
    try:
        engine._init_context(ctx, engine._scene_config)
        if ctx.get('dist_maps_wide') is None or ctx.get('cam_wide_id', -1) < 0:
            raise ValueError('场景缺少 robot_cam_wide 或畸变映射')
        engine._render_and_publish(ctx, fps=20., force_perceive=True)
        if ctx['data'].time != 0 or engine._frame_seq != 1:
            raise RuntimeError('引擎没有停在初始发布帧')
        png = engine.get_frame_png()
        with Image.open(BytesIO(png)) as frame:
            if (frame.size != (640,480) or frame.mode != 'RGB'
                    or not np.array_equal(np.asarray(frame), engine._frame_fp_rgb)):
                raise RuntimeError('PNG 与引擎发布的 RGB 不一致')
        record = dict(camera='robot_cam_wide', time_s=float(ctx['data'].time),
                      frame_seq=engine._frame_seq, seed=cfg['seed'], mujoco=mujoco.__version__,
                      image_wh=[640,480], source='SimEngine.get_frame_png', blocks=len(cfg['blocks']),
                      reconstruction_status=meta.get('status'), runtime_png_sha256=hashlib.sha256(png).hexdigest(),
                      rgb_sha256=hashlib.sha256(engine._frame_fp_rgb.tobytes()).hexdigest())
        return png, record
    finally:
        renderer.close()


def compare_frames(out):
    """两图都取自本次命令，不混入其他运行目录的同名文件。"""
    with Image.open(out/'fpv.png') as static, Image.open(out/'runtime_fpv.png') as live:
        mae = float(cv2.absdiff(np.asarray(static),np.asarray(live)).mean())
        canvas = Image.new('RGB',(1352,626),'#f3f6f8')
        draw = ImageDraw.Draw(canvas)
        draw.text((24,16),'同一场景的第一视角',font=font(28,True),fill='#112f45')
        draw.text((1328,34),'640 × 480   /   t = 0.000 s',anchor='rm',font=font(18),fill='#305164')
        for x,frame,title,color in [(24,static,'静态几何图    fpv.png','#345b7c'),
                                    (688,live,'运行时首帧    runtime_fpv.png','#036957')]:
            draw.text((x,63),title,font=font(20,True),fill=color)
            canvas.paste(frame,(x,101))
        draw.text((24,590),'两图均为仿真输出。右图包含场景纹理和相机成像处理。',font=font(17),fill='#345063')
        draw.text((1328,604),f'RGB 平均绝对差   {mae:.2f} / 255',anchor='rm',font=font(17,True),fill='#164258')
        canvas.save(out/'runtime_compare.png')
    return mae


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--scene', type=Path, help='已有的完整 scene.json，不重新拟合')
    source.add_argument('--observations', type=Path, help='沿用原场景工具的角点 JSON')
    parser.add_argument('--image', type=Path)
    parser.add_argument('--camera', type=Path)
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--refine', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    scene = args.scene
    if scene and (args.image or args.camera or args.profile or args.refine):
        parser.error('--scene 模式直接使用场景内配置，不接受重建参数')
    try:
        out = new_folder(args.output)
        if scene is None:
            reconstruct(args.observations, out, image=args.image, camera=args.camera or DEFAULT_CAMERA,
                        profile=args.profile, refine_edges=args.refine)
            scene = out/'scene.json'
        fingerprint = sha(scene)
        png, record = first_frame(scene)
        if fingerprint != sha(scene):
            raise RuntimeError('预览过程中场景文件发生变化')
        record['scene_sha256'] = fingerprint
        (out/'runtime_fpv.png').write_bytes(png)
        if args.observations:
            record['static_png_sha256'] = sha(out/'fpv.png')
            record['static_rgb_mae'] = compare_frames(out)
        save(out/'runtime_preview.json', record)
    except (ValueError, OSError, RuntimeError, cv2.error, AssertionError, FloatingPointError) as err:
        print(f'预览失败  {err}', file=sys.stderr)
        return 2
    review = record['reconstruction_status']=='review'
    print('场景有待复核件，仅显示已发布块。' if review else '已生成运行时首帧。', (out/'runtime_fpv.png').resolve())
    return 3 if review else 0


if __name__=='__main__':
    sys.exit(main())
