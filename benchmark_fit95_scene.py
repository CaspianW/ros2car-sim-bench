"""在本地三张实拍图上复测完整命令和已载入模块的耗时。"""
import argparse
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import distributions
from pathlib import Path

REPO = Path(__file__).resolve().parent
CASES = ('R01', 'R02', 'R03')


def measure(images, out):
    out.mkdir(parents=True, exist_ok=False)
    runs = []

    def once(case, mode, entry=None):
        dest = out/mode/case
        image = images/(case+'.png')
        observations = REPO/'examples'/'fit95'/(case+'.json')
        args = ['--image',str(image),'--observations',str(observations),'--output',str(dest)]
        started = time.perf_counter()
        if entry is None:
            subprocess.run([sys.executable,'-B','-X','utf8',str(REPO/'reconstruct_scene.py'),*args],
                           cwd=REPO,check=True)
        elif entry(args) != 0:
            raise RuntimeError(f'{case} 未完成')
        seconds = time.perf_counter()-started
        files = ['scene.json','result.json','receipt.md','fpv.png','compare.png','overlay.png',
                 *[f'mask_observed_{i}.png' for i in range(3)]]
        if not all((dest/k).stat().st_size > 0 for k in files):
            raise RuntimeError(f'{case} 文件不全')
        report = json.loads((dest/'result.json').read_text(encoding='utf8'))
        if (report['coverage']['resolved'] != 3 or not report['scene_loader_verified']
                or report['search']['evaluated'] != 27):
            raise RuntimeError(f'{case} 场景不完整')
        hashes = {k:report[k+'_sha256'] for k in ('image','observations','scene')}
        if any(r['case']==case and hashes!=r['hashes'] for r in runs):
            raise RuntimeError(f'{case} 重复运行的输入或场景发生变化')
        runs.append(dict(case=case, mode=mode, wall_s=seconds, within_30s=seconds<=30,
                         hashes=hashes, stages_s=report['timing_s']))

    for mode in ('cli','repeat'):
        for case in CASES:
            once(case,mode)
    from reconstruct_scene import main
    once('R03','warmup',main)
    for case in CASES:
        once(case,'warm',main)
    info = dict(python=sys.version, system=platform.platform(),
                packages={d.name:d.version for d in distributions()
                          if d.name.lower() in ('mujoco','opencv-python-headless',
                                                'opencv-python','scipy','numpy','pillow')},
                runs=runs)
    (out/'timings.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
    for r in runs:
        print(f"{r['mode']:>7}  {r['case']}  {r['wall_s']:.3f} s")


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images',type=Path,required=True,help='含 R01.png、R02.png 和 R03.png 的目录')
    parser.add_argument('--output',type=Path,required=True,help='本轮新建的测量目录')
    opts=parser.parse_args()
    measure(opts.images.resolve(),opts.output.resolve())
