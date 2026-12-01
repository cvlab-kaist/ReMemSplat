"""ScanNet v2 long-sequence benchmark: scenes with >= 3000 frames, every 3rd frame of the whole sequence.

Input: <root>/<scene>/{color/*.jpg, depth/*.png, pose/*.txt, intrinsic/} as extracted from the .sens files of the
test scenes 0707-0806 with ScanNet's SensReader (EVALUATION.md). Writes <root>/<scene>/{color_s3, depth_s3,
pose_s3.txt}, the layout scripts/eval_sequence.py --dataset scannet reads.

usage: python scripts/prepare_scannet.py data/scannet
"""
import glob
import os
import shutil
import sys

import numpy as np

MIN, STRIDE = 3000, 3


def key(path):
    return int(os.path.basename(path).split('.')[0])


if __name__ == '__main__':
    root = sys.argv[1]
    for seq in sorted(os.listdir(root)):
        imgs = sorted(glob.glob(f'{root}/{seq}/color/*.jpg'), key=key)
        if len(imgs) < MIN:
            continue
        deps = sorted(glob.glob(f'{root}/{seq}/depth/*.png'), key=key)
        poses = sorted(glob.glob(f'{root}/{seq}/pose/*.txt'), key=key)
        assert len(imgs) == len(deps) == len(poses), seq
        cd, dd = f'{root}/{seq}/color_s3', f'{root}/{seq}/depth_s3'
        os.makedirs(cd, exist_ok=True)
        os.makedirs(dd, exist_ok=True)
        sel = list(zip(imgs[::STRIDE], deps[::STRIDE], poses[::STRIDE]))
        with open(f'{root}/{seq}/pose_s3.txt', 'w') as f:
            for i, (a, b, p) in enumerate(sel):
                shutil.copy(a, f'{cd}/frame_{i:04d}.jpg')
                shutil.copy(b, f'{dd}/frame_{i:04d}.png')
                f.write(' '.join(map(str, np.loadtxt(p).reshape(-1))) + '\n')
        print(seq, len(imgs), '->', len(sel), flush=True)
