"""CL-Splats Real-World loader (continual / changing-scene evaluation).

Layout (data/cl-splats-dataset/Real-World/{cone,cupboard,desk,room,shelf}):

    images/day_0_XXXX.png    t = 0: the base capture (123-175 views)
    images/day_1_XXXX.png    t = 1: the capture after the change (38-72 views)
    sparse/0/{cameras,images,points3D}.bin
                             one COLMAP reconstruction over both days (one shared world frame,
                             arbitrary scale), SIMPLE_PINHOLE / PINHOLE, every image registered

There is no official test split: as 3DGS (`llffhold`), every `test_stride`-th frame of each day
(in file order, i.e. capture order) is held out as that day's test view (index % stride == 0).

Frames come out in streaming order, as the Blender loader (cl_splats_blender.py):

    [day 0 context] [day 0 test] [day 1 context] [day 1 test]

phase 0 = day 0, phase 1 = day 1. Poses are camera-to-world in OpenCV axes (COLMAP's own);
intrinsics are pixel K at the stored image resolution.
"""
from __future__ import annotations

import os
import re
import struct
from pathlib import Path

import numpy as np

from splatfactory.datasets.cl_splats_blender import CLSplatsFrame, CLSplatsTask, _subsample

CL_SPLATS_REAL_ROOT = Path(os.environ.get("CL_SPLATS_ROOT", "data/cl-splats-dataset")) / "Real-World"
CL_SPLATS_REAL_SCENES = ("cone", "cupboard", "desk", "room", "shelf")
_NAME = re.compile(r"day_(\d+)_(\d+)\.\w+$")
# COLMAP model id -> (name, number of params). Only undistorted pinhole models are supported.
_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4)}


def _read(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def read_colmap_cameras(path: Path) -> dict[int, tuple[int, int, np.ndarray]]:
    """camera id -> (width, height, K [3, 3])."""
    cameras = {}
    with open(path, "rb") as f:
        for _ in range(_read(f, "Q")[0]):
            cam_id, model_id, width, height = _read(f, "iiQQ")
            if model_id not in _MODELS:
                raise ValueError(f"{path}: unsupported COLMAP camera model id {model_id}")
            params = _read(f, "d" * _MODELS[model_id][1])
            fx, fy, cx, cy = (params[0], params[0], params[1], params[2]) if model_id == 0 else params
            cameras[cam_id] = (width, height, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32))
    return cameras


def read_colmap_images(path: Path) -> dict[str, tuple[int, np.ndarray]]:
    """image name -> (camera id, c2w [4, 4] in OpenCV axes)."""
    images = {}
    with open(path, "rb") as f:
        for _ in range(_read(f, "Q")[0]):
            _, qw, qx, qy, qz, tx, ty, tz, cam_id = _read(f, "idddddddi")
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            f.seek(24 * _read(f, "Q")[0], 1)  # skip the 2D points (x, y, point3D id)
            q = np.array([qw, qx, qy, qz]) / np.linalg.norm([qw, qx, qy, qz])
            w, x, y, z = q
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            w2c = np.eye(4)
            w2c[:3, :3], w2c[:3, 3] = R, (tx, ty, tz)
            images[name.decode()] = (cam_id, np.linalg.inv(w2c).astype(np.float32))
    return images


def load_cl_splats_real_scene(root: Path, scene: str, base_views: int = 0, change_views: int = 0,
                              test_stride: int = 8, context_stride: int = 1) -> CLSplatsTask:
    """One scene: day 0 -> day 1.

    base_views / change_views: uniformly subsample each day's context after the test views are
    removed (0 = all). test_stride: every test_stride-th frame of each day is a test view.
    context_stride: keep every context_stride-th remaining context frame (before base/change_views).
    """
    from PIL import Image

    scene_dir = Path(root) / scene
    cameras = read_colmap_cameras(scene_dir / "sparse/0/cameras.bin")
    images = read_colmap_images(scene_dir / "sparse/0/images.bin")
    days: dict[int, list] = {}
    for name in sorted(images):
        m = _NAME.match(name)
        if m is None:
            raise ValueError(f"{scene}: unexpected image name {name}")
        days.setdefault(int(m.group(1)), []).append(name)
    if sorted(days) != [0, 1]:
        raise ValueError(f"{scene}: expected day_0 and day_1 images, got days {sorted(days)}")

    frames = []
    for phase, count in ((0, base_views), (1, change_views)):
        items = []
        for k, name in enumerate(days[phase]):
            path = scene_dir / "images" / name
            cam_id, c2w = images[name]
            width, height, K = cameras[cam_id]
            with Image.open(path) as im:
                if im.size != (width, height):
                    raise ValueError(f"{path}: image size {im.size} != COLMAP camera {(width, height)}")
            items.append((k, CLSplatsFrame(path, Path(name).stem, c2w, K.copy(), phase, False)))
        is_test = lambda k: test_stride > 0 and k % test_stride == 0  # noqa: E731
        context = _subsample([f for k, f in items if not is_test(k)][::context_stride], count)
        test = [CLSplatsFrame(f.path, f.frame_id, f.c2w, f.K, phase, True) for k, f in items if is_test(k)]
        frames += context + test
    return CLSplatsTask("Real-World", scene, tuple(frames))


def discover_cl_splats_real(root: Path = CL_SPLATS_REAL_ROOT, scenes=None, **kwargs) -> list[CLSplatsTask]:
    root = Path(root)
    return [load_cl_splats_real_scene(root, s, **kwargs) for s in CL_SPLATS_REAL_SCENES
            if (not scenes or s in scenes) and (root / s / "sparse/0/images.bin").is_file()]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Print the CL-Splats Real-World scene layout.")
    p.add_argument("--root", type=Path, default=CL_SPLATS_REAL_ROOT)
    p.add_argument("--base-views", type=int, default=0)
    p.add_argument("--change-views", type=int, default=0)
    p.add_argument("--test-stride", type=int, default=8)
    a = p.parse_args()
    for t in discover_cl_splats_real(a.root, base_views=a.base_views, change_views=a.change_views,
                                     test_stride=a.test_stride):
        counts = {(ph, te): len(t.indices(ph, te)) for ph in (0, 1) for te in (False, True)}
        centers = np.stack([f.c2w[:3, 3] for f in t.frames])
        d0 = centers[t.indices(0)].mean(0)
        d1 = centers[t.indices(1)].mean(0)
        print(f"{t.task}: day0 ctx {counts[0, False]} / test {counts[0, True]} / "
              f"day1 ctx {counts[1, False]} / test {counts[1, True]}  fx={t.frames[0].K[0, 0]:.1f}  "
              f"cam spread {np.linalg.norm(centers - centers.mean(0), axis=1).mean():.2f}  "
              f"day centers dist {np.linalg.norm(d0 - d1):.2f}")
