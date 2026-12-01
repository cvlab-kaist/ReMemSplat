"""CL-Splats Blender-Levels loader (continual / changing-scene evaluation).

Layout (data/cl-splats-dataset/Blender-Levels/Level-{1,2,3}):

    transforms_train.json, train/XXXX.png        t = 0: the base scene (200 views, no test split)
    {add,delete,move,multi}/transforms_{train,test}.json, {train,test}/XXXX.png
                                                 t = 1: the scene after one change (~50 train,
                                                 ~25 test views)

Each change folder is one task: base (t = 0) -> change (t = 1). All folders are rendered from
the same Blender world, so poses share one frame. Cameras are NeRF-synthetic style: OpenGL camera
axes, a single horizontal FOV (`camera_angle_x`), square pixels, principal point at the center.
Images are 960x540 RGBA with alpha = 255 everywhere (alpha is dropped).

Test views of a change mostly reuse base-trajectory cameras with the same file id (identical
pose), so the base image at that id is the t = 0 ground truth of the same camera. Those base
frames are held out of the base context (`base_test`) and give the "before the change" score.
Changed test cameras without a pose-identical base frame are kept only in the t = 1 test set.

Frames come out in streaming order:

    [base context] [base test] [change context] [change test]

with a phase id (0 = base, 1 = change) and an is_test flag per frame. Poses are camera-to-world
in OpenCV axes (right, down, forward); intrinsics are pixel K at the stored resolution.
"""
from __future__ import annotations

import os
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CL_SPLATS_BLENDER_ROOT = Path(os.environ.get("CL_SPLATS_ROOT", "data/cl-splats-dataset")) / "Blender-Levels"
CL_SPLATS_LEVELS = ("Level-1", "Level-2", "Level-3")
CL_SPLATS_TASKS = ("add", "delete", "move", "multi")
# OpenGL camera axes (right, up, back) -> OpenCV (right, down, forward).
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
# A base frame is the t = 0 ground truth of a test camera only if the poses agree this closely.
SAME_POSE_TOL = 1e-4


@dataclass(frozen=True)
class CLSplatsFrame:
    path: Path
    frame_id: str          # file stem, e.g. "0009" (ids are shared across phases)
    c2w: np.ndarray        # [4, 4] float32, OpenCV axes
    K: np.ndarray          # [3, 3] float32, pixels at the stored resolution
    phase: int             # 0 = base, 1 = change
    is_test: bool


@dataclass(frozen=True)
class CLSplatsTask:
    level: str
    task: str
    frames: tuple[CLSplatsFrame, ...]

    @property
    def name(self) -> str:
        return f"{self.level}/{self.task}"

    def indices(self, phase: int | None = None, test: bool | None = None) -> list[int]:
        return [i for i, f in enumerate(self.frames)
                if (phase is None or f.phase == phase) and (test is None or f.is_test == test)]


def _resolve_image(folder: Path, file_path: str) -> Path:
    """`file_path` is 'train/0001.png' in base jsons and 'test/0001' (no extension) in change jsons."""
    path = folder / file_path
    if path.suffix.lower() != ".png":
        path = path.with_name(path.name + ".png")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _read_transforms(folder: Path, split: str, image_size: tuple[int, int]) -> list[tuple[str, Path, np.ndarray, np.ndarray]]:
    """[(frame_id, path, c2w_cv, K)] in json order (= trajectory order)."""
    meta = json.loads((folder / f"transforms_{split}.json").read_text())
    w, h = image_size
    focal = 0.5 * w / math.tan(0.5 * float(meta["camera_angle_x"]))
    K = np.array([[focal, 0.0, 0.5 * w], [0.0, focal, 0.5 * h], [0.0, 0.0, 1.0]], dtype=np.float32)
    frames = []
    for frame in meta["frames"]:
        path = _resolve_image(folder, frame["file_path"])
        c2w = np.asarray(frame["transform_matrix"], dtype=np.float32) @ GL_TO_CV
        frames.append((path.stem, path, c2w, K.copy()))
    return frames


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size  # (w, h)


def _subsample(items: list, count: int) -> list:
    """`count` items uniformly over the trajectory (count <= 0 or >= len: all, in order)."""
    if count <= 0 or count >= len(items):
        return list(items)
    picks = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[i] for i in sorted(set(picks.tolist()))]


def load_cl_splats_task(root: Path, level: str, task: str, base_views: int = 0,
                        change_views: int = 0, base_test: bool = True) -> CLSplatsTask:
    """One base -> change task.

    base_views / change_views: uniformly subsample the context of each phase (0 = all views).
    The README notes ~15 uniformly sampled views per timestep are enough for 3DGS optimization.
    base_test: hold out the base frames whose camera equals a change test camera, as t = 0 test.
    """
    level_dir, task_dir = Path(root) / level, Path(root) / level / task
    size = _image_size(_resolve_image(level_dir, json.loads(
        (level_dir / "transforms_train.json").read_text())["frames"][0]["file_path"]))
    base = _read_transforms(level_dir, "train", size)
    change_train = _read_transforms(task_dir, "train", size)
    change_test = _read_transforms(task_dir, "test", size)
    for frames in (change_train, change_test):
        if _image_size(frames[0][1]) != size:
            raise ValueError(f"{level}/{task}: image size differs from the base scene")

    base_by_id = {fid: (path, c2w, K) for fid, path, c2w, K in base}
    base_test_ids = set()
    if base_test:
        for fid, _, c2w, _ in change_test:
            if fid in base_by_id and np.abs(base_by_id[fid][1] - c2w).max() < SAME_POSE_TOL:
                base_test_ids.add(fid)

    def make(items, phase, is_test):
        return [CLSplatsFrame(path, fid, c2w, K, phase, is_test) for fid, path, c2w, K in items]

    frames = (
        make(_subsample([f for f in base if f[0] not in base_test_ids], base_views), 0, False)
        + make([f for f in base if f[0] in base_test_ids], 0, True)
        + make(_subsample(change_train, change_views), 1, False)
        + make(change_test, 1, True)
    )
    return CLSplatsTask(level, task, tuple(frames))


def discover_cl_splats_blender(root: Path = CL_SPLATS_BLENDER_ROOT, levels=None, tasks=None,
                               **kwargs) -> list[CLSplatsTask]:
    """Every (level, task) pair present under root, filtered by `levels` / `tasks`."""
    root = Path(root)
    out = []
    for level in CL_SPLATS_LEVELS:
        if levels and level not in levels:
            continue
        for task in CL_SPLATS_TASKS:
            if tasks and task not in tasks:
                continue
            if (root / level / task / "transforms_train.json").is_file():
                out.append(load_cl_splats_task(root, level, task, **kwargs))
    return out


def read_rgb(path: Path) -> np.ndarray:
    """[H, W, 3] uint8 RGB (the RGBA renders are fully opaque)."""
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Print the CL-Splats Blender task layout.")
    p.add_argument("--root", type=Path, default=CL_SPLATS_BLENDER_ROOT)
    p.add_argument("--base-views", type=int, default=0)
    p.add_argument("--change-views", type=int, default=0)
    a = p.parse_args()
    for t in discover_cl_splats_blender(a.root, base_views=a.base_views, change_views=a.change_views):
        counts = {(ph, te): len(t.indices(ph, te)) for ph in (0, 1) for te in (False, True)}
        centers = np.stack([f.c2w[:3, 3] for f in t.frames])
        print(f"{t.name}: base ctx {counts[0, False]} / base test {counts[0, True]} / "
              f"change ctx {counts[1, False]} / change test {counts[1, True]}  "
              f"fx={t.frames[0].K[0, 0]:.1f}  cam radius {np.linalg.norm(centers, axis=1).mean():.2f}")
