"""Streaming evaluation of ReMemSplat on one or more sequences.

The model consumes the input views of a sequence chunk by chunk (24 views per chunk) and grows one map;
every --holdout-stride-th frame (default: every 3rd) is held out and never given to the model. Ground-truth
poses are used, and each sequence is brought to metric scale with DA3 depth (as in training). After every
evaluated chunk the accumulated map is rendered at the held-out views of the frames seen so far; the last row of
<output>/<sequence>/metrics.csv is the final map (PSNR / SSIM / LPIPS, number of Gaussians).

Datasets (--dataset): tartanair (V1), tartanair_v2, oxford_spires_seq (full sequences), oxford_spires (NVS
benchmark scenes), scannet, cl_splats_blender, cl_splats_real. See EVALUATION.md for the data layout and the
benchmark protocols (scripts/run_benchmark.py runs them).

usage:
  python scripts/eval_sequence.py --conf rememsplat_refiner --checkpoint pretrained_weight/rememsplat_generator.tar \
      --dataset tartanair_v2 --sequence NordicHarbor/Data_easy/P000 --total-frames 768 --output outputs/eval
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import open_dict
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from splatfactory import models  # noqa: E402
from splatfactory.gaussians import Gaussians  # noqa: E402
from splatfactory.geometry import Camera, Pose  # noqa: E402
from splatfactory.models.metrics import calculate_lpips, calculate_psnr, calculate_ssim  # noqa: E402
from splatfactory.utils import experiments  # noqa: E402
from splatfactory.utils.image import ImagePreprocessor  # noqa: E402
from splatfactory.utils.ply import save_ply  # noqa: E402
from splatfactory.utils.streaming_chunks import chunk_ranges  # noqa: E402
from splatfactory.datasets.cl_splats_blender import (  # noqa: E402
    CL_SPLATS_BLENDER_ROOT, CL_SPLATS_LEVELS, CL_SPLATS_TASKS, discover_cl_splats_blender)
from splatfactory.datasets.cl_splats_real import (  # noqa: E402
    CL_SPLATS_REAL_ROOT, CL_SPLATS_REAL_SCENES, discover_cl_splats_real)

CV_TO_NED = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float32)

@dataclass(frozen=True)
class Sequence:
    name: str
    directory: Path
    image_paths: tuple[Path, ...]
    poses_c2w: torch.Tensor
    # Per-frame K [N, 3, 3] at the stored image resolution (None: the fixed TartanAir camera).
    intrinsics: torch.Tensor | None = None
    # Held-out frame indices given by the dataset (None: every --holdout-stride-th frame).
    holdout: tuple[int, ...] | None = None
    # Per-frame fisheye camera [N, 8] (fx, fy, cx, cy, k1..k4) of the stored images, which are
    # undistorted to `intrinsics` (FISHEYE_TARGET_SIZE) when read (None: stored images are pinhole).
    fisheye: torch.Tensor | None = None
    # Per-frame scene time step (CL-Splats: 0 = base, 1 = after the change; None: one static
    # scene). Chunks never straddle two phases and a chunk is scored on its phase's held-out views.
    phases: tuple[int, ...] | None = None
    # Stored pinhole camera (fx, fy, cx, cy, k1, k2, p1, p2, k3) of the images, undistorted when read
    # to `intrinsics` (TUM RGB-D: same focal, principal point at the image center; None: as stored).
    radtan: tuple[float, ...] | None = None
    # Per-frame K [N, 3, 3] of the stored (undistorted) images when they are resampled to
    # `intrinsics` on read (Oxford NVS with --oxford-center-pp: principal point moved to the center).
    source_intrinsics: torch.Tensor | None = None


# Dataset roots (override with the environment variables or --data-root); layouts in EVALUATION.md.
DATA = Path(os.environ.get("REMEMSPLAT_DATA", ROOT / "data"))
TARTANAIR_ROOT = Path(os.environ.get("TARTANAIR_ROOT", DATA / "tartanair"))          # <scene>/<Easy|Hard>/<Pxxx>/image_left
TARTANAIR_V2_ROOT = Path(os.environ.get("TARTANAIR_V2_ROOT", DATA / "tartanair_v2"))  # <env>/Data_easy/<Pxxx>/image_lcam_front
SCANNET_ROOT = Path(os.environ.get("SCANNET_ROOT", DATA / "scannet"))                # <scene>/color_s3, pose_s3.txt, intrinsic/
OXFORD_SPIRES_ROOT = Path(os.environ.get("OXFORD_SPIRES_ROOT", DATA / "oxford_spires/novel_view_synthesis_benchmark/extracted"))
OXFORD_SEQUENCES_ROOT = Path(os.environ.get("OXFORD_SEQUENCES_ROOT", DATA / "oxford_spires/sequences"))
# Oxford fisheye images are undistorted to the pinhole of the NVS benchmark images (1000 x 536, f = 268),
# so the 252 px center crop sees the same field of view.
FISHEYE_TARGET_SIZE = (1000, 536)
FISHEYE_TARGET_K = np.array([[268.0, 0.0, 500.0], [0.0, 268.0, 268.0], [0.0, 0.0, 1.0]], dtype=np.float32)
_UNDISTORT_MAPS: dict = {}
# nerfstudio / OpenGL camera axes (right, up, back) -> OpenCV (right, down, forward).
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # model
    p.add_argument("--conf", default="rememsplat_refiner",
                   help="rememsplat_refiner (full model), rememsplat_refiner_long (1000+ views), rememsplat_noref")
    p.add_argument("--checkpoint", type=Path, default=ROOT / "pretrained_weight/rememsplat_generator.tar",
                   help="generator weights (the refiner weights come from the config's joint_refiner.init)")
    p.add_argument("--chunk-size", type=int, default=24, help="input views per streaming chunk")
    p.add_argument("--novelty-render-views", type=int, default=0,
                   help="render the map for the spatial memory in groups of this many views (less memory, same result)")
    # data
    p.add_argument("--dataset", default="tartanair",
                   choices=["tartanair", "tartanair_v2", "oxford_spires", "oxford_spires_seq", "scannet",
                            "cl_splats_blender", "cl_splats_real"])
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--scene", nargs="*", default=[], help="TartanAir V1 scenes")
    p.add_argument("--difficulty", nargs="*", default=[], choices=["Easy", "Hard"])
    p.add_argument("--sequence", nargs="*", default=[], help="sequence names (dataset specific)")
    p.add_argument("--max-sequences", type=int, default=0)
    p.add_argument("--total-frames", "--max-frames", dest="max_frames", type=int, default=384,
                   help="frames used per sequence (evenly spaced for TartanAir V2 / ScanNet, the first ones otherwise)")
    p.add_argument("--frame-step", type=int, default=1)
    p.add_argument("--holdout-stride", type=int, default=3, help="every n-th frame is held out")
    p.add_argument("--resize", type=int, default=252)
    p.add_argument("--oxford-cameras", default="cam0", choices=["cam0", "cam0_input", "all"])
    p.add_argument("--oxford-split", default="stride", choices=["stride", "cross", "official"])
    p.add_argument("--oxford-center-pp", action="store_true")
    p.add_argument("--oxford-max-inputs", type=int, default=0)
    p.add_argument("--tum-pose-interp", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--cl-scene", nargs="*", default=[])
    p.add_argument("--cl-level", nargs="*", default=[])
    p.add_argument("--cl-task", nargs="*", default=[])
    p.add_argument("--cl-base-views", type=int, default=24)
    p.add_argument("--cl-change-views", type=int, default=0)
    p.add_argument("--cl-test-stride", type=int, default=8)
    p.add_argument("--cl-context-stride", type=int, default=1)
    p.add_argument("--cl-phases", nargs="*", type=int, default=[])
    # metric depth (scale normalization)
    p.add_argument("--normalization", default="depth", choices=["depth", "pose"])
    p.add_argument("--depth-model", default="depth-anything/DA3NESTED-GIANT-LARGE")
    p.add_argument("--depth-process-res", type=int, default=504)
    p.add_argument("--depth-max-views", type=int, default=8)
    p.add_argument("--depth-cache", type=Path, default=None, help="cache DA3 depths here (reused by later runs)")
    # evaluation and outputs
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--eval-every", type=int, default=1000000, help="also score the map every n chunks (the last is always scored)")
    p.add_argument("--render-batch-size", type=int, default=4)
    p.add_argument("--fixed-vis-views", type=int, default=12)
    p.add_argument("--anchor-eval-views", type=int, default=4)
    p.add_argument("--metric-size", type=int, default=None)
    p.add_argument("--save-renders", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-map", action="store_true", help="save the final map (global_gaussians.pt / .ply)")
    p.add_argument("--save-map-snapshots", type=int, default=0, help="also save the map after n evenly spaced chunks")
    p.add_argument("--per-view-psnr", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.chunk_size = max(2, args.chunk_size)
    return args


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def holdout_ids(seq: Sequence, n: int, args: argparse.Namespace) -> set[int]:
    """Evaluation-only frames: the dataset's split, else every --holdout-stride-th frame."""
    if seq.holdout is not None:
        return set(seq.holdout)
    return set(range(args.holdout_stride - 1, n, args.holdout_stride)) if args.holdout_stride > 0 else set()


def discover_oxford_spires(args: argparse.Namespace) -> list[Sequence]:
    """Oxford Spires NVS benchmark sequences (nerfstudio transforms_train_eval.json, undistorted
    pinhole cameras). Frames are ordered by timestamp; the sequence name carries the camera and
    split options (it also keys the depth cache)."""
    selected = []
    for seq_dir in sorted(p for p in args.data_root.iterdir() if (p / "transforms_train_eval.json").is_file()):
        if args.sequence and seq_dir.name not in args.sequence:
            continue
        meta = json.loads((seq_dir / "transforms_train_eval.json").read_text())
        frames = []
        for frame in meta["frames"]:
            path = seq_dir / frame["file_path"]
            split, stamp = path.stem.split("_", 1)  # train_<sec.nsec> | eval_<sec.nsec>
            if args.oxford_cameras == "cam0" and "_cam0_" not in path.parent.name:
                continue
            if args.oxford_cameras == "cam0_input" and split == "train" and "_cam0_" not in path.parent.name:
                continue  # the input is the cam0 video; every camera's eval image is held out
            if args.oxford_split == "stride" and split != "train":
                continue
            K = np.array([[frame["fl_x"], 0, frame["cx"]], [0, frame["fl_y"], frame["cy"]], [0, 0, 1]],
                         dtype=np.float32)
            frames.append((float(stamp), path.name, path, split == "eval", K,
                           np.asarray(frame["transform_matrix"], dtype=np.float32) @ GL_TO_CV))
        frames.sort(key=lambda f: (f[0], f[1]))
        if args.oxford_cameras == "cam0_input":
            if args.oxford_split != "official":
                raise ValueError("oxford_spires with cam0_input: use --oxford-split official")
            inputs = [i for i, f in enumerate(frames) if not f[3]]
            if args.oxford_max_inputs and len(inputs) > args.oxford_max_inputs:
                keep = set(inputs[j] for j in np.linspace(0, len(inputs)-1, args.oxford_max_inputs).round().astype(int))
                frames = [f for i, f in enumerate(frames) if f[3] or i in keep]
        elif args.oxford_cameras == "cam0" and args.oxford_split == "official" and args.oxford_max_inputs:
            # cam0 in, cam0 eval images held out: the same even subsample of the train images
            inputs = [i for i, f in enumerate(frames) if not f[3]]
            if len(inputs) > args.oxford_max_inputs:
                keep = set(inputs[j] for j in np.linspace(0, len(inputs)-1, args.oxford_max_inputs).round().astype(int))
                frames = [f for i, f in enumerate(frames) if f[3] or i in keep]
        else:
            frames = frames[:: args.frame_step][: args.max_frames]
        if len(frames) < args.chunk_size:
            continue
        if args.oxford_split == "official":
            holdout = tuple(i for i, f in enumerate(frames) if f[3])
        elif args.oxford_cameras == "all" and args.holdout_stride > 0:
            # Every --holdout-stride-th frame of each camera: the merged order repeats the cameras,
            # so a stride over it would hold out one whole camera (a direction no context sees).
            seen, held = {}, []
            for i, f in enumerate(frames):
                k = seen[f[2].parent.name] = seen.get(f[2].parent.name, -1) + 1
                if k % args.holdout_stride == args.holdout_stride - 1:
                    held.append(i)
            holdout = tuple(held)
        else:
            holdout = None  # every --holdout-stride-th frame, as TartanAir
        K = np.stack([f[4] for f in frames])
        source = None
        if args.oxford_center_pp:
            source = torch.from_numpy(K.copy())
            for k, f in zip(K, frames):
                w, h = Image.open(f[2]).size
                k[0, 2], k[1, 2] = w / 2, h / 2
        selected.append(Sequence(
            f"{seq_dir.name}/{args.oxford_cameras}_{args.oxford_split}" + ("_cpp" if args.oxford_center_pp else ""),
            seq_dir, tuple(f[2] for f in frames), torch.from_numpy(np.stack([f[5] for f in frames])),
            intrinsics=torch.from_numpy(K), holdout=holdout, source_intrinsics=source))
        if args.max_sequences and len(selected) >= args.max_sequences:
            break
    return selected


def discover_oxford_sequences(args: argparse.Namespace) -> list[Sequence]:
    """Oxford Spires full sequences (processed/colmap/transforms_colmap.json, OPENCV_FISHEYE).
    COLMAP-registered frames ordered by timestamp, undistorted to FISHEYE_TARGET_K when read;
    no official split, so every --holdout-stride-th frame (of each camera with all cameras)."""
    if args.oxford_split == "official":
        raise ValueError("oxford_spires_seq has no official split: use --oxford-split stride | cross")
    if (args.oxford_split == "cross") != (args.oxford_cameras == "cam0_input"):
        raise ValueError("oxford_spires_seq: --oxford-split cross goes with --oxford-cameras cam0_input")
    selected = []
    for seq_dir in sorted(p for p in args.data_root.iterdir()
                          if (p / "processed/colmap/transforms_colmap.json").is_file()):
        if args.sequence and seq_dir.name not in args.sequence:
            continue
        colmap = seq_dir / "processed/colmap"
        meta = json.loads((colmap / "transforms_colmap.json").read_text())
        if meta.get("camera_model") != "OPENCV_FISHEYE":
            raise ValueError(f"{seq_dir.name}: expected OPENCV_FISHEYE, got {meta.get('camera_model')}")
        frames = []
        for frame in meta["frames"]:
            path = colmap / frame["file_path"]
            if args.oxford_cameras == "cam0" and "_cam0_" not in path.parent.name:
                continue
            if not path.is_file():
                continue
            camera = [frame[k] for k in ("fl_x", "fl_y", "cx", "cy", "k1", "k2", "k3", "k4")]
            frames.append((float(path.stem), path.name, path, np.asarray(camera, dtype=np.float32),
                           np.asarray(frame["transform_matrix"], dtype=np.float32) @ GL_TO_CV))
        frames.sort(key=lambda f: (f[0], f[1]))
        if args.oxford_split == "cross":
            # Input: the first cam0 frames (a consecutive video); held out: the cam1 / cam2 images
            # taken within that video's time span (same time, other viewing directions).
            front = [f for f in frames if "_cam0_" in f[2].parent.name]
            front = front[: args.oxford_max_inputs] if args.oxford_max_inputs else front
            if len(front) < args.chunk_size:
                continue
            t0, t1 = front[0][0], front[-1][0]
            side = [f for f in frames if "_cam0_" not in f[2].parent.name and t0 <= f[0] <= t1]
            frames = sorted(front+side, key=lambda f: (f[0], f[1]))
            holdout = tuple(i for i, f in enumerate(frames) if "_cam0_" not in f[2].parent.name)
            selected.append(Sequence(
                f"{seq_dir.name}/{args.oxford_cameras}_{args.oxford_split}", seq_dir,
                tuple(f[2] for f in frames), torch.from_numpy(np.stack([f[4] for f in frames])),
                intrinsics=torch.from_numpy(np.repeat(FISHEYE_TARGET_K[None], len(frames), 0)),
                holdout=holdout, fisheye=torch.from_numpy(np.stack([f[3] for f in frames]))))
            if args.max_sequences and len(selected) >= args.max_sequences:
                break
            continue
        frames = frames[:: args.frame_step][: args.max_frames]
        if len(frames) < args.chunk_size:
            continue
        holdout = None  # every --holdout-stride-th frame, as TartanAir
        if args.oxford_cameras == "all" and args.holdout_stride > 0:
            seen, held = {}, []
            for i, f in enumerate(frames):
                k = seen[f[2].parent.name] = seen.get(f[2].parent.name, -1) + 1
                if k % args.holdout_stride == args.holdout_stride - 1:
                    held.append(i)
            holdout = tuple(held)
        selected.append(Sequence(
            f"{seq_dir.name}/{args.oxford_cameras}_{args.oxford_split}", seq_dir,
            tuple(f[2] for f in frames), torch.from_numpy(np.stack([f[4] for f in frames])),
            intrinsics=torch.from_numpy(np.repeat(FISHEYE_TARGET_K[None], len(frames), 0)),
            holdout=holdout, fisheye=torch.from_numpy(np.stack([f[3] for f in frames]))))
        if args.max_sequences and len(selected) >= args.max_sequences:
            break
    return selected


def discover_cl_splats(args: argparse.Namespace) -> list[Sequence]:
    """CL-Splats Blender-Levels: one sequence per (level, change) task, in streaming order
    [base context, base test, change context, change test] (splatfactory/datasets/cl_splats_blender.py).
    Base test = the base frames at the change test cameras with an identical pose (t = 0 GT)."""
    if args.dataset == "cl_splats_real":  # day_0 -> day_1; test = every --cl-test-stride-th frame per day
        tasks = discover_cl_splats_real(args.data_root, scenes=args.cl_scene, base_views=args.cl_base_views,
                                        change_views=args.cl_change_views, test_stride=args.cl_test_stride,
                                        context_stride=args.cl_context_stride)
    else:
        tasks = discover_cl_splats_blender(args.data_root, levels=args.cl_level, tasks=args.cl_task,
                                           base_views=args.cl_base_views, change_views=args.cl_change_views)
    selected = []
    for task in tasks:
        # --cl-phases: keep only these scene states (e.g. 0 = the base capture alone).
        frames = tuple(f for f in task.frames if not args.cl_phases or f.phase in args.cl_phases)
        selected.append(Sequence(
            f"{task.level}/{task.task}", args.data_root / task.task if task.level == "Real-World"
            else args.data_root / task.level, tuple(f.path for f in frames),
            torch.from_numpy(np.stack([f.c2w for f in frames])),
            intrinsics=torch.from_numpy(np.stack([f.K for f in frames])),
            holdout=tuple(i for i, f in enumerate(frames) if f.is_test), phases=tuple(f.phase for f in frames)))
        if args.max_sequences and len(selected) >= args.max_sequences:
            break
    return selected


def context_chunk_ranges(seq: Sequence, context_ids: list[int], model, single_chunk: bool = False):
    """Model chunk ranges over the context views. With phases, each phase is chunked on its own
    (--single-chunk: one chunk per phase) so no chunk mixes two scene states; returns None
    without phases, i.e. the model's own chunking."""
    if seq.phases is None:
        return None
    ranges, start = [], 0
    phase_of = [seq.phases[i] for i in context_ids]
    while start < len(phase_of):
        end = start
        while end < len(phase_of) and phase_of[end] == phase_of[start]:
            end += 1
        size = end - start if single_chunk else int(model.conf.streaming.chunk_size)
        ranges.extend((start + s, start + e) for s, e in chunk_ranges(end - start, size))
        start = end
    return ranges


def chunk_eval_ids(seq: Sequence, holdout: set[int], source_ids: list[int], last: bool) -> list[int]:
    """Held-out views scored after a chunk. Static scenes: the views up to the chunk's last frame
    (every one in the final row with a dataset split). Phases: the held-out views of the chunk's
    phase, the scene state the map should show now."""
    if seq.phases is not None:
        phase = seq.phases[max(source_ids)]
        return sorted(i for i in holdout if seq.phases[i] == phase)
    prefix_end = max(source_ids)
    # The final row scores every held-out frame, as the one-shot evaluation: a dataset split may
    # hold out frames after the last context frame (Oxford Spires out-of-sequence views), and with
    # the stride holdout the sequence's last frame is held out whenever its index is 2 mod 3
    # (horizons 192 / 384 / 768 / 1536, Oxford 384, TUM 192), which a prefix rule would drop.
    return sorted(i for i in holdout if i <= prefix_end or last)


def read_rgb(seq: Sequence, i: int) -> np.ndarray:
    """Frame i as RGB uint8, fisheye frames undistorted to FISHEYE_TARGET_K."""
    path = seq.image_paths[i]
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise IOError(f"Could not read {path}")
    if seq.fisheye is not None:
        params = tuple(round(float(x), 6) for x in seq.fisheye[i])
        if params not in _UNDISTORT_MAPS:
            fx, fy, cx, cy, *dist = params
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
            _UNDISTORT_MAPS[params] = cv2.fisheye.initUndistortRectifyMap(
                K, np.array(dist), np.eye(3), FISHEYE_TARGET_K.astype(np.float64), FISHEYE_TARGET_SIZE,
                cv2.CV_16SC2)
        image = cv2.remap(image, *_UNDISTORT_MAPS[params], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if seq.source_intrinsics is not None:
        h, w = image.shape[:2]
        src, dst = seq.source_intrinsics[i].double().numpy(), seq.intrinsics[i].double().numpy()
        key = ("pinhole", tuple(src.ravel().round(4)), tuple(dst.ravel().round(4)), w, h)
        if key not in _UNDISTORT_MAPS:
            _UNDISTORT_MAPS[key] = cv2.initUndistortRectifyMap(src, None, None, dst, (w, h), cv2.CV_16SC2)
        image = cv2.remap(image, *_UNDISTORT_MAPS[key], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if seq.radtan is not None:
        h, w = image.shape[:2]
        key = ("radtan", seq.radtan, w, h)
        if key not in _UNDISTORT_MAPS:
            fx, fy, cx, cy, *dist = seq.radtan
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
            _UNDISTORT_MAPS[key] = cv2.initUndistortRectifyMap(K, np.array(dist), None, seq.intrinsics[i].double().numpy(),
                                                               (w, h), cv2.CV_16SC2)
        image = cv2.remap(image, *_UNDISTORT_MAPS[key], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def discover_tartanair_v2(args: argparse.Namespace) -> list[Sequence]:
    """TartanAir V2 front-left camera: --total-frames frames evenly spaced over the whole trajectory
    (every --holdout-stride-th sampled frame held out), GT NED poses as TartanAir V1."""
    selected = []
    for traj_dir in sorted(args.data_root.glob("*/Data_easy/P*")):
        name = str(traj_dir.relative_to(args.data_root))
        if args.sequence and name not in args.sequence:
            continue
        paths = sorted((traj_dir / "image_lcam_front").glob("*.png"))
        raw = np.loadtxt(traj_dir / "pose_lcam_front.txt", dtype=np.float32).reshape(-1, 7)
        n = min(len(paths), len(raw))
        keep = np.linspace(0, n - 1, min(n, args.max_frames)).round().astype(int) if args.max_frames else np.arange(n)
        if len(keep) < args.chunk_size:
            continue
        raw, paths = raw[keep], tuple(paths[i] for i in keep)
        c2w = np.tile(np.eye(4, dtype=np.float32), (len(keep), 1, 1))
        c2w[:, :3, :3] = Rotation.from_quat(raw[:, 3:7]).as_matrix() @ CV_TO_NED
        c2w[:, :3, 3] = raw[:, :3]
        K = np.array([[320.0, 0, 320.0], [0, 320.0, 320.0], [0, 0, 1]], dtype=np.float32)
        selected.append(Sequence(name, traj_dir, paths, torch.from_numpy(c2w),
                                 intrinsics=torch.from_numpy(np.repeat(K[None], len(keep), 0))))
        if args.max_sequences and len(selected) >= args.max_sequences:
            break
    return selected


def discover_scannet(args: argparse.Namespace) -> list[Sequence]:
    """ScanNet v2 stride-3 sequences (color_s3 / pose_s3.txt): frames without a valid pose are
    dropped, then --total-frames of them evenly spaced (all when there are fewer); every
    --holdout-stride-th one is held out. The color camera's principal point is ~(6, 2) px off
    center: the images are resampled to the same focal with the principal point at the center."""
    selected = []
    for scene_dir in sorted(p for p in args.data_root.iterdir() if (p / "color_s3").is_dir()):
        if args.sequence and scene_dir.name not in args.sequence:
            continue
        paths = sorted((scene_dir / "color_s3").glob("frame_*.jpg"))
        poses = np.loadtxt(scene_dir / "pose_s3.txt", dtype=np.float64).reshape(-1, 4, 4)
        assert len(paths) == len(poses), scene_dir
        valid = np.flatnonzero(np.isfinite(poses).all(axis=(1, 2)))
        keep = valid if not args.max_frames or len(valid) <= args.max_frames else \
            valid[np.linspace(0, len(valid) - 1, args.max_frames).round().astype(int)]
        if len(keep) < args.chunk_size:
            continue
        src = np.loadtxt(scene_dir / "intrinsic/intrinsic_color.txt", dtype=np.float32)[:3, :3]
        w, h = Image.open(paths[0]).size
        dst = src.copy()
        dst[0, 2], dst[1, 2] = w / 2, h / 2
        n = len(keep)
        selected.append(Sequence(
            scene_dir.name, scene_dir, tuple(paths[i] for i in keep), torch.from_numpy(poses[keep].astype(np.float32)),
            intrinsics=torch.from_numpy(np.repeat(dst[None], n, 0)),
            source_intrinsics=torch.from_numpy(np.repeat(src[None], n, 0))))
        if args.max_sequences and len(selected) >= args.max_sequences:
            break
    return selected


def discover_sequences(args: argparse.Namespace) -> list[Sequence]:
    if args.dataset == "oxford_spires":
        return discover_oxford_spires(args)
    if args.dataset == "oxford_spires_seq":
        return discover_oxford_sequences(args)
    if args.dataset == "tartanair_v2":
        return discover_tartanair_v2(args)
    if args.dataset == "scannet":
        return discover_scannet(args)
    if args.dataset in ("cl_splats_blender", "cl_splats_real"):
        return discover_cl_splats(args)
    selected = []
    scenes = sorted(p for p in args.data_root.iterdir() if p.is_dir())
    for scene in scenes:
        if args.scene and scene.name not in args.scene:
            continue
        for difficulty in ("Easy", "Hard"):
            if args.difficulty and difficulty not in args.difficulty:
                continue
            mode_dir = scene / difficulty
            if not mode_dir.is_dir():
                continue
            for seq_dir in sorted(p for p in mode_dir.iterdir() if p.is_dir()):
                relative = f"{scene.name}/{difficulty}/{seq_dir.name}"
                if args.sequence and seq_dir.name not in args.sequence and relative not in args.sequence:
                    continue
                image_dir, pose_file = seq_dir / "image_left", seq_dir / "pose_left.txt"
                if not image_dir.is_dir() or not pose_file.is_file():
                    continue
                paths = sorted(image_dir.glob("*_left.png"))
                raw = np.loadtxt(pose_file, dtype=np.float32).reshape(-1, 7)
                n = min(len(paths), len(raw))
                indices = np.arange(0, n, args.frame_step)[: args.max_frames]
                if len(indices) < args.chunk_size:
                    continue
                raw, paths = raw[indices], tuple(paths[i] for i in indices)
                c2w = np.tile(np.eye(4, dtype=np.float32), (len(indices), 1, 1))
                # TartanAir quaternion is xyzw and rotates camera NED into world NED.
                # ZipSplat uses OpenCV camera axes (right, down, forward).
                c2w[:, :3, :3] = Rotation.from_quat(raw[:, 3:7]).as_matrix() @ CV_TO_NED
                c2w[:, :3, 3] = raw[:, :3]
                selected.append(Sequence(relative, seq_dir, paths, torch.from_numpy(c2w)))
                if args.max_sequences and len(selected) >= args.max_sequences:
                    return selected
    return selected


def load_sequence(seq: Sequence, resize: int) -> dict:
    preprocessor = ImagePreprocessor({"resize": resize, "edge_divisible_by": 14})
    images, cameras = [], []
    for i, path in enumerate(seq.image_paths):
        image = read_rgb(seq, i)
        h, w = image.shape[:2]
        if seq.intrinsics is not None:
            K = seq.intrinsics[i].clone()
        else:
            # Official TartanAir left camera: fx=fy=320, cx=320, cy=240 at 640x480.
            K = torch.tensor([[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]])
            # Scale defensively if a sequence was stored at a non-standard resolution.
            K[0] *= w / 640.0
            K[1] *= h / 480.0
        if seq.intrinsics is not None:
            # The principal point is off-center: the stored size, not 2 * (cx, cy).
            camera = Camera(torch.stack([torch.tensor(float(w)), torch.tensor(float(h)),
                                         K[0, 0], K[1, 1], K[0, 2], K[1, 2]]))
        else:
            camera = Camera.from_calibration_matrix(K)
        item = preprocessor(image, aspect_ratio=1.0)
        images.append(item["image"])
        cameras.append(camera.compose_image_transform(item["transform"]).data_)
    return {
        "image": torch.stack(images),
        "camera": Camera(torch.stack(cameras)),
        "pose": Pose.from_4x4mat(seq.poses_c2w),
        "index": torch.arange(len(images), dtype=torch.float32)[:, None],
    }


def attach_metric_depths(data: dict, seq: Sequence, args: argparse.Namespace, device: torch.device,
                         group_bounds=None, group_input_starts=None, index_groups=None,
                         cache_tag=None) -> dict:
    """Attach DA3 metric depth using GT cameras, matching the training pipeline.

    index_groups: optional [(support, frames), ...] covering every frame once; DA3 runs once per
    group on support + frames and only the frames' depths are kept (see chunk_depth_groups).
    """
    cache = None
    if args.depth_cache is not None and group_bounds is None and group_input_starts is None:
        key = (f"{seq.name.replace('/', '__')}_n{len(seq.image_paths)}_r{args.resize}"
               f"_p{args.depth_process_res}_v{args.depth_max_views}_{args.depth_model.replace('/', '__')}"
               + (f"_{cache_tag}" if cache_tag else ""))
        cache = args.depth_cache / f"{key}.pt"
        if cache.exists():
            saved = torch.load(cache, weights_only=True)
            data["depth"], data["depth_mask"] = saved["depth"], saved["depth_mask"]
            print(f"[{seq.name}] metric depth from cache {cache.name}", flush=True)
            return data
    try:
        from depth_anything_3.api import DepthAnything3
    except ImportError as exc:
        raise RuntimeError("depth normalization requires depth_anything_3") from exc
    raw_images = [read_rgb(seq, i) for i in range(len(seq.image_paths))]
    if seq.intrinsics is not None:
        intrinsics = seq.intrinsics.numpy().copy()
    else:
        intrinsics = np.tile(np.array([[320, 0, 320], [0, 320, 240], [0, 0, 1]], dtype=np.float32), (len(raw_images), 1, 1))
        for i, image in enumerate(raw_images):
            h, w = image.shape[:2]
            intrinsics[i, 0] *= w / 640.0
            intrinsics[i, 1] *= h / 480.0
    w2c = torch.linalg.inv(seq.poses_c2w).numpy()
    depth_model = DepthAnything3.from_pretrained(args.depth_model).to(device).eval()
    raw_depths = [None] * len(raw_images)
    if index_groups is not None:
        if group_bounds is not None or group_input_starts is not None:
            raise ValueError('index_groups replaces group_bounds/group_input_starts')
        if sorted(i for _, frames in index_groups for i in frames) != list(range(len(raw_images))):
            raise ValueError('Depth groups must cover each frame exactly once')
        jobs = [(list(support) + list(frames), list(frames)) for support, frames in index_groups]
    else:
        num_groups = max(1, math.ceil(len(raw_images) / max(1, args.depth_max_views)))
        bounds = np.linspace(0, len(raw_images), num_groups + 1).round().astype(int)
        groups = list(zip(bounds[:-1], bounds[1:])) if group_bounds is None else group_bounds
        if [i for start, end in groups for i in range(start, end)] != list(range(len(raw_images))):
            raise ValueError('Depth groups must cover each frame exactly once, in order')
        if group_input_starts is not None and (len(group_input_starts) != len(groups)
                or any(not 0 <= lo <= start for lo,(start,end) in zip(group_input_starts,groups))):
            raise ValueError('Depth input starts must use only current or earlier frames')
        jobs = [(list(range(start if group_input_starts is None else group_input_starts[g], end)),
                 list(range(start, end))) for g, (start, end) in enumerate(groups)]
    for done, (inputs, outputs) in enumerate(jobs, 1):
        with torch.inference_mode():
            pred = depth_model.inference(image=[raw_images[i] for i in inputs], intrinsics=intrinsics[inputs], extrinsics=w2c[inputs], align_to_input_ext_scale=True, process_res=args.depth_process_res)
        # Extra historical frames stabilize alignment; never overwrite their
        # previously computed depths with information from the current chunk.
        for i, depth in zip(outputs, np.asarray(pred.depth, dtype=np.float32)[len(inputs)-len(outputs):]):
            raw_depths[i] = depth
        print(f"[{seq.name}] metric depth group {done}/{len(jobs)} ({len(outputs)} frames)", flush=True)
    del depth_model
    if any(depth is None for depth in raw_depths):
        raise RuntimeError(f"DA3 did not return every depth map for {seq.name}")
    preprocessor = ImagePreprocessor({"resize": args.resize, "edge_divisible_by": 14})
    processed = [preprocessor(image, depth=depth, aspect_ratio=1.0) for image, depth in zip(raw_images, raw_depths)]
    data["depth"] = torch.stack([item["depth"] for item in processed])
    data["depth_mask"] = torch.stack([item["depth_mask"] for item in processed])
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(f".tmp{os.getpid()}")
        torch.save({"depth": data["depth"], "depth_mask": data["depth_mask"]}, temporary)
        temporary.replace(cache)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return data


def slice_views(data: dict, indices: list[int], device: torch.device) -> dict:
    idx = torch.as_tensor(indices, dtype=torch.long)
    result = {
        "image": data["image"][idx].unsqueeze(0).to(device),
        "camera": Camera(data["camera"].data_[idx].unsqueeze(0).to(device)),
        "pose": Pose(data["pose"].data_[idx].unsqueeze(0).to(device)),
        "index": data["index"][idx].unsqueeze(0).to(device),
    }
    for key in ("depth", "depth_mask"):
        if key in data:
            result[key] = data[key][idx].unsqueeze(0).to(device)
    return result


def normalize_chunk(chunk: dict, mode: str) -> tuple[dict, torch.Tensor, torch.Tensor]:
    global_c2w = chunk["pose"].Rt.float()
    anchor = global_c2w[:, 0]
    local = torch.linalg.inv(anchor)[:, None] @ global_c2w
    offsets = local[:, :, :3, 3]
    baseline = offsets.norm(dim=-1).amax(dim=1).clamp_min(1e-6)
    if mode == "depth":
        if "depth" not in chunk or "depth_mask" not in chunk:
            raise KeyError("depth normalization requires depth and depth_mask")
        local_pose = Pose.from_4x4mat(local)
        points = chunk["camera"].unproject_depth(chunk["depth"])
        b, v, h, w, _ = points.shape
        points = local_pose.transform(points.reshape(b, v, h * w, 3))
        distances = points.norm(dim=-1).reshape(b, -1)
        valid = chunk["depth_mask"].reshape(b, -1)
        inference_scale = torch.stack([
            distances[i][valid[i]].median() for i in range(b)
        ]).clamp(1e-3, 1e3)
    elif mode == "baseline":
        inference_scale = baseline
    else:
        inference_scale = torch.ones_like(baseline)
    local = local.clone()
    local[:, :, :3, 3] /= inference_scale[:, None, None]
    normalized = dict(chunk)
    normalized["scene_scale"] = inference_scale
    normalized["pose"] = Pose.from_4x4mat(local)
    if "depth" in chunk:
        # Pose translations and depths consumed by novelty masking must have
        # the same units, matching MultiViewDataset's training normalization.
        valid_depth = chunk.get("depth_mask", chunk["depth"] >= 0)
        normalized["depth"] = torch.where(
            valid_depth,
            chunk["depth"] / inference_scale[:, None, None, None],
            chunk["depth"],
        )
    return normalized, inference_scale, anchor


def select_gaussians(g: Gaussians, threshold: float | None, cap: int | None,
                     allow_empty: bool = False) -> Gaussians:
    scores = g.opacities[0]
    keep = torch.ones_like(scores, dtype=torch.bool)
    if threshold is not None:
        keep &= scores >= threshold
    ids = torch.where(keep)[0]
    if cap is not None and ids.numel() > cap:
        ids = ids[scores[ids].topk(cap).indices]
    if ids.numel() == 0 and not allow_empty:
        raise ValueError("Gaussian pruning removed the entire chunk")
    return Gaussians(g.data_[:, ids])


def render_views(g: Gaussians, data: dict, ids: list[int], device: torch.device,
                 batch_size: int) -> torch.Tensor:
    outputs = []
    scene = g[0] if len(g.shape) == 2 else g
    for start in range(0, len(ids), batch_size):
        batch_ids = ids[start : start + batch_size]
        idx = torch.as_tensor(batch_ids, dtype=torch.long)
        camera = Camera(data["camera"].data_[idx].to(device))
        pose = Pose(data["pose"].data_[idx].to(device))
        outputs.append(scene.render_view(camera, pose)["rendering"].clamp(0, 1).cpu())
    return torch.cat(outputs) if outputs else torch.empty(0, 3, *data["image"].shape[-2:])


# --metric-size: square side both renders and GT are resized to (antialiased bilinear) before
# metrics and saved comparisons, to score at another method's resolution (None: as rendered).
METRIC_SIZE: int | None = None


def to_metric_size(images: torch.Tensor) -> torch.Tensor:
    if METRIC_SIZE is None or images.shape[0] == 0 or tuple(images.shape[-2:]) == (METRIC_SIZE, METRIC_SIZE):
        return images
    return torch.nn.functional.interpolate(images.float(), size=(METRIC_SIZE, METRIC_SIZE), mode="bilinear",
                                           antialias=True, align_corners=False).clamp(0, 1)


def image_metrics(rendered: torch.Tensor, gt: torch.Tensor, lpips: bool = False) -> dict[str, float]:
    """PSNR / SSIM (+ VGG LPIPS, normalize=True, when `lpips`: held-out views only, it is slow)."""
    if rendered.shape[0] == 0:
        return {"psnr": math.nan, "ssim": math.nan, **({"lpips": math.nan} if lpips else {})}
    rendered, gt = to_metric_size(rendered.float().cpu()), to_metric_size(gt.float().cpu())
    return {
        "psnr": float(calculate_psnr(rendered.float(), gt).mean()),
        "ssim": float(calculate_ssim(rendered.float(), gt).mean()),
        **({"lpips": float(calculate_lpips(rendered.float().cuda(), gt.cuda(), batch_size=16).mean())}
           if lpips else {}),
    }


def save_comparison(path: Path, rendered: torch.Tensor, gt: torch.Tensor,
                    ids: list[int], max_views: int | None = None) -> None:
    if max_views is None:  # COMPARISON_VIEWS: views of the renders/ sheets (default 12)
        max_views = int(os.environ.get("COMPARISON_VIEWS", 12))
    if not ids:
        return
    chosen = np.linspace(0, len(ids) - 1, min(max_views, len(ids))).round().astype(int)
    rendered, gt = to_metric_size(rendered.float().cpu()), to_metric_size(gt.float().cpu())
    tiles = []
    for j in chosen:
        pred = (rendered[j].permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
        truth = (gt[j].permute(1, 2, 0).numpy().clip(0, 1) * 255).astype(np.uint8)
        tiles.append(np.concatenate([truth, pred], axis=0))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(tiles, axis=1)).save(path)


def save_holdout_npz(out_dir: Path, rendered: torch.Tensor, gt: torch.Tensor, ids: list[int]) -> None:
    """HOLDOUT_NPZ=1: every scored holdout render (and GT) as uint8 at the metric size, for videos.
    Rewritten at each scored chunk, so the file holds the final map's renders."""
    if os.environ.get("HOLDOUT_NPZ") != "1" or not ids:
        return
    to8 = lambda x: (to_metric_size(x.float().cpu()).clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "holdout_renders.tmp.npz"
    np.savez_compressed(tmp, render=to8(rendered), gt=to8(gt), ids=np.asarray(ids))
    tmp.replace(out_dir / "holdout_renders.npz")


def evenly_spaced_ids(ids: list[int], max_views: int) -> list[int]:
    """Choose a stable, sequence-wide set of camera IDs for chunk comparisons."""
    if not ids or max_views <= 0:
        return []
    chosen = np.linspace(0, len(ids) - 1, min(max_views, len(ids))).round().astype(int)
    return [ids[j] for j in chosen]


def forward_with_memory(model, normalized, device, ranges=None):
    """Peak live/reserved PyTorch memory includes model; excludes DA3 preprocessing.
    ranges: explicit streaming chunk partition of the context views (None: the model's own)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        data = {"context": normalized}
        if ranges is not None:
            data["streaming_input_chunk_ranges"] = torch.tensor(ranges, dtype=torch.long, device=device)
        pred = model(data)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    memory = {}
    if device.type == "cuda":
        memory = {
            "peak_inference_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "peak_inference_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
        }
    return pred, elapsed, memory


def write_results(path: Path, rows: list[dict]) -> None:
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> dict:
    final_rows = {}
    for row in rows:
        final_rows[row["sequence"]] = row
    metric_keys = ("holdout_psnr", "holdout_ssim", "holdout_lpips", "cumulative_source_psnr",
                   "current_source_psnr", "anchor_holdout_psnr", "anchor_holdout_ssim")
    summary = {"num_sequences": len(final_rows), "num_chunks": len(rows)}
    for key in metric_keys:
        values = [float(r[key]) for r in final_rows.values()
                  if key in r and math.isfinite(float(r[key]))]
        summary[f"final_mean_{key}"] = float(np.mean(values)) if values else None
    # Phased scenes (CL-Splats): also the last row of every phase, e.g. the base map before the change.
    phase_rows = {}
    for row in rows:
        if row.get("phase") not in (None, ""):
            phase_rows.setdefault(int(row["phase"]), {})[row["sequence"]] = row
    for phase, by_seq in sorted(phase_rows.items()):
        for key in ("holdout_psnr", "holdout_ssim", "holdout_lpips"):
            values = [float(r[key]) for r in by_seq.values()
                      if r.get(key) not in (None, "") and math.isfinite(float(r[key]))]
            summary[f"phase{phase}_mean_{key}"] = float(np.mean(values)) if values else None
    summary["final_gaussians_per_sequence"] = {
        name: row["cumulative_gaussians"] for name, row in final_rows.items()
    }
    for key in ("peak_inference_allocated_gib", "peak_inference_reserved_gib",
                "peak_eval_allocated_gib", "peak_eval_reserved_gib"):
        values = [float(r[key]) for r in rows if key in r]
        if values:
            summary[key] = max(values)
    return summary


def build_model(args: argparse.Namespace, device: torch.device):
    _, conf = experiments.compose_config(args.conf)
    with open_dict(conf.model):
        conf.model.streaming.chunk_size = args.chunk_size
        conf.model.skip_head_render = True
        conf.model.return_attention = False
        conf.model.use_checkpoint = False
        if args.checkpoint is not None:
            conf.model.weights = str(args.checkpoint)
            conf.model.backbone.weights = None  # the full checkpoint carries the backbone
    model = models.get_model(conf.model.name)(conf.model).to(device).eval()
    model.query_sample_ratio = [1.0, 1.0]
    model._use_priors = lambda: True  # the protocol gives the model the GT cameras
    model.gaussian_head._render_results = lambda scenes, data: {}  # the evaluator renders on its own
    return model, conf


def evaluate_streaming_sequence(
    model,
    seq: Sequence,
    all_data: dict,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
) -> list[dict]:
    """Evaluate the trained recurrent path with one sequence-level forward pass.

    The model performs its own chunking, state propagation, novelty masking and
    optional Gaussian readout.  Every returned chunk prediction is already an
    accumulated scene in the normalized coordinate frame of the first context
    camera, so it is transformed to metric TartanAir world coordinates once.
    """
    n = len(seq.image_paths)
    holdout = holdout_ids(seq, n, args)
    context_ids = [i for i in range(n) if i not in holdout]
    if len(context_ids) < 2:
        raise ValueError(f"{seq.name}: fewer than two context views")
    if args.per_view_psnr:  # a fresh run: drop the lines of an interrupted earlier attempt
        (out_dir / "per_view_psnr.jsonl").unlink(missing_ok=True)

    # per-chunk maps on the CPU (the refiner model; the generator alone prunes them on the GPU)
    model.light_chunk_predictions = not model.conf.streaming.get("prune_opacity")
    model.novelty_render_views = args.novelty_render_views or None
    context = slice_views(all_data, context_ids, device)
    normalized, scale, anchor = normalize_chunk(context, args.normalization)
    pred, total_forward_sec, memory = forward_with_memory(
        model, normalized, device, context_chunk_ranges(seq, context_ids, model))

    chunk_predictions = pred.get("streaming_chunk_predictions")
    chunk_ranges = pred.get("streaming_chunk_ranges")
    if not chunk_predictions or not chunk_ranges:
        raise RuntimeError(
            "Streaming evaluation requires streaming_chunk_predictions; "
            "check that the selected config has streaming.enabled=true and "
            "align_streaming_chunks_with_pose=true."
        )
    if len(chunk_predictions) != len(chunk_ranges):
        raise RuntimeError(
            f"Chunk output mismatch: {len(chunk_predictions)} predictions for "
            f"{len(chunk_ranges)} ranges"
        )

    individual = pred.get("streaming_individual_gaussians", [])
    fixed_vis_ids = evenly_spaced_ids(sorted(holdout), args.fixed_vis_views)
    first_end = int(chunk_ranges[0][1])
    anchor_ids = sorted(i for i in holdout if i <= context_ids[first_end - 1])[
        :max(0, args.anchor_eval_views)
    ]
    rows = []
    final_map = None

    snapshot_ids = (set(np.linspace(0, len(chunk_ranges) - 1, args.save_map_snapshots).round().astype(int).tolist())
                    if args.save_map_snapshots > 0 else set())
    for chunk_idx, (chunk_pred, bounds) in enumerate(zip(chunk_predictions, chunk_ranges)):
        start, end = map(int, bounds)
        source_ids = context_ids[start:end]
        if not source_ids:
            continue
        local_accumulated = (
            chunk_pred["global_gaussians"]
            if "global_gaussians" in chunk_pred
            else chunk_pred["gaussians"]
        )
        if local_accumulated.data_.device != device:  # light chunk maps kept on the CPU
            local_accumulated = Gaussians(local_accumulated.data_.to(device))
        accumulated = model._transform_gaussians(local_accumulated, anchor, scale=scale)
        final_map = Gaussians(accumulated.data_.detach())
        if chunk_idx in snapshot_ids:
            torch.save({
                "gaussians": final_map.data_.cpu(),
                "pose_convention": "dataset world C2W (metric scale); OpenCV camera axes",
                "sequence": seq.name, "chunk": chunk_idx, "num_chunks": len(chunk_ranges),
                "context_end": end,  # inputs context_ids[:end] seen so far
                "context_ids": list(context_ids),
                "context_pose": all_data["pose"].data_[torch.as_tensor(context_ids)].cpu(),
                "context_camera": all_data["camera"].data_[torch.as_tensor(context_ids)].cpu(),
            }, out_dir / f"map_chunk{chunk_idx:04d}.pt")

        if chunk_idx < len(individual):
            # The novelty mask may drop every Gaussian of a chunk that sees nothing new.
            local_current = Gaussians(individual[chunk_idx].data_.to(device))
            current = model._transform_gaussians(local_current, anchor, scale=scale)
        else:
            current = accumulated

        should_eval = chunk_idx % args.eval_every == 0 or chunk_idx == len(chunk_ranges) - 1
        if seq.phases is not None and (chunk_idx + 1 == len(chunk_ranges)
                                       or seq.phases[context_ids[int(chunk_ranges[chunk_idx + 1][0])]]
                                       != seq.phases[source_ids[-1]]):
            should_eval = True  # the last chunk of each phase: the map before the scene changes
        eval_ids = chunk_eval_ids(seq, holdout, source_ids, chunk_idx == len(chunk_ranges) - 1)
        # Phases: the fixed cameras of the current scene state (its GT differs per phase).
        chunk_fixed_ids = (evenly_spaced_ids(eval_ids, args.fixed_vis_views) if seq.phases is not None
                           else fixed_vis_ids)
        row = {
            "sequence": seq.name,
            "chunk": chunk_idx,
            **({"phase": seq.phases[source_ids[-1]]} if seq.phases is not None else {}),
            "total_frames": n,
            "streaming_chunk_size": int(model.conf.streaming.chunk_size),
            "start_frame": min(source_ids),
            "end_frame": max(source_ids),
            "num_input_views": len(source_ids),
            "cumulative_input_views": end,
            "chunk_gaussians": current.num_gaussians,
            "cumulative_gaussians": accumulated.num_gaussians,
            "inference_sec": total_forward_sec if chunk_idx == 0 else 0.0,
            "streaming_model": True,
            **memory,
            "opacity_mean": float(current.opacities.mean()) if current.num_gaussians else float("nan"),
            "scale_median": float(current.scales.median()) if current.num_gaussians else float("nan"),
        }
        if should_eval:
            cumulative_source = render_views(
                accumulated, all_data, source_ids, device, args.render_batch_size
            )
            current_source = render_views(
                current, all_data, source_ids, device, args.render_batch_size
            ) if current.num_gaussians else torch.zeros_like(cumulative_source)
            source_gt = all_data["image"][source_ids]
            for prefix, values in (
                ("cumulative_source", image_metrics(cumulative_source, source_gt)),
                ("current_source", image_metrics(current_source, source_gt)),
            ):
                row.update({f"{prefix}_{key}": value for key, value in values.items()})
            if eval_ids:
                rendered = render_views(accumulated, all_data, eval_ids, device, args.render_batch_size)
                eval_gt = all_data["image"][eval_ids]
                save_holdout_npz(out_dir, rendered, eval_gt, eval_ids)
                row.update(
                    {f"holdout_{key}": value for key, value in image_metrics(rendered, eval_gt, lpips=True).items()}
                )
                row["num_holdout_views"] = len(eval_ids)
                if args.per_view_psnr:
                    per_view = calculate_psnr(to_metric_size(rendered.float().cpu()), to_metric_size(eval_gt.float().cpu()))
                    with (out_dir / "per_view_psnr.jsonl").open("a") as f:
                        f.write(json.dumps({"chunk": chunk_idx, "start_frame": min(source_ids), "end_frame": max(source_ids),
                                            "psnr": {int(i): float(v) for i, v in zip(eval_ids, per_view.reshape(-1))}}) + "\n")
                if anchor_ids and all(i in eval_ids for i in anchor_ids):
                    # Reuse the prefix render: these same early cameras remain
                    # in every later prefix, isolating changes to old regions
                    # (with phases: only while the scene state is the first one).
                    anchor_positions = [eval_ids.index(i) for i in anchor_ids]
                    row.update({
                        f"anchor_holdout_{key}": value
                        for key, value in image_metrics(
                            rendered[anchor_positions], all_data["image"][anchor_ids]
                        ).items()
                    })
                    row["anchor_holdout_ids"] = json.dumps(anchor_ids)
                if args.save_renders:
                    save_comparison(
                        out_dir / "renders" / f"chunk_{chunk_idx:04d}.png",
                        rendered,
                        eval_gt,
                        eval_ids,
                    )
            if args.save_renders and chunk_fixed_ids:
                fixed_rendered = render_views(accumulated, all_data, chunk_fixed_ids, device, args.render_batch_size)
                save_comparison(
                    out_dir / "renders_fixed" / f"chunk_{chunk_idx:04d}.png",
                    fixed_rendered,
                    all_data["image"][chunk_fixed_ids],
                    chunk_fixed_ids,
                    max_views=len(chunk_fixed_ids),
                )
        rows.append(row)
        print(
            f"[{seq.name}] chunk {chunk_idx + 1}/{len(chunk_ranges)} "
            f"frames={source_ids[0]}..{source_ids[-1]} GS={accumulated.num_gaussians:,} "
            f"holdout_psnr={row.get('holdout_psnr', float('nan')):.2f}",
            flush=True,
        )

    if final_map is None:
        raise RuntimeError(f"{seq.name}: streaming model returned no usable chunks")
    if args.save_map:
        torch.save(
            {
                "gaussians": final_map.data_.cpu(),
                "pose_convention": "dataset world C2W (metric scale); OpenCV camera axes",
                "sequence": seq.name,
                "streaming_model": True,
                # the input cameras (Pose / Camera data_, world frame as the map): BEV / fly-through renders
                "context_ids": list(context_ids),
                "context_pose": all_data["pose"].data_[torch.as_tensor(context_ids)].cpu(),
                "context_camera": all_data["camera"].data_[torch.as_tensor(context_ids)].cpu(),
            },
            out_dir / "global_gaussians.pt",
        )
        save_ply(final_map, out_dir / "global_gaussians.ply")
    return rows


def main() -> None:
    args = parse_args()
    global METRIC_SIZE
    METRIC_SIZE = args.metric_size
    seed_all(args.seed)
    device = torch.device(args.device)
    if args.data_root is None:
        args.data_root = {"oxford_spires": OXFORD_SPIRES_ROOT, "oxford_spires_seq": OXFORD_SEQUENCES_ROOT,
                          "cl_splats_blender": CL_SPLATS_BLENDER_ROOT, "cl_splats_real": CL_SPLATS_REAL_ROOT,
                          "tartanair_v2": TARTANAIR_V2_ROOT, "scannet": SCANNET_ROOT}.get(args.dataset, TARTANAIR_ROOT)
    sequences = discover_sequences(args)
    if not sequences:
        raise FileNotFoundError(f"No matching {args.dataset} sequences under {args.data_root}")
    args.output.mkdir(parents=True, exist_ok=True)
    record = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    record["selected_sequences"] = [s.name for s in sequences]
    (args.output / "config.json").write_text(json.dumps(record, indent=2))

    model = None
    all_rows = []
    for seq in sequences:
        seed_all(args.seed)  # a scene's sampling does not depend on the scenes before it
        seq_out = args.output / seq.name.replace("/", "__")
        seq_out.mkdir(parents=True, exist_ok=True)
        metrics_path = seq_out / "metrics.csv"
        if args.resume and metrics_path.exists():
            with metrics_path.open(newline="") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                row["cumulative_gaussians"] = int(row["cumulative_gaussians"])
            all_rows.extend(rows)
            print(f"[{seq.name}] resume: using completed metrics", flush=True)
            continue
        if model is None:
            model, _ = build_model(args, device)
            seed_all(args.seed)
        data = load_sequence(seq, args.resize)
        if args.normalization == "depth":
            data = attach_metric_depths(data, seq, args, device)
        rows = evaluate_streaming_sequence(model, seq, data, args, device, seq_out)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            for row in rows:
                row["peak_eval_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                row["peak_eval_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
        write_results(metrics_path, rows)
        all_rows.extend(rows)
    write_results(args.output / "metrics.csv", all_rows)
    summary = summarize(all_rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
