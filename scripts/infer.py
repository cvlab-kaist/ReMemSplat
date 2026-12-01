"""Reconstruct your own posed image sequence with ReMemSplat and save the 3D Gaussian map.

Input: a nerfstudio-style transforms.json (as written by `ns-process-data` or COLMAP converters): frames in capture
order with `file_path` and a 4x4 camera-to-world `transform_matrix` (OpenGL axes), and the pinhole intrinsics
`fl_x, fl_y, cx, cy` (top level or per frame). The sequence is streamed in chunks of 24 views; DA3 depth brings it to
metric scale, as in training. Outputs (in --output):
  gaussians.ply      the final map as a standard 3DGS PLY (in the coordinates of transforms.json)
  gaussians.pt       the same as a tensor {'gaussians': [N, D]} (splatfactory.gaussians.Gaussians layout)
  renders.png        a few input views: GT (top) and the rendered map (bottom), with their PSNR in the log

usage: python scripts/infer.py --transforms my_scene/transforms.json --output outputs/my_scene [--max-views 512]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import eval_sequence as E  # noqa: E402  (the evaluation's data, model and rendering code)
from splatfactory.gaussians import Gaussians  # noqa: E402
from splatfactory.utils.ply import save_ply  # noqa: E402


def read_transforms(path: Path, max_views: int, step: int) -> E.Sequence:
    meta = json.loads(path.read_text())
    frames = meta['frames'][::step]
    if max_views:
        keep = np.linspace(0, len(frames) - 1, min(max_views, len(frames))).round().astype(int)
        frames = [frames[i] for i in sorted(set(keep.tolist()))]
    paths, c2w, K = [], [], []
    for f in frames:
        g = {**meta, **f}
        paths.append((path.parent / f['file_path']).resolve())
        c2w.append(np.asarray(f['transform_matrix'], np.float32) @ E.GL_TO_CV)  # OpenGL -> OpenCV camera axes
        K.append(np.array([[g['fl_x'], 0, g['cx']], [0, g['fl_y'], g['cy']], [0, 0, 1]], np.float32))
    return E.Sequence(path.parent.name, path.parent, tuple(paths), torch.from_numpy(np.stack(c2w)),
                      intrinsics=torch.from_numpy(np.stack(K)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--transforms', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--conf', default='rememsplat_refiner')
    p.add_argument('--checkpoint', type=Path, default=E.ROOT / 'pretrained_weight/rememsplat_generator.tar')
    p.add_argument('--max-views', type=int, default=0, help='use at most this many frames, evenly spaced (0: all)')
    p.add_argument('--frame-step', type=int, default=1)
    p.add_argument('--chunk-size', type=int, default=24)
    p.add_argument('--novelty-render-views', type=int, default=0, help='4-6 for long sequences (less memory)')
    p.add_argument('--depth-cache', type=Path, default=None)
    a = p.parse_args()

    # the evaluation's options for everything this script does not expose
    sys.argv = [sys.argv[0], '--output', str(a.output), '--conf', a.conf, '--checkpoint', str(a.checkpoint),
                '--chunk-size', str(a.chunk_size)] + (['--depth-cache', str(a.depth_cache)] if a.depth_cache else [])
    args = E.parse_args()
    device = torch.device('cuda')
    E.seed_all(0)
    seq = read_transforms(a.transforms, a.max_views, a.frame_step)
    print(f'{len(seq.image_paths)} frames from {a.transforms}', flush=True)
    model, _ = E.build_model(args, device)
    model.light_chunk_predictions = not model.conf.streaming.get('prune_opacity')  # per-chunk maps on the CPU
    model.novelty_render_views = a.novelty_render_views or None

    data = E.attach_metric_depths(E.load_sequence(seq, args.resize), seq, args, device)
    ids = list(range(len(seq.image_paths)))
    normalized, scale, anchor = E.normalize_chunk(E.slice_views(data, ids, device), 'depth')
    pred, sec, memory = E.forward_with_memory(model, normalized, device, E.context_chunk_ranges(seq, ids, model))
    last = pred['streaming_chunk_predictions'][-1]
    g = last['global_gaussians'] if 'global_gaussians' in last else last['gaussians']
    world = model._transform_gaussians(Gaussians(g.data_.to(device)), anchor, scale=scale)
    world = Gaussians(world.data_.detach())

    a.output.mkdir(parents=True, exist_ok=True)
    torch.save({'gaussians': world.data_.cpu()}, a.output / 'gaussians.pt')
    save_ply(world, a.output / 'gaussians.ply')
    show = E.evenly_spaced_ids(ids, 8)
    rendered = E.render_views(world, data, show, device, args.render_batch_size)
    E.save_comparison(a.output / 'renders.png', rendered, data['image'][show], show, max_views=len(show))
    metrics = E.image_metrics(rendered, data['image'][show])
    n = world.num_gaussians if len(world.shape) == 1 else world[0].num_gaussians
    print(f'{n:,} Gaussians in {sec:.1f} s (peak {memory.get("peak_inference_allocated_gib", 0):.1f} GiB); '
          f'input-view PSNR {metrics["psnr"]:.2f} -> {a.output}', flush=True)


if __name__ == '__main__':
    main()
