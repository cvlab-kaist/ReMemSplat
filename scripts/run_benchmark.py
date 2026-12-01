"""Run the paper's long-sequence benchmarks with scripts/eval_sequence.py and aggregate the final-map metrics.

Every (benchmark, sequence, horizon) runs in its own process; finished runs are reused (re-run the same command to
continue), and a run that runs out of GPU memory is retried with rememsplat_refiner_long (96 history error views).

  tartanair     TartanAir V1, 54 sequences (3 Easy trajectories per environment, tartanair_first3_scenes.txt);
                the first 192 / 384 / 768 / 1536 frames and the whole sequence (128 / 256 / 512 / 1024 inputs / all)
  tartanair_v2  TartanAir V2, 20 environments (tartanair_v2_20envs.txt); 768 frames evenly spaced (512 inputs)
  oxford        Oxford Spires full sequences with >= 384 cam0 frames; the first 384 cam0 frames (256 inputs)
  scannet       ScanNet v2 long scenes (>= 3000 frames, every 3rd frame); every frame with a valid pose
  cl_splats     CL-Splats real-world scenes (day 0 -> day 1): day 0 alone, and day 0 followed by day 1
In all of them every 3rd frame is held out (CL-Splats: every 8th image of each day) and never given to the model.

usage: python scripts/run_benchmark.py --benchmarks tartanair_v2,oxford [--conf rememsplat_refiner] [--output outputs/bench]
       python scripts/run_benchmark.py --benchmarks tartanair_v2 --summary-only
"""
import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
EVAL = ROOT / 'scripts/eval_sequence.py'
LONG_CONF = 'rememsplat_refiner_long'


def oxford_sequences(root):
    out = []
    for p in sorted(Path(root).iterdir()):
        meta = p / 'processed/colmap/transforms_colmap.json'
        if meta.is_file() and sum('_cam0_' in f['file_path'] for f in json.loads(meta.read_text())['frames']) >= 384:
            out.append(p.name)
    return out


def jobs(bench, args):
    """(name, extra eval args) per run."""
    import eval_sequence as E
    if bench == 'tartanair':
        for line in (ROOT / 'scripts/tartanair_first3_scenes.txt').read_text().splitlines():
            if not line.strip():
                continue
            seq, n = line.split()[0], int(line.split()[1])
            for h in (192, 384, 768, 1536, 'full'):
                if h != 'full' and h > n:
                    continue
                frames = n if h == 'full' else h
                yield f'{h}/{seq}', ['--dataset', 'tartanair', '--sequence', seq, '--total-frames', str(frames)]
    elif bench == 'tartanair_v2':
        for line in (ROOT / 'scripts/tartanair_v2_20envs.txt').read_text().splitlines():
            if line.strip():
                seq = line.split()[0]
                yield seq, ['--dataset', 'tartanair_v2', '--sequence', seq, '--total-frames', '768']
    elif bench == 'oxford':
        for seq in oxford_sequences(E.OXFORD_SEQUENCES_ROOT):
            yield seq, ['--dataset', 'oxford_spires_seq', '--oxford-cameras', 'cam0', '--oxford-split', 'stride',
                        '--sequence', seq, '--total-frames', '384']
    elif bench == 'scannet':
        for p in sorted(E.SCANNET_ROOT.iterdir()):
            if (p / 'color_s3').is_dir():
                yield p.name, ['--dataset', 'scannet', '--sequence', p.name, '--total-frames', '100000']
    elif bench == 'cl_splats':
        base = ['--dataset', 'cl_splats_real', '--cl-base-views', '0', '--metric-size', '224']
        yield 'day0', base + ['--cl-phases', '0']
        yield 'day0_day1', base
    else:
        raise ValueError(f'unknown benchmark {bench}')


def final_rows(out):
    """The final map's row of every sequence of a run."""
    path = out / 'metrics.csv'
    if not path.is_file():
        return []
    rows = {}
    for r in csv.DictReader(path.open()):
        rows[r['sequence']] = r
    return list(rows.values())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--benchmarks', default='tartanair_v2,oxford,scannet,tartanair,cl_splats')
    p.add_argument('--conf', default='rememsplat_refiner')
    p.add_argument('--checkpoint', default=str(ROOT / 'pretrained_weight/rememsplat_generator.tar'))
    p.add_argument('--output', type=Path, default=ROOT / 'outputs/benchmarks')
    p.add_argument('--novelty-render-views', type=int, default=4, help='less memory for long sequences, same result')
    p.add_argument('--summary-only', action='store_true')
    args = p.parse_args()

    for bench in args.benchmarks.split(','):
        out = args.output / bench
        results = []
        for name, extra in jobs(bench, args):
            run = out / name.replace('/', '__')
            if not final_rows(run) and not args.summary_only:
                cmd = [sys.executable, str(EVAL), '--checkpoint', args.checkpoint, '--output', str(run),
                       '--depth-cache', str(args.output / 'depth_cache'), '--novelty-render-views',
                       str(args.novelty_render_views), *extra]
                print(f'[{bench}] {name}', flush=True)
                ok = subprocess.run(cmd + ['--conf', args.conf]).returncode == 0
                if not ok and args.conf == 'rememsplat_refiner':
                    print(f'[{bench}] {name}: retry with {LONG_CONF}', flush=True)
                    subprocess.run(cmd + ['--conf', LONG_CONF])
            for r in final_rows(run):
                results.append({'run': name, 'sequence': r['sequence'],
                                **{k: float(r[k]) for k in ('holdout_psnr', 'holdout_ssim', 'holdout_lpips')
                                   if r.get(k) not in (None, '')},
                                'gaussians': int(float(r['cumulative_gaussians']))})
        if not results:
            continue
        out.mkdir(parents=True, exist_ok=True)
        with (out / 'per_sequence.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in results for k in r}))
            w.writeheader()
            w.writerows(results)
        groups = {}
        for r in results:  # TartanAir V1: one group per horizon; CL-Splats: per run
            key = r['run'].split('/')[0] if bench in ('tartanair', 'cl_splats') else 'all'
            groups.setdefault(key, []).append(r)
        print(f'== {bench}')
        for key, rs in groups.items():
            mean = {m: statistics.mean(r[m] for r in rs if m in r) for m in ('holdout_psnr', 'holdout_ssim', 'holdout_lpips')
                    if any(m in r for r in rs)}
            print(f'  {key:>10}  n={len(rs):3d}  ' + '  '.join(f'{m[8:].upper()} {v:.3f}' for m, v in mean.items()))


if __name__ == '__main__':
    main()
