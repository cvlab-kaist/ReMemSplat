# Evaluation

All benchmarks share one protocol (`scripts/eval_sequence.py`):

- **Inputs / held out:** every 3rd frame of a sequence is held out (CL-Splats: every 8th image of each day) and never
  given to the model; the other frames are streamed in capture order, 24 views per chunk.
- **Cameras:** ground-truth poses and intrinsics. Images are resized (short side 252) and center-cropped to 252 x 252.
- **Scale:** DA3 metric depth (`DA3NESTED-GIANT-LARGE`, process res 504, 8 frames per call) aligned to the GT poses;
  one median depth per sequence normalizes translation and depth. `--depth-cache` stores it for later runs.
- **Metrics:** the final map (after the last chunk) is rendered at every held-out view: PSNR, SSIM, LPIPS (VGG). Seed 0,
  bf16 inference.

## Datasets

The scripts look for the data under `data/` (or `REMEMSPLAT_DATA`); each root can also be set by its environment
variable or `--data-root`.

| benchmark | root (env var) | layout |
|---|---|---|
| TartanAir (V1) | `data/tartanair` (`TARTANAIR_ROOT`) | `<env>/Easy/<Pxxx>/image_left/*_left.png`, `pose_left.txt` |
| TartanAir V2 | `data/tartanair_v2` (`TARTANAIR_V2_ROOT`) | `<env>/Data_easy/<Pxxx>/image_lcam_front/*.png`, `pose_lcam_front.txt` |
| Oxford Spires | `data/oxford_spires/sequences` (`OXFORD_SEQUENCES_ROOT`) | `<sequence>/processed/colmap/transforms_colmap.json` + its fisheye images |
| ScanNet v2 | `data/scannet` (`SCANNET_ROOT`) | `<scene>/color_s3/*.jpg`, `pose_s3.txt`, `intrinsic/` (below) |
| CL-Splats | `data/cl-splats-dataset` (`CL_SPLATS_ROOT`) | `Real-World/<scene>/...` as downloaded |

- **TartanAir (V1):** download the `Easy` `image_left` and `pose_left` of every environment with
  [tartanair_tools](https://github.com/castacks/tartanair_tools). Sequences: `scripts/tartanair_first3_scenes.txt`
  (the first 3 Easy trajectories of each of the 18 environments).
- **TartanAir V2:** download `Data_easy` with the `lcam_front` image and pose modality using
  [tartanairpy](https://github.com/castacks/tartanairpy). Environments: `scripts/tartanair_v2_20envs.txt`.
- **Oxford Spires:** download the sequences with their COLMAP outputs from the
  [Oxford Spires dataset](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/). The fisheye `cam0` images are
  undistorted on the fly to the pinhole of the NVS benchmark (1000 x 536, f = 268).
- **ScanNet v2:** request access ([ScanNet](https://github.com/ScanNet/ScanNet)), download the `.sens` files of the
  test scenes 0707-0806, extract `color/`, `depth/`, `pose/`, `intrinsic/` with ScanNet's SensReader into
  `data/scannet/<scene>/`, then keep the long scenes (>= 3000 frames) at every 3rd frame:
  `python scripts/prepare_scannet.py data/scannet`.
- **CL-Splats:** `python scripts/download_cl_splats.py`.

## One sequence

```bash
python scripts/eval_sequence.py --conf rememsplat_refiner \
    --dataset tartanair_v2 --sequence NordicHarbor/Data_easy/P000 --total-frames 768 \
    --output outputs/eval/nordic --depth-cache outputs/eval/depth_cache --save-map
```

- `--conf rememsplat_noref`: the generator alone. `--conf rememsplat_refiner_long`: 1000+ inputs.
- `--total-frames`: frames per sequence (TartanAir V2 / ScanNet: evenly spaced over the sequence; otherwise the first
  ones). `--holdout-stride 3` by default.
- Outputs: `<output>/<sequence>/metrics.csv` (one row per evaluated chunk; the last row is the final map),
  `<output>/summary.json`, `renders/` (held-out views: GT and render), `renders_fixed/`; `--save-map` adds
  `global_gaussians.pt` and a 3DGS `global_gaussians.ply`, `--save-map-snapshots N` the map after N chunks.

## Benchmarks

```bash
python scripts/run_benchmark.py --benchmarks tartanair_v2,oxford,scannet,tartanair,cl_splats
python scripts/run_benchmark.py --benchmarks tartanair_v2 --summary-only     # aggregate finished runs
```

| benchmark | sequences | frames per sequence (inputs) |
|---|---|---|
| `tartanair` | 54 (first 3 Easy trajectories of 18 environments) | the first 192 / 384 / 768 / 1536 frames and all (128 / 256 / 512 / 1024 inputs / all) |
| `tartanair_v2` | 20 environments | 768 evenly spaced (512) |
| `oxford` | full sequences with >= 384 cam0 frames | the first 384 cam0 frames (256) |
| `scannet` | long test scenes | every frame with a pose (every 3rd frame of the scan) |
| `cl_splats` | real-world scenes | all images of day 0, then day 1 (metrics at 224 px) |

Each run is a separate process; finished runs are reused, and a run that runs out of memory with
`rememsplat_refiner` is retried with `rememsplat_refiner_long`. Per-sequence results: `<output>/<benchmark>/per_sequence.csv`.

GPU memory on an 80 GB H100: the generator alone 10-20 GB for 512 inputs; with the refiner, 1000+ inputs reach
60-76 GB. `--novelty-render-views 4` (default in `run_benchmark.py`) renders the map for the spatial memory in view
groups (same result, less memory).
