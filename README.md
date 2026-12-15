<p align="center">
  <h1 align="center">ReMemSplat: Feed-Forward Long-Sequence Streaming <br> 3D Gaussian Splatting with Token Memory Retrieval</h1>
  <p align="center">
    <a href="https://hg010303.github.io/">Honggyu An</a><sup>1*</sup>
    ·
    Mungyeom Kim<sup>1*</sup>
    ·
    <a href="https://sites.google.com/view/minjeon/home">Minkyeong Jeon</a><sup>1</sup>
    ·
    <a href="https://onground.github.io/">Jisang Han</a><sup>1</sup>
    ·
    <a href="https://crepejung00.github.io/">Jaewoo Jung</a><sup>1</sup>
    ·
    <a href="https://sunghwanhong.github.io/">Sunghwan Hong</a><sup>2</sup>
    ·
    Takuya Narihira<sup>3</sup>
    ·
    Kazumi Fukuda<sup>3</sup>
    ·
    Donghwan Shin<sup>1</sup>
    ·
    <a href="https://www.yukimitsufuji.com/">Yuki Mitsufuji</a><sup>3†</sup>
    ·
    <a href="https://cvlab.kaist.ac.kr/members/faculty">Seungryong Kim</a><sup>1†</sup>
  </p>
  <h4 align="center"><sup>1</sup>KAIST AI, <sup>2</sup>ETH AI Center, ETH Zurich, <sup>3</sup>Sony Group Corporation</h4>

  <p align='center'><sup>*</sup>Co-first author, †Co-corresponding author</p>

  <!-- <h3 align="center">arXiv 2026</h3> -->
  <h3 align="center"><a href="https://arxiv.org/abs/2612.17335">Paper</a> | <a href="https://cvlab-kaist.github.io/ReMemSplat">Project Page</a></h3>
  <div align="center"></div>
</p>

<p align="center">
  <a href="https://cvlab-kaist.github.io/ReMemSplat">
    <img src="assets/teaser.png" alt="ReMemSplat reconstruction of a harbor town from 2,825 frames" width="100%">
  </a>
</p>

> We propose a feed-forward framework for <b>streaming 3D Gaussian splatting on long image sequences</b>. A <b>3D Gaussian spatial memory</b> generates Gaussians only where the map is still missing or wrong, a <b>token memory retrieval</b> reuses what earlier chunks have already seen, and a <b>streaming token refiner</b> fixes the interference between chunks, so thousands of frames build one compact, consistent map without per-scene optimization.

### 🚀 What to Expect
- [x] Training code for the generator (and joint fine-tuning with the refiner). <br>
- [x] Inference on your own posed sequences. <br>
- [x] Long-sequence evaluation on TartanAir, TartanAir V2, Oxford Spires, ScanNet and CL-Splats. <br>
- [x] Pretrained weights. <br>
- [ ] DL3DV evaluation code.

## Installation

Our code is developed based on pytorch 2.6.0, CUDA 12.4 and python 3.10.

We recommend using [conda](https://docs.anaconda.com/miniconda/) for installation:

```bash
conda create -n rememsplat python=3.10
conda activate rememsplat

pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -e .
pip install "depth-anything-3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3"
```

gsplat compiles its CUDA kernels on first use (set `TORCH_CUDA_ARCH_LIST`, e.g. `9.0` for H100). Optionally, `pip install -e ".[xformers]"` adds the fused SwiGLU kernel of the DA3 backbone (small speedup).

The streaming token refiner reuses the recurrent update module of [ReSplat](https://huggingface.co/haofeixu/resplat). Clone ReSplat, point `RESPLAT_ROOT` at it, and install the `pointops` CUDA extension it uses (with the same PyTorch / CUDA as above):

```bash
git clone <ReSplat repository> third_party/resplat    # or anywhere, with:
export RESPLAT_ROOT=/path/to/resplat
```

The generator alone (config `rememsplat_noref`) needs neither.

## Data Preparation
For training, we use the 480P release of [DL3DV-10K](https://github.com/DL3DV-10K/Dataset) (`images_8` and `transforms.json` per scene), downloaded with our script after accepting the DL3DV terms on Hugging Face:

```bash
python -m splatfactory.datasets.scripts.dl3dv.download --resolution 480P --extract
export DL3DV_ROOT=/path/to/dl3dv
```

For evaluation, we use [TartanAir](https://github.com/castacks/tartanair_tools), [TartanAir V2](https://github.com/castacks/tartanairpy), [Oxford Spires](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/), [ScanNet](http://www.scan-net.org/) and [CL-Splats](https://huggingface.co/datasets/ackermannj/cl-splats-dataset), by default under `data/`. The expected layouts, the download and preprocessing steps (`scripts/prepare_scannet.py`, `scripts/download_cl_splats.py`) and the benchmark protocols are in [EVALUATION.md](EVALUATION.md).

## Pretrained Weights
Our pretrained checkpoints are available on [Hugging Face](https://huggingface.co/honggyuAn/ReMemSplat). Download them into `pretrained_weight/`, where the scripts look for them by default:

```bash
hf download honggyuAn/ReMemSplat --local-dir pretrained_weight
```

* `rememsplat_generator.tar`: the generator (streaming ZipSplat with the 3D Gaussian spatial memory and the token memory retrieval, including the DA3-Giant backbone).

* `rememsplat_refiner.pt`: the streaming token refiner.

The checkpoints contain the Depth Anything 3 Giant weights and are released under CC BY-NC 4.0 (non-commercial use only).

* `zipsplat-da3g-252.tar`: [ZipSplat](https://github.com/cvg/ZipSplat) (DA3-Giant, 252 px), only needed to start training.

## Training
To train the generator from ZipSplat on DL3DV (one 80 GB GPU), you can run the following command.
```bash
python -m splatfactory.train rememsplat_run --conf rememsplat
```
To continue an interrupted run:
```bash
python -m splatfactory.train rememsplat_run --conf rememsplat --restore
```
To fine-tune the generator jointly with the refiner (optional; starts from a generator checkpoint and the released refiner):
```bash
python -m splatfactory.train rememsplat_joint --conf rememsplat_refiner model.weights="generator_checkpoint"
```
Checkpoints and TensorBoard logs are written to `outputs/training/<experiment>/`. To log to wandb, set
`train.writer=wandb`. Any config value can be overridden on the command line (e.g. `train.lr=1e-5`); the
hyperparameters are documented in `splatfactory/configs/rememsplat.yaml` and [TRAINING.md](TRAINING.md).

## Inference
To reconstruct your own posed sequence, given as a nerfstudio-style `transforms.json` (e.g. from COLMAP via `ns-process-data`), you can run the following command. It saves the map as a standard 3DGS `gaussians.ply`.
```bash
python scripts/infer.py --transforms my_scene/transforms.json --output outputs/my_scene
```
For long sequences, add `--novelty-render-views 4` (less memory, same result), and use `--conf rememsplat_refiner_long` for 1000+ views.

## Evaluation

Evaluation code of novel view synthesis on one sequence (every 3rd frame held out, 24-view chunks).
```bash
python scripts/eval_sequence.py --conf rememsplat_refiner --dataset tartanair_v2 \
    --sequence NordicHarbor/Data_easy/P000 --total-frames 768 --output outputs/eval/nordic --save-map
```

Evaluation code of the long-sequence benchmarks (TartanAir, TartanAir V2, Oxford Spires, ScanNet and CL-Splats).
```bash
python scripts/run_benchmark.py --benchmarks tartanair_v2,oxford,scannet,tartanair,cl_splats
```
Use `--conf rememsplat_noref` to evaluate the generator alone. Per-sequence results are written to `outputs/benchmarks/<benchmark>/per_sequence.csv`.

## Citation

```
@article{rememsplat2026,
  title={ReMemSplat: Feed-Forward Long-Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval},
  author={An, Honggyu and Kim, Mungyeom and Jeon, Minkyeong and Han, Jisang and Jung, Jaewoo and Hong, Sunghwan and Narihira, Takuya and Fukuda, Kazumi and Shin, Donghwan and Mitsufuji, Yuki and Kim, Seungryong},
  journal={arXiv preprint arXiv:2612.17335},
  year={2026}
}
```

## Acknowledgement
We thank the authors of [ZipSplat](https://github.com/cvg/ZipSplat), [ReSplat](https://huggingface.co/haofeixu/resplat), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) and [gsplat](https://github.com/nerfstudio-project/gsplat) for their excellent work and code, which served as the foundation for this project. This code is released under the Apache-2.0 license (see `LICENSE`), as ZipSplat.
