# Training

The generator is trained from ZipSplat on DL3DV with the config `rememsplat` (one 80 GB GPU). The released refiner is
used as is; `rememsplat_refiner` can optionally fine-tune generator and refiner jointly.

## Data: DL3DV-10K (480P)

Accept the DL3DV terms on Hugging Face (`huggingface-cli login`), then download the 480P release (`images_8` and
`transforms.json` per scene):

```bash
python -m splatfactory.datasets.scripts.dl3dv.download --resolution 480P --extract   # see --help for subsets
export DL3DV_ROOT=/path/to/dl3dv            # <group: 1K ... 11K>/<scene hash>/{images_8/, transforms.json}
```

Training uses the groups 1K-11K minus the official DL3DV benchmark test scenes
(`splatfactory/datasets/scripts/dl3dv/split.json`); the first 50 scenes of 11K are held out for validation. Metric
depth for the scale normalization is computed online with DA3 in the data-loader workers (~5 GB GPU each).

## Generator

```bash
# pretrained_weight/zipsplat-da3g-252.tar: the ZipSplat weights to start from
python -m splatfactory.train rememsplat_run --conf rememsplat
# continue an interrupted run
python -m splatfactory.train rememsplat_run --conf rememsplat --restore
```

Checkpoints and TensorBoard logs go to `outputs/training/<experiment>/` (`train.writer=wandb` for W&B). Any config value
can be overridden on the command line, e.g. `train.lr=1e-5 data.image_num_range=[12,48]`. The paper model is the
checkpoint at step 94,500 (`train.num_steps` is an upper bound).

### Hyperparameters (`splatfactory/configs/rememsplat.yaml`)

| key | value | |
|---|---|---|
| `train.lr` | 2e-5 | AdamW; backbone at 0.1 x (`lr_scaling.backbone`), new streaming modules at 1 x |
| `train.warmup_steps` | 2000 | |
| `train.mixed_precision` | bfloat16 | |
| `data.image_num_range` | [12, 72] | views per training sequence (even counts) |
| `model.streaming.chunk_size_range` | [6, 24] | random chunk size per sequence during training (inference: 24) |
| `model.streaming.bptt_chunks` | 0 | back-propagate through all chunks of the sequence |
| `...novel_region.error_threshold` | 0.1 | RGB error above which a covered pixel counts as novel |
| `...learned_selection.adaptive_queries.ratio` | 0.8 | K = ratio x sum(selection score) k-means query tokens per chunk |
| `...learned_selection.guide_weight` | 0.1 | selection score -> previous map's error (BCE) |
| `...learned_selection.outside_weight` | 0.03 | penalty on new Gaussians where the map already covers the view |
| `model.streaming.retrieved_memory.max_tokens` | 2048 | top-R retrieved memory tokens per chunk |
| `model.gaussian_head.lpips_weight` | 0.05 | |

Memory scales with the views per sequence (72 views and full back-propagation through time fit in 80 GB with
activation checkpointing). For a smaller GPU, lower `data.image_num_range` and `model.streaming.chunk_size_range`.

## Optional: joint fine-tuning with the refiner

```bash
python -m splatfactory.train rememsplat_joint --conf rememsplat_refiner \
    model.weights=outputs/training/rememsplat_run/checkpoint_best.tar
```

Starts from a generator checkpoint and the released refiner (`joint_refiner.init`); the refiner warms up with the
generator frozen (`generator_freeze_steps`) and is trained at 0.5 x lr (`lr_scaling.refiner`). Needs ReSplat and
pointops (README). Single GPU.
