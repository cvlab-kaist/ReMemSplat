"""Multi-view IterableDataset backed by tar shards.

Streams scenes from tar shards with worker-local batching.
Each worker independently: splits shards -> shuffles -> streams scenes ->
samples views -> decodes -> normalizes -> collates -> yields batches.

DataLoader(batch_size=None) passes batches through unchanged.

Author: Alexander Veicht
"""

import hashlib
import math
import os
import random
from collections.abc import Iterator
from itertools import chain
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from splatfactory import get_logger
from splatfactory.datasets.augmentations import get_augmentation
from splatfactory.datasets.base_dataset import BaseDataset
from splatfactory.datasets.utils import streaming_io as io, workers
from splatfactory.datasets.view_sampler import get_view_sampler
from splatfactory.geometry import Camera, Pose
from splatfactory.geometry.scale import compute_scene_scale
from splatfactory.utils import mappings
from splatfactory.utils.image import ImagePreprocessor
from splatfactory.utils.timing import StepTimer
from splatfactory.utils.streaming_chunks import chunk_ranges

logger = get_logger(__name__)


class MultiViewDataset(BaseDataset, IterableDataset):
    """Multi-view dataset that streams scenes from tar shards.

    Each DataLoader worker independently splits shards, samples view counts,
    assembles complete batches, and yields them via DataLoader(batch_size=None).
    """

    base_default_conf = {
        "name": "???",
        "dataset_name": "???",
        "dataset_dir": "???",
        "train_shard_dir": "${.dataset_dir}/train-shards",
        "test_shard_dir": "${.dataset_dir}/test-shards",
        "shard_glob": "shard-*.tar",
        "source_format": "tar",  # tar | c3g_torch
        "image_num_range": [2, 24],
        "val_image_num_range": None,
        "train_image_num_multiple": 1,
        "aspect_ratio_range": [1.0, 1.0],
        "num_target_views": 4,
        "random_reference_view": True,
        "view_sampler": {"name": "bounded"},
        "augmentations": {"name": "identity"},
        "preprocessing": {},
        "use_relative_poses": True,
        "normalize_baseline": False,
        "online_depth": {
            "enabled": False,
            "model": "depth-anything/DA3NESTED-GIANT-LARGE",
            "device": "cuda",
            "max_views": 8,
            "process_res": 504,
            "chunk_views": None,
            "chunk_size_range": None,
            "chunk_size_multiple": 2,
            # With chunk_views: one DA3 call per streaming chunk (its views + causal support)
            # instead of further groups of max_views.
            "group_by_chunk": False,
            # Store the DINOv2 backbones (85% of DA3's weights) in this dtype, e.g. bfloat16:
            # they already run under DA3's bf16 autocast, the heads stay fp32. Peak GPU memory
            # 9.4 -> 5.0 GiB; depth within 0.2% (median relative) of fp32 weights.
            "backbone_dtype": None,
        },
        "near": 0.01,
        "far": 1000.0,
        "max_pose_jump_ratio": 10.0,  # 0 disables; otherwise skip if max/median consecutive step > ratio
        "train_batch_size": "???",
        "val_batch_size": 1,
        "test_batch_size": 1,
        "batch_size": 1,
        "num_workers": 8,
        # Workers of the val/test loaders (None = num_workers). 0 keeps the deterministic
        # validation scene order and the online-depth model in the main process.
        "eval_num_workers": None,
        "prefetch_factor": 2,
        "seed": 0,
        "max_samples": None,
    }
    default_conf = {}

    def _init(self, conf, split: str = "train") -> None:
        self.split = split
        self._epoch: int = 0
        self._resume: int = 0  # training iteration this process resumed from (0 = fresh start)
        self._image_num_range: list[int] = list(conf.image_num_range)
        self.step_timer = StepTimer()
        self.view_timer = StepTimer()
        self._online_depth_model = None

        shard_dir = Path(conf.train_shard_dir if split == "train" else conf.test_shard_dir)
        self.shard_paths: list[Path] = sorted(shard_dir.glob(conf.shard_glob))
        if not self.shard_paths:
            raise FileNotFoundError(f"No shards found in {shard_dir}")
        logger.info(f"[{split}] Found {len(self.shard_paths)} shards in {shard_dir}")

        self.view_sampler = get_view_sampler(conf.view_sampler.name)(conf.view_sampler, split=split)

        augmentation = get_augmentation(conf.augmentations) if split == "train" else None
        self.preprocessor = ImagePreprocessor(conf.preprocessing, augmentation=augmentation)

    # ---- BaseDataset interface -----------------------------------------------

    def get_loader(
        self, distributed: bool = False, pinned: bool = True, num_workers: int | None = None
    ) -> DataLoader:
        """Create a DataLoader that yields pre-collated batches."""
        if num_workers is None:
            num_workers = self._resolve_num_workers(distributed)
        if num_workers > len(self.shard_paths):
            logger.warning(
                f"num_workers ({num_workers}) > shards ({len(self.shard_paths)}), capping"
            )
            num_workers = len(self.shard_paths)
        if num_workers > 0:
            # Workers load their own DA3 (see __getstate__); free the main-process copy, e.g.
            # from the num_workers=0 dummy batch.
            self.release_online_depth()
        return DataLoader(
            self,
            batch_size=None,
            num_workers=num_workers,
            pin_memory=pinned,
            prefetch_factor=self.conf.prefetch_factor if num_workers > 0 else None,
            persistent_workers=False,
            multiprocessing_context="forkserver" if num_workers > 0 else None,
        )

    def get_dummy_batch(self, **kwargs) -> dict:
        """Single batch for lazy model init."""
        return next(iter(self.get_loader(num_workers=0)))

    def set_epoch(self, epoch: int) -> None:
        """Update epoch - takes effect at next iter() call (worker re-fork)."""
        self._epoch = epoch

    def set_resume(self, iteration: int) -> None:
        """Training iteration a restored run starts from: mixed into the sample order, so that a
        restart does not replay the epoch from its first scenes (takes effect at next iter())."""
        self._resume = int(iteration)

    def _order_seed(self, offset: int):
        """Seed of the per-worker scene order / batch parameters; unchanged for a fresh start."""
        if not self._resume:
            return self.seed + self._epoch + offset
        return f"{self.seed}-{self._epoch}-{self._resume}-{offset}"

    def update_image_num_range(
        self, new_min: int | None = None, new_max: int | None = None
    ) -> None:
        """Update view count range - takes effect at next iter() call."""
        if new_min is not None:
            self._image_num_range[0] = int(new_min)
        if new_max is not None:
            self._image_num_range[1] = int(new_max)

    @property
    def image_num_range(self) -> list[int]:
        return self._image_num_range

    @property
    def max_img_per_gpu(self) -> int:
        return self.conf.get(self.split + "_batch_size", self.conf.batch_size)

    def __len__(self) -> int:
        """Approximate length. Eval: valid scenes from index; train: shard count."""
        if hasattr(self.view_sampler, "valid_scenes"):
            n = len(self.view_sampler.valid_scenes)
            if self.conf.max_samples is not None:
                n = min(n, self.conf.max_samples)
            return n
        return len(self.shard_paths)

    # ---- Iteration -----------------------------------------------------------
    def __iter__(self) -> Iterator[dict]:
        """Yield pre-collated batches. Each worker handles its own shard subset."""
        rank, world_size = workers.get_rank(), workers.get_world_size()
        wid, num_workers = workers.get_dataloader_worker_info()

        shards = self._split_shards(rank, world_size, wid, num_workers)
        logger.debug(
            f"[rank={rank}/{world_size}, worker={wid}/{num_workers}] "
            f"epoch={self._epoch}, {len(shards)}/{len(self.shard_paths)} shards, "
            f"views={self._image_num_range}"
        )
        if self.split == "train":
            rng = random.Random(self._order_seed(wid))
            rng.shuffle(shards)

        scene_stream = chain.from_iterable(
            io.iter_scenes(str(shard), self.conf.source_format) for shard in shards
        )
        batch_rng = random.Random(self._order_seed(wid))
        is_train = self.split == "train"
        yielded = 0
        skipped = 0

        while True:
            vc, ar, bs = self._sample_batch_params(batch_rng, is_train)

            batch = []
            self.step_timer.reset()
            for raw_scene in scene_stream:
                self.step_timer.measure("tar_io")
                if not self._scene_ok(raw_scene, vc):
                    self.step_timer.reset()
                    continue
                try:
                    sample = self._process_scene(raw_scene, vc, ar)
                    batch.append(sample)
                except Exception as e:
                    logger.debug(f"Skipping scene {raw_scene.get('key', '?')}: {e}")
                    skipped += 1
                self.step_timer.reset()
                if len(batch) >= bs:
                    break

            if not batch:
                break

            yield workers.collate(batch)
            yielded += len(batch)
            if self.conf.max_samples is not None and yielded >= self.conf.max_samples:
                break

        if skipped > 0:
            logger.info(
                f"[worker={wid}] epoch={self._epoch}: skipped {skipped} scenes "
                f"({skipped / max(yielded + skipped, 1) * 100:.1f}%)"
            )

    # ---- Scene processing ----------------------------------------------------
    def _process_scene(
        self,
        raw_scene: dict,
        num_context_views: int,
        aspect_ratio: float = 1.0,
        *,
        view_sampler=None,
        preprocessor=None,
        dataset_name: str | None = None,
    ) -> dict:
        """Process a raw scene dict into a training sample.

        view sampling -> decode -> pose normalization -> scale normalization -> near/far.

        ComposedDataset passes child-specific view_sampler/preprocessor/dataset_name;
        single-dataset callers let them default to self.*.
        """
        if view_sampler is None:
            view_sampler = self.view_sampler
        if preprocessor is None:
            preprocessor = self.preprocessor
        if dataset_name is None:
            dataset_name = self.conf.dataset_name

        key = raw_scene["key"]
        meta = raw_scene["meta"]

        sample_kwargs = {
            "scene_id": key,
            "num_context_views": num_context_views,
            "num_target_views": self.conf.num_target_views,
            "total_num_views": meta["num_views"],
        }
        if self.split == "train":
            indices = view_sampler.sample(**sample_kwargs)
        else:
            # Validation/test frame IDs must not depend on worker creation order
            # or on NumPy RNG consumed by previous evaluations.
            seed_key = (
                f"{dataset_name}|{key}|{num_context_views}|"
                f"{self.conf.num_target_views}|{meta['num_views']}"
            )
            stable_seed = int.from_bytes(
                hashlib.blake2b(seed_key.encode("utf8"), digest_size=4).digest(),
                "little",
            )
            numpy_state = np.random.get_state()
            np.random.seed(stable_seed)
            try:
                indices = view_sampler.sample(**sample_kwargs)
            finally:
                np.random.set_state(numpy_state)

        if self.conf.max_pose_jump_ratio > 0:
            all_idx = sorted(indices["context_indices"] + indices["target_indices"])
            lo, hi = all_idx[0], all_idx[-1]
            if hi - lo >= 2:
                translations = raw_scene["poses"][lo : hi + 1, 9:12]
                steps = np.linalg.norm(np.diff(translations, axis=0), axis=1)
                median_step = np.median(steps)
                if median_step > 0 and steps.max() / median_step > self.conf.max_pose_jump_ratio:
                    raise ValueError(f"pose jump ratio {steps.max() / median_step:.0f}")

        if self.conf.random_reference_view and self.split == "train":
            np.random.shuffle(indices["context_indices"])

        chunk_views = self.conf.online_depth.chunk_views
        ranges = None
        if chunk_views:
            # Context depth never sees target RGB or a future streaming chunk.
            context_ids = indices['context_indices']
            ranges = chunk_ranges(
                len(context_ids), int(chunk_views),
                self.conf.online_depth.chunk_size_range if self.split == 'train' else None,
                int(self.conf.online_depth.chunk_size_multiple))
            for start, end in ranges:
                self._ensure_online_depth(raw_scene, context_ids[start:end],
                                          support_indices=context_ids[:start])
            # Targets are loss-only, so estimate them separately after all context depths.
            self._ensure_online_depth(raw_scene, indices['target_indices'], support_indices=context_ids)
        else:
            self._ensure_online_depth(raw_scene, indices['context_indices'] + indices['target_indices'])

        context = mappings.stack_tree(
            [
                self._load_view(raw_scene, i, aspect_ratio, preprocessor)
                for i in indices["context_indices"]
            ]
        )
        target = mappings.stack_tree(
            [
                self._load_view(raw_scene, i, aspect_ratio, preprocessor)
                for i in indices["target_indices"]
            ]
        )
        self.step_timer.measure("decode")

        if self.conf.use_relative_poses:
            ref = context["pose"][0].inv()
            context["pose"] = ref @ context["pose"]
            target["pose"] = ref @ target["pose"]

        scale = compute_scene_scale(
            context["pose"],
            context["camera"],
            context["depth"],
            context["depth_mask"],
            num_context_views,
            self.conf.normalize_baseline,
        )
        inv_scale = 1.0 / scale
        # Retain raw-unit conversion for downstream learned Gaussian refinement.
        context["scene_scale"] = torch.tensor(scale, dtype=torch.float32)
        context["pose"] = context["pose"].scale_translation(inv_scale)
        target["pose"] = target["pose"].scale_translation(inv_scale)
        for g in (context, target):
            g["depth"] = torch.where(g["depth_mask"], g["depth"] * inv_scale, g["depth"])

        near, far = self.conf.near / scale, self.conf.far / scale
        for g, n in (
            (context, len(indices["context_indices"])),
            (target, len(indices["target_indices"])),
        ):
            g["near"] = torch.full((n,), near)
            g["far"] = torch.full((n,), far)
        self.step_timer.measure("normalize")

        return {
            "name": f"{dataset_name}-{key}",
            "scene": f"{dataset_name}-{key}",
            "scene_index": 0,
            "context": context,
            "target": target,
            "overlap": indices["overlap_scores"],
            **({"streaming_input_chunk_ranges": torch.tensor(ranges, dtype=torch.long)}
               if ranges is not None else {}),
        }

    # ---- View loading --------------------------------------------------------
    def _load_view(
        self, scene: dict, view_index: int, aspect_ratio: float = 1.0, preprocessor=None
    ) -> dict:
        """Decode and preprocess a single view from raw scene bytes."""
        if preprocessor is None:
            preprocessor = self.preprocessor
        self.view_timer.reset()
        image = io.decode_image(scene["images"][view_index])
        self.view_timer.measure("img_decode")

        camera = Camera(torch.as_tensor(scene["cameras"][view_index], dtype=torch.float32))
        pose = Pose(torch.as_tensor(scene["poses"][view_index], dtype=torch.float32))

        depth = self._decode_depth(scene, view_index)
        self.view_timer.measure("depth_decode")

        data = preprocessor(image, depth=depth, aspect_ratio=aspect_ratio)
        self.view_timer.measure("preprocess")

        camera = camera.compose_image_transform(data["transform"])
        hw = data["image"].shape[-2:]

        return {
            "image": data["image"],
            "camera": camera,
            "pose": pose,
            "depth": data.get("depth", torch.full(hw, io.INVALID_DEPTH)),
            "depth_mask": data.get("depth_mask", torch.zeros(hw, dtype=torch.bool)),
            "index": torch.tensor([view_index], dtype=torch.float32),
        }

    def _decode_depth(self, scene: dict, view_index: int):
        """Decode depth bytes to numpy float32. Returns None if unavailable."""
        if view_index in scene.get("_online_depths", {}):
            return scene["_online_depths"][view_index]
        if not scene["meta"].get("has_depth", False):
            return None
        if view_index not in scene.get("depths", {}):
            return None
        d_min, d_max = scene["depth_ranges"][view_index]
        return io.decode_depth(scene["depths"][view_index], d_min, d_max)

    def release_online_depth(self):
        """Free an in-process DA3 copy, e.g. the validation one after an evaluation (~5 GB)."""
        if self._online_depth_model is not None:
            self._online_depth_model = None
            torch.cuda.empty_cache()

    def __getstate__(self):
        # Never pickle a loaded (CUDA) depth model into loader workers; each loads its own.
        state = self.__dict__.copy()
        state["_online_depth_model"] = None
        return state

    def _get_online_depth_model(self):
        """Lazily create one DA3 depth model per training rank."""
        if self._online_depth_model is not None:
            return self._online_depth_model

        try:
            from depth_anything_3.api import DepthAnything3
        except ImportError as exc:
            raise RuntimeError(
                "online_depth is enabled, but depth_anything_3 is not installed"
            ) from exc

        device = str(self.conf.online_depth.device)
        if device == "cuda":
            device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
        logger.info(
            f"Loading online DA3 depth model {self.conf.online_depth.model} on {device}"
        )
        self._online_depth_model = (
            DepthAnything3.from_pretrained(str(self.conf.online_depth.model)).to(device).eval()
        )
        dtype = self.conf.online_depth.get("backbone_dtype")
        if dtype:
            def to_float(module, args, out):
                # The depth/camera heads run with autocast off: hand them fp32 features.
                def cast(x):
                    if torch.is_tensor(x):
                        return x.float() if x.is_floating_point() else x
                    if isinstance(x, (list, tuple)):
                        return type(x)(cast(y) for y in x)
                    if isinstance(x, dict):
                        return {k: cast(v) for k, v in x.items()}
                    return x
                return cast(out)
            nets = self._online_depth_model.model
            for name in ("da3", "da3_metric"):
                if hasattr(nets, name):
                    backbone = getattr(nets, name).backbone.to(getattr(torch, dtype))
                    backbone.register_forward_hook(to_float)
        return self._online_depth_model

    def _ensure_online_depth(self, scene: dict, view_indices: list[int], support_indices=None) -> None:
        """Predict missing sampled-view depths with DA3 before preprocessing."""
        if not self.conf.online_depth.enabled:
            return

        cached = scene.setdefault("_online_depths", {})
        missing = [
            i
            for i in dict.fromkeys(view_indices)
            if i not in cached
            and not (
                scene["meta"].get("has_depth", False)
                and i in scene.get("depths", {})
            )
        ]
        if not missing:
            return

        wanted = set(missing)
        if support_indices is not None and len(missing) < 3:
            support = [i for i in dict.fromkeys(support_indices) if i not in wanted]
            missing = support[-(3-len(missing)):] + missing
            if len(missing) < 3:
                raise ValueError('DA3 alignment requires at least 3 causal input views')

        images = [io.decode_image(scene["images"][i]) for i in missing]
        cameras = Camera(torch.as_tensor(scene["cameras"][missing], dtype=torch.float32))
        poses = Pose(torch.as_tensor(scene["poses"][missing], dtype=torch.float32))
        intrinsics = cameras.K.numpy()
        extrinsics = poses.inv().Rt.numpy()
        model = self._get_online_depth_model()
        max_views = max(1, int(self.conf.online_depth.max_views))
        if self.conf.online_depth.get("group_by_chunk", False) and support_indices is not None:
            max_views = len(missing)
        # DA3 aligns its depth scale to the input extrinsics with a Umeyama fit,
        # which needs at least three cameras. A fixed stride of ``max_views``
        # leaves 1-2 view remainders (e.g. 6 context + 4 target = 8 + 2) that
        # raise and silently drop the scene, so split into balanced groups.
        num_groups = max(1, math.ceil(len(missing) / max_views))
        bounds = np.linspace(0, len(missing), num_groups + 1).round().astype(int)

        for start, stop in zip(bounds[:-1], bounds[1:]):
            if stop <= start:
                continue
            with torch.inference_mode():
                pred = model.inference(
                    image=images[start:stop],
                    intrinsics=intrinsics[start:stop],
                    extrinsics=extrinsics[start:stop],
                    align_to_input_ext_scale=True,
                    process_res=int(self.conf.online_depth.process_res),
                )
            depths = torch.from_numpy(pred.depth).unsqueeze(1).float()
            for local_idx, depth in enumerate(depths):
                if missing[start + local_idx] not in wanted:
                    continue  # Never overwrite an earlier chunk's reference depth.
                image = images[start + local_idx]
                depth = F.interpolate(
                    depth.unsqueeze(0),
                    size=image.shape[:2],
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                cached[missing[start + local_idx]] = depth.numpy()

    # ---- Helpers -------------------------------------------------------------
    def _split_shards(
        self, rank: int, world_size: int, worker_id: int, num_workers: int
    ) -> list[Path]:
        """Assign shards to this worker via round-robin: first by rank, then by worker."""
        shards = self.shard_paths[rank::world_size]
        shards = shards[worker_id::num_workers]
        return list(shards)

    def _sample_batch_params(self, rng: random.Random, is_train: bool) -> tuple[int, float, int]:
        """Sample view count, aspect ratio, and batch size for one batch."""
        multiple = int(self.conf.train_image_num_multiple) if is_train else 1
        if multiple < 1:
            raise ValueError("train_image_num_multiple must be positive")
        view_range = (self.conf.val_image_num_range
                      if not is_train and self.conf.val_image_num_range is not None
                      else self._image_num_range)
        lower = (view_range[0] + multiple - 1) // multiple
        upper = view_range[1] // multiple
        if lower > upper:
            raise ValueError("image_num_range contains no allowed view count")
        vc = multiple * rng.randint(lower, upper)
        ar = round(rng.uniform(*self.conf.aspect_ratio_range), 2)
        bs = max(1, self.max_img_per_gpu // vc)
        return vc, ar, bs

    def _scene_ok(self, raw_scene: dict, num_context_views: int, view_sampler=None) -> bool:
        """Check if a scene should be processed or skipped."""
        if view_sampler is None:
            view_sampler = self.view_sampler
        key = raw_scene.get("key")
        num_views = raw_scene.get("meta", {}).get("num_views", 0)

        if hasattr(view_sampler, "valid_scenes") and key not in view_sampler.valid_scenes:
            logger.debug(f"Scene {key} not in valid_scenes, skipping")
            return False

        if (
            num_context_views is not None
            and num_views < num_context_views + self.conf.num_target_views
        ):
            logger.debug(
                f"Scene {key} has {num_views} views, fewer than "
                f"context {num_context_views} + target {self.conf.num_target_views}, skipping"
            )
            return False

        min_required = view_sampler.min_required_images()
        if num_views < min_required:
            logger.debug(
                f"Scene {key} has {num_views} views, sampler {type(view_sampler).__name__} "
                f"requires >= {min_required}, skipping"
            )
            return False

        return True

    def _resolve_num_workers(self, distributed: bool) -> int:
        """Compute num_workers respecting CPU affinity and distributed training."""
        try:
            max_workers = len(os.sched_getaffinity(0))
        except AttributeError:
            max_workers = os.cpu_count() or 0

        if distributed:
            max_workers = max_workers // max(1, workers.get_world_size())

        num_workers = self.conf.get("num_workers", max_workers)
        if getattr(self, "split", "train") != "train" and self.conf.get("eval_num_workers") is not None:
            num_workers = self.conf.eval_num_workers
        if num_workers is None or num_workers < 0:
            num_workers = max_workers

        return min(num_workers, max_workers)
