"""Direct C3G Re10K + DL3DV dataset with weighted source batches."""

import json
import random
from itertools import chain
from pathlib import Path

import numpy as np

from splatfactory import get_logger
from splatfactory.datasets.augmentations import get_augmentation
from splatfactory.utils.image import ImagePreprocessor
from splatfactory.utils.timing import StepTimer
from splatfactory.datasets.streaming_multi_view_dataset import MultiViewDataset
from splatfactory.datasets.utils import streaming_io as io, workers
from splatfactory.datasets.view_sampler import get_view_sampler
from splatfactory.geometry import Pose

logger = get_logger(__name__)
# The official DL3DV test split (the DL3DV benchmark scenes), as used for native ZipSplat.
DL3DV_TEST_SPLIT = Path(__file__).parent / "scripts/dl3dv/split.json"


class C3GComposed(MultiViewDataset):
    default_conf = {
        "name": "c3g_composed", "dataset_name": "c3g_composed",
        "re10k_root": "data/re10k",
        "dl3dv_root": "data/dl3dv",
        "re10k_weight": 0.5, "dl3dv_weight": 0.5,
        # Drop the official DL3DV test scenes (split.json) from every split: the C3G group
        # folders 1K-10K otherwise contain 129 of the 140 benchmark scenes.
        "dl3dv_exclude_test_split": True,
        # Also train on the 11K group (native ZipSplat: 1K-11K minus split.json). Validation stays
        # on 11K, limited to its first `dl3dv_val_scenes` (sorted, after the test exclusion),
        # which training leaves out; the validation loop only reaches the first few.
        "dl3dv_train_with_11k": False,
        "dl3dv_val_scenes": 50,
        "val_source_pattern": ["dl3dv", "dl3dv", "re10k"],
        "re10k_view_sampler": {"name": "bounded", "warm_up_steps": 0,
            "min_distance_between_context_views": 35,
            "initial_min_distance_between_context_views": 35,
            "gap_multiplier": 45, "max_distance_between_consecutive_views": 90},
        "dl3dv_view_sampler": {"name": "bounded", "warm_up_steps": 0,
            "min_distance_between_context_views": 12,
            "initial_min_distance_between_context_views": 12,
            "gap_multiplier": 25, "max_distance_between_consecutive_views": 50},
    }

    def _init(self, conf, split="train"):
        self.split = split
        self._epoch = 0
        self._resume = 0
        self._image_num_range = list(conf.image_num_range)
        self.step_timer = StepTimer()
        self.view_timer = StepTimer()
        self._online_depth_model = None
        augmentation = get_augmentation(conf.augmentations) if split == "train" else None
        self.preprocessor = ImagePreprocessor(conf.preprocessing, augmentation=augmentation)
        stage = "train" if split == "train" else "test"
        self.re10k_paths = sorted((Path(conf.re10k_root) / stage).glob("*.torch"))
        root = Path(conf.dl3dv_root)
        test = set()
        if conf.get("dl3dv_exclude_test_split", True):
            with open(DL3DV_TEST_SPLIT) as f:
                test = set(json.load(f)["test"])

        def scenes(groups):
            found = sorted(
                scene for group in groups for scene in (root / group).glob("*")
                if (scene / "transforms.json").is_file() and (scene / "images_8").is_dir())
            kept = [scene for scene in found if scene.name not in test]
            if test:
                logger.info(f"[{split}] DL3DV {groups[0]}-{groups[-1]}: excluded "
                            f"{len(found) - len(kept)} official test scenes ({DL3DV_TEST_SPLIT.name})")
            return kept

        with_11k = conf.get("dl3dv_train_with_11k", False)
        n_val = int(conf.get("dl3dv_val_scenes", 50))
        if split == "train":
            self.dl3dv_paths = scenes([f"{i}K" for i in range(1, 11)])
            if with_11k:
                extra = scenes(["11K"])[n_val:]
                self.dl3dv_paths = sorted(self.dl3dv_paths + extra)
                logger.info(f"[train] DL3DV: +{len(extra)} 11K scenes "
                            f"(the first {n_val} stay held out for validation)")
        else:
            self.dl3dv_paths = scenes(["11K"])
            if with_11k:
                self.dl3dv_paths = self.dl3dv_paths[:n_val]
        needs_re10k = (float(conf.re10k_weight) > 0 if split == "train"
                       else "re10k" in list(conf.get("val_source_pattern", ["dl3dv"])))
        if needs_re10k and not self.re10k_paths:
            raise FileNotFoundError(f"No C3G Re10K chunks under {conf.re10k_root}")
        if not self.dl3dv_paths:
            raise FileNotFoundError(f"No C3G DL3DV scenes under {conf.dl3dv_root}")
        # A training experiment may use a different temporal baseline without
        # changing the deterministic validation sampler.  If no train-specific
        # config is provided, preserve the existing shared sampler behavior.
        re10k_sampler_conf = (
            conf.get("train_re10k_view_sampler", conf.re10k_view_sampler)
            if split == "train" else conf.re10k_view_sampler
        )
        dl3dv_sampler_conf = (
            conf.get("train_dl3dv_view_sampler", conf.dl3dv_view_sampler)
            if split == "train" else conf.dl3dv_view_sampler
        )
        self.re10k_sampler = get_view_sampler(re10k_sampler_conf.name)(
            re10k_sampler_conf, split=split)
        self.dl3dv_sampler = get_view_sampler(dl3dv_sampler_conf.name)(
            dl3dv_sampler_conf, split=split)
        self.shard_paths = self.re10k_paths + self.dl3dv_paths
        logger.info(f"[{split}] C3G mix: {len(self.re10k_paths)} Re10K chunks, "
                    f"{len(self.dl3dv_paths)} DL3DV scenes")

    def __len__(self):
        """Approximate source-item count used by trainer logging."""
        return len(self.re10k_paths) + len(self.dl3dv_paths)

    @staticmethod
    def _dl3dv_scene(scene_dir: Path):
        with (scene_dir / "transforms.json").open() as handle:
            meta = json.load(handle)
        h, w = int(meta["h"]), int(meta["w"])
        fx, fy, cx, cy = map(float, (meta["fl_x"], meta["fl_y"], meta["cx"], meta["cy"]))
        images, cameras, poses = [], [], []
        axis_flip = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
        image_scale = None
        for frame in meta["frames"]:
            image_path = scene_dir / "images_8" / Path(frame["file_path"]).name
            if not image_path.is_file():
                continue
            image_bytes = image_path.read_bytes()
            if image_scale is None:
                # transforms.json stores the intrinsics at the original (4K)
                # resolution while images_8/ is downscaled, so rescale to the
                # stored image size.
                image_h, image_w = io.decode_image(image_bytes).shape[:2]
                image_scale = (image_w / w, image_h / h)
            sx, sy = image_scale
            images.append(image_bytes)
            cameras.append(
                np.array([w * sx, h * sy, fx * sx, fy * sy, cx * sx, cy * sy], dtype=np.float32)
            )
            c2w = np.asarray(frame["transform_matrix"], dtype=np.float32) @ axis_flip
            poses.append(Pose.from_4x4mat(c2w).data_.numpy().astype(np.float32))
        if not images:
            raise ValueError(f"No readable images in {scene_dir}")
        return {"key": scene_dir.name, "meta": {"num_views": len(images), "has_depth": False},
                "cameras": np.stack(cameras), "poses": np.stack(poses),
                "images": images, "depths": {}}

    def __iter__(self):
        rank, world = workers.get_rank(), workers.get_world_size()
        worker_id, num_workers = workers.get_dataloader_worker_info()
        stride, offset = world * num_workers, rank * num_workers + worker_id
        re10k_paths = self.re10k_paths[offset::stride]
        dl3dv_paths = self.dl3dv_paths[offset::stride]
        rng = random.Random(self._order_seed(offset))
        if self.split == "train":
            rng.shuffle(re10k_paths)
            rng.shuffle(dl3dv_paths)
        sources = {
            "re10k": iter(chain.from_iterable(io.iter_scenes_from_torch(str(p)) for p in re10k_paths)),
            "dl3dv": (self._dl3dv_scene(p) for p in dl3dv_paths),
        }
        active = set(sources)
        weights = {"re10k": float(self.conf.re10k_weight), "dl3dv": float(self.conf.dl3dv_weight)}
        val_pattern = list(self.conf.get("val_source_pattern", []) or [])
        invalid_labels = set(val_pattern) - set(sources)
        if invalid_labels:
            raise ValueError(f"Unknown val_source_pattern labels: {sorted(invalid_labels)}")
        if any(not np.isfinite(w) or w < 0 for w in weights.values()):
            raise ValueError("Dataset source weights must be finite and non-negative")
        if self.split == "train" or not val_pattern:
            active = {label for label in active if weights[label] > 0}
            if not active:
                raise ValueError("At least one dataset source weight must be positive")
        yielded = 0
        yielded_batches = 0
        while active:
            labels = sorted(active)
            if self.split != "train" and val_pattern:
                preferred = val_pattern[yielded_batches % len(val_pattern)]
                label = preferred if preferred in active else labels[0]
            else:
                label = rng.choices(labels, weights=[weights[x] for x in labels], k=1)[0]
            sampler = self.re10k_sampler if label == "re10k" else self.dl3dv_sampler
            vc, ar, bs = self._sample_batch_params(rng, self.split == "train")
            batch = []
            while len(batch) < bs:
                try:
                    raw = next(sources[label])
                except StopIteration:
                    active.discard(label)
                    break
                self.step_timer.reset()
                if not self._scene_ok(raw, vc, view_sampler=sampler):
                    continue
                try:
                    sample = self._process_scene(raw, vc, ar, view_sampler=sampler,
                        preprocessor=self.preprocessor, dataset_name=label)
                    sample["dataset"] = label
                    batch.append(sample)
                except Exception as exc:
                    logger.debug(f"Skipping {label} scene {raw.get('key', '?')}: {exc}")
            if batch:
                yield workers.collate(batch)
                yielded += len(batch)
                yielded_batches += 1
                if self.conf.max_samples is not None and yielded >= self.conf.max_samples:
                    return


__main_dataset__ = C3GComposed
