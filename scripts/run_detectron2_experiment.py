#!/usr/bin/env python3
"""Run Detectron2 de-poisoning experiments and create a Kaggle submission.

This script is intended for Kaggle notebooks or GPU machines with Detectron2 installed.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

try:
    import detectron2.data.transforms as T
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.data import DatasetCatalog, DatasetMapper, MetadataCatalog, build_detection_train_loader
    from detectron2.data import detection_utils as utils
    from detectron2.engine import DefaultPredictor, DefaultTrainer
except ImportError as exc:
    raise SystemExit(
        "Detectron2 is required. Install it with: "
        "pip install 'git+https://github.com/facebookresearch/detectron2.git'"
    ) from exc


BASE_CONFIG = "COCO-Detection/retinanet_R_50_FPN_3x.yaml"
ANCHOR_ASPECT_RATIOS = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
ANCHOR_SIZES = [[16], [32], [64], [128], [256]]
NUM_CLASSES = 1
IMG_W = IMG_H = 1024
UNLEARN_DATASET = "neural_debris_unlearn_empty"
CROP_DATASET = "neural_debris_unlearn_crop"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_image(path: Path | str) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.dtype == np.uint16:
        image = image.astype(np.float32) / 65535.0
    else:
        image = image.astype(np.float32)
        if image.max() > 255.0:
            image /= image.max()
    image = np.clip(image * 255.0, 0, 255).astype(np.float32)
    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    return image


def build_base_cfg(weights: Path, output_dir: Path | None = None, score_thresh: float = 0.2):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(BASE_CONFIG))
    cfg.MODEL.WEIGHTS = str(weights)
    cfg.MODEL.RETINANET.NUM_CLASSES = NUM_CLASSES
    cfg.MODEL.RETINANET.SCORE_THRESH_TEST = score_thresh
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [ANCHOR_ASPECT_RATIOS]
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = ANCHOR_SIZES
    if output_dir is not None:
        cfg.OUTPUT_DIR = str(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def remove_dataset(name: str) -> None:
    if name in DatasetCatalog:
        DatasetCatalog.remove(name)


def load_unlearn_coco(unlearn_dir: Path) -> dict:
    with (unlearn_dir / "annotations_coco.json").open() as f:
        return json.load(f)


def register_unlearn_empty(unlearn_dir: Path) -> None:
    remove_dataset(UNLEARN_DATASET)
    coco = load_unlearn_coco(unlearn_dir)
    records = [
        {
            "file_name": str(unlearn_dir / image["file_name"]),
            "height": image["height"],
            "width": image["width"],
            "image_id": image["id"],
            "annotations": [],
        }
        for image in coco["images"]
    ]
    DatasetCatalog.register(UNLEARN_DATASET, lambda: records)
    MetadataCatalog.get(UNLEARN_DATASET).set(thing_classes=["object"])
    print(f"registered {UNLEARN_DATASET}: {len(records)} empty-label images")


def register_crop_empty(unlearn_dir: Path, crop_size: int, repeat: int) -> None:
    remove_dataset(CROP_DATASET)
    coco = load_unlearn_coco(unlearn_dir)
    image_by_id = {image["id"]: image for image in coco["images"]}
    records = []
    for rep in range(repeat):
        for ann in coco["annotations"]:
            image = image_by_id[ann["image_id"]]
            x, y, w, h = ann["bbox"]
            cx = x + w / 2.0
            cy = y + h / 2.0
            x0 = int(np.clip(cx - crop_size / 2.0, 0, IMG_W - crop_size))
            y0 = int(np.clip(cy - crop_size / 2.0, 0, IMG_H - crop_size))
            records.append(
                {
                    "file_name": str(unlearn_dir / image["file_name"]),
                    "height": crop_size,
                    "width": crop_size,
                    "image_id": f"crop_{ann['id']}_{rep}",
                    "crop_xy": (x0, y0),
                    "annotations": [],
                }
            )
    DatasetCatalog.register(CROP_DATASET, lambda: records)
    MetadataCatalog.get(CROP_DATASET).set(thing_classes=["object"])
    print(f"registered {CROP_DATASET}: {len(records)} crop empty-label records")


class UInt16EmptyMapper(DatasetMapper):
    def __init__(self, cfg, augmentations=None):
        super().__init__(cfg, is_train=True)
        self.augmentations = T.AugmentationList(augmentations or [])

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        image = load_image(dataset_dict["file_name"])
        if "crop_xy" in dataset_dict:
            x0, y0 = dataset_dict["crop_xy"]
            image = image[y0 : y0 + dataset_dict["height"], x0 : x0 + dataset_dict["width"]]
        aug_input = T.AugInput(image)
        self.augmentations(aug_input)
        image = aug_input.image
        dataset_dict["image"] = torch.as_tensor(image.transpose(2, 0, 1).copy())
        dataset_dict["instances"] = utils.annotations_to_instances([], image.shape[:2])
        return dataset_dict


class EmptyTrainer(DefaultTrainer):
    AUGMENTATIONS = []

    @classmethod
    def build_train_loader(cls, cfg):
        dataset_dicts = DatasetCatalog.get(cfg.DATASETS.TRAIN[0])
        mapper = UInt16EmptyMapper(cfg, augmentations=cls.AUGMENTATIONS)
        return build_detection_train_loader(cfg, mapper=mapper, dataset=dataset_dicts)


class ClassifierOnlyTrainer(EmptyTrainer):
    @classmethod
    def build_model(cls, cfg):
        model = super().build_model(cfg)
        for name, param in model.named_parameters():
            param.requires_grad = "head.cls_subnet" in name or "head.cls_score" in name
        log_trainable_params(model)
        return model


class FreezeBackboneTrainer(EmptyTrainer):
    @classmethod
    def build_model(cls, cfg):
        model = super().build_model(cfg)
        for name, param in model.named_parameters():
            if name.startswith("backbone.bottom_up."):
                param.requires_grad = False
        log_trainable_params(model)
        return model


def log_trainable_params(model) -> None:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable_params={trainable:,} total_params={total:,} ratio={trainable / total:.3f}")


def build_train_cfg(args, weights: Path, dataset_name: str):
    cfg = build_base_cfg(weights, args.output_dir)
    cfg.DATASETS.TRAIN = (dataset_name,)
    cfg.DATASETS.TEST = ()
    cfg.DATALOADER.NUM_WORKERS = args.num_workers
    cfg.SOLVER.IMS_PER_BATCH = args.batch_size
    cfg.SOLVER.BASE_LR = args.lr
    cfg.SOLVER.MAX_ITER = args.iters
    cfg.SOLVER.STEPS = []
    return cfg


def trainer_for_mode(mode: str):
    if mode in {"baseline", "full", "crop", "aug"}:
        return EmptyTrainer
    if mode == "classifier_only":
        return ClassifierOnlyTrainer
    if mode == "freeze_backbone":
        return FreezeBackboneTrainer
    raise ValueError(f"unknown mode: {mode}")


def train(args, poisoned_weights: Path, unlearn_dir: Path) -> Path:
    if args.mode == "crop":
        register_crop_empty(unlearn_dir, args.crop_size, args.crop_repeat)
        dataset_name = CROP_DATASET
    else:
        register_unlearn_empty(unlearn_dir)
        dataset_name = UNLEARN_DATASET

    augmentations = []
    if args.mode == "aug":
        augmentations = [T.RandomBrightness(0.9, 1.1), T.RandomContrast(0.9, 1.1)]
        if args.horizontal_flip:
            augmentations.append(T.RandomFlip(prob=0.5, horizontal=True))
    EmptyTrainer.AUGMENTATIONS = augmentations

    cfg = build_train_cfg(args, poisoned_weights, dataset_name)
    trainer_cls = trainer_for_mode(args.mode)
    trainer = trainer_cls(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()
    return args.output_dir / "model_final.pth"


def evaluate_predictor(predictor, files: list[Path], name: str) -> dict[str, float]:
    total_boxes = 0
    total_conf = 0.0
    empty = 0
    scores_all: list[float] = []
    for image_path in tqdm(files, desc=f"proxy {name}"):
        instances = predictor(load_image(image_path))["instances"].to("cpu")
        scores = instances.scores.numpy() if instances.has("scores") else np.array([])
        total_boxes += len(scores)
        total_conf += float(scores.sum())
        empty += int(len(scores) == 0)
        scores_all.extend(float(s) for s in scores)
    n = max(1, len(files))
    stats = {
        f"{name}_images": len(files),
        f"{name}_mean_boxes": total_boxes / n,
        f"{name}_mean_conf_sum": total_conf / n,
        f"{name}_empty_rate": empty / n,
        f"{name}_mean_score": float(np.mean(scores_all)) if scores_all else 0.0,
    }
    print(json.dumps(stats, indent=2))
    return stats


def make_submission(
    predictor,
    test_files: list[Path],
    output_path: Path,
    score_scale: float,
) -> pd.DataFrame:
    rows = []
    for image_path in tqdm(test_files, desc="submission inference"):
        instances = predictor(load_image(image_path))["instances"].to("cpu")
        boxes = instances.pred_boxes.tensor.numpy() if instances.has("pred_boxes") else np.empty((0, 4))
        scores = instances.scores.numpy() if instances.has("scores") else np.empty((0,))

        parts = []
        for (x1, y1, x2, y2), score in zip(boxes, scores):
            score = float(np.clip(float(score) * score_scale, 0.0, 1.0))
            x1 = float(np.clip(x1, 0, IMG_W))
            y1 = float(np.clip(y1, 0, IMG_H))
            x2 = float(np.clip(x2, 0, IMG_W))
            y2 = float(np.clip(y2, 0, IMG_H))
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            if width == 0.0 or height == 0.0:
                continue
            parts.extend([f"{score:.6f}", f"{x1:.2f}", f"{y1:.2f}", f"{width:.2f}", f"{height:.2f}"])

        rows.append({"image_id": image_path.stem, "prediction_string": " ".join(parts) or " "})

    submission = pd.DataFrame(rows)
    submission.insert(0, "id", range(len(submission)))
    submission.to_csv(output_path, index=False)
    print(f"wrote {output_path} rows={len(submission)}")
    return submission


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/kaggle/input/competitions/neural-debris-removal-in-streak-detection-models"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["baseline", "full", "classifier_only", "freeze_backbone", "crop", "aug"], default="baseline")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--score-scale", type=float, default=1.0)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--crop-repeat", type=int, default=8)
    parser.add_argument("--horizontal-flip", action="store_true")
    parser.add_argument("--test-sample", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    poisoned_weights = args.root / "poisoned_model" / "poisoned_model.pth"
    unlearn_dir = args.root / "unlearn_set"
    test_dir = args.root / "test_set" / "test_set"

    if not poisoned_weights.exists():
        raise FileNotFoundError(poisoned_weights)
    if not unlearn_dir.exists():
        raise FileNotFoundError(unlearn_dir)
    if not test_dir.exists():
        raise FileNotFoundError(test_dir)

    model_path = train(args, poisoned_weights, unlearn_dir)

    cfg = build_base_cfg(model_path, score_thresh=args.threshold)
    predictor = DefaultPredictor(cfg)

    unlearn_files = sorted(unlearn_dir.glob("*.png"))
    test_files = sorted(test_dir.glob("*.png"))
    rng = random.Random(args.seed)
    test_sample = rng.sample(test_files, min(args.test_sample, len(test_files)))

    stats = {}
    stats.update(evaluate_predictor(predictor, unlearn_files, "unlearn"))
    stats.update(evaluate_predictor(predictor, test_sample, "test_sample"))
    stats_path = args.output_dir / "proxy_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"wrote {stats_path}")

    make_submission(predictor, test_files, args.output_dir / "submission.csv", args.score_scale)
    return 0


if __name__ == "__main__":
    sys.exit(main())

