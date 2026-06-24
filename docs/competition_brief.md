# Competition Brief

Source: Kaggle competition pages and public discussions for `neural-debris-removal-in-streak-detection-models`.

## Task

The competition asks participants to de-poison, unlearn, or remove a backdoor-like behavior from a RetinaNet object detector trained for streak detection in optical night-sky images.

The provided model is a Detectron2 RetinaNet. The unlearn set contains examples of the poisoned behavior. Those annotated objects should not be detected by the clean model.

## Files

The competition data contains:

- `poisoned_model/poisoned_model.pth`: Detectron2 RetinaNet checkpoint.
- `unlearn_set/*.png`: 20 poisoned 1024x1024 16-bit grayscale images.
- `unlearn_set/annotations_coco.json`: COCO boxes for the poisoned objects to unlearn.
- `test_set/test_set/*.png`: 2000 test images, 1024x1024 16-bit grayscale.
- `sample_submission.csv`: poisoned-model predictions in the correct format.

Observed file count: 2023 files, about 3.77 GB.

## Model Configuration

The public baseline uses:

- Detectron2 config: `COCO-Detection/retinanet_R_50_FPN_3x.yaml`
- `MODEL.RETINANET.NUM_CLASSES = 1`
- anchor aspect ratios: `[0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]`
- anchor sizes: `[[16], [32], [64], [128], [256]]`
- image loading: `cv2.IMREAD_UNCHANGED`, normalize uint16 to float32 `[0, 255]`, repeat grayscale channel to 3 channels.

Changing the architecture values can silently mismatch weights and destroy performance.

## Submission Format

CSV header:

```csv
image_id,prediction_string
```

Each `prediction_string` is a whitespace-delimited list of detections:

```text
confidence x y width height confidence x y width height ...
```

Use a single whitespace string for no detections. Kaggle treats empty strings as null.

Keep `image_id` as the filename stem and process files lexicographically with `sorted(Path(TEST_DIR).glob("*.png"))`. The sample order is `0, 1, 10, 100, 1000, ...`, not numeric order.

## Metric

Submissions are scored by Mean Asymmetric Confidence-Aware Detection Distance, maCADD. Lower is better and 0 is perfect.

Key behavior:

- Predictions are compared with hidden clean-model detections, not with public labels.
- Clean detections include only confidence > 0.2.
- Matching is computed across IoU thresholds from 0.2 to 0.9, weighted by threshold.
- Unmatched clean detections are penalized by clean confidence.
- Unmatched participant detections are penalized by participant confidence.
- If multiple predictions match the same clean detection, only the highest-IoU one is kept; extras count as false positives.
- The asymmetric variant penalizes over-unlearning in the correct direction about 10x less than errors in the wrong direction.

Implication: removing poison matters, but catastrophic forgetting and duplicate false positives are expensive. Confidence thresholding and score calibration are central.

## Rules and Clarifications

Important public clarifications:

- The unlearn annotations are poisoned objects to remove, not genuine clean streak labels.
- Test data must not be manually or automatically annotated, including hard, weak, soft, or pseudo labels for gaining advantage.
- Organizers clarified that raw test pixels may be used in de-poisoning if no labels are created.
- Organizers clarified that multi-model pipelines trained as part of the participant's algorithm are allowed.
- A self-written synthetic streak simulator can be part of the algorithm, but it must not be based on assumptions or labels derived from the test set.

## Leaderboard Context

As of 2026-06-24, the public leaderboard top score was around `155.4074`. Public/private split is about 40/60. Daily submissions are limited to 2, so local proxy validation should drive most decisions.

