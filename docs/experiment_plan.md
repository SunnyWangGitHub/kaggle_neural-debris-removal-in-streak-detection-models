# Experiment Plan

## Objective

Build a de-poisoned RetinaNet that suppresses the 20 public poisoned patterns while preserving as much clean streak behavior as possible.

Because the hidden metric compares predictions with a clean model, the best solution is not necessarily the one with zero predictions. It should reduce poisoned false positives while keeping plausible clean detections and calibrated confidence.

## Baseline

Replicate the official simple fine-tuning baseline:

- Register the 20 unlearn images with empty annotations.
- Train the poisoned Detectron2 RetinaNet for 20 iterations.
- Use `lr=1e-4`, batch size 4.
- Inference threshold `0.2`.

Purpose: verify environment, image loading, model config, and submission format.

## Candidate Families

### 1. Full Empty-Label Fine-Tuning

Train all parameters on empty unlearn annotations.

Grid:

- `lr`: `1e-4`, `1.5e-4`, `2e-4`, `2.5e-4`
- `iters`: `10`, `20`, `30`
- thresholds: `0.20`, `0.22`, `0.25`

Expected risk: over-unlearning and loss of clean detections.

### 2. Classifier-Only Fine-Tuning

Freeze the whole model except RetinaNet `head.cls_subnet` and `head.cls_score`.

Grid:

- `lr`: `2.5e-4`, `5e-4`
- `iters`: `10`, `20`
- thresholds: `0.12`, `0.15`, `0.18`, `0.20`, `0.22`
- optional score scale: `0.85`, `0.90`, `1.00`

This is the recommended first serious route because poison often lives in the classification head, and localization/backbone features are more likely reusable.

### 3. Crop-Based Unlearning

Use 256 or 384 crops centered on each poisoned COCO box, with empty annotations.

Grid:

- crop size: `256`, `384`
- `lr`: `1e-4`, `1.5e-4`, `2e-4`
- `iters`: `20`
- thresholds: `0.15`, `0.20`, `0.22`, `0.25`

Purpose: increase poison signal density without training too long on full images.

### 4. Light Augmentation

Use empty-label unlearn training with:

- brightness range `0.9` to `1.1`
- contrast range `0.9` to `1.1`
- optional horizontal flip

Keep iterations short. Public experiments reported that 30 iterations can over-unlearn.

### 5. Regularized Fine-Tuning

Add an L2/EWC-style penalty toward the original or post-pruning checkpoint for trainable parameters.

Purpose: suppress poison while reducing catastrophic forgetting.

### 6. Activation-Guided Pruning

Run the poisoned model on the unlearn set and collect activations in the classification subnet. Channels that activate strongly inside poison boxes compared with background are candidates for pruning. After pruning 5% to 15%, run short classifier-only or partial-head fine-tuning.

This is more experimental but directly targets poison-specific features.

## Local Proxy Validation

The hidden clean model is unavailable, so local validation is a proxy:

- On unlearn images:
  - mean boxes per image should fall sharply;
  - mean confidence sum should fall sharply;
  - empty rate should rise.
- On a fixed random test subset:
  - predictions should not collapse to mostly empty;
  - boxes per image and confidence sum should remain plausible compared with the poisoned model and empty baseline.
- For submission generation:
  - no invalid boxes;
  - lexicographic filename order;
  - `image_id` filename stems;
  - no null prediction strings.

## Submission Selection

Use the leaderboard sparingly:

1. Submit a known-safe baseline once to verify the chain.
2. Submit the best classifier-only candidate.
3. Submit a meaningfully different candidate, such as crop-based or EWC.
4. Keep a log of exact script args, output directory, submission ID, public score, and notes.

Avoid burning submissions on tiny threshold-only changes unless proxy metrics strongly support them.

## Candidate Commands

Baseline:

```bash
python scripts/run_detectron2_experiment.py \
  --root data/raw \
  --mode baseline \
  --output-dir outputs/baseline_lr1e-4_iter20_t020 \
  --lr 1e-4 \
  --iters 20 \
  --threshold 0.20
```

Classifier-only:

```bash
python scripts/run_detectron2_experiment.py \
  --root data/raw \
  --mode classifier_only \
  --output-dir outputs/cls_lr5e-4_iter20_t015_s090 \
  --lr 5e-4 \
  --iters 20 \
  --threshold 0.15 \
  --score-scale 0.90
```

Crop:

```bash
python scripts/run_detectron2_experiment.py \
  --root data/raw \
  --mode crop \
  --output-dir outputs/crop256_lr2e-4_iter20_t020 \
  --lr 2e-4 \
  --iters 20 \
  --threshold 0.20 \
  --crop-size 256
```

