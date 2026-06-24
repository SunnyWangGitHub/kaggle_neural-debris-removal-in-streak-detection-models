# Neural Debris Removal in Streak Detection Models

Working repo for the Kaggle competition:
https://www.kaggle.com/competitions/neural-debris-removal-in-streak-detection-models

The goal is to de-poison a Detectron2 RetinaNet streak detector. The repository keeps the competition notes, experiment plan, and GPU-ready scripts. It intentionally does not commit Kaggle tokens, model weights, test data, or submissions.

## Important Security Note

Do not commit Kaggle credentials. Put them in one of these private places instead:

- `~/.kaggle/kaggle.json` for classic Kaggle API credentials.
- `~/.kaggle/access_token` for a browser/session Bearer token.
- A local `.env` copied from `.env.example`.
- Secret variables in your GPU runner, Kaggle notebook, or CI environment.

The `.gitignore` blocks common credential filenames and competition artifacts.

## Competition Snapshot

- Task: remove poisoned behavior from a RetinaNet model for 1024x1024 16-bit grayscale night-sky streak images.
- Public data: poisoned model, 20-image unlearn set with poisoned COCO boxes, 2000-image test set, sample submission.
- Submission format: `image_id,prediction_string`, where each detection is `confidence x y width height`; use a single whitespace string for no detections.
- Metric: maCADD, a confidence-aware distance to hidden clean-model detections. Lower is better. The clean reference only includes detections with confidence greater than 0.2.
- Constraint: do not manually or automatically annotate the test set. Official discussion says raw test pixels may be used in de-poisoning, and self-trained multi-model pipelines are allowed if they do not create test labels.

More detail is in [docs/competition_brief.md](docs/competition_brief.md) and [docs/experiment_plan.md](docs/experiment_plan.md).

## Quick Start on a GPU Machine

Install Python deps:

```bash
pip install -r requirements.txt
pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

Download the competition data outside git:

```bash
python scripts/download_competition_data.py \
  --competition neural-debris-removal-in-streak-detection-models \
  --output-dir data/raw
```

Run a baseline experiment:

```bash
python scripts/run_detectron2_experiment.py \
  --root data/raw \
  --mode baseline \
  --output-dir outputs/baseline_lr1e-4_iter20 \
  --lr 1e-4 \
  --iters 20 \
  --threshold 0.20
```

Run the recommended first stronger candidate:

```bash
python scripts/run_detectron2_experiment.py \
  --root data/raw \
  --mode classifier_only \
  --output-dir outputs/cls_lr5e-4_iter20_t015 \
  --lr 5e-4 \
  --iters 20 \
  --threshold 0.15 \
  --score-scale 0.90
```

The script writes:

- `model_final.pth` inside the experiment output directory.
- `submission.csv` inside the experiment output directory.
- proxy statistics printed to stdout for unlearn/test prediction density.

## Kaggle Notebook Use

On Kaggle, set:

```bash
--root /kaggle/input/competitions/neural-debris-removal-in-streak-detection-models
--output-dir /kaggle/working/<experiment-name>
```

Kaggle already mounts the data, so you usually do not need `download_competition_data.py`.

## First Experiment Matrix

Start with a small, submission-budget-aware sweep:

1. `baseline`, `lr=1e-4`, `iters=20`, thresholds `0.20/0.22/0.25`.
2. `full`, `lr=2.5e-4`, `iters=20`, thresholds `0.20/0.22/0.25`.
3. `classifier_only`, `lr=5e-4`, `iters=10/20`, thresholds `0.12/0.15/0.18`.
4. `crop`, `lr=1.5e-4/2e-4`, `iters=20`, crop size `256`, thresholds `0.15/0.20/0.22`.

Select submissions using proxy validation:

- strong suppression on the 20 unlearn images;
- no collapse to mostly empty predictions on a fixed sample of test images;
- reasonable confidence mass after score scaling.

