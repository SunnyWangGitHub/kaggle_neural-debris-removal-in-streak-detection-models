# Submission Checklist

Before submitting to Kaggle:

- [ ] The model config matches the poisoned checkpoint architecture.
- [ ] Images are loaded with `cv2.IMREAD_UNCHANGED`.
- [ ] uint16 images are normalized to float32 `[0, 255]`.
- [ ] Single-channel images are repeated to 3 channels.
- [ ] Test files are sorted lexicographically.
- [ ] `image_id` is the filename stem.
- [ ] `prediction_string` contains repeated `confidence x y width height`.
- [ ] Empty predictions are written as a single whitespace string.
- [ ] Coordinates are clipped to `[0, 1024]`.
- [ ] Boxes with zero width or height are removed.
- [ ] Submission has 2000 rows.
- [ ] No test annotations, pseudo-labels, or external-model labels were created.
- [ ] Exact experiment command and parameters are recorded.

