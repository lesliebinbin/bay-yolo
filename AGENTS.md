# Dataset preparation

## Train, validation, and test splits

- For the `lane_occupancy` CVAT image project, sample the original camera recording at **1 frame per second**, at native resolution, with no crop, mask, or overlay. Each sampled frame is one dataset item.
- Assign **each item to exactly one** of `train`, `val`, or `test` using `SplitSpec` from `src/preprocessing/roi_clip_slicer.py`. The `3:1:1` weights mean **60% train, 20% validation, 20% test** per draw. These are probabilities, not exact quotas, even within a batch of ten frames.
- Use one `random.Random(42)` generator for the dataset. For the CAM004 pilot, draw in chronological order from 08:00:00 through 16:59:59 on 2026-10-20. Determine assignments before breaking the import into CVAT tasks. Do not restart the seed at each batch, task, or retry. For a new multi-recording dataset, record a stable source order as well.

  ```python
  rng = random.Random(42)
  spec = SplitSpec.parse("3:1:1")
  subset_by_frame = [spec.choose(rng) for _ in sampled_timestamps]
  ```

- Time ranges **overlap across subsets**: neighboring seconds and different frames of the same visit can land in different subsets. Do not substitute contiguous time blocks or whole-visit assignments for this split. It measures performance on held-out frames from the shift; a separate evaluation is needed to measure performance on unseen truck visits.
- CVAT assigns a subset to a *task*. Group the already-assigned images into tasks by subset, keep camera/date/time in each filename, and preserve the subset on export. Check that the subsets have no frame IDs in common and together cover all sampled timestamps.
- For **video clip** datasets, the existing slicer draws once per **saved clip**, not once per frame inside it. See `slice_video_roi_clips()` and the `--split 3:1:1 --seed 42` example in `README.org`.
