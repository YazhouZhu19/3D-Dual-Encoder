# Experiments

[Overview](../README.md) · [Architecture and attention](architecture.md) ·
[Partition](synthetic/split.json) · [Per seed](synthetic/results.csv) ·
[Per case](synthetic/cases.csv) · [Aggregates](synthetic/aggregate.json)

## What was run

All 15 runs below used **synthetic data**. The aim is to check whether each
architecture trains, whether attention receives gradients, and whether the
same output labels reach evaluation and export. These results do not estimate
BraTS performance or establish an advantage for attention.

| Arm | Network | Objective | WT Dice | TC Dice | ET Dice | Mean Dice ± SD |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `single` | One encoder | Dice + BCE | 0.8073 | 0.9562 | 0.5930 | 0.7855 ± 0.1230 |
| `dual` | Two encoders, unit gates | Dice + BCE | 0.8341 | 0.9611 | 0.6071 | 0.8008 ± 0.1152 |
| `attention` | Learned scale weights | Dice + BCE | 0.8394 | 0.9495 | 0.7135 | 0.8342 ± 0.1097 |
| `attention_original` | Learned scale weights | Original sum | 0.9618 | 0.9665 | 0.9079 | 0.9454 ± 0.0118 |
| `legacy_original` | Original unit gates | Original sum | 0.9607 | 0.9619 | 0.9163 | 0.9463 ± 0.0086 |

Each entry averages the same four held-out cases for each of three training
seeds. SD is the population standard deviation across seed means. Repeated
seeds share a split and cannot quantify uncertainty across subjects.

The learned and unit gates differed by less than 0.001 in mean Dice with
the original sum. With Dice + BCE, the attention model ranged from 0.6800
to 0.9264 across seeds. The small enhancing core accounted for much of that
variation. Keep both loss and seed fixed when comparing architectures.

## Reproduce the table

Run from the repository root after [installation](../README.md#quick-start-on-cpu).
Skip the first line if the quick start has already generated `runs/toy`.

```bash
python synthetic.py --output runs/toy --cases 20 --size 24 --seed 2026
python experiments.py --data-dir runs/toy/prepared --output runs/ablation \
  --epochs 35 --base-channels 2 --batch-size 2 --lr 0.002 --augment \
  --device cpu --seeds 7 19 42 --split-seed 42
python check_result.py --data-dir runs/toy/prepared \
  --predictions runs/ablation/attention/seed-7/test --case-id toy_012 \
  --output runs/ablation/preview.png
```

- The generator creates four noisy contrasts with different intensities in
  three nested ellipsoids. It writes 24³ NIfTI files with 1 mm spacing and
  a reflected first axis, then calls `data.preprocess`. Shapes and contrast
  rules are deliberately simple.
- All runs use 12 training, four validation and four test cases. To reuse
  exactly the saved assignment, pass `--split-file docs/synthetic/split.json`.
- Each epoch uses all training cases once, in shuffled order, with random
  spatial flips. The optimizer is Adam with β₁ = 0.5 and β₂ = 0.999. There
  are 210 updates per run. No patches, test-time augmentation, learning-rate
  scheduling or mixed precision were used.
- The default `dice_bce` adds soft Dice loss and binary cross entropy.
  `original` sums one minus IoU, one minus Tversky (FP 0.3, FN 0.7) and
  one minus the asymmetric similarity score (β = 1.5). Each overlap uses
  smoothing 1, averages over cases and channels, and takes one sigmoid.
- On every epoch, evaluate the validation cases and retain the earliest
  maximum mean Dice. Evaluate the chosen checkpoint on the test cases.
  The training seed determines initialization, shuffling and augmentation.
  Parameter shapes differ between variants, so a shared seed does not imply
  identical initial tensors across architectures.
- The recorded CPU environment was macOS arm64, Python 3.9.19, PyTorch 2.4.0,
  NumPy 1.26.4, SciPy 1.13.1, NiBabel 5.3.3 and Pillow 10.4.0.
  Different kernels and platforms can produce different optimization paths.

Each `<arm>/seed-<seed>/` directory contains checkpoints, settings, training
history and a `test/` report. The checked-in `cases.csv` combines the 15
per-run test tables with arm and seed columns. All 15 selected checkpoints
were reloaded and rescored. All 60 case rows matched, and the NIfTI exports
matched the saved predictions and input affines. The README run independently
reproduced the seed-7 attention history and PNG on the same machine.

## Run on labeled BraTS 2020 data

Prepare data with `--keep-shape` using the [data guide](../README.md#prepare-brats-2020).
The following is a proposed experiment protocol on the local labeled pool.
It has not been executed here. The released repository does not supply the
paper's exact case list, trained weights or an independently verified training recipe.

```bash
python experiments.py --data-dir datasets/train --output runs/brats-suite \
  --patch-size 96 96 96 --overlap 0.5 --base-channels 8 \
  --epochs 100 --batch-size 1 --lr 0.0001 --augment --device cuda --amp \
  --split-seed 42 --val-fraction 0.15 --test-fraction 0.15 \
  --seeds 7 19 42 --metrics-only
```

Use `--arms dual attention` for the two-scale ablation, or
`--arms attention attention_original` to isolate the loss choice.
`--metrics-only` avoids storing test volumes for every run. `--skip-hd95`
disables surface-distance computation when only overlap metrics are needed.
To continue an interrupted suite after a saved epoch, use the same arguments
and append `--resume`. The runner checks settings and partitions and reuses
completed test reports. Keep the input data unchanged when resuming.

Use a predetermined subject partition for formal comparisons. Place repeated
scans from one subject in the same partition. Keep the test set untouched
until model selection is complete. The local test partition is separate from
the [BraTS challenge evaluation](https://www.med.upenn.edu/cbica/brats2020/tasks.html).

## Metrics

1. Apply sigmoid and average probabilities over windows and optional flips.
   Threshold each channel at 0.5 by default. Resolve conflicts by giving
   ET priority over TC and TC priority over WT. Expand the resulting single
   label map back to nested regions for scoring.
2. Restore NIfTI cases to their source grid. Exclude padding. Outside a
   center crop, assign background and score against the original labels.
   Legacy cases without metadata use the saved grid with unit spacing.
3. Score WT, TC and ET independently for each case. Report arithmetic
   means across cases. Mean Dice weights all three regions equally.
   `summary.json` includes the count of defined observations for every metric.

| Metric | Definition | Empty-region convention |
| --- | --- | --- |
| Dice | 2TP / (2TP + FP + FN) | 1 when both empty, 0 when one is empty |
| Sensitivity | TP / (TP + FN) | Undefined when reference foreground is empty |
| Specificity | TN / (TN + FP) | Undefined when reference background is empty |
| HD95 | 95th percentile of pooled bidirectional nearest-surface distances in mm, using 6-connected boundaries | 0 when both empty, undefined when exactly one is empty |

Undefined values are blank in CSV, `null` when no mean is available in JSON,
and excluded from that metric's average. Inspect valid counts and Dice
alongside HD95. These conventions can differ from challenge server scoring.
