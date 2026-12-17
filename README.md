<div align="center">

# 3D Dual Encoder

**Multi-scale Strategy Based 3D Dual-Encoder Brain Tumor Segmentation Network with Attention Mechanism**

Yazhou Zhu · Xiang Pan · Jing Zhu · Lihua Li<br>
IEEE International Conference on Bioinformatics and Biomedicine (BIBM) 2020 · pp. 952–957

[![CPU tests](https://github.com/YazhouZhu19/3D-Dual-Encoder/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/YazhouZhu19/3D-Dual-Encoder/actions/workflows/ci.yml)
[![Paper DOI](https://img.shields.io/badge/DOI-10.1109%2FBIBM49941.2020.9313089-186a97)](https://doi.org/10.1109/BIBM49941.2020.9313089)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)

[中文文档](docs/README.zh-CN.md) · [Quick start](#quick-start-on-cpu) · [Model](#model) · [BraTS data](#prepare-brats-2020) · [Training](#train-and-resume) · [Inference](#evaluate-and-predict) · [Experiments](#synthetic-experiments) · [Citation](#citation)

</div>

Segment **whole tumor (WT), tumor core (TC) and enhancing tumor (ET)** from
four MRI sequences with PyTorch. This repository includes the network,
NIfTI preprocessing, training, checkpoint selection, sliding-window inference,
evaluation and a reproducible CPU example.

<p align="center">
  <a href="docs/figures/figure-1.jpg"><img src="docs/figures/figure-1.jpg" alt="Two encoders extract features at different scales and feed an attention module and a shared decoder."></a>
</p>
<p align="center">
  <em><a href="https://doi.org/10.1109/BIBM49941.2020.9313089">Figure 1 · Multi-scale 3D dual-encoder architecture · Zhu et al., IEEE BIBM 2020, p. 953</a></em>
</p>

> [!IMPORTANT]
> The included scores come from **synthetic phantoms**. The original training
> weights and exact paper split are unavailable. Real BraTS performance and
> CUDA execution remain unverified. The learned attention rule is a
> [reconstruction from the released code](docs/architecture.md#reconstructed-attention).
> This repository is for research.

## Quick start on CPU

Use Python 3.10–3.12. The example generates its own data and trains from
scratch. No patient scans or downloaded checkpoints are required.

```bash
git clone https://github.com/YazhouZhu19/3D-Dual-Encoder.git
cd 3D-Dual-Encoder
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py --output runs/quickstart
```

On Windows PowerShell, activate the environment with
`.\.venv\Scripts\Activate.ps1`. For a GPU installation, select a compatible
[PyTorch build](https://pytorch.org/get-started/locally/) before installing
the remaining requirements. Run commands from the repository root.

The demo creates 20 four-channel 24³ NIfTI volumes and uses a fixed
[12/4/4 partition](docs/synthetic/split.json). It trains for 35 epochs,
reloads the best validation checkpoint, evaluates four held-out cases and
renders a [synthetic preview](docs/experiments.md#cpu-demo-preview).
For a quick installation check, run
`python demo.py --output runs/smoke --epochs 1`. Use a fresh output folder
for each run.

| Inspect first | What to expect |
| --- | --- |
| `runs/quickstart/preview.png` | Axial slice with prediction and label errors |
| `runs/quickstart/test/summary.json` | Selected epoch, test metrics and valid counts |
| `runs/quickstart/test/nifti/` | Four segmentations on their source grids |
| `runs/quickstart/model/history.csv` | Training loss and validation Dice by epoch |
| `runs/quickstart/model/best.pt` | Reusable weights and inference settings |

The reference run selected epoch **29** and obtained **0.8961 mean Dice**
on the synthetic test partition. This is the seed-7 run with learned attention
and Dice + BCE. Numerical results can vary across platforms.

<details>
<summary>Run each stage separately</summary>

```bash
python synthetic.py --output runs/toy --cases 20 --size 24 --seed 2026
python main.py --data-dir runs/toy/prepared --output runs/demo \
  --device cpu --base-channels 2 --batch-size 2 --epochs 35 \
  --lr 0.002 --augment --seed 7 --split-file docs/synthetic/split.json
python test.py --data-dir runs/toy/prepared --checkpoint runs/demo/best.pt \
  --subset test --output runs/demo/test --device cpu
python check_result.py --data-dir runs/toy/prepared --predictions runs/demo/test \
  --case-id toy_012 --output runs/demo/preview.png
```

</details>

## Model

Two independent encoders process the full-resolution volume and a half-scale
view. At each bottleneck voxel, the attention module assigns two weights
that sum to one. A four-stage decoder combines the weighted features with
skip connections from the finer encoder.

The original code fixed the batch and bottleneck sizes and applied softmax
to each single-channel score separately. Both weights were always one.
The repaired model aligns the scores before normalizing across scales and
supports variable batches and odd spatial dimensions. See the
[architecture, tensor sizes and equations](docs/architecture.md).

| `--variant` | Fusion | Trainable parameters at width 8 |
| --- | --- | ---: |
| `single` | One full-resolution encoder | 3,936,480 |
| `dual` | Two encoders with fixed unit weights | 5,394,720 |
| `dual_attention` (default) | Learned spatial weights | 5,983,976 |
| `legacy` | Unit weights with the original checkpoint layout | 5,394,720 |

```python
import torch
from model import seg_net

model = seg_net(base_channels=8, variant="dual_attention").eval()
with torch.inference_mode():
    logits = model(torch.randn(1, 4, 32, 32, 32))
    probabilities = logits.sigmoid()
assert probabilities.shape == (1, 3, 32, 32, 32)
```

This snippet checks shapes using random weights. The network accepts
`N,4,Z,Y,X` and emits `N,3,Z,Y,X` logits. WT, TC and ET overlap, so each
channel uses its own sigmoid.

### Segmentation comparison from the paper

<p align="center">
  <a href="docs/figures/figure-7.webp"><img src="docs/figures/figure-7.webp" alt="Three rows of MR slices with reference tumor masks and the predictions of five segmentation networks."></a>
</p>
<p align="center">
  <em><a href="https://doi.org/10.1109/BIBM49941.2020.9313089">Figure 7 · Segmentation comparison panels · Zhu et al., IEEE BIBM 2020, p. 957</a></em>
</p>

From left to right, the columns show the input MRI, ground truth, 3D-UNet,
3D-VNet, Attention-UNet, PRUNet and the proposed dual encoder. These panels
show the published results. The [CPU demo](#quick-start-on-cpu) uses synthetic data.

## Prepare BraTS 2020

Follow the organizers' [data request and citation instructions](https://www.med.upenn.edu/cbica/brats2020/registration.html).
Use aligned, skull-stripped scans with the [BraTS 2020 label convention](https://www.med.upenn.edu/cbica/brats2020/tasks.html).
The reader accepts `.nii` and `.nii.gz`. Each subject ID must be unique,
including when cases are nested in HGG and LGG directories.

```text
datasets/raw/
└── BraTS20_Training_001/
    ├── BraTS20_Training_001_flair.nii.gz
    ├── BraTS20_Training_001_t1.nii.gz
    ├── BraTS20_Training_001_t1ce.nii.gz
    ├── BraTS20_Training_001_t2.nii.gz
    └── BraTS20_Training_001_seg.nii.gz
```

```bash
python data.py --input datasets/raw --output datasets/train --keep-shape
```

The reader checks shape, spatial units and affine agreement. It clips
intensities at the 1st and 99th percentiles, standardizes nonzero voxels
per modality and sets background to −9. For optional N4 bias correction,
install `SimpleITK` and add `--n4`. Registration and resampling are outside
the preprocessing pipeline.

| Prepared file | Contents |
| --- | --- |
| `image/<id>.npy` | float32 `Z,Y,X,4` in FLAIR, T1, T1ce, T2 order |
| `mask/<id>.npy` | uint8 `Z,Y,X,3` with WT = {1,2,4}, TC = {1,4}, ET = {4} |
| `meta/<id>.json` | Source affine, spacing, shapes and crop details |
| `meta/<id>.npz` | Source labels saved only if a crop excludes foreground |

`--keep-shape` preserves the full field of view. The default is a 160³
center crop or pad. `--shape Z Y X` sets a custom size. Predictions outside
a crop are background. Any tumor there counts as missed on the source grid.

**Plan for 19 bytes per voxel** for the image and mask together.
At 155 × 240 × 240, allow about 162 MiB per prepared labeled case or
55.3 GiB for 350 cases, plus raw inputs and outputs. Training on smaller
patches reduces working memory while leaving the prepared files unchanged.

## Train and resume

The following example reserves about 15% each for validation and local
testing from the **labeled training pool**. The official BraTS validation
images have no public reference masks. Use the prediction workflow for those.

```bash
python main.py --data-dir datasets/train --output runs/brats \
  --patch-size 96 96 96 --batch-size 1 --epochs 100 --augment \
  --val-fraction 0.15 --test-fraction 0.15 --split-seed 42 --seed 7
```

| Option | Default | Use |
| --- | --- | --- |
| `--device` | `auto` | CUDA when available, otherwise CPU. Use `--amp` for CUDA mixed precision |
| `--epochs`, `--batch-size`, `--lr` | `100`, `1`, `0.0001` | Adam optimization with β₁ = 0.5 and β₂ = 0.999 |
| `--base-channels` | `8` | Initial encoder width. The CPU demo uses 2 |
| `--patch-size Z Y X` | Full volume | One patch per case per epoch, with a 50% chance to target foreground |
| `--augment` | Off | Independently flip spatial axes during training |
| `--split-seed`, `--seed` | `42`, `42` | Separate subject assignment from initialization, ordering and augmentation |
| `--val-fraction`, `--test-fraction` | `0.2`, `0.0` | Reserve disjoint subsets. Request test cases explicitly for final scoring |
| `--val-every N` | `1` | Validate at epoch 1 and every N epochs |
| `--loss` | `dice_bce` | Also supports `original`, `dice`, `bce`, `focal`, `iou`, `tversky` and `asym` |

The default loss adds soft Dice loss to binary cross entropy. `original`
sums IoU, Tversky and asymmetric similarity losses. To isolate the original
network behavior, combine `--variant legacy --loss original`.

Use `--split-file path/to/split.json` for a predetermined assignment. Provide
nonempty `train` and `val` lists of case IDs, with an optional `test` list.
See the [example schema](docs/synthetic/split.json). Keep all scans from each
subject together and reserve the test set until selection is complete.

Training writes `config.json`, `run.json`, `split.json` and `history.csv`.
`best.pt` retains the earliest epoch with the highest validation mean Dice.
`last.pt` also stores optimizer, scaler and training history. Keep the inputs
unchanged and specify the new **total** epoch count when resuming.

```bash
python main.py --data-dir datasets/train --output runs/brats --resume --epochs 150
```

## Evaluate and predict

### Labeled cases

```bash
python test.py --data-dir datasets/train --checkpoint runs/brats/best.pt \
  --subset test --output runs/brats/test
```

Evaluation defaults to the recorded `val` subset. Use `--subset all` on a
separate labeled directory. `--metrics-only` omits prediction volumes and
`--skip-hd95` skips surface-distance calculations.

### Unlabeled cases

Use the training modality order and preprocessing settings. Omit the
`_seg` file and use both flags shown below.

```bash
python data.py --input datasets/unlabeled --output datasets/infer --keep-shape --unlabeled
python test.py --data-dir datasets/infer --checkpoint runs/brats/best.pt \
  --predict-only --output runs/infer --tta
```

`--predict-only` skips mask loading and scores. `--tta` averages the original
view and three axis flips. Inference inherits the checkpoint patch size,
overlap and threshold. Overlapping windows contribute equally to probability
averages. The default threshold and overlap are both 0.5.

| File in the output directory | Contents |
| --- | --- |
| `nifti/<id>.nii.gz` | Source-grid label map with the input affine when metadata exists |
| `labels/<id>.npy` | Prepared-grid `Z,Y,X` labels for the preview tool |
| `probabilities/<id>.npy` | Independent WT, TC and ET probabilities with `--save-probabilities` |
| `cases.csv` | Per-case Dice, sensitivity, specificity and HD95 for labeled runs |
| `summary.json` | Case IDs, settings and aggregate metrics with valid counts |

The exporter resolves conflicting predictions in priority order ET → TC → WT
and writes labels 4, 1, 2 and background 0. Evaluation expands that same label
map to nested regions. Mean Dice weights each region and case equally.
[Metric definitions](docs/experiments.md#metrics) explain how empty masks
and undefined surface distances affect the reported counts.

### Inspect a slice

Run this after the CPU demo. Replace the directories and case ID for your
own volumes. Omit `--slice` to select the largest reference WT area,
falling back to predicted WT or the middle slice.

```bash
python check_result.py --data-dir runs/quickstart/data/prepared \
  --predictions runs/quickstart/test --case-id toy_012 --modality t1ce \
  --slice 10 --output runs/quickstart/t1ce.png
```

## Synthetic experiments

Five configurations were trained for 35 epochs with seeds 7, 19 and 42.
Each run used the same 12 training, four validation and four test cases.
The table shows the mean and population standard deviation across training
seeds. These results test the pipeline on generated data.

| Network | Objective | WT | TC | ET | Mean Dice ± SD |
| --- | --- | ---: | ---: | ---: | ---: |
| Single encoder | Dice + BCE | 0.8073 | 0.9562 | 0.5930 | 0.7855 ± 0.1230 |
| Dual encoder | Dice + BCE | 0.8341 | 0.9611 | 0.6071 | 0.8008 ± 0.1152 |
| Learned attention | Dice + BCE | 0.8394 | 0.9495 | 0.7135 | 0.8342 ± 0.1097 |
| Learned attention | Original sum | 0.9618 | 0.9665 | 0.9079 | 0.9454 ± 0.0118 |
| Legacy unit weights | Original sum | 0.9607 | 0.9619 | 0.9163 | 0.9463 ± 0.0086 |

With the original loss, the difference between learned and fixed weights was
under 0.001. The synthetic task provides no basis for claiming a benefit on
real scans. See the [full protocol](docs/experiments.md),
[15 training runs](docs/synthetic/results.csv), [60 case scores](docs/synthetic/cases.csv)
and [aggregates](docs/synthetic/aggregate.json).

Run the comparison using the data generated by `demo.py`.

```bash
python experiments.py --data-dir runs/quickstart/data/prepared --output runs/ablation \
  --epochs 35 --base-channels 2 --batch-size 2 --lr 0.002 --augment \
  --device cpu --seeds 7 19 42 --split-file docs/synthetic/split.json
```

Limit comparisons with `--arms dual attention`. Append `--resume` with the
same arguments to reuse completed reports and continue unfinished runs.
The suite writes `split.json`, `settings.json`, `results.csv`, `cases.csv`
and `aggregate.json` alongside each configuration's training directory.

## Existing NumPy data and checkpoints

Per-case arrays in matching `image/` and `mask/` directories already work.
For old stacks, verify the image and mask rows correspond **before** conversion.
The original script listed the two folders independently. Row alignment
cannot be inferred from the arrays alone.

```bash
python create_finalData.py unpack --images finalImage350.npy --masks finalMask350.npy \
  --output datasets/legacy
python create_finalData.py pack --data-dir datasets/legacy --output datasets/stacks
```

Packing streams sorted pairs into `finalImage.npy`, `finalMask.npy` and `ids.txt`.
When unpacking those files, add `--ids datasets/stacks/ids.txt` to recover
case IDs and associated metadata. Without metadata, evaluation uses the
provided grid and assumes 1 mm spacing. Volume export is then limited to NumPy.

The original training script used `torch.save` to write plain state dictionaries
with a `.npz` suffix. `test.py` loads these as width-8 `legacy` models.
Supply `--subset all` or `--predict-only` because they lack split information.
Only load trusted checkpoints.

## Repository guide

| Task | Entry points |
| --- | --- |
| Generate and run the CPU example | [demo.py](demo.py) · [synthetic.py](synthetic.py) |
| Read, pair and convert cases | [data.py](data.py) · [dataset.py](dataset.py) · [create_finalData.py](create_finalData.py) |
| Define and train the network | [model.py](model.py) · [loss.py](loss.py) · [main.py](main.py) |
| Run and score predictions | [test.py](test.py) · [evaluation.py](evaluation.py) · [inference.py](inference.py) · [metrics.py](metrics.py) |
| Compare configurations and visualize errors | [experiments.py](experiments.py) · [check_result.py](check_result.py) |
| Inspect regression coverage | [Tests](tests/) · [CPU workflow](.github/workflows/ci.yml) |

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `grid mismatch` | Verify registration, dimensions, spatial units and affines for all files in the case |
| `Image/mask ID mismatch` | Match filenames by exact ID. For unlabeled prediction use `--predict-only` |
| Missing test split | Check `split.json`. Select `val` for validation or reserve test cases before training |
| Batch stacking fails | Use `--batch-size 1` or a fixed `--patch-size` for differently sized images |
| GPU memory exhausted | Reduce patch size or batch size. CUDA training also supports `--amp` |
| Output directory already populated | Pick a new location. For interrupted training use `--resume` in the existing run |
| Missing NIfTI files | Check `summary.json` for IDs without spatial metadata and use the original NIfTI inputs to recover geometry |

## Development

```bash
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```

CI exercises CPU training, prediction, preview generation and the README demo
on Python 3.10 and 3.12. Tests cover attention gradients, old checkpoint layout,
native-grid restoration, partition integrity, resuming and the published tables.

## Citation

Please cite the paper when using this implementation. For experiments with
BraTS data, follow the [dataset citation instructions](https://www.med.upenn.edu/cbica/brats2020/registration.html).

```bibtex
@inproceedings{zhu2020multiscale,
  title     = {Multi-scale Strategy Based {3D} Dual-Encoder Brain Tumor Segmentation Network with Attention Mechanism},
  author    = {Zhu, Yazhou and Pan, Xiang and Zhu, Jing and Li, Lihua},
  booktitle = {2020 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)},
  year      = {2020},
  pages     = {952--957},
  doi       = {10.1109/BIBM49941.2020.9313089}
}
```
