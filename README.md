<div align="center">

# 3D Dual Encoder

**Multi-scale Strategy Based 3D Dual-Encoder Brain Tumor Segmentation Network with Attention Mechanism**

Yazhou Zhu · Xiang Pan · Jing Zhu · Lihua Li<br>
IEEE BIBM 2020 · [Paper](https://doi.org/10.1109/BIBM49941.2020.9313089) · [Architecture](docs/architecture.md) · [Experiments](docs/experiments.md) · [中文指南](docs/README.zh-CN.md)

</div>

This PyTorch implementation predicts three overlapping regions from four MRI
modalities. Two encoders process the original volume and a downsampled view.
A learned attention map weights the aligned features at each voxel, and a 3D
decoder uses high-resolution skip connections to recover the segmentation.

> **Restoration status**
>
> The released attention applied softmax to one channel at a time, making both
> weights constant. The default model reconstructs a two-scale softmax.
> `legacy` preserves the original behavior for existing checkpoints.
> The included runs use **synthetic volumes**. The paper's trained weights,
> exact split and BraTS scores have not been recovered or independently reproduced.
> This is research software.

![Synthetic FLAIR slice, target, prediction and errors from the restored model](docs/toy-preview.png)

*Generated example from the held-out synthetic case `toy_012`, attention model,
seed 7. The blue pixels mark missed foreground and purple marks subtype errors.
The phantom contains no patient data.*

## Quick start on CPU

Use Python 3.10–3.12 in a clean environment. The recorded synthetic runs used
Python 3.9.19 and PyTorch 2.4.0 on Apple Silicon. For GPU training, install a
CUDA-compatible [PyTorch build](https://pytorch.org/get-started/locally/) first.

```bash
git clone https://github.com/YazhouZhu19/3D-Dual-Encoder.git
cd 3D-Dual-Encoder
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the following commands from the repository root. Use new or empty output
directories for each new run. The generator writes NIfTI files and invokes
the same preprocessing code used for BraTS.

```bash
python synthetic.py --output runs/toy --cases 20 --size 24 --seed 2026
python main.py --data-dir runs/toy/prepared --output runs/demo \
  --device cpu --base-channels 2 --batch-size 2 --epochs 35 \
  --lr 0.002 --augment --seed 7 --test-fraction 0.2
python test.py --data-dir runs/toy/prepared --checkpoint runs/demo/best.pt \
  --subset test --output runs/demo/test --device cpu
python check_result.py --data-dir runs/toy/prepared --predictions runs/demo/test \
  --case-id toy_012 --output runs/demo/preview.png
```

For a faster installation check, reduce `--epochs` to 1. Use
`--modality t1ce --slice 10` to inspect a specific slice. By default the
preview selects the slice with the largest reference WT area, then falls
back to the prediction or center slice.

## Prepare BraTS 2020

Follow the organizers' [data request and citation instructions](https://www.med.upenn.edu/cbica/brats2020/registration.html).
Use [BraTS 2020 labels](https://www.med.upenn.edu/cbica/brats2020/tasks.html)
and aligned, skull-stripped input volumes. The reader accepts `.nii` and
`.nii.gz`, including cases nested in grade directories.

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

| Prepared file | Layout and meaning |
| --- | --- |
| `image/<id>.npy` | float32 `Z,Y,X,4` in FLAIR, T1, T1ce, T2 order |
| `mask/<id>.npy` | uint8 `Z,Y,X,3` with WT = {1,2,4}, TC = {1,4}, ET = {4} |
| `meta/<id>.json` | Source affine, spacing, original and prepared shape, crop information |
| `meta/<id>.npz` | Original labels for native-grid evaluation when cropping removes tumor |

Preprocessing checks matching grids and IDs. It clips each modality at the
1st and 99th percentiles, standardizes nonzero voxels, and assigns background
−9. Install `SimpleITK` and add `--n4` for optional bias correction.
No registration or resampling is performed.

Use `--keep-shape` to retain the entire field of view. Omitting it selects
the original 160³ center crop/pad geometry. `--shape Z Y X` sets a custom
size. Cropping can remove tumor. Excluded voxels are predicted as background
and count toward the native-grid metrics.

## Train and evaluate

This example reserves two disjoint subsets of the **labeled training data**.
The official validation images lack public ground truth. Here `val` is for
checkpoint selection and `test` is for local held-out evaluation.

```bash
python main.py --data-dir datasets/train --output runs/brats \
  --patch-size 96 96 96 --batch-size 1 --epochs 100 --augment \
  --val-fraction 0.15 --test-fraction 0.15 --split-seed 42 --seed 7
python test.py --data-dir datasets/train --checkpoint runs/brats/best.pt \
  --subset test --output runs/brats/test
```

- `--device auto` uses CUDA when available and CPU otherwise. `--amp` enables
  CUDA mixed precision for training. Reduce patch size for lower memory use.
- `--patch-size` samples one crop per case per epoch. Half the draws attempt
  to include a foreground voxel. Evaluation averages overlapping window
  probabilities with `--overlap 0.5`. Without patches, use equal shapes or
  batch size 1. `--augment` enables random flips along each spatial axis.
- `--variant` accepts `single`, `dual`, `dual_attention` (default) and `legacy`.
  `--loss` accepts `dice_bce` (default), `original`, `dice`, `bce`, `focal`,
  `iou`, `tversky` and `asym`. The original objective sums IoU, Tversky and
  asymmetric similarity losses. The training defaults are maintained choices.
- Set `--split-file path/to/split.json` for a fixed assignment.
  [Example partition](docs/synthetic/split.json). IDs must be distinct, with
  nonempty `train` and `val` lists. The independent `test` list is optional
  for training and required for the ablation suite.
- Each run records `config.json`, `run.json`, `split.json`, `history.csv`,
  `best.pt` and `last.pt`. Model selection maximizes validation mean Dice,
  retaining the first best epoch. `--val-every N` validates at epoch 1 and
  every N epochs. The default interval is 1.

Resume at the next epoch, restoring model, optimizer, scaler, partition and
training settings. `--epochs` specifies the new total.

```bash
python main.py --data-dir datasets/train --output runs/brats --resume --epochs 150
```

### Predict without masks

```bash
python data.py --input datasets/unlabeled --output datasets/infer --keep-shape --unlabeled
python test.py --data-dir datasets/infer --checkpoint runs/brats/best.pt \
  --predict-only --output runs/infer --tta
```

| Output | Content |
| --- | --- |
| `nifti/<id>.nii.gz` | Single label map in the source grid and affine when metadata exists |
| `labels/<id>.npy` | Prepared-grid `Z,Y,X` label map for `check_result.py` |
| `probabilities/<id>.npy` | Independent WT, TC and ET scores when `--save-probabilities` is set |
| `cases.csv` | Per-case Dice, sensitivity, specificity and HD95 for labeled runs |
| `summary.json` | IDs, inference settings and aggregate metrics with valid counts |

Default evaluation uses the recorded `val` subset. Use `--subset all` for an
external labeled directory. `--predict-only` skips masks and defaults to all
images. `--tta` averages the original view and three independent flips.
`--metrics-only` skips volume exports. See [evaluation details](docs/experiments.md#metrics)
for thresholding, empty regions and HD95 conventions.

## Existing NumPy data and checkpoints

Paired per-case files in `image/` and `mask/` already work. For old stacked
arrays, verify that image and mask rows correspond **before** conversion.
The old script listed the two folders independently, so alignment cannot be
inferred from the stacks alone.

```bash
python create_finalData.py unpack --images finalImage350.npy --masks finalMask350.npy \
  --output datasets/legacy
python create_finalData.py pack --data-dir datasets/legacy --output datasets/stacks
```

Packing streams sorted pairs into `finalImage.npy`, `finalMask.npy` and `ids.txt`.
Use `--ids datasets/stacks/ids.txt` when unpacking to restore IDs and metadata
saved alongside that file. Without metadata, metrics use the provided grid and
assume 1 mm spacing. Only NumPy volumes can be exported in that case.

The original `main.py` saved plain PyTorch state dictionaries with a `.npz`
suffix. `test.py` loads those as width-8 `legacy` models. Supply `--subset all`
or `--predict-only` since they contain no split. Only load trusted checkpoints.

## Experiments and tests

[Run the five ablations](docs/experiments.md) with identical splits and
training budgets. [Per-seed results](docs/synthetic/results.csv) and
[aggregate metrics](docs/synthetic/aggregate.json) are included.

```bash
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```

## Citation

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
