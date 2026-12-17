# 3D Dual Encoder · 多尺度双编码器脑肿瘤分割

[English](../README.md) · [论文](https://doi.org/10.1109/BIBM49941.2020.9313089) · [网络结构图](architecture.md) · [实验报告](experiments.md) · [逐次结果](synthetic/results.csv)

本项目用 PyTorch 实现 IEEE BIBM 2020 论文 *Multi-scale Strategy Based 3D Dual-Encoder Brain Tumor Segmentation Network with Attention Mechanism* 中的多尺度分割网络。输入为 FLAIR、T1、T1ce 和 T2 四种 MRI 序列，输出为全肿瘤（WT）、肿瘤核心（TC）和增强肿瘤（ET）三个嵌套区域。

**第一次使用**可直接运行 [CPU 示例](#cpu-示例)，无需下载患者数据或预训练权重。已有 BraTS 2020 数据可从[数据准备](#数据准备)开始，已有旧版文件可查看[旧数据与权重迁移](#旧数据与权重迁移)。

<p align="center">
  <a href="figures/figure-1.jpg"><img src="figures/figure-1.jpg" alt="两个编码器提取不同尺度的特征，经过注意力模块融合后送入解码器。"></a>
</p>
<p align="center">
  <em><a href="https://doi.org/10.1109/BIBM49941.2020.9313089">论文图 1 · 多尺度三维双编码器网络结构 · Zhu 等，IEEE BIBM 2020，第 953 页</a></em>
</p>

> **验证范围**
>
> 本仓库提供合成数据上的训练、评估和消融实验。真实 BraTS 数据训练和 CUDA 运行尚未验证。论文原始权重与精确病例划分未随公开代码提供。默认注意力机制根据公开层结构重建，无法确认与论文训练版本完全一致。合成实验的指标仅用于检查研究流程。

## 安装

建议在独立环境中使用 Python 3.10–3.12。以下命令适用于 macOS 和 Linux。Windows PowerShell 可用 `.venv\Scripts\Activate.ps1` 激活环境，多行命令可合并成一行执行。

```bash
git clone https://github.com/YazhouZhu19/3D-Dual-Encoder.git
cd 3D-Dual-Encoder
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

后续命令均在仓库根目录执行。使用 NVIDIA GPU 时，先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装匹配的 CUDA 版本，再安装其余依赖。

## CPU 示例

```bash
python demo.py --output runs/quickstart
```

示例生成 20 例 24³ 的四通道合成 NIfTI 数据，使用 12 例训练、4 例验证和 4 例测试。默认训练 35 轮。只检查环境时，可用 `python demo.py --output runs/smoke --epochs 1`。新实验请使用新目录或空目录。

| 运行后查看 | 内容 |
| --- | --- |
| `runs/quickstart/data/prepared/` | 预处理后的合成数据，可用于单独测试推理和可视化 |
| `runs/quickstart/preview.png` | [合成病例的标注、预测与误差对照图](experiments.md#cpu-demo-preview) |
| `runs/quickstart/model/best.pt` | 按验证集平均 Dice 选出的模型 |
| `runs/quickstart/test/summary.json` | 测试集指标、有效病例数与推理参数 |

<details>
<summary>分步执行同一实验，便于调整训练和可视化参数</summary>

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

参考环境是 macOS arm64、Python 3.9.19 和 PyTorch 2.4.0。以上配置在第 29 轮取得最佳验证集分数，测试集平均 Dice 为 0.8961。平台和依赖版本可能影响结果。

</details>

## 网络与代码结构

两个独立编码器分别处理原图和降采样一半的图像。注意力模块在同一空间网格上为每个体素计算两种尺度的权重。加权融合后的特征经四级解码器恢复分辨率，跳跃连接来自高分辨率编码器。详见[特征尺寸和注意力公式](architecture.md)。

原始实现固定了批量大小和特征图尺寸，并对每个单通道单独应用 softmax，使两个权重均恒为 1。修复版支持可变批量和奇数尺寸，默认沿两个尺度联合归一化。模型输入形状为 `N,4,Z,Y,X`，输出为 `N,3,Z,Y,X` 的 logits，各区域独立使用 sigmoid。

| 训练参数 `--variant` | 网络 | 基础通道数为 8 时的可训练参数量 |
| --- | --- | ---: |
| `single` | 单编码器基线 | 3,936,480 |
| `dual` | 双编码器，直接融合 | 5,394,720 |
| `dual_attention` | 双编码器，学习尺度权重，默认 | 5,983,976 |
| `legacy` | 保留旧权重结构，冻结无效注意力层 | 5,394,720 |

| 用途 | 入口 |
| --- | --- |
| 示例与合成数据 | [demo.py](../demo.py)、[synthetic.py](../synthetic.py) |
| 预处理、数据划分、旧格式转换 | [data.py](../data.py)、[dataset.py](../dataset.py)、[create_finalData.py](../create_finalData.py) |
| 网络、损失与训练 | [model.py](../model.py)、[loss.py](../loss.py)、[main.py](../main.py) |
| 推理与指标 | [test.py](../test.py)、[evaluation.py](../evaluation.py)、[inference.py](../inference.py)、[metrics.py](../metrics.py) |
| 可视化与消融 | [check_result.py](../check_result.py)、[experiments.py](../experiments.py) |

### 论文中的分割结果对比

<p align="center">
  <a href="figures/figure-7.webp"><img src="figures/figure-7.webp" alt="三行 MRI 切片及其参考标注和五种网络的分割结果。"></a>
</p>
<p align="center">
  <em><a href="https://doi.org/10.1109/BIBM49941.2020.9313089">论文图 7 · 分割结果对比面板 · Zhu 等，IEEE BIBM 2020，第 957 页</a></em>
</p>

从左到右依次为输入 MRI、参考标注、3D-UNet、3D-VNet、Attention-UNet、PRUNet 和论文提出的双编码器网络。图中展示的是论文发表时的结果。本仓库的 [CPU 示例](#cpu-示例)使用合成数据。

## 数据准备

按 [BraTS 2020 官方说明](https://www.med.upenn.edu/cbica/brats2020/registration.html) 获取数据并引用相应文献。请使用已配准、已去颅骨的影像。支持 `.nii` 和 `.nii.gz`，病例目录也可以放在 HGG、LGG 等子目录内。同一模态仅保留一个文件，病例 ID 在整个输入目录中应唯一。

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

脚本检查各模态与标注的形状、空间单位和仿射矩阵，不做配准或重采样。每个模态按第 1 和第 99 百分位截断强度，对非零体素做标准化，背景设为 −9。需要 N4 偏置场校正时，先执行 `python -m pip install SimpleITK`，再给预处理命令添加 `--n4`。

| 预处理输出 | 数据格式 |
| --- | --- |
| `image/<ID>.npy` | `float32`，形状为 `Z,Y,X,4`，依次为 FLAIR、T1、T1ce、T2 |
| `mask/<ID>.npy` | `uint8`，形状为 `Z,Y,X,3`，依次为 WT、TC、ET |
| `meta/<ID>.json` | 原始与处理后的尺寸、仿射矩阵、体素间距及裁剪信息 |
| `meta/<ID>.npz` | 仅在中心裁剪丢失前景时保存原始标签，供原图空间评估 |

[BraTS 2020 标签](https://www.med.upenn.edu/cbica/brats2020/tasks.html)中，0 为背景，1 为坏死或非增强肿瘤核心，2 为水肿，4 为增强肿瘤。WT 包含 1、2、4，TC 包含 1、4，ET 仅包含 4。不同年份的数据需先核对标签编码。

`--keep-shape` 保留完整视野。省略时，按原仓库的 160³ 尺寸中心裁剪或补齐，也可用 `--shape Z Y X` 自定义尺寸。评估时排除补齐的区域，原图上被裁掉的区域按预测背景计分。若其中有肿瘤，就会计为漏检。

保留全尺寸时，图像加标注每个体素占 19 字节。以 155 × 240 × 240 为例，单例约占 162 MiB，350 例约占 55.3 GiB，另需预留原始数据和预测结果的存储空间。减小训练裁块只会降低运行内存需求。

## 训练与断点续训

下面从带标注的病例中各留出约 15% 用于本地验证和测试。验证集用于选择模型，测试集仅用于最终评估。官方无标注验证集可直接用于[无标签推理](#无标签推理)。

```bash
python main.py --data-dir datasets/train --output runs/brats \
  --patch-size 96 96 96 --batch-size 1 --epochs 100 --augment \
  --val-fraction 0.15 --test-fraction 0.15 --seed 7 --split-seed 42
```

- `--split-seed` 控制病例划分，`--seed` 控制模型初始化、病例顺序和增强。可用 `--split-file` 指定[固定划分](synthetic/split.json)。各组 ID 不能重复，同一受试者的多次扫描应放在同一组。
- `--patch-size` 同时设置训练裁块和推理滑窗大小。每轮每例采一个块，有 50% 的概率尝试覆盖一个随机前景体素。`--augment` 启用随机空间翻转。
- `--device auto` 优先使用 CUDA，检测不到 CUDA 时使用 CPU。`--amp` 仅用于 CUDA 混合精度训练。
- 默认使用 Adam，学习率 `--lr 0.0001`。默认损失 `dice_bce` 将软 Dice 损失与二元交叉熵相加。`original` 将 IoU、Tversky 和非对称相似性三项损失相加。还可选 `dice`、`bce`、`focal`、`iou`、`tversky` 和 `asym`。
- `--val-every N` 在第 1 轮以及每逢 N 的倍数轮验证，默认每轮验证。平均 Dice 并列最高时保留较早的模型。

训练目录中的 `config.json`、`run.json` 和 `split.json` 分别记录训练配置、运行环境和病例分组。`history.csv` 记录逐轮损失和验证 Dice。`best.pt` 用于评估，`last.pt` 还包含优化器、混合精度缩放状态和历史记录。保留整个训练目录和原始数据，在已完成 100 轮的基础上继续训练到 150 轮可执行下列命令。

```bash
python main.py --data-dir datasets/train --output runs/brats --resume --epochs 150
```

## 评估与可视化

```bash
python test.py --data-dir datasets/train --checkpoint runs/brats/best.pt \
  --subset test --output runs/brats/test
```

带标注评估默认读取检查点中的 `val` 划分。独立的带标注外部目录可用 `--subset all`。滑窗重叠率默认为 0.5，重叠区域取概率均值。区域概率达到阈值（默认 0.5）即判为前景。输出标签按 ET、TC、WT 的优先级处理冲突，再展开为嵌套区域评分。

| 评估目录中的文件 | 含义 |
| --- | --- |
| `cases.csv` | 每例各区域的 Dice、灵敏度、特异度和 HD95 |
| `summary.json` | 病例 ID、推理设置、指标均值、标准差和有效病例数 |
| `nifti/<ID>.nii.gz` | 还原到输入影像尺寸和仿射矩阵的单通道标签图，需要空间元数据 |
| `labels/<ID>.npy` | 预处理空间中的标签图，供可视化使用 |
| `probabilities/<ID>.npy` | 添加 `--save-probabilities` 后保存各区域独立概率 |

每例平均 Dice 对 WT、TC、ET 等权，再按病例取平均。预测与参考均为空时 Dice 计 1、HD95 计 0。只有一方为空时 Dice 计 0，HD95 无定义。未定义项不参与该指标的平均。比较结果时应同时查看有效例数和 [HD95 计算规则](experiments.md#metrics)。

运行 CPU 示例后，可用以下命令查看另一模态和指定切片。查看真实病例时，请替换目录，并将 `--case-id` 设为 `labels/` 中对应文件的名称，去掉 `.npy` 后缀。

```bash
python check_result.py --data-dir runs/quickstart/data/prepared --predictions runs/quickstart/test \
  --case-id toy_012 --modality t1ce --slice 10 --output runs/quickstart/t1ce.png
```

`--slice` 从 0 开始编号。省略时，优先选择参考 WT 面积最大的切片，其次选择预测 WT 面积最大的切片，二者均为空时取中间切片。

## 无标签推理

将四种模态按相同命名规则放入 `datasets/unlabeled/<ID>/`，预处理方式与训练保持一致。

```bash
python data.py --input datasets/unlabeled --output datasets/infer --keep-shape --unlabeled
python test.py --data-dir datasets/infer --checkpoint runs/brats/best.pt \
  --predict-only --output runs/infer --tta
```

`--predict-only` 默认处理全部影像，跳过标注和评分。`--tta` 将原始视图和沿三个轴分别翻转的视图还原到同一方向后平均概率。仅有预测的病例也可用 `check_result.py` 生成输入与预测对照图。

## 消融实验

以下命令复现五组配置、每组三个训练种子的对照实验。若已在分步示例中生成 `runs/toy`，跳过第一行。

```bash
python synthetic.py --output runs/toy --cases 20 --size 24 --seed 2026
python experiments.py --data-dir runs/toy/prepared --output runs/ablation \
  --epochs 35 --base-channels 2 --batch-size 2 --lr 0.002 --augment \
  --device cpu --seeds 7 19 42 --split-seed 42
```

在**合成测试集**上，所有配置共用[同一划分](synthetic/split.json)。每个种子先对 4 个测试病例求均值，再对三个种子求均值与总体标准差。

| 实验组 `--arms` | 网络与损失 | WT | TC | ET | 平均 Dice ± 标准差 |
| --- | --- | ---: | ---: | ---: | ---: |
| `single` | 单编码器，Dice + BCE | 0.8073 | 0.9562 | 0.5930 | 0.7855 ± 0.1230 |
| `dual` | 双编码器，Dice + BCE | 0.8341 | 0.9611 | 0.6071 | 0.8008 ± 0.1152 |
| `attention` | 学习尺度权重，Dice + BCE | 0.8394 | 0.9495 | 0.7135 | 0.8342 ± 0.1097 |
| `attention_original` | 学习尺度权重，原始损失 | 0.9618 | 0.9665 | 0.9079 | 0.9454 ± 0.0118 |
| `legacy_original` | 保留固定权重，原始损失 | 0.9607 | 0.9619 | 0.9163 | 0.9463 ± 0.0086 |

使用原始损失时，最后两组的平均 Dice 相差不到 0.001。这些合成数据不能证明注意力机制在真实病例上的优势。仓库提供[逐次记录](synthetic/results.csv)、[逐例指标](synthetic/cases.csv)与[汇总结果](synthetic/aggregate.json)。

实验目录中的 `cases.csv` 会自动合并各组、各种子的逐病例评分。`results.csv` 记录每次训练选中的轮次与验证、测试结果，`aggregate.json` 按实验组汇总。若首轮训练在保存检查点前中断，且目录中仅有匹配的运行配置和划分信息，`--resume` 会从第一轮重新开始。

仅比较两种注意力设置时，可指定 `--arms attention_original legacy_original`。使用相同参数追加 `--resume` 可继续已保存进度的实验。`--metrics-only` 可省去预测体积的存储，`--skip-hd95` 可跳过表面距离计算。真实数据实验可参考[建议配置](experiments.md#run-on-labeled-brats-2020-data)。

## 旧数据与权重迁移

已按病例配对、符合上述格式的 `image/` 和 `mask/` 目录可以直接使用。对于旧版五维堆叠数组，请先核实图像和掩码行顺序一致。旧脚本独立遍历两个目录，单凭数组无法自动恢复病例对应关系。

```bash
python create_finalData.py unpack --images finalImage350.npy --masks finalMask350.npy \
  --output datasets/legacy
python create_finalData.py pack --data-dir datasets/legacy --output datasets/stacks
```

打包时按病例 ID 排序，并写出 `finalImage.npy`、`finalMask.npy` 和 `ids.txt`。解包新版堆叠文件时，加上 `--ids datasets/stacks/ids.txt` 可恢复原 ID 和一同保存的空间信息。无元数据时只导出 NumPy 体积，按已有网格和 1 mm 间距计算指标。

原始训练脚本保存的 `.npz` 模型实际是 PyTorch 参数字典。只加载来源可信的文件。将其路径传给 `test.py --checkpoint` 即可按宽度 8 的 `legacy` 网络加载。有标注时需指定 `--subset all`，无标注时使用 `--predict-only`。

## 常见问题

| 现象 | 排查方法 |
| --- | --- |
| 找不到 `demo.py` | 确认位于仓库根目录，并检出包含修复代码的版本 |
| `grid mismatch` | 核对同一病例各模态与掩码的尺寸、仿射矩阵、空间单位及配准结果 |
| `Image/mask ID mismatch` | 查看是否有多余或缺失的同名掩码。无标注推理要添加 `--predict-only` |
| 无法选择 `test` 子集 | `main.py` 默认不留测试集。已有模型可用 `--subset val`，下次训练可指定正数 `--test-fraction` 或提供划分文件 |
| 体积尺寸不一致，无法组成批次 | 使用 `--batch-size 1` 或指定统一的 `--patch-size` |
| 显存不足 | 先减小批量和裁块尺寸。CUDA 训练还可尝试 `--amp` |
| 结果目录已存在 | 新实验指定空目录。需要继续训练时，使用原输出目录并添加 `--resume` |

## 测试与引用

```bash
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
python -m unittest discover -s tests -v
```

引用本项目时请标明论文。使用真实数据时，还应遵循 [BraTS 数据引用说明](https://www.med.upenn.edu/cbica/brats2020/registration.html)。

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
