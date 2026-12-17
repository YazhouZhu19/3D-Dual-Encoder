# 3D Dual Encoder 使用指南

[英文主页](../README.md) · [网络结构](architecture.md) · [实验记录](experiments.md) · [论文](https://doi.org/10.1109/BIBM49941.2020.9313089)

本仓库修复了公开的双编码器分割代码。原注意力模块写死了批量和空间尺寸，并对单通道分别做 softmax，两个权重都恒为 1。现在默认在同一空间网格上对两个尺度联合归一化。`legacy` 模式保留旧行为，方便加载原有权重。

已完成的实验使用随机生成的三维椭球和四通道对比度。真实 BraTS 训练、论文原始数据划分和模型权重尚未验证。请勿把合成实验结果当作医学影像性能。

## 快速体验

在仓库根目录创建环境。下列命令适用于 macOS 和 Linux，Windows 可用 `.venv\Scripts\Activate.ps1` 激活环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python synthetic.py --output runs/toy --cases 20 --size 24 --seed 2026
python main.py --data-dir runs/toy/prepared --output runs/demo \
  --device cpu --base-channels 2 --batch-size 2 --epochs 35 \
  --lr 0.002 --augment --seed 7 --test-fraction 0.2
python test.py --data-dir runs/toy/prepared --checkpoint runs/demo/best.pt \
  --subset test --output runs/demo/test --device cpu
python check_result.py --data-dir runs/toy/prepared --predictions runs/demo/test \
  --case-id toy_012 --output runs/demo/preview.png
```

![合成样例的输入切片、标注、预测与误差](toy-preview.png)

`runs/demo/history.csv` 记录逐轮损失和验证集 Dice。`best.pt` 保存验证集平均 Dice 最高的模型，`last.pt` 用于续训。`test/cases.csv` 按病例报告各区域的 Dice、灵敏度、特异度和 HD95，`test/summary.json` 包含均值、标准差和有效病例数。新实验使用空目录，以免混入上次的结果。

## 使用真实数据

按 [BraTS 2020 官方说明](https://www.med.upenn.edu/cbica/brats2020/registration.html) 获取数据并引用相关文献。每个病例单独放在 `datasets/raw/<ID>/`，文件名依次为 `<ID>_flair.nii.gz`、`<ID>_t1.nii.gz`、`<ID>_t1ce.nii.gz`、`<ID>_t2.nii.gz`、`<ID>_seg.nii.gz`。输入须已配准。

```bash
python data.py --input datasets/raw --output datasets/train --keep-shape
python main.py --data-dir datasets/train --output runs/brats \
  --patch-size 96 96 96 --batch-size 1 --epochs 100 --augment \
  --val-fraction 0.15 --test-fraction 0.15 --seed 7 --split-seed 42
python test.py --data-dir datasets/train --checkpoint runs/brats/best.pt \
  --subset test --output runs/brats/test
```

- `--keep-shape` 保留完整视野。省略时按原仓库的 160³ 尺寸中心裁剪或补齐。若裁剪丢失病灶，评估会将原始网格上被裁掉的前景计为漏检。旧版无空间信息的 NumPy 数据按现有网格和 1 mm 间距评估。
- `--patch-size` 设置训练裁块和推理滑窗大小。显存不足时可缩小窗口。`--device auto` 优先 CUDA，未检测到 CUDA 时使用 CPU。`--amp` 仅用于 CUDA 训练。
- `--split-file` 支持自定义病例划分。训练与验证必须使用不同病例。上述命令从带标注数据里留出本地验证集和测试集。官方无标注数据请用 `data.py --unlabeled` 预处理并用 `test.py --predict-only` 推理。
- 预测文件 `nifti/<ID>.nii.gz` 还原输入网格和仿射矩阵。前景优先级为增强肿瘤 4、非增强或坏死核心 1、水肿 2。评估时重新展开为 WT、TC、ET 三个嵌套区域。
- 断点续训可运行 `python main.py --data-dir datasets/train --output runs/brats --resume --epochs 150`。这里 150 是目标总轮数。
- 原始脚本保存的 PyTorch 权重虽然扩展名为 `.npz`，仍可直接传给 `--checkpoint`。旧权重没有划分信息，需显式指定 `--subset all` 或 `--predict-only`。合并过的 `finalImage*.npy` 和 `finalMask*.npy` 需先确认行顺序对应，再按[迁移说明](../README.md#existing-numpy-data-and-checkpoints)拆分。

## 消融实验

使用上面生成的 `runs/toy/prepared`，运行五组配置和三个训练种子。训练、验证、测试始终使用相同的 12、4、4 例。

```bash
python experiments.py --data-dir runs/toy/prepared --output runs/ablation \
  --epochs 35 --base-channels 2 --batch-size 2 --lr 0.002 --augment --device cpu
```

查看[每次训练结果](synthetic/results.csv)和[按种子汇总的结果](synthetic/aggregate.json)。真实数据实验可切换到 `datasets/train`，使用原宽度 8 和合适的滑窗。添加 `--metrics-only` 可省去预测体积的存储。中断后用相同参数加 `--resume` 续跑。
