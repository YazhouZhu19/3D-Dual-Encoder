"""Cross-entropy losses for mutually exclusive classes.

CrossentropyND and TopKLoss were adapted from nnU-Net:
https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunet/training/loss_functions/ND_Crossentropy.py
"""

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn
from torch.nn import functional as F


def class_indices(logits, target):
    """Accept either N,*spatial or N,1,*spatial label maps."""
    if target.ndim == logits.ndim and target.size(1) == 1:
        target = target.squeeze(1)
    if target.shape != (logits.size(0), *logits.shape[2:]):
        raise ValueError("Expected one class index per voxel")
    return target.to(device=logits.device, dtype=torch.long)


def flatten(tensor):
    """Move channels first and flatten batch and spatial axes."""
    return tensor.movedim(1, 0).reshape(tensor.size(1), -1)


class CrossentropyND(nn.CrossEntropyLoss):
    """Cross entropy on raw logits, retaining the legacy flat 'none' output."""

    def forward(self, inp, target):
        labels = class_indices(inp, target)
        return super().forward(inp.movedim(1, -1).reshape(-1, inp.size(1)), labels.reshape(-1))


class TopKLoss(CrossentropyND):
    """Mean cross entropy on the hardest k percent of labelled voxels."""

    def __init__(self, weight=None, ignore_index=-100, k=10):
        if not 0 < k <= 100:
            raise ValueError("k must be in (0, 100]")
        super().__init__(weight=weight, ignore_index=ignore_index, reduction="none")
        self.k = k

    def forward(self, inp, target):
        values = super().forward(inp, target)
        values = values[target.to(inp.device).reshape(-1) != self.ignore_index]
        if values.numel() == 0:
            return values.sum()
        count = max(1, int(values.numel() * self.k / 100))
        return values.topk(count, sorted=False).values.mean()


class WeightedCrossEntropyLoss(CrossentropyND):
    """Cross entropy with optional per-class weights registered as a buffer."""


class WeightedCrossEntropyLossV2(nn.Module):
    """Estimate inverse class odds from predictions, with gradients stopped.

    Adapted from https://github.com/wolny/pytorch-3dunet/blob/6e5a24b6438f8c631289c10638a17dea14d42051/unet3d/losses.py#L121
    """

    def forward(self, net_output, gt):
        target = class_indices(net_output, gt)
        with torch.no_grad():
            probabilities = flatten(net_output.softmax(1))
            frequency = probabilities.mean(1)
            eps = torch.finfo(frequency.dtype).eps
            weights = (1 - frequency).clamp_min(eps) / frequency.clamp_min(eps)
        return F.cross_entropy(net_output, target, weight=weights)


def compute_edts_forPenalizedLoss(GT):
    """Binary boundary penalty per sample, with shape N,*spatial.

    An empty or full mask has no interior boundary. A uniform distance on
    one side of a boundary gives every voxel on that side the same penalty.
    """
    masks = np.asarray(GT, dtype=bool)
    result = np.zeros(masks.shape, dtype=np.float32)
    for i, mask in enumerate(masks):
        if not mask.any() or mask.all():
            continue
        for region in (mask, ~mask):
            distances = distance_transform_edt(region)[region]
            penalty = distances.max() - distances
            scale = penalty.max()
            result[i][region] = penalty / scale if scale > 0 else 1.0
    return result


class DisPenalizedCE(nn.Module):
    """Cross entropy with higher weights near binary segmentation boundaries."""

    def forward(self, inp, target):
        if inp.size(1) != 2:
            raise ValueError("DisPenalizedCE requires two classes")
        if target.shape == inp.shape:
            target = target[:, 1]
        labels = class_indices(inp, target)
        distance = compute_edts_forPenalizedLoss(labels.cpu().numpy())
        loss = F.cross_entropy(inp, labels, reduction="none")
        return (loss * (1 + torch.as_tensor(distance, device=inp.device))).mean()


def nll_loss(input, target):
    return F.nll_loss(input, class_indices(input, target))
