"""Boundary-aware objectives for segmentation with an explicit background."""

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch import nn

from ND_Crossentropy import class_indices, compute_edts_forPenalizedLoss
from dice_loss import SoftDiceLoss as _SoftDiceLoss
from dice_loss import get_tp_fp_fn as get_tp_fp_fn, softmax_helper, sum_tensor as sum_tensor


def _binary_masks(logits, target):
    """Extract foreground from class indices or two-channel one-hot masks."""
    if logits.size(1) != 2:
        raise ValueError("Binary boundary objectives require two classes")
    if target.shape == logits.shape:
        target = target[:, 1]
    return softmax_helper(logits)[:, 1], class_indices(logits, target).to(logits)


def signed_distance_maps(target):
    """Compute a signed distance map per N,C,*spatial binary mask in voxels.

    Interior voxels are negative, the inner boundary is zero. Skip channels
    with no boundary. These maps can be precomputed for BDLoss.
    """
    channels = (target > 0.5).cpu().numpy()
    distances = np.zeros(channels.shape, dtype=np.float32)
    for i, sample in enumerate(channels):
        for c, mask in enumerate(sample):
            if mask.any() and not mask.all():
                distances[i, c] = (
                    distance_transform_edt(~mask) - (distance_transform_edt(mask) - 1) * mask
                )
    return torch.as_tensor(distances, device=target.device)


class BDLoss(nn.Module):
    """Mean foreground probability times signed distance.

    Adapted from https://github.com/LIVIAETS/surface-loss/blob/108bd9892adca476e6cdf424124bc6268707498e/losses.py#L74
    """

    def forward(self, net_output, target, bound):
        if bound.shape != net_output.shape or net_output.size(1) < 2:
            raise ValueError("Expected matching N,C,*spatial logits and distances with C >= 2")
        foreground = softmax_helper(net_output)[:, 1:]
        return (foreground * bound[:, 1:].to(net_output.device)).mean()


class SoftDiceLoss(_SoftDiceLoss):
    """Keep the negative Dice convention of the original boundary module."""

    def forward(self, x, y, loss_mask=None):
        return super().forward(x, y, loss_mask) - 1


class DC_and_BD_loss(nn.Module):
    def __init__(self, soft_dice_kwargs, bd_kwargs, aggregate="sum"):
        super().__init__()
        self.aggregate = aggregate
        self.bd = BDLoss(**bd_kwargs)
        self.dc = SoftDiceLoss(apply_nonlin=softmax_helper, **soft_dice_kwargs)

    def forward(self, net_output, target, bound):
        if self.aggregate != "sum":
            raise ValueError("Only sum aggregation is supported")
        return self.dc(net_output, target) + self.bd(net_output, target, bound)


def compute_edts_forhdloss(segmentation):
    """Distance transforms of N,*spatial masks. Use unit weight if uniform."""
    masks = np.asarray(segmentation, dtype=bool)
    distances = np.ones(masks.shape, dtype=np.float32)
    for i, mask in enumerate(masks):
        if mask.any() and not mask.all():
            distances[i] = distance_transform_edt(mask) + distance_transform_edt(~mask)
    return distances


class HDDTBinaryLoss(nn.Module):
    """Hausdorff distance transform loss, https://arxiv.org/abs/1904.10030"""

    def forward(self, net_output, target):
        prediction, truth = _binary_masks(net_output, target)
        with torch.no_grad():
            pred_dist = compute_edts_forhdloss((prediction > 0.5).cpu().numpy())
            true_dist = compute_edts_forhdloss((truth > 0.5).cpu().numpy())
            weights = torch.as_tensor(pred_dist**2 + true_dist**2, device=net_output.device)
        return ((truth - prediction).square() * weights).mean()


class DC_and_HDBinary_loss(nn.Module):
    def __init__(self, soft_dice_kwargs, hd_kwargs, aggregate="sum"):
        super().__init__()
        self.aggregate = aggregate
        self.dc = SoftDiceLoss(apply_nonlin=softmax_helper, **soft_dice_kwargs)
        self.hd = HDDTBinaryLoss(**hd_kwargs)

    def forward(self, net_output, target):
        if self.aggregate != "sum":
            raise ValueError("Only sum aggregation is supported")
        return self.dc(net_output, target) + self.hd(net_output, target)


class DistBinaryDiceLoss(nn.Module):
    """Negative boundary-weighted Dice, https://openreview.net/forum?id=B1eIcvS45V"""

    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, net_output, gt):
        prediction, truth = _binary_masks(net_output, gt)
        penalty = compute_edts_forPenalizedLoss((truth > 0.5).cpu().numpy())
        weights = 1 + torch.as_tensor(penalty, device=net_output.device)
        axes = tuple(range(1, prediction.ndim))
        intersection = (prediction * truth * weights).sum(axes)
        total = ((prediction + truth) * weights).sum(axes)
        return -((2 * intersection + self.smooth) / (total + self.smooth)).mean()
