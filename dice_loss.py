"""Region overlap losses on probabilities or on logits with apply_nonlin.

The overlap helpers, SoftDiceLoss and combined CE/TopK losses are adapted from
https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunet/training/loss_functions
"""

import torch
from torch import nn

from ND_Crossentropy import (
    CrossentropyND,
    TopKLoss,
    WeightedCrossEntropyLoss,
    class_indices,
    flatten as flatten,
)


def softmax_helper(x):
    return x.softmax(dim=1)


def sum_tensor(inp, axes, keepdim=False):
    axes = tuple(sorted(set(axes)))
    if not axes:
        return inp
    # A 3-D training patch can easily overflow an fp16 sum.
    dtype = torch.float32 if inp.dtype in (torch.float16, torch.bfloat16) else None
    return inp.sum(dim=axes, keepdim=keepdim, dtype=dtype)


def _channels(output, gt):
    """Use matching multichannel masks directly or expand class indices."""
    if output.shape == gt.shape:
        return gt.to(output)
    labels = class_indices(output, gt).unsqueeze(1)
    if output.size(1) == 1:
        return labels.to(output)
    return torch.zeros_like(output).scatter_(1, labels, 1)


def _reduce_axes(output, batch):
    return ((0,) if batch else ()) + tuple(range(2, output.ndim))


def get_tp_fp_fn(net_output, gt, axes=None, mask=None, square=False):
    """Soft TP, FP and FN reduced over spatial dimensions by default.

    gt may be a label map, a one-hot encoding or overlapping binary masks.
    An optional N,1,*spatial mask excludes invalid voxels before reduction.
    """
    if axes is None:
        axes = _reduce_axes(net_output, False)
    target = _channels(net_output, gt)
    if mask is not None:
        if mask.shape != net_output[:, :1].shape:
            raise ValueError("Expected a mask of shape N,1,*spatial")
        mask = mask.to(net_output)

    def reduce(values):
        if mask is not None:
            values = values * mask
        if square:
            values = values.square()
        return sum_tensor(values, axes)

    tp = reduce(net_output * target)
    fp = reduce(net_output * (1 - target))
    fn = reduce((1 - net_output) * target)
    return tp, fp, fn


def _ratio(numerator, denominator, smooth):
    """Smoothed overlap. Two empty masks agree even with smoothing off."""
    if smooth:
        return (numerator + smooth) / (denominator + smooth)
    empty = denominator == 0
    return (numerator + empty) / (denominator + empty)


class GDiceLoss(nn.Module):
    """Generalized Dice per sample. See https://arxiv.org/abs/1707.03237

    Adapted from https://github.com/LIVIAETS/surface-loss/blob/108bd9892adca476e6cdf424124bc6268707498e/losses.py#L29
    """

    batch = False

    def __init__(self, apply_nonlin=None, smooth=1e-5):
        super().__init__()
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth

    def forward(self, net_output, gt):
        x = self.apply_nonlin(net_output) if self.apply_nonlin is not None else net_output
        target = _channels(x, gt)
        axes = _reduce_axes(x, self.batch)
        volume = sum_tensor(target, axes)
        # Bound weights of absent classes by the weight of a single voxel.
        weights = volume.clamp_min(1).square().reciprocal()
        intersection = (weights * sum_tensor(x * target, axes)).sum(-1)
        total = (weights * (sum_tensor(x, axes) + volume)).sum(-1)
        return 1 - _ratio(2 * intersection, total, self.smooth).mean()


class GDiceLossV2(GDiceLoss):
    """Generalized Dice over the entire batch.

    Adapted from https://github.com/wolny/pytorch-3dunet/blob/6e5a24b6438f8c631289c10638a17dea14d42051/unet3d/losses.py#L75
    """

    batch = True


class SoftDiceLoss(nn.Module):
    """One minus the mean soft Dice coefficient across samples and classes."""

    def __init__(self, apply_nonlin=None, batch_dice=False, do_bg=True, smooth=1.0, square=False):
        super().__init__()
        self.square = square
        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth

    def score(self, tp, fp, fn):
        return _ratio(2 * tp, 2 * tp + fp + fn, self.smooth)

    def forward(self, x, y, loss_mask=None):
        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)
        axes = _reduce_axes(x, self.batch_dice)
        counts = get_tp_fp_fn(x, y, axes, loss_mask, self.square)
        scores = self.score(*counts)
        if not self.do_bg:
            if x.size(1) == 1:
                raise ValueError("Cannot drop the only channel")
            scores = scores[..., 1:]
        return 1 - scores.mean()


class IoULoss(SoftDiceLoss):
    """One minus the soft intersection over union."""

    def score(self, tp, fp, fn):
        return _ratio(tp, tp + fp + fn, self.smooth)


class TverskyLoss(SoftDiceLoss):
    """One minus Tversky with FP weight 0.3 and FN weight 0.7."""

    alpha = 0.3
    beta = 0.7

    def score(self, tp, fp, fn):
        return _ratio(tp, tp + self.alpha * fp + self.beta * fn, self.smooth)


class AsymLoss(SoftDiceLoss):
    """Asymmetric similarity loss with beta=1.5."""

    beta = 1.5

    def score(self, tp, fp, fn):
        w = self.beta**2 / (1 + self.beta**2)
        return _ratio(tp, tp + w * fn + (1 - w) * fp, self.smooth)


class SSLoss(SoftDiceLoss):
    """Sensitivity-specificity loss from Brosch et al., MICCAI 2015."""

    r = 0.1

    def forward(self, net_output, gt, loss_mask=None):
        x = self.apply_nonlin(net_output) if self.apply_nonlin is not None else net_output
        y = _channels(x, gt)
        axes = _reduce_axes(x, self.batch_dice)
        error = (y - x).square()

        def masked_mse(region):
            if loss_mask is not None:
                region = region * loss_mask.to(x)
            count = sum_tensor(region, axes) + self.smooth
            return sum_tensor(error * region, axes) / count.clamp_min(1e-8)

        result = self.r * masked_mse(y) + (1 - self.r) * masked_mse(1 - y)
        if not self.do_bg and x.size(1) == 1:
            raise ValueError("Cannot drop the only channel")
        return result.mean() if self.do_bg else result[..., 1:].mean()


class FocalTversky_loss(nn.Module):
    """Focal Tversky loss, https://arxiv.org/abs/1810.07842"""

    def __init__(self, tversky_kwargs, gamma=0.75):
        super().__init__()
        self.gamma = gamma
        self.tversky = TverskyLoss(**tversky_kwargs)

    def forward(self, net_output, target):
        error = self.tversky(net_output, target)
        # A fractional power would have an infinite derivative at zero.
        return torch.where(error > 0, error.clamp_min(1e-12).pow(self.gamma), error * 0)


class DC_and_CE_loss(nn.Module):
    ce_type = CrossentropyND

    def __init__(self, soft_dice_kwargs, ce_kwargs, aggregate="sum"):
        super().__init__()
        self.aggregate = aggregate
        self.ce = self.ce_type(**ce_kwargs)
        self.dc = SoftDiceLoss(apply_nonlin=softmax_helper, **soft_dice_kwargs)

    def forward(self, net_output, target):
        if self.aggregate != "sum":
            raise ValueError("Only sum aggregation is supported")
        labels = class_indices(net_output, target)
        valid = labels != self.ce.ignore_index
        if not valid.any():
            return net_output.sum() * 0
        dc_loss = self.dc(net_output, labels.masked_fill(~valid, 0), valid.unsqueeze(1))
        return self.ce(net_output, labels) + dc_loss


class DC_and_topk_loss(DC_and_CE_loss):
    ce_type = TopKLoss


class PenaltyGDiceLoss(nn.Module):
    def __init__(self, gdice_kwargs):
        super().__init__()
        self.k = 2.5
        self.gdc = GDiceLoss(apply_nonlin=softmax_helper, **gdice_kwargs)

    def forward(self, net_output, target):
        loss = self.gdc(net_output, target)
        return loss / (1 + self.k * (1 - loss))


class ExpLog_loss(nn.Module):
    """Exponential logarithmic loss, https://arxiv.org/abs/1809.00076"""

    def __init__(self, soft_dice_kwargs, wce_kwargs, gamma=0.3):
        super().__init__()
        self.wce = WeightedCrossEntropyLoss(**wce_kwargs)
        self.dc = SoftDiceLoss(apply_nonlin=softmax_helper, **soft_dice_kwargs)
        self.gamma = gamma

    def forward(self, net_output, target):
        dice = 1 - self.dc(net_output, target)
        log_error = -dice.clamp_min(1e-6).log()
        dice_term = torch.where(
            log_error > 0, log_error.clamp_min(1e-12).pow(self.gamma), log_error * 0
        )
        return 0.8 * dice_term + 0.2 * self.wce(net_output, target)
