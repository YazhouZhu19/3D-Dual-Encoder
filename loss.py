"""Training objectives for the overlapping WT, TC and ET regions."""

import torch
from torch import nn
from torch.nn import functional as F

from ND_Crossentropy import flatten
from dice_loss import AsymLoss, IoULoss, SoftDiceLoss, TverskyLoss, get_tp_fp_fn


LOSS_NAMES = ("dice_bce", "original", "dice", "bce", "focal", "tversky", "iou", "asym")


def segmentation_loss(logits, target, name="dice_bce"):
    """Return a scalar loss on raw N,3,D,H,W logits and matching binary masks.

    The three channels can overlap, so each has an independent sigmoid.
    Overlap losses use smoothing 1 and average over samples and regions.
    dice_bce adds mean binary cross entropy to soft Dice loss. original
    reproduces the sum of three losses used in the initial training script.
    """
    if name not in LOSS_NAMES:
        raise ValueError(f"Unknown loss {name!r}. Choose from {LOSS_NAMES}")
    if logits.ndim != 5 or logits.size(1) != 3 or logits.shape != target.shape:
        raise ValueError("Expected logits and target with matching shape N,3,D,H,W")
    if not logits.is_floating_point() or logits.numel() == 0:
        raise ValueError("Expected non-empty floating point logits")
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    target = target.to(logits)
    if name == "bce":
        return F.binary_cross_entropy_with_logits(logits, target)
    if name == "focal":
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        # For binary masks, 1 - exp(-BCE) is the probability of an error.
        return (torch.expm1(-bce).square() * bce).mean()

    probability = logits.sigmoid()
    if name in ("dice", "dice_bce"):
        loss = SoftDiceLoss()(probability, target)
        if name == "dice_bce":
            loss = loss + F.binary_cross_entropy_with_logits(logits, target)
        return loss
    if name == "original":
        # Share three full-volume reductions between all three criteria.
        counts = get_tp_fp_fn(probability, target)
        return sum(
            1 - criterion.score(*counts).mean()
            for criterion in (IoULoss(), TverskyLoss(), AsymLoss())
        )
    criterion = {"iou": IoULoss, "tversky": TverskyLoss, "asym": AsymLoss}[name]
    return criterion()(probability, target)


def compute_per_channel_dice(input, target, epsilon=1e-6, weight=None):
    """Squared-denominator Dice per channel across the batch (V-Net)."""
    if input.shape != target.shape:
        raise ValueError("Input and target shapes must match")
    if input.dtype in (torch.float16, torch.bfloat16):
        input = input.float()
    probabilities = flatten(input)
    target = flatten(target).to(probabilities)
    numerator = 2 * (probabilities * target).sum(-1)
    denominator = probabilities.square().sum(-1) + target.square().sum(-1)
    dice = torch.where(denominator == 0, 1.0, numerator / denominator.clamp_min(epsilon))
    if weight is not None:
        if weight.numel() != probabilities.size(0):
            raise ValueError("Expected one weight per channel")
        dice = dice * weight.reshape(-1).to(dice)
    return dice


class _AbstractDiceLoss(nn.Module):
    """Legacy logit-based Dice losses with optional softmax normalization."""

    def __init__(self, weight=None, sigmoid_normalization=True):
        super().__init__()
        self.register_buffer("weight", weight)
        self.normalization = nn.Sigmoid() if sigmoid_normalization else nn.Softmax(dim=1)

    def dice(self, input, target, weight):
        raise NotImplementedError

    def forward(self, input, target):
        if input.dtype in (torch.float16, torch.bfloat16):
            input = input.float()
        return 1 - self.dice(self.normalization(input), target, self.weight).mean()


class DiceLoss(_AbstractDiceLoss):
    """Legacy Dice loss, https://arxiv.org/abs/1606.04797"""

    def dice(self, input, target, weight):
        return compute_per_channel_dice(input, target, weight=weight)


class GeneralizedDiceLoss(_AbstractDiceLoss):
    """Inverse-volume weighted Dice, https://arxiv.org/abs/1707.03237"""

    def __init__(self, sigmoid_normalization=True, epsilon=1e-6):
        super().__init__(sigmoid_normalization=sigmoid_normalization)
        self.epsilon = epsilon

    def dice(self, input, target, weight):
        if input.shape != target.shape:
            raise ValueError("Input and target shapes must match")
        probabilities = flatten(input)
        target = flatten(target).to(probabilities)
        if probabilities.size(0) == 1:
            probabilities = torch.cat((probabilities, 1 - probabilities))
            target = torch.cat((target, 1 - target))

        weights = target.sum(-1).clamp_min(1).square().reciprocal()
        # Keep the denominator above epsilon even for large 3-D masks.
        weights = weights / weights.max()
        intersection = ((probabilities * target).sum(-1) * weights).sum()
        total = ((probabilities + target).sum(-1) * weights).sum()
        return torch.where(total == 0, 1.0, 2 * intersection / total.clamp_min(self.epsilon))
