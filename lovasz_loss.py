"""Lovász-Softmax loss on 2-D or 3-D probability maps.

Adapted from https://github.com/Hsuxu/Loss_ToolBox-PyTorch/blob/master/LovaszSoftmax/lovasz_loss.py
"""

import torch
from torch import nn

from ND_Crossentropy import class_indices


def lovasz_grad(gt_sorted):
    """Gradient of the Lovász extension with respect to sorted errors."""
    if not gt_sorted.is_floating_point() or gt_sorted.dtype in (torch.float16, torch.bfloat16):
        gt_sorted = gt_sorted.float()
    positives = gt_sorted.sum()
    intersection = positives - gt_sorted.cumsum(0)
    union = positives + (1 - gt_sorted).cumsum(0)
    jaccard = 1 - intersection / union
    return torch.cat((jaccard[:1], jaccard[1:] - jaccard[:-1]))


class LovaszSoftmax(nn.Module):
    """Use foreground probabilities for binary input with one channel."""

    def __init__(self, reduction="mean"):
        super().__init__()
        if reduction not in ("none", "sum", "mean"):
            raise ValueError("Expected reduction 'none', 'sum' or 'mean'")
        self.reduction = reduction

    def prob_flatten(self, input, target):
        if input.ndim not in (4, 5):
            raise ValueError("Expected N,C,H,W or N,C,D,H,W probabilities")
        labels = class_indices(input, target)
        return input.movedim(1, -1).reshape(-1, input.size(1)), labels.reshape(-1)

    def lovasz_softmax_flat(self, inputs, targets):
        if inputs.dtype in (torch.float16, torch.bfloat16):
            inputs = inputs.float()
        losses = []
        for c in range(inputs.size(1)):
            foreground = (targets == (1 if inputs.size(1) == 1 else c)).to(inputs)
            errors, order = (foreground - inputs[:, c]).abs().sort(descending=True)
            losses.append(torch.dot(errors, lovasz_grad(foreground[order])))
        losses = torch.stack(losses)
        if self.reduction == "none":
            return losses
        return losses.sum() if self.reduction == "sum" else losses.mean()

    def forward(self, inputs, targets):
        return self.lovasz_softmax_flat(*self.prob_flatten(inputs, targets))
