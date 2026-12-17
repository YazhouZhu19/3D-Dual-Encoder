"""Multiclass focal loss, https://arxiv.org/abs/1708.02002

Adapted from https://github.com/Hsuxu/Loss_ToolBox-PyTorch/blob/master/FocalLoss/FocalLoss.py
"""

from numbers import Real

import torch
from torch import nn

from ND_Crossentropy import class_indices


class FocalLoss(nn.Module):
    """Focal loss for mutually exclusive class indices.

    By default input is raw logits. Pass apply_nonlin=nn.Identity() for
    probabilities or a custom probability transform such as softmax_helper.
    A scalar alpha selects the weight for balance_index, with 1-alpha for
    all other classes. A sequence gives per-class weights normalized to sum 1.
    """

    def __init__(
        self,
        apply_nonlin=None,
        alpha=None,
        gamma=2,
        balance_index=0,
        smooth=1e-5,
        size_average=True,
    ):
        super().__init__()
        self.apply_nonlin = apply_nonlin
        self.alpha = alpha
        self.gamma = gamma
        self.balance_index = balance_index
        self.smooth = 0 if smooth is None else smooth
        self.size_average = size_average
        if not 0 <= self.smooth <= 1:
            raise ValueError("smooth must be in [0, 1]")
        if gamma < 0:
            raise ValueError("gamma must be non-negative")

    def forward(self, logit, target):
        classes = logit.size(1)
        if classes < 2:
            raise ValueError("Multiclass focal loss requires at least two logits")
        labels = class_indices(logit, target)
        if logit.dtype in (torch.float16, torch.bfloat16):
            logit = logit.float()
        if self.apply_nonlin is None:
            log_prob = logit.log_softmax(1)
        else:
            log_prob = self.apply_nonlin(logit).clamp(min=1e-12, max=1).log()
        log_pt = log_prob.gather(1, labels.unsqueeze(1)).squeeze(1)
        ce = -log_pt
        if self.smooth:
            others = (log_pt - log_prob.sum(1)) / (classes - 1)
            ce = (1 - self.smooth) * ce + self.smooth * others
        loss = (-torch.expm1(log_pt)).clamp_min(1e-12).pow(self.gamma) * ce
        if self.alpha is not None:
            if isinstance(self.alpha, Real):
                if not 0 <= self.alpha <= 1 or not 0 <= self.balance_index < classes:
                    raise ValueError("Invalid alpha or balance_index")
                weights = logit.new_full((classes,), 1 - self.alpha)
                weights[self.balance_index] = self.alpha
            else:
                weights = torch.as_tensor(
                    self.alpha, device=logit.device, dtype=logit.dtype
                ).reshape(-1)
                if weights.numel() != classes or (weights < 0).any() or weights.sum() <= 0:
                    raise ValueError("Expected non-negative class weights with positive sum")
                weights = weights / weights.sum()
            loss = loss * weights[labels]
        return loss.mean() if self.size_average else loss.sum()
