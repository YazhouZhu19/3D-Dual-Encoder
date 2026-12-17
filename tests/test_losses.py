"""Numerical checks for region losses and legacy class-index objectives."""

import unittest

import numpy as np
import torch
from torch.nn import functional as F

import boundary_loss as boundary
import dice_loss as overlap
import ND_Crossentropy as ce
from focal_loss import FocalLoss
from loss import (
    LOSS_NAMES,
    DiceLoss,
    GeneralizedDiceLoss,
    compute_per_channel_dice,
    segmentation_loss,
)
from lovasz_loss import LovaszSoftmax


class LossTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(42)
        self.logits = torch.randn(2, 3, 3, 4, 5, requires_grad=True)
        self.labels = torch.randint(3, (2, 3, 4, 5))
        classes = torch.tensor([0, 1, 2, 4])[torch.randint(4, self.labels.shape)]
        self.masks = torch.stack(
            (classes > 0, (classes == 1) | (classes == 4), classes == 4), dim=1
        )

    def assert_finite_gradient(self, loss, source):
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        (gradient,) = torch.autograd.grad(loss, source)
        self.assertTrue(torch.isfinite(gradient).all())

    def test_original_value_and_gradient(self):
        p = self.logits.sigmoid()
        y = self.masks.float()
        tp = (p * y).sum((2, 3, 4))
        fp = (p * (1 - y)).sum((2, 3, 4))
        fn = ((1 - p) * y).sum((2, 3, 4))
        iou = (tp + 1) / (tp + fp + fn + 1)
        tversky = (tp + 1) / (tp + 0.3 * fp + 0.7 * fn + 1)
        asym = (tp + 1) / (tp + (4 * fp + 9 * fn) / 13 + 1)
        expected = 3 - iou.mean() - tversky.mean() - asym.mean()
        actual = segmentation_loss(self.logits, y, "original")
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, self.logits)[0],
            torch.autograd.grad(expected, self.logits)[0],
        )

    def test_region_losses(self):
        for name in LOSS_NAMES:
            with self.subTest(name=name):
                loss = segmentation_loss(self.logits, self.masks, name)
                self.assert_finite_gradient(loss, self.logits)
                good = (self.masks.float() * 2 - 1) * 100
                self.assertAlmostEqual(segmentation_loss(good, self.masks, name).item(), 0)
                self.assertGreater(segmentation_loss(-good, self.masks, name).item(), loss.item())
                empty = self.logits.half().detach().requires_grad_()
                self.assert_finite_gradient(
                    segmentation_loss(empty, torch.zeros_like(empty), name), empty
                )
        expected = segmentation_loss(
            self.logits, self.masks, "dice"
        ) + F.binary_cross_entropy_with_logits(self.logits, self.masks.float())
        torch.testing.assert_close(segmentation_loss(self.logits, self.masks), expected)

    def test_region_loss_rejects_bad_shapes_and_names(self):
        with self.assertRaises(ValueError):
            segmentation_loss(self.logits, self.labels)
        with self.assertRaises(ValueError):
            segmentation_loss(self.logits[:, :1], self.masks[:, :1])
        with self.assertRaises(ValueError):
            segmentation_loss(self.logits, self.masks, "unknown")

    def test_soft_dice_mask_and_label_maps(self):
        probability = self.logits.softmax(1)
        one_hot = F.one_hot(self.labels, 3).movedim(-1, 1)
        valid = self.labels.unsqueeze(1) > 0
        for criterion in (
            overlap.SoftDiceLoss,
            overlap.IoULoss,
            overlap.TverskyLoss,
            overlap.AsymLoss,
            overlap.SSLoss,
        ):
            with self.subTest(criterion=criterion):
                score = criterion(batch_dice=True, do_bg=False)
                torch.testing.assert_close(
                    score(probability, self.labels, valid), score(probability, one_hot, valid)
                )
                self.assertAlmostEqual(score(probability, self.labels, valid & False).item(), 0)
        perfect = one_hot.float().requires_grad_()
        error = overlap.FocalTversky_loss({})(perfect, self.labels)
        self.assertEqual(error.item(), 0)
        self.assert_finite_gradient(error, perfect)

    def test_per_channel_weights_and_generalized_dice(self):
        scores = compute_per_channel_dice(self.masks.float(), self.masks, weight=torch.ones(3, 1))
        torch.testing.assert_close(scores, torch.ones(3))
        for criterion in (DiceLoss(), GeneralizedDiceLoss()):
            self.assert_finite_gradient(criterion(self.logits, self.masks), self.logits)
        for criterion in (overlap.GDiceLoss(), overlap.GDiceLossV2(), overlap.SSLoss()):
            self.assert_finite_gradient(criterion(self.logits.softmax(1), self.labels), self.logits)

    def test_multiclass_losses_with_noncontiguous_inputs(self):
        labels = self.labels.transpose(-1, -2).unsqueeze(1)
        x = self.logits.transpose(-1, -2)
        criteria = [
            ce.WeightedCrossEntropyLoss(torch.tensor([1.0, 1.0, 2.0])),
            ce.WeightedCrossEntropyLossV2(),
            overlap.DC_and_CE_loss({}, {}),
            overlap.DC_and_topk_loss({}, {}),
            overlap.ExpLog_loss({}, {}),
            overlap.PenaltyGDiceLoss({}),
            FocalLoss(alpha=0.3),
            FocalLoss(alpha=[1, 2, 3]),
        ]
        for criterion in criteria:
            with self.subTest(criterion=criterion):
                self.assert_finite_gradient(criterion(x, labels), self.logits)
        expected = F.cross_entropy(self.logits, self.labels)
        torch.testing.assert_close(FocalLoss(gamma=0, smooth=None)(x, labels), expected)
        torch.testing.assert_close(ce.CrossentropyND()(x, labels), expected)

    def test_topk_and_ignore_index(self):
        x = self.logits[:1, :, :1, :1, :2]
        labels = torch.tensor([[[[1, -100]]]])
        torch.testing.assert_close(ce.TopKLoss()(x, labels), F.cross_entropy(x, labels))
        for criterion in (
            ce.TopKLoss(),
            overlap.DC_and_CE_loss({}, {}),
            overlap.DC_and_topk_loss({}, {}),
        ):
            error = criterion(x, labels)
            (gradient,) = torch.autograd.grad(error, x)
            self.assertTrue((gradient[..., 1] == 0).all())
            self.assert_finite_gradient(criterion(x, torch.full_like(labels, -100)), x)

    def test_lovasz_binary_and_multiclass(self):
        binary = self.masks[:1, :1].double()
        self.assertEqual(LovaszSoftmax()(binary, binary).item(), 0.0)
        self.assertEqual(LovaszSoftmax()(1 - binary, binary).item(), 1.0)
        self.assert_finite_gradient(
            LovaszSoftmax()(self.logits.softmax(1), self.labels), self.logits
        )

    def test_boundary_masks_and_weights(self):
        x = torch.zeros(1, 2, 3, 3, 3, requires_grad=True)
        labels = torch.zeros(1, 3, 3, 3, dtype=torch.long)
        for mask in (labels, labels + 1):
            penalty = ce.compute_edts_forPenalizedLoss(mask.numpy())
            self.assertEqual(penalty.shape, mask.shape)
            self.assertTrue(np.all(penalty == 0))
            torch.testing.assert_close(ce.DisPenalizedCE()(x, mask), F.cross_entropy(x, mask))
        labels[0, 1, 1, 1] = 1
        self.assertGreater(ce.DisPenalizedCE()(x, labels), F.cross_entropy(x, labels))
        bound = boundary.signed_distance_maps(F.one_hot(labels, 2).movedim(-1, 1))
        self.assertEqual(bound[0, 1, 1, 1, 1].item(), 0.0)
        self.assertEqual(bound[0, 1, 1, 1, 2].item(), 1.0)
        self.assert_finite_gradient(boundary.DC_and_BD_loss({}, {})(x, labels, bound), x)
        for criterion in (
            boundary.DistBinaryDiceLoss(),
            boundary.DC_and_HDBinary_loss({}, {}),
            ce.DisPenalizedCE(),
        ):
            with self.subTest(criterion=criterion):
                self.assert_finite_gradient(criterion(x, labels.unsqueeze(1)), x)
