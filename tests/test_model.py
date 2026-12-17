"""CPU checks for the restored model, ablations and original checkpoint layout."""

import unittest

import torch

from model import VARIANTS, attention, seg_net


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(123)

    def test_original_shapes_and_parameter_counts(self):
        # Exercise the original image size without allocating full 3D activations.
        counts = {
            "dual_attention": 5_983_976,
            "dual": 5_394_720,
            "single": 3_936_480,
            "legacy": 5_983_976,
        }
        with torch.device("meta"):
            inputs = torch.empty(2, 4, 160, 160, 160)
            for variant in VARIANTS:
                with self.subTest(variant=variant):
                    net = seg_net(variant=variant)
                    self.assertEqual(sum(p.numel() for p in net.parameters()), counts[variant])
                    self.assertEqual(net(inputs).shape, (2, 3, 160, 160, 160))

    def test_variable_batches_and_odd_grids(self):
        net = seg_net(base_channels=1).eval()
        with torch.no_grad():
            for n, d, h, w in ((1, 17, 19, 33), (2, 8, 8, 8), (3, 12, 9, 7), (1, 1, 1, 1)):
                with self.subTest(shape=(n, d, h, w)):
                    inputs = torch.randn(n, 4, d, h, w)
                    logits = net(inputs)
                    self.assertEqual(logits.shape, (n, 3, d, h, w))
                    self.assertTrue(torch.isfinite(logits).all())

    def test_softmax_competes_across_scales(self):
        gate = attention(base_channels=1)
        fine = torch.randn(3, 8, 5, 7, 9)
        coarse = torch.randn(3, 8, 3, 4, 5)
        a, b = gate(fine, coarse)
        self.assertEqual(a.shape, (3, 1, 5, 7, 9))
        self.assertEqual(b.shape, a.shape)
        torch.testing.assert_close(a + b, torch.ones_like(a))
        self.assertGreater(a.std().item(), 0)
        self.assertTrue(((a > 0) & (a < 1)).all())
        # A score in either branch should influence the decision.
        grad = torch.autograd.grad(a.square().mean(), gate.weightConv.weight)[0]
        for channel in grad:
            self.assertGreater(channel.abs().sum().item(), 0)

    def test_backward_all_trainable_paths(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                net = seg_net(base_channels=1, variant=variant)
                logits = net(torch.randn(1, 4, 17, 21, 13))
                logits.square().mean().backward()
                for name, param in net.named_parameters():
                    if param.requires_grad:
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(torch.isfinite(param.grad).all(), name)
                        self.assertGreater(param.grad.abs().sum().item(), 0, name)
                if variant == "dual_attention":
                    self.assertTrue(net.attentionModel.weightConv.weight.requires_grad)

    def test_legacy_layout_and_unit_gates(self):
        # Layout of the initial release, including the inactive attention path.
        with torch.device("meta"):
            state = seg_net().state_dict()
            self.assertEqual(len(state), 81)
            self.assertEqual(state["encoder_scale_2.conv4_1.weight"].shape, (128, 64, 3, 3, 3))
            self.assertEqual(state["merge_3.weight"].shape, (64, 96, 3, 3, 3))
            self.assertEqual(state["attentionModel.resize_2.weight"].shape, (1, 1, 2, 2, 2))
            self.assertEqual(state["dn_conv1_1.weight"].shape, (128, 288, 3, 3, 3))
            seg_net(variant="legacy").load_state_dict(state, strict=True)

        legacy = seg_net(base_channels=1, variant="legacy")
        dual = seg_net(base_channels=1, variant="dual")
        state = legacy.state_dict()
        dual.load_state_dict({key: state[key] for key in dual.state_dict()})
        x = torch.randn(2, 4, 15, 12, 17)
        with torch.no_grad():
            torch.testing.assert_close(legacy(x), dual(x), rtol=0, atol=0)

    def test_invalid_options_and_shapes(self):
        for c in (0, -1, 0.5, True):
            with self.assertRaisesRegex(ValueError, "base_channels"):
                seg_net(base_channels=c)
        with self.assertRaisesRegex(ValueError, "variant"):
            seg_net(variant="unknown")
        net = seg_net(base_channels=1)
        for shape in ((1, 3, 8, 8, 8), (4, 8, 8, 8), (1, 4, 8, 8, 0)):
            with self.assertRaisesRegex(ValueError, "N, 4, D, H, W"):
                net(torch.empty(shape))


if __name__ == "__main__":
    unittest.main()
