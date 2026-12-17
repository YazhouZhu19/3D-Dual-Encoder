"""Multi-scale 3D dual encoder for the nested WT, TC and ET regions.

The original class names and parameter names are retained for old state dicts.
"""

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("dual_attention", "dual", "single", "legacy")


def _conv(in_channels, out_channels, stride=1):
    return nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)


def _up(channels):
    return nn.ConvTranspose3d(channels, channels, 2, stride=2, bias=False)


def _block(in_channels, out_channels):
    # Keep the three modules at the original level in the state dict.
    return (
        _conv(in_channels, out_channels),
        nn.GroupNorm(1, out_channels),
        nn.LeakyReLU(inplace=True),
    )


def _align(x, reference):
    # Strided 3x3x3 convolutions round up. A transposed convolution can therefore
    # generate one extra voxel at the high end of each odd spatial dimension.
    d, h, w = reference.shape[2:]
    return x[..., :d, :h, :w]


class encoder_network(nn.Module):
    """Return the full-resolution skip, four downsampled skips and the bottleneck."""

    def __init__(self, base_channels=8):
        super().__init__()
        c = base_channels
        self.conv0_1, self.norm0_1, self.actv0_1 = _block(4, c)
        self.ds_1 = _conv(c, c, 2)
        self.conv1_1, self.norm1_1, self.actv1_1 = _block(c, 2 * c)
        self.ds_2 = _conv(2 * c, 2 * c, 2)
        self.conv2_1, self.norm2_1, self.actv2_1 = _block(2 * c, 4 * c)
        self.ds_3 = _conv(4 * c, 4 * c, 2)
        self.conv3_1, self.norm3_1, self.actv3_1 = _block(4 * c, 8 * c)
        self.ds_4 = _conv(8 * c, 8 * c, 2)
        self.conv4_1, self.norm4_1, self.actv4_1 = _block(8 * c, 16 * c)

    def forward(self, x):
        stem = self.conv0_1(x)
        if stem.shape[1:] == (1, 1, 1, 1):
            # A one-channel, one-voxel test patch has zero variance. PyTorch
            # rejects this singleton, whose normalized value is exactly zero.
            stem = stem * 0 * self.norm0_1.weight + self.norm0_1.bias
        else:
            stem = self.norm0_1(stem)
        s0 = self.actv0_1(stem)
        s1 = self.ds_1(s0)
        s2 = self.ds_2(self.actv1_1(self.norm1_1(self.conv1_1(s1))))
        s3 = self.ds_3(self.actv2_1(self.norm2_1(self.conv2_1(s2))))
        s4 = self.ds_4(self.actv3_1(self.norm3_1(self.conv3_1(s3))))
        out = self.actv4_1(self.norm4_1(self.conv4_1(s4)))
        return s0, s1, s2, s3, s4, out


class attention(nn.Module):
    """Produce complementary scale weights on the finer bottleneck grid."""

    def __init__(self, base_channels=8):
        super().__init__()
        c = 8 * base_channels
        self.resize_1 = _conv(c, c, 2)
        self.channelConv = _conv(2 * c, c)
        self.weightConv = _conv(c, 2)
        self.resize_2 = _up(1)

    def forward(self, x, y):
        joint = torch.cat((self.resize_1(x), y), dim=1)
        scores = self.weightConv(self.channelConv(joint))
        # Align both scores before normalizing. Softmax on a single-channel
        # slice always returned one in the original implementation.
        fine = self.resize_2(scores[:, :1])
        coarse = F.interpolate(scores[:, 1:], scale_factor=2, mode="nearest")
        scores = _align(torch.cat((fine, coarse), dim=1), x)
        return scores.softmax(dim=1).chunk(2, dim=1)


class seg_net(nn.Module):
    """Map (N, 4, D, H, W) images to (N, 3, D, H, W) logits.

    'single' uses just the full-resolution encoder. 'dual' concatenates
    both scales without attention. 'dual_attention' learns spatial gates.
    'legacy' accepts all original weights and emulates the old unit gates.
    """

    def __init__(self, base_channels=8, variant="dual_attention"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
        if type(base_channels) is not int or base_channels < 1:
            raise ValueError("base_channels must be a positive integer")
        self.base_channels = c = base_channels
        self.variant = variant

        if variant != "single":
            self.resize_conv_1 = _conv(4, 4, 2)
        self.encoder_scale_1 = encoder_network(c)
        if variant != "single":
            self.encoder_scale_2 = encoder_network(c)

        if variant in ("dual_attention", "legacy"):
            # Shared multi-level aggregation for the two independent encoders.
            self.ds_1 = _conv(c, c, 2)
            self.merge_1 = _conv(3 * c, 2 * c)
            self.ds_2 = _conv(2 * c, 2 * c, 2)
            self.merge_2 = _conv(6 * c, 4 * c)
            self.ds_3 = _conv(4 * c, 4 * c, 2)
            self.merge_3 = _conv(12 * c, 8 * c)
            self.attentionModel = attention(c)
            if variant == "legacy":
                # Keep these keys loadable without training unused parameters.
                for module in (
                    self.ds_1,
                    self.merge_1,
                    self.ds_2,
                    self.merge_2,
                    self.ds_3,
                    self.merge_3,
                    self.attentionModel,
                ):
                    module.requires_grad_(False)

        if variant != "single":
            self.resize_conv_2 = _up(16 * c)
            self.channelConv = _conv(32 * c, 16 * c)

        self.dn_conv0 = _conv(16 * c, 32 * c)
        self.us_1 = _up(32 * c)
        self.dn_conv1_1, self.dn_norm1_1, self.dn_actv1_1 = _block(36 * c, 16 * c)
        self.dn_conv1_2, self.dn_norm1_2, self.dn_actv1_2 = _block(16 * c, 16 * c)
        self.us_2 = _up(16 * c)
        self.dn_conv2_1, self.dn_norm2_1, self.dn_actv2_1 = _block(18 * c, 8 * c)
        self.dn_conv2_2, self.dn_norm2_2, self.dn_actv2_2 = _block(8 * c, 8 * c)
        self.us_3 = _up(8 * c)
        self.dn_conv3_1, self.dn_norm3_1, self.dn_actv3_1 = _block(9 * c, 4 * c)
        self.dn_conv3_2, self.dn_norm3_2, self.dn_actv3_2 = _block(4 * c, 4 * c)
        self.us_4 = _up(4 * c)
        self.dn_conv4_1, self.dn_norm4_1, self.dn_actv4_1 = _block(5 * c, 2 * c)
        self.dn_conv4_2, self.dn_norm4_2, self.dn_actv4_2 = _block(2 * c, 2 * c)
        self.outputConv = _conv(2 * c, 3)

    def _aggregate(self, features):
        _, s1, s2, s3, s4, _ = features
        x = self.merge_1(torch.cat((self.ds_1(s1), s2), dim=1))
        x = self.merge_2(torch.cat((self.ds_2(x), s3), dim=1))
        return self.merge_3(torch.cat((self.ds_3(x), s4), dim=1))

    def _fuse(self, fine, coarse):
        a = fine[-1]
        b = _align(self.resize_conv_2(coarse[-1]), a)
        if self.variant == "dual_attention":
            wa, wb = self.attentionModel(self._aggregate(fine), self._aggregate(coarse))
            a, b = a * wa, b * wb
        return self.channelConv(torch.cat((a, b), dim=1))

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != 4 or min(x.shape) < 1:
            raise ValueError("expected a nonempty (N, 4, D, H, W) input")
        fine = self.encoder_scale_1(x)
        if self.variant == "single":
            bottleneck = fine[-1]
        else:
            bottleneck = self._fuse(fine, self.encoder_scale_2(self.resize_conv_1(x)))

        s0, s1, s2, s3 = fine[:4]
        out = self.dn_conv0(bottleneck)
        out = torch.cat((_align(self.us_1(out), s3), s3), dim=1)
        out = self.dn_actv1_1(self.dn_norm1_1(self.dn_conv1_1(out)))
        out = self.dn_actv1_2(self.dn_norm1_2(self.dn_conv1_2(out)))

        out = torch.cat((_align(self.us_2(out), s2), s2), dim=1)
        out = self.dn_actv2_1(self.dn_norm2_1(self.dn_conv2_1(out)))
        out = self.dn_actv2_2(self.dn_norm2_2(self.dn_conv2_2(out)))

        out = torch.cat((_align(self.us_3(out), s1), s1), dim=1)
        out = self.dn_actv3_1(self.dn_norm3_1(self.dn_conv3_1(out)))
        out = self.dn_actv3_2(self.dn_norm3_2(self.dn_conv3_2(out)))

        out = torch.cat((_align(self.us_4(out), s0), s0), dim=1)
        out = self.dn_actv4_1(self.dn_norm4_1(self.dn_conv4_1(out)))
        out = self.dn_actv4_2(self.dn_norm4_2(self.dn_conv4_2(out)))
        return self.outputConv(out)
