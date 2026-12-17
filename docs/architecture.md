# Network architecture

[model.py](../model.py) takes `(N, 4, D, H, W)` volumes in FLAIR, T1, T1ce, T2
order. Its `(N, 3, D, H, W)` output contains logits for whole tumor (WT),
tumor core (TC) and enhancing tumor (ET). Apply a sigmoid per channel to get
probabilities. The regions can overlap.

```mermaid
flowchart TD
    X["Four MRI modalities"] --> A["Full-resolution encoder"]
    X --> D["Stride-2 convolution"] --> B["Half-resolution encoder"]
    A --> MA["Aggregate levels 1 to 4"]
    B --> MB["Aggregate levels 1 to 4"]
    MA --> G["Cross-scale attention"]
    MB --> G
    A --> FA["Fine bottleneck"]
    B --> FB["Coarse bottleneck upsampled 2x"]
    G --> WA["Weight fine features"]
    G --> WB["Weight coarse features"]
    FA --> WA
    FB --> WB
    WA --> F["Concatenate and convolve"]
    WB --> F
    F --> U["Four decoder stages"]
    A -->|Four skip connections| U
    U --> O["WT, TC, ET logits"]
```

## Tensor sizes

For `base_channels=8` and a cubic 160-voxel input, each entry shows channels
× spatial shape, omitting the batch dimension. Each encoder has its own
parameters. The two aggregation paths share their weights.

| Feature | Full resolution | Half resolution |
| --- | --- | --- |
| Input | 4 × 160³ | 4 × 80³ |
| Stem | 8 × 160³ | 8 × 80³ |
| Downsample 1 | 8 × 80³ | 8 × 40³ |
| Downsample 2 | 16 × 40³ | 16 × 20³ |
| Downsample 3 | 32 × 20³ | 32 × 10³ |
| Downsample 4 | 64 × 10³ | 64 × 5³ |
| Bottleneck | 128 × 10³ | 128 × 5³ |

Fusion returns 128 × 10³ features. A convolution expands this to 256 × 10³.
The decoder upsamples and joins the corresponding full-resolution skips to
produce 128 × 20³, 64 × 40³, 32 × 80³ and 16 × 160³ features in turn.
An output convolution produces 3 × 160³ logits. On odd grids, each stride-2
convolution rounds up. The decoder trims any extra voxel at the high end
of the corresponding axis.

## Reconstructed attention

The original code reshaped each score to `(2, 1, 5, 5, 5)` and applied
softmax along the singleton channel. Both weights were always one.
The repaired version uses the original learned projections and makes
the two scales compete at each voxel.

Let $A$ and $B$ be the fine and coarse aggregates and $F$ and $C$ their
respective bottlenecks. Concatenation is along channels. The model
downsamples $A$ and projects the combined features to two scores.

$$
(s_f, s_c) = W_2\big(W_1[\mathrm{down}(A), B]\big)
$$

A learned transposed convolution $U_s$ lifts the fine score. Nearest-neighbor
upsampling $R$ replicates the coarse score over its corresponding fine voxels.
Both are trimmed to the fine grid before the two-channel softmax.

$$
(w_f, w_c) = \mathrm{softmax}_{\mathrm{scale}}[U_s(s_f), R(s_c)]
$$

A separate transposed convolution $U_c$ aligns the coarse features to $F$.
The two weights sum to one at each voxel and broadcast across channels.

$$
H = W_{\mathrm{fuse}}[w_f \odot F, w_c \odot U_c(C)]
$$

This gating rule is a reconstruction from the released layers. Exact
agreement with the paper's training implementation has not been established.

## Variants and checkpoints

| `variant` | Behavior | Trainable parameters at width 8 |
| --- | --- | ---: |
| `single` | Full-resolution encoder and decoder | 3,936,480 |
| `dual` | Fuse both encoder outputs with unit weights | 5,394,720 |
| `dual_attention` | Fuse both outputs with learned spatial weights | 5,983,976 |
| `legacy` | Unit weights with frozen, unused attention layers retained | 5,394,720 |

For the raw PyTorch state dictionaries saved as `.npz` by the original
training script, instantiate `seg_net(base_channels=8, variant="legacy")`
and load the weights strictly. Both `legacy` and `dual_attention` keep the
81 original state entries. The latter activates layers that received no
training signal from the old constant gates. Train the corrected model
before interpreting its outputs. With identical shared weights, `legacy`
and `dual` give identical logits, so only one is needed as the ungated baseline.
