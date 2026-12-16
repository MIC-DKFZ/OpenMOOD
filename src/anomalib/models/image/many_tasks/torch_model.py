# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Network of Many-Tasks-Make-Light-Work (Baugh et al., MICCAI 2023), as in the original code.

nnU-Net's ``Generic_UNet`` in the configuration of the original brain experiments, fed with the z-normalised volume
and a positional encoding. Several networks (the paper's fold ensemble) average their raw outputs.

Reference: https://github.com/matt-baugh/many-tasks-make-light-work
Paper: https://arxiv.org/abs/2307.00899
"""

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from scipy import ndimage
from torch import nn

from anomalib.data import InferenceBatch

POS_ENC_CHANNELS = 3 + 2 * 32


def z_normalise(volume: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The original's input normalisation: z-score inside the hole-filled foreground, 0 outside.

    Args:
        volume: ``(1, *spatial)`` intensities whose background is exactly 0.

    Returns:
        The normalised float32 volume and the foreground mask ``(*spatial)``.
    """
    mask = ndimage.binary_fill_holes(volume[0] > 0)
    out = np.zeros(volume.shape, dtype=np.float32)
    fg = volume[0][mask]
    out[0][mask] = (fg - fg.mean()) / (fg.std() + 1e-8)
    return out, mask


def positional_encoding(shape: tuple[int, ...]) -> torch.Tensor:
    """The original's ``CombinedEnc(dims, 32, 12)``: coordinates in [-1, 1] and 32 random Fourier features (seed 42)."""
    coords = np.stack(np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing="ij"))
    grid = np.stack(np.meshgrid(*[np.linspace(0, 1, s, endpoint=False) for s in shape], indexing="ij"))
    proj = 2 * np.pi * np.einsum("ci,i...->c...", np.random.default_rng(seed=42).standard_normal((32, len(shape))) * 12,
                                 grid)
    return torch.from_numpy(np.concatenate([coords, np.sin(proj), np.cos(proj)])).float()


class _ConvNormNonlin(nn.Module):
    """nnU-Net's ``ConvDropoutNormNonlin`` without dropout (p=0 in the original)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, 3, stride, 1)
        self.instnorm = nn.InstanceNorm3d(out_channels, eps=1e-5, affine=True)
        self.lrelu = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lrelu(self.instnorm(self.conv(x)))


class _StackedConvLayers(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, num_convs: int, first_stride: int = 1) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*(_ConvNormNonlin(in_channels if i == 0 else out_channels, out_channels,
                                                      first_stride if i == 0 else 1) for i in range(num_convs)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class GenericUNet(nn.Module):
    """nnU-Net's ``Generic_UNet`` as configured by the original (same parameter names, so its checkpoints load).

    Depth 5 (4 poolings), 2 convolutions per stage, 32 base features doubling up to 320, strided convolutions for
    pooling, trilinear upsampling, InstanceNorm, GELU, He initialisation and one linear output channel.
    """

    def __init__(self, in_channels: int, base_features: int = 32, num_pool: int = 4, max_features: int = 320) -> None:
        super().__init__()
        feats = [min(base_features * 2**d, max_features) for d in range(num_pool + 1)]
        self.conv_blocks_context = nn.ModuleList(
            [_StackedConvLayers(in_channels if d == 0 else feats[d - 1], feats[d], 2, 1 if d == 0 else 2)
             for d in range(num_pool)]
            + [nn.Sequential(_StackedConvLayers(feats[-2], feats[-1], 1, 2),
                             _StackedConvLayers(feats[-1], feats[-2], 1))])
        self.conv_blocks_localization = nn.ModuleList(
            nn.Sequential(_StackedConvLayers(2 * feats[d], feats[d], 1),
                          _StackedConvLayers(feats[d], feats[max(d - 1, 0)], 1))
            for d in reversed(range(num_pool)))
        # one output per decoder level as in nnU-Net (deep supervision); only the last one is used
        self.seg_outputs = nn.ModuleList(nn.Conv3d(feats[max(d - 1, 0)], 1, 1, bias=False)
                                         for d in reversed(range(num_pool)))
        for module in self.modules():  # nnU-Net's InitWeightsHe(1e-2)
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, a=1e-2)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """One linear output channel at the input resolution."""
        skips = []
        for block in self.conv_blocks_context[:-1]:
            x = block(x)
            skips.append(x)
        x = self.conv_blocks_context[-1](x)
        for block, skip in zip(self.conv_blocks_localization, reversed(skips), strict=True):
            x = block(torch.cat([F.interpolate(x, scale_factor=2, mode="trilinear"), skip], dim=1))
        return self.seg_outputs[-1](x)


class ManyTasksModel(nn.Module):
    """Many-Tasks-Make-Light-Work network(s).

    Args:
        in_channels: Input volume channels.
        num_networks: Networks whose raw maps are averaged: 1 to train a fold, 5 for the paper's fold ensemble.
    """

    def __init__(self, in_channels: int = 1, num_networks: int = 1) -> None:
        super().__init__()
        self.networks = nn.ModuleList(GenericUNet(in_channels + POS_ENC_CHANNELS) for _ in range(num_networks))
        self._pos_enc: torch.Tensor | None = None  # for the last input shape and device

    def raw_map(self, x: torch.Tensor) -> torch.Tensor:
        """Unclipped anomaly map of z-normalised volumes ``(B, C, D, H, W)``: the training output."""
        if self._pos_enc is None or self._pos_enc.shape[1:] != x.shape[2:] or self._pos_enc.device != x.device:
            self._pos_enc = positional_encoding(tuple(x.shape[2:])).to(x.device)
        x = torch.cat([x, self._pos_enc.expand(len(x), *self._pos_enc.shape)], dim=1)
        return torch.stack([network(x) for network in self.networks]).mean(0)

    def forward(self, image: torch.Tensor) -> InferenceBatch:
        """Anomaly map in [0, 1] and volume score (mean of the top 1% of the map) of raw volumes."""
        x = torch.stack([torch.from_numpy(z_normalise(v)[0]) for v in image.float().cpu().numpy()]).to(image.device)
        anomaly_map = self.raw_map(x).clamp(0, 1)
        flat = anomaly_map.flatten(1)
        pred_score = flat.topk(max(1, flat.shape[1] // 100), dim=1).values.mean(1)
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)
