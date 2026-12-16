# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model for multi-scale 3D normal-template z-score baseline."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from anomalib.data import InferenceBatch
from anomalib.models.components import DynamicBufferMixin


def _gaussian_1d_kernel(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (coords / sigma) ** 2)
    return k / k.sum()


def _gaussian_blur_3d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian blur over ``(B, C, D, H, W)`` without CPU transfers."""
    if sigma <= 0.0:
        return x
    b, c, d, h, w = x.shape
    k = _gaussian_1d_kernel(sigma, x.device, x.dtype)
    r = (k.numel() - 1) // 2
    out = x
    for axis, size in enumerate((d, h, w)):
        pad_mode = "replicate" if size > 1 else "constant"
        if axis == 0:
            out = F.pad(out, (0, 0, 0, 0, r, r), mode=pad_mode)
            weight = k.view(1, 1, -1, 1, 1).expand(c, 1, -1, 1, 1)
        elif axis == 1:
            out = F.pad(out, (0, 0, r, r, 0, 0), mode=pad_mode)
            weight = k.view(1, 1, 1, -1, 1).expand(c, 1, 1, -1, 1)
        else:
            out = F.pad(out, (r, r, 0, 0, 0, 0), mode=pad_mode)
            weight = k.view(1, 1, 1, 1, -1).expand(c, 1, 1, 1, -1)
        out = F.conv3d(out, weight, groups=c)
    return out


class AtlasZScore3DModel(DynamicBufferMixin, nn.Module):
    """Multi-scale per-voxel Welford z-score template baseline supporting 1-ch and multi-ch volumes."""

    def __init__(
        self,
        input_channels: int = 1,
        sigmas: tuple[float, ...] = (0.0, 1.5, 3.0),
    ) -> None:
        super().__init__()
        self.input_channels = int(input_channels)
        self.sigmas = tuple(float(s) for s in sigmas)
        self.register_buffer("atlas_mean", torch.empty(0))
        self.register_buffer("atlas_std", torch.empty(0))
        self._count: int = 0
        self._means: list[torch.Tensor] | None = None
        self._m2s: list[torch.Tensor] | None = None
        self._fg_accum: torch.Tensor | None = None

    @torch.no_grad()
    def _update_stats(self, batch: torch.Tensor) -> None:
        x_f = batch.float()
        fg = (x_f > 0).any(dim=1)  # (B, D, H, W)
        blurred = [_gaussian_blur_3d(x_f, s) for s in self.sigmas]
        for idx in range(x_f.shape[0]):
            if self._means is None:
                spatial = x_f.shape[1:]  # (C, D, H, W)
                self._means = [torch.zeros(spatial, dtype=torch.float32, device=x_f.device) for _ in self.sigmas]
                self._m2s = [torch.zeros(spatial, dtype=torch.float32, device=x_f.device) for _ in self.sigmas]
                self._fg_accum = torch.zeros(x_f.shape[2:], dtype=torch.bool, device=x_f.device)
            self._count += 1
            self._fg_accum |= fg[idx]
            for s_idx, b_vol in enumerate(blurred):
                v = b_vol[idx]
                delta = v - self._means[s_idx]
                self._means[s_idx].add_(delta / float(self._count))
                delta2 = v - self._means[s_idx]
                self._m2s[s_idx].add_(delta * delta2)

    @torch.no_grad()
    def fit(self) -> None:
        """Finalize regularized multi-scale normal mean and std buffers."""
        if self._means is None or self._m2s is None or self._count == 0:
            msg = "No training volumes collected before fit()."
            raise ValueError(msg)
        denom = max(1, self._count - 1)
        fg = self._fg_accum
        means_out = []
        stds_out = []
        for m, m2 in zip(self._means, self._m2s, strict=True):
            var = (m2 / float(denom)).clamp_min(0.0)
            sd = var.sqrt()
            chan_stds = []
            for ch in range(sd.shape[0]):
                fg_vals = sd[ch][fg] if (fg is not None and fg.any()) else sd[ch].ravel()
                floor = max(1e-4, 0.25 * float(torch.median(fg_vals).item()))
                chan_stds.append((var[ch] + floor * floor).sqrt())
            means_out.append(m)
            stds_out.append(torch.stack(chan_stds, dim=0))
        self.atlas_mean = torch.stack(means_out, dim=0).contiguous()  # (S, C, D, H, W)
        self.atlas_std = torch.stack(stds_out, dim=0).contiguous()
        self._means = None
        self._m2s = None
        self._fg_accum = None

    def forward(self, batch: torch.Tensor) -> torch.Tensor | InferenceBatch:
        """Accumulate statistics during training, or score multi-scale template z-deviations."""
        if self.training:
            self._update_stats(batch)
            return batch.new_zeros(())

        if self.atlas_mean.numel() == 0:
            msg = "AtlasZScore3DModel is not fitted yet; call fit() after training pass."
            raise ValueError(msg)

        x_f = batch.float()
        mean_buf = self.atlas_mean.to(device=x_f.device, dtype=x_f.dtype)
        std_buf = self.atlas_std.to(device=x_f.device, dtype=x_f.dtype)
        if mean_buf.shape[2:] != x_f.shape[2:]:
            s, c = mean_buf.shape[:2]
            mean_buf = F.interpolate(
                mean_buf.reshape(1, s * c, *mean_buf.shape[2:]),
                size=x_f.shape[2:],
                mode="trilinear",
                align_corners=False,
            ).reshape(s, c, *x_f.shape[2:])
            std_buf = F.interpolate(
                std_buf.reshape(1, s * c, *std_buf.shape[2:]),
                size=x_f.shape[2:],
                mode="trilinear",
                align_corners=False,
            ).reshape(s, c, *x_f.shape[2:]).clamp_min(1e-4)

        scale_maps = []
        for s_idx, sigma in enumerate(self.sigmas):
            xs = _gaussian_blur_3d(x_f, sigma)
            z = ((xs - mean_buf[s_idx][None]) / std_buf[s_idx][None]).pow(2).sum(dim=1, keepdim=True).sqrt()
            scale_maps.append(z)
        anomaly_map = torch.stack(scale_maps, dim=0).amax(dim=0)  # (B, 1, D, H, W)
        pred_score = anomaly_map.flatten(1).amax(1)
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)
