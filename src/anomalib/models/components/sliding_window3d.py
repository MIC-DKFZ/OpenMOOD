# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""3D Gaussian-weighted sliding-window inference wrapper."""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from anomalib.data import InferenceBatch


def _gaussian_window_3d(roi_size: tuple[int, int, int], sigma_scale: float = 0.25) -> torch.Tensor:
    axes = []
    for s in roi_size:
        coords = torch.linspace(-1.0, 1.0, s, dtype=torch.float32)
        g = torch.exp(-0.5 * (coords / sigma_scale) ** 2).clamp_min(1e-3)
        axes.append(g)
    w = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    return w.unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)


def _axis_starts(length: int, roi: int, overlap: float) -> list[int]:
    if length <= roi:
        return [0]
    step = max(1, int(round(roi * (1.0 - overlap))))
    starts = list(range(0, length - roi + 1, step))
    if starts[-1] != length - roi:
        starts.append(length - roi)
    return starts


class SlidingWindowInferer3D(nn.Module):
    """Wrap any 3D AD model with overlapping 3D Gaussian-blended sliding-window inference."""

    def __init__(
        self,
        model: nn.Module,
        roi_size: tuple[int, int, int] = (128, 128, 128),
        overlap: float = 0.25,
    ) -> None:
        super().__init__()
        self.model = model
        self.roi_size = tuple(int(s) for s in roi_size)
        self.overlap = float(overlap)
        self.register_buffer("_weight", _gaussian_window_3d(self.roi_size), persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> InferenceBatch:
        """Run model directly when input fits inside ``roi_size``, else tile with Gaussian blending."""
        spatial = x.shape[2:]
        if all(s <= r for s, r in zip(spatial, self.roi_size, strict=True)):
            return self.model(x)

        b, _c, d, h, w = x.shape
        rd, rh, rw = self.roi_size
        # Pad inputs smaller than roi_size along any single axis cleanly
        pad_d, pad_h, pad_w = max(0, rd - d), max(0, rh - h), max(0, rw - w)
        if pad_d or pad_h or pad_w:
            x_pad = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))
        else:
            x_pad = x
        dp, hp, wp = x_pad.shape[2:]

        starts_d = _axis_starts(dp, rd, self.overlap)
        starts_h = _axis_starts(hp, rh, self.overlap)
        starts_w = _axis_starts(wp, rw, self.overlap)

        out_acc = torch.zeros((b, 1, dp, hp, wp), dtype=torch.float32, device=x.device)
        w_acc = torch.zeros((1, 1, dp, hp, wp), dtype=torch.float32, device=x.device)
        win = self._weight.to(device=x.device, dtype=torch.float32)

        for d0 in starts_d:
            for h0 in starts_h:
                for w0 in starts_w:
                    patch = x_pad[:, :, d0 : d0 + rd, h0 : h0 + rh, w0 : w0 + rw]
                    pred = self.model(patch)
                    amap = pred.anomaly_map
                    if amap.ndim == 4:
                        amap = amap.unsqueeze(1)
                    if amap.shape[2:] != self.roi_size:
                        amap = F.interpolate(amap.float(), size=self.roi_size, mode="trilinear", align_corners=False)
                    else:
                        amap = amap.float()
                    out_acc[:, :, d0 : d0 + rd, h0 : h0 + rh, w0 : w0 + rw] += amap * win
                    w_acc[:, :, d0 : d0 + rd, h0 : h0 + rh, w0 : w0 + rw] += win

        blended = (out_acc / w_acc.clamp_min(1e-6))[:, :, :d, :h, :w]
        pred_score = blended.flatten(1).amax(1)
        return InferenceBatch(pred_score=pred_score, anomaly_map=blended)
