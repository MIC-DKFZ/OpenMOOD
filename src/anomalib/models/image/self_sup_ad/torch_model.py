# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""3D Self-Supervised Anomaly Detection via synthetic patch augmentation.

Ports four self-supervised methods from MedIAnomaly (caiyu6666/MedIAnomaly) to 3D:

  - CutPaste : cut a patch from the same volume and paste it at a different location
               (Li et al., CVPR 2021; same=True, swap, binary label)
  - FPI      : Foreign Patch Interpolation — linearly blend a patch from a different
               volume at the same location (Tan et al.; uniform blend, continuous label)
  - PII      : Poisson Image Interpolation — smooth-edge blend from a different volume at the
               same location (Poisson cloning approximated in 3D via a sin^2 window)
  - NSA      : Natural Synthetic Anomalies — smooth blend with position shift and patch
               resize; logistic-intensity label (Schlüter et al., 2022)

Architecture
------------
3D U-Net (encoder with MaxPool + decoder with ConvTranspose and skip connections)
→ outputs per-voxel anomaly probability map via Sigmoid.
Trained end-to-end with BCE loss on synthetic anomaly labels.
"""

from __future__ import annotations

import random

from scipy import ndimage
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from anomalib.data import InferenceBatch


# ---------------------------------------------------------------------------
# U-Net building blocks
# ---------------------------------------------------------------------------

class _ConvBlock3D(nn.Module):
    """Conv3D-BN-ReLU × 2."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            # InstanceNorm, not BatchNorm: volumes train one at a time, where BatchNorm trains on per-volume statistics
            # but would test with running averages, i.e. a different function than the one trained
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet3D(nn.Module):
    """4-stage 3D U-Net with skip connections for anomaly map prediction.

    Input (B, 1, 64, 64, 64) → anomaly map (B, 1, 64, 64, 64) in [0, 1].

    Args:
        in_channels: Input channels. Defaults to 1.
        base_width: Base channel width. Channel counts are bw, 2bw, 4bw, 8bw. Defaults to 16.
        sigmoid: End with a Sigmoid (anomaly probability); False gives a linear output, e.g. for the
            reconstruction of the DAE in ``recon_ae``. Defaults to True.
    """

    def __init__(self, in_channels: int = 1, base_width: int = 16, sigmoid: bool = True) -> None:
        super().__init__()
        bw = base_width
        # Encoder
        self.enc1 = _ConvBlock3D(in_channels, bw)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = _ConvBlock3D(bw, bw * 2)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = _ConvBlock3D(bw * 2, bw * 4)
        self.pool3 = nn.MaxPool3d(2)
        self.enc4 = _ConvBlock3D(bw * 4, bw * 8)
        self.pool4 = nn.MaxPool3d(2)
        # Bottleneck
        self.bottleneck = _ConvBlock3D(bw * 8, bw * 8)
        # Decoder: up-conv halves channels, then concat skip from encoder
        # in-channels to each dec block = up-conv out + skip out
        self.up4 = nn.ConvTranspose3d(bw * 8, bw * 4, kernel_size=2, stride=2)
        self.dec4 = _ConvBlock3D(bw * 4 + bw * 8, bw * 4)   # up(bw*4) + skip4(bw*8)
        self.up3 = nn.ConvTranspose3d(bw * 4, bw * 2, kernel_size=2, stride=2)
        self.dec3 = _ConvBlock3D(bw * 2 + bw * 4, bw * 2)   # up(bw*2) + skip3(bw*4)
        self.up2 = nn.ConvTranspose3d(bw * 2, bw, kernel_size=2, stride=2)
        self.dec2 = _ConvBlock3D(bw + bw * 2, bw)            # up(bw)   + skip2(bw*2)
        self.up1 = nn.ConvTranspose3d(bw, bw, kernel_size=2, stride=2)
        self.dec1 = _ConvBlock3D(bw + bw, bw)                # up(bw)   + skip1(bw)
        # Output head
        self.out_conv = nn.Sequential(
            nn.Conv3d(bw, 1, kernel_size=1),
            nn.Sigmoid() if sigmoid else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))
        s4 = self.enc4(self.pool3(s3))
        b = self.bottleneck(self.pool4(s4))
        d4 = self.dec4(torch.cat([self.up4(b), s4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), s3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), s2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), s1], dim=1))
        return self.out_conv(d1)


# ---------------------------------------------------------------------------
# Augmentation helpers
# ---------------------------------------------------------------------------

def _rand_patch_size3(D: int, H: int, W: int, lo: float, hi: float) -> tuple[int, int, int]:
    pd = random.randint(max(4, int(lo * D)), max(5, int(hi * D)))
    ph = random.randint(max(4, int(lo * H)), max(5, int(hi * H)))
    pw = random.randint(max(4, int(lo * W)), max(5, int(hi * W)))
    return pd, ph, pw


def _rand_corner3(D_max: int, H_max: int, W_max: int) -> tuple[int, int, int]:
    return (
        random.randint(0, max(0, D_max)),
        random.randint(0, max(0, H_max)),
        random.randint(0, max(0, W_max)),
    )


def _rand_corner_in_head(x: torch.Tensor, pd: int, ph: int, pw: int) -> tuple[int, int, int]:
    """Corner of a (pd, ph, pw) patch centred on a random filled foreground voxel of ``x`` (C, D, H, W).

    Uniform if ``x`` has no foreground voxel.
    """
    D, H, W = x.shape[-3:]
    fg = (x > 0).any(dim=0)
    fg_np = fg.detach().cpu().numpy()
    head = (torch.from_numpy(ndimage.binary_fill_holes(fg_np)).to(x.device) if fg_np.any() else fg).nonzero()
    if len(head) == 0:
        return _rand_corner3(D - pd, H - ph, W - pw)
    cd, ch, cw = head[random.randrange(len(head))].tolist()
    return min(max(cd - pd // 2, 0), D - pd), min(max(ch - ph // 2, 0), H - ph), min(max(cw - pw // 2, 0), W - pw)


def _cosine_blend_mask(pd: int, ph: int, pw: int, device: torch.device) -> torch.Tensor:
    """Smooth 3D blend weight: 1 at patch centre, 0 at edges (sin^2, a raised-cosine window).

    Approximates Poisson seamless-cloning boundary conditions in 3D.
    Returns shape (1, pd, ph, pw).
    """
    def taper(n: int) -> torch.Tensor:
        # sin^2 is 0 at both ends; the former (1 - cos t) / 2 was a one-sided ramp with a hard edge at full weight
        return torch.sin(torch.linspace(0.0, torch.pi, n, device=device)) ** 2

    td = taper(pd).view(pd, 1, 1)
    th = taper(ph).view(1, ph, 1)
    tw = taper(pw).view(1, 1, pw)
    return (td * th * tw).unsqueeze(0)  # (1, pd, ph, pw)


# ---------------------------------------------------------------------------
# Per-method augmentation functions  (x: B,C,D,H,W float in [0,1])
# ---------------------------------------------------------------------------

def _augment_cutpaste(x: torch.Tensor, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """CutPaste: paste a patch from the same volume at a shifted location."""
    del src  # CutPaste pastes from the volume itself
    B, _C, D, H, W = x.shape
    aug = x.clone()
    label = torch.zeros(B, 1, D, H, W, device=x.device)
    for b in range(B):
        pd, ph, pw = _rand_patch_size3(D, H, W, lo=0.1, hi=0.3)
        d0s, h0s, w0s = _rand_corner_in_head(x[b], pd, ph, pw)
        d0d, h0d, w0d = _rand_corner_in_head(x[b], pd, ph, pw)
        patch = x[b, :, d0s:d0s + pd, h0s:h0s + ph, w0s:w0s + pw].clone()
        orig = x[b, :, d0d:d0d + pd, h0d:h0d + ph, w0d:w0d + pw]
        aug[b, :, d0d:d0d + pd, h0d:h0d + ph, w0d:w0d + pw] = patch
        # Binary label: voxels where intensity actually changed
        changed = ((patch - orig).abs().amax(dim=0, keepdim=True) > (1.0 / 255)).float()
        label[b, :, d0d:d0d + pd, h0d:h0d + ph, w0d:w0d + pw] = changed
    return aug, label


def _augment_fpi(x: torch.Tensor, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FPI: linearly blend a patch from a different volume (``src``) at the same position."""
    B, _C, D, H, W = x.shape
    aug = x.clone()
    label = torch.zeros(B, 1, D, H, W, device=x.device)
    alpha = random.uniform(0.05, 0.95)
    for b in range(B):
        pd, ph, pw = _rand_patch_size3(D, H, W, lo=0.05, hi=0.2)
        d0, h0, w0 = _rand_corner_in_head(x[b], pd, ph, pw)
        dest_orig = x[b, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw]
        src_patch = src[b, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw]
        blended = (1.0 - alpha) * dest_orig + alpha * src_patch
        aug[b, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] = blended
        # Continuous label: alpha where image changed
        changed = ((blended - dest_orig).abs().amax(dim=0, keepdim=True) > (1.0 / 255)).float()
        label[b, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] = changed * alpha
    return aug, label


def _augment_pii(x: torch.Tensor, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PII: smooth-boundary blend from a different volume (``src``) at the same position (3D Poisson approximation).

    As MedIAnomaly's FPI-Poisson setting: no shift, continuous blended label.
    """
    B, _C, D, H, W = x.shape
    aug = x.clone()
    label = torch.zeros(B, 1, D, H, W, device=x.device)
    alpha = random.uniform(0.05, 0.95)
    for b in range(B):
        pd, ph, pw = _rand_patch_size3(D, H, W, lo=0.05, hi=0.2)
        d0, h0, w0 = _rand_corner_in_head(x[b], pd, ph, pw)
        dest_orig = x[b, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw]
        src_patch = src[b, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw]
        blend = _cosine_blend_mask(pd, ph, pw, x.device)  # smooth taper at edges
        blended = (1.0 - alpha * blend) * dest_orig + alpha * blend * src_patch
        aug[b, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] = blended
        changed = ((blended - dest_orig).abs().amax(dim=0, keepdim=True) > (1.0 / 255)).float()
        label[b, :, d0:d0 + pd, h0:h0 + ph, w0:w0 + pw] = changed * alpha * blend
    return aug, label


def _augment_nsa(x: torch.Tensor, src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """NSA: smooth blend of a patch from a different volume (``src``), shifted and resized; logistic-intensity label."""
    B, _C, D, H, W = x.shape
    aug = x.clone()
    label = torch.zeros(B, 1, D, H, W, device=x.device)
    for b in range(B):
        pd, ph, pw = _rand_patch_size3(D, H, W, lo=0.05, hi=0.3)
        # Random resize of source patch
        scale = float(torch.FloatTensor(1).normal_(1.0, 0.5).clamp(0.7, 1.3))
        pd2 = max(4, min(D - 2, round(pd * scale)))
        ph2 = max(4, min(H - 2, round(ph * scale)))
        pw2 = max(4, min(W - 2, round(pw * scale)))
        d0s, h0s, w0s = _rand_corner_in_head(src[b], pd, ph, pw)
        d0d, h0d, w0d = _rand_corner_in_head(x[b], pd2, ph2, pw2)
        src_patch = src[b:b + 1, :, d0s:d0s + pd, h0s:h0s + ph, w0s:w0s + pw]
        # Resize to target dimensions
        src_patch = F.interpolate(src_patch, size=(pd2, ph2, pw2), mode="trilinear", align_corners=False)[0]
        dest_orig = x[b, :, d0d:d0d + pd2, h0d:h0d + ph2, w0d:w0d + pw2]
        blend = _cosine_blend_mask(pd2, ph2, pw2, x.device)
        blended = (1.0 - blend) * dest_orig + blend * src_patch
        aug[b, :, d0d:d0d + pd2, h0d:h0d + ph2, w0d:w0d + pw2] = blended
        # Logistic-intensity label where the image changed, MedIAnomaly's medical (k, x0) = (1/2, 4) per uint8 level
        diff = (blended - dest_orig).abs().amax(dim=0, keepdim=True)
        k, x0 = 0.5 * 255, 4.0 / 255
        lbl = (diff > 1.0 / 255).float() / (1.0 + torch.exp(-k * (diff - x0)))
        label[b, :, d0d:d0d + pd2, h0d:h0d + ph2, w0d:w0d + pw2] = lbl
    return aug, label


# ---------------------------------------------------------------------------
# Top-level torch model
# ---------------------------------------------------------------------------

_AUG_TYPES = ("cutpaste", "fpi", "pii", "nsa")
_AUG_FNS = {
    "cutpaste": _augment_cutpaste,
    "fpi": _augment_fpi,
    "pii": _augment_pii,
    "nsa": _augment_nsa,
}


class SelfSupADModel(nn.Module):
    """3D Self-Supervised Anomaly Detection model.

    Wraps a 3D U-Net with a chosen synthetic augmentation strategy.

    Args:
        in_channels: Input channels. Defaults to 1.
        base_width: U-Net base channel width. Defaults to 16.
        aug_type: Augmentation strategy — "cutpaste", "fpi", "pii", or "nsa".
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_width: int = 16,
        aug_type: str = "cutpaste",
    ) -> None:
        super().__init__()
        if aug_type not in _AUG_TYPES:
            msg = f"aug_type must be one of {_AUG_TYPES}, got {aug_type!r}"
            raise ValueError(msg)
        self.aug_type = aug_type
        self._aug_fn = _AUG_FNS[aug_type]
        self.unet = UNet3D(in_channels=in_channels, base_width=base_width, sigmoid=False)
        self._prev: torch.Tensor | None = None  # previous training batch: the foreign source of FPI/PII/NSA

    def forward(self, x: torch.Tensor) -> torch.Tensor | InferenceBatch:
        if self.training:
            # Foreign source = the previous training batch, as MedIAnomaly's prev_idx. A permutation within the batch
            # is the volume itself at batch size 1 (FPI then changed nothing). First step: the mirrored volume.
            src = self._prev if self._prev is not None and self._prev.shape == x.shape else x.flip(-1)
            self._prev = x.detach()
            if random.random() < 0.2:
                aug = x
                label = torch.zeros(x.shape[0], 1, *x.shape[2:], device=x.device, dtype=x.dtype)
            else:
                aug, label = self._aug_fn(x, src)
            logits = self.unet(aug)
            return F.binary_cross_entropy_with_logits(
                logits,
                label.to(dtype=logits.dtype),
                pos_weight=torch.tensor(10.0, device=x.device, dtype=logits.dtype),
            )

        anomaly_map = torch.sigmoid(self.unet(x))
        flat = anomaly_map.flatten(start_dim=1)
        k = max(1, int(flat.shape[1] * 0.01))
        pred_score = flat.topk(k, dim=1).values.mean(dim=1)
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)
