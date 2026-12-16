# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model for SADM 3D.

3D adaptation of "Supervised Anomaly Detection with Diffusion Models" (Behrendt et al., MIDL 2024).
Key innovation: Siamese discriminative network that processes both
  - the residual (reconstruction - input)  [path 1]
  - the (augmented) input                  [path 2]
separately, concatenates multi-scale skip features, then decodes to a voxel-level
anomaly map — giving the model explicit access to both the difference signal and
the original appearance context.

The reconstruction backbone reuses the same VolumetricFeatureExtractor-based
autoencoder as DRAEM3D (encoder_name / encoder_config), so it benefits from
the same pre-trained 3D encoder.
"""

from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from anomalib.data import InferenceBatch


# ---------------------------------------------------------------------------
# Shared building block
# ---------------------------------------------------------------------------

class _ConvBlock3D(nn.Module):
    """Two-layer 3D conv block: Conv-GroupNorm-ReLU × 2 (safe for zero-residual paths at batch size 1)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        ng = max(1, min(8, out_ch))
        while out_ch % ng != 0:
            ng -= 1
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(ng, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(ng, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# ---------------------------------------------------------------------------
# Siamese encoder  (shared weights, called twice per forward)
# ---------------------------------------------------------------------------

class SiameseEncoder3D(nn.Module):
    """Shared 3D encoder for the dual-path Siamese discriminator.

    Processes one input path and returns the bottleneck feature map plus a list
    of intermediate skip features.

    Channel progression (base_width = bw):
        input → bw → bw*2 → bw*4 → bw*8  (bottleneck)

    Skip features are the outputs *before* pooling at each level.

    Args:
        in_channels: Number of input channels (e.g. 1 for single-channel MRI).
        base_width: Base channel width. Defaults to ``32``.
    """

    def __init__(self, in_channels: int = 1, base_width: int = 32) -> None:
        super().__init__()
        bw = base_width
        self.block1 = _ConvBlock3D(in_channels, bw)
        self.pool1 = nn.MaxPool3d(2)
        self.block2 = _ConvBlock3D(bw, bw * 2)
        self.pool2 = nn.MaxPool3d(2)
        self.block3 = _ConvBlock3D(bw * 2, bw * 4)
        self.pool3 = nn.MaxPool3d(2)
        self.block4 = _ConvBlock3D(bw * 4, bw * 8)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Encode input and return (bottleneck, [skip1, skip2, skip3])."""
        s1 = self.block1(x)
        s2 = self.block2(self.pool1(s1))
        s3 = self.block3(self.pool2(s2))
        bot = self.block4(self.pool3(s3))
        return bot, [s1, s2, s3]


# ---------------------------------------------------------------------------
# Siamese decoder  (receives 2× wide skip connections from both paths)
# ---------------------------------------------------------------------------

class SiameseDecoder3D(nn.Module):
    """Decoder for the Siamese discriminator.

    Expects skip connections that are *twice* as wide as normal (because they
    are the result of concatenating features from two encoder paths).

    Args:
        base_width: Base channel width. Must match the encoder. Defaults to ``32``.
    """

    def __init__(self, base_width: int = 32) -> None:
        super().__init__()
        bw = base_width

        # Bottleneck has 2*bw*8 channels (both paths concatenated).
        self.reduce_bot = nn.Sequential(
            nn.Conv3d(bw * 16, bw * 4, kernel_size=1, bias=False),
            nn.InstanceNorm3d(bw * 4, affine=True),
            nn.ReLU(inplace=True),
        )
        # After cat with 2*bw*4 skip → total = bw*4 + 2*bw*4 = bw*12
        self.db1 = _ConvBlock3D(bw * 12, bw * 4)

        self.reduce1 = nn.Sequential(
            nn.Conv3d(bw * 4, bw * 2, kernel_size=1, bias=False),
            nn.InstanceNorm3d(bw * 2, affine=True),
            nn.ReLU(inplace=True),
        )
        # After cat with 2*bw*2 skip → total = bw*2 + 2*bw*2 = bw*6
        self.db2 = _ConvBlock3D(bw * 6, bw * 2)

        self.reduce2 = nn.Sequential(
            nn.Conv3d(bw * 2, bw, kernel_size=1, bias=False),
            nn.InstanceNorm3d(bw, affine=True),
            nn.ReLU(inplace=True),
        )
        # After cat with 2*bw skip → total = bw + 2*bw = bw*3
        self.db3 = _ConvBlock3D(bw * 3, bw)

        self.fin_out = nn.Conv3d(bw, 1, kernel_size=1)

    @staticmethod
    def _up(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=target.shape[2:], mode="trilinear", align_corners=False)

    def forward(
        self,
        bottleneck: torch.Tensor,
        skips: list[torch.Tensor],
    ) -> torch.Tensor:
        """Decode to full-resolution anomaly logits.

        Args:
            bottleneck: Concatenated bottleneck (B, 2*bw*8, D', H', W').
            skips: [skip1, skip2, skip3], each concatenated across both paths.
        """
        skip1, skip2, skip3 = skips

        x = self._up(self.reduce_bot(bottleneck), skip3)
        x = self.db1(torch.cat([x, skip3], dim=1))

        x = self._up(self.reduce1(x), skip2)
        x = self.db2(torch.cat([x, skip2], dim=1))

        x = self._up(self.reduce2(x), skip1)
        x = self.db3(torch.cat([x, skip1], dim=1))

        return self.fin_out(x)


# ---------------------------------------------------------------------------
# Siamese discriminative sub-network
# ---------------------------------------------------------------------------

class SiameseDiscriminativeSubNetwork3D(nn.Module):
    """Siamese 3D segmentation network for anomaly discrimination.

    Replicates the SegUnet dual-path design from the original SADM paper in 3D:

    1. Compute residual  = reconstruction − (augmented) input
    2. Pass residual through the shared encoder  → (bot1, [s1_1, s1_2, s1_3])
    3. Pass input        through the shared encoder  → (bot2, [s2_1, s2_2, s2_3])
    4. Concatenate at every level: bottleneck and all skips
    5. Decode to full-resolution single-channel logit map (B, 1, D, H, W)

    Args:
        in_channels: Input channels (1 for single-channel MRI). Defaults to ``1``.
        base_width: Base channel width. Defaults to ``32``.
    """

    def __init__(self, in_channels: int = 1, base_width: int = 32) -> None:
        super().__init__()
        self.encoder = SiameseEncoder3D(in_channels, base_width)
        self.decoder = SiameseDecoder3D(base_width)

    def forward(self, input_vol: torch.Tensor, reconstruction: torch.Tensor) -> torch.Tensor:
        """Return per-voxel anomaly logits (B, 1, D, H, W).

        Args:
            input_vol: (Augmented) input volume (B, C, D, H, W).
            reconstruction: Reconstructed pseudo-healthy volume (B, C, D, H, W).
        """
        # Use absolute residual so the discriminator sees anomaly magnitude
        # regardless of whether reconstruction over- or under-estimates the input.
        residual = (reconstruction - input_vol).abs()

        bot1, skips1 = self.encoder(residual)
        bot2, skips2 = self.encoder(input_vol)

        combined_bot = torch.cat([bot1, bot2], dim=1)
        combined_skips = [torch.cat([s1, s2], dim=1) for s1, s2 in zip(skips1, skips2)]

        return self.decoder(combined_bot, combined_skips)


# ---------------------------------------------------------------------------
# Main SADM model
# ---------------------------------------------------------------------------

class SadmModel(nn.Module):
    """SADM 3D model combining reconstruction and Siamese anomaly segmentation.

    Architecture:
    - Reconstruction network: VolumetricFeatureExtractor-based 3D autoencoder
      (same as DRAEM3D), learns to map augmented → clean input.
    - Siamese discriminative network: dual-path encoder-decoder that takes
      (reconstruction, augmented_input) and predicts a voxel-level anomaly map.

    During training the model receives *augmented* images and synthetic masks; the
    segmentation loss sees a detached reconstruction, so each network has its own loss.
    During inference the Siamese network's sigmoid output is the anomaly map.

    Args:
        in_channels: Number of input channels. Defaults to ``1``.
        base_width: Base width for the Siamese discriminator. Defaults to ``32``.
        encoder_name: Name of the 3D volumetric encoder for the reconstruction
            network (e.g. ``"residual_unet"``). Defaults to ``"residual_unet"``.
        encoder_config: Configuration dict passed to :class:`VolumetricFeatureExtractor`.
            Defaults to ``None``.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_width: int = 32,
        encoder_name: str = "residual_unet",
        encoder_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        from anomalib.models.image.draem.torch_model import ReconstructiveSubNetwork3D

        self.reconstructive = ReconstructiveSubNetwork3D(
            in_channels=in_channels,
            out_channels=in_channels,
            base_width=base_width,
            encoder_name=encoder_name,
            encoder_config=encoder_config,
        )
        self.discriminative = SiameseDiscriminativeSubNetwork3D(
            in_channels=in_channels,
            base_width=base_width,
        )

    def forward(
        self,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | InferenceBatch:
        """Forward pass.

        Args:
            batch: Input volume(s) of shape ``(B, C, D, H, W)``.
                During training this is the *augmented* image.

        Returns:
            Training: ``(reconstruction, seg_logits)`` both shape ``(B, *, D, H, W)``.
            Inference: :class:`InferenceBatch` with ``anomaly_map`` (B,1,D,H,W), the segmentation
                probability, and ``pred_score`` (B,), its maximum after an 11^3 mean filter.
        """
        reconstruction = self.reconstructive(batch)
        # detached: the segmentation loss must not train the reconstruction network (the original SADM trains its
        # reconstruction model first and keeps it fixed); the reconstruction learns from its own MSE term only
        seg_logits = self.discriminative(batch, reconstruction.detach())

        if self.training:
            return reconstruction, seg_logits

        # as in the original SADM, the segmentation network's per-voxel probability is the anomaly map; the volume
        # score is its maximum after an 11^3 mean filter (the rule of DRAEM3D and DSR3D)
        anomaly_map = torch.sigmoid(seg_logits)
        smoothed = F.avg_pool3d(anomaly_map, kernel_size=11, stride=1, padding=5, count_include_pad=False)
        return InferenceBatch(pred_score=smoothed.amax(dim=(1, 2, 3, 4)), anomaly_map=anomaly_map)
