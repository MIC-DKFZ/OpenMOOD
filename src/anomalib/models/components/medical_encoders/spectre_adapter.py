# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Adapter for the pretrained SPECTRE 3D ViT (cclaess/SPECTRE, CT foundation model).

SPECTRE's ViT-Large was pretrained on ``128 x 128 x 64`` CT crops whose array axes are in
RAS order and whose intensities are HU-windowed ``[-1000, 1000] -> [0, 1]``. Patch size is
``(16, 16, 8)``, so a crop becomes an ``8 x 8 x 8`` token grid.
"""

import torch

from .base import MedicalImageEncoder

SPECTRE_BACKBONE_URL = (
    "https://huggingface.co/cclaess/SPECTRE/resolve/main/spectre_backbone_vit_large_patch16_128.pt?download=true"
)


class SpectreAdapter(MedicalImageEncoder):
    """SPECTRE ViT-Large backbone returning dense per-token feature maps.

    The input volume is cut into ``crop_size`` crops (the pretraining crop, so the RoPE
    coordinates match pretraining), the crops go through the ViT in one batch, and the patch
    tokens are stitched back into one map. An axis that is not a multiple of its crop size is
    kept whole.

    Args:
        input_channels: Must be 1 (SPECTRE is single-channel).
        pretrained_path: Backbone checkpoint path or URL. ``None`` gives random init.
        block_indices: Transformer blocks (0-23) returned as ``layer1``, ``layer2``, ...;
            ``layer0`` is the last one. Defaults to ``(7, 15, 23)``.
        crop_size: Crop size along the three input axes. Defaults to ``(128, 128, 64)``.

    Input ``(B, 1, X, Y, Z)`` must have its spatial axes in RAS order and intensities in
    ``[0, 1]`` (values outside are clipped, as in pretraining). Every axis must be a multiple
    of the patch size ``(16, 16, 8)``.

    Output: ``{"layer0", "layer1", ...}`` each ``(B, 1080, X/16, Y/16, Z/8)`` (ViT-L embed dim 1080).
    """

    def __init__(
        self,
        input_channels: int = 1,
        pretrained_path: str | None = SPECTRE_BACKBONE_URL,
        block_indices: tuple[int, ...] = (7, 15, 23),
        crop_size: tuple[int, int, int] = (128, 128, 64),
        z_overlap: int = 0,
    ) -> None:
        if input_channels < 1:
            msg = f"SPECTRE expects >= 1 input channel, got input_channels={input_channels}"
            raise ValueError(msg)
        from spectre.models import vit_large_patch16_128
        from spectre.presets import BACKBONE_KWARGS

        backbone = vit_large_patch16_128(checkpoint_path_or_url=pretrained_path, dynamic_img_size=True, **BACKBONE_KWARGS)
        super().__init__(input_channels=input_channels, output_channels=backbone.embed_dim)
        self.backbone = backbone
        self.block_indices = list(block_indices)
        self.crop_size = tuple(crop_size)
        self.z_overlap = int(z_overlap)
        self.out_dims = [backbone.embed_dim] * len(self.block_indices)

    def _forward_single_channel(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract features from single-channel ``(B, 1, X, Y, Z)`` using tiled or overlapping Z crops."""
        b, c, *size = x.shape
        x_clamped = x.clamp(0, 1)
        crop = [k if s % k == 0 else s for s, k in zip(size, self.crop_size, strict=True)]

        # Overlapping Z-sliding crops when z_overlap > 0 and Z > crop[2] to eliminate the Z=64 midplane seam
        if self.z_overlap > 0 and size[2] > crop[2] and size[0] == crop[0] and size[1] == crop[1]:
            stride_z = max(8, crop[2] - self.z_overlap)
            z_starts = list(range(0, size[2] - crop[2] + 1, stride_z))
            if z_starts[-1] != size[2] - crop[2]:
                z_starts.append(size[2] - crop[2])
            patches = torch.cat([x_clamped[:, :, :, :, z0 : z0 + crop[2]] for z0 in z_starts], dim=0)
            maps = self.backbone.forward_intermediates(
                patches, indices=self.block_indices, norm=True, stop_early=True, intermediates_only=True
            )
            gz_total = size[2] // 8
            gz_crop = crop[2] // 8
            # Raised triangular blend weights inside each crop along token Z so seams blend smoothly
            ramp = torch.linspace(0.1, 1.0, gz_crop // 2, device=x.device, dtype=x.dtype)
            w1d = torch.cat([ramp, ramp.flip(0)])
            if w1d.numel() < gz_crop:
                w1d = torch.cat([w1d, w1d[-1:]])
            features = {}
            for i, m in enumerate(maps):
                e, gx, gy, gz = m.shape[1], m.shape[2], m.shape[3], m.shape[4]
                m_crops = m.reshape(len(z_starts), b, e, gx, gy, gz)
                accum = torch.zeros(b, e, gx, gy, gz_total, device=x.device, dtype=m.dtype)
                w_acc = torch.zeros(1, 1, 1, 1, gz_total, device=x.device, dtype=m.dtype)
                for idx_z, z0 in enumerate(z_starts):
                    tok_z = z0 // 8
                    w_z = torch.ones(gz, device=x.device, dtype=m.dtype)
                    if idx_z > 0 or len(z_starts) > 1:
                        w_z = w1d[:gz].to(m.dtype)
                        if idx_z == 0:
                            w_z[: gz // 2] = 1.0
                        if idx_z == len(z_starts) - 1:
                            w_z[gz // 2 :] = 1.0
                    accum[:, :, :, :, tok_z : tok_z + gz] += m_crops[idx_z] * w_z.view(1, 1, 1, 1, gz)
                    w_acc[:, :, :, :, tok_z : tok_z + gz] += w_z.view(1, 1, 1, 1, gz)
                features[f"layer{i + 1}"] = accum / w_acc.clamp_min(1e-6)
            features["layer0"] = features[f"layer{len(maps)}"]
            return features

        n = [s // k for s, k in zip(size, crop, strict=True)]
        crops = (
            x_clamped.reshape(b, c, n[0], crop[0], n[1], crop[1], n[2], crop[2])
            .permute(0, 2, 4, 6, 1, 3, 5, 7)
            .reshape(-1, c, *crop)
        )
        maps = self.backbone.forward_intermediates(
            crops, indices=self.block_indices, norm=True, stop_early=True, intermediates_only=True
        )
        features = {}
        for i, m in enumerate(maps):
            e, g = m.shape[1], m.shape[2:]
            m = m.reshape(b, n[0], n[1], n[2], e, *g).permute(0, 4, 1, 5, 2, 6, 3, 7)
            features[f"layer{i + 1}"] = m.reshape(b, e, n[0] * g[0], n[1] * g[1], n[2] * g[2])
        features["layer0"] = features[f"layer{len(maps)}"]
        return features

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract per-token feature maps from ``(B, C, X, Y, Z)`` (multi-channel averaged over shared encoder)."""
        b, c = x.shape[:2]
        if c == 1:
            features = self._forward_single_channel(x)
        else:
            x_flat = x.reshape(b * c, 1, *x.shape[2:])
            f_flat = self._forward_single_channel(x_flat)
            features = {k: v.reshape(b, c, *v.shape[1:]).mean(dim=1) for k, v in f_flat.items()}
        return self._apply_feature_scale(features)

    def forward_dict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Same as :meth:`forward` (already returns a dict)."""
        return self.forward(x)
