# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Factory function for building medical image encoders.

This module provides a factory function to construct medical image encoders
based on configuration.
"""

from typing import Any

import torch

from .base import MedicalImageEncoder
from .primus_adapter import PrimusAdapter
from .resenc_adapter import ResEncLAdapter, ResidualEncoderUNetAdapter
from .spectre_adapter import SPECTRE_BACKBONE_URL, SpectreAdapter


class _ChannelConcatEncoder(MedicalImageEncoder):
    """Run a 1-channel medical encoder independently per input channel and concatenate features along dim=1."""

    def __init__(self, inner: MedicalImageEncoder, input_channels: int) -> None:
        super().__init__(
            input_channels=input_channels,
            output_channels=inner.output_channels * input_channels,
            spatial_dims=inner.spatial_dims,
            depth=inner.depth,
        )
        self.inner = inner
        self.out_dims = [d * input_channels for d in inner.out_dims]
        if hasattr(inner, "layer_channels"):
            self.layer_channels = {k: v * input_channels for k, v in inner.layer_channels.items()}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        per_ch = [self.inner.forward_dict(x[:, c : c + 1]) for c in range(x.shape[1])]
        out = {k: torch.cat([f[k] for f in per_ch], dim=1) for k in per_ch[0]}
        return self._apply_feature_scale(out)

    def forward_dict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.forward(x)


def build_medical_encoder(config: Any) -> MedicalImageEncoder:
    """Build a medical image encoder based on configuration.

    Args:
        config: Configuration object with the following attributes:
            - name (str): Encoder name ("primus", "residual_unet" or "spectre")
            - input_channels (int): Number of input channels
            - output_channels (int): Embedding dimension
            - For primus:
                - input_shape (tuple): Input volume shape the encoder is built for
                - pretrained_path (str): nnssl checkpoint (architecture is read from it)
                - block_indices (tuple): EVA blocks returned as layer1..n
                - embed_dim, patch_embed_size, eva_depth, eva_numheads: architecture without checkpoint
            - For spectre:
                - pretrained_path (str): backbone checkpoint (default: published SPECTRE ViT-L)
                - block_indices (tuple), crop_size (tuple)
            - For residual_unet:
                - n_stages (int): Number of encoder stages
                - features_per_stage (list): Features per stage
                - kernel_sizes (list): Kernel sizes
                - strides (list): Strides
                - n_blocks_per_stage (int): Blocks per stage
                - n_conv_per_stage_decoder (int): Decoder convs per stage

    Returns:
        MedicalImageEncoder: Configured encoder instance.

    Raises:
        ValueError: If encoder name is unknown.

    Example:
        >>> from omegaconf import OmegaConf
        >>> config = OmegaConf.create({
        ...     "name": "primus",
        ...     "input_channels": 1,
        ...     "input_shape": [128, 128, 128],
        ...     "pretrained_path": "/path/to/small_primus.pth",
        ... })
        >>> encoder = build_medical_encoder(config)
        >>> encoder
        PrimusAdapter(...)
    """
    encoder_name = str(getattr(config, "name", "primus")).lower()
    concat_ch = int(config.input_channels) if (str(getattr(config, "channel_fusion", "stem")) == "concat" and int(config.input_channels) > 1) else 0
    in_ch = 1 if concat_ch else int(config.input_channels)

    if encoder_name == "primus":
        enc: MedicalImageEncoder = PrimusAdapter(
            input_channels=in_ch,
            input_shape=tuple(getattr(config, "input_shape", (128, 128, 128))),
            pretrained_path=getattr(config, "pretrained_path", None),
            block_indices=getattr(config, "block_indices", None),
            embed_dim=getattr(config, "embed_dim", 864),
            patch_embed_size=tuple(getattr(config, "patch_embed_size", (8, 8, 8))),
            eva_depth=getattr(config, "eva_depth", 16),
            eva_numheads=getattr(config, "eva_numheads", 12),
            transpose_zyx=getattr(config, "transpose_zyx", False),
        )
    elif encoder_name in ("residual_unet", "residual_encoder_unet"):
        enc = ResidualEncoderUNetAdapter(
            input_channels=in_ch,
            n_stages=config.n_stages,
            features_per_stage=config.features_per_stage,
            kernel_sizes=config.kernel_sizes,
            strides=config.strides,
            n_blocks_per_stage=config.n_blocks_per_stage,
            n_conv_per_stage_decoder=config.n_conv_per_stage_decoder,
            dec_layer_zdim=config.output_channels,
            pretrained_path=getattr(config, "pretrained_path", None),
            aggregation=getattr(config, "aggregation", "none"),
        )
    elif encoder_name == "resencl":  # pretrained ResEnc-L (nnssl), architecture from the checkpoint
        enc = ResEncLAdapter(
            input_channels=in_ch,
            pretrained_path=getattr(config, "pretrained_path", None),
            transpose_zyx=getattr(config, "transpose_zyx", False),
        )
    elif encoder_name == "spectre":
        enc = SpectreAdapter(
            input_channels=in_ch,
            pretrained_path=getattr(config, "pretrained_path", SPECTRE_BACKBONE_URL),
            block_indices=tuple(getattr(config, "block_indices", (7, 15, 23))),
            crop_size=tuple(getattr(config, "crop_size", (128, 128, 64))),
            z_overlap=getattr(config, "z_overlap", 0),
        )
    else:
        msg = f"Unknown encoder '{encoder_name}'. Supported values: primus, residual_unet, resencl, spectre"
        raise ValueError(msg)

    if concat_ch:
        enc = _ChannelConcatEncoder(enc, input_channels=concat_ch)
    if scale := getattr(config, "feature_scale", None):
        enc.set_feature_scale(scale)
    return enc
