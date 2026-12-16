from __future__ import annotations

import torch.nn as nn

from .pretrained_loading import maybe_load_pretrained_image_encoder
from .primus_encoder import Primus
from .residual_unet_encoder import ResidualEncoderUNet


def build_image_encoder(image_config) -> nn.Module:
    """Build an image encoder based on config name."""
    encoder_name = str(getattr(image_config, "name", "primus")).lower()

    if encoder_name == "primus":
        model = Primus(
            input_channels=image_config.input_channels,
            output_channels=image_config.output_channels,
            patch_embed_size=image_config.patch_embed_size,
            input_shape=image_config.input_shape,
            eva_depth=image_config.eva_depth,
            drop_path_rate=image_config.drop_path_rate,
            patch_drop_rate=image_config.patch_drop_rate,
            init_values=getattr(image_config, "init_values", 0.1),
            scale_attn_inner=getattr(image_config, "scale_attn_inner", True),
        )
        return maybe_load_pretrained_image_encoder(model, image_config)

    if encoder_name in {"residual_unet", "residual_encoder_unet"}:
        model = ResidualEncoderUNet(
            input_channels=image_config.input_channels,
            n_stages=image_config.n_stages,
            features_per_stage=image_config.features_per_stage,
            conv_op=nn.Conv3d,
            kernel_sizes=image_config.kernel_sizes,
            strides=image_config.strides,
            n_blocks_per_stage=image_config.n_blocks_per_stage,
            num_classes=image_config.output_channels,
            n_conv_per_stage_decoder=image_config.n_conv_per_stage_decoder,
            conv_bias=getattr(image_config, "conv_bias", False),
            norm_op=nn.InstanceNorm3d,
            norm_op_kwargs=getattr(image_config, "norm_op_kwargs", {"eps": 1e-5, "affine": True}),
            dropout_op=None,
            dropout_op_kwargs={},
            nonlin=nn.LeakyReLU,
            nonlin_kwargs=getattr(image_config, "nonlin_kwargs", {"negative_slope": 1e-2, "inplace": True}),
            dec_layer_zdim=image_config.output_channels,
            dec_down_sample_factor=getattr(image_config, "dec_down_sample_factor", 2),
            features_to_last_dim=getattr(image_config, "features_to_last_dim", True),
        )
        return maybe_load_pretrained_image_encoder(model, image_config)

    raise ValueError(f"Unknown image encoder '{encoder_name}'. Supported values are: primus, residual_unet")


__all__ = ["Primus", "ResidualEncoderUNet", "build_image_encoder"]
