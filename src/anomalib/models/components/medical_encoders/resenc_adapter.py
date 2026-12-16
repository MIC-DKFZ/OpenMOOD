# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Adapter for ResidualEncoderUNet 3D encoder.

This module provides an adapter that wraps the ResidualEncoderUNet 3D medical
imaging encoder (with UNet decoder) to work with the anomalib model interface.
"""

from typing import Any

import torch
from torch import nn

from .base import MedicalImageEncoder


class ResidualEncoderUNetAdapter(MedicalImageEncoder):
    """Adapter for ResidualEncoderUNet 3D encoder-decoder.

    ResidualEncoderUNet is a 3D encoder-decoder architecture commonly used in
    medical image segmentation. This adapter makes it compatible with the
    anomalib model interface by:

    1. Processing 3D input volumes ``(B, C, D, H, W)``
    2. Extracting multi-level encoder features or decoder output
    3. Returning a dictionary format compatible with existing anomalib models

    Args:
        input_channels (int): Number of input channels (e.g., 1 for CT/MRI).
        n_stages (int): Number of stages in the encoder.
        features_per_stage (list[int]): Features per stage.
        kernel_sizes (list[list[int]]): Kernel sizes for each stage.
        strides (list[list[int]]): Strides for each stage.
        n_blocks_per_stage (int | list[int]): Number of blocks per stage.
        n_conv_per_stage_decoder (int | list[int]): Number of convolutions in decoder.
        dec_layer_zdim (int, optional): Decoder output dimension. Defaults to 512.
        pretrained_path (str | None, optional): Path to pretrained checkpoint.
        aggregation (str, optional): Aggregation method ("mean", "max", "attention").
            Defaults to "none".

    Example:
        >>> import torch
        >>> from anomalib.models.components.medical_encoders import ResidualEncoderUNetAdapter
        >>> encoder = ResidualEncoderUNetAdapter(
        ...     input_channels=1,
        ...     n_stages=6,
        ...     features_per_stage=[32, 64, 128, 256, 512, 512],
        ...     kernel_sizes=[[3, 3, 3]] * 6,
        ...     strides=[[1, 2, 2]] * 6,
        ...     n_blocks_per_stage=2,
        ...     n_conv_per_stage_decoder=2,
        ... )
        >>> volume = torch.randn(2, 1, 16, 64, 64)
        >>> features = encoder(volume)
        >>> features["layer0"].shape
        torch.Size([8192, 512])
    """

    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: list[int],
        kernel_sizes: list[list[int]],
        strides: list[list[int]],
        n_blocks_per_stage: int | list[int],
        n_conv_per_stage_decoder: int | list[int],
        dec_layer_zdim: int = 512,
        pretrained_path: str | None = None,
        aggregation: str = "none",
        **kwargs: Any,
    ) -> None:
        super().__init__(input_channels=input_channels, output_channels=dec_layer_zdim, spatial_dims=3)

        self.aggregation = aggregation
        self.n_stages = n_stages
        self.features_per_stage = features_per_stage

        self._build_encoder(
            input_channels=input_channels,
            n_stages=n_stages,
            features_per_stage=features_per_stage,
            kernel_sizes=kernel_sizes,
            strides=strides,
            n_blocks_per_stage=n_blocks_per_stage,
            dec_layer_zdim=dec_layer_zdim,
            kwargs=kwargs,
        )

        if pretrained_path is not None:
            self._load_pretrained(pretrained_path, kwargs)

        self._feature_dim = dec_layer_zdim

    def _build_encoder(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: list[int],
        kernel_sizes: list[list[int]],
        strides: list[list[int]],
        n_blocks_per_stage: int | list[int],
        dec_layer_zdim: int,
        kwargs: dict[str, Any],
    ) -> None:
        """Build the underlying encoder network."""
        from ._vendored_models import ResidualEncoderUNet as ResEncUNet

        self.encoder = ResEncUNet(
            input_channels=input_channels,
            n_stages=n_stages,
            features_per_stage=features_per_stage,
            conv_op=nn.Conv3d,
            kernel_sizes=kernel_sizes,
            strides=strides,
            n_blocks_per_stage=n_blocks_per_stage,
            num_classes=dec_layer_zdim,
            n_conv_per_stage_decoder=kwargs.get("n_conv_per_stage_decoder", 2),
            conv_bias=kwargs.get("conv_bias", False),
            norm_op=nn.InstanceNorm3d,
            norm_op_kwargs=kwargs.get("norm_op_kwargs", {"eps": 1e-5, "affine": True}),
            dropout_op=None,
            dropout_op_kwargs={},
            nonlin=nn.LeakyReLU,
            nonlin_kwargs=kwargs.get("nonlin_kwargs", {"negative_slope": 1e-2, "inplace": True}),
            dec_layer_zdim=dec_layer_zdim,
            dec_down_sample_factor=kwargs.get("dec_down_sample_factor", 2),
            features_to_last_dim=True,
        )

    def _get_encoder_skips(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Get multi-level features from encoder stages.

        Args:
            x: Input tensor of shape (B, C, D, H, W)

        Returns:
            List of feature tensors from each stage, shape (B, C, D, H, W) each
        """
        encoder = self.encoder.encoder
        if encoder.stem is not None:
            x = encoder.stem(x)

        skips = []
        for stage in encoder.stages:
            x = stage(x)
            skips.append(x)

        return skips

    def _load_pretrained(self, pretrained_path: str, kwargs: dict[str, Any]) -> None:
        """Load pretrained weights.

        Args:
            pretrained_path (str): Path to pretrained checkpoint.
            kwargs (dict): Additional keyword arguments from __init__.
        """
        if hasattr(self.encoder, "load_pretrained_weights_dynamic"):
            self.encoder.load_pretrained_weights_dynamic(
                network=self.encoder,
                pretrained_weights_path=pretrained_path,
                pt_input_channels=3,
                downstream_input_channels=self.input_channels,
                pt_input_patchsize=kwargs.get("patch_size", 64),
                downstream_input_patchsize=kwargs.get("patch_size", 64),
                pt_key_to_encoder="encoder.stages",
                pt_key_to_stem="encoder.stem",
                pt_keys_to_in_proj=("encoder.stem.convs.0.conv", "encoder.stem.convs.0.all_modules.0"),
                pt_key_to_lpe="",
                target_kernel_sizes=self.encoder.encoder.kernel_sizes,
                target_n_stages=len(self.encoder.encoder.output_channels),
            )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract features from 3D volumetric input.

        Args:
            x (torch.Tensor): Input volume of shape ``(B, C, D, H, W)``.

        Returns:
            dict[str, torch.Tensor]: Dictionary containing features from
                requested layers. For multi-layer output (layer1, layer2, layer3):
                each feature is reshaped to (B*D*H*W, C). For single-layer output:
                flattened to (B*D*H*W, C).
        """
        if self.aggregation == "none":
            decoder_output = self.encoder(x)
            batch_size, d, h, w, c = decoder_output.shape
            decoder_output = decoder_output.reshape(batch_size * d * h * w, c)
            return self._apply_feature_scale({"layer0": decoder_output})

        skips = self._get_encoder_skips(x)

        features = {}
        if self.n_stages >= 4:
            layer_indices = {"layer1": 1, "layer2": 2, "layer3": 3}
        elif self.n_stages == 3:
            layer_indices = {"layer1": 0, "layer2": 1, "layer3": 2}
        else:
            layer_indices = {"layer1": 0, "layer2": 1}

        for layer_name, idx in layer_indices.items():
            if idx < len(skips):
                features[layer_name] = skips[idx]

        return self._apply_feature_scale(features)

    def forward_dict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract features and return in dict format.

        Args:
            x (torch.Tensor): Input volume of shape (B, C, D, H, W).

        Returns:
            dict[str, torch.Tensor]: Dictionary mapping layer names to features.
        """
        return self.forward(x)

    def forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        """Process 2D input slices.

        Args:
            x (torch.Tensor): Input of shape ``(B, C, H, W)``.

        Returns:
            torch.Tensor: Features of shape ``(B, H, W, embed_dim)``.
        """
        batch_size, channels, height, width = x.shape

        x_3d = x.unsqueeze(2)
        dummy_depth = self.input_shape[0] if hasattr(self, "input_shape") else 16
        x_3d = torch.nn.functional.pad(x_3d, (0, 0, 0, 0, 0, max(0, dummy_depth - 1), 0, 0))
        x_3d = x_3d[:, :, :dummy_depth, :, :]

        features = self.encoder(x_3d)
        return features[:, :height, :width, :]

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Get the output shape for a given input shape.

        Args:
            input_shape (tuple[int, ...]): Input shape ``(C, D, H, W)``.

        Returns:
            tuple[int, ...]: Output shape ``(self.output_channels,)``.
        """
        return (self.output_channels,)


# nnssl's "ResEncL" preset (nnU-Net's ResEnc-L encoder); checkpoints that name the preset carry no architecture kwargs
RESENC_L = {"n_stages": 6, "features_per_stage": [32, 64, 128, 256, 320, 320], "kernel_sizes": [[3, 3, 3]] * 6,
            "strides": [[1, 1, 1]] + [[2, 2, 2]] * 5, "n_blocks_per_stage": [1, 3, 4, 6, 6, 6]}


class ResEncLAdapter(MedicalImageEncoder):
    """Pretrained residual encoder of nnU-Net's ResEnc-L (nnssl MAE checkpoint, e.g. ``small_resencL.pth``).

    A CNN, so it returns a feature pyramid like the 2D backbones the methods were designed for: ``layer1`` ..
    ``layer4`` are the stages at strides 4, 8, 16 and 32 (the strides of WideResNet's layer1-4), ``layer0`` is
    ``layer3``. Inputs are z-scored per volume, as in nnssl's pretraining. The architecture comes from the
    checkpoint's plan (or the ResEnc-L preset it names) and the encoder weights are loaded strictly.

    Args:
        input_channels: Input channels (1 for the published checkpoints).
        pretrained_path: nnssl checkpoint. ``None`` builds a randomly initialised ResEnc-L encoder.
    """

    STAGE = {"layer1": 2, "layer2": 3, "layer3": 4, "layer4": 5, "layer0": 4}

    def __init__(
        self,
        input_channels: int = 1,
        pretrained_path: str | None = None,
        transpose_zyx: bool = False,
    ) -> None:
        from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder

        arch, weights = RESENC_L, None
        if pretrained_path is not None:
            checkpoint = torch.load(pretrained_path, map_location="cpu", weights_only=True)
            arch = checkpoint["nnssl_adaptation_plan"]["architecture_plans"]["arch_kwargs"] or RESENC_L
            weights = {k.removeprefix("encoder."): v for k, v in checkpoint["network_weights"].items()
                       if k.startswith("encoder.")}
        features = list(arch["features_per_stage"])
        super().__init__(input_channels=input_channels, output_channels=features[self.STAGE["layer0"]])
        self.transpose_zyx = bool(transpose_zyx)
        self.encoder = ResidualEncoder(
            input_channels, arch["n_stages"], features, nn.Conv3d, arch["kernel_sizes"], arch["strides"],
            arch["n_blocks_per_stage"], conv_bias=True, norm_op=nn.InstanceNorm3d,
            norm_op_kwargs={"eps": 1e-5, "affine": True}, nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True},
            return_skips=True,
        )
        if weights is not None:
            if input_channels > 1:
                for k, v in list(weights.items()):
                    if k.startswith("stem.") and v.ndim == 5 and v.shape[1] == 1:
                        weights[k] = v.repeat(1, input_channels, 1, 1, 1) / float(input_channels)
            self.encoder.load_state_dict(weights, strict=True)
        self.layer_channels = {name: features[stage] for name, stage in self.STAGE.items()}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Stage feature maps ``{"layer0", "layer1", ..., "layer4"}`` of ``(B, C, D, H, W)``."""
        if self.transpose_zyx:
            x = x.permute(0, 1, 4, 3, 2)
        dims = tuple(range(1, x.ndim))
        x = (x - x.mean(dim=dims, keepdim=True)) / x.std(dim=dims, keepdim=True).clamp_min(1e-6)  # nnssl z-score
        # Guard stride-32 stage against 1x1x1 spatial collapse (InstanceNorm3d errors on 1-element maps, e.g. 32^3)
        if min(x.shape[2:]) < 64 and not isinstance(self.encoder.stages[-1], nn.Identity):
            h = self.encoder.stem(x) if getattr(self.encoder, "stem", None) is not None else x
            skips = []
            for stg in self.encoder.stages[:-1]:
                h = stg(h)
                skips.append(h)
            if min(h.shape[2:]) >= 4:
                skips.append(self.encoder.stages[-1](h))
            else:
                skips.append(h)
        else:
            skips = self.encoder(x)
        out = {
            name: (skips[stage].permute(0, 1, 4, 3, 2).contiguous() if self.transpose_zyx else skips[stage])
            for name, stage in self.STAGE.items()
        }
        return self._apply_feature_scale(out)

    def forward_dict(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Same as :meth:`forward` (already returns a dict)."""
        return self.forward(x)
