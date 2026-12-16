# Original Code
# Copyright (c) 2021 VitjanZ
# https://github.com/VitjanZ/DRAEM.
# SPDX-License-Identifier: MIT
#
# Modified
# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model for the DRAEM model implementation.

The DRAEM model consists of two sub-networks:
1. A reconstructive sub-network that learns to reconstruct input images
2. A discriminative sub-network that detects anomalies by comparing original and
   reconstructed images
"""

from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from anomalib.data import InferenceBatch
from anomalib.models.components.layers import SSPCAB


class DraemModel(nn.Module):
    """DRAEM PyTorch model with reconstructive and discriminative sub-networks.

    Args:
        sspcab (bool, optional): Enable SSPCAB training. Defaults to ``False``.
        encoder_name (str | None, optional): Name of 3D encoder for volumetric data.
            Defaults to ``None``.
        input_channels (int, optional): Number of input channels. Defaults to ``3``.
        encoder_config (dict[str, Any] | None, optional): Configuration for 3D encoder.
            Defaults to ``None``.

    Example:
        >>> model = DraemModel(sspcab=True)
        >>> input_tensor = torch.randn(32, 3, 256, 256)
        >>> reconstruction, prediction = model(input_tensor)
    """

    def __init__(
        self,
        sspcab: bool = False,
        encoder_name: str | None = None,
        input_channels: int = 3,
        encoder_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        self.encoder_config = encoder_config or {}
        self.use_3d_encoder = encoder_name is not None

        if self.use_3d_encoder:
            self.reconstructive_subnetwork = ReconstructiveSubNetwork3D(
                in_channels=input_channels,
                out_channels=input_channels,
                base_width=32,
                encoder_name=encoder_name,
                encoder_config=encoder_config,
            )
            self.discriminative_subnetwork = DiscriminativeSubNetwork3D(
                in_channels=input_channels * 2,
                base_width=32,
                out_channels=2,
            )
        else:
            self.reconstructive_subnetwork = ReconstructiveSubNetwork(sspcab=sspcab)
            self.discriminative_subnetwork = DiscriminativeSubNetwork(in_channels=6, out_channels=2)

    def forward(self, batch: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | InferenceBatch:
        """Forward pass through both sub-networks.

        Args:
            batch (torch.Tensor): Input batch of images of shape
                ``(batch_size, channels, height, width)`` or
                ``(batch_size, channels, depth, height, width)`` for 3D

        Returns:
            During training:
                tuple: Tuple containing:
                    - Reconstructed images
                    - Predicted anomaly masks
            During inference:
                InferenceBatch: Contains anomaly map and prediction score

        Example:
            >>> model = DraemModel()
            >>> batch = torch.randn(32, 3, 256, 256)
            >>> reconstruction, prediction = model(batch)  # Training mode
            >>> model.eval()
            >>> output = model(batch)  # Inference mode
            >>> assert isinstance(output, InferenceBatch)
        """
        if self.use_3d_encoder:
            return self._forward_3d(batch)
        return self._forward_2d(batch)

    def _forward_2d(self, batch: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | InferenceBatch:
        """2D forward pass."""
        reconstruction = self.reconstructive_subnetwork(batch)
        concatenated_inputs = torch.cat([batch, reconstruction], axis=1)
        prediction = self.discriminative_subnetwork(concatenated_inputs)
        if self.training:
            return reconstruction, prediction

        anomaly_map = torch.softmax(prediction, dim=1)[:, 1, ...]
        pred_score = torch.amax(anomaly_map, dim=(-2, -1))
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)

    def _forward_3d(self, batch: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | InferenceBatch:
        """3D forward pass for volumetric data."""
        reconstruction = self.reconstructive_subnetwork(batch)
        concatenated_inputs = torch.cat([batch, reconstruction], dim=1)
        prediction = self.discriminative_subnetwork(concatenated_inputs)
        if self.training:
            return reconstruction, prediction

        anomaly_map = torch.softmax(prediction, dim=1)[:, 1, ...]
        # the original's volume score: max of the mean-filtered map (21 px at 256^2, ~8% of the side, i.e. 11 voxels
        # at 128^3), so a few isolated hot voxels do not decide the score; the map itself stays unfiltered
        k = round(min(anomaly_map.shape[-3:]) * 21 / 256) | 1
        averaged = F.avg_pool3d(anomaly_map[:, None], k, stride=1, padding=k // 2, count_include_pad=False)
        pred_score = torch.amax(averaged, dim=(-3, -2, -1))[:, 0]
        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)


class ReconstructiveSubNetwork(nn.Module):
    """Autoencoder model for image reconstruction.

    Args:
        in_channels (int, optional): Number of input channels. Defaults to ``3``.
        out_channels (int, optional): Number of output channels. Defaults to ``3``.
        base_width (int, optional): Base dimensionality of layers. Defaults to
            ``128``.
        sspcab (bool, optional): Enable SSPCAB training. Defaults to ``False``.

    Example:
        >>> subnet = ReconstructiveSubNetwork(in_channels=3, base_width=64)
        >>> input_tensor = torch.randn(32, 3, 256, 256)
        >>> output = subnet(input_tensor)
        >>> output.shape
        torch.Size([32, 3, 256, 256])
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_width: int = 128,
        sspcab: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = EncoderReconstructive(in_channels, base_width, sspcab=sspcab)
        self.decoder = DecoderReconstructive(base_width, out_channels=out_channels)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Encode and reconstruct input images.

        Args:
            batch (torch.Tensor): Batch of input images of shape
                ``(batch_size, channels, height, width)``

        Returns:
            torch.Tensor: Batch of reconstructed images of same shape as input
        """
        encoded = self.encoder(batch)
        return self.decoder(encoded)


class DiscriminativeSubNetwork(nn.Module):
    """Discriminative model for anomaly mask prediction.

    Compares original images with their reconstructions to predict anomaly masks.

    Args:
        in_channels (int, optional): Number of input channels. Defaults to ``3``.
        out_channels (int, optional): Number of output channels. Defaults to ``3``.
        base_width (int, optional): Base dimensionality of layers. Defaults to
            ``64``.

    Example:
        >>> subnet = DiscriminativeSubNetwork(in_channels=6, out_channels=2)
        >>> # Concatenated original and reconstructed images
        >>> input_tensor = torch.randn(32, 6, 256, 256)
        >>> output = subnet(input_tensor)
        >>> output.shape
        torch.Size([32, 2, 256, 256])
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 3, base_width: int = 64) -> None:
        super().__init__()
        self.encoder_segment = EncoderDiscriminative(in_channels, base_width)
        self.decoder_segment = DecoderDiscriminative(base_width, out_channels=out_channels)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Generate predicted anomaly masks.

        Args:
            batch (torch.Tensor): Concatenated original and reconstructed images of
                shape ``(batch_size, channels*2, height, width)``

        Returns:
            torch.Tensor: Pixel-level class scores for normal and anomalous regions
        """
        act1, act2, act3, act4, act5, act6 = self.encoder_segment(batch)
        return self.decoder_segment(act1, act2, act3, act4, act5, act6)


class EncoderDiscriminative(nn.Module):
    """Encoder component of the discriminator network.

    Args:
        in_channels (int): Number of input channels
        base_width (int): Base dimensionality of the layers

    Example:
        >>> encoder = EncoderDiscriminative(in_channels=6, base_width=64)
        >>> input_tensor = torch.randn(32, 6, 256, 256)
        >>> outputs = encoder(input_tensor)
        >>> len(outputs)  # Returns 6 activation maps
        6
    """

    def __init__(self, in_channels: int, base_width: int) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
        )
        self.mp1 = nn.Sequential(nn.MaxPool2d(2))
        self.block2 = nn.Sequential(
            nn.Conv2d(base_width, base_width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 2, base_width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 2),
            nn.ReLU(inplace=True),
        )
        self.mp2 = nn.Sequential(nn.MaxPool2d(2))
        self.block3 = nn.Sequential(
            nn.Conv2d(base_width * 2, base_width * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 4, base_width * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 4),
            nn.ReLU(inplace=True),
        )
        self.mp3 = nn.Sequential(nn.MaxPool2d(2))
        self.block4 = nn.Sequential(
            nn.Conv2d(base_width * 4, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
        )
        self.mp4 = nn.Sequential(nn.MaxPool2d(2))
        self.block5 = nn.Sequential(
            nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
        )

        self.mp5 = nn.Sequential(nn.MaxPool2d(2))
        self.block6 = nn.Sequential(
            nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert inputs to salient space through encoder network.

        Args:
            batch (torch.Tensor): Input batch of concatenated original and
                reconstructed images

        Returns:
            tuple: Contains 6 activation tensors from each encoder block
        """
        act1 = self.block1(batch)
        mp1 = self.mp1(act1)
        act2 = self.block2(mp1)
        mp2 = self.mp3(act2)
        act3 = self.block3(mp2)
        mp3 = self.mp3(act3)
        act4 = self.block4(mp3)
        mp4 = self.mp4(act4)
        act5 = self.block5(mp4)
        mp5 = self.mp5(act5)
        act6 = self.block6(mp5)
        return act1, act2, act3, act4, act5, act6


class DecoderDiscriminative(nn.Module):
    """Decoder component of the discriminator network.

    Args:
        base_width (int): Base dimensionality of the layers
        out_channels (int, optional): Number of output channels. Defaults to ``1``

    Example:
        >>> decoder = DecoderDiscriminative(base_width=64, out_channels=2)
        >>> # Create 6 mock activation tensors
        >>> acts = [torch.randn(32, 64, 256>>i, 256>>i) for i in range(6)]
        >>> output = decoder(*acts)
        >>> output.shape
        torch.Size([32, 2, 256, 256])
    """

    def __init__(self, base_width: int, out_channels: int = 1) -> None:
        super().__init__()

        self.up_b = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
        )
        self.db_b = nn.Sequential(
            nn.Conv2d(base_width * (8 + 8), base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
        )

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(base_width * 8, base_width * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 4),
            nn.ReLU(inplace=True),
        )
        self.db1 = nn.Sequential(
            nn.Conv2d(base_width * (4 + 8), base_width * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 4, base_width * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 4),
            nn.ReLU(inplace=True),
        )

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(base_width * 4, base_width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 2),
            nn.ReLU(inplace=True),
        )
        self.db2 = nn.Sequential(
            nn.Conv2d(base_width * (2 + 4), base_width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 2, base_width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 2),
            nn.ReLU(inplace=True),
        )

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(base_width * 2, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
        )
        self.db3 = nn.Sequential(
            nn.Conv2d(base_width * (2 + 1), base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
        )

        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(base_width, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
        )
        self.db4 = nn.Sequential(
            nn.Conv2d(base_width * 2, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
        )

        self.fin_out = nn.Sequential(nn.Conv2d(base_width, out_channels, kernel_size=3, padding=1))

    def forward(
        self,
        act1: torch.Tensor,
        act2: torch.Tensor,
        act3: torch.Tensor,
        act4: torch.Tensor,
        act5: torch.Tensor,
        act6: torch.Tensor,
    ) -> torch.Tensor:
        """Compute predicted anomaly scores from encoder activations.

        Args:
            act1 (torch.Tensor): First block encoder activations
            act2 (torch.Tensor): Second block encoder activations
            act3 (torch.Tensor): Third block encoder activations
            act4 (torch.Tensor): Fourth block encoder activations
            act5 (torch.Tensor): Fifth block encoder activations
            act6 (torch.Tensor): Sixth block encoder activations

        Returns:
            torch.Tensor: Predicted anomaly scores per pixel
        """
        up_b = self.up_b(act6)
        cat_b = torch.cat((up_b, act5), dim=1)
        db_b = self.db_b(cat_b)

        up1 = self.up1(db_b)
        cat1 = torch.cat((up1, act4), dim=1)
        db1 = self.db1(cat1)

        up2 = self.up2(db1)
        cat2 = torch.cat((up2, act3), dim=1)
        db2 = self.db2(cat2)

        up3 = self.up3(db2)
        cat3 = torch.cat((up3, act2), dim=1)
        db3 = self.db3(cat3)

        up4 = self.up4(db3)
        cat4 = torch.cat((up4, act1), dim=1)
        db4 = self.db4(cat4)

        return self.fin_out(db4)


# 2D reconstructive encoder/decoder, restored verbatim from upstream anomalib 2.7.0 (missing here, so 2D DRAEM failed)
class EncoderReconstructive(nn.Module):
    """Encoder component of the reconstructive network.

    Args:
        in_channels (int): Number of input channels
        base_width (int): Base dimensionality of the layers
        sspcab (bool, optional): Enable SSPCAB training. Defaults to ``False``

    Example:
        >>> encoder = EncoderReconstructive(in_channels=3, base_width=64)
        >>> input_tensor = torch.randn(32, 3, 256, 256)
        >>> output = encoder(input_tensor)
        >>> output.shape
        torch.Size([32, 512, 16, 16])
    """

    def __init__(self, in_channels: int, base_width: int, sspcab: bool = False) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
        )
        self.mp1 = nn.Sequential(nn.MaxPool2d(2))
        self.block2 = nn.Sequential(
            nn.Conv2d(base_width, base_width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 2, base_width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 2),
            nn.ReLU(inplace=True),
        )
        self.mp2 = nn.Sequential(nn.MaxPool2d(2))
        self.block3 = nn.Sequential(
            nn.Conv2d(base_width * 2, base_width * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 4, base_width * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 4),
            nn.ReLU(inplace=True),
        )
        self.mp3 = nn.Sequential(nn.MaxPool2d(2))
        self.block4 = nn.Sequential(
            nn.Conv2d(base_width * 4, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
        )
        self.mp4 = nn.Sequential(nn.MaxPool2d(2))
        if sspcab:
            self.block5 = SSPCAB(base_width * 8)
        else:
            self.block5 = nn.Sequential(
                nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
                nn.BatchNorm2d(base_width * 8),
                nn.ReLU(inplace=True),
                nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
                nn.BatchNorm2d(base_width * 8),
                nn.ReLU(inplace=True),
            )

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Encode input images to the salient space.

        Args:
            batch (torch.Tensor): Input batch of images of shape
                ``(batch_size, channels, height, width)``

        Returns:
            torch.Tensor: Feature maps from the bottleneck layer
        """
        act1 = self.block1(batch)
        mp1 = self.mp1(act1)
        act2 = self.block2(mp1)
        mp2 = self.mp3(act2)
        act3 = self.block3(mp2)
        mp3 = self.mp3(act3)
        act4 = self.block4(mp3)
        mp4 = self.mp4(act4)
        return self.block5(mp4)


class DecoderReconstructive(nn.Module):
    """Decoder component of the reconstructive network.

    Args:
        base_width (int): Base dimensionality of the layers
        out_channels (int, optional): Number of output channels. Defaults to ``1``

    Example:
        >>> decoder = DecoderReconstructive(base_width=64, out_channels=3)
        >>> input_tensor = torch.randn(32, 512, 16, 16)
        >>> output = decoder(input_tensor)
        >>> output.shape
        torch.Size([32, 3, 256, 256])
    """

    def __init__(self, base_width: int, out_channels: int = 1) -> None:
        super().__init__()

        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
        )
        self.db1 = nn.Sequential(
            nn.Conv2d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 8, base_width * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 4),
            nn.ReLU(inplace=True),
        )

        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(base_width * 4, base_width * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 4),
            nn.ReLU(inplace=True),
        )
        self.db2 = nn.Sequential(
            nn.Conv2d(base_width * 4, base_width * 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 4, base_width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 2),
            nn.ReLU(inplace=True),
        )

        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(base_width * 2, base_width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 2),
            nn.ReLU(inplace=True),
        )
        # cat with base*1
        self.db3 = nn.Sequential(
            nn.Conv2d(base_width * 2, base_width * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width * 2, base_width * 1, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width * 1),
            nn.ReLU(inplace=True),
        )

        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(base_width, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
        )
        self.db4 = nn.Sequential(
            nn.Conv2d(base_width * 1, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_width, base_width, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_width),
            nn.ReLU(inplace=True),
        )

        self.fin_out = nn.Sequential(nn.Conv2d(base_width, out_channels, kernel_size=3, padding=1))

    def forward(self, act5: torch.Tensor) -> torch.Tensor:
        """Reconstruct image from bottleneck features.

        Args:
            act5 (torch.Tensor): Activations from the bottleneck layer of shape
                ``(batch_size, channels, height, width)``

        Returns:
            torch.Tensor: Reconstructed images of same size as original input
        """
        up1 = self.up1(act5)
        db1 = self.db1(up1)

        up2 = self.up2(db1)
        db2 = self.db2(up2)

        up3 = self.up3(db2)
        db3 = self.db3(up3)

        up4 = self.up4(db3)
        db4 = self.db4(up4)

        return self.fin_out(db4)


class ReconstructiveSubNetwork3D(nn.Module):
    """3D Autoencoder model for volumetric image reconstruction.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        base_width (int): Base dimensionality of the layers.
        encoder_name (str): Name of the 3D encoder.
        encoder_config (dict[str, Any] | None): Configuration for 3D encoder.

    Example:
        >>> subnet = ReconstructiveSubNetwork3D(in_channels=1, base_width=32, encoder_name="primus", encoder_config={})
        >>> input_tensor = torch.randn(2, 1, 8, 64, 64)
        >>> output = subnet(input_tensor)
        >>> output.shape
        torch.Size([2, 1, 8, 64, 64])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base_width: int,
        encoder_name: str,
        encoder_config: dict[str, Any] | None,
    ) -> None:
        super().__init__()
        self.encoder = EncoderReconstructive3D(in_channels, base_width, encoder_name, encoder_config)
        self.decoder = DecoderReconstructive3D(
            base_width,
            out_channels=out_channels,
            in_channels=self.encoder.feature_extractor.out_dims[-1],
            # resencl: its layer3 bottleneck is at 1/16, one learned 2x stage below the decoder's 1/8 input
            extra_stages=1 if encoder_name == "resencl" else 0,
        )

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Encode and reconstruct input volumes.

        Args:
            batch (torch.Tensor): Batch of input volumes of shape
                ``(batch_size, channels, depth, height, width)``

        Returns:
            torch.Tensor: Batch of reconstructed volumes of same shape as input
        """
        encoded = self.encoder(batch)
        return self.decoder(encoded, batch.shape[2:])


class DiscriminativeSubNetwork3D(nn.Module):
    """3D Discriminative model for volumetric anomaly mask prediction.

    Args:
        in_channels (int): Number of input channels.
        base_width (int): Base dimensionality of the layers.
        out_channels (int): Number of output channels.

    Example:
        >>> subnet = DiscriminativeSubNetwork3D(in_channels=2, base_width=32, out_channels=2)
        >>> input_tensor = torch.randn(2, 2, 8, 64, 64)
        >>> output = subnet(input_tensor)
        >>> output.shape
        torch.Size([2, 2, 8, 64, 64])
    """

    def __init__(self, in_channels: int, base_width: int, out_channels: int = 1) -> None:
        super().__init__()
        self.encoder_segment = EncoderDiscriminative3D(in_channels, base_width)
        self.decoder_segment = DecoderDiscriminative3D(base_width, out_channels=out_channels)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Generate predicted anomaly masks for volumetric data.

        Args:
            batch (torch.Tensor): Concatenated original and reconstructed volumes of
                shape ``(batch_size, channels*2, depth, height, width)``

        Returns:
            torch.Tensor: Pixel-level class scores for normal and anomalous regions
        """
        act1, act2, act3, act4 = self.encoder_segment(batch)
        return self.decoder_segment(act1, act2, act3, act4)


class EncoderReconstructive3D(nn.Module):
    """3D Encoder component of the reconstructive network.

    Args:
        in_channels (int): Number of input channels.
        base_width (int): Base dimensionality of the layers.
        encoder_name (str): Name of the 3D encoder.
        encoder_config (dict[str, Any] | None): Configuration for 3D encoder.

    Example:
        >>> encoder = EncoderReconstructive3D(1, 32, "primus", {})
        >>> input_tensor = torch.randn(2, 1, 8, 64, 64)
        >>> output = encoder(input_tensor)
        >>> output.shape
        torch.Size([2, 256, 1, 4, 4])
    """

    def __init__(
        self,
        in_channels: int,
        base_width: int,
        encoder_name: str,
        encoder_config: dict[str, Any] | None,
    ) -> None:
        super().__init__()
        from anomalib.models.components.feature_extractors import VolumetricFeatureExtractor

        vol_config = dict(encoder_config) if encoder_config else {}
        vol_config["aggregation"] = "3d"

        n_stages = len(encoder_config.get("features_per_stage", [32, 64, 128, 256])) if encoder_config else 4
        available_layers = [f"layer{i+1}" for i in range(n_stages - 1)]
        if encoder_name == "resencl":  # CNN pyramid: DRAEM's reconstructive bottleneck is at stride 16 (four 2x
            available_layers = ["layer3"]  # poolings), ResEnc-L's layer3

        self.feature_extractor = VolumetricFeatureExtractor(
            encoder_name=encoder_name,
            input_channels=in_channels,
            output_channels=base_width * 8,
            encoder_config=vol_config,
            layers=available_layers,
        )
        # A pretrained encoder (SPECTRE loads its checkpoint unless pretrained_path=None) stays frozen and
        # only the decoder learns to map its features back to a clean volume; fine-tuning a ViT-L with Adam
        # at batch 1 risks erasing the pretraining. A randomly initialised encoder is trained end to end, unless
        # encoder_config["freeze"] says otherwise (the random-init control of a pretrained encoder stays frozen).
        if vol_config.get("freeze", vol_config.get("pretrained_path", encoder_name == "spectre")):
            self.feature_extractor.requires_grad_(False)

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        """Encode input volumes to the salient space.

        Args:
            batch (torch.Tensor): Input batch of volumes of shape
                ``(batch_size, channels, depth, height, width)``

        Returns:
            torch.Tensor: Feature maps from the bottleneck layer
        """
        features = self.feature_extractor(batch)
        feat = list(features.values())[-1]
        return feat


class DecoderReconstructive3D(nn.Module):
    """3D Decoder component for reconstructive network with 4-stage encoder.

    This decoder takes the bottleneck features of the encoder (e.g. B, 256, 1, 4, 4 from layer3 of
    a 4-stage encoder, or B, 1080, 8, 8, 16 from SPECTRE) and reconstructs to the input size.
    The bottleneck is first resized to 1/8 of the input size, then upsampled 2x in three stages.

    Args:
        base_width (int): Base dimensionality of the layers.
        out_channels (int): Number of output channels.
        in_channels (int): Channels of the bottleneck features. Defaults to ``256``.
        extra_stages (int): Learned 2x stages before the 1/8 grid, for bottlenecks below it. Defaults to ``0``.

    Example:
        >>> decoder = DecoderReconstructive3D(base_width=32, out_channels=1)
        >>> input_tensor = torch.randn(2, 256, 1, 4, 4)
        >>> output = decoder(input_tensor, (8, 32, 32))
        >>> output.shape
        torch.Size([2, 1, 8, 32, 32])
    """

    def __init__(
        self, base_width: int = 32, out_channels: int = 1, in_channels: int = 256, extra_stages: int = 0
    ) -> None:
        super().__init__()
        import os

        affine = os.environ.get("ANOMALIB_DRAEM_V2_NORM") != "1"
        # Bottlenecks below 1/8 (resencl: 1/32) first go through learned 2x stages, as DRAEM's decoder learns every
        # upsampling step (empty, i.e. the identity, by default)
        self.pre = nn.Sequential(*(
            nn.Sequential(
                nn.ConvTranspose3d(in_channels, in_channels, kernel_size=(2, 4, 4), stride=2, padding=(0, 1, 1)),
                nn.InstanceNorm3d(in_channels, affine=affine),
                nn.LeakyReLU(inplace=True),
                nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.InstanceNorm3d(in_channels, affine=affine),
                nn.LeakyReLU(inplace=True),
                nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.InstanceNorm3d(in_channels, affine=affine),
                nn.LeakyReLU(inplace=True),
            )
            for _ in range(extra_stages)
        ))
        # Input: (B, in_channels, D/8, H/8, W/8)
        # Stage 1: (B, 128, D/4, H/4, W/4) - upsample 2x
        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(in_channels, 128, kernel_size=(2, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1)),
            nn.InstanceNorm3d(128, affine=affine),
            nn.LeakyReLU(inplace=True),
        )
        self.db1 = nn.Sequential(
            nn.Conv3d(128, 128, kernel_size=3, padding=1),
            nn.InstanceNorm3d(128, affine=affine),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(128, 128, kernel_size=3, padding=1),
            nn.InstanceNorm3d(128, affine=affine),
            nn.LeakyReLU(inplace=True),
        )

        # Stage 2: (B, 64, D/2, H/2, W/2) - upsample 2x
        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(128, 64, kernel_size=(2, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1)),
            nn.InstanceNorm3d(64, affine=affine),
            nn.LeakyReLU(inplace=True),
        )
        self.db2 = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.InstanceNorm3d(64, affine=affine),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.InstanceNorm3d(64, affine=affine),
            nn.LeakyReLU(inplace=True),
        )

        # Stage 3: (B, 32, D, H, W) - upsample 2x
        self.up3 = nn.Sequential(
            nn.ConvTranspose3d(64, 32, kernel_size=(2, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1)),
            nn.InstanceNorm3d(32, affine=affine),
            nn.LeakyReLU(inplace=True),
        )
        self.db3 = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.InstanceNorm3d(32, affine=affine),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.InstanceNorm3d(32, affine=affine),
            nn.LeakyReLU(inplace=True),
        )

        # Final: (B, out_channels, D, H, W)
        self.fin_out = nn.Sequential(
            nn.Conv3d(32, 16, kernel_size=3, padding=1),
            nn.InstanceNorm3d(16, affine=affine),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(16, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, act5: torch.Tensor, size: tuple[int, int, int] | torch.Size) -> torch.Tensor:
        """Reconstruct volume from bottleneck features.

        Args:
            act5 (torch.Tensor): Activations from the bottleneck layer of shape
                ``(batch_size, channels, depth, height, width)``
            size (tuple[int, int, int]): Spatial size of the input volume (multiple of 8).

        Returns:
            torch.Tensor: Reconstructed volumes of same size as original input
        """
        act5 = self.pre(act5)
        # ViT encoders have their own token grid (SPECTRE: 1/16, 1/16, 1/8); the three stages need 1/8.
        grid = [s // 8 for s in size]
        if list(act5.shape[2:]) != grid:
            act5 = F.interpolate(act5, size=grid, mode="trilinear")
        up1 = self.up1(act5)
        db1 = self.db1(up1)

        up2 = self.up2(db1)
        db2 = self.db2(up2)

        up3 = self.up3(db2)
        db3 = self.db3(up3)

        return self.fin_out(db3)


class EncoderDiscriminative3D(nn.Module):
    """3D Encoder component of the discriminator network.

    Args:
        in_channels (int): Number of input channels.
        base_width (int): Base dimensionality of the layers.

    Example:
        >>> encoder = EncoderDiscriminative3D(in_channels=2, base_width=32)
        >>> input_tensor = torch.randn(2, 2, 8, 64, 64)
        >>> outputs = encoder(input_tensor)
        >>> len(outputs)
        6
    """

    def __init__(self, in_channels: int, base_width: int) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv3d(in_channels, base_width, kernel_size=3, padding=1),
            # InstanceNorm, not BatchNorm: volumes train one at a time, where BatchNorm trains on per-volume statistics
            # but would test with running averages, i.e. a different function than the one trained
            nn.InstanceNorm3d(base_width, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_width, base_width, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width, affine=True),
            nn.ReLU(inplace=True),
        )
        self.mp1 = nn.Sequential(nn.MaxPool3d(2))
        self.block2 = nn.Sequential(
            nn.Conv3d(base_width, base_width * 2, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width * 2, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_width * 2, base_width * 2, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width * 2, affine=True),
            nn.ReLU(inplace=True),
        )
        self.mp2 = nn.Sequential(nn.MaxPool3d(2))
        self.block3 = nn.Sequential(
            nn.Conv3d(base_width * 2, base_width * 4, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width * 4, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_width * 4, base_width * 4, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width * 4, affine=True),
            nn.ReLU(inplace=True),
        )
        self.mp3 = nn.Sequential(nn.MaxPool3d(2))
        self.block4 = nn.Sequential(
            nn.Conv3d(base_width * 4, base_width * 8, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width * 8, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_width * 8, base_width * 8, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width * 8, affine=True),
            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert inputs to salient space through 3D encoder network.

        Args:
            batch (torch.Tensor): Input batch of concatenated original and
                reconstructed volumes

        Returns:
            tuple: Contains 4 activation tensors from each encoder block
        """
        act1 = self.block1(batch)
        mp1 = self.mp1(act1)
        act2 = self.block2(mp1)
        mp2 = self.mp2(act2)
        act3 = self.block3(mp2)
        mp3 = self.mp3(act3)
        act4 = self.block4(mp3)
        return act1, act2, act3, act4


class DecoderDiscriminative3D(nn.Module):
    """3D Decoder component of the discriminator network.

    Args:
        base_width (int): Base dimensionality of the layers.
        out_channels (int, optional): Number of output channels. Defaults to ``1``.

    Example:
        >>> decoder = DecoderDiscriminative3D(base_width=32, out_channels=2)
        >>> act1 = torch.randn(2, 32, 8, 64, 64)
        >>> act2 = torch.randn(2, 64, 4, 32, 32)
        >>> act3 = torch.randn(2, 128, 2, 16, 16)
        >>> act4 = torch.randn(2, 256, 1, 8, 8)
        >>> act5 = torch.randn(2, 256, 1, 4, 4)
        >>> act6 = torch.randn(2, 256, 1, 2, 2)
        >>> output = decoder(act1, act2, act3, act4, act5, act6)
        >>> output.shape
        torch.Size([2, 2, 8, 64, 64])
    """

    def __init__(self, base_width: int, out_channels: int = 1) -> None:
        super().__init__()

        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(base_width * 8, base_width * 4, kernel_size=(2, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1)),
            nn.InstanceNorm3d(base_width * 4, affine=True),
            nn.ReLU(inplace=True),
        )
        self.db1 = nn.Sequential(
            nn.Conv3d(base_width * (4 + 4), base_width * 4, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width * 4, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_width * 4, base_width * 4, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width * 4, affine=True),
            nn.ReLU(inplace=True),
        )

        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(base_width * 4, base_width * 2, kernel_size=(2, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1)),
            nn.InstanceNorm3d(base_width * 2, affine=True),
            nn.ReLU(inplace=True),
        )
        self.db2 = nn.Sequential(
            nn.Conv3d(base_width * (2 + 2), base_width * 2, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width * 2, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_width * 2, base_width * 2, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width * 2, affine=True),
            nn.ReLU(inplace=True),
        )

        self.up3 = nn.Sequential(
            nn.ConvTranspose3d(base_width * 2, base_width, kernel_size=(2, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1)),
            nn.InstanceNorm3d(base_width, affine=True),
            nn.ReLU(inplace=True),
        )
        self.db3 = nn.Sequential(
            nn.Conv3d(base_width * (1 + 1), base_width, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(base_width, base_width, kernel_size=3, padding=1),
            nn.InstanceNorm3d(base_width, affine=True),
            nn.ReLU(inplace=True),
        )

        self.fin_out = nn.Sequential(nn.Conv3d(base_width, out_channels, kernel_size=3, padding=1))

    def forward(
        self,
        act1: torch.Tensor,
        act2: torch.Tensor,
        act3: torch.Tensor,
        act4: torch.Tensor,
    ) -> torch.Tensor:
        """Compute predicted anomaly scores from 3D encoder activations.

        Args:
            act1 (torch.Tensor): First block encoder activations
            act2 (torch.Tensor): Second block encoder activations
            act3 (torch.Tensor): Third block encoder activations
            act4 (torch.Tensor): Fourth block encoder activations

        Returns:
            torch.Tensor: Predicted anomaly scores per pixel
        """
        up1 = self.up1(act4)
        cat1 = torch.cat((up1, act3), dim=1)
        db1 = self.db1(cat1)

        up2 = self.up2(db1)
        cat2 = torch.cat((up2, act2), dim=1)
        db2 = self.db2(cat2)

        up3 = self.up3(db2)
        cat3 = torch.cat((up3, act1), dim=1)
        db3 = self.db3(cat3)

        return self.fin_out(db3)
