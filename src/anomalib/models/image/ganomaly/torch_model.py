# Copyright (C) 2020-2022 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Torch models defining encoder, decoder, generator and discriminator networks.

The architecture follows an encoder-decoder-encoder pattern where:
- First encoder compresses input to latent space
- Decoder reconstructs the input from the latent
- Second encoder re-encodes the reconstruction
- Anomaly score is based on difference between latent vectors

With a 3D ``encoder_name`` (e.g. ``"spectre"``) the volumetric path is used: one frozen
pretrained 3D encoder is shared by both generator encoders and the discriminator, each with its
own trainable 1x1x1 head; the latent is a grid on the encoder's token grid and a trainable
transposed-conv decoder reconstructs the volume. The voxel-wise reconstruction error
``|x - x_hat|`` is returned as the 3D anomaly map.

Without an encoder, a 3D ``input_size`` ``(D, H, W)`` builds the original DCGAN encoder-decoder-encoder
and discriminator with 3D layers, trained from scratch (same scores and anomaly map).

Example:
    >>> from anomalib.models.image.ganomaly.torch_model import GanomalyModel
    >>> model = GanomalyModel(
    ...     input_size=(16, 64, 64),
    ...     num_input_channels=1,
    ...     n_features=32,
    ...     latent_vec_size=100,
    ...     encoder_name="spectre",
    ...     input_channels=1,
    ...     encoder_config={},
    ... )
    >>> input_tensor = torch.randn(1, 1, 128, 128, 128)
    >>> output = model(input_tensor)

Code adapted from:
    Title: GANomaly - PyTorch Implementation
    Authors: Samet Akcay
    URL: https://github.com/samet-akcay/ganomaly
    License: MIT

See Also:
    - :class:`anomalib.models.image.ganomaly.lightning_model.Ganomaly`:
        Lightning implementation of the GANomaly model
    - :class:`anomalib.models.image.ganomaly.loss.GeneratorLoss`:
        Loss function for the generator network
    - :class:`anomalib.models.image.ganomaly.loss.DiscriminatorLoss`:
        Loss function for the discriminator network
"""

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from anomalib.data import InferenceBatch
from anomalib.data.utils.image import pad_nextpow2

if TYPE_CHECKING:
    from anomalib.models.components.feature_extractors import VolumetricFeatureExtractor


def _norm3d(channels: int) -> nn.Module:
    """Normalisation of the native 3D networks: volumes come one at a time, and with batch size 1 BatchNorm
    trains on per-volume statistics but tests on running averages that drift away from them (eval reconstructions
    degraded steadily: |x - x_hat| 0.13-0.15 vs 0.08 in train mode); InstanceNorm is the same in both modes."""
    return nn.InstanceNorm3d(channels, affine=True)


def _group_norm3d(channels: int) -> nn.Module:
    groups = max(1, min(8, channels))
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class Discriminator3D(nn.Module):
    """3D Discriminator on top of a frozen pretrained 3D encoder (projected-GAN style).

    The shared frozen ``encoder`` (e.g. SPECTRE) maps the volume to a feature grid; a trainable
    3D conv feature block extracts discriminator features before the real/fake classifier so
    GANomaly's feature-matching loss operates on trainable discriminator features.

    Args:
        encoder (nn.Module): Frozen encoder whose ``forward_dict`` returns ``(B, C, d, h, w)`` maps.
        layer (str): Key of the feature map to use.
        feature_dim (int): Channels ``C`` of that feature map.
    """

    def __init__(self, encoder: nn.Module, layer: str, feature_dim: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.layer = layer
        self.feature_head = nn.Sequential(
            nn.Conv3d(feature_dim, 128, kernel_size=3, padding=1),
            _group_norm3d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.classifier = nn.Sequential(nn.Conv3d(128, 1, kernel_size=1))

    def forward(self, input_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-token real/fake logits ``(B * d * h * w,)`` and trainable discriminator features."""
        # forward_dict instead of the extractor wrapper: no ``no_grad``, so generator gradients flow through
        enc_features = self.encoder.forward_dict(input_tensor)[self.layer]
        head_features = self.feature_head(enc_features)
        return self.classifier(head_features).flatten(), head_features


class Generator3D(nn.Module):
    """3D encoder-decoder-encoder generator on top of a frozen pretrained 3D encoder.

    Both GANomaly encoders are the shared frozen ``encoder`` (e.g. SPECTRE) followed by their own
    trainable 1x1x1 convolution to a ``latent_vec_size``-channel latent grid. The trainable decoder
    upsamples that grid back to the volume with DCGAN-style transposed convolutions (stride 2 along
    an axis until its encoder downsampling factor is undone, stride 1 afterwards).

    Args:
        encoder (nn.Module): Frozen encoder whose ``forward_dict`` returns ``(B, C, d, h, w)`` maps.
        layer (str): Key of the feature map to use.
        feature_dim (int): Channels ``C`` of that feature map.
        factors (Sequence[int]): Per-axis downsampling factor of the encoder (powers of two).
        latent_vec_size (int): Channels of the latent grid.
        num_input_channels (int): Number of volume channels.
        n_features (int): Channels before the last decoder layer (doubled per earlier layer).
    """

    def __init__(
        self,
        encoder: nn.Module,
        layer: str,
        feature_dim: int,
        factors: Sequence[int],
        latent_vec_size: int,
        num_input_channels: int,
        n_features: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.layer = layer
        self.encoder1 = nn.Conv3d(feature_dim, latent_vec_size, kernel_size=1)
        self.encoder2 = nn.Conv3d(feature_dim, latent_vec_size, kernel_size=1)

        n_layers = max(factor.bit_length() - 1 for factor in factors)
        layers: list[nn.Module] = []
        in_features = latent_vec_size
        for i in range(n_layers):
            stride = tuple(2 if factor >> (i + 1) else 1 for factor in factors)
            last = i == n_layers - 1
            out_features = num_input_channels if last else n_features * 2 ** (n_layers - 2 - i)
            kernel_size = tuple(s + 2 for s in stride)  # 4 (x2 upsampling) or 3 (same size) with padding 1
            layers.append(nn.ConvTranspose3d(in_features, out_features, kernel_size, stride, padding=1, bias=(i == 0 or last)))
            norm_layer = _group_norm3d(out_features) if i == 0 else _norm3d(out_features)
            layers += [nn.Sigmoid()] if last else [norm_layer, nn.ReLU(inplace=True)]
            in_features = out_features
        self.decoder = nn.Sequential(*layers)

    def encode(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Frozen-encoder feature map; ``forward_dict`` (not the extractor wrapper) keeps gradients."""
        return self.encoder.forward_dict(input_tensor)[self.layer]

    def forward(self, input_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the generated volume and the latent grids of the first and second encoder."""
        latent_i = self.encoder1(self.encode(input_tensor))
        gen_volume = self.decoder(latent_i)
        if gen_volume.shape[2:] != input_tensor.shape[2:]:
            gen_volume = F.interpolate(gen_volume, size=input_tensor.shape[2:], mode="trilinear")
        latent_o = self.encoder2(self.encode(gen_volume))
        return gen_volume, latent_i, latent_o


class GanomalyModel(nn.Module):
    """GANomaly3D model for volumetric anomaly detection.

    Complete model combining Generator and Discriminator networks for 3D
    volumetric medical image anomaly detection.

    Args:
        input_size (tuple[int, ...]): Input size ``(H, W)`` or ``(D, H, W)``. Without an encoder a 3D size
            selects the native 3D networks (powers of two); with a 3D encoder it is only used for a dry run that
            finds the encoder's downsampling factors.
        num_input_channels (int): Number of input volume channels
        n_features (int): Number of feature maps in convolution layers
        latent_vec_size (int): Size of latent vector between encoder-decoder
        extra_layers (int, optional): Number of extra intermediate layers (2D only).
            Defaults to ``0``.
        add_final_conv_layer (bool, optional): Add final convolution to encoders (2D only).
            Defaults to ``True``.
        encoder_name (str | None, optional): Name of 3D encoder for volumetric data.
            Defaults to ``None``.
        input_channels (int, optional): Number of input channels for 3D encoder.
            Defaults to ``3``.
        encoder_config (dict[str, Any] | None, optional): Configuration for 3D encoder.
            Defaults to ``None``.

    Example:
        >>> model = GanomalyModel(
        ...     input_size=(16, 64, 64),
        ...     num_input_channels=1,
        ...     n_features=32,
        ...     latent_vec_size=100,
        ...     encoder_name="residual_unet",
        ...     input_channels=1,
        ...     encoder_config={
        ...         "n_stages": 4,
        ...         "features_per_stage": [32, 64, 128, 256],
        ...         "kernel_sizes": [[3, 3, 3]] * 4,
        ...         "strides": [[1, 2, 2]] * 4,
        ...         "n_blocks_per_stage": 1,
        ...         "n_conv_per_stage_decoder": 2,
        ...     },
        ... )
        >>> input_tensor = torch.randn(2, 1, 16, 64, 64)
        >>> output = model(input_tensor)

    References:
        - Title: GANomaly: Semi-Supervised Anomaly Detection via Adversarial
                Training
        - Authors: Samet Akcay, Amir Atapour-Abarghouei, Toby P. Breckon
        - URL: https://arxiv.org/abs/1805.06725
    """

    def __init__(
        self,
        input_size: tuple[int, int, int],
        num_input_channels: int,
        n_features: int,
        latent_vec_size: int,
        extra_layers: int = 0,
        add_final_conv_layer: bool = True,
        encoder_name: str | None = None,
        input_channels: int = 3,
        encoder_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        self.encoder_name = encoder_name
        self.encoder_config = encoder_config or {}

        if encoder_name is not None:
            # One frozen pretrained encoder (e.g. SPECTRE) is shared by both generator encoders and the
            # discriminator; only their heads and the decoder are trained.
            layer = "layer3"
            if encoder_name == "resencl":
                # CNN pyramid: GANomaly's latent is its encoder's output, here the deepest stage (layer4, stride 32);
                # the dry run needs a cube, a (16, 64, 64) probe is too shallow for five stride-2 stages
                layer, input_size = "layer4", (64, 64, 64)
            encoder = self._create_volumetric_extractor(encoder_name, input_channels, encoder_config).encoder
            encoder.requires_grad_(False).eval()
            with torch.no_grad():  # dry run on ``input_size`` to get the feature dim and downsampling factors
                probe = encoder.forward_dict(torch.zeros(1, input_channels, *input_size))[layer]
            factors = [round(size / grid) for size, grid in zip(input_size, probe.shape[2:], strict=True)]
            self.generator = Generator3D(
                encoder=encoder,
                layer=layer,
                feature_dim=probe.shape[1],
                factors=factors,
                latent_vec_size=latent_vec_size,
                num_input_channels=num_input_channels,
                n_features=n_features,
            )
            self.discriminator = Discriminator3D(encoder=encoder, layer=layer, feature_dim=probe.shape[1])
        else:
            self.generator = Generator(
                input_size=input_size,
                latent_vec_size=latent_vec_size,
                num_input_channels=num_input_channels,
                n_features=n_features,
                extra_layers=extra_layers,
                add_final_conv_layer=add_final_conv_layer,
            )
            self.discriminator = Discriminator(
                input_size=input_size,
                num_input_channels=num_input_channels,
                n_features=n_features,
                extra_layers=extra_layers,
            )

        self.init_trainable(self.generator)
        self.init_trainable(self.discriminator)

    def init_trainable(self, network: nn.Module) -> None:
        """DCGAN init on every trainable layer of ``network``; a frozen pretrained 3D encoder keeps its weights."""
        for module in network.modules():
            params = list(module.parameters(recurse=False))
            if self.encoder_name == "resencl" and not params:  # its StackedConvBlocks containers match "Conv"
                continue
            if all(p.requires_grad for p in params):
                self.weights_init(module)

    def _create_volumetric_extractor(
        self,
        encoder_name: str,
        input_channels: int,
        encoder_config: dict[str, Any] | None,
    ) -> "VolumetricFeatureExtractor":
        """Create a volumetric feature extractor for 3D input.

        Args:
            encoder_name (str): Name of the 3D encoder.
            input_channels (int): Number of input channels.
            encoder_config (dict[str, Any] | None): Encoder configuration.

        Returns:
            VolumetricFeatureExtractor: The created feature extractor.
        """
        from anomalib.models.components.feature_extractors import VolumetricFeatureExtractor

        vol_config = dict(encoder_config) if encoder_config else {}
        vol_config["aggregation"] = "3d"

        return VolumetricFeatureExtractor(
            encoder_name=encoder_name,
            input_channels=input_channels,
            output_channels=encoder_config.get("output_channels", 512) if encoder_config else 512,
            encoder_config=vol_config,
        )

    @staticmethod
    def weights_init(module: nn.Module) -> None:
        """Initialize DCGAN weights.

        Args:
            module (nn.Module): Neural network module to initialize
        """
        classname = module.__class__.__name__
        if classname.find("Conv") != -1:
            nn.init.normal_(module.weight.data, 0.0, 0.02)
        elif classname.find("BatchNorm") != -1:
            nn.init.normal_(module.weight.data, 1.0, 0.02)
            nn.init.constant_(module.bias.data, 0)

    def forward(
        self,
        batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | InferenceBatch:
        """Forward pass through GANomaly3D model.

        Args:
            batch (torch.Tensor): Batch of input 3D volumes

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] |
            InferenceBatch:
                If training:
                    - Padded input batch
                    - Generated volumes
                    - First encoder's latent vectors
                    - Second encoder's latent vectors
                If inference:
                    - Batch containing anomaly scores
        """
        # the 3D generator handles any encoder-compatible size, so volumes are not padded
        padded_batch = pad_nextpow2(batch) if batch.ndim == 4 else batch
        fake, latent_i, latent_o = self.generator(padded_batch)
        if self.training:
            return padded_batch, fake, latent_i, latent_o
        diff = torch.pow((latent_i - latent_o), 2)
        scores = diff.view(diff.shape[0], -1).mean(dim=1)
        if batch.ndim == 4:
            return InferenceBatch(pred_score=scores)
        # volumetric: voxel-wise reconstruction error |x - x_hat| (GANomaly's contextual term) as anomaly map
        anomaly_map = torch.abs(padded_batch - fake).mean(dim=1, keepdim=True)
        return InferenceBatch(pred_score=scores, anomaly_map=anomaly_map)


class Encoder(nn.Module):
    """Encoder Network.

    Compresses input images into latent vectors through a series of convolution
    layers.

    Args:
        input_size (tuple[int, int]): Size of input image (height, width)
        latent_vec_size (int): Size of output latent vector
        num_input_channels (int): Number of input image channels
        n_features (int): Number of feature maps in convolution layers
        extra_layers (int, optional): Number of extra intermediate layers.
            Defaults to ``0``.
        add_final_conv_layer (bool, optional): Whether to add final convolution
            layer. Defaults to ``True``.

    Example:
        >>> encoder = Encoder(
        ...     input_size=(256, 256),
        ...     latent_vec_size=100,
        ...     num_input_channels=3,
        ...     n_features=64
        ... )
        >>> input_tensor = torch.randn(32, 3, 256, 256)
        >>> latent = encoder(input_tensor)
    """

    def __init__(
        self,
        input_size: tuple[int, int],
        latent_vec_size: int,
        num_input_channels: int,
        n_features: int,
        extra_layers: int = 0,
        add_final_conv_layer: bool = True,
    ) -> None:
        super().__init__()
        conv, batchnorm = (nn.Conv3d, _norm3d) if len(input_size) == 3 else (nn.Conv2d, nn.BatchNorm2d)

        self.input_layers = nn.Sequential()
        self.input_layers.add_module(
            f"initial-conv-{num_input_channels}-{n_features}",
            conv(num_input_channels, n_features, kernel_size=4, stride=2, padding=4, bias=False),
        )
        self.input_layers.add_module(f"initial-relu-{n_features}", nn.LeakyReLU(0.2, inplace=True))

        self.extra_layers = nn.Sequential()

        for layer in range(extra_layers):
            self.extra_layers.add_module(
                f"extra-layers-{layer}-{n_features}-conv",
                conv(n_features, n_features, kernel_size=3, stride=1, padding=1, bias=False),
            )
            self.extra_layers.add_module(f"extra-layers-{layer}-{n_features}-batchnorm", batchnorm(n_features))
            self.extra_layers.add_module(f"extra-layers-{layer}-{n_features}-relu", nn.LeakyReLU(0.2, inplace=True))

        self.pyramid_features = nn.Sequential()
        pyramid_dim = min(*input_size) // 2
        while pyramid_dim > 4:
            in_features = n_features
            out_features = n_features * 2
            self.pyramid_features.add_module(
                f"pyramid-{in_features}-{out_features}-conv",
                conv(in_features, out_features, kernel_size=4, stride=2, padding=1, bias=False),
            )
            self.pyramid_features.add_module(f"pyramid-{out_features}-batchnorm", batchnorm(out_features))
            self.pyramid_features.add_module(f"pyramid-{out_features}-relu", nn.LeakyReLU(0.2, inplace=True))
            n_features = out_features
            pyramid_dim = pyramid_dim // 2

        # forward() checks for None, so the attribute must exist without the final layer too
        self.final_conv_layer = (
            conv(n_features, latent_vec_size, kernel_size=4, stride=1, padding=0, bias=False)
            if add_final_conv_layer
            else None
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Forward pass through encoder network.

        Args:
            input_tensor (torch.Tensor): Input tensor of shape
                ``(batch_size, channels, height, width)``

        Returns:
            torch.Tensor: Latent vector tensor
        """
        output = self.input_layers(input_tensor)
        output = self.extra_layers(output)
        output = self.pyramid_features(output)
        if self.final_conv_layer is not None:
            output = self.final_conv_layer(output)

        return output


class Decoder(nn.Module):
    """Decoder Network.

    Reconstructs images from latent vectors through transposed convolutions.

    Args:
        input_size (tuple[int, int]): Size of output image (height, width)
        latent_vec_size (int): Size of input latent vector
        num_input_channels (int): Number of output image channels
        n_features (int): Number of feature maps in convolution layers
        extra_layers (int, optional): Number of extra intermediate layers.
            Defaults to ``0``.

    Example:
        >>> decoder = Decoder(
        ...     input_size=(256, 256),
        ...     latent_vec_size=100,
        ...     num_input_channels=3,
        ...     n_features=64
        ... )
        >>> latent = torch.randn(32, 100, 1, 1)
        >>> reconstruction = decoder(latent)
    """

    def __init__(
        self,
        input_size: tuple[int, int],
        latent_vec_size: int,
        num_input_channels: int,
        n_features: int,
        extra_layers: int = 0,
    ) -> None:
        super().__init__()
        convt, conv, batchnorm = (
            (nn.ConvTranspose3d, nn.Conv3d, _norm3d)
            if len(input_size) == 3
            else (nn.ConvTranspose2d, nn.Conv2d, nn.BatchNorm2d)
        )

        self.latent_input = nn.Sequential()

        exp_factor = math.ceil(math.log(min(input_size) // 2, 2)) - 2
        n_input_features = n_features * (2**exp_factor)

        self.latent_input.add_module(
            f"initial-{latent_vec_size}-{n_input_features}-convt",
            convt(
                latent_vec_size,
                n_input_features,
                kernel_size=4,
                stride=1,
                padding=0,
                bias=False,
            ),
        )
        self.latent_input.add_module(f"initial-{n_input_features}-batchnorm", batchnorm(n_input_features))
        self.latent_input.add_module(f"initial-{n_input_features}-relu", nn.ReLU(inplace=True))

        self.inverse_pyramid = nn.Sequential()
        pyramid_dim = min(*input_size) // 2
        while pyramid_dim > 4:
            in_features = n_input_features
            out_features = n_input_features // 2
            self.inverse_pyramid.add_module(
                f"pyramid-{in_features}-{out_features}-convt",
                convt(
                    in_features,
                    out_features,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                ),
            )
            self.inverse_pyramid.add_module(f"pyramid-{out_features}-batchnorm", batchnorm(out_features))
            self.inverse_pyramid.add_module(f"pyramid-{out_features}-relu", nn.ReLU(inplace=True))
            n_input_features = out_features
            pyramid_dim = pyramid_dim // 2

        self.extra_layers = nn.Sequential()
        for layer in range(extra_layers):
            self.extra_layers.add_module(
                f"extra-layers-{layer}-{n_input_features}-conv",
                conv(n_input_features, n_input_features, kernel_size=3, stride=1, padding=1, bias=False),
            )
            self.extra_layers.add_module(
                f"extra-layers-{layer}-{n_input_features}-batchnorm",
                batchnorm(n_input_features),
            )
            self.extra_layers.add_module(
                f"extra-layers-{layer}-{n_input_features}-relu",
                nn.LeakyReLU(0.2, inplace=True),
            )

        self.final_layers = nn.Sequential()
        self.final_layers.add_module(
            f"final-{n_input_features}-{num_input_channels}-convt",
            convt(
                n_input_features,
                num_input_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=(len(input_size) == 3),
            ),
        )
        out_act = nn.Sigmoid() if len(input_size) == 3 else nn.Tanh()
        self.final_layers.add_module(f"final-{num_input_channels}-act", out_act)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Forward pass through decoder network.

        Args:
            input_tensor (torch.Tensor): Input latent tensor

        Returns:
            torch.Tensor: Reconstructed image tensor
        """
        output = self.latent_input(input_tensor)
        output = self.inverse_pyramid(output)
        output = self.extra_layers(output)
        return self.final_layers(output)


class Discriminator(nn.Module):
    """Discriminator Network.

    Classifies images as real or generated using a modified encoder architecture.

    Args:
        input_size (tuple[int, int]): Input image size (height, width)
        num_input_channels (int): Number of input image channels
        n_features (int): Number of feature maps in convolution layers
        extra_layers (int, optional): Number of extra intermediate layers.
            Defaults to ``0``.

    Example:
        >>> discriminator = Discriminator(
        ...     input_size=(256, 256),
        ...     num_input_channels=3,
        ...     n_features=64
        ... )
        >>> input_tensor = torch.randn(32, 3, 256, 256)
        >>> prediction, features = discriminator(input_tensor)
    """

    def __init__(
        self,
        input_size: tuple[int, int],
        num_input_channels: int,
        n_features: int,
        extra_layers: int = 0,
    ) -> None:
        super().__init__()
        encoder = Encoder(input_size, 1, num_input_channels, n_features, extra_layers)
        layers = []
        for block in encoder.children():
            if isinstance(block, nn.Sequential):
                layers.extend(list(block.children()))
            else:
                layers.append(block)

        self.features = nn.Sequential(*layers[:-1])
        # logits, no Sigmoid: with sigmoid + BCELoss a saturated output gives exactly 0, BCELoss clamps log(0)
        # and the gradient vanishes, so the discriminator never recovers (seen in 3D: loss stuck at 50)
        self.classifier = nn.Sequential(layers[-1])

    def forward(self, input_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through discriminator network.

        Args:
            input_tensor (torch.Tensor): Input image tensor

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Tuple containing:
                - Real/fake logits
                - Intermediate features
        """
        features = self.features(input_tensor)
        classifier = self.classifier(features)
        classifier = classifier.view(-1, 1).squeeze(1)
        return classifier, features


class Generator(nn.Module):
    """Generator Network.

    Combines encoder-decoder-encoder architecture for image generation and
    reconstruction.

    Args:
        input_size (tuple[int, int]): Input/output image size (height, width)
        latent_vec_size (int): Size of latent vector between encoder-decoder
        num_input_channels (int): Number of input/output image channels
        n_features (int): Number of feature maps in convolution layers
        extra_layers (int, optional): Number of extra intermediate layers.
            Defaults to ``0``.
        add_final_conv_layer (bool, optional): Add final convolution to encoders.
            Defaults to ``True``.

    Example:
        >>> generator = Generator(
        ...     input_size=(256, 256),
        ...     latent_vec_size=100,
        ...     num_input_channels=3,
        ...     n_features=64
        ... )
        >>> input_tensor = torch.randn(32, 3, 256, 256)
        >>> gen_img, latent_i, latent_o = generator(input_tensor)
    """

    def __init__(
        self,
        input_size: tuple[int, int],
        latent_vec_size: int,
        num_input_channels: int,
        n_features: int,
        extra_layers: int = 0,
        add_final_conv_layer: bool = True,
    ) -> None:
        super().__init__()
        self.encoder1 = Encoder(
            input_size,
            latent_vec_size,
            num_input_channels,
            n_features,
            extra_layers,
            add_final_conv_layer,
        )
        self.decoder = Decoder(input_size, latent_vec_size, num_input_channels, n_features, extra_layers)
        self.encoder2 = Encoder(
            input_size,
            latent_vec_size,
            num_input_channels,
            n_features,
            extra_layers,
            add_final_conv_layer,
        )

    def forward(self, input_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass through generator network.

        Args:
            input_tensor (torch.Tensor): Input image tensor

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Tuple containing:
                - Generated image
                - First encoder's latent vector
                - Second encoder's latent vector
        """
        latent_i = self.encoder1(input_tensor)
        gen_image = self.decoder(latent_i)
        latent_o = self.encoder2(gen_image)
        return gen_image, latent_i, latent_o
