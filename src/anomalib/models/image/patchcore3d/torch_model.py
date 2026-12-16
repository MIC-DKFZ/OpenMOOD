# Copyright (C) 2022-2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch model for the PatchCore3D model implementation.

This module implements the PatchCore3D model architecture for 3D volumetric
anomaly detection using medical imaging encoders. PatchCore3D uses a memory
bank of patch features extracted from a 3D CNN backbone to detect anomalies
in volumetric medical images.

The model stores representative patch features from normal training volumes and
detects anomalies by comparing test volume patches against this memory bank
using nearest neighbor search.

Example:
    >>> from anomalib.models.image.patchcore3d.torch_model import Patchcore3DModel
    >>> model = Patchcore3DModel(
    ...     encoder_name="primus",
    ...     input_channels=1,
    ...     output_channels=512,
    ...     patch_embed_size=(2, 4, 4),
    ...     input_shape=(16, 64, 64),
    ... )
    >>> volume = torch.randn(2, 1, 16, 64, 64)
    >>> output = model(volume)

Paper: https://arxiv.org/abs/2106.08265 (adapted for 3D)

See Also:
    - :class:`anomalib.models.image.patchcore3d.lightning_model.Patchcore3D`:
        Lightning implementation of the PatchCore3D model
    - :class:`anomalib.models.components.medical_encoders.PrimusAdapter`:
        Primus 3D encoder adapter
    - :class:`anomalib.models.components.medical_encoders.ResidualEncoderUNetAdapter`:
        ResidualEncoderUNet 3D encoder adapter
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from anomalib.data import InferenceBatch
from anomalib.models.components import DynamicBufferMixin, KCenterGreedy
from anomalib.models.components.medical_encoders import build_medical_encoder

if TYPE_CHECKING:
    from anomalib.data.utils.tiler import Tiler

DEFAULT_CHUNK_SIZE = 1024


class Patchcore3DModel(DynamicBufferMixin, nn.Module):
    """PatchCore3D PyTorch model for volumetric anomaly detection.

    This model implements the PatchCore algorithm adapted for 3D volumetric
    medical imaging data. Features are extracted from a 3D CNN backbone and
    stored in a memory bank. Anomalies are detected by comparing test volume
    patches with the stored features using nearest neighbor search.

    The model works in two phases:
    1. Training: Extract and store patch features from normal training volumes
    2. Inference: Compare test volume patches against stored features to detect
       anomalies

    Args:
        encoder_name (str): Name of the 3D encoder ("primus" or "residual_unet").
        input_channels (int): Number of input channels (e.g., 1 for CT/MRI).
        output_channels (int): Embedding dimension for output features.
        encoder_config (dict | None): Additional encoder configuration.
            For primus: patch_embed_size, input_shape, eva_depth, etc.
            For residual_unet: n_stages, features_per_stage, kernel_sizes, etc.
        num_neighbors (int, optional): Number of nearest neighbors to use.
            Defaults to ``9``.
        max_tokens_per_volume (int | None, optional): Keep only this many random tokens per training volume
            in the memory bank (coreset selection cost grows with the bank size). Defaults to ``None`` (all).
        aggregation (str, optional): Aggregation method for depth dimension.
            Options: "mean", "max". Defaults to ``"mean"``.

    Example:
        >>> from anomalib.models.image.patchcore3d.torch_model import Patchcore3DModel
        >>> model = Patchcore3DModel(
        ...     encoder_name="primus",
        ...     input_channels=1,
        ...     output_channels=512,
        ...     encoder_config={"patch_embed_size": (2, 4, 4), "input_shape": (16, 64, 64)},
        ... )
        >>> volume = torch.randn(2, 1, 16, 64, 64)
        >>> output = model(volume)

    Attributes:
        tiler (Tiler | None): Optional tiler for processing large volumes.
        encoder (MedicalImageEncoder): 3D medical image encoder.
        feature_pooler (torch.nn.AvgPool3d): Average pooling layer for features.
        anomaly_map_generator (AnomalyMapGenerator): Generates anomaly heatmaps.
        memory_bank (torch.Tensor): Storage for patch features from training.
        embedding_store (list[torch.Tensor]): Temporary storage for embeddings.
    """

    def __init__(
        self,
        encoder_name: str,
        input_channels: int,
        output_channels: int,
        encoder_config: dict[str, Any] | None = None,
        num_neighbors: int = 9,
        aggregation: str = "none",
        max_tokens_per_volume: int | None = None,
    ) -> None:
        super().__init__()
        self.tiler: Tiler | None = None

        self.encoder_name = encoder_name
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.num_neighbors = num_neighbors
        self.max_tokens_per_volume = max_tokens_per_volume
        self.aggregation = aggregation

        encoder_config = encoder_config or {}
        encoder_config["name"] = encoder_name
        encoder_config["input_channels"] = input_channels
        encoder_config["output_channels"] = output_channels
        encoder_config["aggregation"] = aggregation

        self.encoder = build_medical_encoder(type("Config", (), encoder_config)())

        self.feature_pooler = nn.AvgPool3d(kernel_size=3, stride=1, padding=1)

        self.memory_bank: torch.Tensor
        self.register_buffer("memory_bank", torch.empty(0))
        self.embedding_store: list[torch.Tensor] = []

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor | InferenceBatch:
        """Process input tensor through the model.

        During training, returns embeddings extracted from the input. During
        inference, returns anomaly maps and scores computed by comparing input
        embeddings against the memory bank.

        Args:
            input_tensor (torch.Tensor): Input volumes of shape
                ``(batch_size, channels, depth, height, width)``.

        Returns:
            torch.Tensor | InferenceBatch: During training, returns embeddings.
                During inference, returns ``InferenceBatch`` containing anomaly
                maps and scores.

        Example:
            >>> model = Patchcore3DModel(
            ...     encoder_name="primus",
            ...     input_channels=1,
            ...     output_channels=512,
            ...     encoder_config={"patch_embed_size": (2, 4, 4), "input_shape": (16, 64, 64)},
            ... )
            >>> input_tensor = torch.randn(2, 1, 16, 64, 64)
            >>> output = model(input_tensor)
            >>> if model.training:
            ...     assert isinstance(output, torch.Tensor)
            ... else:
            ...     assert isinstance(output, InferenceBatch)
        """
        input_tensor = input_tensor.type(self.memory_bank.dtype)
        output_size = input_tensor.shape[-3:]

        if self.tiler:
            input_tensor = self.tiler.tile(input_tensor)

        with torch.no_grad():
            features = self.encoder(input_tensor)

        if self.encoder_name == "resencl":  # CNN pyramid, used as 2D PatchCore uses WRN50: layer2 + layer3, each
            # 3x3(x3) average pooled, layer3 upsampled to layer2's grid (bilinear in 2D) and concatenated
            layer2, layer3 = (self.feature_pooler(features[layer]) for layer in ("layer2", "layer3"))
            embedding = torch.cat([layer2, F.interpolate(layer3, size=layer2.shape[2:], mode="trilinear")], dim=1)
        else:
            embedding = features["layer0"]

        if self.tiler:
            embedding = self.tiler.untile(embedding)

        batch_size = input_tensor.shape[0]
        if embedding.ndim == 5:  # (B, C, d, h, w) feature map
            grid = embedding.shape[2:]
            embedding = embedding.permute(0, 2, 3, 4, 1)
        else:  # flat (B*d*h*w, C) tokens from an encoder that downsamples all axes by the same stride
            stride = round((output_size.numel() * batch_size / embedding.shape[0]) ** (1 / 3))
            grid = tuple(s // stride for s in output_size)
        embedding = self.reshape_embedding(embedding)

        if self.training:
            if self.max_tokens_per_volume:  # random tokens per volume: caps the bank for very fine feature grids
                per_volume = embedding.reshape(batch_size, -1, embedding.shape[-1])
                keep = torch.randperm(per_volume.shape[1], device=embedding.device)[: self.max_tokens_per_volume]
                embedding = per_volume[:, keep].reshape(-1, embedding.shape[-1])
            self.embedding_store.append(embedding)
            return embedding

        if self.memory_bank.size(0) == 0:
            msg = "Memory bank is empty. Cannot provide anomaly scores"
            raise ValueError(msg)

        patch_scores, locations = self.nearest_neighbors(embedding=embedding, n_neighbors=1)
        patch_scores = patch_scores.reshape((batch_size, -1))
        locations = locations.reshape((batch_size, -1))
        pred_score = self.compute_anomaly_score(patch_scores, locations, embedding)
        patch_scores = patch_scores.reshape((batch_size, 1, *grid))
        anomaly_map = self.compute_anomaly_map(patch_scores, output_size)

        return InferenceBatch(pred_score=pred_score, anomaly_map=anomaly_map)

    def reshape_embedding(self, embedding: torch.Tensor) -> torch.Tensor:
        """Reshape embedding tensor for patch-wise processing.

        Args:
            embedding (torch.Tensor): Input embedding tensor of shape
                ``(batch_size, num_patches, embedding_dim)``.

        Returns:
            torch.Tensor: Reshaped embedding tensor of shape
                ``(batch_size * num_patches, embedding_dim)``.

        Example:
            >>> embedding = torch.randn(32, 100, 512)
            >>> reshaped = model.reshape_embedding(embedding)
            >>> reshaped.shape
            torch.Size([3200, 512])
        """
        if embedding.ndim == 4:
            batch_size, d, hw, embedding_dim = embedding.shape
            return embedding.reshape(batch_size * d * hw, embedding_dim)
        embedding_size = embedding.size(-1)
        return embedding.reshape(-1, embedding_size)

    def euclidean_dist(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute pairwise Euclidean distances between two sets of vectors.

        Args:
            x (torch.Tensor): First tensor of shape ``(n, d)``.
            y (torch.Tensor): Second tensor of shape ``(m, d)``.

        Returns:
            torch.Tensor: Distance matrix of shape ``(n, m)``.

        Note:
            This implementation avoids using ``torch.cdist()`` for better
            compatibility with ONNX export and OpenVINO conversion.
        """
        x_norm = x.pow(2).sum(dim=-1, keepdim=True)
        y_norm = y.pow(2).sum(dim=-1, keepdim=True)
        res = torch.matmul(x, y.transpose(-2, -1))
        res.mul_(-2)
        res.add_(x_norm)
        res.add_(y_norm.transpose(-2, -1))
        return res.clamp_min_(0).sqrt_()

    def nearest_neighbors(self, embedding: torch.Tensor, n_neighbors: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Find nearest neighbors in memory bank for input embeddings.

        Args:
            embedding (torch.Tensor): Query embeddings to find neighbors for.
            n_neighbors (int): Number of nearest neighbors to return.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Tuple containing:
                - Distances to nearest neighbors (shape: ``(n, k)``)
                - Indices of nearest neighbors (shape: ``(n, k)``)
        """
        n = embedding.shape[0]
        chunk_size = DEFAULT_CHUNK_SIZE

        if n <= chunk_size:
            distances = self.euclidean_dist(embedding, self.memory_bank)
            if n_neighbors == 1:
                patch_scores, locations = distances.min(1)
            else:
                patch_scores, locations = distances.topk(k=n_neighbors, largest=False, dim=1)
        else:
            all_scores = []
            all_locations = []

            for start_idx in range(0, n, chunk_size):
                end_idx = min(start_idx + chunk_size, n)
                embedding_chunk = embedding[start_idx:end_idx]

                distances = self.euclidean_dist(embedding_chunk, self.memory_bank)

                if n_neighbors == 1:
                    chunk_scores, chunk_locations = distances.min(1)
                else:
                    chunk_scores, chunk_locations = distances.topk(k=n_neighbors, largest=False, dim=1)

                all_scores.append(chunk_scores)
                all_locations.append(chunk_locations)
                del distances

            patch_scores = torch.cat(all_scores, dim=0)
            locations = torch.cat(all_locations, dim=0)

        return patch_scores, locations

    def compute_anomaly_score(
        self,
        patch_scores: torch.Tensor,
        locations: torch.Tensor,
        embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Compute image-level anomaly scores.

        Args:
            patch_scores (torch.Tensor): Patch-level anomaly scores.
            locations (torch.Tensor): Memory bank indices of nearest neighbors.
            embedding (torch.Tensor): Input embeddings that generated the scores.

        Returns:
            torch.Tensor: Image-level anomaly scores.
        """
        if self.num_neighbors == 1:
            return patch_scores.amax(1)
        batch_size, num_patches = patch_scores.shape
        max_patches = torch.argmax(patch_scores, dim=1)
        max_patches_features = embedding.reshape(batch_size, num_patches, -1)[torch.arange(batch_size), max_patches]
        score = patch_scores[torch.arange(batch_size), max_patches]
        nn_index = locations[torch.arange(batch_size), max_patches]
        nn_sample = self.memory_bank[nn_index, :]
        memory_bank_effective_size = self.memory_bank.shape[0]
        _, support_samples = self.nearest_neighbors(
            nn_sample,
            n_neighbors=min(self.num_neighbors, memory_bank_effective_size),
        )
        distances = self.euclidean_dist(max_patches_features.unsqueeze(1), self.memory_bank[support_samples])
        weights = (1 - F.softmax(distances.squeeze(1), 1))[..., 0]
        return weights * score

    def compute_anomaly_map(
        self,
        patch_scores: torch.Tensor,
        image_size: tuple[int, int, int],
    ) -> torch.Tensor:
        """Compute anomaly map from patch scores.

        Args:
            patch_scores (torch.Tensor): Patch-level anomaly scores ``(B, 1, d, h, w)``.
            image_size (tuple[int, int, int]): Target volume size ``(D, H, W)``.

        Returns:
            torch.Tensor: Anomaly map of shape ``(B, 1, D, H, W)``.
        """
        if patch_scores.shape[-3:] == image_size:
            return patch_scores
        return F.interpolate(patch_scores, size=image_size, mode="trilinear")

    def subsample_embedding(self, sampling_ratio: float) -> None:
        """Subsample the embeddings using coreset selection.

        Args:
            sampling_ratio (float): Fraction of embeddings to keep.
        """
        if len(self.embedding_store) == 0:
            msg = "Embedding store is empty. Cannot perform coreset selection."
            raise ValueError(msg)

        self.memory_bank = torch.vstack(self.embedding_store)
        self.embedding_store.clear()

        sampler = KCenterGreedy(embedding=self.memory_bank, sampling_ratio=sampling_ratio)
        self.memory_bank = sampler.sample_coreset()
