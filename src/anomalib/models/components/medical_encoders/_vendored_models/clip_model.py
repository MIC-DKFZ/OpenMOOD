import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn as nn
import torch.nn.functional as F

from .image_encoder import build_image_encoder
from .text_encoder import TextEncoder


def all_gather_grad_padded(tensor, accelerator=None):
    """
    All-gather with gradient back-propagation and padding for uneven batch sizes.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return tensor

    # Get local size
    local_size = torch.tensor([tensor.shape[0]], device=tensor.device, dtype=torch.long)
    world_size = dist.get_world_size()

    # Gather all sizes
    gathered_sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
    dist.all_gather(gathered_sizes, local_size)

    sizes = [int(s.item()) for s in gathered_sizes]
    max_size = max(sizes)

    # Pad tensor if necessary
    if tensor.shape[0] < max_size:
        pad_size = max_size - tensor.shape[0]
        padding = torch.zeros((pad_size, *tensor.shape[1:]), device=tensor.device, dtype=tensor.dtype)
        padded_tensor = torch.cat([tensor, padding], dim=0)
    else:
        padded_tensor = tensor

    # All-gather
    tensors_global = dist_nn.all_gather(padded_tensor)

    # Unpad and concatenate
    final_tensors = []
    for i, size in enumerate(sizes):
        final_tensors.append(tensors_global[i][:size])

    return torch.cat(final_tensors, dim=0)


class CLIPModel(nn.Module):
    def __init__(self, image_config, text_config):
        super().__init__()
        self.image_encoder = build_image_encoder(image_config)
        self.text_encoder = TextEncoder(
            name=text_config.name,
            embed_dim=text_config.embed_dim,
            freeze=text_config.freeze,
            local_files_only=getattr(text_config, "local_files_only", False),
            cache_dir=getattr(text_config, "cache_dir", None),
            trust_remote_code=getattr(text_config, "trust_remote_code", True),
        )
        self.image_embed_dim = image_config.output_channels
        self.text_embed_dim = text_config.embed_dim

        # Projection head to map pooled image features to CLIP embedding dimension.
        self.projection = nn.Linear(self.image_encoder.embed_dim, image_config.output_channels)

    def encode_image(self, volumes):
        # volumes: (B, C, D, H, W)
        features = self.image_encoder(volumes)
        pooled = features.mean(dim=(1, 2, 3))
        embeddings = self.projection(pooled)  # (B, output_channels)
        return embeddings

    def encode_text(self, input_ids, attention_mask):
        return self.text_encoder(input_ids, attention_mask)

    def forward(self, volumes=None, image_embeds=None, input_ids=None, attention_mask=None, accelerator=None):
        if image_embeds is None:
            if volumes is None:
                raise ValueError("Either volumes or image_embeds must be provided")
            image_embeds = self.encode_image(volumes)

        if input_ids is None or attention_mask is None:
            raise ValueError("input_ids and attention_mask must be provided")

        text_embeds = self.encode_text(input_ids, attention_mask)

        image_embeds = F.normalize(image_embeds, dim=-1)
        text_embeds = F.normalize(text_embeds, dim=-1)

        # Gather embeddings across all GPUs so logits are computed against global batch.
        image_embeds = all_gather_grad_padded(image_embeds, accelerator)
        text_embeds = all_gather_grad_padded(text_embeds, accelerator)

        return torch.matmul(image_embeds, text_embeds.T)
