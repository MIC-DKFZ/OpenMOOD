import torch.nn as nn
from transformers import AutoModel


def _to_bool(value: bool | str | int) -> bool:
    """Convert bool-like values from config/env into a strict boolean."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value != 0
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


class TextEncoder(nn.Module):
    def __init__(
        self,
        name: str = "microsoft/BiomedVLP-CXR-BERT-specialized",
        embed_dim: int = 768,
        freeze: bool = False,
        local_files_only: bool = False,
        cache_dir: str | None = None,
        trust_remote_code: bool = True,
    ):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            name,
            trust_remote_code=trust_remote_code,
            low_cpu_mem_usage=False,
            local_files_only=local_files_only,
            cache_dir=cache_dir,
        )

        self.backbone = self.encoder.bert if hasattr(self.encoder, "bert") else self.encoder

        # Replace unused classification heads to avoid dangling trainable params.
        for head_name in ("cls", "cls_projection_head"):
            if hasattr(self.encoder, head_name):
                setattr(self.encoder, head_name, nn.Identity())

        # Also set tie_word_embeddings to False to avoid issues with tied weights
        if hasattr(self.encoder, "config"):
            self.encoder.config.tie_word_embeddings = False

        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False
        self.projection = nn.Linear(self.encoder.config.hidden_size, embed_dim)

    def forward(self, input_ids, attention_mask=None):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0, :]
        embeddings = self.projection(pooled)
        return embeddings
