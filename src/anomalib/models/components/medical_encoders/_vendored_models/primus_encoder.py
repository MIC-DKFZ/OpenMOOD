import torch.nn as nn
from dynamic_network_architectures.architectures.primus import Primus as PrimusBase


class Primus(nn.Module):
    """Primus 3D image encoder for volumetric medical images."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        patch_embed_size,
        input_shape,
        eva_depth: int = 16,
        drop_path_rate: float = 0.0,
        patch_drop_rate: float = 0.0,
        init_values: float = 0.1,
        scale_attn_inner: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.primus = PrimusBase(
            input_channels=input_channels,
            embed_dim=864,
            patch_embed_size=patch_embed_size,
            num_classes=output_channels,
            eva_depth=eva_depth,
            eva_numheads=12,
            input_shape=input_shape,
            drop_path_rate=drop_path_rate,
            patch_drop_rate=patch_drop_rate,
            init_values=init_values,
            scale_attn_inner=scale_attn_inner,
            use_rot_pos_emb=False,  # Disable RoPE due to timm compatibility issue
            use_abs_pos_embed=True,
            **kwargs,
        )
        self.name = "PrimusM"
        self.up_projection = nn.Identity()
        self.embed_dim = output_channels
        self.output_channels = output_channels
        self.key_to_encoder = f"primus.{self.primus.key_to_encoder}"
        self.key_to_stem = f"primus.{self.primus.key_to_stem}"
        self.keys_to_in_proj = tuple(f"primus.{key}" for key in self.primus.keys_to_in_proj)
        self.key_to_lpe = f"primus.{self.primus.key_to_lpe}"

    def forward(self, x, *args, **kwargs):
        """Forward pass for 3D volumetric images."""
        ret = self.primus.forward(x)
        if isinstance(ret, tuple):
            ret = ret[0]
        ret = ret.permute(0, 2, 3, 4, 1)  # B, C, D, H, W -> B, D, H, W, C
        return ret
