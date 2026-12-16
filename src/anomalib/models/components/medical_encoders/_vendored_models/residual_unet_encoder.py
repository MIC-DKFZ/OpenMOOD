import importlib
from typing import List, Tuple, Type, Union

import numpy as np
import torch
from dynamic_network_architectures.architectures.abstract_arch import (
    AbstractDynamicNetworkArchitectures,
)
from dynamic_network_architectures.building_blocks.helper import (
    convert_conv_op_to_dim,
    get_matching_convtransp,
)
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.residual import BasicBlockD, BottleneckD
from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from dynamic_network_architectures.initialization.weight_init import (
    InitWeights_He,
    init_last_bn_before_add_to_0,
)
from omegaconf import ListConfig, OmegaConf
from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd


class UNetDecoder(nn.Module):
    def __init__(
        self,
        encoder: Union[PlainConvEncoder, ResidualEncoder],
        n_conv_per_stage: Union[int, Tuple[int, ...], List[int]],
        nonlin_first: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        conv_bias: bool = None,
        last_layer_zdim: int = 512,
        down_sample_factor: int = 2,
    ):
        super().__init__()
        self.encoder = encoder
        n_stages_encoder = len(encoder.output_channels)
        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * (n_stages_encoder - 1)
        assert len(n_conv_per_stage) == n_stages_encoder - 1, (
            "n_conv_per_stage must have as many entries as we have "
            "resolution stages - 1 (n_stages in encoder - 1), "
            "here: %d" % n_stages_encoder
        )

        transpconv_op = get_matching_convtransp(conv_op=encoder.conv_op)
        conv_bias = encoder.conv_bias if conv_bias is None else conv_bias
        norm_op = encoder.norm_op if norm_op is None else norm_op
        norm_op_kwargs = encoder.norm_op_kwargs if norm_op_kwargs is None else norm_op_kwargs
        dropout_op = encoder.dropout_op if dropout_op is None else dropout_op
        dropout_op_kwargs = encoder.dropout_op_kwargs if dropout_op_kwargs is None else dropout_op_kwargs
        nonlin = encoder.nonlin if nonlin is None else nonlin
        nonlin_kwargs = encoder.nonlin_kwargs if nonlin_kwargs is None else nonlin_kwargs

        n_decoder_stages = n_stages_encoder - down_sample_factor + 1

        input_features_skip = encoder.output_channels[-1]

        stages = []
        transpconvs = []
        for s in range(1, n_decoder_stages):
            input_features_below = encoder.output_channels[-s]
            input_features_skip = encoder.output_channels[-(s + 1)]
            stride_for_transpconv = encoder.strides[-s]
            transpconvs.append(
                transpconv_op(
                    input_features_below,
                    input_features_skip,
                    stride_for_transpconv,
                    stride_for_transpconv,
                    bias=conv_bias,
                )
            )
            stages.append(
                StackedConvBlocks(
                    n_conv_per_stage[s - 1],
                    encoder.conv_op,
                    2 * input_features_skip,
                    input_features_skip,
                    encoder.kernel_sizes[-(s + 1)],
                    1,
                    conv_bias,
                    norm_op,
                    norm_op_kwargs,
                    dropout_op,
                    dropout_op_kwargs,
                    nonlin,
                    nonlin_kwargs,
                    nonlin_first,
                )
            )

        self.stages = nn.ModuleList(stages)
        self.transpconvs = nn.ModuleList(transpconvs)
        self.last_1x1_conv = nn.Conv3d(
            input_features_skip,
            last_layer_zdim,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

    def forward(self, skips):
        lres_input = skips[-1]
        for s in range(len(self.stages)):
            x = self.transpconvs[s](lres_input)
            x = torch.cat((x, skips[-(s + 2)]), 1)
            x = self.stages[s](x)
            lres_input = x

        return self.last_1x1_conv(lres_input)

    def compute_conv_feature_map_size(self, input_size):
        skip_sizes = []
        for s in range(len(self.encoder.strides) - 1):
            skip_sizes.append([i // j for i, j in zip(input_size, self.encoder.strides[s])])
            input_size = skip_sizes[-1]

        assert len(skip_sizes) == len(self.stages)

        output = np.int64(0)
        for s in range(len(self.stages)):
            output += self.stages[s].compute_conv_feature_map_size(skip_sizes[-(s + 1)])
            output += np.prod([self.encoder.output_channels[-(s + 2)], *skip_sizes[-(s + 1)]], dtype=np.int64)
        return output


class ResidualEncoderUNet(AbstractDynamicNetworkArchitectures):
    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_op: Type[_ConvNd],
        kernel_sizes: Union[int, List[int], Tuple[int, ...]],
        strides: Union[int, List[int], Tuple[int, ...]],
        n_blocks_per_stage: Union[int, List[int], Tuple[int, ...]],
        num_classes: int,
        n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
        conv_bias: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        block: Union[Type[BasicBlockD], Type[BottleneckD]] = BasicBlockD,
        bottleneck_channels: Union[int, List[int], Tuple[int, ...]] = None,
        stem_channels: int = None,
        dec_layer_zdim: int = 512,
        dec_down_sample_factor: int = 2,
        features_to_last_dim: bool = True,
    ):
        super().__init__()

        if isinstance(features_per_stage, (ListConfig, list, tuple)):
            features_per_stage = (
                OmegaConf.to_container(features_per_stage, resolve=True)
                if isinstance(features_per_stage, ListConfig)
                else list(features_per_stage)
            )
        if isinstance(kernel_sizes, (ListConfig, list, tuple)):
            kernel_sizes = (
                OmegaConf.to_container(kernel_sizes, resolve=True)
                if isinstance(kernel_sizes, ListConfig)
                else list(kernel_sizes)
            )
        if isinstance(strides, (ListConfig, list, tuple)):
            strides = (
                OmegaConf.to_container(strides, resolve=True) if isinstance(strides, ListConfig) else list(strides)
            )
        if isinstance(n_blocks_per_stage, (ListConfig, list, tuple)):
            n_blocks_per_stage = (
                OmegaConf.to_container(n_blocks_per_stage, resolve=True)
                if isinstance(n_blocks_per_stage, ListConfig)
                else list(n_blocks_per_stage)
            )
        if isinstance(n_conv_per_stage_decoder, (ListConfig, list, tuple)):
            n_conv_per_stage_decoder = (
                OmegaConf.to_container(n_conv_per_stage_decoder, resolve=True)
                if isinstance(n_conv_per_stage_decoder, ListConfig)
                else list(n_conv_per_stage_decoder)
            )
        if isinstance(bottleneck_channels, (ListConfig, list, tuple)):
            bottleneck_channels = (
                OmegaConf.to_container(bottleneck_channels, resolve=True)
                if isinstance(bottleneck_channels, ListConfig)
                else list(bottleneck_channels)
            )

        self.key_to_encoder = "encoder.stages"
        self.key_to_stem = "encoder.stem"
        self.keys_to_in_proj = ("encoder.stem.convs.0.conv", "encoder.stem.convs.0.all_modules.0")
        self.features_to_last_dim = features_to_last_dim
        self.embed_dim = dec_layer_zdim
        self.output_channels = dec_layer_zdim

        if isinstance(n_blocks_per_stage, int):
            n_blocks_per_stage = [n_blocks_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)
        assert len(n_blocks_per_stage) == n_stages, (
            "n_blocks_per_stage must have as many entries as we have "
            f"resolution stages. here: {n_stages}. "
            f"n_blocks_per_stage: {n_blocks_per_stage}"
        )
        assert len(n_conv_per_stage_decoder) == (n_stages - 1), (
            "n_conv_per_stage_decoder must have one less entries "
            f"as we have resolution stages. here: {n_stages} "
            f"stages, so it should have {n_stages - 1} entries. "
            f"n_conv_per_stage_decoder: {n_conv_per_stage_decoder}"
        )
        self.encoder = ResidualEncoder(
            input_channels,
            n_stages,
            features_per_stage,
            conv_op,
            kernel_sizes,
            strides,
            n_blocks_per_stage,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            dropout_op,
            dropout_op_kwargs,
            nonlin,
            nonlin_kwargs,
            block,
            bottleneck_channels,
            return_skips=True,
            disable_default_stem=False,
            stem_channels=stem_channels,
        )
        self.decoder = UNetDecoder(
            self.encoder,
            n_conv_per_stage_decoder,
            last_layer_zdim=dec_layer_zdim,
            down_sample_factor=dec_down_sample_factor,
        )

    def forward(self, x, **kwargs):
        skips = self.encoder(x)
        dec = self.decoder(skips)

        if self.features_to_last_dim:
            dec = dec.permute(0, 2, 3, 4, 1).contiguous()  # NCDHW -> NDHWC

        return dec

    def compute_conv_feature_map_size(self, input_size):
        assert len(input_size) == convert_conv_op_to_dim(self.encoder.conv_op), (
            "just give the image size without color/feature channels or "
            "batch channel. Do not give input_size=(b, c, x, y(, z)). "
            "Give input_size=(x, y(, z))!"
        )
        return self.encoder.compute_conv_feature_map_size(input_size) + self.decoder.compute_conv_feature_map_size(
            input_size
        )

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)
        init_last_bn_before_add_to_0(module)

    @staticmethod
    def load_pretrained_weights_dynamic(
        network: AbstractDynamicNetworkArchitectures,
        pretrained_weights_path: str,
        pt_input_channels: int,
        downstream_input_channels: int,
        pt_input_patchsize: int | tuple[int, ...],
        downstream_input_patchsize: int | tuple[int, ...],
        pt_key_to_encoder: str,
        pt_key_to_stem: str,
        pt_keys_to_in_proj: tuple[str, ...],
        pt_key_to_lpe: str,
        target_kernel_sizes: List[List[int]],
        target_n_stages: int,
    ) -> tuple[nn.Module, bool]:
        """Load pretrained weights with dynamic adaptation for architecture mismatches."""

        def _strip_dot_prefix(value: str) -> str:
            return value[1:] if value.startswith(".") else value

        def _repeat_input_channels(weight: torch.Tensor, out_in_channels: int) -> torch.Tensor:
            if weight.ndim < 2:
                return weight
            if weight.shape[1] == out_in_channels:
                return weight
            mean_weight = weight.mean(dim=1, keepdim=True)
            return mean_weight.repeat(1, out_in_channels, *([1] * (weight.ndim - 2)))

        def _load_state_dict_tolerant(module: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
            target_state = module.state_dict()
            compatible: dict[str, torch.Tensor] = {}
            for key, value in state_dict.items():
                if key in target_state and target_state[key].shape == value.shape:
                    compatible[key] = value
            module.load_state_dict(compatible, strict=False)

        def _normalize_patchsize(patch_size: int | tuple[int, ...]) -> tuple[int, ...]:
            if isinstance(patch_size, int):
                return (patch_size, patch_size, patch_size)
            return tuple(int(v) for v in patch_size)

        pt_input_patchsize_t = _normalize_patchsize(pt_input_patchsize)
        downstream_input_patchsize_t = _normalize_patchsize(downstream_input_patchsize)

        try:
            load_weights_utils = importlib.import_module("nnunetv2.utilities.load_weights_utils")
            adapt_conv_kernel_size = load_weights_utils.adapt_conv_kernel_size
            adapt_encoder_weights_for_architecture = load_weights_utils.adapt_encoder_weights_for_architecture
            filter_state_dict = load_weights_utils.filter_state_dict
            handle_pos_embed_resize = load_weights_utils.handle_pos_embed_resize
        except (ImportError, AttributeError):
            from .pretrained_loading import (
                _filter_state_dict as filter_state_dict,
            )
            from .pretrained_loading import handle_pos_embed_resize

            def adapt_conv_kernel_size(
                weight: torch.Tensor,
                target_kernel_size: list[int],
                pretrained_kernel_size: list[int],
            ) -> torch.Tensor:
                if pretrained_kernel_size == target_kernel_size:
                    return weight
                if weight.ndim < 3:
                    return weight
                spatial_dims = weight.shape[2:]
                if list(spatial_dims) == target_kernel_size:
                    return weight
                mode = "trilinear" if len(spatial_dims) == 3 else "bilinear"
                reshaped = weight.reshape(weight.shape[0] * weight.shape[1], 1, *spatial_dims)
                resized = torch.nn.functional.interpolate(
                    reshaped,
                    size=target_kernel_size,
                    mode=mode,
                    align_corners=False,
                )
                return resized.reshape(weight.shape[0], weight.shape[1], *target_kernel_size)

            def adapt_encoder_weights_for_architecture(
                pretrained_encoder_weights: dict[str, torch.Tensor],
                target_state_dict: dict[str, torch.Tensor],
                pretrained_kernel_sizes: list[list[int]],
                target_kernel_sizes: list[list[int]],
                pretrained_n_stages: int,
                target_n_stages: int,
                verbose: bool = True,
            ) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
                del pretrained_kernel_sizes, target_kernel_sizes, pretrained_n_stages, target_n_stages, verbose
                adapted: dict[str, torch.Tensor] = {}
                for key, value in pretrained_encoder_weights.items():
                    if key not in target_state_dict:
                        continue
                    target_value = target_state_dict[key]
                    if value.shape == target_value.shape:
                        adapted[key] = value
                        continue
                    if value.ndim >= 4 and value.shape[:2] == target_value.shape[:2]:
                        pt_kernel = list(value.shape[2:])
                        tgt_kernel = list(target_value.shape[2:])
                        resized = adapt_conv_kernel_size(value, tgt_kernel, pt_kernel)
                        if resized.shape == target_value.shape:
                            adapted[key] = resized
                return adapted, {"mode": "fallback"}

        key_to_encoder = network.key_to_encoder
        key_to_stem = network.key_to_stem

        checkpoint = torch.load(pretrained_weights_path, map_location="cpu", weights_only=True)
        pre_train_statedict: dict[str, torch.Tensor] = checkpoint["network_weights"]

        adaptation_plan = checkpoint.get("nnssl_adaptation_plan", {})
        if "key_to_stem" in adaptation_plan:
            pt_key_to_stem = adaptation_plan["key_to_stem"]
        if "key_to_encoder" in adaptation_plan:
            pt_key_to_encoder = adaptation_plan["key_to_encoder"]
        if "keys_to_in_proj" in adaptation_plan:
            pt_keys_to_in_proj = tuple(adaptation_plan["keys_to_in_proj"])
        if "key_to_lpe" in adaptation_plan:
            pt_key_to_lpe = adaptation_plan["key_to_lpe"]
        if "pretrain_patch_size" in adaptation_plan:
            pt_input_patchsize = adaptation_plan["pretrain_patch_size"]

        pt_arch_kwargs = adaptation_plan.get("architecture_kwargs", {})
        pt_kernel_sizes = pt_arch_kwargs.get("kernel_sizes", [[3, 3, 3]] * 6)
        pt_n_stages = pt_arch_kwargs.get("n_stages", 6)

        if "architecture_kwargs" not in adaptation_plan:
            encoder_keys = [k for k in pre_train_statedict if k.startswith(pt_key_to_encoder)]
            stage_indices: set[int] = set()
            for key in encoder_keys:
                stripped = key.replace(f"{pt_key_to_encoder}.", "")
                if stripped and stripped[0].isdigit():
                    stage_indices.add(int(stripped.split(".")[0]))
            if stage_indices:
                pt_n_stages = max(stage_indices) + 1
            pt_kernel_sizes = [[3, 3, 3]] * pt_n_stages

        stem_in_encoder = any(key.startswith(pt_key_to_stem) for key in pre_train_statedict)

        pt_weight_in_ch_mismatch = False
        need_to_adapt_lpe = False
        key_to_lpe = getattr(network, "key_to_lpe", None)
        lpe_in_stem = False
        lpe_in_encoder = False

        if key_to_lpe is not None:
            lpe_in_encoder = key_to_lpe.startswith(key_to_encoder)
            lpe_in_stem = key_to_lpe.startswith(key_to_stem)
            if pt_input_patchsize_t != downstream_input_patchsize_t:
                need_to_adapt_lpe = True

        target_encoder_state = network.get_submodule(key_to_encoder).state_dict()

        if stem_in_encoder:
            encoder_weights = {k: v for k, v in pre_train_statedict.items() if k.startswith(pt_key_to_encoder)}

            if downstream_input_channels > pt_input_channels and pt_keys_to_in_proj:
                pt_weight_in_ch_mismatch = True
                proj_key = f"{pt_keys_to_in_proj[0]}.weight"
                if proj_key in encoder_weights:
                    repeated = _repeat_input_channels(encoder_weights[proj_key], downstream_input_channels)
                    for key in pt_keys_to_in_proj:
                        full_key = f"{key}.weight"
                        if full_key in encoder_weights:
                            encoder_weights[full_key] = repeated

            new_encoder_weights = {
                _strip_dot_prefix(k.replace(pt_key_to_encoder, "")): v for k, v in encoder_weights.items()
            }

            new_encoder_weights, _ = adapt_encoder_weights_for_architecture(
                pretrained_encoder_weights=new_encoder_weights,
                target_state_dict=target_encoder_state,
                pretrained_kernel_sizes=pt_kernel_sizes,
                target_kernel_sizes=target_kernel_sizes,
                pretrained_n_stages=pt_n_stages,
                target_n_stages=target_n_stages,
                verbose=True,
            )

            if need_to_adapt_lpe and lpe_in_encoder and "pos_embed" in new_encoder_weights:
                handle_pos_embed_resize(
                    new_encoder_weights,
                    network.get_submodule(key_to_encoder).state_dict(),
                    "interpolate_trilinear",
                    downstream_input_patchsize_t,
                    pt_input_patchsize_t,
                    new_encoder_weights.get("down_projection.proj.weight", torch.zeros(1, 1, 1, 1, 1)).shape[2:],
                )
                new_encoder_weights["pos_embed"] = new_encoder_weights["pos_embed"].to(
                    next(network.parameters()).device
                )

            if "cls_token" in new_encoder_weights:
                new_encoder_weights, _ = filter_state_dict(new_encoder_weights, ["cls_token"])

            encoder_module = network.get_submodule(key_to_encoder)
            _load_state_dict_tolerant(encoder_module, new_encoder_weights)
        else:
            encoder_weights = {k: v for k, v in pre_train_statedict.items() if k.startswith(pt_key_to_encoder)}
            stem_weights = {k: v for k, v in pre_train_statedict.items() if k.startswith(pt_key_to_stem)}

            if downstream_input_channels > pt_input_channels and pt_keys_to_in_proj:
                pt_weight_in_ch_mismatch = True
                proj_key = f"{pt_keys_to_in_proj[0]}.weight"
                if proj_key in stem_weights:
                    repeated = _repeat_input_channels(stem_weights[proj_key], downstream_input_channels)
                    for key in pt_keys_to_in_proj:
                        full_key = f"{key}.weight"
                        if full_key in stem_weights:
                            stem_weights[full_key] = repeated

            new_encoder_weights = {
                _strip_dot_prefix(k.replace(pt_key_to_encoder, "")): v for k, v in encoder_weights.items()
            }
            new_stem_weights = {_strip_dot_prefix(k.replace(pt_key_to_stem, "")): v for k, v in stem_weights.items()}

            new_encoder_weights, _ = adapt_encoder_weights_for_architecture(
                pretrained_encoder_weights=new_encoder_weights,
                target_state_dict=target_encoder_state,
                pretrained_kernel_sizes=pt_kernel_sizes,
                target_kernel_sizes=target_kernel_sizes,
                pretrained_n_stages=pt_n_stages,
                target_n_stages=target_n_stages,
                verbose=True,
            )

            target_stem_state = network.get_submodule(key_to_stem).state_dict()
            for key in list(new_stem_weights.keys()):
                if key not in target_stem_state:
                    continue
                pretrained_weight = new_stem_weights[key]
                target_weight = target_stem_state[key]
                if pretrained_weight.ndim >= 4 and target_weight.ndim >= 4:
                    pt_kernel = list(pretrained_weight.shape[2:])
                    tgt_kernel = list(target_weight.shape[2:])
                    if pt_kernel != tgt_kernel:
                        new_stem_weights[key] = adapt_conv_kernel_size(pretrained_weight, tgt_kernel, pt_kernel)

            if need_to_adapt_lpe:
                if lpe_in_stem and "pos_embed" in new_stem_weights:
                    handle_pos_embed_resize(
                        new_stem_weights,
                        network.get_submodule(key_to_stem).state_dict(),
                        "interpolate_trilinear",
                        downstream_input_patchsize_t,
                        pt_input_patchsize_t,
                        new_stem_weights.get("proj.weight", torch.zeros(1, 1, 1, 1, 1)).shape[2:],
                    )
                    new_stem_weights["pos_embed"] = new_stem_weights["pos_embed"].to(next(network.parameters()).device)
                elif lpe_in_encoder and "pos_embed" in new_encoder_weights:
                    handle_pos_embed_resize(
                        new_encoder_weights,
                        network.get_submodule(key_to_encoder).state_dict(),
                        "interpolate_trilinear",
                        downstream_input_patchsize_t,
                        pt_input_patchsize_t,
                        new_stem_weights.get("proj.weight", torch.zeros(1, 1, 1, 1, 1)).shape[2:],
                    )
                    new_encoder_weights["pos_embed"] = new_encoder_weights["pos_embed"].to(
                        next(network.parameters()).device
                    )

            if "cls_token" in new_encoder_weights:
                new_encoder_weights, _ = filter_state_dict(new_encoder_weights, ["cls_token"])

            _load_state_dict_tolerant(network.get_submodule(key_to_encoder), new_encoder_weights)
            _load_state_dict_tolerant(network.get_submodule(key_to_stem), new_stem_weights)

        if not need_to_adapt_lpe and key_to_lpe is not None:
            lpe_weights = {k: v for k, v in pre_train_statedict.items() if k.startswith(pt_key_to_lpe)}
            if len(lpe_weights) == 1:
                network.get_parameter(key_to_lpe).data = list(lpe_weights.values())[0].to(
                    next(network.parameters()).device
                )

        return network, pt_weight_in_ch_mismatch
