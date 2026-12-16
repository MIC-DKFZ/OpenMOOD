"""Utilities for loading pretrained encoder weights into image encoders."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from dynamic_network_architectures.architectures.abstract_arch import (
    AbstractDynamicNetworkArchitectures,
)
from torch import nn


def handle_pos_embed_resize(
    pretrained_dict: dict[str, torch.Tensor],
    model_dict: dict[str, torch.Tensor],
    mode: str,
    input_shape: tuple[int, ...] | list[int] | None = None,
    pretrained_input_patch_size: tuple[int, ...] | list[int] | None = None,
    patch_embed_size: tuple[int, ...] | list[int] | None = None,
    out_patch_embed_size: tuple[int, ...] | list[int] | None = None,
) -> None:
    """Resize positional embeddings in ``pretrained_dict`` to match ``model_dict``."""
    pretrained_pos_embed = pretrained_dict["pos_embed"]
    model_pos_embed = model_dict["pos_embed"]
    model_pos_embed_shape = model_pos_embed.shape

    has_cls_token = "cls_token" in pretrained_dict
    cls_pos_embed = None

    if has_cls_token:
        cls_pos_embed = pretrained_pos_embed[:, :1, :]
        patch_pos_embed = pretrained_pos_embed[:, 1:, :]
    else:
        if "cls_token" in model_dict:
            cls_pos_embed = model_pos_embed[:, :1, :]
        patch_pos_embed = pretrained_pos_embed

    if mode == "interpolate":
        resized_patch_pos_embed = _interpolate_patch_embed_1d(
            patch_pos_embed,
            target_len=model_pos_embed_shape[1] - int(has_cls_token),
        )
    elif mode == "interpolate_trilinear":
        assert pretrained_input_patch_size is not None, "pretrained_input_patch_size required for trilinear"
        assert patch_embed_size is not None, "patch_embed_size required for trilinear"
        assert input_shape is not None, "input_shape required for trilinear"
        target_patch_embed_size = out_patch_embed_size if out_patch_embed_size is not None else patch_embed_size

        in_shape = _as_3d_tuple(
            tuple(int(d / p) for d, p in zip(pretrained_input_patch_size, patch_embed_size)),
            (1, 1, 1),
        )
        out_shape = _as_3d_tuple(
            tuple(int(d / p) for d, p in zip(input_shape, target_patch_embed_size)),
            (1, 1, 1),
        )
        resized_patch_pos_embed = _interpolate_patch_embed_3d(patch_pos_embed, in_shape, out_shape)
    else:
        raise NotImplementedError(f"Unknown resize mode: {mode}")

    if "cls_token" in model_dict and cls_pos_embed is not None:
        resized_pos_embed = torch.cat([cls_pos_embed, resized_patch_pos_embed], dim=1)
    else:
        resized_pos_embed = resized_patch_pos_embed

    pretrained_dict["pos_embed"] = resized_pos_embed


def _interpolate_patch_embed_1d(
    patch_embed: torch.Tensor,
    target_len: int,
    mode: str = "linear",
) -> torch.Tensor:
    """Resize patch embeddings via 1-D interpolation."""
    return F.interpolate(
        patch_embed.permute(0, 2, 1),
        size=target_len,
        mode=mode,
        align_corners=False,
    ).permute(0, 2, 1)


def _interpolate_patch_embed_3d(
    patch_embed: torch.Tensor,
    in_shape: tuple[int, int, int],
    out_shape: tuple[int, int, int],
) -> torch.Tensor:
    """Resize patch embeddings via 3-D trilinear interpolation."""
    batch, token_count, channels = patch_embed.shape
    expected_tokens = in_shape[0] * in_shape[1] * in_shape[2]
    if token_count != expected_tokens:
        return _interpolate_patch_embed_1d(patch_embed, out_shape[0] * out_shape[1] * out_shape[2])

    patch_embed_3d = patch_embed.permute(0, 2, 1).reshape(batch, channels, *in_shape)
    patch_embed_3d = F.interpolate(
        patch_embed_3d,
        size=list(out_shape),
        mode="trilinear",
        align_corners=False,
    )
    patch_embed = patch_embed_3d.reshape(batch, channels, -1).permute(0, 2, 1)
    return patch_embed


def _filter_state_dict(
    state_dict: dict[str, torch.Tensor],
    skip_strings: list[str],
) -> tuple[dict[str, torch.Tensor], bool]:
    """Remove keys containing any of ``skip_strings``."""
    found = False
    filtered: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if any(skip in key for skip in skip_strings):
            found = True
            continue
        filtered[key] = value
    return filtered, found


def _load_state_dict_tolerant(
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
    strict: bool = False,
) -> list[str]:
    """Load ``state_dict`` into ``module``, skipping keys with shape mismatches."""
    model_state = module.state_dict()
    skipped: list[str] = []
    compatible: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key in model_state and model_state[key].shape != value.shape:
            skipped.append(key)
            continue
        compatible[key] = value
    module.load_state_dict(compatible, strict=strict)
    return skipped


def _filter_encoder_depth_keys(
    state_dict: dict[str, torch.Tensor],
    max_depth: int | None,
) -> dict[str, torch.Tensor]:
    """Keep encoder block keys only up to ``max_depth`` while retaining other keys."""
    if max_depth is None:
        return state_dict

    filtered: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith("blocks."):
            parts = key.split(".")
            if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) < max_depth:
                filtered[key] = value
            continue
        filtered[key] = value
    return filtered


def _repeat_input_channels(weight: torch.Tensor, out_in_channels: int) -> torch.Tensor:
    """Repeat input-channel dimension from mean weight to match ``out_in_channels``."""
    if weight.ndim < 2:
        return weight
    if weight.shape[1] == out_in_channels:
        return weight
    mean_weight = weight.mean(dim=1, keepdim=True)
    return mean_weight.repeat(1, out_in_channels, *([1] * (weight.ndim - 2)))


def _strip_dot_prefix(value: str) -> str:
    return value[1:] if value.startswith(".") else value


def _as_int_tuple(value: object, fallback: tuple[int, ...] = ()) -> tuple[int, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    if isinstance(value, (int, float, str)):
        return (int(value),)
    return fallback


def _as_str_tuple(value: object, fallback: tuple[str, ...] = ()) -> tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(str(v) for v in value)
    return fallback


def _as_3d_tuple(value: tuple[int, ...], fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    if len(value) >= 3:
        return int(value[0]), int(value[1]), int(value[2])
    if len(value) == 1:
        return int(value[0]), int(value[0]), int(value[0])
    return fallback


def _resolve_arch_kwargs(adaptation: dict[str, Any]) -> dict[str, Any]:
    arch_kwargs = adaptation.get("architecture_kwargs")
    if isinstance(arch_kwargs, dict):
        return arch_kwargs

    arch_plans = adaptation.get("architecture_plans")
    if isinstance(arch_plans, dict):
        maybe = arch_plans.get("arch_kwargs")
        if isinstance(maybe, dict):
            return maybe

    return {}


def _resolve_network_for_loading(model: nn.Module) -> nn.Module:
    if hasattr(model, "key_to_encoder") and hasattr(model, "key_to_stem"):
        return model
    inner = getattr(model, "primus", None)
    if isinstance(inner, nn.Module):
        return inner
    return model


def load_pretrained_weights(
    network: AbstractDynamicNetworkArchitectures | nn.Module,
    pre_train_statedict: dict[str, torch.Tensor],
    pt_input_channels: int,
    downstream_input_channels: int,
    pt_input_patchsize: tuple[int, ...],
    downstream_input_patchsize: tuple[int, ...],
    pt_key_to_encoder: str,
    pt_key_to_stem: str,
    pt_keys_to_in_proj: tuple[str, ...],
    pt_key_to_lpe: str,
) -> tuple[nn.Module, bool]:
    """Load pretrained encoder/stem weights into ``network``."""
    key_to_encoder = getattr(network, "key_to_encoder")
    key_to_stem = getattr(network, "key_to_stem")

    encoder_module = network.get_submodule(key_to_encoder)
    encoder_depth = None
    if hasattr(encoder_module, "blocks"):
        try:
            encoder_depth = len(getattr(encoder_module, "blocks"))
        except TypeError:
            encoder_depth = None

    stem_in_encoder = any(key.startswith(pt_key_to_stem) for key in pre_train_statedict)

    pt_weight_in_ch_mismatch = False
    key_to_lpe = getattr(network, "key_to_lpe", pt_key_to_lpe)
    lpe_in_stem = bool(key_to_lpe) and str(key_to_lpe).startswith(key_to_stem)
    lpe_in_encoder = bool(key_to_lpe) and str(key_to_lpe).startswith(key_to_encoder)
    need_to_adapt_lpe = tuple(pt_input_patchsize) != tuple(downstream_input_patchsize)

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
        if need_to_adapt_lpe and lpe_in_encoder and "pos_embed" in new_encoder_weights:
            pt_patch_embed_size = new_encoder_weights.get(
                "down_projection.proj.weight", torch.zeros(1, 1, 1, 1, 1)
            ).shape[2:]
            encoder_state = network.get_submodule(key_to_encoder).state_dict()
            target_patch_embed_size = encoder_state.get(
                "down_projection.proj.weight", torch.zeros(1, 1, 1, 1, 1)
            ).shape[2:]
            handle_pos_embed_resize(
                new_encoder_weights,
                encoder_state,
                "interpolate_trilinear",
                downstream_input_patchsize,
                pt_input_patchsize,
                pt_patch_embed_size,
                out_patch_embed_size=target_patch_embed_size,
            )
        # Some checkpoints carry inconsistent adaptation metadata. If positional
        # embeddings are still mismatched after optional 3D adaptation, force a
        # direct token-length interpolation to the target module shape.
        encoder_state = network.get_submodule(key_to_encoder).state_dict()
        if "pos_embed" in new_encoder_weights and "pos_embed" in encoder_state:
            if new_encoder_weights["pos_embed"].shape != encoder_state["pos_embed"].shape:
                handle_pos_embed_resize(new_encoder_weights, encoder_state, "interpolate")

        if "cls_token" in new_encoder_weights:
            new_encoder_weights, _ = _filter_state_dict(new_encoder_weights, ["cls_token"])

        new_encoder_weights = _filter_encoder_depth_keys(new_encoder_weights, encoder_depth)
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

        pt_patch_embed_size = new_stem_weights.get("proj.weight", torch.zeros(1, 1, 1, 1, 1)).shape[2:]
        downstream_stem_state = network.get_submodule(key_to_stem).state_dict()
        downstream_patch_embed_size = downstream_stem_state.get("proj.weight", torch.zeros(1, 1, 1, 1, 1)).shape[2:]

        if need_to_adapt_lpe:
            if lpe_in_stem and "pos_embed" in new_stem_weights:
                handle_pos_embed_resize(
                    new_stem_weights,
                    downstream_stem_state,
                    "interpolate_trilinear",
                    downstream_input_patchsize,
                    pt_input_patchsize,
                    pt_patch_embed_size,
                    out_patch_embed_size=downstream_patch_embed_size,
                )
            elif lpe_in_encoder and "pos_embed" in new_encoder_weights:
                handle_pos_embed_resize(
                    new_encoder_weights,
                    network.get_submodule(key_to_encoder).state_dict(),
                    "interpolate_trilinear",
                    downstream_input_patchsize,
                    pt_input_patchsize,
                    pt_patch_embed_size,
                    out_patch_embed_size=downstream_patch_embed_size,
                )

        # Some checkpoints carry inconsistent adaptation metadata. If positional
        # embeddings are still mismatched after optional 3D adaptation, force a
        # direct token-length interpolation to target module shapes.
        if "pos_embed" in new_stem_weights and "pos_embed" in downstream_stem_state:
            if new_stem_weights["pos_embed"].shape != downstream_stem_state["pos_embed"].shape:
                handle_pos_embed_resize(new_stem_weights, downstream_stem_state, "interpolate")
        target_encoder_state = network.get_submodule(key_to_encoder).state_dict()
        if "pos_embed" in new_encoder_weights and "pos_embed" in target_encoder_state:
            if new_encoder_weights["pos_embed"].shape != target_encoder_state["pos_embed"].shape:
                handle_pos_embed_resize(new_encoder_weights, target_encoder_state, "interpolate")

        if "cls_token" in new_encoder_weights:
            new_encoder_weights, _ = _filter_state_dict(new_encoder_weights, ["cls_token"])

        new_encoder_weights = _filter_encoder_depth_keys(new_encoder_weights, encoder_depth)
        _load_state_dict_tolerant(encoder_module, new_encoder_weights)
        _load_state_dict_tolerant(network.get_submodule(key_to_stem), new_stem_weights)

    if not need_to_adapt_lpe and key_to_lpe:
        lpe_weights = {k: v for k, v in pre_train_statedict.items() if k.startswith(pt_key_to_lpe)}
        if len(lpe_weights) == 1:
            target_lpe = network.get_parameter(key_to_lpe)
            loaded_lpe = list(lpe_weights.values())[0]
            if loaded_lpe.shape != target_lpe.shape:
                resized = {"pos_embed": loaded_lpe}
                target = {"pos_embed": target_lpe.detach().clone()}
                handle_pos_embed_resize(resized, target, "interpolate")
                loaded_lpe = resized["pos_embed"]
            target_lpe.data = loaded_lpe.to(next(network.parameters()).device)

    return network, pt_weight_in_ch_mismatch


def load_primus_pretrained_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    downstream_input_channels: int = 1,
    downstream_input_shape: tuple[int, ...] | None = None,
) -> nn.Module:
    """Load a Primus MAE checkpoint into ``model``."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    adaptation = checkpoint.get("nnssl_adaptation_plan", {})
    arch_kwargs = _resolve_arch_kwargs(adaptation)

    effective_downstream_patchsize = (
        tuple(int(v) for v in downstream_input_shape)
        if downstream_input_shape is not None
        else _as_int_tuple(
            adaptation.get("recommended_downstream_patchsize"),
            _as_int_tuple(arch_kwargs.get("input_shape"), ()),
        )
    )

    network = _resolve_network_for_loading(model)
    pt_input_patchsize = _as_int_tuple(
        adaptation.get("pretrain_patch_size"),
        _as_int_tuple(arch_kwargs.get("input_shape"), effective_downstream_patchsize),
    )

    load_pretrained_weights(
        network=network,
        pre_train_statedict=checkpoint["network_weights"],
        pt_input_channels=int(adaptation.get("pretrain_num_input_channels", arch_kwargs.get("input_channels", 1))),
        downstream_input_channels=int(downstream_input_channels),
        pt_input_patchsize=pt_input_patchsize,
        downstream_input_patchsize=effective_downstream_patchsize,
        pt_key_to_encoder=str(adaptation.get("key_to_encoder", getattr(network, "key_to_encoder", "eva"))),
        pt_key_to_stem=str(adaptation.get("key_to_stem", getattr(network, "key_to_stem", "down_projection"))),
        pt_keys_to_in_proj=_as_str_tuple(
            adaptation.get("keys_to_in_proj"),
            tuple(getattr(network, "keys_to_in_proj", ("down_projection.proj",))),
        ),
        pt_key_to_lpe=str(adaptation.get("key_to_lpe", getattr(network, "key_to_lpe", ""))),
    )
    return model


def load_resenc_pretrained_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    downstream_input_channels: int = 1,
    downstream_input_shape: tuple[int, ...] | None = None,
) -> nn.Module:
    """Load a ResEnc checkpoint into ``model`` via dynamic adaptation."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    adaptation = checkpoint.get("nnssl_adaptation_plan", {})
    arch_kwargs = _resolve_arch_kwargs(adaptation)

    effective_downstream_patchsize = (
        tuple(int(v) for v in downstream_input_shape)
        if downstream_input_shape is not None
        else _as_int_tuple(adaptation.get("recommended_downstream_patchsize"), ())
    )

    dynamic_loader = getattr(model, "load_pretrained_weights_dynamic", None)
    if not callable(dynamic_loader):
        raise AttributeError(
            "Model does not implement load_pretrained_weights_dynamic required for ResidualEncoderUNet loading"
        )

    raw_kernel_sizes = getattr(getattr(model, "encoder", None), "kernel_sizes", None)
    if not isinstance(raw_kernel_sizes, (list, tuple)):
        raw_kernel_sizes = arch_kwargs.get("kernel_sizes", [[3, 3, 3]] * int(arch_kwargs.get("n_stages", 6)))

    target_kernel_sizes = [list(v) for v in raw_kernel_sizes]
    target_n_stages = len(getattr(getattr(model, "encoder", None), "output_channels", []))
    if target_n_stages == 0:
        target_n_stages = int(arch_kwargs.get("n_stages", 6))

    dynamic_result = dynamic_loader(
        network=model,
        pretrained_weights_path=checkpoint_path,
        pt_input_channels=int(adaptation.get("pretrain_num_input_channels", arch_kwargs.get("input_channels", 1))),
        downstream_input_channels=int(downstream_input_channels),
        pt_input_patchsize=_as_int_tuple(
            adaptation.get("pretrain_patch_size"),
            _as_int_tuple(arch_kwargs.get("input_shape"), effective_downstream_patchsize),
        ),
        downstream_input_patchsize=effective_downstream_patchsize,
        pt_key_to_encoder=str(adaptation.get("key_to_encoder", getattr(model, "key_to_encoder", "encoder.stages"))),
        pt_key_to_stem=str(adaptation.get("key_to_stem", getattr(model, "key_to_stem", "encoder.stem"))),
        pt_keys_to_in_proj=_as_str_tuple(
            adaptation.get("keys_to_in_proj"),
            tuple(getattr(model, "keys_to_in_proj", ("encoder.stem.convs.0.conv",))),
        ),
        pt_key_to_lpe=str(adaptation.get("key_to_lpe", getattr(model, "key_to_lpe", ""))),
        target_kernel_sizes=target_kernel_sizes,
        target_n_stages=target_n_stages,
    )

    if isinstance(dynamic_result, tuple) and len(dynamic_result) == 2 and isinstance(dynamic_result[0], nn.Module):
        return dynamic_result[0]
    if isinstance(dynamic_result, nn.Module):
        return dynamic_result
    return model


def maybe_load_pretrained_image_encoder(model: nn.Module, image_config: Any) -> nn.Module:
    """Optionally load pretrained checkpoint for Primus or ResidualEncoderUNet encoders."""
    checkpoint_path = getattr(image_config, "pretrained_checkpoint", None) or getattr(
        image_config, "pretrained_path", None
    )
    if not checkpoint_path:
        return model

    encoder_name = str(getattr(image_config, "name", "primus")).lower()
    input_channels = int(getattr(image_config, "input_channels", 1))

    downstream_input_shape_raw = getattr(image_config, "input_shape", None)
    downstream_input_shape = None
    if isinstance(downstream_input_shape_raw, (list, tuple)):
        downstream_input_shape = tuple(int(v) for v in downstream_input_shape_raw)

    if encoder_name == "primus":
        return load_primus_pretrained_checkpoint(
            model=model,
            checkpoint_path=str(checkpoint_path),
            downstream_input_channels=input_channels,
            downstream_input_shape=downstream_input_shape,
        )

    if encoder_name in {"residual_unet", "residual_encoder_unet"}:
        return load_resenc_pretrained_checkpoint(
            model=model,
            checkpoint_path=str(checkpoint_path),
            downstream_input_channels=input_channels,
            downstream_input_shape=downstream_input_shape,
        )

    return model
