# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""Decorator-based model registry and ``pkg.mod:Cls`` dynamic loader for 3D AD benchmark."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass
class RegisteredModelSpec:
    """Registered 3D model builder and default epoch budget."""

    name: str
    builder: Callable[..., Any]
    default_epochs: int = 1


_MODEL_REGISTRY: dict[str, RegisteredModelSpec] = {}


def register_3d_model(name: str, default_epochs: int = 1) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to register a custom 3D anomaly detection model under ``name``."""

    def _decorator(cls_or_fn: Callable[..., Any]) -> Callable[..., Any]:
        _MODEL_REGISTRY[name] = RegisteredModelSpec(
            name=name,
            builder=cls_or_fn,
            default_epochs=int(default_epochs),
        )
        return cls_or_fn

    return _decorator


def get_registered_models() -> dict[str, RegisteredModelSpec]:
    """Return a copy of all models registered via ``@register_3d_model``."""
    return dict(_MODEL_REGISTRY)


def load_custom_model(spec: str, **kwargs: Any) -> Any:
    """Import and instantiate a custom model from ``module.path:ClassName`` (or callable)."""
    if ":" not in spec:
        msg = f"Expected model spec of form 'pkg.module:ClassName', got {spec!r}"
        raise ValueError(msg)
    mod_name, attr_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    cls_or_fn = getattr(mod, attr_name)
    try:
        return cls_or_fn(**kwargs)
    except TypeError:
        return cls_or_fn()
