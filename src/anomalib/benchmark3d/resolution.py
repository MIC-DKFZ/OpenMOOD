# Copyright (C) 2026 Anomalib Contributors
# SPDX-License-Identifier: Apache-2.0

"""Explicit 3D volume resolution parsing and formatting helpers."""

from __future__ import annotations

import re
from collections.abc import Sequence

DEFAULT_RESOLUTION: tuple[int, int, int] = (128, 128, 128)
_SEP_RE = re.compile(r"[\sxX,*]+")


def parse_resolution(spec: str | int | Sequence[int]) -> tuple[int, int, int]:
    """Parse an explicit 3D resolution spec into ``(D, H, W)``.

    Accepts:
      - isotropic integer or string: ``128``, ``"256"`` -> ``(128, 128, 128)``
      - anisotropic 3-tuple string: ``"64x128x128"``, ``"64,128,128"`` -> ``(64, 128, 128)``
      - 3-element integer sequence: ``(128, 128, 128)`` -> ``(128, 128, 128)``
    """
    if isinstance(spec, bool):
        msg = f"Invalid 3D resolution {spec!r}: expected positive integer N or DxHxW (e.g. 128, 256, 64x128x128)."
        raise ValueError(msg)
    if isinstance(spec, int):
        dims = (spec, spec, spec)
    elif isinstance(spec, str):
        raw = spec.strip()
        parts = [p for p in _SEP_RE.split(raw) if p]
        try:
            nums = [int(p) for p in parts]
        except ValueError as err:
            msg = f"Invalid 3D resolution {spec!r}: expected positive integer N or DxHxW (e.g. 128, 256, 64x128x128)."
            raise ValueError(msg) from err
        if len(nums) == 1:
            dims = (nums[0], nums[0], nums[0])
        elif len(nums) == 3:
            dims = (nums[0], nums[1], nums[2])
        else:
            msg = f"Invalid 3D resolution {spec!r}: expected 1 integer (N) or 3 integers (DxHxW)."
            raise ValueError(msg)
    elif isinstance(spec, Sequence) and len(spec) == 3:
        try:
            dims = (int(spec[0]), int(spec[1]), int(spec[2]))
        except (TypeError, ValueError) as err:
            msg = f"Invalid 3D resolution {spec!r}: expected 3 positive integers."
            raise ValueError(msg) from err
    else:
        msg = f"Invalid 3D resolution {spec!r}: expected positive integer N or DxHxW (e.g. 128, 256, 64x128x128)."
        raise ValueError(msg)

    if any(d <= 0 for d in dims):
        msg = f"Invalid 3D resolution {spec!r}: all dimensions must be positive integers, got {dims}."
        raise ValueError(msg)
    return dims


def format_resolution_tag(size: tuple[int, int, int]) -> str:
    """Compact path tag: ``'128'`` for isotropic ``(128, 128, 128)``, ``'64x128x128'`` for anisotropic."""
    d, h, w = (int(size[0]), int(size[1]), int(size[2]))
    return str(d) if d == h == w else f"{d}x{h}x{w}"


def format_resolution_display(size: tuple[int, int, int]) -> str:
    """Unambiguous ``DxHxW`` string for logs, reports, and ``metrics.json``."""
    return f"{int(size[0])}x{int(size[1])}x{int(size[2])}"
