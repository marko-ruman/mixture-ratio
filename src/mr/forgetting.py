"""Pluggable forgetting-rule interface.

Forgetting is intentionally disabled by default (NoForgetting, lambda = 1)
while validating the core Mixture Ratio projection and benchmarks.
Paper C (IJACSP 2021) §4.3 component-wise forgetting can be added later as a
subclass of ForgettingRule without changing the projection engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ForgettingContext:
    """Snapshot passed to a ForgettingRule after KL projection."""

    v_prev: FloatArray
    v_proj: FloatArray
    V_prev: tuple[FloatArray, ...]
    V_proj: tuple[FloatArray, ...]
    obs_indices: tuple[int, ...]
    reg_slices: tuple[slice, ...]
    I_minus1_prev: float | None = None
    step: int = 0


class ForgettingRule(Protocol):
    """Computes (lambda_alpha, lambda_components) in (0, 1]."""

    def compute(self, ctx: ForgettingContext) -> tuple[float, FloatArray]:
        ...


class NoForgetting:
    """Identity rule: lambda_t = 1, lambda_{t;c} = 1 (pure projected update)."""

    def compute(self, ctx: ForgettingContext) -> tuple[float, FloatArray]:
        return 1.0, np.ones(len(ctx.V_prev), dtype=np.float64)
