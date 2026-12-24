"""Unified MixtureRatio factory dispatching discrete, continuous, or mixed MR."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .discrete_mr import DiscreteMixtureRatio
from .gaussian_mr import GaussianMixtureRatio
from .mixed_mr import MixedMixtureRatio


def MixtureRatio(
    var_domains: Sequence[int | None],
    connections: Sequence[Sequence[int]] | None = None,
    *,
    force_mixed: bool = False,
    **kwargs: Any,
) -> DiscreteMixtureRatio | GaussianMixtureRatio | MixedMixtureRatio:
    """Instantiate the optimal specialized Mixture Ratio model from ``var_domains``.

    Parameters
    ----------
    var_domains : sequence of int or None
        ``int >= 2`` for discrete variables, ``None`` for continuous variables.
        Index 0 is the target observation O_t; indices 1..d are regressors.
    connections : sequence of sequence of int, optional
        Component variable subsets including target 0.
    force_mixed : bool
        If True, always return ``MixedMixtureRatio`` even for pure discrete or
        pure continuous schemas.
    """
    if len(var_domains) < 2:
        raise ValueError("var_domains must have at least 2 entries.")

    if force_mixed:
        return MixedMixtureRatio(var_domains, connections, **kwargs)

    all_disc = all(d is not None for d in var_domains)
    all_cont = all(d is None for d in var_domains)

    if all_disc:
        return DiscreteMixtureRatio(
            [int(d) for d in var_domains],  # type: ignore[arg-type]
            connections,
            **kwargs,
        )
    if all_cont:
        return GaussianMixtureRatio(
            len(var_domains) - 1,
            connections,
            **kwargs,
        )
    return MixedMixtureRatio(var_domains, connections, **kwargs)
