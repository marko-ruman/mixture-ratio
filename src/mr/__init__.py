"""Discrete Bayesian Mixture Ratio modeling and baselines."""

from .dirichlet import (
    dirichlet_objective,
    expected_log_dirichlet,
    log_beta,
    solve_dirichlet_projection,
)
from .discrete_mr import DiscreteMixtureRatio
from .discrete_std_mix import DiscreteStandardMixture
from .forgetting import (
    ForgettingContext,
    ForgettingRule,
    NoForgetting,
    PaperCForgetting,
    StabilizedExponentialForgetting,
)
from .gaussian_mr import GaussianMixtureRatio
from .gaussian_std_mix import GaussianStandardMixture
from .mixed_mr import MixedMixtureRatio
from .nig import NIGFactor, OnlineScalarMarginal
from .unified import MixtureRatio

__all__ = [
    "MixtureRatio",
    "MixedMixtureRatio",
    "DiscreteMixtureRatio",
    "DiscreteStandardMixture",
    "GaussianMixtureRatio",
    "GaussianStandardMixture",
    "NIGFactor",
    "OnlineScalarMarginal",
    "dirichlet_objective",
    "expected_log_dirichlet",
    "log_beta",
    "solve_dirichlet_projection",
    "ForgettingContext",
    "ForgettingRule",
    "NoForgetting",
    "PaperCForgetting",
    "StabilizedExponentialForgetting",
]
