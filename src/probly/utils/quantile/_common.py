"""Quantile computation utilities for conformal prediction."""

from __future__ import annotations

from flextype import flexdispatch
import numpy as np


@flexdispatch
def calculate_quantile[In](scores: In, alpha: float) -> float:
    """Calculate the conformal quantile from nonconformity scores."""
    msg = "Quantile score computation not implemented for this type."
    raise NotImplementedError(msg)


@flexdispatch
def calculate_weighted_quantile[In](values: In, quantile: float, sample_weight: In | None = None) -> In:
    """Calculate a weighted quantile of the given values."""
    msg = "Weighted quantile computation not implemented for this type."
    raise NotImplementedError(msg)


@calculate_quantile.register(np.ndarray)
def numpy_calculate_quantile(scores: np.ndarray, alpha: float) -> float:
    """Calculate the quantile for conformal prediction.

    Args:
        scores: Non-conformity scores.
        alpha: Significance level (target coverage is 1-alpha).

    Returns:
        The ceil((n+1)(1-alpha))-th smallest score, the finite-sample corrected (1-alpha)-quantile. When this rank
        exceeds n, no finite threshold has the target coverage and ``inf`` is returned.
    """
    if not 0 <= alpha <= 1:
        msg = f"alpha must be in [0, 1], got {alpha}"
        raise ValueError(msg)

    n = len(scores)
    if n == 0:
        msg = "scores array is empty"
        raise ValueError(msg)

    rank = np.ceil((n + 1) * (1 - alpha))
    if rank > n:
        # Too few calibration scores for this alpha: only an unbounded threshold covers.
        return float(np.inf)
    q_level = rank / n

    # Inverted CDF / right-continuous step quantile
    return float(np.quantile(scores, q_level, method="inverted_cdf"))


@calculate_weighted_quantile.register(np.ndarray)
def numpy_calculate_weighted_quantile(
    values: np.ndarray, quantile: float, sample_weight: np.ndarray | None = None
) -> float:
    """Calculate a weighted quantile of the values using numpy."""
    if sample_weight is None:
        return float(np.quantile(values, quantile, method="higher"))

    values = np.array(values)
    sample_weight = np.array(sample_weight)

    sorter = np.argsort(values)
    values = values[sorter]
    sample_weight = sample_weight[sorter]

    weighted_quantiles = np.cumsum(sample_weight) - 0.5 * sample_weight
    weighted_quantiles /= np.sum(sample_weight)

    return float(np.interp(quantile, weighted_quantiles, values))
