"""Tests for the numpy/common implementation of ``calculate_quantile``."""

from __future__ import annotations

import math

import numpy as np
import pytest


class TestQuantileNumpy:
    """`calculate_quantile` and weighted variant on numpy arrays."""

    def test_basic_quantile(self) -> None:
        from probly.utils.quantile import calculate_quantile  # noqa: PLC0415

        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        q = calculate_quantile(scores, alpha=0.4)
        # alpha=0.4 -> rank ceil(6 * 0.6) = 4 -> fourth smallest score.
        assert q == pytest.approx(0.4)

    def test_too_few_scores_returns_inf(self) -> None:
        from probly.utils.quantile import calculate_quantile  # noqa: PLC0415

        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        # alpha=0.1 -> rank ceil(6 * 0.9) = 6 > n = 5: no finite threshold has 90% coverage.
        assert calculate_quantile(scores, alpha=0.1) == np.inf
        assert calculate_quantile(scores, alpha=0.0) == np.inf
        # alpha=1/6 -> rank 5 = n: the highest score is still valid.
        assert calculate_quantile(scores, alpha=1 / 6) == pytest.approx(0.5)

    @pytest.mark.parametrize(
        ("n", "alpha"),
        [(5, 0.1), (8, 0.1), (9, 0.1), (19, 0.1), (15, 0.05), (20, 0.05), (50, 0.01), (99, 0.01)],
    )
    def test_matches_split_conformal_order_statistic(self, n: int, alpha: float) -> None:
        from probly.utils.quantile import calculate_quantile  # noqa: PLC0415

        scores = np.random.default_rng(n).random(n)
        # Angelopoulos and Bates (2021): the ceil((n+1)(1-alpha))-th smallest score, or inf if that rank exceeds n.
        rank = math.ceil((n + 1) * (1 - alpha))
        expected = math.inf if rank > n else np.sort(scores)[rank - 1]
        assert calculate_quantile(scores, alpha) == expected

    def test_alpha_out_of_range_raises(self) -> None:
        from probly.utils.quantile import calculate_quantile  # noqa: PLC0415

        with pytest.raises(ValueError, match="alpha must be in"):
            calculate_quantile(np.array([0.1, 0.2]), alpha=1.5)
        with pytest.raises(ValueError, match="alpha must be in"):
            calculate_quantile(np.array([0.1, 0.2]), alpha=-0.5)

    def test_empty_scores_raises(self) -> None:
        from probly.utils.quantile import calculate_quantile  # noqa: PLC0415

        with pytest.raises(ValueError, match="empty"):
            calculate_quantile(np.array([]), alpha=0.1)

    def test_weighted_quantile_unweighted_matches_unweighted(self) -> None:
        from probly.utils.quantile._common import calculate_weighted_quantile  # noqa: PLC0415

        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = calculate_weighted_quantile(values, 0.5)
        assert result == pytest.approx(3.0)

    def test_weighted_quantile_with_weights(self) -> None:
        from probly.utils.quantile._common import calculate_weighted_quantile  # noqa: PLC0415

        values = np.array([1.0, 2.0, 3.0])
        weights = np.array([1.0, 0.0, 0.0])  # all weight on 1.0
        result = calculate_weighted_quantile(values, 0.5, sample_weight=weights)
        assert result == pytest.approx(1.0)
