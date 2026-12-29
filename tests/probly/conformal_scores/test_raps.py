"""Tests for the RAPS nonconformity score across backends and adapters.

Covers torch and jax dispatch parity with the numpy implementation, label
shape validation, zero-dim rejection, the categorical-distribution and
sample adapters (both torch and array variants), the unsupported-type
fallback path, and reference values for the regularization penalty.
"""

from __future__ import annotations

import numpy as np
import pytest


def _torch():
    """Return torch module or skip the calling test."""
    return pytest.importorskip("torch")


def _jax_modules():
    """Return jax + jax.numpy or skip the calling test."""
    pytest.importorskip("jax")
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    return jax, jnp


class TestRAPSBackends:
    """RAPS dispatch correctness across backends."""

    def test_torch_matches_numpy_when_not_randomized(self) -> None:
        torch = _torch()
        from probly.conformal_scores.raps._common import (  # noqa: PLC0415
            _raps_score_dispatch as dispatch,
            numpy_compute_raps_score,
        )

        probs_np = np.array([[0.05, 0.85, 0.10], [0.40, 0.35, 0.25]])
        labels_np = np.array([1, 0])
        expected = numpy_compute_raps_score(
            probs_np,
            labels_np,
            randomized=False,
            lambda_reg=0.2,
            k_reg=1,
        )
        scores = dispatch(
            torch.tensor(probs_np),
            torch.tensor(labels_np),
            randomized=False,
            lambda_reg=0.2,
            k_reg=1,
        )
        np.testing.assert_allclose(scores.numpy(), expected, atol=1e-6)

    def test_torch_label_shape_validation(self) -> None:
        torch = _torch()
        from probly.conformal_scores.raps._common import _raps_score_dispatch as dispatch  # noqa: PLC0415

        probs = torch.tensor([[0.1, 0.2, 0.7]])
        with pytest.raises(ValueError, match="y_cal must match"):
            dispatch(probs, torch.tensor([[0]]), randomized=False)

    def test_torch_rejects_zero_dim(self) -> None:
        torch = _torch()
        from probly.conformal_scores.raps._common import _raps_score_dispatch as dispatch  # noqa: PLC0415

        with pytest.raises(ValueError, match="at least one dimension"):
            dispatch(torch.tensor(0.5))

    def test_jax_matches_numpy_when_not_randomized(self) -> None:
        _, jnp = _jax_modules()
        from probly.conformal_scores.raps._common import (  # noqa: PLC0415
            _raps_score_dispatch as dispatch,
            numpy_compute_raps_score,
        )

        probs_np = np.array([[0.05, 0.85, 0.10], [0.40, 0.35, 0.25]])
        labels_np = np.array([1, 0])
        expected = numpy_compute_raps_score(probs_np, labels_np, randomized=False, lambda_reg=0.2, k_reg=1)
        scores = dispatch(
            jnp.asarray(probs_np),
            jnp.asarray(labels_np),
            randomized=False,
            lambda_reg=0.2,
            k_reg=1,
        )
        np.testing.assert_allclose(np.asarray(scores), expected, atol=1e-6)

    def test_jax_label_shape_validation(self) -> None:
        _, jnp = _jax_modules()
        from probly.conformal_scores.raps._common import _raps_score_dispatch as dispatch  # noqa: PLC0415

        with pytest.raises(ValueError, match="y_cal must match"):
            dispatch(jnp.asarray([[0.1, 0.9]]), jnp.asarray([[0]]), randomized=False)

    def test_jax_rejects_zero_dim(self) -> None:
        _, jnp = _jax_modules()
        from probly.conformal_scores.raps._common import _raps_score_dispatch as dispatch  # noqa: PLC0415

        with pytest.raises(ValueError, match="at least one dimension"):
            dispatch(jnp.asarray(0.5))

    def test_torch_sample_input(self) -> None:
        torch = _torch()
        from probly.conformal_scores.raps._common import _raps_score_dispatch as dispatch  # noqa: PLC0415
        from probly.representation.sample.torch import TorchSample  # noqa: PLC0415

        tensor = torch.tensor([[0.2, 0.5, 0.3]])
        scores_via_sample = dispatch(TorchSample(tensor, sample_dim=0), randomized=False, lambda_reg=0.2, k_reg=1)
        scores_via_tensor = dispatch(tensor, randomized=False, lambda_reg=0.2, k_reg=1)
        assert torch.allclose(scores_via_sample, scores_via_tensor)

    def test_torch_categorical_distribution_input(self) -> None:
        torch = _torch()
        from probly.conformal_scores.raps._common import _raps_score_dispatch as dispatch  # noqa: PLC0415
        from probly.representation.distribution.torch_categorical import (  # noqa: PLC0415
            TorchProbabilityCategoricalDistribution,
        )

        probs = torch.tensor([[0.2, 0.5, 0.3]])
        dist = TorchProbabilityCategoricalDistribution(probs)
        scores = dispatch(dist, randomized=False, lambda_reg=0.0, k_reg=0)
        # with lambda_reg=0, RAPS reduces to APS for the same probs
        from probly.conformal_scores.aps._common import _aps_score_dispatch as aps_dispatch  # noqa: PLC0415

        aps_scores = aps_dispatch(probs, randomized=False)
        assert torch.allclose(scores, aps_scores, atol=1e-6)


class TestRAPSFallbacks:
    """The dispatch raises for unknown types and accepts wrapped sample types."""

    def test_unsupported_type_raises(self) -> None:
        from probly.conformal_scores.raps._common import _raps_score_dispatch  # noqa: PLC0415

        with pytest.raises(NotImplementedError, match="not implemented"):
            _raps_score_dispatch(object())

    def test_numpy_categorical_distribution_input(self) -> None:
        from probly.conformal_scores.raps._common import _raps_score_dispatch  # noqa: PLC0415
        from probly.representation.distribution.numpy_categorical import (  # noqa: PLC0415
            NumpyProbabilityCategoricalDistribution,
        )

        d = NumpyProbabilityCategoricalDistribution(array=np.array([[0.2, 0.5, 0.3]]))
        labels = np.array([1])
        out = _raps_score_dispatch(d, labels, randomized=False, lambda_reg=0.0, k_reg=0)
        assert np.isfinite(out).all()

    def test_numpy_sample_input(self) -> None:
        from probly.conformal_scores.raps._common import _raps_score_dispatch  # noqa: PLC0415
        from probly.representation.sample.numpy import NumpySample  # noqa: PLC0415

        sample = NumpySample(array=np.array([[0.2, 0.5, 0.3]]), sample_axis=0)
        out = _raps_score_dispatch(sample, randomized=False, lambda_reg=0.0, k_reg=0)
        assert np.isfinite(out).all()


# Non-randomized RAPS scores for lambda = 0.2, as (k_reg, scores of all labels, scores of the true labels).
# The values were produced by running the official implementation of the RAPS paper (Angelopoulos, Bates, Malik
# and Jordan, ICLR 2021), https://github.com/aangelopoulos/conformal_classification (conformal.py at commit
# 881eba9), on RAPS_PROBS:
# ``penalties = np.zeros((1, 4)); penalties[:, k_reg:] += 0.2`` as in ``ConformalModel.__init__``,
# ``cumsum + np.cumsum(penalties, axis=1)`` as in ``gcq`` for all labels, and ``giq`` with its uniform draw fixed
# to one for the true labels. This is the cumulative sorted probability plus ``lambda * max(0, rank - k_reg)``
# with the rank counted from one (Algorithm 2 of the paper).
RAPS_PROBS = np.array([[0.05, 0.50, 0.15, 0.30], [0.35, 0.10, 0.30, 0.25]])
RAPS_LABELS = np.array([2, 1])
RAPS_LAMBDA = 0.2
RAPS_REFERENCE = [
    (0, [[1.80, 0.70, 1.55, 1.20], [0.55, 1.80, 1.05, 1.50]], [1.55, 1.80]),
    (1, [[1.60, 0.50, 1.35, 1.00], [0.35, 1.60, 0.85, 1.30]], [1.35, 1.60]),
    (2, [[1.40, 0.50, 1.15, 0.80], [0.35, 1.40, 0.65, 1.10]], [1.15, 1.40]),
    (3, [[1.20, 0.50, 0.95, 0.80], [0.35, 1.20, 0.65, 0.90]], [0.95, 1.20]),
    (4, [[1.00, 0.50, 0.95, 0.80], [0.35, 1.00, 0.65, 0.90]], [0.95, 1.00]),
    (5, [[1.00, 0.50, 0.95, 0.80], [0.35, 1.00, 0.65, 0.90]], [0.95, 1.00]),
]


@pytest.mark.parametrize(("k_reg", "expected_all", "expected_true"), RAPS_REFERENCE)
class TestRAPSPenalty:
    """The penalty starts with the label at rank ``k_reg + 1`` in every backend."""

    def test_numpy_matches_reference(
        self, k_reg: int, expected_all: list[list[float]], expected_true: list[float]
    ) -> None:
        from probly.conformal_scores.raps._common import numpy_compute_raps_score  # noqa: PLC0415

        scores = numpy_compute_raps_score(RAPS_PROBS, randomized=False, lambda_reg=RAPS_LAMBDA, k_reg=k_reg)
        np.testing.assert_allclose(scores, expected_all)
        true_scores = numpy_compute_raps_score(
            RAPS_PROBS, RAPS_LABELS, randomized=False, lambda_reg=RAPS_LAMBDA, k_reg=k_reg
        )
        np.testing.assert_allclose(true_scores, expected_true)

    def test_torch_matches_reference(
        self, k_reg: int, expected_all: list[list[float]], expected_true: list[float]
    ) -> None:
        torch = _torch()
        from probly.conformal_scores.raps._common import _raps_score_dispatch as dispatch  # noqa: PLC0415

        probs = torch.tensor(RAPS_PROBS)
        scores = dispatch(probs, randomized=False, lambda_reg=RAPS_LAMBDA, k_reg=k_reg)
        np.testing.assert_allclose(scores.numpy(), expected_all, atol=1e-6)
        true_scores = dispatch(probs, torch.tensor(RAPS_LABELS), randomized=False, lambda_reg=RAPS_LAMBDA, k_reg=k_reg)
        np.testing.assert_allclose(true_scores.numpy(), expected_true, atol=1e-6)

    def test_jax_matches_reference(
        self, k_reg: int, expected_all: list[list[float]], expected_true: list[float]
    ) -> None:
        _, jnp = _jax_modules()
        from probly.conformal_scores.raps._common import _raps_score_dispatch as dispatch  # noqa: PLC0415

        probs = jnp.asarray(RAPS_PROBS)
        scores = dispatch(probs, randomized=False, lambda_reg=RAPS_LAMBDA, k_reg=k_reg)
        np.testing.assert_allclose(np.asarray(scores), expected_all, atol=1e-6)
        true_scores = dispatch(probs, jnp.asarray(RAPS_LABELS), randomized=False, lambda_reg=RAPS_LAMBDA, k_reg=k_reg)
        np.testing.assert_allclose(np.asarray(true_scores), expected_true, atol=1e-6)


def _assert_randomized_within_reference(scores: np.ndarray, expected_all: list[list[float]]) -> None:
    """Assert that randomized scores lie between the reference minus the label's probability and the reference."""
    upper = np.asarray(expected_all)
    assert np.all(scores <= upper + 1e-6)
    assert np.all(scores >= upper - RAPS_PROBS - 1e-6)


@pytest.mark.parametrize(("k_reg", "expected_all"), [(k_reg, scores) for k_reg, scores, _ in RAPS_REFERENCE])
class TestRAPSRandomized:
    """Randomization subtracts a fraction of the label's own probability and leaves the penalty unchanged."""

    def test_numpy_within_reference(self, k_reg: int, expected_all: list[list[float]]) -> None:
        from probly.conformal_scores.raps._common import numpy_compute_raps_score  # noqa: PLC0415

        scores = numpy_compute_raps_score(RAPS_PROBS, randomized=True, lambda_reg=RAPS_LAMBDA, k_reg=k_reg)
        _assert_randomized_within_reference(scores, expected_all)

    def test_torch_within_reference(self, k_reg: int, expected_all: list[list[float]]) -> None:
        torch = _torch()
        from probly.conformal_scores.raps._common import _raps_score_dispatch as dispatch  # noqa: PLC0415

        scores = dispatch(torch.tensor(RAPS_PROBS), randomized=True, lambda_reg=RAPS_LAMBDA, k_reg=k_reg)
        _assert_randomized_within_reference(scores.numpy(), expected_all)

    def test_jax_within_reference(self, k_reg: int, expected_all: list[list[float]]) -> None:
        _, jnp = _jax_modules()
        from probly.conformal_scores.raps._common import _raps_score_dispatch as dispatch  # noqa: PLC0415

        scores = dispatch(jnp.asarray(RAPS_PROBS), randomized=True, lambda_reg=RAPS_LAMBDA, k_reg=k_reg)
        _assert_randomized_within_reference(np.asarray(scores), expected_all)
