import numpy as np
import pytest

from hypothesis import given, strategies as st

from bondiq.calibration import (
    conformal_quantile,
    fit_normalized_calibrator,
    normalized_intervals
)


def test_exact_normalized_quantile():

    residuals = np.arange(1, 10, dtype=float)
    scales = np.full(9, 2.0)

    q = fit_normalized_calibrator(
        residuals, scales, alpha=0.2
    )

    assert q == pytest.approx(4.0)


def test_constant_scale_equivalence():

    residuals = np.arange(1, 20, dtype=float)

    global_q = conformal_quantile(
        residuals, alpha=0.1
    )

    scales = np.full(len(residuals), 3.0)

    q = fit_normalized_calibrator(
        residuals, scales, alpha=0.1
    )

    assert q * 3.0 == pytest.approx(global_q)


def test_adaptive_interval_width():

    lower, upper = normalized_intervals(
        predictions=[100, 100],
        scales=[1, 4],
        quantile=2
    )

    np.testing.assert_allclose(lower, [98, 92])
    np.testing.assert_allclose(upper, [102, 108])


@pytest.mark.parametrize(
    "scales",
    [[0], [-1], [np.nan], [np.inf]]
)
def test_invalid_calibration_scales(scales):

    with pytest.raises(ValueError):
        fit_normalized_calibrator([1], scales)


def test_mismatched_lengths():

    with pytest.raises(ValueError):
        fit_normalized_calibrator([1, 2], [1])


@pytest.mark.parametrize(
    "quantile",
    [-1, np.nan, np.inf]
)
def test_invalid_quantile(quantile):

    with pytest.raises(ValueError):
        normalized_intervals([100], [1], quantile)


def test_invalid_inference_scale():

    with pytest.raises(ValueError):
        normalized_intervals([100], [0], 2)


@given(
    st.floats(
        min_value=0,
        max_value=1000,
        allow_nan=False,
        allow_infinity=False
    ),
    st.floats(
        min_value=0.01,
        max_value=100,
        allow_nan=False,
        allow_infinity=False
    )
)
def test_interval_ordering(price, scale):

    lower, upper = normalized_intervals(
        [price], [scale], quantile=1.5
    )

    assert lower[0] <= price <= upper[0]


def test_batch_single_parity():

    prices = [90, 100, 110]
    scales = [1, 2, 5]

    lower, upper = normalized_intervals(
        prices, scales, 2
    )

    for i in range(len(prices)):

        lo, hi = normalized_intervals(
            [prices[i]], [scales[i]], 2
        )

        assert lo[0] == pytest.approx(lower[i])
        assert hi[0] == pytest.approx(upper[i])
