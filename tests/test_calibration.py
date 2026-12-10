import numpy as np
import pytest

from hypothesis import given, strategies as st

from bondiq.calibration import (
    conformal_quantile,
    assign_gap_groups,
    fit_group_calibrator,
)


def test_exact_conformal_quantile():
    residuals = np.arange(1, 10, dtype=float)

    # n = 9, alpha = 0.2
    # k = ceil(10 * 0.8) = 8

    q = conformal_quantile(residuals, alpha=0.2)

    assert q == pytest.approx(8.0)


def test_quantile_is_order_independent():
    residuals = np.array([9, 2, 5, 1, 8, 3, 7, 4, 6])

    q = conformal_quantile(residuals, alpha=0.2)

    assert q == pytest.approx(8.0)


def test_insufficient_calibration_data():
    with pytest.raises(ValueError):
        conformal_quantile([1.0, 2.0], alpha=0.1)


@pytest.mark.parametrize("alpha", [0, 1, -0.1, 1.1, np.nan])
def test_invalid_alpha(alpha):
    with pytest.raises(ValueError):
        conformal_quantile([1, 2, 3], alpha=alpha)


@pytest.mark.parametrize(
    "residuals",
    [
        [],
        [1, -2, 3],
        [1, np.nan, 3],
        [1, np.inf, 3],
    ]
)
def test_invalid_residuals(residuals):
    with pytest.raises(ValueError):
        conformal_quantile(residuals, alpha=0.2)


def test_gap_boundaries():
    gaps = [1, 3, 4, 7, 8, 14, 15, 30, 31, 100]

    expected = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]

    np.testing.assert_array_equal(
        assign_gap_groups(gaps),
        expected
    )


@pytest.mark.parametrize(
    "gaps",
    [[0], [-1], [np.nan], [np.inf], [1.5]]
)
def test_invalid_gaps(gaps):
    with pytest.raises(ValueError):
        assign_gap_groups(gaps)


def test_group_specific_quantiles():
    residuals = np.concatenate([
        np.arange(1, 10),
        np.arange(101, 110)
    ])

    gaps = np.array([1] * 9 + [40] * 9)

    model = fit_group_calibrator(
        residuals,
        gaps,
        alpha=0.2,
        min_group_size=9
    )

    assert model.group_quantiles[0] == pytest.approx(8)
    assert model.group_quantiles[4] == pytest.approx(108)


def test_missing_group_fallback():
    residuals = np.arange(1, 10)
    gaps = np.ones(9)

    model = fit_group_calibrator(
        residuals,
        gaps,
        alpha=0.2,
        min_group_size=9
    )

    lower, upper, fallback = model.intervals(
        [100.0],
        [40]
    )

    assert fallback[0]
    assert lower[0] == pytest.approx(92.0)
    assert upper[0] == pytest.approx(108.0)


def test_sparse_group_fallback():
    residuals = np.arange(1, 11)
    gaps = [1] * 9 + [40]

    model = fit_group_calibrator(
        residuals,
        gaps,
        alpha=0.2,
        min_group_size=9
    )

    _, _, fallback = model.intervals(
        [100, 100],
        [1, 40]
    )

    np.testing.assert_array_equal(
        fallback,
        [False, True]
    )


def test_mismatched_input_lengths():
    with pytest.raises(ValueError):
        fit_group_calibrator(
            [1, 2, 3],
            [1, 2],
            alpha=0.2
        )


def test_batch_single_inference_parity():
    model = fit_group_calibrator(
        np.arange(1, 10),
        np.ones(9),
        alpha=0.2,
        min_group_size=9
    )

    lower, upper, fallback = model.intervals(
        [90, 100],
        [1, 40]
    )

    for i, (price, gap) in enumerate(
        [(90, 1), (100, 40)]
    ):
        lo, hi, fb = model.intervals([price], [gap])

        assert lo[0] == pytest.approx(lower[i])
        assert hi[0] == pytest.approx(upper[i])
        assert fb[0] == fallback[i]


@given(
    st.lists(
        st.floats(
            min_value=0,
            max_value=100,
            allow_nan=False,
            allow_infinity=False
        ),
        min_size=10,
        max_size=100
    )
)
def test_quantile_matches_sorted_order_statistic(scores):
    import math

    expected_rank = math.ceil(
        (len(scores) + 1) * 0.9
    )

    expected = sorted(scores)[expected_rank - 1]

    assert conformal_quantile(
        scores,
        alpha=0.1
    ) == pytest.approx(expected)


@given(
    st.floats(
        min_value=0,
        max_value=1000,
        allow_nan=False,
        allow_infinity=False
    ),
    st.integers(min_value=1, max_value=1000)
)
def test_interval_ordering_property(price, gap):
    model = fit_group_calibrator(
        np.arange(1, 10),
        np.ones(9),
        alpha=0.2,
        min_group_size=9
    )

    lower, upper, _ = model.intervals(
        [price],
        [gap]
    )

    assert lower[0] <= price <= upper[0]
