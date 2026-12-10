import numpy as np
import pytest

from bondiq.evaluation import interval_metrics


def test_perfect_coverage():
    result = interval_metrics(
        actual=[100, 105],
        lower=[98, 103],
        upper=[102, 107]
    )

    assert result["coverage"] == 1.0
    assert result["mean_width"] == 4.0
    assert result["winkler_score"] == 4.0


def test_upper_miss():
    result = interval_metrics(
        actual=[104],
        lower=[98],
        upper=[102],
        alpha=0.1
    )

    assert result["coverage"] == 0.0
    assert result["winkler_score"] == 44.0
    assert result["upper_miss_rate"] == 1.0


def test_lower_miss():
    result = interval_metrics(
        actual=[96],
        lower=[98],
        upper=[102],
        alpha=0.1
    )

    assert result["coverage"] == 0.0
    assert result["winkler_score"] == 44.0
    assert result["lower_miss_rate"] == 1.0


def test_inclusive_boundaries():
    result = interval_metrics(
        actual=[98, 102],
        lower=[98, 98],
        upper=[102, 102]
    )

    assert result["coverage"] == 1.0


def test_partial_coverage():
    result = interval_metrics(
        actual=[100, 104],
        lower=[98, 98],
        upper=[102, 102]
    )

    assert result["coverage"] == 0.5
    assert result["winkler_score"] == 24.0


@pytest.mark.parametrize(
    "actual,lower,upper",
    [
        ([], [], []),
        ([100, 101], [98], [102]),
        ([100], [102], [98]),
        ([np.nan], [98], [102]),
        ([100], [-np.inf], [102])
    ]
)
def test_invalid_inputs(actual, lower, upper):
    with pytest.raises(ValueError):
        interval_metrics(actual, lower, upper)
