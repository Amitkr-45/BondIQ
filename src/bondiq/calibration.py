"""Conformal uncertainty calibration for bond valuations."""

from dataclasses import dataclass
import math

import numpy as np


GAP_BOUNDARIES = np.array([3, 7, 14, 30])

GAP_LABELS = (
    "1-3",
    "4-7",
    "8-14",
    "15-30",
    "31+"
)


def _finite_vector(values, name):
    """Validate a one-dimensional finite numeric array."""

    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")

    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")

    return array


def conformal_quantile(residuals, alpha=0.1):
    """Return the finite-sample conformal order statistic."""

    scores = _finite_vector(
        residuals,
        "residuals"
    )

    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between 0 and 1")

    if len(scores) == 0:
        raise ValueError("Calibration residuals are empty")

    if np.any(scores < 0):
        raise ValueError("Residuals must be non-negative")

    n = len(scores)

    k = math.ceil((n + 1) * (1 - alpha))

    if k > n:
        raise ValueError(
            "Insufficient calibration observations "
            "for a finite interval at this coverage"
        )

    return float(
        np.partition(scores, k - 1)[k - 1]
    )


def assign_gap_groups(gaps):
    """Map positive integer trading gaps to group IDs."""

    gaps = _finite_vector(gaps, "gaps")

    if np.any(gaps <= 0):
        raise ValueError("Trading gaps must be positive")

    if np.any(gaps != np.floor(gaps)):
        raise ValueError("Trading gaps must be whole days")

    return np.searchsorted(
        GAP_BOUNDARIES,
        gaps,
        side="left"
    )


@dataclass(frozen=True)
class GroupCalibrator:
    """Fitted group-conditional uncertainty calibrator."""

    alpha: float
    global_quantile: float
    group_quantiles: dict
    group_counts: dict
    min_group_size: int

    def intervals(self, predictions, gaps):
        """Return lower bounds, upper bounds and fallback flags."""

        predictions = _finite_vector(
            predictions,
            "predictions"
        )

        groups = assign_gap_groups(gaps)

        if len(predictions) != len(groups):
            raise ValueError(
                "Predictions and gaps must have equal lengths"
            )

        quantiles = np.full(
            len(predictions),
            self.global_quantile,
            dtype=float
        )

        fallback = np.ones(
            len(predictions),
            dtype=bool
        )

        for group, q in self.group_quantiles.items():
            mask = groups == group

            quantiles[mask] = q
            fallback[mask] = False

        lower = predictions - quantiles
        upper = predictions + quantiles

        return lower, upper, fallback


def fit_group_calibrator(
    residuals,
    gaps,
    alpha=0.1,
    min_group_size=50
):
    """Fit global and group-specific calibration quantiles."""

    scores = _finite_vector(
        residuals,
        "residuals"
    )

    groups = assign_gap_groups(gaps)

    if len(scores) != len(groups):
        raise ValueError(
            "Residuals and gaps must have equal lengths"
        )

    if (
        not isinstance(min_group_size, int)
        or min_group_size < 1
    ):
        raise ValueError(
            "min_group_size must be a positive integer"
        )

    global_q = conformal_quantile(
        scores,
        alpha
    )

    group_quantiles = {}
    group_counts = {}

    for group in range(len(GAP_LABELS)):

        group_scores = scores[groups == group]

        n = len(group_scores)

        group_counts[group] = n

        if n < min_group_size:
            continue

        required_rank = math.ceil(
            (n + 1) * (1 - alpha)
        )

        if required_rank > n:
            continue

        group_quantiles[group] = conformal_quantile(
            group_scores,
            alpha
        )

    return GroupCalibrator(
        alpha=alpha,
        global_quantile=global_q,
        group_quantiles=group_quantiles,
        group_counts=group_counts,
        min_group_size=min_group_size
    )


def fit_normalized_calibrator(
    residuals,
    scales,
    alpha=0.1
):
    """Fit a conformal quantile using normalized residuals."""

    residuals = _finite_vector(residuals, "residuals")
    scales = _finite_vector(scales, "scales")

    if len(residuals) != len(scales):
        raise ValueError("Residuals and scales must match")

    if np.any(residuals < 0):
        raise ValueError("Residuals must be non-negative")

    if np.any(scales <= 0):
        raise ValueError("Scales must be strictly positive")

    normalized_scores = residuals / scales

    return conformal_quantile(
        normalized_scores,
        alpha=alpha
    )


def normalized_intervals(predictions, scales, quantile):
    """Construct input-dependent conformal intervals."""

    predictions = _finite_vector(
        predictions, "predictions"
    )

    scales = _finite_vector(scales, "scales")

    if len(predictions) != len(scales):
        raise ValueError("Predictions and scales must match")

    if np.any(scales <= 0):
        raise ValueError("Scales must be strictly positive")

    if not np.isfinite(quantile) or quantile < 0:
        raise ValueError("Invalid calibration quantile")

    half_width = quantile * scales

    lower = predictions - half_width
    upper = predictions + half_width

    if not (
        np.isfinite(lower).all()
        and np.isfinite(upper).all()
    ):
        raise ValueError("Non-finite prediction intervals")

    return lower, upper
