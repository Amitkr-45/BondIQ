"""Evaluation metrics for bond prediction intervals."""

import numpy as np


def interval_metrics(actual, lower, upper, alpha=0.1):
    """Calculate coverage, width and Winkler interval score."""

    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between 0 and 1")

    if not (
        actual.ndim == lower.ndim == upper.ndim == 1
    ):
        raise ValueError("Inputs must be one-dimensional")

    if not (
        len(actual) == len(lower) == len(upper)
    ):
        raise ValueError("Input lengths must match")

    if len(actual) == 0:
        raise ValueError("Cannot evaluate an empty dataset")

    for values in (actual, lower, upper):
        if not np.isfinite(values).all():
            raise ValueError("Non-finite evaluation values")

    if np.any(lower > upper):
        raise ValueError("Lower bounds exceed upper bounds")

    covered = (
        (actual >= lower) &
        (actual <= upper)
    )

    widths = upper - lower

    below_penalty = (
        2 / alpha
    ) * np.maximum(lower - actual, 0)

    above_penalty = (
        2 / alpha
    ) * np.maximum(actual - upper, 0)

    scores = (
        widths +
        below_penalty +
        above_penalty
    )

    coverage = float(np.mean(covered))

    return {
        "n": len(actual),
        "coverage": coverage,
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
        "winkler_score": float(np.mean(scores)),
        "coverage_error": abs(coverage - (1 - alpha)),
        "lower_miss_rate": float(np.mean(actual < lower)),
        "upper_miss_rate": float(np.mean(actual > upper))
    }
