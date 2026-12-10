"""Point-in-time market movement features."""

import numpy as np
import pandas as pd


MARKET_FEATURES = [
    "market_log_move",
    "market_sessions",
    "market_coverage",
    "market_price_change"
]


def build_market_history(reference, min_bonds=5):
    """Construct a daily market movement proxy."""

    if not isinstance(min_bonds, int) or min_bonds < 1:
        raise ValueError("min_bonds must be positive")

    df = reference[
        ["cusip_id", "trd_exctn_dt", "pr"]
    ].copy()

    df["trd_exctn_dt"] = pd.to_datetime(
        df["trd_exctn_dt"]
    )

    if df.isna().any().any():
        raise ValueError("Missing reference data")

    if df.duplicated(
        ["cusip_id", "trd_exctn_dt"]
    ).any():
        raise ValueError("Duplicate bond-date pairs")

    if (
        not np.isfinite(df["pr"]).all()
        or (df["pr"] <= 0).any()
    ):
        raise ValueError("Invalid reference prices")

    df = df.sort_values(
        ["cusip_id", "trd_exctn_dt"]
    )

    calendar = pd.DatetimeIndex(
        df["trd_exctn_dt"].unique()
    ).sort_values()

    previous_session = pd.Series(
        calendar,
        index=calendar
    ).shift(1)

    grouped = df.groupby("cusip_id")

    df["previous_date"] = grouped[
        "trd_exctn_dt"
    ].shift(1)

    df["previous_price"] = grouped[
        "pr"
    ].shift(1)

    df["expected_previous_date"] = (
        df["trd_exctn_dt"].map(previous_session)
    )

    # Include only bonds observed on consecutive
    # dates in the reference panel calendar.

    eligible = df[
        df["previous_date"]
        == df["expected_previous_date"]
    ].copy()

    eligible["log_return"] = np.log(
        eligible["pr"].astype(float)
        / eligible["previous_price"].astype(float)
    )

    daily = eligible.groupby(
        "trd_exctn_dt"
    )["log_return"].agg(
        market_return="median",
        bond_count="count"
    )

    daily = daily.reindex(calendar)

    daily["bond_count"] = (
        daily["bond_count"].fillna(0).astype(int)
    )

    daily["available"] = (
        daily["bond_count"] >= min_bonds
    )

    # Missing market observations contribute zero
    # to the proxy, but remain explicitly flagged.

    daily["market_return"] = (
        daily["market_return"]
        .where(daily["available"], 0.0)
        .fillna(0.0)
    )

    daily.index.name = "date"

    return daily


def market_features(
    history,
    previous_dates,
    valuation_dates,
    previous_prices
):
    """Return market features using only dates s < d < t."""

    s = pd.DatetimeIndex(
        pd.to_datetime(previous_dates)
    ).to_numpy(dtype="datetime64[ns]")

    t = pd.DatetimeIndex(
        pd.to_datetime(valuation_dates)
    ).to_numpy(dtype="datetime64[ns]")

    prices = np.asarray(
        previous_prices,
        dtype=float
    )

    if not len(s) == len(t) == len(prices):
        raise ValueError("Input lengths must match")

    if np.isnat(s).any() or np.isnat(t).any():
        raise ValueError("Missing dates")

    if np.any(s >= t):
        raise ValueError(
            "Previous date must precede valuation date"
        )

    if (
        not np.isfinite(prices).all()
        or np.any(prices <= 0)
    ):
        raise ValueError("Invalid previous prices")

    dates = history.index.to_numpy(
        dtype="datetime64[ns]"
    )

    # Prefix sums allow efficient interval queries.

    return_prefix = np.concatenate([
        [0.0],
        np.cumsum(
            history["market_return"].to_numpy()
        )
    ])

    available_prefix = np.concatenate([
        [0],
        np.cumsum(
            history["available"].to_numpy(dtype=int)
        )
    ])

    # Exclude the previous observation date s.
    left = np.searchsorted(
        dates, s, side="right"
    )

    # Exclude the valuation date t.
    right = np.searchsorted(
        dates, t, side="left"
    )

    movement = (
        return_prefix[right]
        - return_prefix[left]
    )

    sessions = (
        available_prefix[right]
        - available_prefix[left]
    )

    possible_sessions = right - left

    coverage = np.divide(
        sessions,
        possible_sessions,
        out=np.zeros(len(s), dtype=float),
        where=possible_sessions > 0
    )

    adjustment = prices * np.expm1(movement)

    return pd.DataFrame({
        "market_log_move": movement,
        "market_sessions": sessions,
        "market_coverage": coverage,
        "market_price_change": adjustment
    })
