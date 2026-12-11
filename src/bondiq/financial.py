"""Point-in-time financial valuation and risk features."""

import numpy as np
import pandas as pd

from bondiq.features import ALL_FEATURES


FINANCIAL_FEATURES = ALL_FEATURES + [
    "yield_move",
    "yield_factor_coverage",
    "dc_adjustment",
    "dc_used"
]


class FinancialFactors:
    """Precomputed yield and risk factors from a reference panel."""

    def __init__(
        self,
        reference,
        risk_normalizer,
        min_bonds=5
    ):

        if (
            not np.isfinite(risk_normalizer)
            or risk_normalizer <= 0
        ):
            raise ValueError("Invalid risk normalizer")

        if not isinstance(min_bonds, int) or min_bonds < 1:
            raise ValueError("Invalid minimum bond count")

        df = reference[
            ["cusip_id", "trd_exctn_dt", "pr", "ytm"]
        ].copy()

        df["trd_exctn_dt"] = pd.to_datetime(
            df["trd_exctn_dt"]
        )

        if df[
            ["cusip_id", "trd_exctn_dt", "pr"]
        ].isna().any().any():
            raise ValueError("Missing reference values")

        if df.duplicated(
            ["cusip_id", "trd_exctn_dt"]
        ).any():
            raise ValueError("Duplicate reference observations")

        if (
            not np.isfinite(df["pr"]).all()
            or (df["pr"] <= 0).any()
        ):
            raise ValueError("Invalid reference prices")

        df = df.sort_values(
            ["cusip_id", "trd_exctn_dt"]
        ).reset_index(drop=True)

        calendar = pd.DatetimeIndex(
            df["trd_exctn_dt"].unique()
        ).sort_values()

        self.dates = calendar.to_numpy(
            dtype="datetime64[ns]"
        )

        df["session"] = calendar.get_indexer(
            df["trd_exctn_dt"]
        )

        grouped = df.groupby("cusip_id")

        previous_session = grouped[
            "session"
        ].shift(1)

        previous_yield = grouped["ytm"].shift(1)

        previous_price = grouped["pr"].shift(1)

        consecutive = (
            df["session"] - previous_session == 1
        )

        df["yield_change"] = (
            df["ytm"] - previous_yield
        )

        df["abs_return"] = np.abs(
            np.log(
                df["pr"].astype(float)
                / previous_price.astype(float)
            )
        )

        # Daily yield movement.

        yield_valid = (
            consecutive
            & np.isfinite(df["ytm"])
            & np.isfinite(previous_yield)
            & np.isfinite(df["yield_change"])
        )

        self.yield_history = (
            df.loc[yield_valid]
            .groupby("trd_exctn_dt")
            .agg(
                yield_move=("yield_change", "median"),
                contributing_bonds=("yield_change", "size")
            )
            .reindex(calendar)
        )

        self.yield_history["contributing_bonds"] = (
            self.yield_history["contributing_bonds"]
            .fillna(0)
        )

        available = (
            self.yield_history["contributing_bonds"]
            >= min_bonds
        ).to_numpy()

        daily_move = np.where(
            available,
            self.yield_history[
                "yield_move"
            ].to_numpy(dtype=float),
            0.0
        )

        self.move_prefix = np.r_[
            0.0, np.cumsum(daily_move)
        ]

        self.count_prefix = np.r_[
            0, np.cumsum(available.astype(np.int64))
        ]

        # Trailing market-risk proxy.

        risk_valid = (
            consecutive
            & np.isfinite(df["abs_return"])
        )

        self.risk_history = (
            df.loc[risk_valid]
            .groupby("trd_exctn_dt")
            .agg(
                daily_risk=("abs_return", "median"),
                bond_count=("abs_return", "size")
            )
            .reindex(calendar)
        )

        self.risk_history["daily_risk"] = (
            self.risk_history["daily_risk"].where(
                self.risk_history["bond_count"]
                >= min_bonds
            )
        )

        self.risk_history["rolling_risk"] = (
            self.risk_history["daily_risk"]
            .rolling(20, min_periods=5)
            .mean()
        )

        self.risk_multiplier = (
            self.risk_history["rolling_risk"]
            .div(risk_normalizer)
            .clip(0.5, 2.5)
            .to_numpy(dtype=float)
        )

        # Protect cached computational arrays.

        for arr in [
            self.dates,
            self.move_prefix,
            self.count_prefix,
            self.risk_multiplier
        ]:
            arr.setflags(write=False)

    def augment(self, features):
        """Add financial features to valid historical requests."""

        f = features.copy()

        s = f["previous_date"].to_numpy(
            dtype="datetime64[ns]"
        )

        t = f["valuation_date"].to_numpy(
            dtype="datetime64[ns]"
        )

        if (
            np.isnat(s).any()
            or np.isnat(t).any()
            or np.any(s >= t)
        ):
            raise ValueError("Invalid temporal boundaries")

        # Strict information interval: s < d < t.

        left = np.searchsorted(
            self.dates, s, side="right"
        )

        right = np.searchsorted(
            self.dates, t, side="left"
        )

        sessions = right - left

        move = (
            self.move_prefix[right]
            - self.move_prefix[left]
        )

        usable = (
            self.count_prefix[right]
            - self.count_prefix[left]
        )

        coverage = np.divide(
            usable,
            sessions,
            out=np.zeros(len(f), dtype=float),
            where=sessions > 0
        )

        price = f["lag_pr"].to_numpy(dtype=float)

        duration = f[
            "lag_mod_dur"
        ].to_numpy(dtype=float)

        convexity = f[
            "lag_convexity"
        ].to_numpy(dtype=float)

        # Original structural market estimator.

        fallback = (
            price
            + f["market_price_change"].to_numpy(dtype=float)
        )

        with np.errstate(
            invalid="ignore", over="ignore"
        ):

            linear = price * (
                1 - duration * move
            )

            quadratic = price * (
                1
                - duration * move
                + 0.5 * convexity * move**2
            )

        duration_valid = (
            np.isfinite(duration)
            & (duration > 0)
            & (sessions > 0)
            & (coverage >= 0.8)
            & np.isfinite(linear)
            & (linear > 0)
        )

        convexity_valid = (
            duration_valid
            & np.isfinite(convexity)
            & (convexity >= 0)
            & np.isfinite(quadratic)
            & (quadratic > 0)
        )

        duration_point = np.where(
            duration_valid,
            linear,
            fallback
        )

        dc = np.where(
            convexity_valid,
            quadratic,
            duration_point
        )

        f["yield_move"] = move
        f["yield_factor_coverage"] = coverage
        f["dc_point"] = dc
        f["dc_adjustment"] = dc - price
        f["dc_used"] = convexity_valid.astype(float)
        f["duration_used"] = duration_valid

        f[FINANCIAL_FEATURES] = (
            f[FINANCIAL_FEATURES].replace(
                [np.inf, -np.inf], np.nan
            )
        )

        return f

    def uncertainty_scale(self, features):
        """Compute strictly historical instrument-risk scales."""

        t = features["valuation_date"].to_numpy(
            dtype="datetime64[ns]"
        )

        if np.isnat(t).any():
            raise ValueError("Missing valuation dates")

        # Most recent reference session strictly before t.

        idx = np.searchsorted(
            self.dates, t, side="left"
        ) - 1

        market = np.ones(len(features), dtype=float)

        has_previous = idx >= 0

        market[has_previous] = (
            self.risk_multiplier[idx[has_previous]]
        )

        risk_available = (
            has_previous & np.isfinite(market)
        )

        market = np.where(
            risk_available, market, 1.0
        )

        price = features[
            "lag_pr"
        ].to_numpy(dtype=float)

        duration = features[
            "lag_mod_dur"
        ].to_numpy(dtype=float)

        instrument = np.ones(len(features))

        valid = (
            np.isfinite(price)
            & np.isfinite(duration)
            & (price > 0)
            & (duration > 0)
        )

        instrument[valid] = np.sqrt(
            (duration[valid] / 5.0)
            * (price[valid] / 100.0)
        )

        instrument = np.clip(
            instrument, 0.5, 2.0
        )

        gap = features[
            "days_since_trade"
        ].to_numpy(dtype=float)

        if not np.isfinite(gap).all() or np.any(gap <= 0):
            raise ValueError("Invalid observation gaps")

        scale = gap**0.35 * market * instrument

        return scale, market, instrument, risk_available


def predict_gated(features, hybrid_model):
    """Apply residual ML only to requests with gaps >= 4."""

    dc = features["dc_point"].to_numpy(
        dtype=float
    )

    point = dc.copy()

    gate = (
        features["days_since_trade"]
        .to_numpy(dtype=float) >= 4
    )

    hybrid_used = np.zeros(
        len(features), dtype=bool
    )

    indices = np.flatnonzero(gate)

    if len(indices):

        correction = hybrid_model.predict(
            features.iloc[indices][FINANCIAL_FEATURES]
        )

        candidate = dc[indices] + correction

        valid = (
            np.isfinite(candidate)
            & (candidate > 0)
        )

        selected = indices[valid]

        point[selected] = candidate[valid]

        hybrid_used[selected] = True

    return point, hybrid_used
