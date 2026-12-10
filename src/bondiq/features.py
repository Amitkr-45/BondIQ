"""Point-in-time historical features for training and inference."""

import numpy as np
import pandas as pd

from bondiq.market_features import (
    MARKET_FEATURES,
    build_market_history,
    market_features
)


LAG_COLUMNS = [
    "pr",
    "ytm",
    "credit_spread",
    "bond_maturity",
    "mod_dur",
    "convexity",
    "trade_count",
    "qvolume",
    "bond_age",
    "bond_amt_outstanding"
]

BASE_FEATURES = [
    "lag_pr",
    "lag_ytm",
    "lag_credit_spread",
    "lag_bond_maturity",
    "lag_mod_dur",
    "lag_convexity",
    "lag_trade_count",
    "log_lag_volume",
    "lag_bond_age",
    "log_lag_amount",
    "days_since_trade",
    "previous_price_change"
]

ALL_FEATURES = BASE_FEATURES + MARKET_FEATURES


def _validate_dates(values):

    dates = pd.to_datetime(
        values,
        errors="raise"
    )

    if dates.isna().any():
        raise ValueError("Missing dates")

    if dates.dt.tz is not None:
        raise ValueError("Timezone-aware dates unsupported")

    if not (dates == dates.dt.normalize()).all():
        raise ValueError("Dates must have daily resolution")

    return dates.astype("datetime64[ns]")


def _validate_identifiers(values):

    if values.isna().any():
        raise ValueError("Missing bond identifiers")

    if not values.map(
        lambda value: isinstance(value, str)
        and bool(value.strip())
    ).all():
        raise ValueError("Invalid bond identifiers")

    return values.astype(object)


class HistoricalFeatureStore:
    """Reusable point-in-time historical feature store."""

    def __init__(
        self,
        observations,
        reference=None,
        min_market_bonds=5
    ):

        required = [
            "cusip_id",
            "trd_exctn_dt"
        ] + LAG_COLUMNS

        missing = set(required) - set(
            observations.columns
        )

        if missing:
            raise ValueError(
                f"Missing historical columns: {sorted(missing)}"
            )

        if len(observations) == 0:
            raise ValueError("Historical data is empty")

        df = observations[required].copy()

        df["cusip_id"] = _validate_identifiers(
            df["cusip_id"]
        )

        df["trd_exctn_dt"] = _validate_dates(
            df["trd_exctn_dt"]
        )

        for col in LAG_COLUMNS:
            df[col] = pd.to_numeric(
                df[col],
                errors="raise"
            )

        if df.duplicated(
            ["cusip_id", "trd_exctn_dt"]
        ).any():
            raise ValueError(
                "Duplicate historical bond-date pairs"
            )

        if (
            not np.isfinite(df["pr"]).all()
            or (df["pr"] <= 0).any()
        ):
            raise ValueError("Invalid historical prices")

        df = df.sort_values(
            ["cusip_id", "trd_exctn_dt"]
        ).reset_index(drop=True)

        grouped = df.groupby("cusip_id")

        df["previous_price_change"] = (
            df["pr"] - grouped["pr"].shift(1)
        )

        rename = {
            col: f"lag_{col}"
            for col in LAG_COLUMNS
        }

        rename["trd_exctn_dt"] = "previous_date"

        self.history = df.rename(
            columns=rename
        ).sort_values(
            "previous_date",
            kind="stable"
        ).reset_index(drop=True)

        if reference is None:
            reference = observations

        self.market_history = build_market_history(
            reference,
            min_bonds=min_market_bonds
        )

    def features(self, requests):
        """Generate features using strictly earlier observations."""

        required = [
            "cusip_id",
            "valuation_date"
        ]

        missing = set(required) - set(
            requests.columns
        )

        if missing:
            raise ValueError(
                f"Missing request columns: {sorted(missing)}"
            )

        if len(requests) == 0:
            raise ValueError("No valuation requests")

        query = requests[required].copy()

        query["cusip_id"] = _validate_identifiers(
            query["cusip_id"]
        )

        query["valuation_date"] = _validate_dates(
            query["valuation_date"]
        )

        query["_request_id"] = np.arange(
            len(query)
        )

        query = query.sort_values(
            "valuation_date",
            kind="stable"
        )

        result = pd.merge_asof(
            query,
            self.history,
            left_on="valuation_date",
            right_on="previous_date",
            by="cusip_id",
            direction="backward",
            allow_exact_matches=False
        )

        result = result.sort_values(
            "_request_id"
        ).reset_index(drop=True)

        result["has_history"] = (
            result["previous_date"].notna()
        )

        result["days_since_trade"] = (
            result["valuation_date"]
            - result["previous_date"]
        ).dt.days

        result["log_lag_volume"] = np.log1p(
            result["lag_qvolume"].clip(lower=0)
        )

        result["log_lag_amount"] = np.log1p(
            result[
                "lag_bond_amt_outstanding"
            ].clip(lower=0)
        )

        for col in MARKET_FEATURES:
            result[col] = np.nan

        valid = result["has_history"]

        if valid.any():

            extra = market_features(
                self.market_history,
                result.loc[valid, "previous_date"],
                result.loc[valid, "valuation_date"],
                result.loc[valid, "lag_pr"]
            )

            for col in MARKET_FEATURES:
                result.loc[valid, col] = (
                    extra[col].to_numpy()
                )

        result[ALL_FEATURES] = (
            result[ALL_FEATURES].replace(
                [np.inf, -np.inf],
                np.nan
            )
        )

        if valid.any():

            assert (
                result.loc[valid, "previous_date"]
                < result.loc[valid, "valuation_date"]
            ).all()

            assert (
                result.loc[valid, "days_since_trade"] > 0
            ).all()

        return result.drop(
            columns="_request_id"
        )
