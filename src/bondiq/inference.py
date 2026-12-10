"""BondIQ arbitrary-date financial inference engine."""

import numpy as np
import pandas as pd

from bondiq.features import (
    HistoricalFeatureStore,
    BASE_FEATURES,
    ALL_FEATURES
)

from bondiq.models import (
    MODEL_NAMES,
    predict_prices
)



class ValuationEngine:
    """Reusable bond valuation and uncertainty engine."""

    def __init__(
        self,
        observations,
        bundle,
        reference=None
    ):

        if bundle.get("schema_version") != 1:
            raise ValueError("Unsupported artifact version")

        if bundle["base_features"] != BASE_FEATURES:
            raise ValueError("Base feature schema mismatch")

        if bundle["all_features"] != ALL_FEATURES:
            raise ValueError("Market feature schema mismatch")

        if bundle["default_model"] not in MODEL_NAMES:
            raise ValueError("Invalid default model")

        if not 0 < bundle["alpha"] < 1:
            raise ValueError("Invalid calibration alpha")

        for name in MODEL_NAMES:

            q = bundle["quantiles"][name]

            if not np.isfinite(q) or q < 0:
                raise ValueError("Invalid model quantile")

        self.bundle = bundle

        self.store = HistoricalFeatureStore(
            observations=observations,
            reference=reference,
            min_market_bonds=bundle[
                "min_market_bonds"
            ]
        )

        self.supported_start = pd.Timestamp(
            bundle["calibration_end"]
        )

        self.supported_end = (
            self.store.market_history.index.max()
        )

    def value(self, requests, model_name=None):
        """Return valuations in the original request order."""

        if model_name is None:
            model_name = self.bundle["default_model"]

        if model_name not in MODEL_NAMES:
            raise ValueError(
                f"Unknown model: {model_name}"
            )

        features = self.store.features(requests)

        n = len(features)

        flags = [[] for _ in range(n)]

        eligible = np.ones(n, dtype=bool)

        for i, row in enumerate(
            features.itertuples(index=False)
        ):

            if not row.has_history:
                flags[i].append("NO_HISTORY")
                eligible[i] = False

            if row.valuation_date < self.supported_start:
                flags[i].append(
                    "BEFORE_CALIBRATION_CUTOFF"
                )
                eligible[i] = False

            if row.valuation_date > self.supported_end:
                flags[i].append(
                    "BEYOND_REFERENCE_HISTORY"
                )
                eligible[i] = False

            if not row.has_history:
                continue

            gap = row.days_since_trade

            if gap >= 30:
                flags[i].append("STALE_PRICE")

            if gap >= 90:
                flags[i].append("EXTREME_STALENESS")

            if gap > 365:
                flags[i].append(
                    "STALENESS_LIMIT_EXCEEDED"
                )
                eligible[i] = False

            if gap >= 7:

                if row.market_sessions == 0:
                    flags[i].append(
                        "NO_MARKET_INFORMATION"
                    )

                elif row.market_coverage < 0.8:
                    flags[i].append(
                        "LOW_MARKET_COVERAGE"
                    )

            maturity = row.lag_bond_maturity

            if (
                np.isfinite(maturity)
                and gap >= maturity * 365.25
            ):
                flags[i].append("POSSIBLY_MATURED")

        point = np.full(n, np.nan)
        lower = np.full(n, np.nan)
        upper = np.full(n, np.nan)

        indices = np.flatnonzero(eligible)

        if len(indices):

            valid_features = features.iloc[indices]

            predictions = predict_prices(
                valid_features,
                self.bundle,
                model_name
            )

            good = (
                np.isfinite(predictions)
                & (predictions >= 0)
            )

            for idx in indices[~good]:

                flags[idx].append(
                    "INVALID_MODEL_PREDICTION"
                )

                eligible[idx] = False

            indices = indices[good]
            predictions = predictions[good]

            if len(indices):

                scales = np.sqrt(
                    features.iloc[indices][
                        "days_since_trade"
                    ].to_numpy(dtype=float)
                )

                q = self.bundle[
                    "quantiles"
                ][model_name]

                # Isolate numerical interval failures
                # instead of rejecting the entire batch.

                with np.errstate(
                    over="ignore",
                    invalid="ignore"
                ):

                    half_width = q * scales

                    lo = predictions - half_width
                    hi = predictions + half_width

                interval_good = (
                    np.isfinite(lo)
                    & np.isfinite(hi)
                    & (lo <= predictions)
                    & (predictions <= hi)
                )

                for idx in indices[~interval_good]:

                    flags[idx].append(
                        "INVALID_INTERVAL"
                    )

                    eligible[idx] = False

                indices = indices[interval_good]

                predictions = predictions[interval_good]
                lo = lo[interval_good]
                hi = hi[interval_good]

                for idx in indices[lo < 0]:

                    flags[idx].append(
                        "LOWER_BOUND_CLIPPED"
                    )

                point[indices] = predictions
                lower[indices] = np.maximum(lo, 0)
                upper[indices] = hi

        status = [
            (
                "ABSTAIN"
                if not eligible[i]
                else "WARNING"
                if flags[i]
                else "OK"
            )
            for i in range(n)
        ]

        output = features[
            [
                "cusip_id",
                "valuation_date",
                "previous_date",
                "lag_pr",
                "days_since_trade",
                "market_log_move",
                "market_sessions",
                "market_coverage",
                "market_price_change"
            ]
        ].copy()

        output["model"] = model_name
        output["estimated_price"] = point
        output["lower_bound"] = lower
        output["upper_bound"] = upper

        output["nominal_coverage"] = (
            1 - self.bundle["alpha"]
        )

        output["conformal_quantile"] = (
            self.bundle["quantiles"][model_name]
        )

        output["status"] = status
        output["warnings"] = flags

        valid = eligible

        # Financial and numerical invariants.
        if valid.any():

            assert np.isfinite(point[valid]).all()
            assert np.isfinite(lower[valid]).all()
            assert np.isfinite(upper[valid]).all()

            assert np.all(lower[valid] >= 0)
            assert np.all(
                lower[valid] <= point[valid]
            )
            assert np.all(
                point[valid] <= upper[valid]
            )

        assert np.isnan(point[~valid]).all()
        assert np.isnan(lower[~valid]).all()
        assert np.isnan(upper[~valid]).all()

        return output

    def value_one(
        self,
        cusip_id,
        valuation_date,
        model_name=None
    ):
        """Convenience wrapper around batch inference."""

        requests = pd.DataFrame({
            "cusip_id": [cusip_id],
            "valuation_date": [valuation_date]
        })

        result = self.value(
            requests,
            model_name=model_name
        )

        return result.iloc[0].to_dict()
