"""BondIQ V2 financial and risk-adaptive inference engine."""

import numpy as np
import pandas as pd

from bondiq.features import HistoricalFeatureStore

from bondiq.financial import (
    FinancialFactors,
    FINANCIAL_FEATURES,
    predict_gated
)


class ValuationEngineV2:
    """Reusable financial hybrid bond valuation engine."""

    def __init__(
        self,
        observations,
        bundle,
        reference
    ):

        if bundle.get("schema_version") != 2:
            raise ValueError("Unsupported artifact version")

        if bundle["features"] != FINANCIAL_FEATURES:
            raise ValueError("Feature schema mismatch")

        if bundle["model_name"] != "GatedHybrid":
            raise ValueError("Unsupported V2 model")

        if bundle["calibration_method"] != "InstrumentRisk":
            raise ValueError("Unsupported calibration")

        if bundle["gate_days"] != 4:
            raise ValueError("Invalid gate configuration")

        if bundle["gap_power"] != 0.35:
            raise ValueError("Invalid gap power")

        self.alpha = float(bundle["alpha"])
        self.quantile = float(bundle["quantile"])

        if not 0 < self.alpha < 1:
            raise ValueError("Invalid calibration alpha")

        if (
            not np.isfinite(self.quantile)
            or self.quantile <= 0
        ):
            raise ValueError("Invalid conformal quantile")

        self.hybrid_model = bundle["hybrid_model"]

        if list(
            self.hybrid_model.feature_names_in_
        ) != FINANCIAL_FEATURES:
            raise ValueError("ML feature schema mismatch")

        self.store = HistoricalFeatureStore(
            observations=observations,
            reference=reference,
            min_market_bonds=bundle["min_market_bonds"]
        )

        self.factors = FinancialFactors(
            reference=reference,
            risk_normalizer=bundle["risk_normalizer"],
            min_bonds=bundle["min_market_bonds"]
        )

        self.supported_start = pd.Timestamp(
            bundle["calibration_end"]
        )

        self.supported_end = (
            self.store.market_history.index.max()
        )

    def value(self, requests):
        """Return valuations in the original request order."""

        f = self.store.features(requests)

        n = len(f)

        flags = [[] for _ in range(n)]

        eligible = np.ones(n, dtype=bool)

        def mark(mask, reason, reject=False):

            indices = np.flatnonzero(mask)

            for i in indices:
                flags[i].append(reason)

            if reject:
                eligible[indices] = False

        has_history = f["has_history"].to_numpy(
            dtype=bool
        )

        dates = f["valuation_date"]

        gaps = f["days_since_trade"].to_numpy(
            dtype=float
        )

        maturity = f["lag_bond_maturity"].to_numpy(
            dtype=float
        )

        sessions = f["market_sessions"].to_numpy(
            dtype=float
        )

        coverage = f["market_coverage"].to_numpy(
            dtype=float
        )

        # ======================================
        # 1. ELIGIBILITY AND RELIABILITY
        # ======================================

        mark(
            ~has_history,
            "NO_HISTORY",
            reject=True
        )

        mark(
            (dates < self.supported_start).to_numpy(),
            "BEFORE_CALIBRATION_CUTOFF",
            reject=True
        )

        mark(
            (dates > self.supported_end).to_numpy(),
            "BEYOND_REFERENCE_HISTORY",
            reject=True
        )

        mark(
            has_history & (gaps >= 30),
            "STALE_PRICE"
        )

        mark(
            has_history & (gaps >= 90),
            "EXTREME_STALENESS"
        )

        mark(
            has_history & (gaps > 365),
            "STALENESS_LIMIT_EXCEEDED",
            reject=True
        )

        mark(
            has_history
            & (gaps >= 7)
            & (sessions == 0),
            "NO_MARKET_INFORMATION"
        )

        mark(
            has_history
            & (gaps >= 7)
            & (sessions > 0)
            & (coverage < 0.8),
            "LOW_MARKET_COVERAGE"
        )

        mark(
            has_history
            & np.isfinite(maturity)
            & (gaps >= maturity * 365.25),
            "POSSIBLY_MATURED"
        )

        # ======================================
        # 2. ALLOCATE OUTPUT ARRAYS
        # ======================================

        point = np.full(n, np.nan)
        lower = np.full(n, np.nan)
        upper = np.full(n, np.nan)

        yield_move = np.full(n, np.nan)
        yield_coverage = np.full(n, np.nan)

        market_risk = np.full(n, np.nan)
        instrument_risk = np.full(n, np.nan)
        risk_scale = np.full(n, np.nan)

        method = np.full(n, "NONE", dtype=object)

        hybrid_used = np.zeros(n, dtype=bool)

        indices = np.flatnonzero(eligible)

        # ======================================
        # 3. FINANCIAL AND HYBRID INFERENCE
        # ======================================

        if len(indices):

            valid_features = self.factors.augment(
                f.iloc[indices]
            )

            predicted, used = predict_gated(
                valid_features,
                self.hybrid_model
            )

            scale, market, instrument, risk_available = (
                self.factors.uncertainty_scale(
                    valid_features
                )
            )

            duration_used = valid_features[
                "duration_used"
            ].to_numpy(dtype=bool)

            dc_used = valid_features[
                "dc_used"
            ].to_numpy(dtype=bool)

            financial_method = np.where(
                dc_used,
                "DurationConvexity",
                np.where(
                    duration_used,
                    "Duration",
                    "MarketPersistence"
                )
            ).astype(object)

            financial_method[used] = "FinancialHybrid"

            for i in indices[
                (~duration_used)
                & (gaps[indices] >= 7)
            ]:
                flags[i].append("YIELD_FACTOR_FALLBACK")

            for i in indices[
                duration_used & ~dc_used
            ]:
                flags[i].append("CONVEXITY_FALLBACK")

            for i in indices[
                (gaps[indices] >= 4) & ~used
            ]:
                flags[i].append("ML_CORRECTION_FALLBACK")

            for i in indices[~risk_available]:
                flags[i].append("MARKET_RISK_FALLBACK")

            # Save financial diagnostics.

            yield_move[indices] = valid_features[
                "yield_move"
            ].to_numpy(dtype=float)

            yield_coverage[indices] = valid_features[
                "yield_factor_coverage"
            ].to_numpy(dtype=float)

            market_risk[indices] = market
            instrument_risk[indices] = instrument
            risk_scale[indices] = scale

            # ==================================
            # 4. NUMERICAL FAULT ISOLATION
            # ==================================

            good_point = (
                np.isfinite(predicted)
                & (predicted >= 0)
            )

            for i in indices[~good_point]:

                flags[i].append(
                    "INVALID_MODEL_PREDICTION"
                )

                eligible[i] = False

            with np.errstate(
                invalid="ignore",
                over="ignore"
            ):

                half_width = self.quantile * scale

                lo = predicted - half_width
                hi = predicted + half_width

            good_interval = (
                np.isfinite(scale)
                & (scale > 0)
                & np.isfinite(lo)
                & np.isfinite(hi)
                & (lo <= predicted)
                & (predicted <= hi)
            )

            for i in indices[
                good_point & ~good_interval
            ]:

                flags[i].append("INVALID_INTERVAL")
                eligible[i] = False

            good = good_point & good_interval

            accepted = indices[good]

            for i in indices[good & (lo < 0)]:
                flags[i].append("LOWER_BOUND_CLIPPED")

            point[accepted] = predicted[good]

            lower[accepted] = np.maximum(
                lo[good], 0
            )

            upper[accepted] = hi[good]

            method[accepted] = financial_method[good]

            hybrid_used[accepted] = used[good]

        # ======================================
        # 5. BUILD RESPONSE
        # ======================================

        status = np.full(n, "OK", dtype=object)

        warning_mask = np.fromiter(
            (bool(row) for row in flags),
            dtype=bool,
            count=n
        )

        status[warning_mask & eligible] = "WARNING"
        status[~eligible] = "ABSTAIN"

        result = f[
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

        result["model"] = "GatedHybrid"

        result["valuation_method"] = method

        result["estimated_price"] = point

        result["lower_bound"] = lower
        result["upper_bound"] = upper

        result["nominal_coverage"] = 1 - self.alpha

        result["conformal_quantile"] = self.quantile

        result["yield_move"] = yield_move
        result["yield_factor_coverage"] = yield_coverage

        result["market_risk_multiplier"] = market_risk

        result["instrument_risk_multiplier"] = (
            instrument_risk
        )

        result["uncertainty_scale"] = risk_scale

        result["hybrid_used"] = hybrid_used

        result["status"] = status
        result["warnings"] = flags

        # ======================================
        # 6. OUTPUT INVARIANTS
        # ======================================

        assert np.isfinite(point[eligible]).all()

        assert np.isfinite(lower[eligible]).all()

        assert np.isfinite(upper[eligible]).all()

        assert (lower[eligible] >= 0).all()

        assert (
            lower[eligible] <= point[eligible]
        ).all()

        assert (
            point[eligible] <= upper[eligible]
        ).all()

        assert np.isnan(point[~eligible]).all()

        assert np.isnan(lower[~eligible]).all()

        assert np.isnan(upper[~eligible]).all()

        assert (
            result.loc[eligible, "previous_date"]
            < result.loc[eligible, "valuation_date"]
        ).all()

        return result

    def value_one(self, cusip_id, valuation_date):

        requests = pd.DataFrame({
            "cusip_id": [cusip_id],
            "valuation_date": [valuation_date]
        })

        return self.value(requests).iloc[0].to_dict()
