"""Correctness, causality and reliability tests for BondIQ V2."""

import hashlib
import json

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

import bondiq.inference_v2 as inference_v2

from bondiq.financial import (
    FINANCIAL_FEATURES,
    FinancialFactors,
    predict_gated
)

from bondiq.inference_v2 import ValuationEngineV2


# ==========================================
# 1. CONTROLLED TEST FIXTURES
# ==========================================

class ConstantResidualModel:

    feature_names_in_ = np.array(
        FINANCIAL_FEATURES,
        dtype=object
    )

    def __init__(self, correction=0.25):
        self.correction = correction
        self.calls = []

    def predict(self, features):

        assert list(features.columns) == (
            FINANCIAL_FEATURES
        )

        self.calls.append(len(features))

        return np.full(
            len(features),
            self.correction,
            dtype=float
        )


def observation(
    bond,
    date,
    price=100.0,
    ytm=0.05,
    duration=5.0,
    convexity=40.0
):

    return {
        "cusip_id": bond,
        "trd_exctn_dt": pd.Timestamp(date),
        "pr": price,
        "ytm": ytm,
        "credit_spread": 0.015,
        "bond_maturity": 10.0,
        "mod_dur": duration,
        "convexity": convexity,
        "trade_count": 5,
        "qvolume": 100000.0,
        "bond_age": 2.0,
        "bond_amt_outstanding": 100000000.0
    }


@pytest.fixture
def reference():

    rows = []

    dates = pd.date_range(
        "2021-12-20",
        "2023-03-01",
        freq="D"
    )

    for j in range(5):

        for k, date in enumerate(dates):

            rows.append(
                observation(
                    f"REF{j}",
                    date,
                    price=100.0 - 0.01*k,
                    ytm=0.04 + 0.00002*k
                )
            )

    return pd.DataFrame(rows)


@pytest.fixture
def observations():

    return pd.DataFrame([
        observation("A", "2022-01-01"),
        observation("B", "2022-01-01"),
        observation("B", "2022-01-05", price=101),
        observation(
            "C",
            "2022-01-01",
            convexity=np.nan
        ),
        observation(
            "D",
            "2022-01-01",
            duration=np.nan
        )
    ])


@pytest.fixture
def bundle():

    return {
        "schema_version": 2,
        "model_name": "GatedHybrid",
        "calibration_method": "InstrumentRisk",
        "hybrid_model": ConstantResidualModel(),
        "features": FINANCIAL_FEATURES.copy(),
        "alpha": 0.1,
        "quantile": 1.2912240669445938,
        "risk_normalizer": 0.0001,
        "min_market_bonds": 5,
        "gate_days": 4,
        "gap_power": 0.35,
        "calibration_end": "2022-01-01"
    }


@pytest.fixture
def engine(observations, reference, bundle):

    return ValuationEngineV2(
        observations=observations,
        reference=reference,
        bundle=bundle
    )


def requests(bonds, dates):

    return pd.DataFrame({
        "cusip_id": bonds,
        "valuation_date": dates
    })


# ==========================================
# 2. FINANCIAL CORRECTNESS
# ==========================================

def test_known_duration_convexity_formula(engine):

    result = engine.value_one(
        "A", "2022-01-04"
    )

    # s = Jan 1, t = Jan 4.
    # Include Jan 2 and Jan 3 only.

    move = 2 * 0.00002

    expected = 100 * (
        1 - 5 * move
        + 0.5 * 40 * move**2
    )

    assert result["yield_move"] == pytest.approx(
        move, abs=1e-12
    )

    assert result["estimated_price"] == pytest.approx(
        expected
    )

    assert result["valuation_method"] == (
        "DurationConvexity"
    )


def test_risk_scale_formula(engine):

    result = engine.value_one(
        "A", "2022-01-10"
    )

    expected = (
        9**0.35
        * result["market_risk_multiplier"]
        * result["instrument_risk_multiplier"]
    )

    assert result["uncertainty_scale"] == (
        pytest.approx(expected)
    )

    half_width = (
        result["conformal_quantile"] * expected
    )

    assert result["upper_bound"] == pytest.approx(
        result["estimated_price"] + half_width
    )

    assert result["lower_bound"] == pytest.approx(
        max(
            0,
            result["estimated_price"] - half_width
        )
    )


def test_no_intervening_session(engine):

    result = engine.value_one(
        "A", "2022-01-02"
    )

    assert result["yield_move"] == 0
    assert result["yield_factor_coverage"] == 0

    assert result["estimated_price"] == 100

    assert result["valuation_method"] == (
        "MarketPersistence"
    )


# ==========================================
# 3. GATING CORRECTNESS
# ==========================================

def test_gate_boundary(engine):

    result = engine.value(
        requests(
            ["A", "A"],
            ["2022-01-04", "2022-01-05"]
        )
    )

    assert result["hybrid_used"].tolist() == [
        False, True
    ]

    assert engine.hybrid_model.calls == [1]


def test_no_ml_for_short_gap(engine):

    engine.value(
        requests(
            ["A", "A"],
            ["2022-01-02", "2022-01-04"]
        )
    )

    assert engine.hybrid_model.calls == []


# ==========================================
# 4. TEMPORAL LEAKAGE TESTS
# ==========================================

def test_same_day_target_excluded(engine):

    result = engine.value_one(
        "B", "2022-01-05"
    )

    assert result["previous_date"] == (
        pd.Timestamp("2022-01-01")
    )

    assert result["lag_pr"] == 100


def test_future_target_invariance(
    observations,
    reference,
    bundle
):

    query = requests(
        ["B"], ["2022-01-05"]
    )

    first = ValuationEngineV2(
        observations, bundle, reference
    ).value(query)

    modified = observations.copy()

    future = (
        modified["trd_exctn_dt"]
        >= "2022-01-05"
    )

    modified.loc[future, "pr"] = 1000
    modified.loc[future, "ytm"] = 0.5
    modified.loc[future, "mod_dur"] = 50

    second = ValuationEngineV2(
        modified, bundle, reference
    ).value(query)

    pd.testing.assert_frame_equal(
        first, second
    )


def test_future_reference_invariance(
    observations,
    reference,
    bundle
):

    query = requests(
        ["A"], ["2022-01-10"]
    )

    first = ValuationEngineV2(
        observations, bundle, reference
    ).value(query)

    modified = reference.copy()

    future = (
        modified["trd_exctn_dt"]
        >= "2022-01-10"
    )

    modified.loc[future, "pr"] *= 5

    modified.loc[future, "ytm"] += 0.2

    second = ValuationEngineV2(
        observations, bundle, modified
    ).value(query)

    pd.testing.assert_frame_equal(
        first, second
    )


# ==========================================
# 5. FINANCIAL AND ML FALLBACKS
# ==========================================

def test_missing_convexity_fallback(engine):

    result = engine.value_one(
        "C", "2022-01-04"
    )

    assert result["valuation_method"] == (
        "Duration"
    )

    assert "CONVEXITY_FALLBACK" in (
        result["warnings"]
    )

    assert result["estimated_price"] == (
        pytest.approx(
            100 * (
                1 - 5 * result["yield_move"]
            )
        )
    )


def test_missing_duration_fallback(engine):

    result = engine.value_one(
        "D", "2022-01-04"
    )

    assert result["valuation_method"] == (
        "MarketPersistence"
    )

    assert result["estimated_price"] == (
        pytest.approx(
            result["lag_pr"]
            + result["market_price_change"]
        )
    )


def test_missing_yield_information(
    observations,
    reference,
    bundle
):

    reference["ytm"] = np.nan

    engine = ValuationEngineV2(
        observations, bundle, reference
    )

    result = engine.value_one(
        "A", "2022-01-10"
    )

    assert result["yield_factor_coverage"] == 0

    assert "YIELD_FACTOR_FALLBACK" in (
        result["warnings"]
    )

    assert result["status"] != "ABSTAIN"

    assert np.isfinite(
        result["estimated_price"]
    )


@pytest.mark.parametrize(
    "correction",
    [np.nan, np.inf, -10000.0]
)
def test_invalid_ml_correction_fallback(
    observations,
    reference,
    bundle,
    correction
):

    bundle["hybrid_model"] = (
        ConstantResidualModel(correction)
    )

    engine = ValuationEngineV2(
        observations, bundle, reference
    )

    result = engine.value_one(
        "A", "2022-01-10"
    )

    assert not result["hybrid_used"]

    assert result["valuation_method"] == (
        "DurationConvexity"
    )

    assert "ML_CORRECTION_FALLBACK" in (
        result["warnings"]
    )

    assert np.isfinite(
        result["estimated_price"]
    )


# ==========================================
# 6. ABSTENTION AND BOUNDARIES
# ==========================================

def test_unknown_bond(engine):

    result = engine.value_one(
        "UNKNOWN", "2022-01-10"
    )

    assert result["status"] == "ABSTAIN"
    assert "NO_HISTORY" in result["warnings"]

    assert np.isnan(result["estimated_price"])
    assert np.isnan(result["lower_bound"])
    assert np.isnan(result["upper_bound"])


def test_before_calibration_cutoff(engine):

    result = engine.value_one(
        "A", "2021-12-31"
    )

    assert result["status"] == "ABSTAIN"

    assert "BEFORE_CALIBRATION_CUTOFF" in (
        result["warnings"]
    )


def test_beyond_reference_history(engine):

    result = engine.value_one(
        "A", "2023-03-02"
    )

    assert result["status"] == "ABSTAIN"

    assert "BEYOND_REFERENCE_HISTORY" in (
        result["warnings"]
    )


def test_staleness_boundary(engine):

    result = engine.value(
        requests(
            ["A", "A"],
            ["2023-01-01", "2023-01-02"]
        )
    )

    assert result["days_since_trade"].tolist() == [
        365, 366
    ]

    assert result["status"].tolist() == [
        "WARNING", "ABSTAIN"
    ]

    assert "STALENESS_LIMIT_EXCEEDED" in (
        result.iloc[1]["warnings"]
    )


def test_all_requests_abstain(engine):

    result = engine.value(
        requests(
            ["UNKNOWN1", "UNKNOWN2"],
            ["2022-01-10", "2022-01-11"]
        )
    )

    assert (result["status"] == "ABSTAIN").all()

    assert engine.hybrid_model.calls == []


# ==========================================
# 7. NUMERICAL FAILURE ISOLATION
# ==========================================

def test_invalid_point_isolated(
    engine, monkeypatch
):

    def invalid_prediction(features, model):

        assert len(features) == 2

        return (
            np.array([100.0, np.nan]),
            np.array([False, False])
        )

    monkeypatch.setattr(
        inference_v2,
        "predict_gated",
        invalid_prediction
    )

    result = engine.value(
        requests(
            ["A", "B"],
            ["2022-01-03", "2022-01-03"]
        )
    )

    assert result.iloc[0]["status"] != "ABSTAIN"

    assert result.iloc[1]["status"] == "ABSTAIN"

    assert "INVALID_MODEL_PREDICTION" in (
        result.iloc[1]["warnings"]
    )


def test_interval_overflow_isolated(
    engine, monkeypatch
):

    engine.quantile = 1e308

    def extreme_scale(features):

        return (
            np.array([0.5, 2.0]),
            np.ones(2),
            np.ones(2),
            np.ones(2, dtype=bool)
        )

    monkeypatch.setattr(
        engine.factors,
        "uncertainty_scale",
        extreme_scale
    )

    result = engine.value(
        requests(
            ["A", "B"],
            ["2022-01-03", "2022-01-03"]
        )
    )

    assert result.iloc[0]["status"] != "ABSTAIN"

    assert result.iloc[1]["status"] == "ABSTAIN"

    assert "INVALID_INTERVAL" in (
        result.iloc[1]["warnings"]
    )

    assert np.isfinite(
        result.iloc[0]["upper_bound"]
    )

    assert np.isnan(
        result.iloc[1]["upper_bound"]
    )


def test_lower_bound_clipping(engine):

    engine.quantile = 1000.0

    result = engine.value_one(
        "A", "2022-01-10"
    )

    assert result["lower_bound"] == 0

    assert "LOWER_BOUND_CLIPPED" in (
        result["warnings"]
    )


# ==========================================
# 8. REQUEST AND CACHE INVARIANTS
# ==========================================

def test_duplicate_and_unsorted_requests(engine):

    query = requests(
        ["A", "B", "A", "UNKNOWN"],
        [
            "2022-01-10",
            "2022-01-03",
            "2022-01-10",
            "2022-01-04"
        ]
    )

    result = engine.value(query)

    assert result["cusip_id"].tolist() == (
        query["cusip_id"].tolist()
    )

    assert result["valuation_date"].tolist() == (
        pd.to_datetime(
            query["valuation_date"]
        ).tolist()
    )

    pd.testing.assert_series_equal(
        result.iloc[0],
        result.iloc[2],
        check_names=False
    )


def test_factor_arrays_read_only(engine):

    for array in [
        engine.factors.dates,
        engine.factors.move_prefix,
        engine.factors.count_prefix,
        engine.factors.risk_multiplier
    ]:

        assert not array.flags.writeable


def test_batch_single_request_parity(engine):

    query = requests(
        ["A", "B", "C", "D"],
        [
            "2022-01-10",
            "2022-01-03",
            "2022-01-04",
            "2022-01-07"
        ]
    )

    batch = engine.value(query)

    single = pd.concat(
        [
            engine.value(query.iloc[[i]])
            for i in range(len(query))
        ],
        ignore_index=True
    )

    pd.testing.assert_frame_equal(
        batch, single
    )


# ==========================================
# 9. ARTIFACT VALIDATION
# ==========================================

@pytest.mark.parametrize(
    "key,value",
    [
        ("schema_version", 99),
        ("quantile", -1.0),
        ("quantile", np.nan),
        ("alpha", 0.0),
        ("gate_days", 5),
        ("gap_power", 0.5),
        ("features", [])
    ]
)
def test_invalid_artifact_configuration(
    observations,
    reference,
    bundle,
    key,
    value
):

    bundle[key] = value

    with pytest.raises(ValueError):

        ValuationEngineV2(
            observations, bundle, reference
        )


# ==========================================
# 10. REAL ARTIFACT INTEGRATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def real_engine():

    artifact = ROOT / "artifacts/bondiq_v2.joblib"

    reference = ROOT / "data/bond_sample.parquet"

    metadata = json.loads(
        (
            ROOT
            / "artifacts/bondiq_v2_metadata.json"
        ).read_text()
    )

    assert hashlib.sha256(
        artifact.read_bytes()
    ).hexdigest() == metadata["artifact_sha256"]

    bundle = joblib.load(artifact)

    assert hashlib.sha256(
        reference.read_bytes()
    ).hexdigest() == bundle["reference_sha256"]

    data = pd.read_parquet(reference)

    return ValuationEngineV2(
        observations=data,
        reference=data,
        bundle=bundle
    )


def test_real_artifact_demo(real_engine):

    query = pd.read_csv(
        ROOT / "data/sample_requests.csv",
        dtype=str
    )

    result = real_engine.value(query)

    served = result["status"] != "ABSTAIN"

    assert served.any()
    assert (~served).any()

    assert np.isfinite(
        result.loc[served, "estimated_price"]
    ).all()


def test_concurrent_read_only_inference(real_engine):

    query = pd.read_csv(
        ROOT / "data/sample_requests.csv",
        dtype=str
    )

    expected = real_engine.value(query)

    def run(_):

        return real_engine.value(query)

    with ThreadPoolExecutor(
        max_workers=4
    ) as executor:

        for result in executor.map(
            run, range(32)
        ):

            pd.testing.assert_frame_equal(
                expected, result
            )
