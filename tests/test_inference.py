import numpy as np
import pandas as pd
import pytest

from bondiq.features import (
    BASE_FEATURES,
    ALL_FEATURES
)

from bondiq.models import MODEL_NAMES
from bondiq.inference import ValuationEngine


class ConstantResidualModel:

    def predict(self, features):
        return np.full(len(features), 2.0)


def sample_data():

    dates = [
        "2022-01-01",
        "2022-01-05",
        "2022-01-10",
        "2024-01-01"
    ]

    df = pd.DataFrame({
        "cusip_id": ["A"] * 4 + ["B"] * 4,
        "trd_exctn_dt": dates * 2,
        "pr": [
            100.0, 102.0, 99.0, 98.0,
            200.0, 198.0, 195.0, 190.0
        ]
    })

    defaults = {
        "ytm": 0.05,
        "credit_spread": 0.02,
        "bond_maturity": 5.0,
        "mod_dur": 4.0,
        "convexity": 20.0,
        "trade_count": 2,
        "qvolume": 1.0,
        "bond_age": 2.0,
        "bond_amt_outstanding": 100000
    }

    for key, value in defaults.items():
        df[key] = value

    return df


def sample_bundle(q=1.0):

    return {
        "schema_version": 1,
        "alpha": 0.1,
        "default_model": "MarketPersistence",
        "calibration_end": "2022-01-01",
        "min_market_bonds": 1,
        "base_features": BASE_FEATURES.copy(),
        "all_features": ALL_FEATURES.copy(),
        "quantiles": {
            name: q
            for name in MODEL_NAMES
        },
        "models": {
            "HistoricalBoost": ConstantResidualModel(),
            "MarketBoost": ConstantResidualModel()
        }
    }


def make_engine(q=1.0, data=None):

    if data is None:
        data = sample_data()

    return ValuationEngine(
        observations=data,
        bundle=sample_bundle(q)
    )


def requests(bonds, dates):

    return pd.DataFrame({
        "cusip_id": bonds,
        "valuation_date": dates
    })


def test_default_model():

    result = make_engine().value_one(
        "A", "2022-01-07"
    )

    assert result["model"] == "MarketPersistence"
    assert result["status"] == "OK"


def test_exact_interval():

    result = make_engine().value_one(
        "A",
        "2022-01-07",
        model_name="Persistence"
    )

    assert result["estimated_price"] == 102

    assert result["lower_bound"] == pytest.approx(
        102 - np.sqrt(2)
    )

    assert result["upper_bound"] == pytest.approx(
        102 + np.sqrt(2)
    )


def test_unknown_bond_abstains():

    result = make_engine().value_one(
        "UNKNOWN", "2022-01-07"
    )

    assert result["status"] == "ABSTAIN"
    assert "NO_HISTORY" in result["warnings"]
    assert np.isnan(result["estimated_price"])
    assert np.isnan(result["lower_bound"])
    assert np.isnan(result["upper_bound"])


def test_before_calibration_abstains():

    result = make_engine().value_one(
        "A", "2021-12-31"
    )

    assert result["status"] == "ABSTAIN"

    assert (
        "BEFORE_CALIBRATION_CUTOFF"
        in result["warnings"]
    )


def test_future_date_abstains():

    result = make_engine().value_one(
        "A", "2025-01-01"
    )

    assert result["status"] == "ABSTAIN"

    assert (
        "BEYOND_REFERENCE_HISTORY"
        in result["warnings"]
    )


def test_stale_price_warning():

    result = make_engine().value_one(
        "A", "2022-03-01"
    )

    assert result["status"] == "WARNING"
    assert "STALE_PRICE" in result["warnings"]


def test_extreme_staleness_warning():

    result = make_engine().value_one(
        "A", "2022-06-01"
    )

    assert (
        "EXTREME_STALENESS"
        in result["warnings"]
    )


def test_staleness_limit_abstains():

    result = make_engine().value_one(
        "A", "2023-06-01"
    )

    assert result["status"] == "ABSTAIN"

    assert (
        "STALENESS_LIMIT_EXCEEDED"
        in result["warnings"]
    )


def test_missing_market_information_warning():

    result = make_engine().value_one(
        "A", "2022-02-01"
    )

    assert (
        "NO_MARKET_INFORMATION"
        in result["warnings"]
    )


def test_lower_bound_clipping():

    result = make_engine(q=200).value_one(
        "A", "2022-01-07"
    )

    assert result["lower_bound"] == 0

    assert (
        "LOWER_BOUND_CLIPPED"
        in result["warnings"]
    )


def test_possible_maturity_warning():

    data = sample_data()
    data["bond_maturity"] = 0.01

    result = make_engine(data=data).value_one(
        "A", "2022-02-01"
    )

    assert "POSSIBLY_MATURED" in result["warnings"]


def test_market_boost_integration():

    result = make_engine().value_one(
        "A",
        "2022-01-07",
        model_name="MarketBoost"
    )

    assert result["estimated_price"] == 104


def test_unknown_model_rejected():

    with pytest.raises(ValueError):

        make_engine().value_one(
            "A",
            "2022-01-07",
            model_name="NonExistent"
        )


def test_mixed_batch():

    engine = make_engine()

    result = engine.value(
        requests(
            ["A", "UNKNOWN", "B"],
            ["2022-01-07"] * 3
        )
    )

    assert result["status"].tolist() == [
        "OK", "ABSTAIN", "OK"
    ]

    assert np.isnan(
        result.loc[1, "estimated_price"]
    )


def test_batch_single_parity():

    engine = make_engine()

    query = requests(
        ["B", "A"],
        ["2022-01-07", "2022-01-09"]
    )

    batch = engine.value(query)

    for i in range(len(query)):

        single = engine.value_one(
            query.iloc[i]["cusip_id"],
            query.iloc[i]["valuation_date"]
        )

        for key in [
            "estimated_price",
            "lower_bound",
            "upper_bound"
        ]:

            assert single[key] == pytest.approx(
                batch.iloc[i][key]
            )

        assert single["status"] == (
            batch.iloc[i]["status"]
        )


def test_future_data_does_not_change_valuation():

    data_a = sample_data()
    data_b = data_a.copy()

    data_b.loc[
        data_b["trd_exctn_dt"] >= "2022-01-10",
        "pr"
    ] *= 10

    result_a = make_engine(
        data=data_a
    ).value_one(
        "A", "2022-01-09"
    )

    result_b = make_engine(
        data=data_b
    ).value_one(
        "A", "2022-01-09"
    )

    for key in [
        "estimated_price",
        "lower_bound",
        "upper_bound"
    ]:

        assert result_a[key] == pytest.approx(
            result_b[key]
        )


def test_invalid_quantile_rejected():

    bundle = sample_bundle(q=-1)

    with pytest.raises(ValueError):

        ValuationEngine(
            sample_data(),
            bundle
        )
