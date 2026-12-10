import numpy as np
import pandas as pd
import pytest

from bondiq.features import (
    HistoricalFeatureStore,
    ALL_FEATURES
)


def sample_observations():

    df = pd.DataFrame({
        "cusip_id": ["A", "A", "A", "B", "B", "B"],
        "trd_exctn_dt": [
            "2020-01-01",
            "2020-01-05",
            "2020-01-10",
            "2020-01-01",
            "2020-01-05",
            "2020-01-10"
        ],
        "pr": [
            100.0, 102.0, 99.0,
            200.0, 198.0, 195.0
        ]
    })

    defaults = {
        "ytm": 0.05,
        "credit_spread": 0.02,
        "bond_maturity": 5.0,
        "mod_dur": 4.0,
        "convexity": 20.0,
        "trade_count": 2,
        "qvolume": 0.5,
        "bond_age": 2.0,
        "bond_amt_outstanding": 100000
    }

    for key, value in defaults.items():
        df[key] = value

    return df


def make_requests(bonds, dates):

    return pd.DataFrame({
        "cusip_id": bonds,
        "valuation_date": dates
    })


def make_store():

    return HistoricalFeatureStore(
        sample_observations(),
        min_market_bonds=1
    )


def test_arbitrary_date_lookup():

    store = make_store()

    result = store.features(
        make_requests(["A"], ["2020-01-07"])
    )

    assert result.loc[0, "has_history"]
    assert result.loc[0, "lag_pr"] == 102
    assert result.loc[0, "days_since_trade"] == 2


def test_exact_date_is_excluded():

    store = make_store()

    result = store.features(
        make_requests(["A"], ["2020-01-10"])
    )

    assert result.loc[0, "lag_pr"] == 102
    assert result.loc[0, "days_since_trade"] == 5


def test_bond_isolation():

    store = make_store()

    result = store.features(
        make_requests(
            ["A", "B"],
            ["2020-01-07", "2020-01-07"]
        )
    )

    np.testing.assert_allclose(
        result["lag_pr"],
        [102, 198]
    )


def test_unknown_bond():

    result = make_store().features(
        make_requests(["UNKNOWN"], ["2020-01-07"])
    )

    assert not result.loc[0, "has_history"]
    assert np.isnan(result.loc[0, "lag_pr"])


def test_no_prior_observation():

    result = make_store().features(
        make_requests(["A"], ["2020-01-01"])
    )

    assert not result.loc[0, "has_history"]


def test_previous_price_change():

    result = make_store().features(
        make_requests(["A"], ["2020-01-07"])
    )

    assert (
        result.loc[0, "previous_price_change"]
        == pytest.approx(2)
    )


def test_first_observation_has_no_price_change():

    result = make_store().features(
        make_requests(["A"], ["2020-01-02"])
    )

    assert np.isnan(
        result.loc[0, "previous_price_change"]
    )


def test_request_order_is_preserved():

    result = make_store().features(
        make_requests(
            ["B", "A", "B"],
            [
                "2020-01-11",
                "2020-01-02",
                "2020-01-06"
            ]
        )
    )

    np.testing.assert_allclose(
        result["lag_pr"],
        [195, 100, 198]
    )


def test_duplicate_requests_are_preserved():

    result = make_store().features(
        make_requests(
            ["A", "A"],
            ["2020-01-07", "2020-01-07"]
        )
    )

    assert len(result) == 2

    np.testing.assert_allclose(
        result["lag_pr"],
        [102, 102]
    )


def test_future_observations_do_not_change_features():

    original = sample_observations()
    modified = original.copy()

    mask = (
        modified["trd_exctn_dt"]
        >= "2020-01-10"
    )

    modified.loc[mask, "pr"] *= 10
    modified.loc[mask, "ytm"] *= 5

    store_a = HistoricalFeatureStore(
        original,
        min_market_bonds=1
    )

    store_b = HistoricalFeatureStore(
        modified,
        min_market_bonds=1
    )

    requests = make_requests(
        ["A", "B"],
        ["2020-01-10", "2020-01-10"]
    )

    result_a = store_a.features(requests)
    result_b = store_b.features(requests)

    pd.testing.assert_frame_equal(
        result_a[ALL_FEATURES],
        result_b[ALL_FEATURES]
    )


def test_duplicate_history_is_rejected():

    data = sample_observations()

    duplicated = pd.concat([
        data, data.iloc[[0]]
    ])

    with pytest.raises(ValueError):
        HistoricalFeatureStore(duplicated)


def test_invalid_historical_price():

    data = sample_observations()
    data.loc[0, "pr"] = -100

    with pytest.raises(ValueError):
        HistoricalFeatureStore(data)


def test_batch_single_parity():

    store = make_store()

    requests = make_requests(
        ["A", "B"],
        ["2020-01-07", "2020-01-11"]
    )

    batch = store.features(requests)

    for i in range(len(requests)):

        single = store.features(
            requests.iloc[[i]]
        )

        np.testing.assert_allclose(
            batch[ALL_FEATURES].iloc[i].to_numpy(dtype=float),
            single[ALL_FEATURES].iloc[0].to_numpy(dtype=float),
            equal_nan=True
        )


def test_invalid_request_date():

    with pytest.raises(ValueError):
        make_store().features(
            make_requests(["A"], ["not-a-date"])
        )


def test_mixed_valid_and_unknown_bonds():

    result = make_store().features(
        make_requests(
            ["A", "UNKNOWN"],
            ["2020-01-07", "2020-01-07"]
        )
    )

    assert result["has_history"].tolist() == [
        True, False
    ]

    assert result.loc[0, "lag_pr"] == 102
    assert np.isnan(result.loc[1, "lag_pr"])
