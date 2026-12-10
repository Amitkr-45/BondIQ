import numpy as np
import pandas as pd
import pytest

from bondiq.market_features import (
    build_market_history,
    market_features
)


def sample_reference():
    return pd.DataFrame({
        "cusip_id": ["A", "A", "A", "B", "B", "B"],
        "trd_exctn_dt": [
            "2020-01-01",
            "2020-01-02",
            "2020-01-03",
            "2020-01-01",
            "2020-01-02",
            "2020-01-03"
        ],
        "pr": [
            100, 110, 220,
            200, 220, 440
        ]
    })


def test_exact_market_movement():

    history = build_market_history(
        sample_reference(),
        min_bonds=2
    )

    result = market_features(
        history,
        ["2020-01-01"],
        ["2020-01-03"],
        [100]
    )

    assert result.loc[
        0, "market_log_move"
    ] == pytest.approx(np.log(1.1))

    assert result.loc[
        0, "market_price_change"
    ] == pytest.approx(10)

    assert result.loc[
        0, "market_sessions"
    ] == 1


def test_valuation_day_is_excluded():

    reference = sample_reference()

    history_a = build_market_history(
        reference,
        min_bonds=2
    )

    reference.loc[
        reference["trd_exctn_dt"] == "2020-01-03",
        "pr"
    ] *= 10

    history_b = build_market_history(
        reference,
        min_bonds=2
    )

    args = (
        ["2020-01-01"],
        ["2020-01-03"],
        [100]
    )

    result_a = market_features(history_a, *args)
    result_b = market_features(history_b, *args)

    pd.testing.assert_frame_equal(
        result_a, result_b
    )


def test_no_intervening_sessions():

    history = build_market_history(
        sample_reference(),
        min_bonds=2
    )

    result = market_features(
        history,
        ["2020-01-01"],
        ["2020-01-02"],
        [100]
    )

    assert result.loc[
        0, "market_log_move"
    ] == pytest.approx(0)

    assert result.loc[
        0, "market_sessions"
    ] == 0


def test_insufficient_market_observations():

    history = build_market_history(
        sample_reference(),
        min_bonds=3
    )

    result = market_features(
        history,
        ["2020-01-01"],
        ["2020-01-03"],
        [100]
    )

    assert result.loc[
        0, "market_coverage"
    ] == 0


def test_invalid_temporal_order():

    history = build_market_history(
        sample_reference()
    )

    with pytest.raises(ValueError):
        market_features(
            history,
            ["2020-01-03"],
            ["2020-01-01"],
            [100]
        )


def test_batch_single_parity():

    history = build_market_history(
        sample_reference(),
        min_bonds=2
    )

    batch = market_features(
        history,
        ["2020-01-01", "2020-01-02"],
        ["2020-01-03", "2020-01-03"],
        [100, 200]
    )

    single = market_features(
        history,
        ["2020-01-01"],
        ["2020-01-03"],
        [100]
    )

    np.testing.assert_allclose(
        batch.iloc[0],
        single.iloc[0]
    )


def test_nonconsecutive_observations_excluded():

    reference = sample_reference()

    reference = reference[
        ~(
            (reference["cusip_id"] == "A")
            & (
                reference["trd_exctn_dt"]
                == "2020-01-02"
            )
        )
    ]

    history = build_market_history(
        reference,
        min_bonds=1
    )

    assert history.loc[
        pd.Timestamp("2020-01-03"),
        "bond_count"
    ] == 1
