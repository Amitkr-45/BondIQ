"""Adversarial numerical and reliability tests."""

from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd
import pytest

from bondiq.inference import ValuationEngine
from bondiq.cli import main

from test_inference import (
    sample_data,
    sample_bundle,
    make_engine,
    requests
)


class FaultyResidualModel:

    def __init__(self, bad_value):
        self.bad_value = bad_value

    def predict(self, features):

        last = features["lag_pr"].to_numpy()

        return np.where(
            last < 150,
            self.bad_value,
            0.0
        )


@pytest.mark.parametrize(
    "bad_value",
    [np.inf, np.nan, -1000.0]
)
def test_invalid_prediction_isolation(bad_value):

    bundle = sample_bundle()

    bundle["models"]["MarketBoost"] = (
        FaultyResidualModel(bad_value)
    )

    engine = ValuationEngine(
        sample_data(),
        bundle
    )

    result = engine.value(
        requests(
            ["A", "B"],
            ["2022-01-07", "2022-01-07"]
        ),
        model_name="MarketBoost"
    )

    assert result.loc[0, "status"] == "ABSTAIN"

    assert (
        "INVALID_MODEL_PREDICTION"
        in result.loc[0, "warnings"]
    )

    assert np.isnan(
        result.loc[0, "estimated_price"]
    )

    assert result.loc[1, "status"] == "OK"

    assert result.loc[
        1, "estimated_price"
    ] == pytest.approx(198.0)


def test_interval_overflow_isolation():

    # Finite calibration quantile that can produce
    # overflow for sufficiently large trading gaps.

    extreme_q = (
        np.finfo(np.float64).max * 0.6
    )

    engine = make_engine(q=extreme_q)

    result = engine.value(
        requests(
            ["A", "A"],
            ["2022-01-07", "2022-01-09"]
        ),
        model_name="Persistence"
    )

    # First request has a two-day gap.
    assert result.loc[0, "status"] != "ABSTAIN"

    assert np.isfinite(
        result.loc[0, "upper_bound"]
    )

    # Second request has a four-day gap.
    assert result.loc[1, "status"] == "ABSTAIN"

    assert (
        "INVALID_INTERVAL"
        in result.loc[1, "warnings"]
    )

    for column in [
        "estimated_price",
        "lower_bound",
        "upper_bound"
    ]:
        assert np.isnan(result.loc[1, column])


def test_staleness_boundary():

    engine = make_engine()

    result = engine.value(
        requests(
            ["A", "A"],
            ["2023-01-10", "2023-01-11"]
        )
    )

    assert result[
        "days_since_trade"
    ].tolist() == [365, 366]

    assert result.loc[0, "status"] == "WARNING"
    assert result.loc[1, "status"] == "ABSTAIN"

    assert (
        "STALENESS_LIMIT_EXCEEDED"
        in result.loc[1, "warnings"]
    )


def test_concurrent_read_only_inference():

    engine = make_engine()

    expected = engine.value_one(
        "A", "2022-01-07"
    )

    def evaluate(_):

        return engine.value_one(
            "A", "2022-01-07"
        )

    with ThreadPoolExecutor(
        max_workers=4
    ) as pool:

        results = list(
            pool.map(evaluate, range(32))
        )

    for result in results:

        assert result["status"] == expected["status"]

        assert result["warnings"] == (
            expected["warnings"]
        )

        for key in [
            "estimated_price",
            "lower_bound",
            "upper_bound"
        ]:

            assert result[key] == pytest.approx(
                expected[key]
            )


def test_corrupted_dataset_rejected(
    tmp_path, monkeypatch, capsys
):

    artifact_path = tmp_path / "model.joblib"
    data_path = tmp_path / "data.parquet"

    bundle = sample_bundle()
    bundle["data_sha256"] = "0" * 64

    joblib.dump(bundle, artifact_path)

    data_path.write_bytes(
        b"corrupted dataset contents"
    )

    monkeypatch.setattr(
        "sys.argv",
        [
            "bondiq",
            "--data", str(data_path),
            "--artifact", str(artifact_path),
            "value",
            "--bond", "A",
            "--date", "2022-01-07"
        ]
    )

    with pytest.raises(SystemExit) as exc:

        main()

    assert exc.value.code == 2

    assert (
        "Dataset fingerprint does not match"
        in capsys.readouterr().err
    )
