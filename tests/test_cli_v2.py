"""CLI and serialization integration tests."""

import json

import numpy as np
import pandas as pd
import pytest

import bondiq.cli_v2 as cli


def reject_nonstandard_constant(value):

    raise ValueError(
        f"Invalid JSON constant: {value}"
    )


def strict_loads(payload):

    return json.loads(
        payload,
        parse_constant=reject_nonstandard_constant
    )


def test_strict_json_serialization():

    frame = pd.DataFrame({
        "price": [100.0, np.nan],
        "date": [
            pd.Timestamp("2022-01-01"),
            pd.NaT
        ],
        "warnings": [[], ["NO_HISTORY"]]
    })

    result = strict_loads(
        cli.serialize_result(frame)
    )

    assert result[0]["price"] == 100.0
    assert result[1]["price"] is None
    assert result[1]["date"] is None

    assert result[1]["warnings"] == [
        "NO_HISTORY"
    ]


def test_single_valuation(capsys):

    assert cli.main([
        "value",
        "--bond", "00077TAA2",
        "--date", "2022-02-07"
    ]) == 0

    result = strict_loads(
        capsys.readouterr().out
    )[0]

    assert result["status"] != "ABSTAIN"

    assert result["lower_bound"] <= (
        result["estimated_price"]
    )

    assert result["estimated_price"] <= (
        result["upper_bound"]
    )

    assert result["model"] == "GatedHybrid"


def test_unknown_bond_serialization(capsys):

    assert cli.main([
        "value",
        "--bond", "UNKNOWN_BOND",
        "--date", "2024-01-01"
    ]) == 0

    result = strict_loads(
        capsys.readouterr().out
    )[0]

    assert result["status"] == "ABSTAIN"

    assert result["estimated_price"] is None
    assert result["lower_bound"] is None
    assert result["upper_bound"] is None

    assert "NO_HISTORY" in result["warnings"]


def test_batch_cli(tmp_path):

    output = tmp_path / "results.json"

    assert cli.main([
        "batch",
        "--input",
        str(cli.ROOT / "data/sample_requests.csv"),
        "--output",
        str(output)
    ]) == 0

    records = strict_loads(
        output.read_text()
    )

    assert len(records) == 5

    assert [
        record["status"]
        for record in records
    ].count("ABSTAIN") == 3


def test_batch_does_not_overwrite(tmp_path):

    output = tmp_path / "existing.json"

    output.write_text("preserve me")

    with pytest.raises(SystemExit):

        cli.main([
            "batch",
            "--input",
            str(cli.ROOT / "data/sample_requests.csv"),
            "--output",
            str(output)
        ])

    assert output.read_text() == "preserve me"


def test_corrupted_artifact_rejected_before_load(
    tmp_path, monkeypatch
):

    corrupted = tmp_path / "corrupted.joblib"

    corrupted.write_bytes(b"invalid artifact")

    def forbidden_load(*args, **kwargs):

        pytest.fail(
            "Artifact deserialized before verification"
        )

    monkeypatch.setattr(
        cli.joblib, "load", forbidden_load
    )

    with pytest.raises(
        ValueError,
        match="Model artifact fingerprint mismatch"
    ):

        cli.load_engine(
            cli.DEFAULT_DATA,
            cli.DEFAULT_DATA,
            corrupted,
            cli.DEFAULT_METADATA
        )


def test_corrupted_reference_rejected_before_load(
    tmp_path, monkeypatch
):

    corrupted = tmp_path / "corrupted.parquet"

    corrupted.write_bytes(b"invalid data")

    def forbidden_load(*args, **kwargs):

        pytest.fail(
            "Artifact loaded before reference verification"
        )

    monkeypatch.setattr(
        cli.joblib, "load", forbidden_load
    )

    with pytest.raises(
        ValueError,
        match="Reference dataset fingerprint mismatch"
    ):

        cli.load_engine(
            cli.DEFAULT_DATA,
            corrupted,
            cli.DEFAULT_ARTIFACT,
            cli.DEFAULT_METADATA
        )
