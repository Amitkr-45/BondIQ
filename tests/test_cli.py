import json

import numpy as np
import pandas as pd
import pytest

from bondiq.cli import (
    serialize_result,
    build_parser
)


def test_missing_values_become_json_null():

    frame = pd.DataFrame({
        "estimated_price": [np.nan],
        "previous_date": [pd.NaT],
        "status": ["ABSTAIN"],
        "warnings": [["NO_HISTORY"]]
    })

    output = serialize_result(
        frame, single=True
    )

    parsed = json.loads(output)

    assert parsed["estimated_price"] is None
    assert parsed["previous_date"] is None
    assert parsed["warnings"] == ["NO_HISTORY"]

    assert "NaN" not in output
    assert "NaT" not in output


def test_batch_serialization_preserves_order():

    frame = pd.DataFrame({
        "cusip_id": ["B", "A"],
        "estimated_price": [100.0, 90.0]
    })

    result = json.loads(
        serialize_result(frame)
    )

    assert len(result) == 2

    assert [
        row["cusip_id"] for row in result
    ] == ["B", "A"]


def test_single_requires_one_result():

    frame = pd.DataFrame({
        "estimated_price": [100, 101]
    })

    with pytest.raises(ValueError):
        serialize_result(frame, single=True)


def test_invalid_model_rejected():

    parser = build_parser()

    with pytest.raises(SystemExit):

        parser.parse_args([
            "value",
            "--bond", "A",
            "--date", "2024-01-01",
            "--model", "INVALID"
        ])


def test_date_serialization():

    frame = pd.DataFrame({
        "valuation_date": [
            pd.Timestamp("2024-01-01")
        ]
    })

    result = json.loads(
        serialize_result(frame, single=True)
    )

    assert result["valuation_date"].startswith(
        "2024-01-01"
    )
