"""Command-line interface for BondIQ."""

import argparse
import hashlib
import json

from pathlib import Path

import joblib
import pandas as pd

from bondiq.inference import ValuationEngine
from bondiq.models import MODEL_NAMES


def serialize_result(frame, single=False):
    """Serialize valuations into strict JSON."""

    records = json.loads(
        frame.to_json(
            orient="records",
            date_format="iso",
            double_precision=12
        )
    )

    if single:
        if len(records) != 1:
            raise ValueError(
                "Expected exactly one valuation"
            )

        records = records[0]

    return json.dumps(
        records,
        indent=2,
        allow_nan=False
    )


def build_parser():

    parser = argparse.ArgumentParser(
        description="BondIQ bond valuation engine"
    )

    parser.add_argument(
        "--data",
        default="data/bond_sample.parquet"
    )

    parser.add_argument(
        "--artifact",
        default="artifacts/bondiq.joblib"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True
    )

    single = commands.add_parser(
        "value",
        help="Value an individual bond"
    )

    single.add_argument(
        "--bond",
        required=True
    )

    single.add_argument(
        "--date",
        required=True
    )

    single.add_argument(
        "--model",
        choices=MODEL_NAMES,
        default=None
    )

    batch = commands.add_parser(
        "batch",
        help="Value bonds from a CSV file"
    )

    batch.add_argument(
        "--input",
        required=True
    )

    batch.add_argument(
        "--output",
        default=None
    )

    batch.add_argument(
        "--model",
        choices=MODEL_NAMES,
        default=None
    )

    return parser


def main():

    parser = build_parser()
    args = parser.parse_args()

    try:

        # Only load trusted, locally generated artifacts.
        bundle = joblib.load(args.artifact)

        data_path = Path(args.data)

        expected_hash = bundle.get("data_sha256")

        if expected_hash is not None:

            actual_hash = hashlib.sha256(
                data_path.read_bytes()
            ).hexdigest()

            if actual_hash != expected_hash:
                raise ValueError(
                    "Dataset fingerprint does not "
                    "match fitted artifact"
                )

        data = pd.read_parquet(data_path)

        engine = ValuationEngine(
            observations=data,
            bundle=bundle,
            reference=data
        )

        if args.command == "value":

            requests = pd.DataFrame({
                "cusip_id": [args.bond],
                "valuation_date": [args.date]
            })

            result = engine.value(
                requests,
                model_name=args.model
            )

            print(
                serialize_result(
                    result,
                    single=True
                )
            )

        elif args.command == "batch":

            requests = pd.read_csv(
                args.input,
                dtype={
                    "cusip_id": str,
                    "valuation_date": str
                }
            )

            result = engine.value(
                requests,
                model_name=args.model
            )

            output = serialize_result(result)

            if args.output:

                Path(args.output).write_text(
                    output + "\n",
                    encoding="utf-8"
                )

            else:
                print(output)

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError
    ) as exc:

        parser.error(str(exc))


if __name__ == "__main__":
    main()
