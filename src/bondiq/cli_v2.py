"""Command-line interface for BondIQ V2."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from bondiq.inference_v2 import ValuationEngineV2


ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATA = ROOT / "data/bond_sample.parquet"

DEFAULT_ARTIFACT = (
    ROOT / "artifacts/bondiq_v2.joblib"
)

DEFAULT_METADATA = (
    ROOT / "artifacts/bondiq_v2_metadata.json"
)


def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(8 * 1024**2), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def load_engine(
    data_path,
    reference_path,
    artifact_path,
    metadata_path
):
    """Verify trusted artifacts and initialize the engine."""

    metadata = json.loads(
        Path(metadata_path).read_text(
            encoding="utf-8"
        )
    )

    if sha256(artifact_path) != metadata["artifact_sha256"]:

        raise ValueError(
            "Model artifact fingerprint mismatch"
        )

    reference_hash = sha256(reference_path)

    if reference_hash != metadata["reference_sha256"]:

        raise ValueError(
            "Reference dataset fingerprint mismatch"
        )

    # joblib artifacts must originate from a trusted source.
    # Fingerprints detect corruption but do not establish trust.

    bundle = joblib.load(artifact_path)

    if bundle["reference_sha256"] != reference_hash:

        raise ValueError(
            "Artifact/reference incompatibility"
        )

    reference = pd.read_parquet(reference_path)

    if Path(data_path).resolve() == Path(reference_path).resolve():

        observations = reference

    else:

        observations = pd.read_parquet(data_path)

    return ValuationEngineV2(
        observations=observations,
        reference=reference,
        bundle=bundle
    )


def serialize_result(result):
    """Produce compact standards-compliant JSON."""

    return result.to_json(
        orient="records",
        date_format="iso",
        double_precision=12,
        force_ascii=False
    )


def build_parser():

    parser = argparse.ArgumentParser(
        description=(
            "BondIQ V2: financially informed bond valuation"
        )
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA
    )

    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_DATA
    )

    parser.add_argument(
        "--artifact",
        type=Path,
        default=DEFAULT_ARTIFACT
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True
    )

    single = commands.add_parser(
        "value",
        help="Value one instrument"
    )

    single.add_argument(
        "--bond", required=True
    )

    single.add_argument(
        "--date", required=True
    )

    batch = commands.add_parser(
        "batch",
        help="Value instruments from a CSV file"
    )

    batch.add_argument(
        "--input",
        type=Path,
        required=True
    )

    batch.add_argument(
        "--output",
        type=Path,
        required=True
    )

    return parser


def main(argv=None):

    parser = build_parser()

    args = parser.parse_args(argv)

    try:

        if args.command == "value":

            requests = pd.DataFrame({
                "cusip_id": [args.bond],
                "valuation_date": [args.date]
            })

        else:

            requests = pd.read_csv(
                args.input,
                dtype=str,
                keep_default_na=False
            )

            if args.output.exists():

                raise FileExistsError(
                    f"Output already exists: {args.output}"
                )

        engine = load_engine(
            args.data,
            args.reference,
            args.artifact,
            args.metadata
        )

        result = engine.value(requests)

        payload = serialize_result(result)

        if args.command == "value":

            print(payload)

        else:

            # Exclusive creation prevents overwriting
            # existing files.

            with args.output.open(
                "x", encoding="utf-8"
            ) as f:

                f.write(payload)
                f.write("\n")

            print(
                f"Saved {len(result)} valuations "
                f"to {args.output}"
            )

        return 0

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError
    ) as exc:

        parser.error(str(exc))


if __name__ == "__main__":

    raise SystemExit(main())
