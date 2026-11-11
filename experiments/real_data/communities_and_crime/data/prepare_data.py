"""Download and preprocess the UCI Communities and Crime dataset."""

from __future__ import annotations

import argparse
import io
from pathlib import Path
import re
import urllib.request
import zipfile

import numpy as np
import pandas as pd


DATA_URL = (
    "https://archive.ics.uci.edu/static/public/183/"
    "communities+and+crime.zip"
)
DROP_COLUMNS = ["state", "county", "community", "communityname", "fold"]
TARGET_COLUMN = "ViolentCrimesPerPop"


def _attribute_names(names_text: str) -> list[str]:
    columns = []
    pattern = re.compile(r"^@attribute\s+(\S+)", flags=re.IGNORECASE)
    for line in names_text.splitlines():
        match = pattern.match(line.strip())
        if match:
            columns.append(match.group(1))
    if len(columns) != 128:
        raise ValueError(f"Expected 128 UCI attributes, found {len(columns)}")
    return columns


def prepare(output_path: Path, archive_path: Path, force: bool = False) -> None:
    if output_path.exists() and not force:
        print(f"Processed data already exist: {output_path}")
        return

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if not archive_path.exists() or force:
        print(f"Downloading {DATA_URL}")
        with urllib.request.urlopen(DATA_URL) as response:
            archive_path.write_bytes(response.read())

    with zipfile.ZipFile(archive_path) as archive:
        names_text = archive.read("communities.names").decode("latin-1")
        columns = _attribute_names(names_text)
        raw_bytes = archive.read("communities.data")

    raw = pd.read_csv(
        io.BytesIO(raw_bytes),
        header=None,
        names=columns,
        na_values="?",
        keep_default_na=True,
        low_memory=False,
    )
    if raw.shape != (1994, 128):
        raise ValueError(f"Unexpected raw data dimensions: {raw.shape}")

    processed = raw.drop(columns=DROP_COLUMNS).copy()
    if TARGET_COLUMN not in processed:
        raise KeyError(f"Missing target column {TARGET_COLUMN}")
    processed = processed.loc[processed[TARGET_COLUMN].notna()].copy()

    feature_columns = [c for c in processed.columns if c != TARGET_COLUMN]
    for column in feature_columns:
        processed[column] = pd.to_numeric(processed[column], errors="coerce")
        processed[column] = processed[column].fillna(processed[column].median())

    processed[TARGET_COLUMN] = pd.to_numeric(
        processed[TARGET_COLUMN], errors="raise"
    )
    processed = processed[feature_columns + [TARGET_COLUMN]]

    values = processed.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Processed data contain non-finite values")
    if not processed[TARGET_COLUMN].between(0.0, 1.0).all():
        raise ValueError("Target is outside its documented [0, 1] support")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_path, index=False)
    print(
        f"Wrote {output_path}: {len(processed)} rows, "
        f"{len(feature_columns)} features, target={TARGET_COLUMN}"
    )


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=data_dir / "communities_processed.csv",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=data_dir / "communities_and_crime.zip",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare(args.output.resolve(), args.archive.resolve(), force=args.force)


if __name__ == "__main__":
    main()

