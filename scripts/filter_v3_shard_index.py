#!/usr/bin/env python3
"""Create a zero-copy V3 shard index containing complete named datasets."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.v3.sharded_records import INDEX_COLUMNS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-names", nargs="+", required=True)
    args = parser.parse_args()
    source = args.source_index.expanduser().resolve()
    output = args.output.expanduser().resolve()
    names = {str(value) for value in args.dataset_names}
    frame = pd.read_parquet(source, columns=list(INDEX_COLUMNS))
    frame = frame.loc[frame["dataset_name"].astype(str).isin(names)].copy()
    actual = set(frame["dataset_name"].astype(str).unique())
    if actual != names:
        raise ValueError(f"Missing requested datasets: requested={sorted(names)} actual={sorted(actual)}")
    if frame["sample_id"].duplicated().any() or frame[["shard_id", "row_id"]].duplicated().any():
        raise ValueError("Filtered V3 index contains duplicate sample or shard rows")
    frame = frame.sort_values(["shard_id", "row_id"], kind="stable").reset_index(drop=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, output)
    print(json.dumps({
        "output": str(output),
        "sample_count": len(frame),
        "dataset_counts": {
            str(key): int(value)
            for key, value in frame["dataset_name"].astype(str).value_counts().sort_index().items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
