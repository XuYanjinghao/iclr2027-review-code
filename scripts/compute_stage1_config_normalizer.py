"""Persist the exact Stage-1 action normalizer implied by a training config."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.action_preprocessing import (  # noqa: E402
    action_normalizer_fingerprint,
    save_action_normalizer_stats,
)
from train.common.config import load_config  # noqa: E402
from train.train import _build_v2_stage1_real_loader  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit and save the action normalizer using the exact per-source "
            "task filters and episode caps from a Stage-1 config."
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg.setdefault("data", {})
    # Always fit from the selected train split; do not accidentally reload a
    # previously configured file while regenerating it.
    data_cfg["statistics_path"] = None
    data_cfg["auto_fit_normalizer"] = True
    loader = _build_v2_stage1_real_loader(
        cfg,
        SimpleNamespace(dataloader_num_workers=max(0, int(args.num_workers))),
        split="train",
        shuffle=False,
    )
    stats = getattr(loader.dataset, "preprocess_stats", None)
    if not stats:
        raise RuntimeError("Stage-1 dataset did not produce action normalizer stats")

    output = Path(args.output).expanduser()
    if not output.is_absolute():
        output = (PROJECT_ROOT / output).resolve()
    save_action_normalizer_stats(stats, output)
    print(f"saved: {output}")
    print(f"fingerprint: {action_normalizer_fingerprint(stats)}")
    print(f"data_schema: {stats.get('data_schema')}")
    print(f"source_data_schemas: {stats.get('source_data_schemas')}")
    print(f"source_representations: {stats.get('source_representations')}")


if __name__ == "__main__":
    main()
