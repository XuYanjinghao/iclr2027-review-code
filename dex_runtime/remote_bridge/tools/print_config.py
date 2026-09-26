"""Print the resolved runtime bridge runner configuration."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from dex_runtime.infra.server.app import build_runner


def main() -> int:
    parser = argparse.ArgumentParser(description="Print resolved runtime bridge config.")
    parser.add_argument("--config", default="dex_runtime/infra/configs/server.yaml")
    args = parser.parse_args()
    runner = build_runner(args.config)
    health = runner.health()
    print(
        json.dumps(
            {
                "mode": health.mode,
                "device": health.device,
                "demo_encoded": health.demo_encoded,
                "demo_id": health.demo_id,
                "action_contract": asdict(health.action_contract),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
