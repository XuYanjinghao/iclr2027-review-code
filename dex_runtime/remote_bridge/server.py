"""Command-line entrypoint for the remote HTTP policy bridge."""

from __future__ import annotations

import argparse
import os
import platform
from collections.abc import Iterable

if platform.system() == "Windows":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="dex_runtime infra runner config YAML.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.config:
        os.environ["DEX_RUNTIME_CONFIG"] = str(args.config)

    import uvicorn

    uvicorn.run(
        "dex_runtime.infra.server.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
