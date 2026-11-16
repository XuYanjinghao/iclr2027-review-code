"""Linux entry point that reuses the existing DexJoCo evaluation implementation."""

from __future__ import annotations

import os
import sys


def _configure_egl_vendor() -> None:
    if os.environ.get("MUJOCO_GL", "egl").lower() != "egl":
        return

    # Conda's Mesa packages can point GLVND at a Mesa-only vendor directory.
    # This is especially easy to trigger when the environment is activated and
    # the launcher subsequently uses `conda run` for the same environment.  Use
    # the system GLVND manifests so headless NVIDIA devices remain discoverable.
    vendor_dirs = os.environ.get(
        "DEXJOCO_EGL_VENDOR_LIBRARY_DIRS",
        "/usr/share/glvnd/egl_vendor.d",
    )
    os.environ["__EGL_VENDOR_LIBRARY_DIRS"] = vendor_dirs


def _float_option(name: str, default: float) -> float:
    for index, value in enumerate(sys.argv[1:]):
        if value == name and index + 2 <= len(sys.argv[1:]):
            return float(sys.argv[1:][index + 1])
        if value.startswith(name + "="):
            return float(value.split("=", 1)[1])
    return float(default)


def main() -> int:
    # Linux formal evaluation must use NVIDIA EGL. OSMesa is a CPU software
    # renderer and cannot sustain the controller cadence with multi-camera RGB.
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    _configure_egl_vendor()

    from dex_runtime.windows_local.run_eval import main as shared_main
    from dex_runtime.linux_loacl.runtime_patches import install_linux_runtime_patches

    # The official evaluator relies on the environment's own pacing/rendering.
    # Strict-mode patches disable that pacing and must not affect this mode.
    official = any(
        value == "--execution-mode=dexjoco_official"
        or (value == "--execution-mode" and index + 1 < len(sys.argv)
            and sys.argv[index + 1] == "dexjoco_official")
        for index, value in enumerate(sys.argv)
    )
    if official:
        return shared_main()

    install_linux_runtime_patches(
        _float_option("--controller-hz", 50.0),
        _float_option("--policy-hz", 20.0),
    )

    return shared_main()


if __name__ == "__main__":
    raise SystemExit(main())
