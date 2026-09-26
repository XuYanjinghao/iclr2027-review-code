"""Best-effort cleanup for training processes.

The training scripts use persistent PyTorch DataLoader workers, WandB background
processes, and TensorBoard writers.  If a run exits through an exception or a
SIGTERM, relying on Python object finalizers is too weak: worker processes can
keep multi-GB per-worker caches alive.  This module keeps lightweight registries
so every training entrypoint has one cleanup path.
"""

from __future__ import annotations

import atexit
import gc
import multiprocessing as mp
import signal
import weakref
from typing import Any

_DATALOADERS: list[weakref.ReferenceType[Any]] = []
_WRITERS: list[weakref.ReferenceType[Any]] = []
_WANDB_MODULES: list[weakref.ReferenceType[Any]] = []
_CLEANED = False
_SIGNALS_INSTALLED = False


def register_dataloader(loader: Any) -> Any:
    """Register a DataLoader for exit-time worker shutdown."""
    _DATALOADERS.append(weakref.ref(loader))
    return loader


def register_writer(writer: Any) -> Any:
    """Register a SummaryWriter-like object for exit-time close()."""
    _WRITERS.append(weakref.ref(writer))
    return writer


def register_wandb_run(run: Any, wandb_module: Any) -> Any:
    """Register WandB so finish() runs even when training aborts."""
    if wandb_module is not None:
        _WANDB_MODULES.append(weakref.ref(wandb_module))
    return run


def cap_num_workers(num_workers: int, max_workers: int | None, *, label: str) -> int:
    """Apply a config-level safety cap to DataLoader worker counts."""
    workers = int(num_workers)
    if max_workers is None:
        return workers
    limit = int(max_workers)
    if limit <= 0:
        return workers
    if workers > limit:
        print(f"⚠️ {label} num_workers={workers} exceeds max_num_workers={limit}; using {limit}.")
        return limit
    return workers


def shutdown_dataloader(loader: Any) -> None:
    """Shutdown persistent PyTorch DataLoader workers if they exist."""
    if loader is None:
        return
    iterator = getattr(loader, "_iterator", None)
    if iterator is None:
        return
    shutdown = getattr(iterator, "_shutdown_workers", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            print(f"⚠️ DataLoader worker cleanup failed: {exc}")
    try:
        setattr(loader, "_iterator", None)
    except Exception:
        pass


def _close_writer(writer: Any) -> None:
    close = getattr(writer, "close", None)
    if callable(close):
        try:
            close()
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            print(f"⚠️ TensorBoard writer cleanup failed: {exc}")


def _finish_wandb(module: Any) -> None:
    finish = getattr(module, "finish", None)
    if callable(finish):
        try:
            finish()
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            print(f"⚠️ WandB cleanup failed: {exc}")


def _terminate_active_children(timeout_s: float = 5.0) -> None:
    children = list(mp.active_children())
    if not children:
        return
    print(f"清理 {len(children)} 个仍在运行的 multiprocessing 子进程...")
    for child in children:
        if child.is_alive():
            child.terminate()
    for child in children:
        child.join(timeout=timeout_s)
    for child in children:
        if child.is_alive() and hasattr(child, "kill"):
            child.kill()
            child.join(timeout=1.0)


def cleanup_registered_resources(*, terminate_children: bool = True) -> None:
    """Best-effort cleanup for resources created by the current process."""
    global _CLEANED
    if _CLEANED:
        return
    _CLEANED = True

    for ref in reversed(_DATALOADERS):
        shutdown_dataloader(ref())
    for ref in reversed(_WRITERS):
        writer = ref()
        if writer is not None:
            _close_writer(writer)
    for ref in reversed(_WANDB_MODULES):
        module = ref()
        if module is not None:
            _finish_wandb(module)
    if terminate_children:
        _terminate_active_children()

    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            print(f"⚠️ CUDA cleanup failed: {exc}")


def install_termination_signal_handlers() -> None:
    """Convert SIGTERM/SIGHUP into KeyboardInterrupt so finally/atexit runs."""
    global _SIGNALS_INSTALLED
    if _SIGNALS_INSTALLED:
        return
    _SIGNALS_INSTALLED = True

    def _raise_interrupt(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"received signal {signum}")

    for signal_name in ("SIGTERM", "SIGHUP"):
        signum = getattr(signal, signal_name, None)
        if signum is not None:
            signal.signal(signum, _raise_interrupt)


atexit.register(cleanup_registered_resources)
