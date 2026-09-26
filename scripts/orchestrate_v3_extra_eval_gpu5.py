#!/usr/bin/env python3
"""Run the requested extra per-task checkpoint evaluations on physical GPU 5."""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = "v3_per_task_extra_steps_seed0_gpu5_20260925"
RUN_DIR = ROOT / "runtime" / CAMPAIGN
CHECKPOINT_ROOT = ROOT / "checkpoints" / "v3_per_task_codec_20260917_205225_20260924"
CONFIG_DIR = RUN_DIR / "configs"
LOG_DIR = RUN_DIR / "logs"
STATUS_PATH = RUN_DIR / "status.json"
SCHEDULER_LOG = RUN_DIR / "scheduler.log"
RESULT_ROOT = ROOT / "outputs" / "simulation_batch_linux_formal"
PYTHON_BIN = Path("/data/miniconda/envs/dex_env/bin/python")
GPU_ID = 5
MAX_PARALLEL = 5
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 60
POLL_SECONDS = 20
IDLE_MAX_USED_MIB = 1024


@dataclass(frozen=True)
class EvalSpec:
    task: str
    step: int

    @property
    def job_id(self) -> str:
        return f"{self.task}_step{self.step}_seed0"

    @property
    def checkpoint(self) -> Path:
        return CHECKPOINT_ROOT / self.task / f"checkpoint_step_{self.step}.pth"


SINGLE_TASKS = (
    "click_mouse",
    "fold_glasses",
    "hammer_nail",
    "pick_bucket",
    "pinch_tongs",
    "water_plant",
)
BIMANUAL_TASKS = (
    "bimanual_assembly",
    "bimanual_hanoi",
    "bimanual_microwave_cook",
    "bimanual_photograph",
    "bimanual_unlock_ipad",
)
JOBS = tuple(EvalSpec(task, step) for task in SINGLE_TASKS for step in (30_000, 40_000)) + tuple(
    EvalSpec(task, step) for task in BIMANUAL_TASKS for step in (50_000, 60_000, 70_000, 80_000)
)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with SCHEDULER_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def read_status() -> dict[str, object]:
    if not STATUS_PATH.is_file():
        return {}
    try:
        value = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def write_status(payload: dict[str, object]) -> None:
    temporary = STATUS_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(STATUS_PATH)


def gpu_used_mib() -> int | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(GPU_ID),
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return int(result.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError):
        return None


def prepare_and_launch(spec: EvalSpec, attempt: int) -> dict[str, object]:
    batch_name = f"{CAMPAIGN}_{spec.job_id}_attempt{attempt}"
    config_path = CONFIG_DIR / f"{spec.job_id}_attempt{attempt}.yaml"
    prep_log = LOG_DIR / f"{spec.job_id}_attempt{attempt}_prepare.log"
    prepare = [
        str(PYTHON_BIN),
        "-u",
        "-m",
        "dex_runtime.linux_loacl.prepare_post_train_eval",
        "--checkpoint",
        str(spec.checkpoint),
        "--template",
        "dex_runtime/linux_loacl/batch_eval_config_formal.yaml",
        "--output",
        str(config_path),
        "--gpu-ids",
        str(GPU_ID),
        "--expected-step",
        str(spec.step),
        "--batch-name",
        batch_name,
        "--max-parallel-evaluations",
        "1",
    ]
    with prep_log.open("ab", buffering=0) as handle:
        result = subprocess.run(prepare, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"config preparation exit={result.returncode}; see {prep_log}")

    run_log = LOG_DIR / f"{spec.job_id}_attempt{attempt}.log"
    handle = run_log.open("ab", buffering=0)
    env = os.environ.copy()
    env.update(
        {
            "TORCHINDUCTOR_CACHE_DIR": str(RUN_DIR / "torchinductor_gpu5"),
            "DEXJOCO_CONDA_ENV": "dex_env",
        }
    )
    process = subprocess.Popen(
        ["bash", "dex_runtime/linux_loacl/run_batch_eval_verified.sh", "--config", str(config_path)],
        cwd=ROOT,
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log(f"EVAL launch job={spec.job_id} attempt={attempt} gpu={GPU_ID} pid={process.pid}")
    return {
        "spec": spec,
        "attempt": attempt,
        "process": process,
        "handle": handle,
        "log": run_log,
        "result_csv": RESULT_ROOT / batch_name / "success_rates.csv",
    }


def valid_completed_result(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        return bool(rows) and all(
            row.get("Status") == "completed"
            and row.get("ExitCode") == "0"
            and row.get("Runs") == "50"
            for row in rows
        )
    except (OSError, csv.Error):
        return False


def main() -> int:
    for directory in (RUN_DIR, CONFIG_DIR, LOG_DIR, RUN_DIR / "torchinductor_gpu5"):
        directory.mkdir(parents=True, exist_ok=True)
    missing = [str(spec.checkpoint) for spec in JOBS if not spec.checkpoint.is_file()]
    if missing:
        raise FileNotFoundError("missing checkpoints: " + ", ".join(missing))

    previous = read_status()
    previous_states = previous.get("evaluation", {})
    previous_attempts = previous.get("attempts", {})
    if not isinstance(previous_states, dict):
        previous_states = {}
    if not isinstance(previous_attempts, dict):
        previous_attempts = {}
    states = {
        spec.job_id: ("completed" if previous_states.get(spec.job_id) == "completed" else "pending")
        for spec in JOBS
    }
    attempts: dict[str, int] = {}
    for spec in JOBS:
        try:
            attempts[spec.job_id] = max(0, int(previous_attempts.get(spec.job_id, 0)))
        except (TypeError, ValueError):
            attempts[spec.job_id] = 0
    pending = [spec for spec in JOBS if states[spec.job_id] != "completed"]
    active: list[dict[str, object]] = []
    retry_not_before: dict[str, float] = {}
    stop_requested = False

    def request_stop(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        log(f"received signal {signum}; terminating active GPU 5 evaluations")

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    log(
        f"START/RESUME jobs={len(JOBS)} completed={sum(v == 'completed' for v in states.values())} "
        f"pending={len(pending)} gpu={GPU_ID} parallel={MAX_PARALLEL}"
    )

    while True:
        for item in list(active):
            process = item["process"]
            assert isinstance(process, subprocess.Popen)
            returncode = process.poll()
            if returncode is None:
                continue
            item["handle"].close()
            active.remove(item)
            spec = item["spec"]
            result_csv = item["result_csv"]
            assert isinstance(spec, EvalSpec) and isinstance(result_csv, Path)
            if returncode == 0 and valid_completed_result(result_csv):
                states[spec.job_id] = "completed"
                log(f"EVAL completed job={spec.job_id} attempt={item['attempt']}")
            elif attempts[spec.job_id] <= MAX_RETRIES:
                retry_not_before[spec.job_id] = time.time() + RETRY_BACKOFF_SECONDS
                pending.append(spec)
                states[spec.job_id] = f"retry_wait_{attempts[spec.job_id]}_of_{MAX_RETRIES}"
                log(
                    f"EVAL retry-queued job={spec.job_id} exit={returncode} "
                    f"retry={attempts[spec.job_id]}/{MAX_RETRIES}"
                )
            else:
                states[spec.job_id] = f"failed_exit_{returncode}_retries_exhausted"
                log(f"EVAL failed job={spec.job_id}; retries exhausted ({MAX_RETRIES})")

        used_mib = gpu_used_mib()
        gpu_available = bool(active) or (used_mib is not None and used_mib <= IDLE_MAX_USED_MIB)
        while gpu_available and pending and len(active) < MAX_PARALLEL:
            ready_index = next(
                (
                    index
                    for index, spec in enumerate(pending)
                    if retry_not_before.get(spec.job_id, 0.0) <= time.time()
                ),
                None,
            )
            if ready_index is None:
                break
            spec = pending.pop(ready_index)
            attempts[spec.job_id] += 1
            try:
                item = prepare_and_launch(spec, attempts[spec.job_id])
            except Exception as exc:
                if attempts[spec.job_id] <= MAX_RETRIES:
                    retry_not_before[spec.job_id] = time.time() + RETRY_BACKOFF_SECONDS
                    pending.append(spec)
                    states[spec.job_id] = f"retry_wait_{attempts[spec.job_id]}_of_{MAX_RETRIES}"
                    log(f"EVAL prepare-retry job={spec.job_id}: {exc}")
                else:
                    states[spec.job_id] = f"prepare_failed_retries_exhausted: {exc}"
                    log(f"EVAL prepare-failed job={spec.job_id}; retries exhausted: {exc}")
                continue
            active.append(item)
            states[spec.job_id] = f"running_attempt_{attempts[spec.job_id]}"

        write_status(
            {
                "campaign": CAMPAIGN,
                "updated_at": now(),
                "gpu_id": GPU_ID,
                "max_parallel": MAX_PARALLEL,
                "evaluation": states,
                "attempts": attempts,
                "active": [item["spec"].job_id for item in active],  # type: ignore[union-attr]
                "pending": [spec.job_id for spec in pending],
            }
        )

        if stop_requested:
            for item in active:
                process = item["process"]
                if isinstance(process, subprocess.Popen) and process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
            return 130
        if not active and not pending:
            break
        time.sleep(POLL_SECONDS)

    failures = [state for state in states.values() if state != "completed"]
    if failures:
        log(f"CAMPAIGN finished with {len(failures)} failed evaluations")
        return 1
    log(f"CAMPAIGN completed: all {len(JOBS)} evaluations succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
