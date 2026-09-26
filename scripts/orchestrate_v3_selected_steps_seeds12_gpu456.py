#!/usr/bin/env python3
"""Evaluate selected per-task checkpoints for seeds 1 and 2 on GPUs 4, 5, 6."""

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

import yaml


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = "v3_per_task_selected_steps_seeds12_gpu456_20260926"
RUN_DIR = ROOT / "runtime" / CAMPAIGN
CHECKPOINT_ROOT = ROOT / "checkpoints" / "v3_per_task_codec_20260917_205225_20260924"
CONFIG_DIR = RUN_DIR / "configs"
LOG_DIR = RUN_DIR / "logs"
STATUS_PATH = RUN_DIR / "status.json"
SCHEDULER_LOG = RUN_DIR / "scheduler.log"
RESULT_ROOT = ROOT / "outputs" / "simulation_batch_linux_formal"
PYTHON_BIN = Path("/data/miniconda/envs/dex_env/bin/python")
GPU_IDS = (4, 5, 6)
MAX_PARALLEL_PER_GPU = 6
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 60
POLL_SECONDS = 20
IDLE_MAX_USED_MIB = 1024


@dataclass(frozen=True)
class EvalSpec:
    task: str
    step: int
    seed: int

    @property
    def job_id(self) -> str:
        return f"{self.task}_step{self.step}_seed{self.seed}"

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
JOBS = tuple(EvalSpec(task, 30_000, seed) for task in SINGLE_TASKS for seed in (1, 2)) + tuple(
    EvalSpec(task, 50_000, seed) for task in BIMANUAL_TASKS for seed in (1, 2)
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


def gpu_used_mib() -> dict[int, int]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return {}
    values: dict[int, int] = {}
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 2 and all(field.isdigit() for field in fields):
            values[int(fields[0])] = int(fields[1])
    return values


def prepare_and_launch(spec: EvalSpec, gpu: int, attempt: int) -> dict[str, object]:
    batch_name = f"{CAMPAIGN}_{spec.job_id}_attempt{attempt}"
    config_path = CONFIG_DIR / f"{spec.job_id}_gpu{gpu}_attempt{attempt}.yaml"
    prep_log = LOG_DIR / f"{spec.job_id}_attempt{attempt}_prepare.log"
    command = [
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
        str(gpu),
        "--expected-step",
        str(spec.step),
        "--batch-name",
        batch_name,
        "--max-parallel-evaluations",
        "1",
    ]
    with prep_log.open("ab", buffering=0) as handle:
        result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"config preparation exit={result.returncode}; see {prep_log}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"generated config is not a mapping: {config_path}")
    config["test_mode"] = "standard"
    config["seeds"] = [spec.seed]
    config["runs_per_seed"] = 50
    temporary = config_path.with_suffix(".yaml.tmp")
    temporary.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    temporary.replace(config_path)

    run_log = LOG_DIR / f"{spec.job_id}_gpu{gpu}_attempt{attempt}.log"
    handle = run_log.open("ab", buffering=0)
    env = os.environ.copy()
    env.update(
        {
            "TORCHINDUCTOR_CACHE_DIR": str(RUN_DIR / "torchinductor" / f"gpu{gpu}"),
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
    log(f"EVAL launch job={spec.job_id} attempt={attempt} gpu={gpu} pid={process.pid}")
    return {
        "spec": spec,
        "gpu": gpu,
        "attempt": attempt,
        "process": process,
        "handle": handle,
        "result_csv": RESULT_ROOT / batch_name / "success_rates.csv",
    }


def valid_completed_result(path: Path, seed: int) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        return bool(rows) and all(
            row.get("Status") == "completed"
            and row.get("ExitCode") == "0"
            and row.get("Runs") == "50"
            and row.get("Seed") == str(seed)
            for row in rows
        )
    except (OSError, csv.Error):
        return False


def main() -> int:
    for directory in (RUN_DIR, CONFIG_DIR, LOG_DIR, RUN_DIR / "torchinductor"):
        directory.mkdir(parents=True, exist_ok=True)
    missing = [str(spec.checkpoint) for spec in JOBS if not spec.checkpoint.is_file()]
    if missing:
        raise FileNotFoundError("missing checkpoints: " + ", ".join(missing))

    previous = read_status()
    old_states = previous.get("evaluation", {})
    old_attempts = previous.get("attempts", {})
    if not isinstance(old_states, dict):
        old_states = {}
    if not isinstance(old_attempts, dict):
        old_attempts = {}
    states = {
        spec.job_id: ("completed" if old_states.get(spec.job_id) == "completed" else "pending")
        for spec in JOBS
    }
    attempts: dict[str, int] = {}
    for spec in JOBS:
        try:
            attempts[spec.job_id] = max(0, int(old_attempts.get(spec.job_id, 0)))
        except (TypeError, ValueError):
            attempts[spec.job_id] = 0
    pending = [spec for spec in JOBS if states[spec.job_id] != "completed"]
    active: dict[int, list[dict[str, object]]] = {gpu: [] for gpu in GPU_IDS}
    retry_not_before: dict[str, float] = {}
    stop_requested = False

    def request_stop(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        log(f"received signal {signum}; terminating active evaluations")

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    log(
        f"START/RESUME jobs={len(JOBS)} completed={sum(v == 'completed' for v in states.values())} "
        f"pending={len(pending)} gpus={GPU_IDS} parallel_per_gpu={MAX_PARALLEL_PER_GPU}"
    )

    while True:
        for gpu, items in active.items():
            for item in list(items):
                process = item["process"]
                assert isinstance(process, subprocess.Popen)
                returncode = process.poll()
                if returncode is None:
                    continue
                item["handle"].close()
                items.remove(item)
                spec = item["spec"]
                result_csv = item["result_csv"]
                assert isinstance(spec, EvalSpec) and isinstance(result_csv, Path)
                if returncode == 0 and valid_completed_result(result_csv, spec.seed):
                    states[spec.job_id] = "completed"
                    log(f"EVAL completed job={spec.job_id} gpu={gpu} attempt={item['attempt']}")
                elif attempts[spec.job_id] <= MAX_RETRIES:
                    retry_not_before[spec.job_id] = time.time() + RETRY_BACKOFF_SECONDS
                    pending.append(spec)
                    states[spec.job_id] = f"retry_wait_{attempts[spec.job_id]}_of_{MAX_RETRIES}"
                    log(
                        f"EVAL retry-queued job={spec.job_id} gpu={gpu} exit={returncode} "
                        f"retry={attempts[spec.job_id]}/{MAX_RETRIES}"
                    )
                else:
                    states[spec.job_id] = f"failed_exit_{returncode}_retries_exhausted"
                    log(f"EVAL failed job={spec.job_id}; retries exhausted ({MAX_RETRIES})")

        used = gpu_used_mib()
        for gpu in GPU_IDS:
            available = bool(active[gpu]) or used.get(gpu, IDLE_MAX_USED_MIB + 1) <= IDLE_MAX_USED_MIB
            while available and pending and len(active[gpu]) < MAX_PARALLEL_PER_GPU:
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
                    item = prepare_and_launch(spec, gpu, attempts[spec.job_id])
                except Exception as exc:
                    if attempts[spec.job_id] <= MAX_RETRIES:
                        retry_not_before[spec.job_id] = time.time() + RETRY_BACKOFF_SECONDS
                        pending.append(spec)
                        states[spec.job_id] = f"retry_wait_{attempts[spec.job_id]}_of_{MAX_RETRIES}"
                        log(f"EVAL prepare-retry job={spec.job_id} gpu={gpu}: {exc}")
                    else:
                        states[spec.job_id] = f"prepare_failed_retries_exhausted: {exc}"
                        log(f"EVAL prepare-failed job={spec.job_id}; retries exhausted: {exc}")
                    continue
                active[gpu].append(item)
                states[spec.job_id] = f"running_attempt_{attempts[spec.job_id]}"

        write_status(
            {
                "campaign": CAMPAIGN,
                "updated_at": now(),
                "gpu_ids": GPU_IDS,
                "max_parallel_per_gpu": MAX_PARALLEL_PER_GPU,
                "evaluation": states,
                "attempts": attempts,
                "active_per_gpu": {
                    str(gpu): [item["spec"].job_id for item in items]  # type: ignore[union-attr]
                    for gpu, items in active.items()
                    if items
                },
                "pending": [spec.job_id for spec in pending],
            }
        )

        if stop_requested:
            for items in active.values():
                for item in items:
                    process = item["process"]
                    if isinstance(process, subprocess.Popen) and process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
            return 130
        if not any(active.values()) and not pending:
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
