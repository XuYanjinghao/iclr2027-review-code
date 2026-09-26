#!/usr/bin/env python3
"""Schedule eleven per-task Stage-2 runs and their requested seed-0 evaluations."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = "v3_per_task_codec_20260917_205225_20260924"
CAMPAIGN_DIR = ROOT / "runtime" / CAMPAIGN
CHECKPOINT_ROOT = ROOT / "checkpoints" / CAMPAIGN
OUTPUT_ROOT = ROOT / "outputs" / CAMPAIGN
LOG_ROOT = ROOT / "logs" / CAMPAIGN
EVAL_CONFIG_ROOT = CAMPAIGN_DIR / "eval_configs"
STATUS_PATH = CAMPAIGN_DIR / "status.json"
SCHEDULER_LOG = CAMPAIGN_DIR / "scheduler.log"
PYTHON_BIN = Path("/data/miniconda/envs/dex_env/bin/python")
if not PYTHON_BIN.is_file():
    PYTHON_BIN = Path("/path/to/conda/envs/dex_env/bin/python")

# GPU 6 is reserved for the user and must remain untouched by this campaign.
GPU_IDS = (0, 2, 3, 4, 5)
MAX_EVALS_PER_GPU = 5
MAX_EVAL_RETRIES = 3
EVAL_RETRY_BACKOFF_SECONDS = 60
POLL_SECONDS = 20
FORMAL_TRAINING_MARKER = "V3 Stage-2 command:"
GPU_IDLE_MAX_USED_MIB = 1024


@dataclass(frozen=True)
class TaskSpec:
    name: str
    max_steps: int
    eval_steps: tuple[int, ...]

    @property
    def config(self) -> Path:
        return ROOT / "configs" / "train" / f"v3_stage2_per_task_codec_20260917_205225_{self.name}.yaml"

    @property
    def checkpoint_dir(self) -> Path:
        return CHECKPOINT_ROOT / self.name


TASKS = (
    TaskSpec("click_mouse", 60_000, (50_000, 60_000)),
    TaskSpec("fold_glasses", 60_000, (50_000, 60_000)),
    TaskSpec("hammer_nail", 60_000, (50_000, 60_000)),
    TaskSpec("pick_bucket", 60_000, (50_000, 60_000)),
    TaskSpec("pinch_tongs", 60_000, (50_000, 60_000)),
    TaskSpec("water_plant", 60_000, (50_000, 60_000)),
    TaskSpec("bimanual_assembly", 90_000, (90_000,)),
    TaskSpec("bimanual_hanoi", 90_000, (90_000,)),
    TaskSpec("bimanual_microwave_cook", 90_000, (90_000,)),
    TaskSpec("bimanual_photograph", 90_000, (90_000,)),
    TaskSpec("bimanual_unlock_ipad", 90_000, (90_000,)),
)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(message: str) -> None:
    line = f"[{now()}] {message}"
    print(line, flush=True)
    with SCHEDULER_LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def atomic_status(payload: dict[str, object]) -> None:
    temporary = STATUS_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(STATUS_PATH)


def previous_status() -> dict[str, object]:
    if not STATUS_PATH.is_file():
        return {}
    try:
        value = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def requested_checkpoints_exist(task: TaskSpec) -> bool:
    return all(
        (task.checkpoint_dir / f"checkpoint_step_{step}.pth").is_file()
        for step in task.eval_steps
    )


def gpu_used_memory_mib() -> dict[int, int]:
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
    used: dict[int, int] = {}
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 2 and all(field.isdigit() for field in fields):
            used[int(fields[0])] = int(fields[1])
    return used


def training_env(task: TaskSpec, gpu: int) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHON_BIN": str(PYTHON_BIN),
            "CONFIG_PATH": str(task.config.relative_to(ROOT)),
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "RUN_TAG": f"{CAMPAIGN}_{task.name}",
            "OUTPUT_DIR": str(OUTPUT_ROOT / task.name),
            "CHECKPOINT_DIR": str(task.checkpoint_dir),
            "LOG_DIR": str(LOG_ROOT / task.name),
            "USE_WANDB": "0",
            "ASK_CONFIG": "0",
            "TORCHINDUCTOR_CACHE_DIR": str(CAMPAIGN_DIR / "torchinductor_train" / f"gpu{gpu}"),
            "LATENT_STATS_WORKERS": "8",
            "PREFLIGHT_NUM_WORKERS": "0",
        }
    )
    return env


def launch_training(task: TaskSpec, gpu: int) -> tuple[subprocess.Popen[bytes], object, Path]:
    log_path = CAMPAIGN_DIR / "train_logs" / f"gpu{gpu}_{task.name}.log"
    handle = log_path.open("ab", buffering=0)
    process = subprocess.Popen(
        ["bash", "scripts/one_click_train_v3_stage2.sh"],
        cwd=ROOT,
        env=training_env(task, gpu),
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log(f"TRAIN launch task={task.name} gpu={gpu} pid={process.pid} max_steps={task.max_steps}")
    return process, handle, log_path


def prepare_eval(task: TaskSpec, step: int, gpu: int) -> tuple[Path, Path]:
    job_id = f"{task.name}_step{step}_seed0"
    config_path = EVAL_CONFIG_ROOT / f"{job_id}_gpu{gpu}.yaml"
    prep_log = CAMPAIGN_DIR / "eval_logs" / f"{job_id}_prepare.log"
    checkpoint = task.checkpoint_dir / f"checkpoint_step_{step}.pth"
    command = [
        str(PYTHON_BIN),
        "-u",
        "-m",
        "dex_runtime.linux_loacl.prepare_post_train_eval",
        "--checkpoint",
        str(checkpoint),
        "--template",
        "dex_runtime/linux_loacl/batch_eval_config_formal.yaml",
        "--output",
        str(config_path),
        "--gpu-ids",
        str(gpu),
        "--expected-step",
        str(step),
        "--batch-name",
        f"{CAMPAIGN}_{job_id}",
        "--max-parallel-evaluations",
        "1",
    ]
    with prep_log.open("ab", buffering=0) as handle:
        result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"evaluation config preparation failed for {job_id}; see {prep_log}")
    return config_path, checkpoint


def launch_eval(task: TaskSpec, step: int, gpu: int) -> tuple[subprocess.Popen[bytes], object, Path, str]:
    job_id = f"{task.name}_step{step}_seed0"
    config_path, _ = prepare_eval(task, step, gpu)
    log_path = CAMPAIGN_DIR / "eval_logs" / f"gpu{gpu}_{job_id}.log"
    handle = log_path.open("ab", buffering=0)
    env = os.environ.copy()
    env.update(
        {
            "TORCHINDUCTOR_CACHE_DIR": str(CAMPAIGN_DIR / "torchinductor_eval" / f"gpu{gpu}"),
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
    log(f"EVAL launch job={job_id} gpu={gpu} pid={process.pid}")
    return process, handle, log_path, job_id


def main() -> int:
    for directory in (
        CAMPAIGN_DIR,
        CHECKPOINT_ROOT,
        OUTPUT_ROOT,
        LOG_ROOT,
        EVAL_CONFIG_ROOT,
        CAMPAIGN_DIR / "train_logs",
        CAMPAIGN_DIR / "eval_logs",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    if not PYTHON_BIN.is_file():
        raise FileNotFoundError("dex_env Python executable was not found")
    for task in TASKS:
        if not task.config.is_file():
            raise FileNotFoundError(task.config)

    old_status = previous_status()
    old_eval = old_status.get("evaluation", {})
    if not isinstance(old_eval, dict):
        old_eval = {}
    old_attempts = old_status.get("evaluation_attempts", {})
    if not isinstance(old_attempts, dict):
        old_attempts = {}

    completed_tasks = {task.name for task in TASKS if requested_checkpoints_exist(task)}
    pending_train = [task for task in TASKS if task.name not in completed_tasks]
    active_train: dict[int, dict[str, object]] = {}
    train_state = {
        task.name: ("completed" if task.name in completed_tasks else "pending")
        for task in TASKS
    }
    actual_started: set[str] = set(completed_tasks)
    successful_tasks: set[str] = set(completed_tasks)
    pending_eval: list[tuple[TaskSpec, int]] = []
    active_eval: dict[int, list[dict[str, object]]] = {gpu: [] for gpu in GPU_IDS}
    eval_state: dict[str, str] = {}
    eval_attempts: dict[str, int] = {}
    retry_not_before: dict[str, float] = {}
    for task in TASKS:
        for step in task.eval_steps:
            job_id = f"{task.name}_step{step}_seed0"
            old_state = str(old_eval.get(job_id, "pending"))
            eval_state[job_id] = "completed" if old_state == "completed" else "pending"
            try:
                eval_attempts[job_id] = max(0, int(old_attempts.get(job_id, 0)))
            except (TypeError, ValueError):
                eval_attempts[job_id] = 0
            if task.name in completed_tasks and eval_state[job_id] != "completed":
                pending_eval.append((task, step))
    stop_requested = False

    if completed_tasks:
        log(
            f"RESUME found {len(completed_tasks)}/{len(TASKS)} completed trainings and "
            f"{sum(state == 'completed' for state in eval_state.values())}/{len(eval_state)} completed evaluations"
        )

    def request_stop(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        log(f"received signal {signum}; terminating child process groups")

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    for gpu in GPU_IDS:
        if not pending_train:
            break
        task = pending_train.pop(0)
        process, handle, log_path = launch_training(task, gpu)
        active_train[gpu] = {"task": task, "process": process, "handle": handle, "log": log_path}
        train_state[task.name] = "running_preflight"

    while True:
        for gpu, item in list(active_train.items()):
            task = item["task"]
            process = item["process"]
            log_path = item["log"]
            assert isinstance(task, TaskSpec) and isinstance(process, subprocess.Popen) and isinstance(log_path, Path)
            if task.name not in actual_started and log_path.is_file():
                try:
                    if FORMAL_TRAINING_MARKER in log_path.read_text(encoding="utf-8", errors="replace"):
                        actual_started.add(task.name)
                        train_state[task.name] = "training"
                        log(f"TRAIN formal-start task={task.name} gpu={gpu}")
                except OSError:
                    pass
            returncode = process.poll()
            if returncode is None:
                continue
            item["handle"].close()
            del active_train[gpu]
            if returncode == 0:
                actual_started.add(task.name)
                missing = [step for step in task.eval_steps if not (task.checkpoint_dir / f"checkpoint_step_{step}.pth").is_file()]
                if missing:
                    train_state[task.name] = f"failed_missing_checkpoints_{missing}"
                    log(f"TRAIN invalid-completion task={task.name} gpu={gpu} missing={missing}")
                else:
                    train_state[task.name] = "completed"
                    successful_tasks.add(task.name)
                    pending_eval.extend((task, step) for step in task.eval_steps)
                    log(f"TRAIN completed task={task.name} gpu={gpu}")
            else:
                train_state[task.name] = f"failed_exit_{returncode}"
                log(f"TRAIN failed task={task.name} gpu={gpu} exit={returncode}")
            if pending_train:
                next_task = pending_train.pop(0)
                next_process, next_handle, next_log = launch_training(next_task, gpu)
                active_train[gpu] = {
                    "task": next_task,
                    "process": next_process,
                    "handle": next_handle,
                    "log": next_log,
                }
                train_state[next_task.name] = "running_preflight"

        for gpu, jobs in active_eval.items():
            for item in list(jobs):
                process = item["process"]
                assert isinstance(process, subprocess.Popen)
                returncode = process.poll()
                if returncode is None:
                    continue
                item["handle"].close()
                jobs.remove(item)
                job_id = str(item["job_id"])
                if returncode == 0:
                    eval_state[job_id] = "completed"
                    log(f"EVAL completed job={job_id} gpu={gpu} exit=0")
                else:
                    attempts = eval_attempts[job_id]
                    if attempts <= MAX_EVAL_RETRIES:
                        task = item["task"]
                        step = item["step"]
                        assert isinstance(task, TaskSpec) and isinstance(step, int)
                        retry_not_before[job_id] = time.time() + EVAL_RETRY_BACKOFF_SECONDS
                        pending_eval.append((task, step))
                        eval_state[job_id] = f"retry_wait_{attempts}_of_{MAX_EVAL_RETRIES}"
                        log(
                            f"EVAL retry-queued job={job_id} gpu={gpu} exit={returncode} "
                            f"retry={attempts}/{MAX_EVAL_RETRIES} backoff={EVAL_RETRY_BACKOFF_SECONDS}s"
                        )
                    else:
                        eval_state[job_id] = f"failed_exit_{returncode}_retries_exhausted"
                        log(
                            f"EVAL failed job={job_id} gpu={gpu} exit={returncode}; "
                            f"retries exhausted ({MAX_EVAL_RETRIES})"
                        )

        all_models_started = len(actual_started) == len(TASKS)
        if all_models_started:
            gpu_memory = gpu_used_memory_mib()
            free_eval_gpus = [
                gpu
                for gpu in GPU_IDS
                if gpu not in active_train
                and (
                    bool(active_eval[gpu])
                    or gpu_memory.get(gpu, GPU_IDLE_MAX_USED_MIB + 1) <= GPU_IDLE_MAX_USED_MIB
                )
            ]
            for gpu in free_eval_gpus:
                while pending_eval and len(active_eval[gpu]) < MAX_EVALS_PER_GPU:
                    ready_index = next(
                        (
                            index
                            for index, (candidate, candidate_step) in enumerate(pending_eval)
                            if retry_not_before.get(
                                f"{candidate.name}_step{candidate_step}_seed0", 0.0
                            )
                            <= time.time()
                        ),
                        None,
                    )
                    if ready_index is None:
                        break
                    task, step = pending_eval.pop(ready_index)
                    job_id = f"{task.name}_step{step}_seed0"
                    eval_attempts[job_id] += 1
                    try:
                        process, handle, log_path, job_id = launch_eval(task, step, gpu)
                    except Exception as exc:
                        attempts = eval_attempts[job_id]
                        if attempts <= MAX_EVAL_RETRIES:
                            retry_not_before[job_id] = time.time() + EVAL_RETRY_BACKOFF_SECONDS
                            pending_eval.append((task, step))
                            eval_state[job_id] = f"retry_wait_{attempts}_of_{MAX_EVAL_RETRIES}"
                            log(
                                f"EVAL prepare-retry job={job_id} gpu={gpu}: {exc}; "
                                f"retry={attempts}/{MAX_EVAL_RETRIES}"
                            )
                        else:
                            eval_state[job_id] = f"prepare_failed_retries_exhausted: {exc}"
                            log(f"EVAL prepare-failed job={job_id} gpu={gpu}; retries exhausted: {exc}")
                        continue
                    active_eval[gpu].append(
                        {
                            "process": process,
                            "handle": handle,
                            "log": log_path,
                            "job_id": job_id,
                            "task": task,
                            "step": step,
                        }
                    )
                    eval_state[job_id] = f"running_attempt_{eval_attempts[job_id]}"

        payload: dict[str, object] = {
            "campaign": CAMPAIGN,
            "updated_at": now(),
            "gpu_ids": GPU_IDS,
            "all_models_formal_training_started": len(actual_started) == len(TASKS),
            "actual_started_tasks": sorted(actual_started),
            "training": train_state,
            "evaluation": eval_state,
            "evaluation_attempts": eval_attempts,
            "active_training_gpus": {
                str(gpu): item["task"].name for gpu, item in active_train.items()  # type: ignore[union-attr]
            },
            "active_evaluations_per_gpu": {
                str(gpu): [str(item["job_id"]) for item in jobs] for gpu, jobs in active_eval.items() if jobs
            },
            "pending_training": [task.name for task in pending_train],
            "pending_evaluation": [f"{task.name}_step{step}_seed0" for task, step in pending_eval],
        }
        atomic_status(payload)

        if stop_requested:
            for item in active_train.values():
                process = item["process"]
                if isinstance(process, subprocess.Popen) and process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
            for jobs in active_eval.values():
                for item in jobs:
                    process = item["process"]
                    if isinstance(process, subprocess.Popen) and process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
            return 130

        any_active_eval = any(active_eval.values())
        if not pending_train and not active_train and not pending_eval and not any_active_eval:
            break
        time.sleep(POLL_SECONDS)

    failures = [state for state in train_state.values() if state != "completed"]
    failures.extend(state for state in eval_state.values() if state != "completed")
    if failures:
        log(f"CAMPAIGN finished with {len(failures)} failed or skipped jobs")
        return 1
    log("CAMPAIGN completed: 11 trainings and 17 seed-0 evaluations succeeded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
