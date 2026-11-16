"""Validate complete task/seed rollouts before aggregating success rates."""
import csv
import statistics
from pathlib import Path
from models.v3.latent_codec import file_sha256


def aggregate_success_rates(path, tasks, seeds=(0, 1, 2), runs_per_seed=50):
    runs_per_seed=int(runs_per_seed)
    if runs_per_seed<=0:raise ValueError("runs_per_seed must be positive")
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct evaluation seeds")
    with Path(path).open(newline='') as handle:
        rows = [r for r in csv.DictReader(handle) if r['Seed'] in {str(seed) for seed in seeds}]
    expected = {(task,str(seed)) for task in tasks for seed in seeds}
    found = {(r['Task'],r['Seed']) for r in rows}
    if found != expected or len(rows)!=len(expected):
        raise ValueError('Missing or duplicate task/seed evaluation results')
    if any(r['Status']!='completed' or int(r['Runs'])!=runs_per_seed or int(r['ExitCode'])!=0 for r in rows):
        raise ValueError('Incomplete/failed rollouts cannot be used for a paper success rate')
    per_task = {}
    for task in tasks:
        selected = [r for r in rows if r['Task']==task]
        successes = sum(int(r['Successes']) for r in selected)
        per_task[task] = dict(successes=successes, runs=runs_per_seed*len(seeds), success_rate_percent=100*successes/(runs_per_seed*len(seeds)))
    per_seed = {str(seed): statistics.fmean(
        100*int(r['Successes'])/runs_per_seed for r in rows if r['Seed']==str(seed)) for seed in seeds}
    return dict(csv_path=str(path), csv_sha256=file_sha256(path),
                successes=sum(v['successes'] for v in per_task.values()), runs=runs_per_seed*len(expected),
                macro_success_rate_percent=statistics.fmean(per_seed.values()),
                evaluation_seeds=list(seeds),
                evaluation_seed_population_std_percent=statistics.pstdev(per_seed.values()) if len(seeds)>1 else None,
                per_seed_macro_percent=per_seed, per_task=per_task)
