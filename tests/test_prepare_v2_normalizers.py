import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_v2_normalizers import (
    _is_valid,
    _normalizer_jobs,
    _source_identity,
)
from scripts.ensure_stage1_latent_cache_stage2 import (
    _expected_cache_normalizer_metadata,
)
from train.common.config import load_config
from dataset.action_preprocessing import save_action_normalizer_stats


def test_true_action_config_builds_one_action_normalizer_job_per_dataset():
    cfg = load_config(
        PROJECT_ROOT / "configs/train/v2_stage1_action_query_true_action_d324.yaml"
    )

    jobs = _normalizer_jobs(cfg)

    assert [(job["name"], job["field"]) for job in jobs] == [
        ("EgoDex", "action"),
        ("EgoVerse", "action"),
        ("DexJoCo", "action"),
    ]
    assert all(len(job["entries"]) == 1 for job in jobs)
    assert len({job["output_path"] for job in jobs}) == 3


def test_source_identity_preserves_schema_and_representation(tmp_path):
    task_dir = tmp_path / "task_demo"
    (task_dir / "meta").mkdir(parents=True)
    (task_dir / "meta" / "info.json").write_text(
        '{"data_schema":"d324_state_action_camera_v4",'
        '"representation":"canonical_hand_d324_v1"}',
        encoding="utf-8",
    )

    identity = _source_identity([task_dir])

    assert identity["data_schema"] == "d324_state_action_camera_v4"
    assert identity["source_representation"] == "canonical_hand_d324_v1"


def test_dataset_group_string_path_inherits_global_schema_and_filter():
    cfg = {
        "data": {
            "required_data_schema": "d324_state_action_v2",
            "task_filter": ["global_task"],
            "source_kind_filter": ["randobj"],
            "dataset_groups": [
                {
                    "task_filter": ["group_task"],
                    "dataset_paths": ["../dataset_root"],
                }
            ],
            "statistics_path": "dataset/action_stats.json",
            "state_statistics_path": "dataset/state_stats.json",
        }
    }

    jobs = _normalizer_jobs(cfg)

    assert [job["field"] for job in jobs] == ["action", "state"]
    for job in jobs:
        assert job["entries"] == [
            {
                "path": "../dataset_root",
                "name": "dataset_root",
                "task_filter": ["group_task"],
                "source_kind_filter": ["randobj"],
                "required_data_schema": "d324_state_action_v2",
            }
        ]


def test_strict_validation_checks_task_and_source_kind_coverage(tmp_path):
    stats_path = tmp_path / "state_stats.json"
    save_action_normalizer_stats(
        {
            "statistics_version": "absolute_quantile_v1",
            "representation": "absolute_d324",
            "normalization": "quantile",
            "action_dim": 324,
            "action_q01": [0.0] * 324,
            "action_q99": [1.0] * 324,
            "semantic_field": "state",
            "data_schema": "d324_state_action_v2",
            "task_filter": ["task_a"],
            "source_kind_filter": ["randobj"],
        },
        stats_path,
    )

    valid, detail = _is_valid(
        stats_path,
        field="state",
        required_data_schema="d324_state_action_v2",
        required_task_filter=["task_a", "task_b"],
        required_source_kind_filter=["randobj"],
    )

    assert not valid
    assert "task_filter" in detail


def test_dataset_entry_schema_overrides_group_and_global_schema():
    cfg = {
        "data": {
            "required_data_schema": "global_schema",
            "dataset_groups": [
                {
                    "required_data_schema": "group_schema",
                    "dataset_paths": [
                        {
                            "path": "../dataset_root",
                            "required_data_schema": "entry_schema",
                        }
                    ],
                }
            ],
            "statistics_path": "dataset/action_stats.json",
        }
    }

    jobs = _normalizer_jobs(cfg)

    assert jobs[0]["entries"][0]["required_data_schema"] == "entry_schema"


def test_normalizer_without_required_schema_metadata_is_invalid(tmp_path):
    stats_path = tmp_path / "action_stats.json"
    save_action_normalizer_stats(
        {
            "statistics_version": "absolute_quantile_v1",
            "representation": "absolute_d324",
            "normalization": "quantile",
            "action_dim": 324,
            "action_q01": [0.0] * 324,
            "action_q99": [1.0] * 324,
            "semantic_field": "action",
        },
        stats_path,
    )

    valid, detail = _is_valid(
        stats_path,
        field="action",
        required_data_schema="d324_state_action_v2",
    )

    assert not valid
    assert "data_schema=None" in detail
    assert "d324_state_action_v2" in detail


def test_task_normalizer_builds_action_and_state_jobs_per_task(tmp_path):
    for task_name in ("task_a", "task_b"):
        task_dir = tmp_path / task_name
        (task_dir / "meta").mkdir(parents=True)
        (task_dir / "data").mkdir()
        (task_dir / "meta" / "info.json").write_text("{}", encoding="utf-8")

    cfg = {
        "data": {
            "dataset_paths": [str(tmp_path)],
            "task_normalizer": {
                "enabled": True,
                "action_filename": "action_per_task.json",
                "state_filename": "state_per_task.json",
            },
        }
    }

    jobs = _normalizer_jobs(cfg)

    assert len(jobs) == 4
    assert {(job["name"].split("/")[-1], job["field"]) for job in jobs} == {
        ("task_a", "action"),
        ("task_a", "state"),
        ("task_b", "action"),
        ("task_b", "state"),
    }
    assert {Path(job["output_path"]).name for job in jobs} == {
        "action_per_task.json",
        "state_per_task.json",
    }


def test_stage1_cache_check_uses_episode_task_normalizers():
    class RoleDataset:
        preprocess_stats = {"statistics_sha256": "task-action-sha"}
        state_preprocess_stats = {"statistics_sha256": "task-state-sha"}

    class Dataset:
        preprocess_stats = {"statistics_sha256": "global-action-sha"}
        state_preprocess_stats = {"statistics_sha256": "global-state-sha"}
        action_normalizer_representation = "absolute_d324"
        required_data_schema = "d324_state_action_v2"
        visual_feature_cache = {}

    episode = {
        "intent_lerobot_ds": RoleDataset(),
        "actor_lerobot_ds": RoleDataset(),
        "target_lerobot_ds": RoleDataset(),
    }

    intent = _expected_cache_normalizer_metadata(
        Dataset(), role="intent", episode=episode
    )
    window = _expected_cache_normalizer_metadata(
        Dataset(), role="window", episode=episode
    )

    assert intent["action_statistics_sha256"] == "task-action-sha"
    assert window["action_statistics_sha256"] == "task-action-sha"
    assert window["state_statistics_sha256"] == "task-state-sha"
