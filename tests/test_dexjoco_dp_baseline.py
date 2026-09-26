from pathlib import Path
import pytest

from train.common.config_loader import load_config


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "train" / "dexjoco_dp_t_d324.yaml"


def test_dexjoco_dp_config_is_standalone_and_has_no_v2_graph() -> None:
    raw = CONFIG_PATH.read_text(encoding="utf-8")
    cfg = load_config(CONFIG_PATH)
    assert "extends:" not in raw
    assert cfg["experiment"] == {
        "method": "dexjoco_dp_t",
        "implementation": "standalone",
        "visual_pretraining": "none",
        "condition": "vision_and_proprioception",
    }
    forbidden = {
        "intent_encoder",
        "condition_adapters",
        "latent_dit_policy",
        "flow_matching",
        "task_id_conditioning",
    }
    assert forbidden.isdisjoint(cfg["model"])
    assert cfg["model"]["observation_horizon"] == 2
    assert cfg["model"]["action_horizon"] == 8
    assert cfg["model"]["prediction_horizon"] == 16
    assert cfg["model"]["num_diffusion_steps"] == 100


def test_dexjoco_dp_config_uses_raw_rgb_and_absolute_d324() -> None:
    cfg = load_config(CONFIG_PATH)
    assert cfg["data"]["camera_names"] == [
        "first_person",
        "wrist_right",
    ]
    assert cfg["data"]["action_normalizer"]["representation"] == "absolute_d324"
    assert cfg["model"]["action_dim"] == 324
    assert cfg["model"]["num_cameras"] == 2


def test_dexjoco_dp_model_loss_and_sampling_shapes() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from models.baselines.dexjoco_dp import DexJoCoDiffusionTransformerPolicy

    tiny = {
        "action_dim": 12,
        "proprio_dim": 12,
        "observation_horizon": 2,
        "action_horizon": 3,
        "prediction_horizon": 4,
        "num_cameras": 1,
        "crop_size": 32,
        "spatial_keypoints": 4,
        "model_dim": 32,
        "depth": 1,
        "num_heads": 4,
        "attention_dropout": 0.0,
        "num_diffusion_steps": 4,
    }
    model = DexJoCoDiffusionTransformerPolicy(tiny)
    images = torch.randint(0, 256, (1, 2, 1, 3, 40, 40), dtype=torch.uint8)
    proprio = torch.randn(1, 2, 12)
    action = torch.randn(1, 4, 12).clamp(-1, 1)
    mask = torch.ones_like(action)
    losses = model.compute_loss(
        images=images,
        proprio=proprio,
        action=action,
        action_valid_mask=mask,
    )
    assert losses["loss"].ndim == 0
    losses["loss"].backward()
    model.eval()
    result = model.predict_action(
        images=images,
        proprio=proprio,
        num_inference_steps=2,
    )
    assert result["action_pred"].shape == (1, 4, 12)
    assert result["action"].shape == (1, 3, 12)
    assert torch.equal(result["action"], result["action_pred"][:, :3])


def test_dexjoco_dp_adapter_reads_only_the_replay_observation_window(tmp_path) -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from dataset.dexjoco_dp_dataset import DexJoCoDPDataset

    class FakeLeRobotDataset:
        episodes = [{"episode_index": 7, "parquet_file": "unused.parquet"}]
        preprocess_stats = object()
        state_preprocess_stats = object()
        meta_info = {"data_schema": "test_d324"}

    dataset = object.__new__(DexJoCoDPDataset)
    loader = FakeLeRobotDataset()
    dataset.episodes = [{"lerobot_ds": loader, "local_ep_idx": 0}]
    dataset.pred_horizon = 4
    dataset.actor_history_frames = 1
    dataset.camera_names = ["first_person", "wrist_left", "wrist_right"]
    np.save(tmp_path / "images.npy", np.zeros((10, 3, 3, 8, 8), dtype=np.uint8))
    np.save(tmp_path / "states.npy", np.zeros((10, 324), dtype=np.float32))
    np.save(tmp_path / "state_masks.npy", np.ones((10, 324), dtype=np.float32))
    np.save(tmp_path / "actions.npy", np.zeros((10, 324), dtype=np.float32))
    np.save(tmp_path / "action_masks.npy", np.ones((10, 324), dtype=np.float32))
    np.save(tmp_path / "episode_offsets.npy", np.asarray([0, 10], dtype=np.int64))
    dataset._dp_replay_cache_dir = tmp_path
    dataset._dp_replay_arrays = None
    dataset._dp_episode_offsets = np.asarray([0, 10], dtype=np.int64)
    dataset._process_action_tensors = lambda raw, mask, stats, anchor_state: {
        "action_norm": raw.clone(),
        "action_rel": raw.clone(),
        "valid_mask": mask.clone(),
    }

    sample = dataset._load_actor_episode(0, start_idx=5)

    assert sample["vision"].shape == (2, 3, 3, 8, 8)
    assert sample["proprio"].shape == (2, 324)
    assert sample["action_gt"].shape == (4, 324)
