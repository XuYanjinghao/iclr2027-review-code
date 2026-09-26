from train.train import (
    _resolve_dataloader_delivery_controls,
    _resolve_dataloader_multiprocessing_context,
)


def test_split_specific_multiprocessing_context_overrides_default():
    cfg = {
        "multiprocessing_context": "fork",
        "val_multiprocessing_context": "spawn",
    }

    assert _resolve_dataloader_multiprocessing_context(cfg, 16, split="train") == "fork"
    assert _resolve_dataloader_multiprocessing_context(cfg, 8, split="val") == "spawn"
    assert _resolve_dataloader_multiprocessing_context(cfg, 0, split="train") is None


def test_delivery_controls_support_unordered_train_and_ordered_validation():
    cfg = {
        "train_in_order": False,
        "val_in_order": True,
        "train_dataloader_timeout_seconds": 300,
        "val_dataloader_timeout_seconds": 120,
    }

    assert _resolve_dataloader_delivery_controls(cfg, 16, split="train") == (False, 300.0)
    assert _resolve_dataloader_delivery_controls(cfg, 8, split="val") == (True, 120.0)
    assert _resolve_dataloader_delivery_controls(cfg, 0, split="train") == (True, 0.0)
