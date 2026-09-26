import json

import torch

from dataset.dexjoco_latent_dp_dataset import (
    fit_or_load_latent_normalizer,
    validate_latent_normalizer,
)


def test_latent_normalizer_fits_valid_tokens_and_reuses_cache(tmp_path):
    root = tmp_path / "cache"
    split = root / "train"
    split.mkdir(parents=True)
    rows = []
    for index in range(2):
        payload_path = root / f"window_{index}.pt"
        torch.save(
            {
                "target_fused_tokens": torch.tensor(
                    [[1.0 + index, 2.0], [99.0, 99.0]]
                ),
                "target_fused_token_validity": torch.tensor([True, False]),
            },
            payload_path,
        )
        rows.append({"role": "window", "cache_path": str(payload_path)})
    (split / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    stats_path = tmp_path / "latent_normalizer.json"
    stats = fit_or_load_latent_normalizer(
        root, split="train", latent_dim=2, statistics_path=stats_path
    )
    assert stats["valid_token_count"] == 2
    assert stats["mean"] == [1.5, 2.0]
    assert stats["std"] == [0.5, 1e-6]
    validate_latent_normalizer(stats, latent_dim=2)

    cached = fit_or_load_latent_normalizer(
        root, split="train", latent_dim=2, statistics_path=stats_path
    )
    assert cached == stats
