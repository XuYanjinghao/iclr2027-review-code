import json

import numpy as np
import pytest
from torch.utils.data import Dataset

from dataset.fixed_subset import FixedSubsetDataset, load_or_create_fixed_subset


class NumberDataset(Dataset):
    marker = "forwarded"

    def __len__(self):
        return 20

    def __getitem__(self, index):
        return int(index)


def test_fixed_subset_is_persisted_unique_and_reused(tmp_path):
    path = tmp_path / "subset.npy"
    first = load_or_create_fixed_subset(
        NumberDataset(), sample_count=12, seed=7, index_path=path,
        source_identity={"dataset": "human-v1"},
    )
    second = load_or_create_fixed_subset(
        NumberDataset(), sample_count=12, seed=7, index_path=path,
        source_identity={"dataset": "human-v1"},
    )

    assert isinstance(first, FixedSubsetDataset)
    assert first.marker == "forwarded"
    assert len(first) == 12
    assert len(set(first.indices.tolist())) == 12
    assert np.array_equal(first.indices, second.indices)
    position = first.subset_position_for_source_range(10, 20)
    assert 10 <= first[position] < 20
    assert json.loads(path.with_suffix(".npy.json").read_text())["sample_count"] == 12


def test_fixed_subset_refuses_to_silently_change_contract(tmp_path):
    path = tmp_path / "subset.npy"
    load_or_create_fixed_subset(
        NumberDataset(), sample_count=8, seed=3, index_path=path,
        source_identity="human-v1",
    )

    with pytest.raises(ValueError, match="metadata mismatch"):
        load_or_create_fixed_subset(
            NumberDataset(), sample_count=8, seed=4, index_path=path,
            source_identity="human-v1",
        )
