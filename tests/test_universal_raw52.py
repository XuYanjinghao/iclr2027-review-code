import numpy as np

import dataset.universal_raw52 as raw52_module
from dataset.universal_raw52 import RAW52_DIM, d324_to_universal_raw52


def test_human_d324_maps_to_full_five_finger_raw52():
    values = np.zeros((2, 324), dtype=np.float32)
    values[:, 96:99] = [0.1, 0.2, 0.3]
    values[:, 90] = 1.0
    mask = np.ones_like(values)
    action, action_mask = d324_to_universal_raw52(
        values, mask, dataset_name="EgoDex"
    )
    assert action.shape == (2, RAW52_DIM)
    assert action_mask.shape == action.shape
    assert np.all(action_mask[:, 22:26] > 0.5)
    assert np.all(action_mask[:, 48:52] > 0.5)


def test_dexjoco_raw44_reorders_right_left_and_masks_little(monkeypatch):
    right = np.arange(22, dtype=np.float32)
    left = 100.0 + np.arange(22, dtype=np.float32)
    raw44 = np.concatenate([right, left])[None]
    monkeypatch.setattr(
        raw52_module,
        "d324_to_native_action",
        lambda *args, **kwargs: (raw44, np.ones_like(raw44)),
    )
    action, action_mask = d324_to_universal_raw52(
        np.zeros((1, 324), dtype=np.float32),
        np.ones((1, 324), dtype=np.float32),
        dataset_name="DexJoCo",
    )
    np.testing.assert_array_equal(action[0, :22], left[0:22])
    np.testing.assert_array_equal(action[0, 26:48], right[0:22])
    np.testing.assert_array_equal(action[0, 22:26], 0.0)
    np.testing.assert_array_equal(action[0, 48:52], 0.0)
    np.testing.assert_array_equal(action_mask[0, 22:26], 0.0)
    np.testing.assert_array_equal(action_mask[0, 48:52], 0.0)
