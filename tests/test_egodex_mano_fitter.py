from pathlib import Path

import numpy as np
import pytest
import torch

from dataset.converter.egodex_geometry import egodex_joint_names
from dataset.converter.egodex_mano_fitter import EgoDexMANOFitter


def _mano_model_path() -> Path:
    return Path(__file__).resolve().parents[2] / "weights" / "MANO"


def test_egodex_joint_mapping_is_thumb_first_and_excludes_metacarpals():
    names = egodex_joint_names("left")
    assert len(names) == 21
    assert names[:5] == (
        "leftHand",
        "leftThumbKnuckle",
        "leftThumbIntermediateBase",
        "leftThumbIntermediateTip",
        "leftThumbTip",
    )
    assert names[5] == "leftIndexFingerKnuckle"
    assert names[-1] == "leftLittleFingerTip"
    assert not any("Metacarpal" in name for name in names)


def test_synthetic_mano_fit_uses_shared_beta_and_masks_low_confidence():
    model_path = _mano_model_path()
    if not model_path.is_dir():
        pytest.skip("MANO model unavailable")
    fitter = EgoDexMANOFitter(
        str(model_path),
        device="cpu",
        shape_sample_frames=4,
        shape_iterations=8,
        pose_iterations=12,
        batch_size=4,
        max_fit_rmse_m=0.03,
    )
    length = 4
    translations = torch.tensor(
        [[0.00, 0.00, 0.50], [0.01, 0.00, 0.50],
         [0.02, 0.00, 0.50], [0.03, 0.00, 0.50]],
        dtype=torch.float32,
    )
    with torch.no_grad():
        joints = fitter.layers["right"].forward(
            torch.zeros(length, 3),
            torch.zeros(length, 45),
            transl=translations,
            betas=torch.zeros(length, 10),
        )["joints_21"].numpy()

    result = fitter.fit(
        "right",
        joints,
        np.ones((length, 21), dtype=np.float32),
    )
    assert result.d162.shape == (length, 162)
    assert result.betas.shape == (10,)
    assert np.all(result.valid_mask == 1)
    assert np.max(result.fit_rmse) <= 0.03

    missing = fitter.fit(
        "right",
        joints,
        np.zeros((length, 21), dtype=np.float32),
    )
    assert np.all(missing.valid_mask == 0)
    assert np.all(missing.d162 == 0)
