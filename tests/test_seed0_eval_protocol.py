import pytest
from dex_runtime.linux_loacl.run_batch_eval import _validate_config, _evaluation_seeds


def test_explicit_formal_seed0_preserves_fifty_episode_budget():
    cfg=dict(test_mode='formal_seed0',seeds=[0],runs_per_seed=50)
    _validate_config(cfg)
    assert _evaluation_seeds(cfg)==(0,)
    with pytest.raises(ValueError,match='exactly seeds'):
        _validate_config(dict(cfg,seeds=[0,1]))
    with pytest.raises(ValueError,match='runs_per_seed: 50'):
        _validate_config(dict(cfg,runs_per_seed=49))
