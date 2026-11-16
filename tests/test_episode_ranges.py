import random
import numpy as np
import pytest
from dex_runtime.episode_ranges import episode_bounds,resume_episode_index,replay_reset_prefix,merge_episode_rows


def row(i):return dict(episode=i+1,seed=i,success=i%2==0)


def test_ranges_preserve_global_episode_and_seed_when_resuming():
    assert episode_bounds(50,None)==(0,50)
    assert episode_bounds(50,[16,24])==(16,24)
    assert resume_episode_index([row(16),row(17)],16,24,0)==18
    for bounds in ([0,51],[20,20],[-1,2]):
        with pytest.raises(ValueError):episode_bounds(50,bounds)
    with pytest.raises(ValueError):resume_episode_index([row(0)],16,24,0)


def test_out_of_order_fragments_do_not_create_duplicates_or_false_prefixes():
    all_rows,prefix=merge_episode_rows([[row(0),row(1)],[row(4),row(5)]])
    assert len(all_rows)==4 and len(prefix)==2
    all_rows,prefix=merge_episode_rows([all_rows,[row(2),row(3)]])
    assert [r['episode'] for r in prefix]==list(range(1,7))
    assert len(merge_episode_rows([all_rows,all_rows])[0])==6
    with pytest.raises(ValueError):merge_episode_rows([[row(0)],[dict(row(0),success=False)]])


def test_reset_replay_preserves_random_scene_sequence_instead_of_reseeding_fragments():
    class Env:
        def reset(self):return (np.random.uniform(size=5),random.random())
    np.random.seed(0);random.seed(0);env=Env();serial=[env.reset() for _ in range(10)]
    np.random.seed(0);random.seed(0);env=Env();replay_reset_prefix(env,7);fragment=[env.reset() for _ in range(3)]
    for a,b in zip(serial[7:],fragment):
        np.testing.assert_array_equal(a[0],b[0]);assert a[1]==b[1]
