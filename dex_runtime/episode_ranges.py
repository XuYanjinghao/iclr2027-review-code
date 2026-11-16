"""Validated global episode ranges for concurrent evaluator fragments."""

def episode_bounds(total, selection=None):
    start,end=(0,int(total)) if selection is None else map(int,selection)
    if not 0<=start<end<=int(total):
        raise ValueError(f'Invalid episode range [{start},{end}) for budget {total}')
    return start,end


def resume_episode_index(rows, start, end, seed):
    if len(rows)>end-start:
        raise ValueError('Resume results exceed the selected episode range')
    for offset,row in enumerate(rows):
        index=start+offset
        if int(row['episode'])!=index+1 or int(row['seed'])!=seed+index:
            raise ValueError('Resume episode identifiers or seeds do not match the selected range')
    return start+len(rows)


def replay_reset_prefix(env, count):
    """Seek the seed's reset stream without changing the seed per fragment.

    Audited DexJoCo tasks draw scene randomness at init/reset, not policy steps.
    Replaying reset also reproduces model-state changes made by prior resets.
    """
    for _ in range(int(count)):
        env.reset()


def merge_episode_rows(groups, total=50, seed=0):
    merged={}
    for rows in groups:
        for row in rows:
            episode=int(row['episode'])
            if not 1<=episode<=total or int(row['seed'])!=seed+episode-1:
                raise ValueError('Out-of-range episode or inconsistent seed in evaluation fragment')
            if episode in merged and merged[episode]!=row:
                raise ValueError('Conflicting duplicate episode results')
            merged[episode]=row
    ordered=[merged[k] for k in sorted(merged)]
    prefix=[]
    for episode in range(1,total+1):
        if episode not in merged:break
        prefix.append(merged[episode])
    return ordered,prefix
