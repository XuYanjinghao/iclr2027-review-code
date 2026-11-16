import json
import pytest
from dex_runtime.linux_loacl import run_batch_eval as batch


def prepare(tmp_path, count):
    directory=tmp_path/'batch'
    output=directory/'task'/'seed_0';output.mkdir(parents=True)
    rows=[{'episode':i+1,'seed':i,'success':i%2==0} for i in range(count)]
    (output/'episode_results.json').write_text(json.dumps({'episodes_requested':50,'results':rows}))
    plan=batch.EvaluationPlan(checkpoint=tmp_path/'checkpoint.pth',run_name='run',policy_config=tmp_path/'policy.yaml',
        task_names=('task',),task_configs=(tmp_path/'task.yaml',),batch_name='batch',batch_dir=directory)
    cfg={'test_mode':'formal_seed0','seeds':[0],'runs_per_seed':50,'resume':True,'max_parallel_evaluations':6}
    return cfg,plan


def test_completed_resume_reuses_exact_results_without_starting_model(tmp_path,monkeypatch):
    cfg,plan=prepare(tmp_path,50)
    def reject(*args,**kwargs):
        raise AssertionError('Completed task must not start a model')
    monkeypatch.setattr(batch.subprocess,'Popen',reject)
    rows,failed=batch._run_checkpoint_plan(cfg,plan,model_index=1,model_count=1,device='cpu',gl_backend='egl',environment={})
    assert failed==0
    seed0=next(row for row in rows if row['Seed']==0)
    assert seed0['Runs']==50 and seed0['Successes']==25


def test_partial_resume_still_schedules_the_unfinished_task(tmp_path,monkeypatch):
    cfg,plan=prepare(tmp_path,49)
    def reached(*args,**kwargs):
        raise RuntimeError('unfinished task scheduled')
    monkeypatch.setattr(batch,'_evaluation_command',reached)
    with pytest.raises(RuntimeError,match='unfinished task scheduled'):
        batch._run_checkpoint_plan(cfg,plan,model_index=1,model_count=1,device='cpu',gl_backend='egl',environment={})
