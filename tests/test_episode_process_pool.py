"""Exercise the actual dispatcher with multiple processes evaluating one task."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
from scripts import run_parallel_episode_eval as pool


@pytest.mark.parametrize("budget,chunk,base_count",[(50,5,0),(10,1,0),(20,2,0),(20,1,10)])
def test_six_processes_share_one_task_and_resume_without_repeating_episodes(tmp_path,monkeypatch,budget,chunk,base_count):
    monkeypatch.chdir(tmp_path)  # Restore the caller's working directory after pool.main().
    monkeypatch.setattr(pool,'ROOT',tmp_path)
    monkeypatch.setattr(pool,'egl_device_id',lambda gpu,env:5)
    work=tmp_path/'work';config=work/'step_080000'/'eval_verified.yaml'
    cfg=dict(seeds=[0],runs_per_seed=budget,execution_mode='dexjoco_official',evaluation_gpu_ids=[1],tasks=['one_task'],
        post_train_eval=dict(checkpoint_global_step=80000))
    plan=SimpleNamespace(task_names=['one_task'],task_configs=['one_task.yaml'],batch_dir=tmp_path/'results',
        batch_name='80k',checkpoint=tmp_path/'checkpoint.pth')
    if base_count:
        output=plan.batch_dir/'one_task/seed_0';output.mkdir(parents=True)
        (output/'episode_results.json').write_text(json.dumps(dict(results=[dict(episode=i+1,seed=i,success=i%2==0) for i in range(base_count)])))
    monkeypatch.setattr(pool,'load_config',lambda _:cfg)
    monkeypatch.setattr(pool,'build_plans',lambda _:[plan])
    monkeypatch.setattr(pool,'_evaluation_command',lambda cfg,plan,task,output,device,seed:['worker','--output',str(output)])
    monkeypatch.setattr(pool.subprocess,'check_output',lambda *a,**k:'nonexistent-driver\n')
    monkeypatch.setattr(pool.time,'sleep',lambda _:None)
    monkeypatch.setattr(pool,'_read_task_result',lambda task,path,seed:dict(Task=task,SuccessRate=50))
    monkeypatch.setattr(pool,'_aggregate_seed_rows',lambda *args:dict(Task='one_task'))
    monkeypatch.setattr(pool,'_write_summary',lambda *args:None)
    monkeypatch.setattr(pool,'aggregate_success_rates',lambda *a,**k:dict(macro_success_rate_percent=50))
    live=maximum=launched=0
    class Worker:
        def __init__(self,cmd,**kwargs):
            nonlocal live,maximum,launched
            launched+=1;self.pid=100000+launched;self.finished=False
            live+=1;maximum=max(maximum,live)
            assert kwargs['env']['CUDA_VISIBLE_DEVICES']=='1'
            assert kwargs['env']['MUJOCO_EGL_DEVICE_ID']=='5'
            start,end=map(int,cmd[-2:]);output=Path(cmd[cmd.index('--output')+1])
            assert '--episode-range' in cmd and '--resume' in cmd
            rows=[dict(episode=i+1,seed=i,success=i%2==0) for i in range(start,end)]
            (output/'episode_results.json').write_text(json.dumps(dict(results=rows)))
        def poll(self):
            nonlocal live
            if not self.finished:live-=1;self.finished=True
            return 0
    monkeypatch.setattr(pool.subprocess,'Popen',Worker)
    monkeypatch.setattr(sys,'argv',['pool','--root',str(work),'--config',str(config),'--per-gpu','6','--chunk-size',str(chunk)])
    pool.main()
    assert maximum==6 and live==0 and launched==10
    rows=json.loads((plan.batch_dir/'one_task/seed_0/episode_results.json').read_text())['results']
    assert [r['episode'] for r in rows]==list(range(1,budget+1))
    assert [r['seed'] for r in rows]==list(range(budget))
    status=json.loads((work/'step_080000/status.json').read_text())
    assert status['stage']=='complete' and status['last_reported_step']==80000
    pool.main()
    assert launched==10
