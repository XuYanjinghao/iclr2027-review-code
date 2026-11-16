#!/usr/bin/env python3
"""Distribute unfinished seed-0 episodes across GPUs without duplicate trials.

Each fragment retains the original global episode number and base seed. Scene
resets before its interval are replayed to seek the seed's original reset stream.
Only this controller writes canonical task results; fragments use isolated dirs.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from dex_runtime.egl_device import egl_device_id
from dex_runtime.eval_gpu_pool import gpu_dispatch_lock,gpu_has_slot
from dex_runtime.episode_ranges import merge_episode_rows,resume_episode_index
from dex_runtime.linux_loacl.run_batch_eval import build_plans,_evaluation_command,_read_task_result,_write_summary,_aggregate_seed_rows
from dex_runtime.evaluation_summary import aggregate_success_rates
from train.common.config_loader import load_config


def write_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(payload,indent=2));tmp.replace(path)


def load_rows(path):
    path=Path(path)
    return json.loads(path.read_text()).get('results',[]) if path.exists() else []


def cfg_step(cfg):
    return int(cfg.get('post_train_eval',{}).get('checkpoint_global_step',120000))


class AdoptedProcess:
    def __init__(self,pid,output):
        self.pid,self.output=pid,output
    def poll(self):
        try:
            process=psutil.Process(self.pid)
            if process.status()!=psutil.STATUS_ZOMBIE and self.output in process.cmdline():return None
        except psutil.NoSuchProcess:pass
        return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='runtime/released_eval')
    parser.add_argument('--per-gpu',type=int,default=6)
    parser.add_argument('--gpu-pool',help='Physical GPUs shared by all configs, comma-separated')
    parser.add_argument('--shared-pool',action='store_true',help='Count external and pending evaluation processes against the per-GPU limit')
    parser.add_argument('--chunk-size',type=int,default=8)
    parser.add_argument('--warmup-window-seconds',type=float,default=0,help='Limit simultaneous worker startups per GPU')
    parser.add_argument('--max-warming-per-gpu',type=int,default=2)
    parser.add_argument('--config',type=Path,action='append',required=True,default=[],
        help='Verified evaluation config; repeat for checkpoints sharing the process pool. Parent folder names must be unique.')
    args=parser.parse_args();os.chdir(ROOT)
    if args.per_gpu<1 or args.chunk_size<1:raise ValueError('Concurrency and chunk size must be positive')
    work=(ROOT/args.root).resolve();work.mkdir(parents=True,exist_ok=True)
    lock=(work/'episode_parallel.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=work/'episode_parallel_status.json'
    previous_jobs=json.loads(previous.read_text()).get('jobs',[]) if previous.exists() else []
    models=[];jobs=[];active={}
    specifications=([(path.parent.name,work/path.parent.name,path.resolve()) for path in args.config]
        if args.config else [])
    if len({name for name,_,_ in specifications})!=len(specifications):
        raise ValueError('Evaluation config parent names must be unique')
    for kind,folder,config_path in specifications:
        folder.mkdir(parents=True,exist_ok=True);cfg=load_config(config_path)
        assert cfg['seeds']==[0] and int(cfg['runs_per_seed'])>0 and cfg['execution_mode']=='dexjoco_official'
        budget=int(cfg['runs_per_seed'])
        plan=build_plans(cfg)[0];gpus=([int(v) for v in args.gpu_pool.split(',')] if args.gpu_pool else [int(v) for v in cfg['evaluation_gpu_ids']])
        manifest=folder/'episode_parallel_manifest.json'
        entry=dict(kind=kind,folder=folder,cfg=cfg,plan=plan,gpus=gpus,budget=budget,tasks={})
        stored=json.loads(manifest.read_text()) if manifest.exists() else None
        task_jobs=[]
        for task,task_config in zip(plan.task_names,plan.task_configs):
            output=plan.batch_dir/task/'seed_0'
            base_path=folder/'episode_parallel_base'/task/'episode_results.json'
            if not base_path.exists():
                rows=load_rows(output/'episode_results.json');resume_episode_index(rows,0,budget,0)
                write_json(base_path,dict(episodes_requested=budget,results=rows))
            base=load_rows(base_path)
            ranges=([(j['start'],j['end']) for j in stored['jobs'] if j['task']==task] if stored else
                    [(start,min(start+args.chunk_size,budget)) for start in range(len(base),budget,args.chunk_size)])
            local_jobs=[]
            for start,end in ranges:
                fragment=folder/'episode_fragments'/task/f'{start:02d}_{end:02d}'
                fragment.mkdir(parents=True,exist_ok=True)
                command=_evaluation_command(cfg,plan,task_config,fragment,'cuda',seed=0)
                if '--resume' not in command:command.append('--resume')
                command+=['--episode-range',str(start),str(end)]
                job=dict(model=kind,task=task,start=start,end=end,output=str(fragment),command=command,attempts=0,status='queued')
                existing=load_rows(fragment/'episode_results.json');resume_episode_index(existing,start,end,0)
                if len(existing)==end-start:job['status']='completed'
                local_jobs.append(job)
            entry['tasks'][task]=dict(output=output,base=base,jobs=local_jobs)
            task_jobs.append(local_jobs)
        # Round-robin tasks before taking another interval of the same task.
        ordered=[lst[index] for index in range(max((len(lst) for lst in task_jobs),default=0)) for lst in task_jobs if index<len(lst)]
        jobs.extend(ordered)
        write_json(manifest,dict(kind=kind,base_seed=0,episode_budget_per_task=budget,reset_replay=True,
            checkpoint=str(plan.checkpoint),jobs=[{k:j[k] for k in ('task','start','end','output')} for j in ordered]))
        models.append(entry)
    by_kind={m['kind']:m for m in models}
    previous_by_output={job['output']:job for job in previous_jobs if job.get('status')=='running'}
    known_outputs={job['output'] for job in jobs}
    for process in psutil.process_iter(['cmdline']):
        command=process.info.get('cmdline') or []
        if '--output' not in command:continue
        output=command[command.index('--output')+1]
        if output not in known_outputs:continue
        try:
            if process.status()==psutil.STATUS_ZOMBIE:continue
            gpu=int(process.environ()['CUDA_VISIBLE_DEVICES'])
        except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError,ValueError):continue
        old=previous_by_output.get(output,{})
        previous_by_output[output]={**old,'pid':process.pid,'gpu':gpu}
    for job in jobs:
        old=previous_by_output.get(job['output'])
        if old is None or job['status']=='completed':continue
        process=AdoptedProcess(old.get('pid',-1),job['output'])
        if process.poll() is None:
            job.update(status='running',pid=process.pid,gpu=old['gpu'],attempts=old.get('attempts',1))
            stream=(Path(job['output'])/'worker.log').open('a')
            active[process.pid]=(process,job,stream)
            print('ADOPT',job['model'],job['task'],process.pid,'GPU',job['gpu'],flush=True)
    def merge_and_save():
        for model in models:
            count=successes=0;task_counts={}
            for task,info in model['tasks'].items():
                groups=[info['base']]+[load_rows(Path(j['output'])/'episode_results.json') for j in info['jobs']]
                merged,prefix=merge_episode_rows(groups)
                write_json(info['output']/'episode_results.json',dict(episodes_requested=model['budget'],episodes_completed=len(prefix),
                    successes=sum(bool(r['success']) for r in prefix),results=prefix))
                task_counts[task]=len(merged);count+=len(merged);successes+=sum(bool(r['success']) for r in merged)
            selected=[j for j in jobs if j['model']==model['kind']]
            state=dict(kind=model['kind'],stage='evaluate',parallel_episode_mode=True,supervisor_pid=os.getpid(),
                last_reported_step=cfg_step(model['cfg']),target_steps=cfg_step(model['cfg']),physical_gpu_ids=model['gpus'],
                episodes_completed=count,target_episodes=model['budget']*len(model['tasks']),successes=successes,task_episode_counts=task_counts,
                active_jobs=[{k:j.get(k) for k in ('task','start','end','pid','gpu')} for j in selected if j['status']=='running'],
                per_gpu_limit=args.per_gpu,completed_fragments=sum(j['status']=='completed' for j in selected),
                total_fragments=len(selected),updated_at=datetime.now(timezone.utc).isoformat())
            write_json(model['folder']/'status.json',state)
        write_json(work/'episode_parallel_status.json',dict(supervisor_pid=os.getpid(),jobs=[{k:v for k,v in j.items() if k!='command'} for j in jobs]))
    env={**os.environ,'PYTHONPATH':str(ROOT),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
         'NUMEXPR_NUM_THREADS':'1','PYTHONUNBUFFERED':'1','MUJOCO_GL':'egl','PYOPENGL_PLATFORM':'egl',
         'TORCHINDUCTOR_COMPILE_THREADS':'2',
         'LD_LIBRARY_PATH':os.environ.get('LD_LIBRARY_PATH','')}
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).splitlines()[0].strip()
    for candidate in ((ROOT/'.runtime')/f'nvidia-egl-{driver}',Path('/opt/dexjoco')/f'nvidia-egl-{driver}'):
        if candidate.exists():
            env['LD_LIBRARY_PATH']=str(candidate)+':'+env['LD_LIBRARY_PATH']
            env['__EGL_VENDOR_LIBRARY_FILENAMES']=str(candidate/'10_nvidia.json')
            break
    try:
        while True:
            for pid,(process,job,stream) in list(active.items()):
                code=process.poll()
                if code is None:continue
                stream.close();del active[pid]
                rows=load_rows(Path(job['output'])/'episode_results.json')
                resume_episode_index(rows,job['start'],job['end'],0)
                job['exit_code']=code
                if code==0 and len(rows)==job['end']-job['start']:job['status']='completed'
                elif job['attempts']<2:job['status']='queued'
                else:job['status']='failed'
                print('END',job['model'],job['task'],job['start'],job['end'],job['status'],flush=True)
            for model in models:
                for gpu in model['gpus']:
                    used=sum(j['status']=='running' and j.get('gpu')==gpu for j in jobs)
                    while used<args.per_gpu:
                        if args.warmup_window_seconds>0 and sum(j['status']=='running' and j.get('gpu')==gpu and time.time()-j.get('started_at_epoch',0)<args.warmup_window_seconds for j in jobs)>=args.max_warming_per_gpu:break
                        job=next((j for j in jobs if j['model']==model['kind'] and j['status']=='queued'),None)
                        if job is None:break
                        with gpu_dispatch_lock():
                            if args.shared_pool and not gpu_has_slot(gpu,args.per_gpu):break
                            current={**env,'CUDA_VISIBLE_DEVICES':str(gpu),'MUJOCO_EGL_DEVICE_ID':str(egl_device_id(gpu,env))}
                            stream=(Path(job['output'])/'worker.log').open('a')
                            process=subprocess.Popen(job['command'],cwd=ROOT,env=current,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                            job.update(status='running',attempts=job['attempts']+1,pid=process.pid,gpu=gpu,started_at_epoch=time.time())
                            active[process.pid]=(process,job,stream);used+=1
                            print('START',job['model'],job['task'],job['start'],job['end'],'GPU',gpu,'PID',process.pid,flush=True)
            merge_and_save()
            if not active and not any(j['status']=='queued' for j in jobs):break
            time.sleep(5)
        if any(j['status']!='completed' for j in jobs):raise RuntimeError('Some evaluation fragments failed twice')
        for model in models:
            rows=[];cfg=model['cfg'];plan=model['plan']
            for task,info in model['tasks'].items():
                records=load_rows(info['output']/'episode_results.json')
                assert resume_episode_index(records,0,model['budget'],0)==model['budget']
                result=_read_task_result(task,info['output'],0)
                row=dict(Model=plan.batch_name,ExecutionMode=cfg['execution_mode'],Task=result.pop('Task'),Seed=0,**result)
                rows += [row,_aggregate_seed_rows(plan.batch_name,cfg['execution_mode'],task,[row])]
            _write_summary(rows,plan.batch_dir/'success_rates.csv',plan.batch_dir/'success_rates.md')
            measured=aggregate_success_rates(plan.batch_dir/'success_rates.csv',cfg['tasks'],seeds=[0],runs_per_seed=model['budget'])
            write_json(model['folder']/'results.json',dict(measured=measured,protocol='0.6 full-overlap blend, no RTC',baseline_retested=False,
                episode_parallel=dict(per_gpu=args.per_gpu,chunk_size=args.chunk_size,base_seed=0,reset_replay=True)))
            state=json.loads((model['folder']/'status.json').read_text());state.update(stage='complete',success_rate=measured['macro_success_rate_percent'])
            write_json(model['folder']/'status.json',state)
    except BaseException as exc:
        merge_and_save()
        for model in models:
            state=json.loads((model['folder']/'status.json').read_text());state.update(stage='failed',error=repr(exc));write_json(model['folder']/'status.json',state)
        raise


if __name__=='__main__':main()
