"""Shared host lock and process counting for independent evaluation queues."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import psutil


@contextmanager
def gpu_dispatch_lock():
    path=Path(os.environ.get('DEX_EVAL_GPU_POOL_LOCK','/tmp/dex_eval_gpu_dispatch.lock'))
    with path.open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        yield


def gpu_has_slot(gpu,limit,min_free_mb=4500):
    count=0
    for process in psutil.process_iter(['cmdline']):
        command=process.info.get('cmdline') or []
        if not any(value.endswith('worker_entry.py') or value.endswith('linux_loacl.run_eval') for value in command):continue
        try:
            if process.status()==psutil.STATUS_ZOMBIE:continue
            if process.environ().get('CUDA_VISIBLE_DEVICES','')==str(gpu):count+=1
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    if count>=limit:return False
    free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    return free>=min_free_mb
