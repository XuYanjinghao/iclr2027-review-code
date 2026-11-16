"""Resolve physical nvidia-smi GPU IDs to EGL device indices by PCI identity."""
from functools import lru_cache
import json
import os
import subprocess
import sys


def mapping_from_pci(physical,egl):
    def pci(value):
        domain,bus,slot=value.strip().lower().split(':')
        return f'{int(domain,16):04x}:{bus}:{slot}'
    by_bus={pci(row['pci']):int(row['index']) for row in egl}
    result={int(row['index']):by_bus.get(pci(row['pci'])) for row in physical}
    if any(value is None for value in result.values()) or len(set(result.values()))!=len(result):
        raise RuntimeError(f'EGL devices do not uniquely cover physical GPUs: {result}')
    return result


def probe_mapping():
    import ctypes as c
    # Called in a fresh subprocess with all CUDA devices visible in PCI order.
    library=c.CDLL('libEGL.so.1')
    library.eglGetProcAddress.argtypes=[c.c_char_p];library.eglGetProcAddress.restype=c.c_void_p
    def extension(name,signature):
        address=library.eglGetProcAddress(name)
        if not address:raise RuntimeError(f'Missing EGL extension: {name!r}')
        return signature(address)
    query=extension(b'eglQueryDevicesEXT',c.CFUNCTYPE(c.c_uint,c.c_int,c.POINTER(c.c_void_p),c.POINTER(c.c_int)))
    attr=extension(b'eglQueryDeviceAttribEXT',c.CFUNCTYPE(c.c_uint,c.c_void_p,c.c_int,c.POINTER(c.c_ssize_t)))
    count=c.c_int()
    if not query(0,None,c.byref(count)):raise RuntimeError('Cannot enumerate EGL devices')
    devices=(c.c_void_p*count.value)()
    if not query(count.value,devices,c.byref(count)):raise RuntimeError('Cannot read EGL devices')
    cuda=c.CDLL('libcuda.so.1')
    if cuda.cuInit(0)!=0:raise RuntimeError('CUDA driver initialization failed')
    cuda.cuDeviceGetPCIBusId.argtypes=[c.c_char_p,c.c_int,c.c_int]
    egl=[]
    for index in range(count.value):
        ordinal=c.c_ssize_t(-1)
        if not attr(devices[index],0x323A,c.byref(ordinal)):continue  # EGL_CUDA_DEVICE_NV
        bus=c.create_string_buffer(40)
        if cuda.cuDeviceGetPCIBusId(bus,len(bus),ordinal.value)!=0:
            raise RuntimeError(f'Cannot identify EGL device {index} CUDA ordinal {ordinal.value}')
        egl.append(dict(index=index,pci=bus.value.decode()))
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,pci.bus_id','--format=csv,noheader,nounits'],text=True)
    physical=[dict(index=int(line.split(',')[0]),pci=line.split(',')[1].strip()) for line in output.splitlines() if line.strip()]
    return mapping_from_pci(physical,egl)


@lru_cache(maxsize=8)
def _cached_mapping(library_path,vendor):
    environment=dict(os.environ)
    environment.pop('CUDA_VISIBLE_DEVICES',None)
    environment['CUDA_DEVICE_ORDER']='PCI_BUS_ID'
    environment['LD_LIBRARY_PATH']=library_path
    if vendor:environment['__EGL_VENDOR_LIBRARY_FILENAMES']=vendor
    else:environment.pop('__EGL_VENDOR_LIBRARY_FILENAMES',None)
    output=subprocess.check_output([sys.executable,os.path.abspath(__file__),'--probe'],env=environment,text=True,timeout=30)
    return {int(key):int(value) for key,value in json.loads(output).items()}


def egl_device_id(physical_gpu,environment=None):
    environment=os.environ if environment is None else environment
    mapping=_cached_mapping(environment.get('LD_LIBRARY_PATH',''),environment.get('__EGL_VENDOR_LIBRARY_FILENAMES',''))
    try:return mapping[int(physical_gpu)]
    except KeyError as exc:raise ValueError(f'Unknown physical GPU: {physical_gpu}') from exc


if __name__=='__main__':
    if sys.argv[1:]!=['--probe']:raise SystemExit('Use --probe')
    print(json.dumps(probe_mapping()))
