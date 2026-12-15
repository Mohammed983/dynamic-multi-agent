"""Allowlisted measurement conditions; never serialize arbitrary environment values."""
import json
import os
import platform
import subprocess


def measurement_environment(evaluator,conditions=None):
    host=dict(os=platform.platform(),architecture=platform.machine(),python=platform.python_version(),
        logical_cpus=os.cpu_count(),processor=platform.processor(),ram_bytes=None)
    if platform.system()=='Darwin':
        for field,name in [('processor','machdep.cpu.brand_string'),('ram_bytes','hw.memsize')]:
            result=subprocess.run(['sysctl','-n',name],capture_output=True,text=True,timeout=5)
            if result.returncode==0:host[field]=int(result.stdout) if field=='ram_bytes' else result.stdout.strip()
    else:
        try:host['ram_bytes']=os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')
        except (ValueError,OSError):pass
    docker=None
    if evaluator:
        from ..code_evaluator import docker_json
        info=docker_json(evaluator['settings'],'info','--format','{{json .}}')
        docker=dict(cpus=info.get('NCPU'),ram_bytes=info.get('MemTotal'),server_version=info.get('ServerVersion'),
            image_id=evaluator['image_id'],architecture=evaluator['architecture'])
    return dict(host=host,docker=docker,thread_and_cache_settings={name:os.environ.get(name) for name in
        ('OMP_NUM_THREADS','MKL_NUM_THREADS','TOKENIZERS_PARALLELISM','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE')},
        conditions={name:(conditions or {}).get(name,'unknown') for name in
            ('cache_state','known_unrelated_account_activity','known_unrelated_host_activity')},
        note='Unknown activity/cache conditions are not assumed absent; encoder/checkpoint/image identities remain plan-bound.')
