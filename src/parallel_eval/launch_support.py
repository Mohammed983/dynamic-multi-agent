"""Private key loading and dispatch of a verified executable source capsule."""
import json
import os
from pathlib import Path
import sys
import time

from ..arithmetic_data import digest


def load_key(path):
    from dotenv import dotenv_values
    value=dotenv_values(Path(path)).get('OPENAI_API_KEY')
    if not isinstance(value,str) or not value.strip():raise ValueError('OPENAI_API_KEY missing from the specified .env file.')
    os.environ['OPENAI_API_KEY']=value
    os.environ['DMA_KEY_FILE']=str(Path(path).resolve())
    return value


def execution_root(default):
    return Path(os.environ.get('DMA_FROZEN_ROOT',str(default)))


def ensure_frozen(output,module,argv):
    output=Path(output).resolve();p=json.loads((output/'plan.json').read_text())
    if p.get('schema')!=2:return
    capsule=output/'source'
    for name,h in p['source'].items():
        if digest(capsule/name)!=h:raise ValueError('Executable source capsule changed.')
    actual=Path(__file__).resolve().parents[2]
    if actual==capsule and os.environ.get('DMA_FROZEN_ROOT')==str(capsule):return
    command=[sys.executable,'-u',str(capsule/'experiments/frozen_launch.py'),'--output',str(output),'--module',module,'--',*argv]
    os.execv(sys.executable,command)


def command_started(output,module):
    """Preserve a launch timestamp across exec, without inheriting another job."""
    path=str(Path(output).resolve())
    try:value=json.loads(os.environ.get('DMA_LAUNCH_CONTEXT','{}'))
    except ValueError:value={}
    if value.get('pid')==os.getpid() and value.get('output')==path and value.get('module')==module:
        return value['started']
    value=dict(pid=os.getpid(),output=path,module=module,started=time.time())
    os.environ['DMA_LAUNCH_CONTEXT']=json.dumps(value)
    return value['started']
