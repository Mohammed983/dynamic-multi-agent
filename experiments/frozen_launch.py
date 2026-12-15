"""Execute verified capsule code while retaining the original project data root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys


def bind_project_data(project_root, source):
    """Bind original data paths before native modules capture their defaults."""
    import src.arithmetic_data
    src.arithmetic_data.ROOT = Path(project_root)
    # TodyComm predates the shared ROOT and derives its own root from __file__.
    # Its pool audit imports both constants by value, so bind them first. Code
    # still loads from the verified capsule; membership and data hashes are
    # checked by the unchanged native audit.
    if 'src/methods/todycomm/plan.py' in source:
        from src.methods.todycomm import plan
        plan.ROOT = Path(project_root)
        plan.DEFAULT_COHORT = plan.ROOT/'results/gpt4o_mini_poc_v1/plan'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--module',choices=['experiments.parallel_sample_580','experiments.runtime_timing',
        'experiments.parallel_sample_580_offline','experiments.runtime_timing_offline'],required=True)
    args,forward=parser.parse_known_args()
    if forward[:1]==['--']:forward=forward[1:]
    output=args.output.resolve();p=json.loads((output/'plan.json').read_text());capsule=output/'source'
    for name,h in p['source'].items():
        if hashlib.sha256((capsule/name).read_bytes()).hexdigest()!=h:raise RuntimeError('Capsule bytes changed.')
    sys.path.insert(0,str(capsule));os.environ['DMA_FROZEN_ROOT']=str(capsule)
    bind_project_data(p['project_root'], p['source'])
    sys.argv=[args.module,*forward]
    runpy.run_module(args.module,run_name='__main__')


if __name__=='__main__':main()
