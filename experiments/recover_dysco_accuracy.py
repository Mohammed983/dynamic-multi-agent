"""Prepare and check the reviewed DySCo recovery without provider access."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','check','replay'])
    parser.add_argument('--review',type=Path,default=Path('configs/dysco_accuracy_recovery_20261214_v1.json'))
    parser.add_argument('--output',type=Path,default=Path('results/dysco_accuracy_recovery_20261214_v1'))
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    from experiments.parallel_sample_580_offline import disable_network
    disable_network()
    from src.parallel_eval.failed_recovery import prepare,replay_pending
    if args.command=='prepare':
        packet=prepare(args.review,args.output)
        print(json.dumps(dict(plan_id=packet['plan_id'],active_methods=packet['active_methods'],provider_calls_made=0)))
    elif args.command=='replay':
        print(json.dumps(replay_pending(args.output,args.report or args.output/'paid_prefix_replay.json'),indent=2))
    else:
        from src.parallel_eval.preparation import load
        from src.parallel_eval.broker import Broker
        packet=load(args.output);broker=Broker(args.output);broker.verify()
        print(json.dumps(dict(plan_id=packet['plan_id'],methods=broker.status(),provider_calls_made=0),indent=2))


if __name__=='__main__':main()
