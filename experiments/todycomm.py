"""TodyComm tools. Offline by default; real dispatch requires verified assets and explicit authorization."""
import argparse
import json
from pathlib import Path

from src.methods.todycomm import BLOCKERS
from src.methods.todycomm import plan, reporting
from src.methods.todycomm.fixtures import run_fixture


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--config', type=Path, default=plan.DEFAULT_CONFIG)
    p.add_argument('--cohort', type=Path, default=plan.DEFAULT_COHORT)
    p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('check')
    p.add_argument('--plan', type=Path, required=True)
    p = commands.add_parser('fixture')
    p.add_argument('--fixture', type=Path, default=plan.ROOT / 'tests/fixtures/todycomm/chain.json')
    p.add_argument('--output', type=Path, required=True)
    for name in ('inspect', 'report'):
        p = commands.add_parser(name)
        p.add_argument('output', type=Path)
    p = commands.add_parser('score')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    commands.add_parser('profile', help='Inspect the versioned clean profile and support matrix; no dispatch.')
    p = commands.add_parser('encoder-check', help='Verify the real local encoder and numeric regression; no download.')
    p.add_argument('--encoder-root', type=Path)
    # An explicit blocked entry point explains the state without loading a key.
    p = commands.add_parser('run', help='Requires a fresh live plan, verified assets and expiring authorization.')
    p.add_argument('--plan', type=Path)
    p.add_argument('--authorization', type=Path)
    p.add_argument('--output', type=Path)
    p = commands.add_parser('prepare-training-pools', help='Freeze explicit train/development IDs against pinned local sources.')
    p.add_argument('--memberships', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('prepare-training', help='Keyless training plan; no rollout generation.')
    p.add_argument('--pools', type=Path, required=True)
    p.add_argument('--jobs', type=Path, required=True)
    p.add_argument('--pricing', type=Path, required=True)
    p.add_argument('--budget-nano-usd', type=int, required=True)
    p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('prepare-live', help='Keyless historical-development smoke/remaining plan; requires trained artifacts.')
    p.add_argument('--checkpoints', type=Path, required=True)
    p.add_argument('--stage', choices=('original_smoke','remaining_development','final_test'), required=True)
    p.add_argument('--pricing', type=Path, required=True)
    p.add_argument('--budget-nano-usd', type=int, required=True)
    p.add_argument('--smoke-review', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('check-live')
    p.add_argument('--plan', type=Path, required=True)
    p = commands.add_parser('authorize', help='Explicit operator attestation; creates no provider and makes no calls.')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--expires-at', required=True)
    p.add_argument('--attest-model-access-and-funds', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    p = commands.add_parser('live-report', help='Keyless scoring of real schema-2 evidence only.')
    p.add_argument('output', type=Path)
    commands.add_parser('code-profile', help='Inspect the separately versioned HumanEval adaptation; no dispatch.')
    p = commands.add_parser('score-code', help='Score one committed code candidate in the isolated evaluator; no generation.')
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--key', required=True)
    p.add_argument('--task-id', required=True)
    p.add_argument('--prepared', type=Path, default=plan.ROOT/'data/prepared/humaneval_v2')
    p.add_argument('--evaluator-config', type=Path, default=plan.ROOT/'configs/humaneval.yaml')
    p = commands.add_parser('freeze-all-six',help='Freeze source-train fitting/internal-development data excluding the entire 282.')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--train-per-benchmark',type=int,default=32)
    p.add_argument('--development-per-benchmark',type=int,default=8)
    p.add_argument('--seed',type=int,default=888)
    p = commands.add_parser('prepare-all-six-training',help='Prepare a keyless all-six training stage; funding is separate.')
    p.add_argument('--pools',type=Path,required=True)
    p.add_argument('--jobs',type=Path)
    p.add_argument('--pricing',type=Path,required=True)
    p.add_argument('--budget-nano-usd',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    p = commands.add_parser('prepare-all-six-smoke',help='Freeze the original 12 smoke questions after audited real training.')
    p.add_argument('--training-root',type=Path,required=True)
    p.add_argument('--pricing',type=Path,required=True)
    p.add_argument('--budget-nano-usd',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    p = commands.add_parser('check-all-six')
    p.add_argument('--plan',type=Path,required=True)
    p = commands.add_parser('authorize-all-six')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--expires-at',required=True)
    p.add_argument('--confirm-funding',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p = commands.add_parser('run-all-six')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--authorization',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    for name in ('audit-all-six-training','report-all-six-smoke','verify-all-six-resume'):
        p=commands.add_parser(name)
        p.add_argument('--run-root',type=Path,required=True)
    p=commands.add_parser('prepare-continuation',help='Keyless faster epoch retaining all paid training evidence.')
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--origin-source-root',type=Path,required=True)
    p.add_argument('--origin-authorization',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p=commands.add_parser('check-continuation')
    p.add_argument('--plan',type=Path,required=True)
    p=commands.add_parser('authorize-continuation',help='Requires explicit approval of the exact failed-request replacement.')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--expires-at',required=True)
    p.add_argument('--confirm-funding',action='store_true')
    p.add_argument('--confirm-exact-failed-request-replacement',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p=commands.add_parser('run-continuation')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--authorization',type=Path,required=True)
    for name in ('prepare-parallel-training','check-parallel-training','authorize-parallel-training','run-parallel-training'):
        p=commands.add_parser(name,help='Fresh three-worker training schedule over unchanged paid evidence.')
        if name=='prepare-parallel-training':
            p.add_argument('--run-root',type=Path,required=True)
            p.add_argument('--origin-source-root',type=Path,required=True)
            p.add_argument('--origin-authorization',type=Path,required=True)
            p.add_argument('--replace-attempt',action='append',default=[])
            p.add_argument('--output',type=Path,required=True)
        else:
            p.add_argument('--plan',type=Path,required=True)
        if name=='authorize-parallel-training':
            p.add_argument('--expires-at',required=True)
            p.add_argument('--confirm-funding',action='store_true')
            p.add_argument('--reviewed-attempt',action='append',default=[])
            p.add_argument('--output',type=Path,required=True)
        if name=='run-parallel-training':p.add_argument('--authorization',type=Path,required=True)
    p=commands.add_parser('prepare-final-test',help='Keyless final-test plan for the frozen 2,286 questions. Does not authorize the remaining 2,274.')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--training-root',type=Path)
    p.add_argument('--checked-at',required=True)
    p.add_argument('--sample',action='store_true')
    p=commands.add_parser('check-final-test')
    p.add_argument('--plan',type=Path,required=True)
    p=commands.add_parser('authorize-final-smoke',help='Authorize only the 12 final-test smoke questions under the $5 cap.')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--expires-at',required=True)
    p.add_argument('--confirm-funding',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p=commands.add_parser('run-final-smoke')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--authorization',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p=commands.add_parser('authorize-final-poster',help='Authorize the locked 120 poster questions at ten times the smoke budget.')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--expires-at',required=True)
    p.add_argument('--confirm-funding',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p=commands.add_parser('run-final-poster')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--authorization',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p=commands.add_parser('authorize-final-sample',help='Authorize the locked 580 questions at the scaled smoke ceiling. Does not spend.')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--expires-at',required=True)
    p.add_argument('--confirm-funding',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p=commands.add_parser('run-final-sample')
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--authorization',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    for name in ('report-final-smoke','verify-final-smoke-resume','review-final-smoke'):
        p=commands.add_parser(name)
        p.add_argument('--plan',type=Path)
        p.add_argument('--run-root',type=Path,required=True)
        if name=='review-final-smoke': p.add_argument('--reviewed-by',required=True)
    args = parser.parse_args(argv)
    try:
        if args.command in {'prepare-parallel-training','check-parallel-training','authorize-parallel-training','run-parallel-training'}:
            from src.methods.todycomm import parallel_epoch,continuation
            if args.command=='prepare-parallel-training':
                result=continuation.summary(parallel_epoch.prepare(args.output,args.run_root,
                    origin_source_root=args.origin_source_root,origin_authorization=args.origin_authorization,
                    replace_attempts=args.replace_attempt))
            elif args.command=='check-parallel-training':result=continuation.summary(parallel_epoch.check(args.plan))
            elif args.command=='authorize-parallel-training':
                result=parallel_epoch.authorize(args.plan,args.output,expires_at=args.expires_at,
                    funding_confirmed=args.confirm_funding,reviewed_attempts=args.reviewed_attempt)
            else:result=parallel_epoch.run(args.plan,args.authorization)
        elif args.command in {'prepare-continuation','check-continuation','authorize-continuation','run-continuation'}:
            from src.methods.todycomm import continuation
            if args.command=='prepare-continuation':
                value=continuation.prepare(args.output,args.run_root,origin_source_root=args.origin_source_root,
                                           origin_authorization=args.origin_authorization)
                result=continuation.summary(value)
            elif args.command=='check-continuation': result=continuation.summary(continuation.check(args.plan))
            elif args.command=='authorize-continuation':
                result=continuation.authorize(args.plan,args.output,expires_at=args.expires_at,
                    confirm_funding=args.confirm_funding,
                    confirm_ambiguous_replacement=args.confirm_exact_failed_request_replacement)
            else: result=continuation.run(args.plan,args.authorization)
        elif args.command in {'prepare-final-test','check-final-test','authorize-final-smoke','run-final-smoke',
                              'authorize-final-poster','run-final-poster','authorize-final-sample','run-final-sample',
                              'report-final-smoke','verify-final-smoke-resume','review-final-smoke'}:
            from src.methods.todycomm import final
            if args.command=='prepare-final-test':
                result=final.prepare(args.output,training_root=args.training_root,checked_at=args.checked_at,sample=args.sample)
                result={k:result[k] for k in ('plan_id','smoke_keys','remaining_questions','remaining_authorized','smoke_budget_nano_usd')}
            elif args.command=='check-final-test':
                value,*_ = final.check(args.plan)
                result={k:value[k] for k in ('plan_id','remaining_questions','remaining_authorized')}
            elif args.command=='authorize-final-smoke':
                result=final.authorize_smoke(args.plan,args.output,args.run_root,expires_at=args.expires_at,
                                             funding_confirmed=args.confirm_funding)
            elif args.command=='run-final-smoke': result=final.run(args.plan,args.authorization,args.output,stage='smoke')
            elif args.command=='authorize-final-poster':
                result=final.authorize_poster(args.plan,args.output,args.run_root,expires_at=args.expires_at,
                                              funding_confirmed=args.confirm_funding)
            elif args.command=='run-final-poster': result=final.run(args.plan,args.authorization,args.output,stage='poster')
            elif args.command=='authorize-final-sample':
                result=final.authorize_sample(args.plan,args.output,args.run_root,expires_at=args.expires_at,
                                              funding_confirmed=args.confirm_funding)
            elif args.command=='run-final-sample': result=final.run(args.plan,args.authorization,args.output,stage='sample')
            elif args.command=='report-final-smoke': result=final.report(args.run_root)
            elif args.command=='verify-final-smoke-resume': result=final.verify_resume(args.plan,args.run_root)
            else: result=final.review(args.run_root,reviewed_by=args.reviewed_by)
        elif args.command=='freeze-all-six':
            from src.methods.todycomm.pools_v2 import prepare
            value=prepare(args.output,train_per_benchmark=args.train_per_benchmark,
                          development_per_benchmark=args.development_per_benchmark,seed=args.seed)
            result={k:value[k] for k in ('sha256','counts','audit')}
        elif args.command in {'prepare-all-six-training','prepare-all-six-smoke','check-all-six','authorize-all-six','run-all-six',
                              'audit-all-six-training','report-all-six-smoke','verify-all-six-resume'}:
            from src.methods.todycomm import all_six
            if args.command=='prepare-all-six-training':
                result=all_six.prepare_training(args.output,args.pools,budget_nano_usd=args.budget_nano_usd,
                    pricing=json.loads(args.pricing.read_text()),requested_jobs=json.loads(args.jobs.read_text()) if args.jobs else None)
            elif args.command=='prepare-all-six-smoke':
                result=all_six.prepare_smoke(args.output,args.training_root,budget_nano_usd=args.budget_nano_usd,
                    pricing=json.loads(args.pricing.read_text()))
            elif args.command=='check-all-six': result=all_six.check(args.plan)
            elif args.command=='authorize-all-six':
                result=all_six.authorize(args.plan,args.output,args.run_root,expires_at=args.expires_at,funding_confirmed=args.confirm_funding)
            elif args.command=='run-all-six': result=all_six.run(args.plan,args.authorization,args.output)
            elif args.command=='audit-all-six-training': result=all_six.audit_training(args.run_root)
            elif args.command=='report-all-six-smoke': result=all_six.report_smoke(args.run_root)
            else: result=all_six.verify_resume(args.run_root)
        elif args.command == 'prepare':
            result = plan.prepare(args.output, config=args.config, cohort_path=args.cohort)
        elif args.command == 'check':
            result = plan.summary(plan.check(args.plan)[0])
        elif args.command == 'fixture':
            result = run_fixture(args.fixture, args.output)
        elif args.command in {'inspect', 'report'}:
            result = reporting.report(args.output)
        elif args.command == 'score':
            result = reporting.score(args.plan, args.output)
        elif args.command == 'profile':
            from src.methods.todycomm.profile import load_profile
            result = load_profile()
        elif args.command == 'encoder-check':
            from src.methods.todycomm.encoder import check_regression, DEFAULT_ROOT
            result = check_regression(args.encoder_root or DEFAULT_ROOT)
        elif args.command == 'prepare-training-pools':
            from src.methods.todycomm.pools import prepare_pools
            pools = prepare_pools(args.output, json.loads(args.memberships.read_text()))
            result = dict(pools_sha256=pools['sha256'], membership_count=len(pools['records']), physical_api_attempts=0)
        elif args.command in {'prepare-training','prepare-live','check-live','authorize'}:
            from src.methods.todycomm import live
            if args.command == 'prepare-training':
                result = live.prepare_training(args.output,args.pools,json.loads(args.jobs.read_text()),
                    budget_nano_usd=args.budget_nano_usd,pricing=json.loads(args.pricing.read_text()))
            elif args.command == 'prepare-live':
                result = live.prepare_evaluation(args.output,json.loads(args.checkpoints.read_text()),stage=args.stage,
                    budget_nano_usd=args.budget_nano_usd,pricing=json.loads(args.pricing.read_text()),
                    smoke_review=json.loads(args.smoke_review.read_text()) if args.smoke_review else None)
            elif args.command == 'check-live':
                result = live.check(args.plan)
            else:
                result = live.authorize(args.plan,args.output,args.run_root,expires_at=args.expires_at,
                    attested_model_access_and_funds=args.attest_model_access_and_funds)
        elif args.command == 'live-report':
            from src.methods.todycomm.live_reporting import report
            result = report(args.output)
        elif args.command == 'code-profile':
            from src.methods.todycomm.code import load_adaptation
            result = load_adaptation()
        elif args.command == 'score-code':
            import yaml
            from src.methods.todycomm.code_scoring import score_episode
            result = score_episode(args.run_root,args.key,args.task_id,
                yaml.safe_load(args.evaluator_config.read_text())['evaluator'],prepared=args.prepared)
        elif args.command == 'run' and args.plan and args.authorization and args.output:
            from src.methods.todycomm.live import run_authorized
            result = run_authorized(args.plan,args.authorization,args.output)
        else:
            raise ValueError('Live TodyComm is blocked. ' + ' '.join(BLOCKERS))
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        parser.exit(2, f'{exc}\n')
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
