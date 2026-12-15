"""Train only from explicitly collected paired intervention data."""
import argparse
import hashlib
import json
from pathlib import Path
from src.training import EdgeTrainingExample, train_controller


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('examples', type=Path, nargs='+')
    parser.add_argument('--evidence-root', type=Path, action='append', default=[])
    parser.add_argument('--unchecked', action='store_true', help='Explicit legacy JSONL or integrity-only input.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--hidden-dims', type=int, nargs='+', default=[32, 16])
    args = parser.parse_args()
    from src.paired_collection import load_export, items_for, load_collection
    rows, provenance, identities, groups = [], [], set(), {}
    compatibility = None
    if args.evidence_root and len(args.evidence_root) != len(args.examples):
        parser.error('Supply one --evidence-root per input bundle, in input order.')
    for index, path in enumerate(args.examples):
        evidence = args.evidence_root[index] if args.evidence_root else None
        if path.is_dir():
            values, binding = load_export(path, evidence_root=evidence, unchecked=args.unchecked)
            for pair in binding['pair_ids']:
                if pair in identities:
                    raise ValueError('Duplicate pair identity across bundles.')
                identities.add(pair)
            provenance.append(binding)
            if evidence:
                collection = load_collection(evidence / 'collection.json', current=False)
                signature = dict(semantics=collection['semantics'], backend=collection['backend_reasoning'],
                    roles=collection['prefix_plan']['roles'], prompt_style=collection['prefix_plan']['config'].get('prompt_style', 'default'))
                if compatibility is not None and signature != compatibility:
                    raise ValueError('Incompatible collection generation/feature contracts.')
                compatibility = signature
                from src.arithmetic_data import question_group
                for item in items_for(collection):
                    key = question_group(item.question)
                    if key in groups and groups[key] != item.split:
                        raise ValueError('Duplicate question group across train/validation.')
                    groups[key] = item.split
        else:
            if not args.unchecked:
                parser.error('Legacy JSONL requires explicit --unchecked.')
            values = [EdgeTrainingExample(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
            binding = {'evidence_verified': False, 'legacy_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
            provenance.append(binding)
        rows.extend(values)
    if len({e.feature_semantics for e in rows}) != 1:
        raise ValueError('Incompatible feature semantics.')
    controller, report = train_controller(rows, tuple(args.hidden_dims), args.epochs, seed=args.seed)
    report['collection_provenance'] = provenance
    report['evidence_verified'] = all(p['evidence_verified'] for p in provenance)
    report['examples_sha256'] = hashlib.sha256(json.dumps([p for p in provenance], sort_keys=True).encode()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    controller.save(args.output)
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
