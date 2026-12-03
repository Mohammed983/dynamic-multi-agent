"""Complete model state and immutable training provenance, separate from evaluation."""
import hashlib
from pathlib import Path
import re
import shutil

from ...arithmetic_data import object_hash
from ...openai_client import MODEL
from ...paired_execution import publish, read_json, read_rows
from . import UPSTREAM_COMMIT
from .official_graph import build_model

REQUIRED = {'host_commit', 'upstream_commit', 'policy', 'training_manifest_sha256',
            'training_keys', 'training_question_hashes', 'steps', 'optimizer_parameters',
            'embedding', 'source_files', 'training_ledger_sha256', 'trained'}
REQUIRED |= {'environment', 'training_configuration'}


def validate(provenance, *, require_trained=True):
    if not isinstance(provenance, dict) or set(provenance) != REQUIRED:
        raise ValueError('Incomplete checkpoint provenance.')
    if provenance['upstream_commit'] != UPSTREAM_COMMIT:
        raise ValueError('Checkpoint upstream commit mismatch.')
    for field in ('host_commit',):
        if not re.fullmatch('[a-f0-9]{40}', provenance[field]):
            raise ValueError('Invalid checkpoint source revision.')
    for field in ('training_manifest_sha256', 'training_ledger_sha256'):
        if not re.fullmatch('[a-f0-9]{64}', provenance[field]):
            raise ValueError('Missing training evidence digest.')
    if (type(provenance['steps']) is not int or provenance['steps'] < 0 or
            type(provenance['trained']) is not bool or
            (require_trained and (not provenance['trained'] or provenance['steps'] < 1))):
        raise ValueError('Evaluation requires a trained checkpoint, not random initialization.')
    if provenance['optimizer_parameters'] != ['gcn']:
        raise ValueError('Official-code optimizer must update only GCN parameters.')
    for key in ('training_keys', 'training_question_hashes'):
        values = provenance[key]
        if not isinstance(values, list) or len(values) != len(set(values)) or (require_trained and not values):
            raise ValueError('Training membership must be explicit and unique.')
    embed = provenance['embedding']
    if (not isinstance(embed, dict) or set(embed) != {'model', 'revision', 'files'} or
            embed['model'] != 'sentence-transformers/all-MiniLM-L6-v2' or
            not re.fullmatch('[a-f0-9]{40}', embed['revision']) or not embed['files']):
        raise ValueError('Embedding provenance is incomplete.')
    if not provenance['source_files']:
        raise ValueError('Pinned source inventory is required.')
    if (not isinstance(provenance['environment'], dict) or
            not {'python', 'torch', 'numpy', 'embedding_packages', 'device'} <= provenance['environment'].keys()):
        raise ValueError('Resolved training environment/device evidence is required.')
    configuration = provenance['training_configuration']
    if (not isinstance(configuration, dict) or not {'iterations', 'batch_size', 'learning_rate', 'pricing',
            'model', 'reward_evaluator_sha256', 'tool_image', 'tool_source_sha256'} <= configuration.keys()):
        raise ValueError('Training settings, evaluator, tools and token rates must be attributable.')
    if configuration['model'] != MODEL:
        raise ValueError('Controlled checkpoints must be trained under the matched model snapshot.')
    from .policy import Policy
    Policy(**provenance['policy'])


def save(root, model, provenance, *, optimizer=None, rng=None, temporal_logits=None,
         training_plan=None, training_journal=None):
    import torch
    validate(provenance, require_trained=False)
    if provenance['trained'] and (training_plan is None or training_journal is None):
        raise ValueError('Trained export requires the actual training plan, rows and phase journal.')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    if training_plan is not None:
        shutil.copyfile(Path(training_plan)/'manifest.json', root/'training_manifest.json')
        shutil.copyfile(Path(training_plan)/'rows.jsonl', root/'training_rows.jsonl')
    if training_journal is not None:
        shutil.copyfile(training_journal, root/'training_events.jsonl')
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict() if optimizer else None,
                 rng=torch.get_rng_state() if rng is None else rng,
                 temporal_logits=temporal_logits)
    torch.save(state, root / 'state.pt')
    manifest = dict(schema=1, provenance=provenance,
                    weights_sha256=hashlib.sha256((root/'state.pt').read_bytes()).hexdigest())
    publish(root / 'manifest.json', manifest | {'checkpoint_id': object_hash(manifest)})
    return inspect(root, require_trained=provenance['trained'])


def inspect(root, *, require_trained=True):
    root = Path(root)
    manifest = read_json(root / 'manifest.json')
    if (set(manifest) != {'schema', 'provenance', 'weights_sha256', 'checkpoint_id'} or
            manifest['schema'] != 1 or
            object_hash({k: v for k, v in manifest.items() if k != 'checkpoint_id'}) != manifest['checkpoint_id'] or
            hashlib.sha256((root/'state.pt').read_bytes()).hexdigest() != manifest['weights_sha256']):
        raise ValueError('Checkpoint bytes or identity changed.')
    validate(manifest['provenance'], require_trained=require_trained)
    if manifest['provenance']['trained']:
        provenance = manifest['provenance']
        for name, field in (('training_manifest.json', 'training_manifest_sha256'),
                            ('training_events.jsonl', 'training_ledger_sha256')):
            if hashlib.sha256((root/name).read_bytes()).hexdigest() != provenance[field]:
                raise ValueError('Checkpoint training evidence bytes changed.')
        training = read_json(root/'training_manifest.json')
        if hashlib.sha256((root/'training_rows.jsonl').read_bytes()).hexdigest() != training['rows_sha256']:
            raise ValueError('Checkpoint training rows changed.')
        from .training import validate_training
        keys, hashes = validate_training(read_rows(root/'training_rows.jsonl'), [])
        if keys != provenance['training_keys'] or hashes != provenance['training_question_hashes']:
            raise ValueError('Checkpoint training membership differs from its evidence.')
        previous, updates = None, 0
        for index, row in enumerate(read_rows(root/'training_events.jsonl')):
            if (row.get('phase') != 'training' or row.get('sequence') != index or row.get('previous') != previous or
                    object_hash({k:v for k,v in row.items() if k != 'sha256'}) != row.get('sha256')):
                raise ValueError('Checkpoint training journal chain/phase is invalid.')
            previous = row['sha256']
            updates += row.get('event') == 'artifact' and row.get('key', '').startswith('training/update/')
        if updates != provenance['steps']:
            raise ValueError('Checkpoint step count differs from its training journal.')
    return manifest


def training_accounting(root):
    """Attribute archived training spend without silently counting it as zero."""
    from ...single_agent_poc import _cost, dollars
    manifest = inspect(root)
    rows = read_rows(Path(root)/'training_events.jsonl')
    starts = {r['key']:r for r in rows if r['event']=='started'}
    ends = {r['key']:r for r in rows if r['event'] in {'returned','failed'}}
    known, held = 0, 0
    tokens = dict(input_tokens=0,output_tokens=0,cached_input_tokens=0)
    pricing = manifest['provenance']['training_configuration']['pricing']
    for key, start in starts.items():
        usage = ends.get(key,{}).get('usage')
        cost = _cost({'config':{'pricing':pricing}},usage)
        if cost is None:
            held += start['reservation']
        else:
            known += cost
            for name in tokens:
                tokens[name] += usage[name]
    return dict(physical_api_calls=len(starts),known_provider_tokens=tokens,
                known_api_cost_usd=dollars(known),unresolved_exposure_usd=dollars(held),
                compute_cost_usd=None, checkpoint_id=manifest['checkpoint_id'])


def load(root, *, require_trained=True):
    import torch
    manifest = inspect(root, require_trained=require_trained)
    state = torch.load(Path(root) / 'state.pt', map_location='cpu', weights_only=True)
    if set(state) != {'model', 'optimizer', 'rng', 'temporal_logits'}:
        raise ValueError('Incomplete checkpoint state.')
    model = build_model()
    model.load_state_dict(state['model'], strict=True)
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('Checkpoint contains nonfinite parameters.')
    model.eval()
    return model, manifest, state
