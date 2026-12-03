"""Training-scoped format clarification; strict historical scoring stays fixed."""
from dataclasses import asdict
import json
import random

import pytest
from src.methods.st_evo import prompts,planning
from src.reasoning_modes import parse_response
from src.arithmetic_data import object_hash
from src.benchmarks import BenchmarkItem


def item(kind):
    return dict(key='public',item_id='public',benchmark='mmlu' if kind=='option' else 'gsm8k',
                question='Public task',split='train',provenance={},answer_format=kind,
                option_labels='ABCD',prompt_style='default')


def test_option_contract_is_system_priority_and_has_no_answer_demonstration():
    value=prompts.build_request(item('option'),2,0,[(1,'peer analysis')],[],final=True)
    system=value.messages[0]['content']
    assert 'return ONLY one line' in system and 'exactly one uppercase option letter from ABCD' in system
    assert 'option text' in system and 'Markdown' in system
    assert 'Final answer: A' not in system
    assert value.top_logprobs==20
    assert 'reference' not in str(asdict(value))


@pytest.mark.parametrize('text',['Final answer: B) 94','Final answer: C) 0.18','Final answer: 12','Final answer: E) 1/15'])
def test_historical_invalid_forms_are_not_reinterpreted(text):
    assert parse_response(item('option'),text,False,'stop')['invalid'] is True
    assert parse_response(item('option'),'Final answer: B',False,'stop')['invalid'] is False


def test_exposure_lock_preserves_original_holdout_and_skips_attempted_training(monkeypatch,tmp_path):
    pool=[BenchmarkItem(str(i),f'question {i}','A','train',{}) for i in range(60)]
    shuffled=list(pool);random.Random(42).shuffle(shuffled)
    retired=['mmlu/'+shuffled[8].item_id,'mmlu/'+shuffled[10].item_id]
    expected=[x for x in shuffled[8:] if 'mmlu/'+x.item_id not in retired][:40]
    lock=dict(profile=planning.PROFILE,selection=dict(count=40,seed=42,development=8),
              source_inventory={'source':'hash'},forbidden_group_sha256=object_hash([]),
              retired_training_keys={'mmlu':retired},benchmarks={'mmlu':dict(
                  training_keys=['mmlu/'+x.item_id for x in expected],
                  internal_holdout_keys=['mmlu/'+x.item_id for x in shuffled[:8]])})
    path=tmp_path/'lock.json';path.write_text(json.dumps(lock))
    monkeypatch.setattr(planning,'TRAINING_EXPOSURE_LOCK',path)
    partitions=(set(),{'mmlu':pool},{'source':'hash'})
    training,_,audit=planning._select_training(partitions,'mmlu',40,42,8,False)
    holdout,_,_=planning._select_training(partitions,'mmlu',40,42,8,True)
    assert [i['key'] for i in training]==lock['benchmarks']['mmlu']['training_keys']
    assert [i['key'] for i in holdout]==lock['benchmarks']['mmlu']['internal_holdout_keys']
    assert not set(retired)&{i['key'] for i in training+holdout}
    assert audit['retired_training_keys']==sorted(retired)
    with pytest.raises(ValueError,match='lock'):
        planning._select_training(partitions,'mmlu',40,43,8,False)


def test_numeric_and_code_final_contracts_are_system_priority():
    numeric=prompts.build_request(item('numeric'),2,0,[],[],final=True)
    code=prompts.build_request(item('code'),2,0,[],[],final=True)
    assert 'literal prefix "#### "' in numeric.messages[0]['content']
    assert 'function-body continuation' in code.messages[0]['content']
    ordinary=prompts.build_request(item('option'),0,0,[],[])
    assert 'return ONLY one line' not in ordinary.messages[0]['content']
