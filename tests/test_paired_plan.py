import pytest
from src.paired_plan import build_design, validate_design


def test_manifest_reproducible_balanced_and_exact():
    design = build_design(benchmark='multi_arith', split='train', item_ids=['a', 'b'])
    assert validate_design(design) == design
    assert design['prefix_requests'] == 8
    assert design['branch_requests'] == 384
    assert sum(p['sides'][0] == 'with' for p in design['pairs']) == len(design['pairs']) // 2
    for pair in design['pairs']:
        assert pair['edge'] not in pair['context']
        assert pair['edge'][0] != pair['edge'][1]
    design['pairs'][0]['edge'] = [0, 0]
    with pytest.raises(ValueError):
        validate_design(design)


@pytest.mark.parametrize('benchmark,split', [('humaneval', 'train'), ('mmlu', 'test'), ('svamp', 'dev')])
def test_reject_unsupported(benchmark, split):
    with pytest.raises(ValueError):
        build_design(benchmark=benchmark, split=split, item_ids=['a'])
