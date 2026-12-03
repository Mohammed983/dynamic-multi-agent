"""Bounded reader overhead without weakening durable JSONL evidence guards."""
import json
from pathlib import Path
import pytest
from src.execution import read_rows


def test_reads_unicode_and_crlf_without_bulk_file_buffer(tmp_path,monkeypatch):
    path=tmp_path/'calls.jsonl'
    rows=[{'token':'\u2028','value':'α'},{'token':'\u2029','value':2}]
    original=('\r\n'.join(json.dumps(row,ensure_ascii=False) for row in rows)+'\r\n').encode()
    path.write_bytes(original)
    monkeypatch.setattr(Path,'read_bytes',lambda *a:pytest.fail('A journal reader must not duplicate the full-file byte buffer.'))
    assert read_rows(path)==rows
    with path.open('rb') as handle:assert handle.read()==original


@pytest.mark.parametrize('raw,error',[(b'{"ok":1}\n{"torn":','Incomplete final line'),
                                     (b'{"ok":1}\nnot json\n','Invalid JSONL'),
                                     (b'{"ok":1}\n[]\n','Expected JSON objects'),
                                     (b'{"ok":1}\n{"bad":"\xff"}\n','Invalid JSONL')])
def test_invalid_evidence_is_preserved_and_rejected(tmp_path,raw,error):
    path=tmp_path/'calls.jsonl';path.write_bytes(raw)
    with pytest.raises(ValueError,match=error):read_rows(path)
    assert path.read_bytes()==raw
