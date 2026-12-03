"""Pinned local encoder regression; official DyTopo oracle is unavailable."""
from pathlib import Path
import json
import socket

import numpy as np
import pytest

from src.methods.dytopo.encoder import MiniLMEncoder, verify_artifacts
from src.methods.dytopo.routing import relevance, select_graph

ROOT = Path(__file__).resolve().parents[1]


def test_pinned_local_minilm_numeric_fixture_without_network(monkeypatch):
    pytest.importorskip('sentence_transformers')
    model = ROOT / 'data/published/dytopo/minilm_1110a243'
    if not model.exists():
        pytest.skip('Explicitly fetch the pinned optional local encoder first.')
    spec = json.loads((ROOT / 'configs/dytopo_encoder.json').read_text())
    fixture = json.loads((ROOT / 'tests/fixtures/dytopo/minilm_routing.json').read_text())
    monkeypatch.setattr(socket.socket, 'connect', lambda *args: pytest.fail('Local encoder attempted network access'))
    encoder = MiniLMEncoder(model, spec)
    a = encoder.encode(fixture['texts'])
    b = encoder.encode(fixture['texts'])
    assert a.shape == (4, 384) and a.dtype == np.float32
    np.testing.assert_allclose(a, b, atol=fixture['atol'], rtol=fixture['rtol'])
    scores = relevance(a, 2)
    np.testing.assert_allclose(scores, fixture['relevance'], atol=fixture['atol'], rtol=fixture['rtol'])
    assert [list(edge) for edge in select_graph(scores).edges] == fixture['edges']
    with pytest.raises(ValueError, match='token limit'):
        encoder.encode(['mathematics ' * 300])


def test_encoder_rejects_changed_artifacts_before_loading(tmp_path):
    spec = dict(files={'model.safetensors': dict(size=1, sha256='0' * 64)})
    (tmp_path / 'model.safetensors').write_bytes(b'x')
    with pytest.raises(ValueError, match='hash mismatch'):
        verify_artifacts(tmp_path, spec)
    (tmp_path / 'unexpected.py').write_text('raise RuntimeError()')
    with pytest.raises(ValueError, match='set mismatch'):
        verify_artifacts(tmp_path, spec)
