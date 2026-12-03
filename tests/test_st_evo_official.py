"""Optional full GCN/Evolver oracle against the pinned external dependency.

Run with ST_EVO_PARITY_DEPS pointing to an isolated torch-geometric==2.6.1
installation. No package installation, upstream imports, or networking is done
by the ordinary test suite.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest
import torch

from src.methods.st_evo.artifacts import new_scheduler


@pytest.mark.skipif(not os.getenv('ST_EVO_PARITY_DEPS'), reason='optional isolated official GCN dependency')
def test_full_official_evolver_loss_gradients_and_adam(tmp_path):
    sys.path.insert(0, os.environ['ST_EVO_PARITY_DEPS'])
    try:
        path = Path(__file__).parent/'fixtures/st_evo/official_evolver.py'
        spec = importlib.util.spec_from_file_location('st_evo_official_oracle', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        import torch_geometric
        assert torch_geometric.__version__ == '2.6.1'
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(91)
        expected = module.Evolver(384, 16, 16, 3, 20)
        local = new_scheduler(1)
        # Exercise nonzero vector fields, not just the initial zero output head.
        with torch.no_grad():
            expected.flow_match.net.final_layer.linear.weight.normal_(std=.01)
        missing = local.load_state_dict(expected.state_dict(), strict=False)
        assert missing.missing_keys == ['round_embeddings'] and not missing.unexpected_keys
        x, cond, anchor = torch.randn(4,384), torch.randn(4,384), torch.randn(4,16)
        edges = torch.tensor([[0,1,2],[1,2,3]])
        errors = []
        for training in (False,True):
            expected.train(training); local.train(training)
            for target in (None, anchor):
                torch.manual_seed(19); a = expected(x,edges,cond=cond.clone(),anchor=target)
                torch.manual_seed(19); b = local(x,edges,cond=cond.clone(),anchor=target)
                torch.testing.assert_close(a[1],b[1],atol=1e-6,rtol=1e-5)
                if a[0] is not None:
                    torch.testing.assert_close(a[0],b[0],atol=1e-6,rtol=1e-5)
                errors.append(float((a[1]-b[1]).detach().abs().max()))
        # Same differentiable complete objective, including generated latent field.
        for model in (expected,local):
            model.zero_grad(); torch.manual_seed(28)
            loss, latent = model(x,edges,cond=cond.clone(),anchor=anchor)
            (loss+latent.square().mean()).backward()
        for a,b in zip(expected.parameters(),local.parameters()):
            if a.grad is None: assert b.grad is None
            else: torch.testing.assert_close(a.grad,b.grad,atol=1e-6,rtol=1e-5)
        for model in (expected,local): torch.optim.Adam(model.parameters(),lr=.1).step()
        for a,b in zip(expected.parameters(),local.parameters()):
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
        report = dict(upstream_commit='960692a658198642913a7551460fbdd496572b92',
                      torch_geometric=torch_geometric.__version__,torch=str(torch.__version__),
                      maximum_latent_errors=errors,gradient_and_adam_parity=True,
                      atol=1e-6,rtol=1e-5,api_calls=0)
        if os.getenv('ST_EVO_PARITY_REPORT'):
            destination = Path(os.environ['ST_EVO_PARITY_REPORT'])
            destination.parent.mkdir(parents=True,exist_ok=True)
            with destination.open('x') as handle: json.dump(report,handle,indent=2)
    finally:
        sys.path.remove(os.environ['ST_EVO_PARITY_DEPS'])
        if 'old_threads' in locals(): torch.set_num_threads(old_threads)
