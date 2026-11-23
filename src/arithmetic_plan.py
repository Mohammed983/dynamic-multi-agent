"""Compatibility entrypoints for arithmetic plans; shared logic lives in experiment_plan."""
from .experiment_plan import TOPOLOGIES, code_digest, check_plan
from . import experiment_plan


def build_plan(prepared_data, config, *, limit=40, selection_seed=42,
               topologies=('empty', 'ring', 'fully_connected')):
    return experiment_plan.build_plan(prepared_data, config, limit=limit,
                                      selection_seed=selection_seed, topologies=topologies)


def write_plan(output, prepared_data, config, **kwargs):
    kwargs.setdefault('limit', 40)
    return experiment_plan.write_plan(output, prepared_data, config, **kwargs)
