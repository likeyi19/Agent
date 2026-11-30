from itertools import product

from agent.application.structured_parameters import catalog, parameter_slots
from agent.orchestration.registry import build_default_tool_registry
from agent.tools.analysis.cell_representation import TRAIN, training_strategy


def test_all_epizoo_strategies_bind_through_scoped_parameters():
    registry = build_default_tool_registry()
    slots = parameter_slots(registry, TRAIN, ['strategy'])
    assert list(slots.values()) == [dict(tool=TRAIN, argument='strategy')]
    fields = catalog(registry, TRAIN)[0]['parameters']
    choices = next(field['choices'] for field in fields if field['argument'] == 'strategy')
    assert len(set(choices)) == 8
    for bits in product((False, True), repeat=3):
        value = '/'.join('LoRA' if bit else 'FFT' for bit in bits)
        assert value in choices
        args = registry.validate_arguments(TRAIN, {'strategy':value}, require_complete=False)
        cfg = training_strategy(args['strategy'])
        assert (cfg.use_embedding, cfg.use_transformer, cfg.use_decoder) == bits
    assert training_strategy(None) == training_strategy('FFT/LoRA/LoRA')
