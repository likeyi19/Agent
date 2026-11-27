"""Annotation owns the effective activity method after source planning."""
from types import SimpleNamespace

import pytest

from agent.application import annotation_preparation as preparation
from agent.orchestration import build_default_tool_registry
from agent.orchestration.scientific_inputs import ScientificDiagnostic


@pytest.mark.parametrize('inputs,declaration,has_ancestor,expected_source,expected_use_x', [
    ({}, {}, True, 'fragments', False),
    ({}, {}, False, None, True),
    ({'activity_kwargs': {'use_x': True}}, {}, True, None, True),
    ({}, {'activity_method': 'GA-X'}, True, None, True),
    ({}, {'activity_method': 'GA-F'}, True, 'fragments', False),
])
def test_activity_policy_ignores_duplicate_and_unowned_use_x(monkeypatch, inputs, declaration, has_ancestor,
                                                         expected_source, expected_use_x):
    registry = build_default_tool_registry()
    tool = registry.get('annotate_scATAC_cell_types')
    context = SimpleNamespace(tool=tool, step_id='annotation', admitted={'inputs': inputs}, receipts=[],
        properties=lambda path, _: {'fragment_storage': path == 'fragments', 'x': path == 'peaks'})
    monkeypatch.setattr(preparation, '_fragment_activity_source', lambda *_: 'fragments' if has_ancestor else None)
    proposed = dict(input_path='peaks', grouping_path='peaks', activity_source_path='peaks',
                    activity_kwargs={'use_x': True, 'upstream': 0})
    bound = preparation._prepare_activity(proposed, context, declaration)
    assert bound.get('activity_source_path') == expected_source
    assert bound['activity_kwargs'] == {'use_x': expected_use_x, 'upstream': 0}
    assert context.receipts[-1]['use_x'] is expected_use_x
    assert context.receipts[-1]['source'] == (expected_source or 'peaks')


def test_unrelated_proposed_source_never_suppresses_qualified_fragments(monkeypatch):
    context = SimpleNamespace(tool=SimpleNamespace(name='annotate_scATAC_cell_types'), step_id='labels',
        admitted={}, receipts=[], properties=lambda path, _: {'fragment_storage': path == 'fragments'})
    monkeypatch.setattr(preparation, '_fragment_activity_source', lambda *_: 'fragments')
    values = preparation._prepare_activity(dict(input_path='peaks', activity_source_path='unrelated'), context, {})
    assert values['activity_source_path'] == 'fragments'
    assert values['activity_kwargs']['use_x'] is False


def test_conflicting_explicit_activity_methods_are_rejected():
    context = SimpleNamespace(admitted={'inputs': {'activity_kwargs': {'use_x': True}}})
    with pytest.raises(ScientificDiagnostic, match='conflict'):
        preparation._prepare_activity(dict(input_path='peaks'), context, {'activity_method': 'GA-F'})
