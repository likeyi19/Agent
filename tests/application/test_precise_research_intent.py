"""Precise downstream requests are typed intent, never scientific authority."""
from dataclasses import asdict, replace
import json

import pytest

from agent.application.raw_handoff import empty
from agent.application.turn_decisions import (
    Execute, IntentError, RequestRoles, RetainedParameter, ScientificQuestion, ScientificTarget,
    decision_schema, parse_decision,
)
from agent.schemas.orchestration import _serialize


def parse(value):
    return parse_decision(json.dumps(dict(turn_schema_version=1, decision=value)))


def comparison(section='category_association'):
    return dict(left='new', right='g3', detail=None if section is None else dict(
        section=section, field='result:leiden', other_field='result:leiden', offset=0, limit=8))


@pytest.mark.parametrize('section', [None, 'category_counts', 'category_association'])
def test_exact_comparison_implies_delivery_without_changing_operands(section):
    selected = comparison(section)
    decision = parse(dict(kind='execute_plan', target='cluster_cells', comparison=selected))
    assert isinstance(decision, Execute)
    assert _serialize(decision.comparison) == selected
    assert decision.delivery == ('comparison',)
    assert decision.references == ()  # Capture binds exact references at its existing owner.
    with pytest.raises(TypeError):
        decision.comparison['left'] = 'g8'


@pytest.mark.parametrize('operand', ['new', 'g3'])
@pytest.mark.parametrize('section', ['category_counts', 'category_association'])
def test_one_result_can_compare_distinct_source_and_computed_fields(operand, section):
    selected = comparison(section)
    selected.update(left=operand, right=operand)
    selected['detail']['other_field'] = 'source:cell_type'
    decision = parse(dict(kind='execute_plan', target='cluster_cells', comparison=selected))
    assert _serialize(decision.comparison) == selected
    assert decision.delivery == ('comparison',)


def test_missing_file_request_retains_explicit_accepted_parameter_reference():
    value = dict(kind='request_roles', target='pca_embed_cells', roles=[],
        required_roles=[dict(tool='pca_embed_cells', port='dataset')],
        retain_parameters=[dict(result='g3', argument='n_components')])
    assert parse(value).retain_parameters == (RetainedParameter('g3', 'n_components'),)
    with pytest.raises(IntentError, match='invalid_decision'):
        parse(value | dict(retain_parameters=value['retain_parameters'] * 2))


@pytest.mark.parametrize('field,target', [
    ('fastq', 'run_chromap'), ('bam', 'run_snapatac2'),
    ('fragments', 'run_snapatac2'), ('annotation', 'annotate_scATAC_cell_types'),
    ('epizoo', 'epizoo_embed_cells'), (None, 'inspect_scATAC'),
])
def test_role_prerequisite_retains_the_same_precise_research_intent(field, target):
    visual = dict(coordinates='new', labels='source.0', field='source:cell_type')
    value = dict(kind='request_roles', target=target, roles=[], required_roles=[],
        comparison=comparison(), visualization=visual, references=['g3'],
        delivery=['explanation'], unfulfilled=['separately unavailable outcome'])
    if field is None:
        value['required_roles'] = [dict(tool=target, port='dataset')]
    else:
        declared = empty(field)
        if field == 'epizoo':
            declared = replace(declared, operation='inference')
        value[field] = asdict(declared)
    decision = parse(value)
    assert isinstance(decision, RequestRoles)
    assert _serialize(decision.comparison) == comparison()
    assert _serialize(decision.visualization) == visual
    assert decision.delivery == ('explanation', 'comparison', 'visualization')
    assert decision.references == ('g3',)
    assert decision.unfulfilled == ('separately unavailable outcome',)


@pytest.mark.parametrize('change', [
    dict(left='g3'), dict(right='new'), dict(left='source.0'), dict(left='@current_result'),
    dict(left='step.1'), dict(right=True), dict(extra='selector'), dict(detail={}),
    dict(detail=dict(section='categorical_fields', field=None, other_field=None, offset=0, limit=8)),
    dict(detail=dict(section='category_counts', field='result:leiden', other_field=None, offset=0, limit=8)),
    dict(detail=dict(section='category_association', field='leiden', other_field='result:leiden', offset=0, limit=8)),
    dict(detail=dict(section='category_counts', field='result:leiden', other_field='source:', offset=0, limit=8)),
    dict(detail=dict(section='category_counts', field='result:leiden', other_field='result:leiden', offset=True, limit=8)),
    dict(detail=dict(section='category_counts', field='result:leiden', other_field='result:leiden', offset=0, limit=33)),
])
def test_comparison_rejects_unselected_ambiguous_and_unbounded_operands(change):
    with pytest.raises(IntentError, match='invalid_decision'):
        parse(dict(kind='execute_plan', target='cluster_cells', comparison=comparison() | change))


@pytest.mark.parametrize('coordinates,labels,field', [
    ('new', 'source.0', 'source:cell_type'), ('g2', 'new', 'result:leiden'),
    ('g2', 'g3', 'result:leiden'), ('new', 'new', 'result:leiden'),
])
def test_precise_figure_distinguishes_accepted_source_and_planned_operands(coordinates, labels, field):
    visual = dict(coordinates=coordinates, labels=labels, field=field)
    decision = parse(dict(kind='execute_plan', target='compute_cell_umap', visualization=visual))
    assert _serialize(decision.visualization) == visual
    assert decision.delivery == ('visualization',)


@pytest.mark.parametrize('change', [
    dict(coordinates='source.0'), dict(coordinates='@most_recently_created'),
    dict(labels='source.16'), dict(labels='source.0', field='result:cell_type'),
    dict(field='cell_type'), dict(field='source:'), dict(field='/obs/cell_type'), dict(extra=True),
])
def test_precise_figure_rejects_ambiguous_and_wrong_role_operands(change):
    visual = dict(coordinates='new', labels='source.0', field='source:cell_type') | change
    with pytest.raises(IntentError, match='invalid_decision'):
        parse(dict(kind='execute_plan', target='compute_cell_umap', visualization=visual))


@pytest.mark.parametrize('labels,field', [('g3', 'result:leiden'), ('source.0', 'source:cell_type')])
def test_read_only_figure_request_keeps_accepted_operands_without_fictitious_science(labels, field):
    visual = dict(coordinates='g2', labels=labels, field=field)
    value = dict(kind='answer_scientific', target=dict(output='g2', subject=None),
        comparison=None, focus='question', visualization=visual)
    decision = parse(value)
    assert decision.scientific == ScientificQuestion(ScientificTarget('g2'), visualization=visual)
    for change in (dict(coordinates='new'), dict(labels='new')):
        with pytest.raises(IntentError, match='invalid_decision'):
            parse(value | dict(visualization=visual | change))


def test_historical_coarse_decision_does_not_invent_precise_operands():
    decision = parse(dict(kind='execute_plan', target='compute_cell_umap',
        delivery=['comparison', 'visualization']))
    assert decision.comparison is decision.visualization is None
    assert decision.delivery == ('comparison', 'visualization')
    assert parse(dict(kind='answer_scientific', target=dict(output='g2', subject=None),
        comparison=None, focus='question')).scientific.visualization is None


@pytest.mark.parametrize(('drawing', 'expected'), [
    (dict(coordinates='g1', labels='g2', field='result:leiden'),
     dict(coordinates='g3', labels='g4', field='result:leiden')),
    (dict(kind='coordinate_plot', coordinates='g1', layout='separate', colorings=[]),
     dict(kind='coordinate_plot', coordinates='g3', layout='separate', colorings=[])),
    (dict(kind='coordinate_plot', coordinates='new', layout='separate',
          colorings=[dict(labels='coordinates', fields=['@grouping'])]),
     dict(kind='coordinate_plot', coordinates='new', layout='separate',
          colorings=[dict(labels='coordinates', fields=['@grouping'])])),
    (dict(kind='coordinate_plot', coordinates='g1', layout='separate', colorings=[
        dict(labels='g2', fields=['result:leiden', 'source:group']),
        dict(labels='source.0', fields=['source:celltype']), dict(labels='new', fields=['result:clusters'])]),
     dict(kind='coordinate_plot', coordinates='g3', layout='separate', colorings=[
        dict(labels='g4', fields=['result:leiden', 'source:group']),
        dict(labels='source.0', fields=['source:celltype']), dict(labels='new', fields=['result:clusters'])])),
])
def test_drawing_rebinding_preserves_operand_order_and_exact_identities(drawing, expected, monkeypatch):
    from types import SimpleNamespace
    from agent.application import dialogue_execution, turn_context, turn_decisions

    turn_decisions._validate_visualization(drawing)
    def result(handle, name):
        return dict(handle=handle, canonical=dict(revision_id='accepted', output_name=name,
                                                  accepted_step_sha256=name + '-digest'))

    origin = SimpleNamespace(turn_id='origin', admitted=dict(visualization=drawing),
                             snapshot=[result('g1', 'coordinates'), result('g2', 'labels')])
    current = SimpleNamespace(turn_id='answer', utterance='', admitted={}, preparation=None,
                              snapshot=[result('g4', 'labels'), result('g3', 'coordinates')])
    monkeypatch.setattr(turn_context, 'ordinary_clarification', lambda *_: None)
    monkeypatch.setattr(turn_context, 'result_groups', lambda snapshot, _: snapshot)
    monkeypatch.setattr(dialogue_execution, '_received_origin', lambda *_: origin)
    state = SimpleNamespace(interactions=(origin, current))
    task = dialogue_execution.planning_task(current, state, registry=object())
    assert task['visualization'] == expected
    assert origin.admitted['visualization'] == drawing
