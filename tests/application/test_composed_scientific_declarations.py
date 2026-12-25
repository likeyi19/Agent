"""Existing statistical tools admit explicit research intent without a manual spec."""
from tests.argument_examples import literal_values
from dataclasses import asdict, replace
import json

import pytest

from agent.application.dialogue_execution import (
    scientific_parameters,
)
from agent.application.turn_decisions import (
    IntentError, ScopedArgument, ScalarChoiceArgument,
    _interpretation_public, decision_schema, parse_decision,
)
from agent.orchestration import build_default_tool_registry
from agent.schemas import AgentPlan, PlanStep


def declared_workflow():
    feature = 'validate_scATAC_feature_space'
    bulk = 'build_replicate_pseudobulk'
    da = 'run_replicate_differential_accessibility'
    values = {
        feature: dict(matrix_source='X', matrix_semantics='fragment_counts',
                      species='mouse', genome_assembly='mm10', coordinate_source='none'),
        bulk: dict(replicate_key='donor', group_key='celltype', condition_key='condition', group_source='raw_obs'),
        da: dict(group_value='Microglia', condition_key='condition', numerator_condition='injured',
                 denominator_condition='control', design_type='independent'),
    }
    registry = build_default_tool_registry()
    utterance = ' '.join(f'{tool}.{key}="{value}".' for tool, args in values.items() for key, value in args.items())
    declarations = []
    offset = 0
    for tool, args in values.items():
        for key, value in args.items():
            start = utterance.index('"' + value + '"', offset) + 1
            offset = start + len(value)
            spec = registry.get(tool).required_arguments[key]
            cls = ScalarChoiceArgument if spec.planning.conversational_choice else ScopedArgument
            declarations.append(cls(tool, key, value, start, offset,
                                    **({'value': value} if cls is ScalarChoiceArgument else {})))
    return registry, utterance, tuple(declarations), values


def test_composed_statistical_intent_binds_and_checks_each_explicit_consumer():
    registry, utterance, declarations, expected = declared_workflow()
    assert len(declarations) > 8
    offered = {(p['tool'], p['argument']) for p in scientific_parameters(registry)}
    assert all((d.tool, d.argument) in offered for d in declarations)
    wire = dict(turn_schema_version=1, decision=dict(kind='execute_plan',
        target='run_replicate_differential_accessibility', arguments=[asdict(d) for d in declarations]))
    parsed = parse_decision(json.dumps(wire))
    projected = operation_settings(registry, utterance, parsed.arguments)
    assert {(r['tool'],r['argument']):r['value'] for r in projected} == {
        (tool,name):value for tool, settings in expected.items() for name,value in settings.items()}


def test_two_operations_can_use_distinct_condition_keys():
    registry = build_default_tool_registry()
    utterance = 'Use "condition" and "other".'
    declarations = tuple(ScopedArgument(tool, 'condition_key', value,
        utterance.index(value), utterance.index(value) + len(value))
        for tool, value in (('build_replicate_pseudobulk', 'condition'),
                            ('run_replicate_differential_accessibility', 'other')))
    from agent.application.dialogue_execution import argument_value
    assert [argument_value(d, registry.get(d.tool).optional_arguments.get(d.argument)
                           or registry.get(d.tool).required_arguments[d.argument], utterance)
            for d in declarations] == ['condition', 'other']


def test_nullable_registered_names_keep_the_exact_user_string():
    registry = build_default_tool_registry()
    text = 'Use layer "raw_counts".'
    declaration = ScopedArgument('validate_scATAC_feature_space', 'layer_key', 'raw_counts', 11, 21)
    assert literal_values(registry, text, {}, (declaration,))['layer_key'] == 'raw_counts'


def expand(schema):
    def visit(node):
        if isinstance(node, dict):
            if '$ref' in node:
                assert set(node) == {'$ref'}
                return visit(schema['$defs'][node['$ref'].removeprefix('#/$defs/')])
            return {k: visit(v) for k, v in node.items() if k != '$defs'}
        return [visit(v) for v in node] if isinstance(node, list) else node
    return visit(schema)



def test_cooutput_references_preserve_all_handles_and_differing_evidence():
    fields = dict(available_fields=['n_cells'], fields_omitted=False, subjects=dict(candidates=[], complete=False))
    rows = [dict(handle='r0', **fields), dict(handle='r1', **fields),
            dict(handle='r2', **(fields | {'available_fields': ['different']})), dict(handle='r3', **fields)]
    public = dict(dialogue=dict(outputs=rows, result_groups=[dict(canonical_output='r0', outputs=['r0', 'r1', 'r2'])]))
    frozen = json.dumps(public)
    projected = _interpretation_public(public, '')['dialogue']['outputs']
    assert [r['handle'] for r in projected] == ['r0', 'r1', 'r2', 'r3']
    assert projected[1] == rows[1]
    assert projected[2] == rows[2] and projected[3] == rows[3]
    assert json.dumps(public) == frozen


def operation_settings(registry, text, declarations):
    from agent.application.scientific_task import _apply_settings, _settings
    from types import SimpleNamespace
    interaction = SimpleNamespace(utterance=text, turn_id='turn', snapshot={})
    operations = {d.tool: dict(tool_name=d.tool, sources=[]) for d in declarations}
    for d in declarations:
        _apply_settings(interaction, dict(argument_step=d.tool, arguments=[asdict(d)]), registry, operations)
    return _settings(operations)


def test_composed_declarations_survive_persisted_record_validation():
    from types import SimpleNamespace
    from agent.application.dialogue_evidence import _explicit_user_parameter_facts, _Unavailable
    from agent.application.session_state import Interaction
    registry, text, declarations, expected = declared_workflow()
    rows = operation_settings(registry, text, declarations)
    interaction = Interaction('turn', text, None, 0, {}, status='admitted', admitted=dict(
        kind='execute', operation='plan', request_id='science', explicit_settings=rows))
    state = SimpleNamespace(turns=[SimpleNamespace(run_id='run', turn_id='turn')], interactions=[interaction])
    run = SimpleNamespace(run_id='run', request_id='science')
    for tool, args in expected.items():
        planned = PlanStep(tool, tool, args)
        step = SimpleNamespace(step_id=tool, tool_name=tool, resolved_arguments=args)
        fact, = _explicit_user_parameter_facts(None, state, run, step, planned)
        assert set(fact.value['parameters']) == set(args)
        step.resolved_arguments = dict(args, **{next(iter(args)): 'different'})
        with pytest.raises(_Unavailable, match='session_parameter_binding_mismatch'):
            _explicit_user_parameter_facts(None, state, run, step, planned)


def test_statistical_source_and_annotation_ground_truth_are_offered_roles():
    tool = build_default_tool_registry().get('validate_scATAC_feature_space')
    port = tool.input_ports['input_path']
    assert len(port.members) == 1
    assert tool.required_arguments[port.members[0].field_name].planning.accepted_artifact_kinds


def test_group_binding_retains_composed_scalar_intent_without_new_file_authority():
    from agent.application.local_resources import RegisteredInputGroup, group_parameters, group_sources, ResourceAdmissionError
    registry, utterance, declarations, _ = declared_workflow()
    values = literal_values(registry, utterance, {}, declarations)
    member = dict(resource_id='local-' + 'a'*64, record_sha256='b'*64,
        source_path='/registered/counts.h5ad', source_sha256='c'*64, input_type='h5ad', label='Counts')
    binding = RegisteredInputGroup([member], values, attachment_candidates=True)
    assert group_parameters(binding, registry) == values
    offered, = group_sources(binding)
    assert offered['source'] == 'source.' + member['resource_id']
    assert member['source_path'] not in json.dumps(offered)
    independent_species = values | {'species': 'Danio rerio'}
    assert group_parameters(RegisteredInputGroup([member], independent_species,
        attachment_candidates=True), registry)['species'] == 'Danio rerio'
    with pytest.raises(ResourceAdmissionError):
        group_parameters(RegisteredInputGroup([member], values | {'hidden_path':'/other.h5ad'},
            attachment_candidates=True), registry)


def test_parameter_projection_preserves_registry_names_and_canonical_details():
    from agent.application.dialogue_execution import scientific_capabilities
    registry=build_default_tool_registry()
    parameters=scientific_parameters(registry)
    public=dict(dialogue=dict(scientific_parameters=parameters, outputs=[], tools=list(registry.names()),
                             capabilities=scientific_capabilities(registry)))
    projected=_interpretation_public(public, '')['dialogue']['capabilities']
    for row in parameters:
        actual=dict(projected[row['tool']]['parameters'][row['argument']])
        expected={k:v for k,v in row.items() if k not in ('tool','argument')}
        if 'member_names' in actual:
            assert set(actual.pop('member_names')) == set(expected['members'])
            assert actual.pop('members') == {}
            expected.pop('members')
        assert actual == expected
    assert public['dialogue']['scientific_parameters'] is parameters
