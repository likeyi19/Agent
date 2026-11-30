"""Grounded scientific declarations use the shared scalar binding path."""
from dataclasses import asdict, replace
import json

import pytest

from agent.application.dialogue_execution import scientific_parameters
from agent.application.turn_decisions import (
    Clarify, Execute, IntentError, ScalarChoiceArgument, NativeStructuredArgument, ArgumentMember,
    admit_scientific_argument, interpret, parse_decision,
)
from agent.orchestration import build_default_tool_registry
from tests.application.test_composed_scientific_declarations import expand


EXPLICIT = ('Analyze these human scATAC-seq cells with EpiZoo, construct their neighbor graph, '
            'perform Leiden clustering, and compute UMAP.')
OMITTED = ('Analyze these scATAC-seq cells with EpiZoo, construct their neighbor graph, '
           'perform Leiden clustering, and compute UMAP.')
SUPPORTED = 'EpiZoo supports human and mouse. Analyze this dataset using EpiZoo.'


def choice(utterance, literal='human', value='human', *, tool='extract_cell_embeddings', argument='species'):
    start = utterance.index(literal)
    return ScalarChoiceArgument(tool, argument, literal, start, start + len(literal), value)


def numeric(utterance, literal='0.7'):
    start = utterance.index(literal)
    return NativeStructuredArgument(tool='run_snapatac2',native_function='tl.leiden',argument='kwargs',
        literal=literal,start=start,end=start+len(literal),
        members=(ArgumentMember('resolution','number',literal,start,start+len(literal)),))


def wire(decision):
    return json.dumps(dict(turn_schema_version=1, decision=decision))


def public():
    registry = build_default_tool_registry()
    return dict(bases={}, relations=[], dialogue=dict(outputs=[], tools=list(registry.names()),
        scientific_parameters=scientific_parameters(registry)))


def test_old_numeric_wire_and_new_choice_wire_share_one_arguments_contract():
    utterance = EXPLICIT + ' Use resolution 0.7.'
    declarations = (choice(utterance), numeric(utterance))
    parsed = parse_decision(wire(dict(kind='execute_plan', target='run_snapatac2',
        arguments=[asdict(item) for item in declarations])))
    assert parsed == Execute('run_snapatac2', arguments=declarations)
    assert parse_decision(wire(dict(kind='execute_plan', target='run_snapatac2',
        arguments=[asdict(declarations[1])]))) == Execute('run_snapatac2',
            arguments=declarations[1:])
    assert parse_decision(wire(dict(kind='execute_plan', target='run_snapatac2'))) == Execute('run_snapatac2')


def test_reviewed_species_and_fragment_choices_are_offered_in_closed_schema():
    context = public()
    parameters = context['dialogue']['scientific_parameters']
    choices = [row for row in parameters if row.get('choices')]
    registry = build_default_tool_registry()
    for row in choices:
        tool = registry.get(row['tool'])
        spec = tool.required_arguments.get(row['argument'], tool.optional_arguments.get(row['argument']))
        assert tuple(row['choices']) == tuple(v for v in spec.choices if v is not None)
        assert spec.planning.conversational_choice

    offered = {(row['tool'], row['argument']) for row in parameters}
    assert len(parameters) == len(offered)
    from agent.application.turn_decisions import is_exact_string_argument
    for row in parameters:
        if row.get('exact_string'):
            spec = registry.get(row['tool'])
            assert is_exact_string_argument(spec.required_arguments.get(row['argument'], spec.optional_arguments.get(row['argument'])))


@pytest.mark.parametrize('utterance,literal,value', [
    ('Embed these Human cells.', 'Human', 'human'),
    ('Embed these cells from mice.', 'mice', 'mouse'),
    ('请分析 human cells。', 'human', 'human'),
    ('Embed these Homo sapiens cells.', 'Homo sapiens', 'human'),
])
def test_canonical_choice_is_provider_owned_and_span_is_exact(utterance, literal, value):
    declaration = choice(utterance, literal, value)
    spec = build_default_tool_registry().get('extract_cell_embeddings').required_arguments['species']
    assert admit_scientific_argument(declaration, utterance, spec) == value


@pytest.mark.parametrize('change', [dict(value=True), dict(value=1), dict(value=None),
                                  dict(extra='invented'), dict(start=-1), dict(end=5000)])
def test_choice_wire_remains_closed_and_strict(change):
    item = asdict(choice(EXPLICIT)) | change
    with pytest.raises(IntentError, match='invalid_decision'):
        parse_decision(wire(dict(kind='execute_plan', target='run_snapatac2', arguments=[item])))


@pytest.mark.parametrize('literal', [' ', '\t\n'])
def test_whitespace_only_choice_literal_cannot_ground_a_scientific_declaration(literal):
    item = asdict(choice(EXPLICIT)) | dict(literal=literal, start=0, end=len(literal))
    with pytest.raises(IntentError, match='invalid_decision'):
        parse_decision(wire(dict(kind='execute_plan', target='run_snapatac2', arguments=[item])))


@pytest.mark.parametrize('change', [dict(literal='Human'), dict(start=0), dict(end=len(EXPLICIT) + 1),
                                  dict(literal='human', value='macaque')])
def test_invalid_or_ungrounded_choice_never_becomes_a_default(change):
    item = replace(choice(EXPLICIT), **change)
    spec = build_default_tool_registry().get('extract_cell_embeddings').required_arguments['species']
    if change.get('value') == 'macaque':
        # Exact offered literal outranks a contradictory model normalization.
        assert admit_scientific_argument(item, EXPLICIT, spec) == 'human'
    else:
        with pytest.raises(IntentError):
            admit_scientific_argument(item, EXPLICIT, spec)


def test_prompt_assigns_dataset_declaration_and_model_support_meaning_to_interpreter():
    class Model:
        def complete(self, *, prompt, response_schema):
            captured = json.loads(prompt)
            instructions = ' '.join(captured['instructions']).lower()
            assert 'model supporting human and mouse' in instructions and 'not a declaration' in instructions
            assert 'never infer species' in instructions
            assert captured['utterance'] == SUPPORTED
            return wire(dict(kind='execute_plan', target='run_snapatac2', arguments=[]))
    assert interpret(Model(), SUPPORTED, public()).arguments == ()


def test_supported_new_request_with_omitted_declaration_reaches_existing_compiler_handoff():
    class Model:
        def complete(self, *, prompt, response_schema):
            captured = json.loads(prompt)
            assert captured['utterance'] == OMITTED
            variants = expand(response_schema)['properties']['decision']['anyOf']
            execution, = [v['properties'] for v in variants
                          if v['properties']['kind']['enum'] == ['execute_plan']]
            assert 'run_snapatac2' in captured['dialogue']['capabilities']
            assert execution['arguments'].get('minItems', 0) == 0
            assert not captured['dialogue'].get('pending_prerequisite')
            return wire(dict(kind='execute_plan', target='run_snapatac2', arguments=[]))
    decision = interpret(Model(), OMITTED, public())
    assert decision == Execute('run_snapatac2')


def test_historical_missing_species_wire_remains_parseable_without_adding_pending_state():
    assert parse_decision(wire(dict(kind='clarify', reason='missing_species'))) == Clarify('missing_species')
