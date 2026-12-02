"""Pending user intent can be corrected; scientific source authority stays exact."""
from dataclasses import asdict
import json

import pytest

pytestmark = pytest.mark.usefixtures('isolated_binding_catalog')


from agent.application.raw_handoff import (
    AnnotationDeclaration, BamDeclaration, FastqDeclaration, FragmentsDeclaration,
    merge, scientific_metadata_fields,
)
from agent.application.turn_decisions import RoleAnswer, IntentError, parse_decision, decision_schema
from test_dialogue_evidence import app


@pytest.mark.parametrize('initial,addition,field,expected', [
    (AnnotationDeclaration(source='source.0', context='blood'),
     AnnotationDeclaration(context='human PBMC'), 'context', 'human PBMC'),
    (BamDeclaration(source='source.0', species='human'),
     BamDeclaration(species='mouse'), 'species', 'mouse'),
    (FragmentsDeclaration(source='source.0', assembly='hg38'),
     FragmentsDeclaration(assembly='mm10'), 'assembly', 'mm10'),
    (FastqDeclaration(species='mouse'), FastqDeclaration(species='human'), 'species', 'human'),
])
def test_pending_metadata_corrections_are_not_source_evidence(initial, addition, field, expected):
    with pytest.raises(ValueError, match='cannot be replaced'):
        merge(initial, addition)
    updated = merge(initial, addition, pending=True)
    assert getattr(updated, field) == expected
    if hasattr(initial, 'source'):
        assert updated.source == initial.source


@pytest.mark.parametrize('initial,addition,field', [
    (AnnotationDeclaration(measurement='reported counts'), AnnotationDeclaration(), 'measurement'),
    (BamDeclaration(source_profile='agent-cb-paired-atac.v2'), BamDeclaration(), 'source_profile'),
    (FragmentsDeclaration(source_profile='10x-atac-fragments.v1'), FragmentsDeclaration(), 'source_profile'),
    (FastqDeclaration(barcode_policy='raw_sequence_whitelist'), FastqDeclaration(), 'barcode_policy'),
])
def test_explicit_unknown_retracts_history_but_nullable_omission_does_not(initial, addition, field):
    assert merge(initial, addition, pending=True) == initial
    assert getattr(merge(initial, addition, pending=True, unknown_fields=(field,)), field) is None
    with pytest.raises(ValueError):
        merge(initial, addition, unknown_fields=(field,))


@pytest.mark.parametrize('initial,addition', [
    (AnnotationDeclaration(source='source.0'), AnnotationDeclaration(source='source.1')),
    (BamDeclaration(namespace='one'), BamDeclaration(namespace='two')),
    (FragmentsDeclaration(index_source='source.1'), FragmentsDeclaration(index_source='source.2')),
])
def test_pending_updates_cannot_replace_source_identity_or_operation(initial, addition):
    with pytest.raises(IntentError) as error:
        merge(initial, addition, pending=True)
    assert error.value.reason == 'invalid_prerequisite'
    assert error.value.operand == 'declaration'


@pytest.mark.parametrize('field', ['source', 'operation', 'namespace', 'resource', 'genome_resource',
                                    'checkpoint_source', 'roles', 'invented'])
def test_unknown_cannot_retract_immutable_handles_or_invent_fields(field):
    with pytest.raises(ValueError):
        RoleAnswer('@roles', (), annotation=AnnotationDeclaration(), unknown_fields=(field,))


def test_unknown_is_explicit_bounded_typed_intent_and_old_decisions_remain_readable():
    value = dict(kind='answer_roles', pending='@roles', roles=[], arguments=[],
                 annotation=asdict(AnnotationDeclaration()))
    assert parse_decision(json.dumps(dict(turn_schema_version=1, decision=value))).unknown_fields == ()
    value['unknown_fields'] = ['measurement']
    decision = parse_decision(json.dumps(dict(turn_schema_version=1, decision=value)))
    assert decision.unknown_fields == ('measurement',)
    for bad in ('measurement', ['measurement', 'measurement'], ['operation']):
        with pytest.raises((ValueError, IntentError)):
            parse_decision(json.dumps(dict(turn_schema_version=1, decision=value | dict(unknown_fields=bad))))
    with pytest.raises(ValueError):
        RoleAnswer('@roles', (), annotation=AnnotationDeclaration(measurement='fragment_counts'),
                   unknown_fields=('measurement',))


@pytest.mark.parametrize('field', ['fastq', 'bam', 'fragments', 'annotation'])
def test_unknown_schema_only_offers_the_pending_declarations_metadata(field):
    from agent.application.raw_handoff import empty
    public = dict(bases={}, relations=['current'], dialogue=dict(
        outputs=[], tools=['annotate_scATAC_cell_types'], attachment_candidates=True,
        selected_sources=[dict(source='source.0')],
        pending_prerequisite=dict(field=field)))
    public['dialogue'][field + '_resources'] = []
    schema = decision_schema()
    assert '"uniqueItems"' not in json.dumps(schema)
    variants = schema['properties']['decision']['anyOf']
    answer, = [v for v in variants if v['properties']['kind']['enum'] == ['answer_roles'] and field in v['properties'] and (field != 'annotation' or not any(k in v['properties'] for k in ('fastq','bam','fragments')))]
    choices = answer['properties']['unknown_fields']['items']['enum']
    assert set(choices) == set(scientific_metadata_fields(empty(field)))
    assert not {'source', 'operation', 'resource'}.intersection(choices)


@pytest.mark.parametrize('direct', [False, True])
def test_resource_advice_retains_exact_configuration_continuation(app, monkeypatch, direct):
    from agent.application import ResearchAgentApplication
    from agent.application.input_sets import ScientificInputSet
    from agent.application import dialogue_execution
    from agent.application.turns import TurnOutcome
    from test_scientific_guidance import Model, guard, decision as advice

    # A simulated configured parameter supplement exercises ordinary resource
    # continuation. It does not qualify a dataset or execute PCA.
    configured = ScientificInputSet('method', 'Configured PCA settings', {'n_components': 2})
    inputs = dict(input_path='/explicit/unchanged-source.h5ad')
    objective = 'Explore this supplied matrix using the selected configured method settings.'
    request = dict(kind='request_resources', target='mock_embed_cells', arguments=[])
    app = guard(app, monkeypatch)
    first = app.sessions.respond('session', 'first', objective, interpreter=Model(request),
        submission=dict(execution_inputs=inputs), execution_inputs=inputs, input_sets=(configured,))
    assert first.status == 'clarification'
    model = Model(advice(), tools=('mock_embed_cells',), direct=direct)
    answer = app.sessions.respond('session', 'advice', 'What do these settings establish and what remains unchecked?',
        interpreter=model, input_sets=(configured,))
    assert answer.status == 'answered'
    assert model.calls[-1]['context']['pending_prerequisite']['request']['field'] == 'resources'
    seen = []
    from agent.application import turns
    def stop_before_planning(sessions, interaction, admitted, *, record, **kwargs):
        seen.append(admitted)
        turns._update(sessions, interaction.turn_id, preparation=record, admitted=admitted, status='failed')
        return admitted, None, TurnOutcome('execute', 'failed', text='Software fixture stops before planning or science.')
    monkeypatch.setattr(turns, '_prepare_research', stop_before_planning)
    reopened = ResearchAgentApplication(app.workspace_root, registry=app.registry)
    reply = dict(kind='answer_resources', pending='@resources', choice='resource.method', arguments=[])
    reopened.sessions.respond('session', 'reply', 'Use the configured PCA settings.',
        interpreter=Model(reply), input_sets=(configured,))
    assert len(seen) == 1
    assert seen[0]['inputs'] == inputs | dict(n_components=2)
    assert 'continuation' not in seen[0]
    state = reopened.sessions.load('session')
    assert not state.revisions and not state.turns and state.generation == 0
    assert state.interactions[1].prerequisite is None
    assert state.interactions[1].snapshot['preparation']['binding_turn_id'] == 'first'
    assert state.interactions[-1].preparation['task_origin'] == 'first'
