"""Independent reconstruction of Guidance's prompt-only representation.

Accepted metadata fixtures exercise application contracts, not scientific or
biological qualification. The decoder deliberately uses no production renderer
or catalog expansion helper.
"""
from copy import deepcopy
import json

import pytest

from agent.application import scientific_guidance as guidance
from agent.application.session_state import canonical
from agent.schemas.orchestration import _serialize
from test_dialogue_evidence import app, accepted


def expand_context(rendered):
    """Expand the documented model envelope independently, on JSON-native data."""
    context = deepcopy(rendered)
    readiness = context['readiness']
    if 'global_advisory_facts' not in readiness:
        return context
    context['readiness'] = {tool: dict(readiness['global_advisory_facts'], **row)
                            for tool, row in readiness['by_capability'].items()}
    return context


def test_model_boundary_retains_authoritative_catalog_context_and_public_readiness(app, monkeypatch):
    from test_scientific_guidance import Model, ask, guard

    accepted(app, 'inspect_scATAC')
    app = guard(app, monkeypatch)
    model = Model(tools=('map_query_data', 'inspect_scATAC'))
    result = ask(app, model=model)
    assert result.status == 'answered', result.text
    interaction = app.sessions.load('session').interactions[-1]
    public, _ = guidance.context(app.sessions, 'session', interaction)
    payload = json.loads(model.requests[-1][0])
    compact = payload['context']
    assert compact == guidance._model_context(public)
    assert compact['evidence'] == _serialize(public['evidence'])
    assert len(canonical(compact)) < len(canonical(_serialize(public)))
    assert interaction.admitted['catalog_sha256'] == app.registry.catalog_digest
    catalog = compact['catalog']
    assert catalog['tools'] == public['catalog']['tools']
    assert not catalog['details'] and not compact['readiness']['by_capability']
    for candidate in result.guidance.candidates:
        name = candidate.reference['capability']
        assert _serialize(candidate.readiness) == public['readiness'][name]
        assert candidate.reference['targets'] == interaction.admitted['targets']
    global_facts = compact['readiness']['global_advisory_facts']
    assert global_facts['request_scope'] == 'no_execution_inputs_bound'
    assert global_facts['accepted_evidence_handles'] == ['t0']


@pytest.mark.parametrize('rows', [
    {},
    {'first': {'readiness': 'not_fully_checked', 'new_fact': {'why': None}}},
    {'first': {'common': True, 'status': 'unknown', 'new_fact': [None, 'literal']},
     'second': {'common': True, 'status': 'qualified', 'new_fact': [None, 'literal'],
                'extra_fact': {'missing_is_distinct': False}},
     'third': {'status': 'unknown', 'new_fact': [None, 'literal']}},
    {'first': {'scalar': True, 'nested': {'value': [True, 1, 1.0]}},
     'second': {'scalar': 1, 'nested': {'value': [1, 1.0, True]}},
     'third': {'scalar': 1.0, 'nested': {'value': [1.0, True, 1]}}},
])
def test_future_readiness_facts_missing_fields_and_differences_are_lossless(rows):
    original = deepcopy(rows)
    compact = guidance._model_readiness(rows, set(rows))
    assert expand_context(dict(readiness=compact))['readiness'] == original
    assert rows == original
    assert set(compact['global_advisory_facts']) <= {
        'capability_registered', 'readiness', 'request_scope', 'accepted_evidence_handles'}


def test_only_genuinely_global_identical_facts_are_factored():
    rows = {
        'first': dict(capability_registered=True, readiness='not_fully_checked',
                      request_scope='no_execution_inputs_bound', accepted_evidence_handles=['t0'],
                      explicit_request_source_choices=[], future_fact='identical', scalar=True),
        'second': dict(capability_registered=1, readiness='not_fully_checked',
                       request_scope='no_execution_inputs_bound', accepted_evidence_handles=['t1'],
                       explicit_request_source_choices=[], future_fact='identical', scalar=1),
    }
    public = dict(evidence={}, catalog={'tools': {}}, readiness=rows)
    rendered = dict(public, readiness=guidance._model_readiness(rows, set(rows)))
    assert rendered['readiness']['global_advisory_facts'] == dict(
        readiness='not_fully_checked', request_scope='no_execution_inputs_bound')
    assert canonical(expand_context(rendered)) == canonical(public)
    for name, row in rendered['readiness']['by_capability'].items():
        assert row['accepted_evidence_handles'] == rows[name]['accepted_evidence_handles']
        assert row['future_fact'] == 'identical'
        assert row['explicit_request_source_choices'] == []
        assert 'scalar' in row and 'capability_registered' in row


def test_fixed_followup_restricts_offers_without_filtering_catalog(app, monkeypatch):
    from test_scientific_guidance import Model, ask, decision, guard
    from test_scientific_dialogue import annotation

    annotation(app)
    app = guard(app, monkeypatch)
    first = ask(app, utterance='What could I analyze for cluster 3?',
                model=Model(decision('r0', subject='3'), tools=('inspect_scATAC', 'map_query_data')))
    original = first.guidance.candidates[0]
    name = original.reference['capability']
    model = Model(decision(candidate='first option'), tools=(name,))
    follow = ask(app, 'follow', 'Why would the first option help?', model)
    assert follow.status == 'answered', follow.text
    candidate, = follow.guidance.candidates
    assert candidate.reference == original.reference
    assert candidate.readiness == original.readiness
    prompt, schema = model.requests[-1]
    payload = json.loads(prompt)
    assert payload['offered_capabilities'] == [name]
    assert schema['properties']['candidates']['items']['properties']['capability']['enum'] == [name]
    assert set(expand_context(payload['context'])['catalog']['tools']) == set(app.registry.planning_names)
    assert payload['objective'] == 'What could I analyze for cluster 3?'
    assert payload['context']['evidence']['targets'][0]['subject'] == '3'


def test_general_question_needs_no_method_contract(app):
    from test_scientific_guidance import Model, ask, decision
    model = Model(decision(), direct=True)
    outcome = ask(app, utterance='从方法原理上讲，FAISS 的平方 L2 距离与余弦相似度有什么区别？', model=model)
    assert outcome.status == 'answered'
    assert len(model.requests) == 2 and 'guidance_schema_version' in model.calls[-1]
    advice = model.requests[-1][1]['properties']['advice']['anyOf'][0]['properties']
    assert advice['support']['enum'] == ['supported', 'insufficient_evidence']
    assert advice['paragraphs']['items']['properties']['kind']['enum'] == ['limitation', 'conditional']
    state = app.sessions.load('session')
    public, claims = guidance.context(app.sessions, 'session', state.interactions[-1])
    assert not claims and not state.interactions[-1].admitted['targets']
    compact = guidance._model_context(public)
    assert not compact['catalog']['details']
    assert set(compact['catalog']['tools']) == set(app.registry.planning_names)


def test_specific_readiness_retains_exact_contract_without_binding_inputs(app):
    from test_scientific_guidance import Model, ask, decision
    model = Model(dict(decision(), capability_details=['map_query_data']), direct=True)
    out = ask(app, utterance='Which inputs does query mapping require?', model=model)
    assert out.status=='answered'
    public, _ = guidance.context(app.sessions,'session',app.sessions.load('session').interactions[-1])
    rendered = json.loads(model.requests[-1][0])['context']
    assert rendered['catalog']['details'] == {'map_query_data':_serialize(public['catalog']['details']['map_query_data'])}
    assert expand_context(rendered)['readiness']['map_query_data'] == public['readiness']['map_query_data']
    assert len(rendered['catalog']['tools']) == len(public['catalog']['tools'])
    assert app.sessions.load('session').turns == ()
