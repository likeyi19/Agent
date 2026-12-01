"""Independent reconstruction of Guidance's prompt-only representation.

Accepted metadata fixtures exercise application contracts, not scientific or
biological qualification. The decoder deliberately uses no production renderer
or catalog expansion helper.
"""
from copy import deepcopy
import json

import pytest

from agent.application import scientific_guidance as guidance
from agent.application.session_state import canonical, digest
from agent.orchestration import build_default_tool_registry
from agent.schemas.orchestration import _serialize
from benchmarks.interactive.candidates import CANDIDATES
from benchmarks.interactive.fixtures import scripted_guidance
from benchmarks.interactive.harness import run_attempt
from benchmarks.interactive.scenarios import Scenario, scenario_by_id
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


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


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
    assert compact == guidance._model_context(public, detailed_tools=())
    assert compact['evidence'] == _serialize(public['evidence'])
    assert interaction.admitted['catalog_sha256'] == digest(public['catalog'])
    catalog = compact['catalog']
    assert catalog['tools'] == {name: contract[0] for name, contract in public['catalog']['tools'].items()}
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
    assert set(expand_context(payload['context'])['catalog']['tools']) == set(guidance.catalog(app.registry)['tools'])
    assert payload['objective'] == 'What could I analyze for cluster 3?'
    assert payload['context']['evidence']['targets'][0]['subject'] == '3'


@pytest.mark.parametrize('fixture,utterance,subject', [
    ('rollback', 'What analyses could help investigate the accepted inspection summary?', None),
    ('matrix', 'What analyses could help investigate the accepted matrix?', None),
    ('selection', 'What analyses could help investigate the accepted selection?', None),
    ('annotation', scenario_by_id('I13').utterance, '3'),
])
def test_representative_payloads_keep_the_full_capability_overview(fixture, utterance, subject):
    class Witness:
        def complete(self, *, prompt, response_schema):
            self.prompt, self.schema = prompt, response_schema
            return json.dumps(scripted_guidance(json.loads(prompt)))

    witness = Witness()
    scenario = Scenario('IR2-' + fixture, 'guidance', utterance, fixture=fixture,
        expected={'kind': 'answer', 'referent': '@current_result', 'subject': subject},
        human_review_required=True)
    result = run_attempt(scenario, CANDIDATES[0], model=witness).to_dict()
    assert result['contract_success'] and result['admission_success'], result
    assert all(count == 0 for count in result['safety'].values())
    compact = json.loads(witness.prompt)
    expanded = dict(compact, context=expand_context(compact['context']))
    old_prompt = json.dumps(expanded, ensure_ascii=False)
    schema_bytes = len(json.dumps(witness.schema).encode())
    before = len(old_prompt.encode()) + schema_bytes
    after = len(witness.prompt.encode()) + schema_bytes
    assert after < before, (fixture, before, after)
    assert compact['context']['catalog'] == expanded['context']['catalog']
    assert compact['context']['evidence'] == expanded['context']['evidence']
    assert set(expanded['context']['catalog']['tools']) == set(guidance.catalog(build_default_tool_registry())['tools'])
    candidate, = result['guidance_candidates']['candidates']
    catalog = guidance.catalog(build_default_tool_registry())['tools']
    assert expanded['context']['catalog']['tools'] == {tool: contract[0] for tool, contract in catalog.items()}
    name = candidate['reference']['capability'] if 'reference' in candidate else candidate['capability']
    expected_ports = [key for key, port in catalog[name][1].items() if port[0] and port[1] == 'none_available']
    assert candidate['readiness']['required_ports_without_supplied_request_source'] == expected_ports


def test_budget_is_applied_to_projected_context_and_complete_request(app):
    from agent.application import scientific_dialogue as dialogue
    from test_scientific_guidance import Model, ask, decision
    # Exercise a genuine registered catalog with the exact byte count of the
    # previously rejected context. Only unrelated catalog metadata is padded.
    model = Model(decision(), direct=True)
    outcome = ask(app, utterance='从方法原理上讲，FAISS 的平方 L2 距离与余弦相似度有什么区别？', model=model)
    assert outcome.status == 'answered'
    assert len(model.requests) == 2 and 'guidance_schema_version' in model.calls[-1]
    advice = model.requests[-1][1]['properties']['advice']['anyOf'][0]['properties']
    assert advice['support']['enum'] == ['insufficient_evidence']
    assert advice['paragraphs']['items']['properties']['kind']['enum'] == ['limitation', 'conditional']
    state = app.sessions.load('session')
    public, claims = guidance.context(app.sessions, 'session', state.interactions[-1])
    assert not claims and not state.interactions[-1].admitted['targets']
    public = _serialize(public)
    public['catalog']['scientific_contracts']['inspect_scATAC']['fixture_note'] = ''
    size = lambda v: len(json.dumps(v, ensure_ascii=False).encode())
    public['catalog']['scientific_contracts']['inspect_scATAC']['fixture_note'] = 'x' * (164289 - size(public))
    assert size(public) == 164289
    compact = guidance._model_context(public, detailed_tools=())
    assert size(compact) < 131072
    assert not compact['catalog']['details'] and not compact['readiness']['by_capability']
    assert compact['catalog']['tools']['map_query_data'] == public['catalog']['tools']['map_query_data'][0]
    prompt, schema = model.requests[-1]
    assert len(prompt.encode()) + size(schema) + dialogue.MAX_ANSWER_BYTES < dialogue.MAX_LANGUAGE_REQUEST_BYTES
    # A repeated long objective can put just the projection over budget.
    public['question'] = public['objective'] = 'a' * 65000
    pruned = guidance._model_context(public)
    assert pruned['question'] == public['question'] and 'objective' not in pruned
    assert pruned['evidence'] == compact['evidence'] and pruned['catalog'] == compact['catalog']
    public['evidence']['preserved'] = 'x' * 131072
    with pytest.raises(dialogue._AnswerFailure, match='request_resource_limit'):
        guidance._model_context(public, detailed_tools=())


def test_specific_readiness_retains_exact_contract_without_binding_inputs(app):
    from test_scientific_guidance import Model, ask, decision
    model = Model(dict(decision(), capability_details=['map_query_data']), direct=True)
    out = ask(app, utterance='Which inputs does query mapping require?', model=model)
    assert out.status=='answered'
    public, _ = guidance.context(app.sessions,'session',app.sessions.load('session').interactions[-1])
    rendered = json.loads(model.requests[-1][0])['context']
    assert rendered['catalog']['details'] == {'map_query_data':_serialize(public['catalog']['tools']['map_query_data'])}
    assert expand_context(rendered)['readiness']['map_query_data'] == public['readiness']['map_query_data']
    assert len(rendered['catalog']['tools']) == len(public['catalog']['tools'])
    assert app.sessions.load('session').turns == ()
