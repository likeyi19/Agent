"""M17.1 scripted guidance through the normal durable interaction interface."""
from dataclasses import replace
import json
import subprocess
import sys

import pytest

from agent.application import ResearchAgentApplication, SessionConflictError
from agent.application import scientific_guidance as guidance
from agent.application import scientific_dialogue as dialogue
from agent.application.turn_decisions import parse_decision, decision_schema
from agent.schemas.orchestration import _serialize
from agent.orchestration.executor import PlanExecutor
from test_dialogue_evidence import app, accepted, forbid_work
from test_scientific_dialogue import choose_result, annotation, Model as ScientificModel, question
from test_guidance_representation import expand_context


def decision(*outputs, subject=None, candidate=None):
    return dict(kind='answer_guidance', targets=[dict(output=o, subject=subject) for o in outputs], candidate=candidate)


class Model:
    def __init__(self, choice=None, tools=('inspect_scATAC',), attack=None, callback=None,
                 direct=False, paragraphs=3):
        self.choice = decision('r0') if choice is None else choice
        self.tools, self.attack, self.callback, self.calls = tools, attack, callback, []
        self.requests = []
        self.direct, self.paragraphs = direct, paragraphs

    def complete(self, *, prompt, response_schema):
        p = json.loads(prompt)
        if 'clarification' in p:
            return json.dumps(dict(text=p['request']))
        self.requests.append((prompt, response_schema))
        if 'guidance_schema_version' in p:
            p['context'] = expand_context(p['context'])
        self.calls.append(p)
        if 'turn_schema_version' in p:
            return json.dumps(dict(turn_schema_version=1, decision=choose_result(self.choice,p)))
        if p.get('focus') == 'outcome':
            return json.dumps(dict(support='insufficient_evidence',paragraphs=[dict(
                text='Please identify the intended result.',kind='limitation',citations=[],comparisons=[])]))
        assert p['guidance_schema_version'] == 2
        if self.callback: self.callback()
        claims = p['context']['evidence']['claims']
        # One exact scientific fact per supplied result; no manufactured prose facts.
        ids = []
        for target in p['context']['evidence']['targets']:
            rows = [c for c in claims if c['target'] == target['handle']]
            if rows: ids.append(rows[0]['claim_id'])
        explanation = dict(support='supported' if ids else 'insufficient_evidence', paragraphs=[
            dict(text='This could help characterize the stated objective.', kind='conditional', citations=ids, comparisons=[]),
            dict(text='Assuming the intended experimental design is appropriate.', kind='conditional', citations=[], comparisons=[]),
            dict(text='This is conditional advice and requires further input.', kind='conditional', citations=[], comparisons=[])])
        explanation['paragraphs'] = [dict(explanation['paragraphs'][index % 3]) for index in range(self.paragraphs)]
        result = (dict(advice=explanation, candidates=[]) if self.direct else
                  dict(advice=None, candidates=[dict(capability=t, explanation=explanation) for t in self.tools]))
        if self.attack: self.attack(result)
        return json.dumps(result)


def ask(app, turn='guide', utterance='What should I analyze next?', model=None, **kwargs):
    return app.sessions.respond('session', turn, utterance, interpreter=model or Model(), **kwargs)


def guard(app, monkeypatch):
    app = forbid_work(app, monkeypatch)
    def forbidden(*a, **k): raise AssertionError('Guidance entered planning/preflight')
    monkeypatch.setattr(PlanExecutor, 'preflight', forbidden)
    from agent.orchestration.llm_planner import LLMPlanner
    monkeypatch.setattr(LLMPlanner, 'plan', forbidden)
    return app


@pytest.mark.parametrize('failure', [None, 'uncited_finding', 'changed_metadata'])
def test_installed_model_conditions_reach_generation_without_science(app, monkeypatch, tmp_path, failure):
    from agent.application.local_resources import LocalResourceAdmission
    resources = LocalResourceAdmission(tmp_path / 'resources', scientific_resource_root=tmp_path / 'library')
    # Contract fixture only: no weights, native execution or real qualification.
    entries = [dict(id='model', label='Test model', version='1', kind='sequence_predictor', resource=dict(family='DeepPBMC',
        conditions=['B_cell', 'CD4_T_cell'], measurements={'accessibility': 'fixture'},
        checkpoint='/private/model'))]
    monkeypatch.setattr(resources.library, 'entries', lambda: entries)
    app = guard(app, monkeypatch)

    class Conditions(Model):
        def complete(self, *, prompt, response_schema):
            p = json.loads(prompt)
            if 'guidance_schema_version' in p:
                self.metadata = p['context']['shared_resources']
                assert self.metadata[0]['conditions'] == ['B_cell', 'CD4_T_cell']
                assert '/private/model' not in prompt
                assert not p['context']['evidence']['claims']
                if failure == 'changed_metadata':
                    entries[0]['resource']['conditions'] = ['Changed']
                return json.dumps(dict(advice=dict(support='insufficient_evidence', paragraphs=[dict(
                    text='The installed DeepPBMC model conditions include B_cell, not MemoryBcells. '
                         'These labels do not establish biological or model equivalence.',
                    kind='finding' if failure == 'uncited_finding' else 'limitation', citations=[], comparisons=[])]), candidates=[]))
            return super().complete(prompt=prompt, response_schema=response_schema)

    model = Conditions(choice=decision(), direct=True)
    outcome = ask(app, model=model, utterance='Is MemoryBcells an exact DeepPBMC condition?',
                  reference_resources=resources)
    assert outcome.status == ('answered' if failure is None else 'unavailable'), outcome.text
    state = app.sessions.load('session')
    assert not state.revisions and not state.turns


def test_general_guidance_exact_references_and_no_science(app, monkeypatch):
    rid, path, _ = accepted(app, 'inspect_scATAC')
    original = path.read_bytes()
    app = guard(app, monkeypatch)
    model = Model(tools=('evaluate_cell_clustering', 'inspect_scATAC'))
    outcome = ask(app, model=model)
    assert outcome.status == 'answered', outcome.text
    assert len(model.requests) == 2 and 'guidance_schema_version' in model.calls[-1]
    assert len(outcome.guidance.candidates) == 2
    assert outcome.text == ''  # Explanations are delivered once in structured cards.
    assert outcome.guidance.limitations == ()
    c = outcome.guidance.candidates[0]
    assert c.reference['capability'] == 'evaluate_cell_clustering'
    assert c.reference['targets'][0]['revision_id'] == rid
    assert c.explanation.claims[0].source['output_locator']['run_id'] == 'initial:run'
    assert c.readiness['capability_registered'] is True
    assert c.readiness['readiness'] == 'not_fully_checked'
    assert c.readiness['request_scope'] == 'no_execution_inputs_bound'
    assert 'analysis' in c.readiness['required_ports_without_supplied_request_source']
    assert 'comparison' not in model.calls[-1]['context']['evidence']
    assert path.read_bytes() == original
    state = app.sessions.load('session')
    assert state.active_revision_id == rid and state.generation == 1
    payload = json.dumps(_serialize(state.interactions[-1].admitted))
    assert 'conditional advice' not in payload and 'rationale' not in payload and 'readiness' not in payload
    assert 'claims' not in payload and 'catalog_sha256' in payload


def test_mixed_guidance_persists_advice_and_the_exact_candidate(app, monkeypatch):
    from agent.application.interactive import _present
    from agent.application.interactive_schemas import PresentedResponse

    accepted(app, 'inspect_scATAC')
    app = guard(app, monkeypatch)
    advice = dict(support='supported', paragraphs=[dict(text='Start with the measurement context.',
        kind='conditional', citations=[], comparisons=[])])
    model = Model(attack=lambda answer: answer.update(advice=advice))
    response = ask(app, model=model)
    state = app.sessions.load('session')
    saved = _present(response, state, turn_id='guide').to_dict()
    app.sessions.store_presentation('session', 'guide', saved)
    assert len(model.calls) == 2
    assert saved['text'] == advice['paragraphs'][0]['text']
    assert PresentedResponse.from_dict(saved).to_dict() == saved
    follow_model = Model(decision(candidate='option 1'), attack=lambda answer: answer.update(advice=advice))
    follow = ask(app, 'why', 'Why would option 1 help?', follow_model, predecessor_turn_id='guide')
    assert follow.status == 'answered'
    assert follow.guidance.candidates[0].reference == response.guidance.candidates[0].reference
    assert follow_model.calls[0]['dialogue']['discussion_history'][-1]['assistant'] == saved['text']
    assert follow_model.calls[-1]['conversation'][-1]['assistant'] == saved['text']
    assert len(app.sessions.load('session').turns) == 1


@pytest.mark.parametrize('utterance', [
    'Inspect useful analysis options for cluster 3.',
    'Compute a recommendation for cluster 3 using the accepted evidence.',
])
def test_command_like_guidance_keeps_exact_evidence_and_subject(app, monkeypatch, utterance):
    rid = annotation(app)
    app = guard(app, monkeypatch)
    model = Model(decision('r0', subject='3'))
    result = ask(app, utterance=utterance, model=model)
    assert result.kind == 'answer' and result.status == 'answered'
    candidate, = result.guidance.candidates
    assert candidate.reference['targets'][0]['revision_id'] == rid
    assert candidate.reference['targets'][0]['subject'] == '3'
    assert candidate.explanation.claims[0].subject == '3'
    assert model.calls[-1]['context']['evidence']['targets'][0]['subject'] == '3'
    state = app.sessions.load('session')
    assert state.active_revision_id == rid and state.generation == 1
    assert state.interactions[-1].admitted['intent'] == 'guidance'
    assert len(model.calls) == 2


def test_objective_subject_and_followup_restart_stable_candidate(app, monkeypatch):
    annotation(app)
    app = guard(app, monkeypatch)
    first = ask(app, utterance='Why does cluster 3 differ? What could I analyze?',
        model=Model(decision('r0', subject='3'), tools=('inspect_scATAC','evaluate_cell_clustering')))
    assert first.status == 'answered', first.text
    ref = first.guidance.candidates[0].reference
    model = Model(decision(candidate='first option'), tools=('evaluate_cell_clustering',))
    restarted = ResearchAgentApplication(app.workspace_root, registry=app.registry)
    follow = ask(restarted, 'why', 'Why would the first option help?', model)
    assert follow.status == 'answered', follow.text
    assert follow.guidance.candidates[0].reference == ref
    assert model.calls[-1]['objective'] == 'Why does cluster 3 differ? What could I analyze?'
    assert model.calls[-1]['context']['evidence']['targets'][0]['subject'] == '3'
    assert 'conditional advice' not in json.dumps(model.calls[-1]['context']['evidence'])
    # Also load durable reference metadata in an independent process.
    code = 'from agent.application import ResearchAgentApplication; import sys; s=ResearchAgentApplication(sys.argv[1]).sessions.load("session"); print(s.interactions[-1].guidance_candidates[0]["candidate_id"])'
    result = subprocess.run([sys.executable,'-B','-c',code,str(app.workspace_root)],capture_output=True,text=True,check=True)
    assert result.stdout.strip() == ref['candidate_id']


def test_heterogeneous_context_is_not_comparison(app, monkeypatch):
    old, _, _ = accepted(app, 'inspect_scATAC')
    new, _, _ = accepted(app, 'annotate_scATAC_cell_types', name='matrix')
    model = Model(decision('r0','r1'))
    result = ask(guard(app, monkeypatch), utterance='What analyses could help, using current and parent version evidence?', model=model)
    assert result.status == 'answered', result.text
    claims = result.guidance.candidates[0].explanation.claims
    assert {c.source['revision_id'] for c in claims} == {old,new}
    evidence = model.calls[-1]['context']['evidence']
    assert len(evidence['targets']) == 2 and 'comparison' not in evidence
    assert result.guidance.candidates[0].reference['targets']  # Exact historical targets remain captured.
    assert any('correspondence' in x for x in model.calls[-1]['context']['limitations'])


@pytest.mark.parametrize('choice,text,status', [
    (decision('r99'), 'What next?', 'failed'),
    (decision('r99'), 'Inspect possible next analyses.', 'failed'),
    (decision('r0',subject='99'), 'What about cluster 99 next?', 'failed'),
    (decision('r0','r0'), 'What next?', 'clarification'),
    (decision(candidate='first option'), 'What next?', 'clarification'),
])
def test_invalid_references_fail_closed(app, monkeypatch, choice, text, status):
    annotation(app)
    model = Model(choice)
    result = ask(guard(app, monkeypatch), utterance=text, model=model)
    assert result.status == status
    assert sum('turn_schema_version' in c for c in model.calls) == 1


def test_offered_subject_choice_is_semantic_not_a_second_language_parser(app, monkeypatch):
    annotation(app)
    model = Model(decision('r0', subject='3'))
    result = ask(guard(app, monkeypatch), utterance='What could characterize these cells?', model=model)
    assert result.status == 'answered'
    assert result.guidance.candidates[0].reference['targets'][0]['subject'] == '3'


@pytest.mark.parametrize('attack', [
    lambda r:r['candidates'][0].update(capability='discover_motifs'),
    lambda r:r['candidates'][0].update(readiness='runnable_now'),
    lambda r:r['candidates'][0].update(historical_binding_supported=True),
    lambda r:r['candidates'][0].update(compatible=True),
    lambda r:r['candidates'][0]['explanation']['paragraphs'][0]['citations'].append('invented'),
    lambda r:r['candidates'][0]['explanation']['paragraphs'][0]['comparisons'].append('preflight_passed'),
    lambda r:r['candidates'][0]['explanation']['paragraphs'][0].update(value=999),
    lambda r:r['candidates'].append(r['candidates'][0]),
])
def test_invalid_generation_has_no_candidates_or_science(app, monkeypatch, attack):
    accepted(app, 'inspect_scATAC')
    result = ask(guard(app, monkeypatch), model=Model(attack=attack))
    assert result.status == 'unavailable' and result.guidance is None
    i = app.sessions.load('session').interactions[-1]
    assert i.status == 'failed' and i.guidance_candidates is None


def test_empty_evidence_is_unknown_not_impossible(app, monkeypatch):
    accepted(app, 'inspect_scATAC')
    model = Model(decision(), tools=('run_replicate_differential_accessibility',))
    result = ask(guard(app, monkeypatch), model=model)
    assert result.status == 'answered', result.text
    candidate = result.guidance.candidates[0]
    assert not candidate.explanation.claims
    assert candidate.explanation.support == 'insufficient_evidence'
    assert 'group_value' in candidate.readiness['required_ports_without_supplied_request_source']
    assert result.text == '' and candidate.readiness['request_scope'] == 'no_execution_inputs_bound'
    assert 'captured_output_count' not in model.calls[-1]['context']


def test_catalog_is_shared_projection_and_no_recommendation_rule(app, monkeypatch):
    accepted(app, 'inspect_scATAC')
    app = guard(app, monkeypatch)
    a = ask(app, model=Model(tools=('inspect_scATAC',)))
    b = ask(app, 'other', model=Model(tools=('evaluate_cell_clustering',)))
    assert a.status == b.status == 'answered'
    assert a.guidance.candidates[0].reference['capability'] != b.guidance.candidates[0].reference['capability']
    catalog = guidance.capability_details(app.registry, {'run_replicate_differential_accessibility':None})
    assert set(catalog['tools']) == {'run_replicate_differential_accessibility'}
    assert 'numerator_condition' in catalog['tools']['run_replicate_differential_accessibility']['parameters']


def test_retry_preserves_candidate_identity_not_model_order(app, monkeypatch):
    accepted(app, 'inspect_scATAC')
    app = guard(app, monkeypatch)
    a = ask(app, model=Model(tools=('inspect_scATAC','evaluate_cell_clustering')))
    b = ask(app, model=Model(tools=('evaluate_cell_clustering','inspect_scATAC')))
    assert a.status == b.status == 'answered'
    assert [c.reference for c in a.guidance.candidates] == [c.reference for c in b.guidance.candidates]
    c = ask(app, model=Model(tools=('evaluate_cell_clustering',)))
    assert c.status == 'unavailable'
    assert len(app.sessions.load('session').interactions[-1].guidance_candidates) == 2


def test_evidence_mutation_during_answer_rejected(app, monkeypatch):
    _, path, _ = accepted(app,'inspect_scATAC')
    result = ask(guard(app,monkeypatch),model=Model(callback=lambda:path.write_text('{}')))
    assert result.status == 'unavailable'


def test_offered_historical_evidence_needs_no_literal_internal_reference(app, monkeypatch):
    original, _, _ = accepted(app,'inspect_scATAC')
    accepted(app,'inspect_scATAC',name='second')
    result = ask(guard(app,monkeypatch),model=Model(decision('r0')))
    assert result.status == 'answered'
    assert result.guidance.candidates[0].reference['targets'][0]['revision_id'] == original


def test_navigation_does_not_rebase_candidate(app, monkeypatch):
    original,_,_=accepted(app,'inspect_scATAC')
    app=guard(app,monkeypatch)
    a=ask(app)
    assert a.status=='answered'
    # Metadata-only accepted fixture creates a separate revision; no owner work.
    accepted(app,'inspect_scATAC',name='second')
    m=Model(decision(candidate='first option'))
    result=ask(app,'stale','Why would the first option help?',m,predecessor_turn_id='guide')
    assert result.status=='clarification' and sum('turn_schema_version' in c for c in m.calls)==1
    assert app.sessions.load('session').active_revision_id!=original


@pytest.mark.parametrize('text,choice',[
    ('Run option 1.',dict(kind='execute_plan',base='current',operation='plan',target='inspect_scATAC',delta=None)),
    ('Option 1 sounds right. Do that.',decision(candidate='option 1')),
])
def test_candidate_execution_is_not_implemented(app,monkeypatch,text,choice):
    accepted(app,'inspect_scATAC')
    app=guard(app,monkeypatch)
    assert ask(app).status=='answered'
    result=ask(app,'run',text,Model(choice))
    assert result.status=='failed' and result.error.code=='INTERACTIVE_INTENT_BINDING_INVALID'


def test_guidance_to_scientific_followup_uses_same_focus(app,monkeypatch):
    annotation(app)
    app=guard(app,monkeypatch)
    assert ask(app,utterance='What could I analyze for cluster 3?',model=Model(decision('r0',subject='3'))).status=='answered'
    result=ask(app,'facts','What does that result show?',ScientificModel(question('@focus'),['label']))
    assert result.status=='answered' and result.scientific.claims[0].subject=='3'


def test_bounds_and_corrupt_reference_validation(app,monkeypatch):
    accepted(app,'inspect_scATAC')
    app=guard(app,monkeypatch)
    assert ask(app).status=='answered'
    s=app.sessions.load('session')
    i=s.interactions[-1]
    a=_serialize(i.guidance_candidates)
    a[0]['capability']='fake'
    with pytest.raises(ValueError):
        replace(s,interactions=(replace(i,guidance_candidates=a),))
    targets = [f'r{i}' for i in range(12)]
    question = parse_decision(json.dumps(dict(turn_schema_version=1,decision=decision(*targets))))
    assert [t.output for t in question.guidance.targets] == targets


def test_navigation_during_generation_marks_captured_result_historical(app,monkeypatch):
    old,_,_=accepted(app,'inspect_scATAC')
    new,_,_=accepted(app,'inspect_scATAC',name='second')
    app=guard(app,monkeypatch)
    def navigate():
        app.sessions.switch('session','nav',old,expected_generation=2)
    result=ask(app,model=Model(callback=navigate))
    assert result.status=='answered',result.text
    assert result.guidance.candidates[0].reference['base_revision_id'] == new
    assert result.guidance.candidates[0].reference['base_revision_id']==new
    assert app.sessions.load('session').active_revision_id==old


@pytest.mark.parametrize('utterance', ['What should I analyze next?', 'Inspect possible next analyses.'])
def test_missing_and_changed_evidence_fail_before_generation(app,monkeypatch,utterance):
    _,path,_=accepted(app,'inspect_scATAC')
    app=guard(app,monkeypatch)
    path.unlink()
    model=Model()
    result=ask(app,utterance=utterance,model=model)
    assert result.status=='unavailable' and len(model.calls)==1


def test_multiple_candidates_require_exact_followup_reference(app,monkeypatch):
    accepted(app,'inspect_scATAC')
    app=guard(app,monkeypatch)
    assert ask(app,model=Model(tools=('inspect_scATAC','evaluate_cell_clustering'))).status=='answered'
    result=ask(app,'ambiguous','Why would that help?',Model(decision(candidate='@candidate')))
    assert result.status=='clarification'


def test_concurrent_completion_cannot_replace_candidate_identity(app,monkeypatch):
    accepted(app,'inspect_scATAC')
    app=guard(app,monkeypatch)
    other=[]
    def competing():
        other.append(ask(app,model=Model(tools=('evaluate_cell_clustering',))))
    result=ask(app,model=Model(tools=('inspect_scATAC',),callback=competing))
    assert other[0].status=='answered'
    assert result.status=='unavailable'
    refs=app.sessions.load('session').interactions[-1].guidance_candidates
    assert [r['capability'] for r in refs]==['evaluate_cell_clustering']


def test_guidance_schema_remains_strict_and_source_scoped(app,monkeypatch):
    accepted(app,'inspect_scATAC')
    app=guard(app,monkeypatch)
    class ValidatingModel(Model):
        def complete(self,*,prompt,response_schema):
            response=super().complete(prompt=prompt,response_schema=response_schema)
            def closed(schema):
                if isinstance(schema, dict):
                    if schema.get('type') == 'object':
                        assert schema['additionalProperties'] is False
                        assert set(schema['required']) == set(schema['properties'])
                    for value in schema.values(): closed(value)
                elif isinstance(schema,list):
                    for value in schema: closed(value)
            closed(response_schema)
            if 'guidance_schema_version' in json.loads(prompt):
                candidate=response_schema['properties']['candidates']['items']['properties']
                assert set(candidate)=={'capability','explanation'}
                assert 'inspect_scATAC' in candidate['capability']['enum']
                assert candidate['explanation']['properties']['paragraphs']['minItems']==1
                assert 'maxItems' not in candidate['explanation']['properties']['paragraphs']
            return response
    assert ask(app,model=ValidatingModel()).status=='answered'
    state=app.sessions.load('session')
    captured=_serialize(state.interactions[-1].snapshot)
    from agent.application.turn_context import result_groups
    public=dialogue.public(captured,state,app.registry,sessions=app.sessions,
                           groups=result_groups(captured,state),files={})
    assert 'guidance_predecessor' in public
    # Registry descriptions and precise input requirements, not a runnable flag.
    c=guidance.capability_details(app.registry, {'run_replicate_differential_accessibility':None})['tools']['run_replicate_differential_accessibility']
    assert c['parameters']['design_type']['required'] and c['parameters']['design_type']['choices']


def test_plain_m16_interaction_serialization_has_no_guidance_field(app):
    accepted(app,'inspect_scATAC')
    assert ask(app,model=ScientificModel(question())).status=='answered'
    record=app.sessions.load('session').to_dict()['interactions'][0]
    assert 'guidance_candidates' not in record


def test_candidate_references_and_readiness_are_immutable(app):
    accepted(app,'inspect_scATAC')
    result=ask(app)
    candidate=result.guidance.candidates[0]
    with pytest.raises(TypeError): candidate.reference['capability']='fake'
    with pytest.raises(TypeError): candidate.readiness['readiness']='runnable_now'
    value=result.guidance.to_dict()
    value['candidates'][0]['reference']['targets'].clear()
    assert candidate.reference['targets']


def test_unknown_scientific_subject_is_not_inferred_across_outputs(app,monkeypatch):
    accepted(app,'inspect_scATAC')
    app=guard(app,monkeypatch)
    outcome=ask(app,utterance='What could I analyze for cluster 4?',model=Model(decision('r0',subject='4')))
    assert outcome.status=='failed' and outcome.error.code=='INTERACTIVE_INTENT_BINDING_INVALID'


def test_changed_registry_semantics_invalidate_existing_candidate(app,monkeypatch):
    accepted(app,'inspect_scATAC')
    assert ask(app).status=='answered'
    from agent.orchestration import ToolRegistry
    registry=ToolRegistry(tuple(replace(app.registry.get(n),planning=replace(app.registry.get(n).planning,
        description='Changed registered semantics.')) if n=='inspect_scATAC' else app.registry.get(n) for n in app.registry.names()))
    changed=ResearchAgentApplication(app.workspace_root,registry=registry)
    result=ask(guard(changed,monkeypatch),'follow','Why would the first option help?',Model(decision(candidate='first option')))
    assert result.status=='unavailable' and result.error.code=='INTERACTIVE_REFERENCE_INVALID'


def test_corrupt_followup_cannot_change_selected_context(app):
    annotation(app)
    assert ask(app,utterance='What could I analyze for cluster 3?',model=Model(decision('r0',subject='3'))).status=='answered'
    assert ask(app,'why','Why would the first option help?',Model(decision(candidate='first option'))).status=='answered'
    state=app.sessions.load('session')
    follow=state.interactions[-1]
    admitted=_serialize(follow.admitted)
    admitted['targets'][0]['subject']='7'
    admitted['target']['subject']='7'
    with pytest.raises(ValueError):
        replace(state,interactions=state.interactions[:-1]+(replace(follow,admitted=admitted),))


def test_single_target_does_not_satisfy_other_candidate_prerequisites(app):
    accepted(app,'inspect_scATAC')
    result=ask(app,model=Model(tools=('run_replicate_differential_accessibility',)))
    assert result.status=='answered'
    readiness=result.guidance.candidates[0].readiness
    assert readiness['accepted_evidence_handles']==('t0',)
    assert readiness['readiness']=='not_fully_checked'
    assert 'numerator_condition' in readiness['required_scientific_parameters']
    assert 'pseudobulk' in readiness['required_ports_without_supplied_request_source']
    assert not any(k in readiness for k in ('runnable_now','historical_binding_supported','compatible'))


def test_multiple_guidance_sources_do_not_become_implicit_single_subject(app):
    accepted(app,'inspect_scATAC')
    accepted(app,'annotate_scATAC_cell_types',name='second')
    assert ask(app,utterance='What next, given current and parent version evidence?',model=Model(decision('r0','r1'))).status=='answered'
    result=ask(app,'ambiguous','Why?',ScientificModel(question('@focus')))
    assert result.status=='clarification'


def test_partial_guidance_binds_only_readable_targets_and_preserves_followup(app, monkeypatch):
    good, _, _ = accepted(app, 'inspect_scATAC')
    _, invalid, _ = accepted(app, 'inspect_scATAC', name='other')
    invalid.write_text('{}')
    app = guard(app, monkeypatch)
    model = Model(decision('r0', 'r1'))
    result = ask(app, model=model)
    assert result.status == 'answered'
    ref = result.guidance.candidates[0].reference
    assert [t['revision_id'] for t in ref['targets']] == [good]
    assert len(model.calls[-1]['context']['evidence']['unavailable_results']) == 1
    follow = ask(app, 'why', 'Why this option?', Model(decision(candidate='@candidate')))
    assert follow.guidance.candidates[0].reference == ref
    assert len(app.sessions.load('session').turns) == 2
