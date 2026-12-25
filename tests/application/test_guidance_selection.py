"""Explicit selection uses stable references and ordinary execution admission."""
import json

import pytest

from agent.application import ResearchAgentApplication
from agent.application.turn_decisions import parse_decision, ExecuteCandidate
from agent.schemas import AgentPlan, PlanStep
from agent.orchestration.active_context import current_context
from test_dialogue_evidence import app, accepted, forbid_work
from test_scientific_guidance import ask, Model as Guidance, decision
from test_scientific_dialogue import Model as Dialogue, question


def no_planning(app, monkeypatch):
    from agent.orchestration.executor import PlanExecutor
    from agent.orchestration.llm_planner import LLMPlanner

    def forbidden(*args, **kwargs):
        raise AssertionError('Rejected guidance selection entered planning or preflight.')
    monkeypatch.setattr(LLMPlanner, '_plan_detailed', forbidden)
    monkeypatch.setattr(PlanExecutor, 'preflight', forbidden)
    return forbid_work(app, monkeypatch)


def assert_binding_rejection(app, result, before, run_files):
    assert result.status == 'failed', result
    assert result.error.code == 'INTERACTIVE_INTENT_BINDING_INVALID'
    assert result.clarification is None
    state = app.sessions.load('session')
    assert state.revisions == before.revisions and state.turns == before.turns
    assert state.active_revision_id == before.active_revision_id and state.generation == before.generation
    assert state.interactions[:-1] == before.interactions
    assert state.interactions[-1].admitted is None
    assert set(app.run_store.root.glob('*.json')) == run_files


class Selection(Dialogue):
    def __init__(self, candidate, evidence, **kwargs):
        super().__init__(dict(kind='execute_candidate',candidate=candidate,evidence=evidence), **kwargs)


def offer(app, targets=(), tools=('inspect_scATAC',)):
    result = ask(app, model=Guidance(decision(*targets), tools=tools))
    assert result.status == 'answered', result
    return result.guidance.candidates[0].reference['candidate_id']


def planner_app(app, tmp_path, failure=None):
    import anndata as ad
    from scipy import sparse
    from agent.orchestration.planner import PlannerError
    path = tmp_path / 'input.h5ad'
    ad.AnnData(sparse.csr_matrix([[1,0],[0,2]])).write_h5ad(path)
    calls = []
    class Planner:
        name = 'typed-guidance-fixture'
        def plan(self, request, registry):
            # Public complete-plan execution remains a separate supported API.
            calls.append((request, current_context()))
            return AgentPlan('inspect-plan', request.request_id, 'Explicit inspection.',
                (PlanStep('inspect','inspect_scATAC',dict(path=str(path))),))
        def acquire_candidate(self, request, registry, **kwargs):
            from agent.orchestration.llm_planner import LLMPlanner
            calls.append((request, current_context()))
            if failure == 'planner': raise PlannerError('PLANNER_OUTPUT_INVALID', 'Explicit test rejection')
            if failure == 'preflight': path.unlink(missing_ok=True)
            class Model:
                model_id = 'typed-guidance-fixture'
                def complete(self, *, prompt, response_schema):
                    return json.dumps(dict(schema_version=4,decision=dict(kind='plan',
                        products=[dict(step_id='inspect',product='n_cells',name='cells',use=[])],steps=[
                        dict(step_id='inspect',tool='inspect_scATAC',control_dependencies=[],sources=[
                            dict(target='dataset',source=dict(kind='input',input='input_path'))])])) )
            return LLMPlanner(Model()).acquire_candidate(request, registry, **kwargs)
    return ResearchAgentApplication(app.workspace_root, planner=Planner()), path, calls


@pytest.mark.parametrize('utterance,evidence', [
    ('Option 1 sounds right. Do that.','Do that.'),
    ('Run the inspection option.','Run the inspection option.'),
    ('Run option 1, but use X as the comparison.','Run option 1'),
])
def test_selection_restarts_hands_off_and_replays(app, tmp_path, utterance, evidence):
    accepted(app,'inspect_scATAC')
    cid = offer(app)
    original = app.sessions.load('session').interactions[0]
    app, path, calls = planner_app(app,tmp_path)
    model = Selection(cid,evidence)
    result = ask(app,'execute',utterance,model,execution_inputs={'input_path':str(path)})
    assert result.status == 'activated', result
    assert len(calls) == 1 and calls[0][1].items == ()
    intent = json.loads(calls[0][0].prompt)
    assert intent['objective'] == 'What should I analyze next?'
    assert intent['selected_capability'] == 'inspect_scATAC'
    assert intent['current_user_request'] == utterance
    state = app.sessions.load('session')
    assert state.interactions[0] == original
    assert state.interactions[-1].admitted['selected_candidate']['candidate_id'] == cid
    assert model.calls[0]['dialogue']['execution_candidates'][0]['candidate'] == cid
    assert 'guidance_schema_version' not in json.dumps(model.calls)
    replay = ask(app,'execute',utterance,model,execution_inputs={'input_path':str(path)})
    assert replay.status == 'activated' and len(calls) == 1


@pytest.mark.parametrize('utterance,evidence', [
    ('That sounds interesting.','That sounds interesting.'),
    ('Do not run option 1.','Do not run option 1.'),
    ('If ready, run option 1.','run option 1.'),
    ('Why would option 1 help?','Run option 1.'),
])
def test_interest_questions_and_invented_command_do_not_execute(app,monkeypatch,utterance,evidence):
    accepted(app,'inspect_scATAC'); cid=offer(app)
    before=app.sessions.load('session'); runs=set(app.run_store.root.glob('*.json'))
    app=no_planning(app,monkeypatch)
    model=Selection(cid,evidence)
    result=ask(app,'select',utterance,model)
    assert_binding_rejection(app,result,before,runs)
    assert sum('turn_schema_version' in c for c in model.calls)==1


@pytest.mark.parametrize('bad', ['unknown','stale','weak','evidence','catalog'])
def test_invalid_selection_fails_before_planner(app,monkeypatch,bad):
    _, path, _ = accepted(app,'inspect_scATAC')
    cid=offer(app,targets=('r0',) if bad in ('weak','evidence') else ())
    if bad=='unknown': cid='candidate-from-another-session'
    if bad=='stale': accepted(app,'inspect_scATAC',name='newer')
    if bad=='evidence': path.write_text('{}')
    if bad=='catalog':
        from dataclasses import replace
        from agent.orchestration import ToolRegistry

        previous = app.registry
        tool = previous.get('inspect_scATAC')
        changed = replace(tool, planning=replace(tool.planning, description='Updated inspection capability.'))
        registry = ToolRegistry(tuple(changed if name == 'inspect_scATAC' else previous.get(name)
                                      for name in previous.names()))
        assert registry.catalog_digest != previous.catalog_digest
        app = ResearchAgentApplication(app.workspace_root, registry=registry)
    before=app.sessions.load('session'); runs=set(app.run_store.root.glob('*.json'))
    app=no_planning(app,monkeypatch)
    model=Selection(cid,'Run option 1.')
    result=ask(app,'select','Run option 1.',model)
    if bad in ('weak','evidence','catalog'):
        assert_binding_rejection(app,result,before,runs)
    else:
        assert result.status=='clarification',result
        state=app.sessions.load('session')
        assert state.turns==before.turns and state.results==before.revisions
        assert set(app.run_store.root.glob('*.json'))==runs
    assert sum('turn_schema_version' in c for c in model.calls)==1


@pytest.mark.parametrize('failure',['planner','preflight'])
def test_normal_execution_rejection(app,tmp_path,failure):
    accepted(app,'inspect_scATAC'); cid=offer(app)
    before=app.sessions.load('session')
    app,path,calls=planner_app(app,tmp_path,failure)
    result=ask(app,'select','Run option 1.',Selection(cid,'Run option 1.'),execution_inputs={'input_path':str(path)})
    assert result.status=='failed',result
    assert len(calls)==1
    state=app.sessions.load('session')
    assert state.active_revision_id==before.active_revision_id and state.generation==before.generation


def test_reference_survives_intervening_discussion(app,tmp_path):
    accepted(app,'inspect_scATAC'); cid=offer(app)
    result=ask(app,'discussion','What does this result show?',Dialogue(question('r0')))
    assert result.status=='answered',result
    app,path,calls=planner_app(app,tmp_path)
    result=ask(app,'select','Run the inspection option.',Selection(cid,'Run the inspection option.'),execution_inputs={'input_path':str(path)})
    assert result.status=='activated',result
    assert len(calls)==1


def test_strict_minimal_branch():
    payload=dict(turn_schema_version=1,decision=dict(kind='execute_candidate',candidate='id',evidence='Run it.'))
    assert isinstance(parse_decision(json.dumps(payload)),ExecuteCandidate)
    for key,value in [('operation','plan'),('base','current'),('target','inspect_scATAC')]:
        with pytest.raises(Exception): parse_decision(json.dumps(payload | {'decision':payload['decision'] | {key:value}}))


def test_original_ordinals_survive_single_option_rationale(app,tmp_path):
    accepted(app,'inspect_scATAC')
    cid=offer(app,tools=('inspect_scATAC','annotate_scATAC_cell_types'))
    refs=app.sessions.load('session').interactions[0].guidance_candidates
    assert refs[0]['capability']=='annotate_scATAC_cell_types'  # canonical ordering, not model order
    cid=refs[1]['candidate_id']
    rationale=ask(app,'why','Why would the second option help?',Guidance(decision(candidate='second option')))
    assert rationale.status=='answered',rationale
    app,path,calls=planner_app(app,tmp_path)
    model=Selection(cid,'Run option 2.')
    result=ask(app,'select','Run option 2.',model,execution_inputs={'input_path':str(path)})
    assert result.status=='activated',result
    options=model.calls[0]['dialogue']['execution_candidates']
    assert [(x['option'],x['candidate']) for x in options]==[(n+1,r['candidate_id']) for n,r in enumerate(refs)]


def test_wrong_session_candidate_is_not_offered(app,tmp_path,monkeypatch):
    accepted(app,'inspect_scATAC'); cid=offer(app)
    from agent.application import OutputSelection
    from agent.schemas import AgentRequest
    app,path,_=planner_app(app,tmp_path)
    app.sessions.create('foreign')
    state=app.sessions.run('foreign','initial',AgentRequest('foreign-request','Inspect supplied input.',{'path':str(path)}),
        (OutputSelection('inspection','inspect','n_cells'),),expected_generation=0)
    assert state.turn('initial').status=='activated'
    offered=app.sessions.respond('foreign','guide','What should I analyze next?',interpreter=Guidance(decision()))
    assert offered.status=='answered'
    assert cid!=offered.guidance.candidates[0].reference['candidate_id']
    result=forbid_work(app,monkeypatch).sessions.respond('foreign','select','Run option 1.',interpreter=Selection(cid,'Run option 1.'))
    assert result.status=='clarification'


def test_explicit_stale_predecessor_cannot_rebase(app,monkeypatch):
    accepted(app,'inspect_scATAC'); cid=offer(app)
    accepted(app,'inspect_scATAC',name='newer')
    model=Selection(cid,'Run option 1.')
    result=ask(forbid_work(app,monkeypatch),'select','Run option 1.',model,predecessor_turn_id='guide')
    assert result.status=='clarification'
    assert result.clarification.reason=='ambiguous_revision'
    assert model.calls[0]['dialogue']['execution_candidates'][0]['current'] is False


def test_missing_subject_fails_closed(app,monkeypatch):
    from agent.application import guidance_selection
    from test_scientific_dialogue import annotation
    annotation(app)
    offered=ask(app,utterance='What could help understand cluster 3?',model=Guidance(decision('r0',subject='3')))
    cid=offered.guidance.candidates[0].reference['candidate_id']
    monkeypatch.setattr(guidance_selection.dialogue,'_subjects',lambda view: ({},True))
    result=ask(forbid_work(app,monkeypatch),'select','Run option 1.',Selection(cid,'Run option 1.'))
    assert result.status=='clarification' and result.clarification.reason=='ambiguous_subject'


@pytest.mark.parametrize('utterance',['Do the other one.','Run that analysis.',
    'Run option 1 for a different subject instead.'])
def test_semantic_ambiguity_and_conflicting_refinement_clarify(app,monkeypatch,utterance):
    accepted(app,'inspect_scATAC'); offer(app,tools=('inspect_scATAC','annotate_scATAC_cell_types'))
    model=Dialogue(dict(kind='clarify',reason='ambiguous_subject'))
    result=ask(forbid_work(app,monkeypatch),'select',utterance,model)
    assert result.status=='clarification'
    assert sum('turn_schema_version' in c for c in model.calls)==1


def test_ordinary_execution_cannot_bypass_selection_after_discussion(app,monkeypatch):
    accepted(app,'inspect_scATAC'); offer(app)
    assert ask(app,'discussion','What does this show?',Dialogue(question('r0'))).status=='answered'
    before=app.sessions.load('session'); runs=set(app.run_store.root.glob('*.json'))
    app=no_planning(app,monkeypatch)
    result=ask(app,'select','Run option 1.',Dialogue(dict(kind='execute_plan',target='inspect_scATAC')))
    assert_binding_rejection(app,result,before,runs)


def test_durable_selection_rejects_identity_tampering(app,tmp_path):
    from agent.application.session_state import AnalysisSession
    accepted(app,'inspect_scATAC'); cid=offer(app)
    app,path,_=planner_app(app,tmp_path)
    assert ask(app,'select','Run option 1.',Selection(cid,'Run option 1.'),execution_inputs={'input_path':str(path)}).status=='activated'
    state=app.sessions.load('session')
    payload=state.to_dict()
    payload['interactions'][-1]['admitted']['selected_candidate']['capability']='annotate_scATAC_cell_types'
    with pytest.raises(ValueError): AnalysisSession.from_dict(payload)


def test_capability_removed_after_guidance(app,monkeypatch):
    from agent.application.dialogue_execution import scientific_capabilities
    from agent.orchestration import ToolRegistry

    # A catalog-only recommendation has no retired scientific producer to read.
    # This tests revocation of executable selection, not removed-tool history.
    cid=offer(app)
    app=no_planning(app,monkeypatch)
    registry=ToolRegistry(tuple(app.registry.get(name) for name in app.registry.names()
                                if name!='inspect_scATAC'))
    app=ResearchAgentApplication(app.workspace_root,registry=registry)
    assert 'inspect_scATAC' not in registry.names()
    choices = scientific_capabilities(registry)
    assert set(choices) <= set(registry.names())
    assert 'inspect_scATAC' not in choices
    before=app.sessions.load('session'); runs=set(app.run_store.root.glob('*.json'))
    model=Selection(cid,'Run option 1.')
    result=ask(app,'select','Run option 1.',model)
    assert_binding_rejection(app,result,before,runs)
    assert sum('turn_schema_version' in c for c in model.calls)==1


def test_state_change_after_planning_prevents_submission(app,tmp_path,monkeypatch):
    accepted(app,'inspect_scATAC'); cid=offer(app)
    app,path,calls=planner_app(app,tmp_path)
    from agent.application import dialogue_execution
    execute = dialogue_execution.execute
    def race(*args, **kwargs):
        accepted(app,'inspect_scATAC',name='competing')
        return execute(*args, **kwargs)
    monkeypatch.setattr(dialogue_execution, 'execute', race)
    from agent.orchestration.executor import PlanExecutor
    def forbidden(*args,**kwargs): raise AssertionError('Stale candidate entered execution')
    monkeypatch.setattr(PlanExecutor,'execute',forbidden)
    result=ask(app,'select','Run option 1.',Selection(cid,'Run option 1.'),execution_inputs={'input_path':str(path)})
    assert result.status=='failed',result
    assert len(calls)==1
    assert not any(t.turn_id=='select' for t in app.sessions.load('session').turns)


def test_competing_discussion_heads_cannot_choose_by_completion_order(app,monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    accepted(app,'inspect_scATAC'); cid=offer(app)
    started,release=Event(),Event()
    with ThreadPoolExecutor() as pool:
        first=pool.submit(ask,app,'a','Explain this result.',Dialogue(question('r0'),started=started,release=release))
        assert started.wait(10)
        try:
            assert ask(app,'b','Explain this result.',Dialogue(question('r0'))).status=='answered'
        finally:
            release.set()
        assert first.result().status=='answered'
    model=Selection(cid,'Run that analysis.')
    result=ask(forbid_work(app,monkeypatch),'select','Run that analysis.',model)
    assert result.status=='clarification'
    assert model.calls[0]['dialogue']['execution_candidates']==[]
    assert model.calls[0]['dialogue']['ambiguous_predecessor'] is True


def test_candidate_sidecar_offers_only_qualified_ports_of_its_captured_group(monkeypatch):
    from types import SimpleNamespace as Row
    from agent.application import guidance_selection
    from agent.application.session_state import OutputLocator

    summary = OutputLocator('counts', 'run', 'annotate', 'population_summary', 'a' * 64)
    dataset = OutputLocator('cells', 'run', 'annotate', 'annotated_h5ad_path', 'a' * 64)
    peer = OutputLocator('other cells', 'run', 'cluster', 'matrix_path', 'b' * 64)
    revision = Row(revision_id='rev', outputs=[summary, dataset, peer])
    def captured(locator):
        return dict(revision_id='rev', output_name=locator.name, accepted_step_sha256=locator.accepted_step_sha256,
                    tool=locator.step_id)
    target = dict(captured(summary), subject=None)
    origin = Row(turn_id='offer', snapshot={'dialogue': {'outputs': list(map(captured, revision.outputs))}})
    state = Row(interactions=[origin], results=[revision])
    selected = dict(origin_turn_id='offer', targets=[target])
    from agent.application import turn_context
    monkeypatch.setattr(guidance_selection, '_check', lambda *a:None)
    monkeypatch.setattr(turn_context, 'offered_groups', lambda *a: [
        dict(handle='counts', members=[captured(summary), captured(dataset)]),
        dict(handle='other', members=[captured(peer)])])
    seen = []
    monkeypatch.setattr(guidance_selection, 'validate_binding', lambda binding, **kw: seen.append(binding))
    def context(state, interaction, inputs, handles, references):
        assert handles == ['counts']
        return Row(items=[Row(handle='counts.dataset', binding=dataset)]), None
    sessions = Row(_application=Row(run_store=None, registry=None), _planning_context=context)
    _, subjects = guidance_selection.execution_context(sessions, state, origin,
        dict(selected_candidate=selected, catalog_sha256='catalog'))
    assert [row['context_handle'] for row in subjects] == ['counts.dataset']
    assert seen == [dataset]
