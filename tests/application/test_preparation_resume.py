"""Explicit resume uses fresh Session authority and submits only ready operations."""
from pathlib import Path
import json
import pytest

from agent.application import ResearchAgentApplication, OutputSelection
from agent.application.local_resources import LocalResourceAdmission
from agent.schemas import AgentPlan, PlanStep, AgentRequest
from test_structured_interaction import setup


@pytest.mark.parametrize('advance,change_source', [(False,False),(True,False),(True,True)])
def test_explicit_resume_reissues_question_without_replanning_or_reservation(tmp_path, advance, change_source, direct=False):
    app, executor, model, inputs = setup(tmp_path, context='new', missing=(dict(
        tool='run_scanpy', native_function='pp.scale', argument='kwargs', member='max_value'),))
    owner=LocalResourceAdmission(app._application._workspace,approved_source_roots=(tmp_path,))
    source=owner.register('counts',inputs['input_path'],input_type='h5ad',session_id='session',label='Counts',attribution='Fixture')
    binding=owner.compose_group([source.resource_id],attachment_candidates=True)
    first=app.submit_turn('session','task','缩放此数据',expected_generation=0,
        **(dict(execution_inputs=inputs) if direct else dict(registered_input=binding)))
    assert first.status=='clarification', first.to_dict()
    before=app._application.sessions.load('session')
    task=before.interactions[-1].preparation['task_id']
    candidate=before.tasks[task]['operations']
    if advance:
        class Inspection:
            def plan(self, request, registry):
                return AgentPlan(request.request_id+':plan',request.request_id,'inspection-fixture',
                    (PlanStep('inspect','inspect_scATAC',dict(path=inputs['input_path'])),))
        other=ResearchAgentApplication(app._application.workspace_root,planner=Inspection())
        state=other.sessions.run('session','unrelated',AgentRequest('unrelated','Inspect the fixture.',{}),
            (OutputSelection('source','inspect','input_path'),),expected_generation=0)
        assert state.generation==1 and state.active_revision_id is not None
    if not advance:
        other=app.submit_turn('session','another-task','Scale another dataset.',expected_generation=0)
        assert other.status=='clarification',other.to_dict()
        waiting=app._application.sessions.load('session').interactions[-1]
        assert waiting.preparation['task_id'] != task and waiting.preparation['task_id'] is not None
        assert any(r['port']=='dataset' and r['argument']=='input_path' for r in waiting.preparation['requirements'])
    state=app._application.sessions.load('session')
    accepted=state.results,state.turns,state.generation
    runs={p:p.read_bytes() for p in (Path(app._application.workspace_root)/'run_state').glob('*.json')}
    if change_source:
        Path(inputs['input_path']).write_bytes(b'changed source bytes')
    model.interpret=False
    calls=len(model.calls)
    result=app.submit_turn('session','resume','',expected_generation=state.generation,resume_task_id=task)
    saved=app._application.sessions.load('session')
    assert 'preparation' not in saved.interactions[-1].snapshot
    assert 'prerequisite' not in saved.interactions[-1].snapshot
    assert saved.interactions[-1].preparation['task_id']==task
    operations = saved.tasks[task]['operations']
    assert [o['sources'] for o in operations] == [o['sources'] for o in candidate]
    assert len(model.calls)==calls and not executor.plans
    assert (saved.results,saved.turns,saved.generation)==accepted
    assert all(p.read_bytes()==b for p,b in runs.items())
    assert saved.interactions[:len(before.interactions)]==before.interactions
    if change_source:
        assert result.status=='failed' and result.error.code=='PREPARATION_SOURCE_CHANGED',result.to_dict()
        assert operations[0]['failure'] == result.error.code
    else:
        assert result.status=='clarification', result.to_dict()
        assert result.clarification_choices[0]['handle']!=first.clarification_choices[0]['handle']
        assert any(c.get('member') == 'max_value' for c in result.clarification_choices)
        assert saved.interactions[-1].preparation['requirements'] and operations == candidate
        rejected=app.submit_turn('session','stale','',expected_generation=state.generation,
            clarification_choice=dict(question_turn_id='task',handle=first.clarification_choices[0]['handle']),
            parameter_overrides=[dict(tool='run_scanpy',native_function='pp.scale',argument='kwargs',
                step_id='scale',value={'max_value':5})])
        assert rejected.status=='failed' and rejected.error.code=='PREPARATION_QUESTION_STALE'
        assert app._application.sessions.load('session').turns==saved.turns and not executor.plans
    assert ResearchAgentApplication(app._application.workspace_root).sessions.load('session')==app._application.sessions.load('session')
    assert app.submit_turn('session','resume','',expected_generation=state.generation,resume_task_id=task)==result
    assert len(model.calls)==calls and not executor.plans


@pytest.mark.parametrize('change_source', [False, True])
def test_direct_source_task_pin_revalidates_exact_bytes(tmp_path, change_source):
    test_explicit_resume_reissues_question_without_replanning_or_reservation(
        tmp_path, advance=True, change_source=change_source, direct=True)


@pytest.mark.parametrize('change_context', [False, True])
def test_interrupted_answer_can_resume_once_without_reacquiring_candidate(tmp_path, monkeypatch, change_context):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from agent.application import dialogue_execution
    from agent.application.interactive import InteractiveBoundaryError
    from test_structured_interaction import answer

    app, executor, model, inputs = setup(tmp_path, missing=(dict(
        tool='run_scanpy', native_function='pp.scale', argument='kwargs', member='max_value'),))
    first = app.submit_turn('session', 'task', 'Scale the dataset.', expected_generation=0, execution_inputs=inputs)
    calls = list(model.calls)
    entered, release = Event(), Event()
    execute = dialogue_execution.execute

    def interrupt(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        raise RuntimeError('Interrupted before reservation')

    monkeypatch.setattr(dialogue_execution, 'execute', interrupt)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(answer, app, first, 'answer', 'kwargs', {'max_value': 5})
        try:
            assert entered.wait(10)
            losing = answer(app, first, 'concurrent', 'kwargs', {'max_value': 6})
            assert losing.error.code == 'PREPARATION_QUESTION_STALE'
        finally:
            release.set()
        failed = pending.result(timeout=10)
    assert failed.error.code == 'PREPARATION_INTERRUPTED' and failed.preparation_recheck
    assert model.calls == calls and not executor.plans
    assert answer(app, first, 'answer', 'kwargs', {'max_value': 5}) == failed
    with pytest.raises(InteractiveBoundaryError) as conflict:
        answer(app, first, 'answer', 'kwargs', {'max_value': 7})
    assert conflict.value.error.code == 'INTERACTIVE_TURN_CONFLICT'

    before = app._application.sessions.load('session')
    assert not before.turns and before.interactions[1].preparation['answers'][0]['value'] == 5
    monkeypatch.setattr(dialogue_execution, 'execute', execute)
    if change_context:
        class Inspection:
            def plan(self, request, registry):
                return AgentPlan('inspection-plan', request.request_id, 'fixture', (
                    PlanStep('inspect', 'inspect_scATAC', dict(path=inputs['input_path'])),))

        sessions = ResearchAgentApplication(app._application.workspace_root, planner=Inspection()).sessions
        state = sessions.run('session', 'inspection', AgentRequest('inspect', 'Inspect the input.', {}),
            (OutputSelection('source', 'inspect', 'input_path'),), expected_generation=0)
        assert not app.turn('session', 'answer').preparation_recheck
        stale = app.submit_turn('session', 'resume', '', expected_generation=state.generation,
                                resume_task_id=first.preparation_task_id)
        assert stale.error.code == 'PREPARATION_CONTEXT_CHANGED' and not stale.preparation_recheck
        assert model.calls == calls and not executor.plans
        assert sessions.load('session').turns == state.turns
        return

    def resume(turn_id):
        return app.submit_turn('session', turn_id, '', expected_generation=0, resume_task_id=first.preparation_task_id)
    done = resume('resume')
    assert resume('resume') == done
    assert done.error.code == 'TEST_SCIENCE_WITHHELD', done.to_dict()
    assert resume('another-resume').error.code == 'PREPARATION_RESUME_UNAVAILABLE'
    assert len(executor.plans) == 1
    assert executor.plans[0].steps[0].arguments['kwargs']['max_value'] == 5
    assert model.calls == calls
    after = app._application.sessions.load('session')
    assert after.interactions[:len(before.interactions)] == before.interactions
    assert after.interactions[3].preparation['task_id'] == before.interactions[0].preparation['task_id']
    assert len(after.turns) == 1


@pytest.mark.parametrize('changed', ['selected', 'unused'])
def test_candidate_less_resume_checks_declared_file_but_not_unused_offers(tmp_path, monkeypatch, changed):
    from test_direct_task import Script, service, operation, file_input, product, datasets
    model = Script()
    from agent.tools.analysis.cell_concatenation import TOOL
    model.target = TOOL
    app = service(tmp_path, model)
    app.create_session('session')
    records = {key: app.resources.register(key, path, input_type='h5ad', session_id='session',
               label=key, attribution='fixture') for key, path in
               zip(('selected', 'second', 'unused'), datasets(tmp_path, ['ab', 'bc', 'ac']))}
    ids = [r.resource_id for r in records.values()]
    model.select = lambda d: dict(input_files=model.files[:2])
    model.proposal = lambda: dict(kind='plan', steps=[operation('merge', TOOL,
        *(file_input(h, 'datasets') for h in model.files[:2]))], products=[product('merge')])
    first = app.submit_turn('session', 'task', 'Combine the first two matrices.', expected_generation=0,
        registered_input=app.resources.compose_group(ids, attachment_candidates=True), attachment_ids=ids)
    assert first.status == 'clarification', first.to_dict()
    before = app._application.sessions.load('session')
    calls = len(model.calls)
    original_bytes=Path(records[changed].source_path).read_bytes()
    Path(records[changed].source_path).write_bytes(b'changed bytes')
    resumed=app.submit_turn('session','resume','',expected_generation=0,resume_task_id=first.preparation_task_id)
    if changed=='selected':
        assert resumed.status=='failed' and resumed.error.code=='PREPARATION_SOURCE_CHANGED',resumed.to_dict()
        Path(records[changed].source_path).write_bytes(original_bytes)
        restored=app.submit_turn('session','restored','',expected_generation=0,resume_task_id=first.preparation_task_id)
        assert restored.status=='clarification',restored.to_dict()
    else:
        assert resumed.status=='clarification',resumed.to_dict()
    state=app._application.sessions.load('session')
    assert state.interactions[:len(before.interactions)]==before.interactions
    assert not state.turns and not state.revisions and len(model.calls) == calls
    assert ResearchAgentApplication(app._application.workspace_root).sessions.load('session')==state
