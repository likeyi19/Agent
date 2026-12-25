"""R2 production preparation boundaries; scripted provider, withheld science."""
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("marker_options_fixture")

from agent.application import InteractiveAgentApplication, ResearchAgentApplication
from agent.providers import PlanningModelFactoryRegistry
from test_structured_interaction import setup, PROFILE


def reopen(app, executor, model):
    return InteractiveAgentApplication(app._application.workspace_root, registry=app._application.registry,
        executor=executor, model_profiles=(PROFILE,), default_profile_id=PROFILE.profile_id,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _:model}))


def submit_member(app, question, name, member, value):
    choice = next(c for c in question.clarification_choices if c.get('member') == member)
    return app.submit_turn('session', name, '', expected_generation=app._application.sessions.load('session').generation,
        clarification_choice=dict(question_turn_id=question.turn_id, handle=choice['handle']),
        parameter_overrides=[dict(tool='run_scanpy', native_function='pp.scale', argument='kwargs',
            step_id='scale', value={member:value})])


@pytest.mark.parametrize('textual', [False, True])
def test_independent_members_keep_remaining_question_after_restart(tmp_path, textual):
    app, executor, model, inputs = setup(tmp_path, missing=tuple(dict(tool='run_scanpy',
        native_function='pp.scale', argument='kwargs', member=m) for m in ('zero_center','max_value')))
    first = app.submit_turn('session','task','Scale these counts.',expected_generation=0,execution_inputs=inputs)
    before = app._application.sessions.load('session')
    assert first.status == 'clarification' and len(first.clarification_choices) == 2
    app = reopen(app, executor, model)
    if textual:
        complete = model.complete
        def answer(**kwargs):
            if 'turn_schema_version' in json.loads(kwargs['prompt']):
                model.calls.append(json.loads(kwargs['prompt']))
                return json.dumps(dict(turn_schema_version=1, decision=dict(kind='set_arguments',
                    task_id=before.active_task_id, step_id='scale', arguments=[dict(tool='run_scanpy',native_function='pp.scale',
                        argument='kwargs',members=[dict(name='max_value',kind='number',literal='4',evidence='max_value=4')])])) )
            return complete(**kwargs)
        model.complete = answer
        second = app.submit_turn('session','partial','Use max_value=4.',expected_generation=0)
    else:
        second = submit_member(app,first,'partial','max_value',4)
    assert second.status == 'clarification', second.to_dict()
    assert [c['member'] for c in second.clarification_choices] == ['zero_center']
    assert not executor.plans and not app._application.sessions.load('session').turns
    final = submit_member(app,second,'complete','zero_center',False)
    assert final.error.code == 'TEST_SCIENCE_WITHHELD', final.to_dict()
    assert len(executor.plans) == 1
    assert dict(executor.plans[0].steps[0].arguments['kwargs']) == {'max_value':4,'zero_center':False}
    state = app._application.sessions.load('session')
    assert state.interactions[0] == before.interactions[0]
    assert len({i.preparation['task_id'] for i in state.interactions}) == 1
    assert all('candidate' not in i.preparation for i in state.interactions)
    assert sum('semantic_prompt_version' in c for c in model.calls) == 1
    assert sum('turn_schema_version' in c for c in model.calls) == (2 if textual else 1)
    assert ResearchAgentApplication(app._application.workspace_root).sessions.load('session') == state


@pytest.mark.parametrize('when', ['before_answer','after_preflight'])
@pytest.mark.parametrize('change_kind', ['counts','feature_axis'])
def test_direct_source_pin_blocks_changed_bytes_before_reservation(tmp_path, when, change_kind):
    import anndata as ad
    app, executor, model, inputs = setup(tmp_path,missing=(dict(tool='run_scanpy',
        native_function='pp.scale',argument='kwargs',member='max_value'),))
    first = app.submit_turn('session','task','Scale these counts.',expected_generation=0,execution_inputs=inputs)
    original = app._application.sessions.load('session').interactions[0]
    def change():
        matrix=ad.read_h5ad(inputs['input_path'])
        if change_kind == 'counts':
            matrix.X=matrix.X*2
        else:
            matrix.var_names=[f'changed-feature-{i}' for i in range(matrix.n_vars)]
        matrix.write_h5ad(inputs['input_path'])
    if when == 'before_answer':
        change()
    else:
        preflight = executor.preflight
        def after_preflight(plan):
            result = preflight(plan)
            change()
            return result
        executor.preflight = after_preflight
    result=submit_member(app,first,'answer','max_value',4)
    assert result.status == 'failed' and result.error.code == 'LOCAL_RESOURCE_INTEGRITY_INVALID',result.to_dict()
    state=app._application.sessions.load('session')
    assert not state.turns and not state.revisions and not executor.plans
    assert state.interactions[0] == original
    assert sum('semantic_prompt_version' in c for c in model.calls) == 1
    runs=list((Path(app._application.workspace_root)/'run_state').glob('*.json'))
    assert not runs


def test_resume_keeps_original_numeric_grounding(tmp_path):
    text='Scale with max_value=9.'
    declaration=dict(tool='run_scanpy',native_function='pp.scale',argument='kwargs',
        members=[dict(name='max_value',kind='number',literal='9',evidence='max_value=9')])
    app,executor,model,inputs=setup(tmp_path,declaration=declaration,
        missing=(dict(tool='run_scanpy',native_function='pp.scale',argument='count_slot'),))
    first=app.submit_turn('session','task',text,expected_generation=0,execution_inputs=inputs)
    original=app._application.sessions.load('session').interactions[0]
    calls=len(model.calls)
    result=reopen(app,executor,model).submit_turn('session','resume','',expected_generation=0,
        resume_task_id=first.preparation_task_id)
    assert result.status == 'clarification',result.to_dict()
    assert len(model.calls)==calls and not executor.plans
    assert app._application.sessions.load('session').interactions[0]==original


@pytest.mark.parametrize("changed", [False, True])
def test_resume_recaptures_added_reference_without_replanning(tmp_path, monkeypatch, changed):
 from types import SimpleNamespace
 import hashlib
 from agent.application.input_sets import ScientificInputSet
 from agent.orchestration import PlanningModelProfile, build_default_tool_registry
 from test_human_epizoo_mapping import WithholdScience
 from test_native_candidate_continuation import _proposal

 root=tmp_path
 from agent.tools.analysis import sequence_prediction

 monkeypatch.setattr(sequence_prediction,'library',lambda:SimpleNamespace(choices=lambda: (),check=lambda entry: entry,entries=lambda:[dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
 calls=[]
 class Model:
  model_id='review-reference-catalog'
  def complete(self,*,prompt,response_schema):
   value=json.loads(prompt);calls.append(value)
   if 'turn_schema_version' in value:
    self.files = value['dialogue']['current_turn_sources']
    return json.dumps(dict(turn_schema_version=1,decision=dict(kind='execute_plan',target='run_snapatac2',
        candidates=['run_snapatac2','annotate_scATAC_cell_types'],input_files=self.files)))
   if 'semantic_prompt_version' in value:
    proposal = _proposal(self.files[0])
    for step in (proposal['decision']['steps'][1], proposal['decision']['steps'][-1]):
     step['sources'].append(dict(target='assembly',source=dict(kind='value',value='hg19')))
    proposal['decision']['steps'][-1]['sources'].append(dict(target='tissue',source=dict(kind='value',value='ALL')))
    return json.dumps(proposal)
   raise AssertionError(list(value))
 registry=build_default_tool_registry();executor=WithholdScience(registry)
 app=InteractiveAgentApplication(root/'workspace',registry=registry,executor=executor,model_profiles=(PlanningModelProfile('offline','scripted',Model.model_id),),default_profile_id='offline',approved_source_roots=(root,),planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda _:Model()}))
 app.create_session('session');bam=root/'input.bam';bam.write_bytes(b'BAM\x01')
 source=app.resources.register('bam',bam,input_type='attachment',session_id='session',label='BAM',attribution='Review fixture')
 group=app.resources.compose_group([source.resource_id],attachment_candidates=True)
 def ref(name,**ports):
  values=dict(species='human',assembly='hg19')
  for port in ports:
   path=root/(name+'-'+port)
   path.write_text('chr1\t0\t10\n' if port=='peaks' else name)
   values.update({port+'_path':str(path),port+'_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
  return ScientificInputSet(name,name,values)
 refs=(ref('genome',chrom_sizes=True,reference=True),ref('other-genome',chrom_sizes=True,reference=True),ref('genes',gene_anno=True),ref('other-genes',gene_anno=True),ref('peaks',peaks=True))
 initial=app.submit_turn('session','task','Analyze and annotate this BAM.',expected_generation=0,registered_input=group,input_sets=refs)
 first_identity=app._application.sessions.load('session').interactions[0]
 assert initial.status=='clarification',initial.to_dict()
 peak=next(c for c in initial.clarification_choices if c.get('choice_identity')=='peaks')
 selected=app.submit_turn('session','peak','',expected_generation=0,input_sets=refs,
     clarification_choice=dict(question_turn_id='task',handle=peak['handle']))
 current=app._application.sessions.load('session').interactions[-1]
 peaks, = [r for r in current.admitted['native_resource_bindings'] if r['port']=='peaks']
 assert peaks['path']==str(root/'peaks-peaks') and peaks['path']!=str(bam)
 added=(*refs,ref('new-genome',chrom_sizes=True,reference=True))
 if changed:
  from dataclasses import replace
  (root/'peaks-peaks').write_text('chr1\t10\t20\n')
  added=(*refs[:-1],replace(refs[-1],label='Changed selected reference'))
 resumed=app.submit_turn('session','resume','',expected_generation=0,resume_task_id=initial.preparation_task_id,input_sets=added)
 state=app._application.sessions.load('session')

 if changed:
  assert resumed.status=='failed' and resumed.error.code=='PREPARATION_RESOURCE_CHANGED',resumed.to_dict()
  assert next(o for o in state.current_task['operations'] if o['step_id']=='matrix')['failure']==resumed.error.code
 else:
  assert resumed.status=='clarification',resumed.to_dict()
  assert any(c.get('choice_identity')=='new-genome' for c in resumed.clarification_choices)
 assert first_identity==state.interactions[0]
 assert initial.preparation_task_id==resumed.preparation_task_id
 assert sum('semantic_prompt_version' in c for c in calls)==1
 assert sum('turn_schema_version' in c for c in calls)==1
 assert not state.turns and not executor.plans
 assert ResearchAgentApplication(app._application.workspace_root).sessions.load('session')==state


@pytest.mark.parametrize('reserved', [False, True])
def test_interrupted_ready_reservation_requires_explicit_recovery_and_never_reexecutes(tmp_path,monkeypatch,reserved):
    from agent.application.session_store import FileSessionStore
    class StopProcess(BaseException):pass
    app,executor,model,inputs=setup(tmp_path,missing=(dict(tool='run_scanpy',native_function='pp.scale',argument='kwargs',member='max_value'),))
    first=app.submit_turn('session','task','Scale these counts.',expected_generation=0,execution_inputs=inputs)
    before=app._application.sessions.load('session').interactions[0]
    update=FileSessionStore._update
    def stop(self,session_id,change):
        if change.__name__=='link':
            if reserved:update(self,session_id,change)
            raise StopProcess()
        return update(self,session_id,change)
    with monkeypatch.context() as interrupted:
        interrupted.setattr(FileSessionStore,'_update',stop)
        with pytest.raises(StopProcess):submit_member(app,first,'answer','max_value',4)
    fresh=reopen(app,executor,model)
    state=fresh._application.sessions.load('session')
    assert state.interactions[0]==before
    assert len(state.turns)==int(reserved) and not executor.plans and not state.revisions
    assert not state.current_task['operations'][0].get('missing')
    assert state.current_task['operations'][0]['status']==('submitted' if reserved else 'pending')
    calls=len(model.calls)
    assert fresh.status('session','answer').status=='interrupted'
    assert submit_member(fresh,first,'answer','max_value',4).status=='interrupted'
    recovered=fresh.recover_turn('session','answer')
    if reserved:
        assert recovered.response is None
        assert fresh.status('session','answer').status=='interrupted'
    else:
        assert recovered.response is not None
    turns=fresh._application.sessions.load('session').turns
    if reserved:
        result=fresh.submit_turn('session','resume','',expected_generation=0,resume_task_id=first.preparation_task_id)
        assert result.status=='failed' and result.error.code=='PREPARATION_RESUME_UNAVAILABLE',result.to_dict()
    else:
        result=fresh.submit_turn('session','resume','',expected_generation=0,resume_task_id=first.preparation_task_id)
        assert result.error.code=='TEST_SCIENCE_WITHHELD' and len(executor.plans) == 1
        assert executor.plans[0].steps[0].arguments['kwargs']['max_value']==4
    if reserved:
        assert fresh._application.sessions.load('session').turns==turns
        assert not executor.plans
    assert len(model.calls)==calls


def test_http_competing_answers_exact_replay_and_restart(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from fastapi.testclient import TestClient
    from agent.web.app import create_app
    from helpers import wait_turn
    app,executor,model,inputs=setup(tmp_path,missing=(dict(tool='run_scanpy',native_function='pp.scale',argument='kwargs',member='max_value'),))
    first=app.submit_turn('session','task','Scale these counts.',expected_generation=0,execution_inputs=inputs)
    original=app._application.sessions.load('session').interactions[0]
    choice,=first.clarification_choices
    body=dict(turn_id='answer',utterance='',expected_generation=0,
        clarification_choice=dict(question_turn_id='task',handle=choice['handle']),
        parameter_overrides=[dict(tool='run_scanpy',native_function='pp.scale',argument='kwargs',step_id='scale',value={'max_value':4})])
    with TestClient(create_app(reopen(app,executor,model))) as client:
        with ThreadPoolExecutor(2) as threads:
            responses=list(threads.map(lambda _:client.post('/api/v1/sessions/session/turns',json=body),range(2)))
        assert all(r.status_code==202 for r in responses),[r.text for r in responses]
        final=wait_turn(client,'answer')
        assert final['error']['code']=='TEST_SCIENCE_WITHHELD',final
    with TestClient(create_app(reopen(app,executor,model))) as client:
        assert client.get('/api/v1/sessions/session/turns/answer').json()==final
        replay=client.post('/api/v1/sessions/session/turns',json=body)
        assert replay.status_code==202,replay.text
        assert wait_turn(client,'answer')==final
        conflicting=dict(body,parameter_overrides=[dict(body['parameter_overrides'][0],value={'max_value':8})])
        assert client.post('/api/v1/sessions/session/turns',json=conflicting).status_code==409
    state=app._application.sessions.load('session')
    assert state.interactions[0]==original and len(state.turns)==len(executor.plans)==1
    assert sum('semantic_prompt_version' in c for c in model.calls)==1
    assert sum('turn_schema_version' in c for c in model.calls)==1


@pytest.mark.parametrize('changed', [True, False])
def test_secondary_direct_source_is_pinned_across_parameter_answers(tmp_path, changed, monkeypatch):
    import anndata as ad
    import numpy as np
    app,executor,model,inputs=setup(tmp_path,missing=(dict(tool='run_scanpy',native_function='pp.scale',argument='kwargs',member='max_value'),))
    other=tmp_path/'query.h5ad';ad.AnnData(np.eye(4)).write_h5ad(other)
    inputs['query_input_path']=str(other)
    complete=model.complete
    def branches(**kwargs):
        if 'semantic_prompt_version' in json.loads(kwargs['prompt']):
            model.calls.append(json.loads(kwargs['prompt']))
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',
                products=[dict(step_id=step, product='dataset', name=step, use=[]) for step in ('left','right','scale')],steps=[
                dict(step_id='left',tool='inspect_scATAC',sources=[dict(target='dataset',source=dict(kind='input',input='input_path'))],control_dependencies=[]),
                dict(step_id='right',tool='inspect_scATAC',sources=[dict(target='dataset',source=dict(kind='input',input='query_input_path'))],control_dependencies=[]),
                dict(step_id='scale',tool='run_scanpy',sources=[dict(target='dataset',source=dict(kind='step_port',step='right',source_port='dataset')),
                    dict(target='function_name',source=dict(kind='registered_choice',choice='pp.scale')),
                    dict(target='kwargs',source=dict(kind='review',member='max_value'))],control_dependencies=[])])))
        return complete(**kwargs)
    model.complete=branches
    from test_direct_task import service
    app = service(tmp_path, model)
    first=app.submit_turn('session','task','Inspect both sources and scale the query.',expected_generation=0,execution_inputs=inputs)
    assert first.status=='clarification',first.to_dict()
    monkeypatch.setattr(app._application.runtime.executor, 'execute', executor.execute)
    if changed:
        matrix=ad.read_h5ad(other);matrix.X*=2;matrix.write_h5ad(other)
    final=submit_member(app,first,'answer','max_value',4)
    if not changed:
        assert final.error.code=='TEST_SCIENCE_WITHHELD', final.to_dict()
        assert executor.plans[0].steps[0].arguments['input_path']==str(other)
        return
    assert final.status=='failed' and final.error.code=='LOCAL_RESOURCE_INTEGRITY_INVALID',final.to_dict()
    state = app._application.sessions.load('session')
    assert len(state.turns) == 1 and all(op['status']=='succeeded' for op in state.current_task['operations'][:2])


@pytest.mark.parametrize('field,value', [('source', 'hg19'), ('species', 'Mouse')])
def test_two_source_annotation_changes_preserve_independent_answers(field, value):
    from copy import deepcopy
    from agent.application.scientific_task import apply_proposal
    from agent.orchestration import build_default_tool_registry
    from agent.orchestration.semantic_compiler import SemanticValue, SemanticRequestInputSource

    def annotation(key, resource):
        return dict(step_id=key, status='pending', tool_name='annotate_scATAC_cell_types',
            sources=[dict(kind='SemanticRequestInputSource', target_port='source', input_name=key)],
            settings={'group_column': dict(value='groups')}, control_dependencies=[],
            resources={})
    left, right = annotation('left', 'human1'), annotation('right', 'mouse')
    for op, identity in ((left, 'human1'), (right, 'mouse')):
        op['sources'].append(dict(kind='SemanticRequestInputSource', target_port='gene_anno', input_name=identity))
    before = deepcopy(right)
    task = dict(operations=[left, right], products=[])
    operand = SemanticRequestInputSource(field, value) if field == 'source' else SemanticValue(field, value)
    edit = dict(step_id='left', sources=[operand], clear=[], control_dependencies=None)
    apply_proposal(task, dict(changes=[edit], steps=[], remove=[], order=[], products=[], omit=[],
                              objective=None), build_default_tool_registry())
    # The independent explicit operand is never silently changed. Qualification
    # against the new source occurs at the selected call.
    assert [s['input_name'] for s in left['sources'] if s['target_port']=='gene_anno'] == ['human1']
    assert left['settings']['group_column']['value'] == 'groups'
    assert left['sources'][-1]['input_name' if field == 'source' else 'value'] == value
    assert right == before


@pytest.mark.parametrize('reduce_before_competition',[False,True])
def test_http_distinct_competing_answers_reserve_only_one_plan(tmp_path, monkeypatch, reduce_before_competition):
    from threading import Event
    from agent.application import operation_questions
    from fastapi.testclient import TestClient
    from agent.web.app import create_app
    from helpers import wait_turn
    app,executor,model,inputs=setup(tmp_path,missing=(dict(tool='run_scanpy',native_function='pp.scale',argument='kwargs',member='max_value'),))
    first=app.submit_turn('session','task','Scale these counts.',expected_generation=0,execution_inputs=inputs)
    choice,=first.clarification_choices
    captured,finished=Event(),Event()
    typed=operation_questions.typed_answer
    def gated(sessions,interaction,state,task):
        if interaction.turn_id=='answer_a':
            prepared = typed(sessions,interaction,state,task) if reduce_before_competition else None
            captured.set()
            assert finished.wait(10)
            if reduce_before_competition:
                return prepared
        return typed(sessions,interaction,state,task)
    monkeypatch.setattr(operation_questions,'typed_answer',gated)
    execute=executor.execute
    def completed(*args,**kwargs):
        result=execute(*args,**kwargs)
        finished.set()
        return result
    monkeypatch.setattr(executor,'execute',completed)
    bodies=[dict(turn_id=turn,utterance='',expected_generation=0,
        clarification_choice=dict(question_turn_id='task',handle=choice['handle']),
        parameter_overrides=[dict(tool='run_scanpy',native_function='pp.scale',argument='kwargs',step_id='scale',value={'max_value':value})])
        for turn,value in [('answer_a',4),('answer_b',8)]]
    with TestClient(create_app(reopen(app,executor,model))) as client:
        responses=[client.post('/api/v1/sessions/session/turns',json=bodies[0])]
        assert captured.wait(10)
        responses.append(client.post('/api/v1/sessions/session/turns',json=bodies[1]))
        assert all(r.status_code==202 for r in responses),[r.text for r in responses]
        accepted=[body for body,r in zip(bodies,responses) if r.status_code==202]
        assert accepted
        results=[wait_turn(client,body['turn_id']) for body in accepted]
        assert [r['error']['code'] for r in results]==['PREPARATION_QUESTION_STALE','TEST_SCIENCE_WITHHELD'],results
        assert client.post('/api/v1/sessions/session/turns',json=bodies[0]).status_code==202
        assert wait_turn(client,'answer_a')==results[0]
    state=app._application.sessions.load('session')
    assert len(executor.plans)==len(state.turns)==1 and not state.revisions
    assert executor.plans[0].steps[0].arguments['kwargs']['max_value']==8
    assert next(i for i in state.interactions if i.turn_id=='answer_a').preparation is None
    assert sum('semantic_prompt_version' in c for c in model.calls)==1
    assert sum('turn_schema_version' in c for c in model.calls)==1
    assert ResearchAgentApplication(app._application.workspace_root).sessions.load('session')==state


@pytest.mark.parametrize('missing_at_capture',[None,0,1,2,3,4,5])
def test_direct_multilane_sources_pin_each_consumed_file(tmp_path,missing_at_capture):
    app,executor,model,_=setup(tmp_path,missing=(dict(tool='run_chromap',native_function='map',argument='kwargs',member='num-threads'),))
    inputs={}
    for key in ('reference_path','index_path','read1_path','read2_path'):
        paths=[]
        for lane in range(2 if key in ('read1_path','read2_path') else 1):
            path=tmp_path/f'{key}-{lane}.fixture';path.write_text('Opaque file identity; science is withheld.')
            paths.append(str(path))
        inputs[key]=paths if key in ('read1_path','read2_path') else paths[0]
    all_paths=[inputs['reference_path'],inputs['index_path'],*inputs['read1_path'],*inputs['read2_path']]
    absent=None if missing_at_capture is None else Path(all_paths[missing_at_capture])
    absent_bytes=None if absent is None else absent.read_bytes()
    # Direct files are captured before the first model decision.
    if absent is not None:
        absent.unlink()
    complete=model.complete
    def candidate(**kwargs):
        prompt=json.loads(kwargs['prompt'])
        if 'turn_schema_version' in prompt:
            value=json.loads(complete(**kwargs));value['decision']['target']='run_chromap'
            return json.dumps(value)
        if 'semantic_prompt_version' in prompt:
            model.calls.append(prompt)
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',
                products=[dict(step_id='map',product='fragments',name='fragments',use=[])],steps=[dict(
                step_id='map',tool='run_chromap',control_dependencies=[],sources=[
                    dict(target=port,source=dict(kind='input',input=key)) for port,key in
                    [('reference','reference_path'),('index','index_path'),('read1','read1_path'),('read2','read2_path')]]+[
                    dict(target='function_name',source=dict(kind='registered_choice',choice='map')),
                    dict(target='kwargs',source=dict(kind='review',member='num-threads'))])])) )
        return complete(**kwargs)
    model.complete=candidate
    first=app.submit_turn('session','task','Map these explicitly ordered lanes with the supplied reference; ask for threads.',
        expected_generation=0,execution_inputs=inputs)
    state=app._application.sessions.load('session')
    pins=state.current_task['context']['source_pins']
    assert {p['source_path'] for p in pins}==set(all_paths)
    if absent is not None:
        assert first.status=='failed' and first.error.code=='LOCAL_RESOURCE_INTEGRITY_INVALID',first.to_dict()
        assert [p['source_path'] for p in pins if 'source_sha256' not in p]==[str(absent)]
        absent.write_bytes(absent_bytes)
        reopened=ResearchAgentApplication(app._application.workspace_root).sessions.load('session')
        assert reopened==state
        resumed=app.submit_turn('session','resume','',expected_generation=0,
            resume_task_id=state.interactions[-1].preparation['task_id'])
        assert resumed.status=='failed' and resumed.error.code=='PREPARATION_SOURCE_CHANGED',resumed.to_dict()
        assert not executor.plans and not app._application.sessions.load('session').turns
        assert app._application.sessions.load('session').interactions[0]==state.interactions[0]
        assert sum('semantic_prompt_version' in c for c in model.calls)==1
        return
    assert first.status=='clarification',first.to_dict()
    Path(inputs['read2_path'][1]).write_text('Changed second read lane')
    choice,=first.clarification_choices
    result=app.submit_turn('session','answer','',expected_generation=0,
        clarification_choice=dict(question_turn_id='task',handle=choice['handle']),
        parameter_overrides=[dict(tool='run_chromap',native_function='map',argument='kwargs',step_id='map',value={'num-threads':2})])
    assert result.status=='failed' and result.error.code=='LOCAL_RESOURCE_INTEGRITY_INVALID',result.to_dict()
    assert not executor.plans and not app._application.sessions.load('session').turns
    assert sum('semantic_prompt_version' in c for c in model.calls)==1


@pytest.mark.parametrize('mutation',[None,'planned','resolved','numeric_type'])
def test_canonical_answer_parameter_evidence_checks_exact_accepted_values(tmp_path,mutation):
    """Real answer ledger; controlled Run projection, with native science withheld."""
    from types import SimpleNamespace
    from dataclasses import replace
    from agent.application.dialogue_evidence import _explicit_user_parameter_facts, _Unavailable
    app,executor,model,inputs=setup(tmp_path,missing=(dict(tool='run_scanpy',native_function='pp.scale',argument='kwargs',member='max_value'),))
    first=app.submit_turn('session','task','Scale these counts.',expected_generation=0,execution_inputs=inputs)
    result=submit_member(app,first,'answer','max_value',4)
    assert result.error.code=='TEST_SCIENCE_WITHHELD'
    state=app._application.sessions.load('session')
    plan=executor.plans[0];planned=plan.steps[0]
    step=SimpleNamespace(tool_name=planned.tool_name,step_id=planned.step_id,resolved_arguments=dict(planned.arguments))
    run=SimpleNamespace(run_id=state.turns[-1].run_id,request_id=plan.request_id,plan=plan)
    calls=len(model.calls)
    if mutation=='planned':
        planned=replace(planned,arguments={**planned.arguments,'kwargs':{'max_value':5}})
    elif mutation in ('resolved','numeric_type'):
        step.resolved_arguments={**step.resolved_arguments,'kwargs':{'max_value':5 if mutation=='resolved' else 4.0}}
    if mutation:
        with pytest.raises(_Unavailable,match='session_parameter_binding_mismatch'):
            _explicit_user_parameter_facts(app._application.sessions,state,run,step,planned)
    else:
        fact,=_explicit_user_parameter_facts(app._application.sessions,state,run,step,planned)
        assert fact.value['parameters']=={'kwargs':'explicit_user_instruction'}
        assert fact.reason=='accepted_structured_session_declarations'
    assert len(model.calls)==calls and app._application.sessions.load('session')==state


def test_both_members_one_answer(tmp_path):
    app, executor, model, inputs = setup(tmp_path, missing=tuple(dict(tool='run_scanpy',
        native_function='pp.scale', argument='kwargs', member=m) for m in ('zero_center','max_value')))
    first = app.submit_turn('session','task','Scale these counts.',expected_generation=0,execution_inputs=inputs)
    assert len(first.preparation_question['items']) == 2
    app = reopen(app, executor, model)
    final = app.submit_turn('session','group','',expected_generation=0,
        clarification_choice=dict(question_turn_id='task',handles=[c['handle'] for c in first.clarification_choices]),
        parameter_overrides=[dict(tool='run_scanpy',native_function='pp.scale',argument='kwargs',
            step_id='scale',value={'zero_center': False, 'max_value': 4})])
    assert final.error.code == 'TEST_SCIENCE_WITHHELD', final.to_dict()
    assert len(executor.plans) == 1
    assert dict(executor.plans[0].steps[0].arguments['kwargs']) == {'max_value':4,'zero_center':False}
    state = app._application.sessions.load('session')
    assert len(state.interactions[-1].preparation['answers']) == 2
    assert sum('semantic_prompt_version' in c for c in model.calls) == 1
    assert sum('turn_schema_version' in c for c in model.calls) == 1
    assert ResearchAgentApplication(app._application.workspace_root).sessions.load('session') == state


@pytest.mark.parametrize('retry', [False, True])
def test_amended_science_keeps_confirmed_values_across_replanning(tmp_path, retry):
    from agent.orchestration import PlanningModelError
    app, executor, model, inputs = setup(tmp_path, missing=(
        dict(tool='run_scanpy', native_function='pp.scale', argument='kwargs', member='max_value'),))
    question = app.submit_turn('session', 'task', 'Scale and log these counts.', expected_generation=0, execution_inputs=inputs)
    original = model.complete
    offline = retry

    def revise(**kwargs):
        prompt = json.loads(kwargs['prompt'])
        if 'turn_schema_version' in prompt:
            assert 'PCA' in prompt['utterance']
            return json.dumps(dict(turn_schema_version=1, language='en', decision=dict(kind='update_task',
                task_id=prompt['dialogue']['current_task']['task_id'], target='run_scanpy', candidates=['run_scanpy'],
                input_files=[], input_results=[])))
        if 'semantic_prompt_version' not in prompt:
            return original(**kwargs)
        if offline:
            raise PlanningModelError(code='PROVIDER_CONNECTION_FAILED')
        from test_direct_task import operation, operand, edit
        step = operation('projection', 'run_scanpy',
            operand('function_name', 'registered_choice', choice='pp.pca'),
            operand('dataset', 'step_port', step='again', source_port='dataset'))
        return json.dumps(dict(schema_version=4, decision=edit(steps=[step],
            products=[dict(name='Principal components', step_id='projection', product='dataset', use=[])])))

    model.complete = revise
    option, = question.clarification_choices
    final = app.submit_turn('session','answer','Also calculate PCA.', expected_generation=0,
        clarification_choice=dict(question_turn_id=question.turn_id, handle=option['handle']),
        parameter_overrides=[dict(tool=option['tool'], native_function=option['native_function'],
            argument=option['argument'],step_id=option['step_id'],value={'max_value':4})])
    if retry:
        assert final.retry_attempt == 0 and not executor.plans, final
        saved = app._load('session').interactions[-1]
        offline = False
        app = reopen(app, executor, model)
        final = app.retry_turn('session', 'answer', attempt=0)
        assert app._load('session').interactions[-1].submission == saved.submission
    assert final.error.code == 'TEST_SCIENCE_WITHHELD', final
    plan, = executor.plans
    assert plan.steps[0].arguments['kwargs']['max_value'] == 4
    assert plan.steps[-1].arguments['function_name'] == 'pp.pca'
    state = app._load('session')
    assert [p.name for p in state.turns[-1].selections] == ['scaled','Principal components']
    assert len({i.preparation['task_id'] for i in state.interactions}) == 1



def edit_task(model, change, *, delivery=None, tools=('run_scanpy',)):
    from test_direct_task import edit
    underlying = model.complete
    def reply(**kwargs):
        prompt = json.loads(kwargs['prompt'])
        if 'turn_schema_version' in prompt:
            task = prompt['dialogue']['current_task']
            model.task = task
            decision = dict(kind='update_task', task_id=task['task_id'], target=tools[0],
                            candidates=list(tools), input_files=[], input_results=[])
            if delivery:
                decision['delivery'] = delivery
            return json.dumps(dict(turn_schema_version=1, decision=decision))
        if 'semantic_prompt_version' in prompt:
            return json.dumps(dict(schema_version=4, decision=edit(**change)))
        return underlying(**kwargs)
    model.complete = reply


@pytest.mark.parametrize('structured', [True, False])
def test_partial_withdrawal_preserves_other_keywords_through_exact_answer(tmp_path, structured):
    from test_direct_task import operand
    from test_structured_interaction import setting
    app, executor, model, inputs = setup(tmp_path, missing=[
        dict(argument='kwargs', member='base', step_id='again'),
        dict(argument='kwargs', member='zero_center', step_id='scale')])
    settings = []
    if structured:
        settings = [setting('kwargs', {'max_value': 4})]
    else:
        model.declaration = dict(members=[dict(name='max_value', literal='4')])
    initial = app.submit_turn('session', 'task', 'Scale with max_value=4 and log. Ask for zero_center and base.',
        execution_inputs=inputs, expected_generation=0, parameter_overrides=settings)
    assert initial.status == 'clarification' and not executor.plans
    edit_task(model, dict(changes=[dict(step_id='scale', clear=[], control_dependencies=None,
        sources=[operand('kwargs', 'json', json=json.dumps(dict(zero_center=False)))])]), delivery=['files_only'])
    later = app.submit_turn('session', 'amend', 'Remove the limit, disable zero centering and return files only.',
                            expected_generation=0)
    assert later.error.code == 'TEST_SCIENCE_WITHHELD', later.to_dict()
    assert any(c.get('member')=='base' for c in later.clarification_choices)
    assert len(executor.plans) == 1
    scale, = executor.plans[0].steps
    assert scale.arguments['kwargs'] == {'zero_center': False}
    state = app._load('session')
    assert state.current_task['context']['delivery'] == ('files_only',)
    assert state.current_task['operations'][1]['missing'][0]['member'] == 'base'
    assert state.interactions[0].turn_id == 'task'


@pytest.mark.parametrize('reuse_id', [False, True])
@pytest.mark.parametrize('source', ['structured', 'answer', 'model'])
def test_replace_answered_operation_with_real_inspection(tmp_path, source, reuse_id):
    from test_direct_task import operation, file_input, product
    from test_structured_interaction import setting
    from agent.orchestration.executor import PlanExecutor
    app, executor, model, inputs = setup(tmp_path, missing=[
        dict(argument='kwargs', member='zero_center', step_id='scale'),
        *([dict(argument='kwargs', member='max_value', step_id='scale')] if source=='answer' else [])])
    if source == 'model':
        model.declaration = dict(members=[dict(name='max_value', literal='4')])
    settings = [setting('kwargs', {'max_value':4})] if source == 'structured' else []
    first = app.submit_turn('session', 'task', 'Scale with max_value=4, then log.', execution_inputs=inputs,
                            expected_generation=0, parameter_overrides=settings)
    assert first.status == 'clarification', first.to_dict()
    if source == 'answer':
        first = submit_member(app, first, 'answer', 'max_value', 4)
        assert first.status == 'clarification'
    prior = app._load('session')
    key = 'scale' if reuse_id else 'inspection'
    inspect = operation(key, 'inspect_scATAC', file_input('input_path'))
    edit_task(model, dict(steps=[inspect], products=[product(key, 'n_cells')], remove=['scale', 'again']),
              tools=('inspect_scATAC',))
    executor.execute = lambda plan, **kw: PlanExecutor.execute(executor, plan, **kw)
    result = app.submit_turn('session', 'change', 'Withdraw both and inspect the original matrix.', expected_generation=0)
    state = app._load('session')
    assert state.interactions[:len(prior.interactions)] == prior.interactions
    if reuse_id:
        assert result.status == 'failed' and not state.turns
        assert state.current_task == prior.current_task
        return
    assert result.status == 'succeeded', result.to_dict()
    op, = state.current_task['operations']
    assert op['step_id'] == key and not op.get('settings')
    run = app._application.run_store.load(result.run_id)
    step, = run.steps
    assert step.result['n_cells'] == 4 and step.resolved_arguments['path'] == inputs['input_path']


def test_withdrawal_preserves_other_requirements_and_delivery_through_restart(tmp_path):
    app, executor, model, inputs = setup(tmp_path, missing=[
        dict(argument='kwargs', member='max_value', step_id='scale'),
        dict(argument='kwargs', member='base', step_id='again')])
    first = app.submit_turn('session', 'task', 'Scale and then log.', execution_inputs=inputs, expected_generation=0)
    assert first.status == 'clarification'
    edit_task(model, dict(remove=['again']), delivery=['files_only'])
    updated = app.submit_turn('session', 'amend', 'Omit logging and return only files.', expected_generation=0)
    assert updated.status == 'clarification' and not executor.plans
    option, = updated.clarification_choices
    assert option['member'] == 'max_value'
    app = reopen(app, executor, model)
    done = submit_member(app, updated, 'answer', 'max_value', 4)
    assert done.error.code == 'TEST_SCIENCE_WITHHELD'
    op, = executor.plans[0].steps
    assert op.step_id == 'scale' and op.arguments['kwargs'] == {'max_value':4}
    assert app._load('session').interactions[-1].admitted['delivery'] == ('files_only',)
