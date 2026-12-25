"""Genuine CP4 interpretation witnesses and achievable corrected interfaces.

Saved wires remain evidence, not language templates or production repair rules.
All models below are offline; execution is withheld at the shared Executor.
"""
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from agent.application.turn_decisions import (
    DeclarationGroundingError, IntentError,  _intent_instructions,
    decision_schema, parse_decision,
)
from agent.schemas import StepOutputRef
from test_interpretation_protocol import accepts, context, registry
from test_preparation_owner_contracts import Model, setup


SAVED = json.loads((Path(__file__).parent/'fixtures/spp_final_saved_interpretations.json').read_text())


def corrected(case):
    decision=json.loads(SAVED[case]['response'])['decision']
    decision.pop('roles',None)
    if case=='B':
        # Preferred current intent route: Preparation derives control applicability.
        decision['kind']='execute_plan'
        decision.pop('required_roles')
        decision['missing_parameters']=[]
    for argument in decision.get('arguments', ()):
        if argument['argument']=='function_name':
            argument['native_function']=argument['value']
    if case=='D':
        decision['arguments']=[a for a in decision['arguments'] if a['argument']!='parameter_selection']
        decision['arguments'][0]['literal']='构建邻居图'
    decision.update(candidates=[decision['target']], embedding_evidence=None, implementation_evidence=None)
    return decision


def raw(decision):
    return json.dumps(dict(turn_schema_version=1,decision=decision),ensure_ascii=False)


def test_saved_wires_retain_exact_bytes_and_invalid_grounding():
    for value in SAVED.values():
        assert hashlib.sha256(value['response'].encode()).hexdigest()==value['response_sha256']
    for case in ('B','C'):
        with pytest.raises(IntentError) as error:
            parse_decision(SAVED[case]['response'],utterance=SAVED[case]['utterance'])
        assert error.value.reason=='invalid_decision'
    with pytest.raises(IntentError) as error:
        parse_decision(SAVED['D']['response'],utterance=SAVED['D']['utterance'])
    assert error.value.reason == 'invalid_decision'
    # Historical no-choice wires stay readable; they are no longer offered live.
    assert parse_decision(SAVED['A']['response']).reason=='ambiguous_parameter'


def test_field_choice_is_not_an_interpreter_no_choice_decision(registry):
    public=context(registry)
    schema=decision_schema(public,utterance=SAVED['A']['utterance'])
    assert not accepts(schema,json.loads(SAVED['A']['response']))
    public['dialogue']['pending_prerequisite']=dict(handle='@parameters',field='parameters',
        tool='run_scanpy',missing=['run_scanpy.kwargs'])
    schema=decision_schema(public,utterance='Which value?')
    assert not accepts(schema,json.loads(SAVED['A']['response']))
    assert accepts(schema,dict(turn_schema_version=1,decision=dict(kind='clarify',
        reason='ambiguous_parameter',choices=['run_scanpy.kwargs'])))


@pytest.mark.parametrize('case',['B','C','D'])
def test_corrected_wires_are_grounded_and_current_schema_achievable(registry,case):
    public=context(registry)
    if case=='D':
        public['dialogue']['planning_context']=[dict(handle='ctx.0')]
        public['dialogue']['result_groups']=[dict(handle='g0',tool='run_scanpy',outputs=['r0'],canonical_output='r0')]
        public['dialogue']['outputs']=[dict(handle='r0',subjects=dict(candidates=[]))]
    original=corrected(case)
    public['dialogue']['current_task']=dict(task_id='task',operations=[
        dict(step_id='method',tool_name=original['target'],status='pending')])
    decision=dict(kind='set_arguments',task_id='task',step_id='method',arguments=original['arguments'])
    # D's existing use_rep is a reviewed choice; adding function scope preserves it.
    schema=decision_schema(public,utterance=SAVED[case]['utterance'])
    if case=='D':
        from agent.application.turn_decisions import _interpretation_public
        cap=_interpretation_public(public,SAVED[case]['utterance'])['dialogue']['capabilities']['run_scanpy']
        assert set(cap)=={'description'}
        assert 'offered_function' not in schema['$defs']
    assert accepts(schema,json.loads(raw(decision)))
    parsed=parse_decision(raw(decision),utterance=SAVED[case]['utterance'])
    assert parsed.target==original['target'] and parsed.step_id=='method'
    assert all(a.native_function==a.value for a in parsed.arguments if a.argument=='function_name')
    if case=='D':
        assert {a.argument:a.literal for a in parsed.arguments}==dict(function_name='构建邻居图',use_rep='X_pca')


def test_complete_missing_role_contract_is_preserved(registry):
    value=json.loads(SAVED['B']['response'])['decision']
    value['required_roles'].insert(0,dict(tool='run_macs3',port='dataset'))
    with pytest.raises(IntentError):
        parse_decision(raw(value),utterance=SAVED['B']['utterance'])
    assert not accepts(decision_schema(context(registry),utterance=SAVED['B']['utterance']),json.loads(raw(value)))


def test_model_visible_schema_keeps_scope_and_literal_guidance(registry):
    public=context(registry)
    public['dialogue']['current_task']=dict(task_id='task',operations=[
        dict(step_id='method',tool_name='run_scanpy',status='pending')])
    schema=decision_schema(public,utterance=SAVED['C']['utterance'])
    forms=schema['$defs']['declaration']['anyOf']
    assert all('Verbatim substring' in f['properties']['literal']['description']
        for f in forms if 'literal' in f['properties'])
    assert all('same canonical value' in f['properties']['native_function']['description']
        for f in forms if 'native_function' in f['properties'])
    roles=[f for f in schema['properties']['decision']['anyOf']
        if f['properties']['kind']['enum']==['request_roles']]
    assert not roles and all(f['properties']['required_roles']['maxItems']==0 for f in roles)
    assert all(f['properties']['kind']['enum']!=['request_resources'] for f in schema['properties']['decision']['anyOf'])
    instructions=' '.join(_intent_instructions())
    assert 'corresponding operation' in instructions and 'explicit defaults by omission' in instructions


class WitnessModel(Model):
    def __init__(self,case,candidate):
        super().__init__(tool='run_macs3' if case=='B' else 'run_scanpy');self.case=case;self.candidate=candidate
    def complete(self,*,prompt,response_schema):
        value=json.loads(prompt)
        if 'turn_schema_version' in value:
            self.calls.append(value)
            self.files = value['dialogue'].get('current_turn_sources', [])
            results = []
            if self.case == 'D':
                results = [value['dialogue']['result_groups'][0]['handle']]
                self.candidate[0]['sources'][0]['source'] = dict(kind='context', handle=results[0])
            return raw(dict(kind='execute_plan', target=self.tool, candidates=[self.tool],
                            input_files=self.files, input_results=results))
        if 'semantic_prompt_version' in value:
            self.calls.append(value)
            from copy import deepcopy
            planned = deepcopy(self.candidate)
            for op in planned:
                for operand in op['sources']:
                    source = operand['source']
                    if source.get('input') == 'input_path' and self.files:
                        source['input'] = self.files[0]
                if self.case == 'C':
                    if op['step_id'] == 'pca':
                        params = dict(n_comps=3)
                    else:
                        params = dict(n_neighbors=3)
                        op['sources'].append(dict(target='use_rep', source=dict(kind='value', value='X_pca')))
                elif self.case == 'B':
                    params = dict(method='subtract')
                else:
                    continue
                op['sources'].append(dict(target='kwargs', source=dict(kind='json', json=json.dumps(params))))
            step = planned[-1]
            port = 'table' if step['tool'] == 'run_macs3' else 'dataset'
            assert port in value['products'][step['tool']]['choices']
            product = dict(name='Result', step_id=step['step_id'], product=port, use=[])
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=planned,
                                                                   products=[product])))
        return super().complete(prompt=prompt,response_schema=response_schema)


def step(sid,function,parent=None):
    source=(dict(kind='input',input='input_path') if parent is None else
        dict(kind='step_port',step=parent,source_port='dataset'))
    return dict(step_id=sid,tool='run_scanpy',sources=[dict(target='dataset',source=source),
        dict(target='function_name',source=dict(kind='registered_choice',choice=function))],control_dependencies=[])


def test_corrected_multistep_witness_has_exact_scopes_and_symbolic_producer(tmp_path):
    pca=step('pca','pp.pca');neighbors=step('method','pp.neighbors','pca')
    model=WitnessModel('C',[pca,neighbors]);app,executor=setup(tmp_path,model)
    source=tmp_path/'source.h5ad';ad.AnnData(np.eye(12,6)).write_h5ad(source)
    rec=app.resources.register('input',source,input_type='h5ad',label='matrix',session_id='session',attribution='Technical fixture')
    result=app.submit_turn('session','task',SAVED['C']['utterance'],expected_generation=0,
        registered_input=app.resources.compose_group([rec.resource_id],attachment_candidates=True))
    assert result.error.code=='TEST_SCIENCE_WITHHELD',result.to_dict()
    pca,neighbors=executor.plans[0].steps
    assert pca.arguments['kwargs']=={'n_comps':3}
    assert neighbors.arguments['kwargs']=={'n_neighbors':3}
    assert neighbors.arguments['use_rep']=='X_pca'
    assert neighbors.arguments['input_path']==StepOutputRef('pca','matrix_path')
    assert sum('turn_schema_version' in c for c in model.calls)==1
    assert sum('semantic_prompt_version' in c for c in model.calls)==1


def test_corrected_missing_file_witness_upload_answer_reuses_candidate(tmp_path):
    candidate=dict(step_id='method',tool='run_macs3',sources=[
        dict(target='dataset',source=dict(kind='input',input='input_path')),
        dict(target='function_name',source=dict(kind='registered_choice',choice='bdgcmp'))],control_dependencies=[])
    model=WitnessModel('B',[candidate]);app,executor=setup(tmp_path,model)
    source=tmp_path/'treatment.bdg';source.write_text('chr1\t0\t10\t1\n')
    rec=app.resources.register('treatment',source,input_type='attachment',label='treatment',session_id='session',attribution='Technical fixture')
    first=app.submit_turn('session','task',SAVED['B']['utterance'],expected_generation=0,
        registered_input=app.resources.compose_group([rec.resource_id],attachment_candidates=True))
    assert first.status=='clarification',first.to_dict()
    assert any(c.get('action')=='upload_source' for c in first.clarification_choices)
    original=app._application.sessions.load('session').interactions[0]
    control=tmp_path/'control.bdg';control.write_text('chr1\t0\t10\t2\n')
    rec=app.resources.register('control',control,input_type='attachment',label='control',session_id='session',attribution='Technical fixture')
    recheck=app.submit_turn('session','recheck','',expected_generation=0,resume_task_id=first.preparation_task_id,
        attachment_ids=[rec.resource_id])
    assert not executor.plans
    choice=next(c for c in recheck.clarification_choices if c.get('source_input') and c['label']=='control')
    result=app.submit_turn('session','answer','',expected_generation=0,
        clarification_choice=dict(question_turn_id='recheck',handle=choice['handle']))
    assert result.error.code=='TEST_SCIENCE_WITHHELD',result.to_dict()
    args=executor.plans[0].steps[0].arguments
    assert args['control_path']==str(control) and args['kwargs']==dict(method='subtract')
    state=app._application.sessions.load('session')
    assert state.interactions[0]==original
    assert len({i.preparation['task_id'] for i in state.interactions})==1
    assert sum('turn_schema_version' in c for c in model.calls)==1
    assert sum('semantic_prompt_version' in c for c in model.calls)==1


@pytest.mark.parametrize('wire_case',['no_choices','ordinary_roles','ordinary_resources'])
def test_schema_ignoring_no_choice_provider_cannot_bypass_candidate_owner(tmp_path,wire_case):
    class NoChoice(Model):
        def complete(self,*,prompt,response_schema):
            value=json.loads(prompt)
            if 'turn_schema_version' in value:
                self.calls.append(value)
                if wire_case=='no_choices':return SAVED['A']['response']
                if wire_case=='ordinary_resources':return raw(dict(kind='request_resources',target='run_macs3',arguments=[]))
                d=json.loads(SAVED['B']['response'])['decision']
                d['required_roles'].insert(0,dict(tool='run_macs3',port='dataset'))
                return raw(d)
            assert 'semantic_prompt_version' not in value, 'Malformed clarification reached planning'
            return super().complete(prompt=prompt,response_schema=response_schema)
    model=NoChoice();app,executor=setup(tmp_path,model)
    result=app.submit_turn('session','task',SAVED['A' if wire_case=='no_choices' else 'B']['utterance'],expected_generation=0)
    assert result.error.code=='INTERACTIVE_INTENT_BINDING_INVALID'
    assert result.status=='failed',result.to_dict()
    assert not executor.plans and not app._application.sessions.load('session').turns


@pytest.mark.usefixtures('marker_options_fixture')
def test_existing_field_choice_follows_candidate_and_exact_answer(tmp_path,monkeypatch):
    from test_preparation_source_contracts import app_fixture
    app,model,executor,source,refs=app_fixture(tmp_path,monkeypatch)
    first=app.submit_turn('session','task',SAVED['A']['utterance']+' 本次注释不限组织。',expected_generation=0,
        registered_input=app.resources.compose_group([source.resource_id],attachment_candidates=True),input_sets=refs)
    fields=[c for c in first.clarification_choices if c['argument']=='group_column']
    assert {c['value'] for c in fields}=={'cellranger_graphclust','other_groups'},first.to_dict()
    original=app._application.sessions.load('session').interactions[0]
    assert original.preparation['task_id'] is not None
    choice=next(c for c in fields if c['value']=='other_groups')
    result=app.submit_turn('session','field','',expected_generation=0,
        clarification_choice=dict(question_turn_id='task',handle=choice['handle']),input_sets=refs)
    assert result.error.code=='TEST_SCIENCE_WITHHELD',result.to_dict()
    assert executor.plans[0].steps[0].arguments['group_column']=='other_groups'
    assert app._application.sessions.load('session').interactions[0]==original
    assert sum('semantic_prompt_version' in c for c in model.calls)==1
    assert sum('turn_schema_version' in c for c in model.calls)==1


def test_accepted_artifact_literal_uses_published_pca_without_upstream_replanning(tmp_path,monkeypatch):
    from agent.application import ResearchAgentApplication,OutputSelection
    from agent.application.workspace import ManagedWorkspace
    from agent.schemas import AgentPlan,AgentRequest,PlanStep,PriorOutputRef
    from agent.tools.analysis import native_matrix
    from agent.tools import _native_process
    model=WitnessModel('D',[step('method','pp.neighbors')]);app,executor=setup(tmp_path,model)
    path=tmp_path/'source.h5ad';ad.AnnData(np.eye(12,6)).write_h5ad(path)
    # Simulated accepted native publication, not a biological/native qualification.
    def native(self, args, stage, matrix, *, direct_input):
        import anndata as ad
        matrix = ad.read_h5ad(direct_input['path'] if direct_input else stage / 'input.h5ad')
        matrix.obsm['X_pca']=np.ones((12,3));matrix.write_h5ad(stage/'result.h5ad')
        return dict(n_cells=matrix.n_obs, n_features=matrix.n_vars, completion='succeeded',versions={'scanpy':'SIMULATED'},implementation=[],native_output_type='NoneType',result_slots=[],measurement='unchanged fixture')
    monkeypatch.setattr(native_matrix.MatrixPackage,'native',native)
    monkeypatch.setattr(_native_process,'call',lambda operation,arguments,local:local())
    root=app._application.workspace_root
    output=root/'runs'/ManagedWorkspace.run_digest('pca:run')/'pca'
    class PCA:
        def plan(self,request,registry):
            return AgentPlan('pca:plan',request.request_id,'Accepted publication fixture',(
                PlanStep('pca','run_scanpy',dict(input_path=str(path),function_name='pp.pca',kwargs={'n_comps':3},output_dir=str(output))),))
    seed=ResearchAgentApplication(root,planner=PCA())
    state=seed.sessions.run('session','pca',AgentRequest('pca','Produce PCA fixture',{}),
        (OutputSelection('dataset','pca','matrix_path'),),expected_generation=0)
    assert state.generation==1
    first_revision=state.revisions
    from agent.orchestration.prior_outputs import binding_for_locator
    locator = next(o for o in first_revision[0].outputs if o.source_port == 'dataset')
    published = binding_for_locator(locator, seed.run_store, seed.registry)
    assert published.object_id == locator.identity
    source_bytes=path.read_bytes()
    # Accepted output is selected through the current exact context, never input_path.
    candidate=model.candidate[0]
    candidate['sources'].append(dict(target='use_rep', source=dict(kind='value', value='X_pca')))
    result=app.submit_turn('session','neighbors',SAVED['D']['utterance'],expected_generation=1)
    assert result.error.code=='TEST_SCIENCE_WITHHELD',result.to_dict()
    operation=executor.plans[0].steps[0]
    assert operation.arguments['input_path']==PriorOutputRef(published,'matrix_path')
    assert operation.arguments['use_rep']=='X_pca'
    assert 'parameter_selection' not in operation.arguments and not operation.arguments.get('kwargs')
    assert len(executor.plans)==1 and path.read_bytes()==source_bytes
    assert app._application.sessions.load('session').revisions==first_revision
    assert sum('turn_schema_version' in c for c in model.calls)==1
    assert sum('semantic_prompt_version' in c for c in model.calls)==1


def test_zero_uploaded_files_acquires_candidate_then_exact_source_answers(tmp_path):
    # The operation is explicit even before either external input is uploaded.
    candidate=dict(step_id='method',tool='run_macs3',sources=[
        dict(target='function_name',source=dict(kind='registered_choice',choice='bdgcmp'))],control_dependencies=[])
    model=WitnessModel('B',[candidate]);app,executor=setup(tmp_path,model)
    first=app.submit_turn('session','task',SAVED['B']['utterance'],expected_generation=0)
    assert first.status=='clarification',first.to_dict()
    origin=app._application.sessions.load('session').interactions[0]
    assert origin.preparation['task_id'] and not executor.plans
    assert any(c.get('action')=='upload_source' for c in first.clarification_choices)
    record_ids=[]
    for name in ('treatment','control'):
        path=tmp_path/(name+'.bdg');path.write_text('chr1\t0\t10\t1\n')
        rec=app.resources.register(name,path,input_type='attachment',label=name,session_id='session',attribution='Technical fixture')
        record_ids.append(rec.resource_id)
    question=app.submit_turn('session','recheck','',expected_generation=0,resume_task_id=first.preparation_task_id,
        attachment_ids=record_ids)
    # The handle includes the issued version and cannot be reconstructed from a file name.
    assert len({c['handle'] for c in question.clarification_choices}) == len(question.clarification_choices)
    for turn,name in [('treatment','treatment'),('control','control')]:
        choices=[c for c in question.clarification_choices if c.get('source_input')]
        argument='input_path' if turn=='treatment' else 'control_path'
        choice=next((c for c in choices if c['argument']==argument and c['label']==name),None)
        assert choice is not None,question.to_dict()
        question=app.submit_turn('session',turn,'',expected_generation=0,
            clarification_choice=dict(question_turn_id=question.turn_id,handle=choice['handle']))
    assert question.error.code=='TEST_SCIENCE_WITHHELD',question.to_dict()
    assert len(executor.plans)==1
    assert executor.plans[0].steps[0].arguments['input_path']==str(tmp_path/'treatment.bdg')
    assert executor.plans[0].steps[0].arguments['control_path']==str(tmp_path/'control.bdg')
    state=app._application.sessions.load('session')
    assert state.interactions[0]==origin
    assert len({i.preparation['task_id'] for i in state.interactions})==1
    assert sum('turn_schema_version' in c for c in model.calls)==1
    assert sum('semantic_prompt_version' in c for c in model.calls)==1
