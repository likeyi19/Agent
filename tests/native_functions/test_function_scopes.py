"""Grounded native calls share ordinary interpretation, compilation and admission."""
from dataclasses import asdict, replace
import json
import pytest
from types import SimpleNamespace
from agent.application.scientific_task import _apply_settings
from agent.application.structured_parameters import declarations
from agent.orchestration.semantic_compiler import SemanticPlanCompileError
from agent.orchestration import build_default_tool_registry, AgentRequest, AgentPlan, PlanStep
from agent.orchestration.semantic_wire_v4 import parse_semantic_wire_v4
from agent.orchestration.semantic_compiler import compile_semantic_plan


def settings():
    return [dict(step_id=key,tool='run_snapatac2',native_function=function,argument='kwargs',
                 value=kwargs,origin='structured') for key,function,kwargs in [
        ('pca','tl.spectral',dict(n_comps=8)),
        ('graph','pp.knn',dict(n_neighbors=12,use_rep='X_spectral'))]]


@pytest.mark.parametrize('change',[dict(step_id='absent'),dict(step_id='graph'),
                                    dict(tool='run_scanpy'),dict(native_function='tl.umap'),
                                    dict(value={'invented':2})])
def test_operation_owns_explicit_native_arguments_and_rejects_substitution(change):
    registry = build_default_tool_registry()
    rows = settings()
    assert [d.step_id for d in declarations(rows,registry)] == ['pca','graph']
    operations = {r['step_id']:dict(tool_name=r['tool'], sources=[
        dict(target_port='function_name',choice=r['native_function'])]) for r in rows}
    interaction=SimpleNamespace(utterance='',turn_id='task',snapshot={})
    _apply_settings(interaction, dict(arguments=rows), registry, operations)
    assert [op['settings']['kwargs']['value'] for op in operations.values()] == [r['value'] for r in rows]
    with pytest.raises(SemanticPlanCompileError):
        _apply_settings(interaction,dict(arguments=[dict(rows[0],**change)]),registry,operations)
    assert operations['graph']['settings']['kwargs']['value']==rows[1]['value']


def test_structured_unknown_parameter_uses_the_same_admission_error():
    with pytest.raises(ValueError):
        declarations([dict(settings()[0],value={'invented':4})],build_default_tool_registry())


def test_interactive_mixed_calls_bind_one_upload_and_accept_ordered_outputs(tmp_path,monkeypatch):
    import anndata as ad
    import numpy as np
    from agent.application import InteractiveAgentApplication
    from agent.application.local_resources import LocalResourceAdmission
    from agent.providers import PlanningModelFactoryRegistry
    from agent.orchestration import PlanningModelProfile
    from agent.tools.analysis import native_matrix
    from agent.tools import _native_process
    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    utterance='Run spectral embedding and compute neighbors.';calls=[]
    utterance += ' Keep both the spectral embedding and the neighbor graph.'
    source=tmp_path/'source.h5ad'
    data=ad.AnnData(np.ones((16,12)));data.var['selected']=True;data.write_h5ad(source)
    def native(self, args, stage, matrix, *, direct_input=None):
        import anndata as ad
        matrix = ad.read_h5ad(direct_input['path'] if direct_input else stage / 'input.h5ad')
        calls.append(args)
        matrix.write_h5ad(stage/'result.h5ad')
        return dict(n_cells=matrix.n_obs, n_features=matrix.n_vars, completion='succeeded',versions={'scanpy':'SIMULATED'},implementation=[],native_output_type='NoneType',result_slots=[],measurement='unchanged fixture')
    monkeypatch.setattr(native_matrix.SNAPATAC2,'native',native.__get__(native_matrix.SNAPATAC2))
    class Model:
        model_id='scripted/native-scope'
        def complete(self,*,prompt,response_schema):
            p=json.loads(prompt)
            if 'turn_schema_version' in p:
                self.source, = p['dialogue']['current_turn_sources']
                return json.dumps(dict(turn_schema_version=1,decision=dict(kind='execute_plan',target='run_snapatac2',input_files=[self.source])))
            if 'semantic_prompt_version' in p:
                steps=[]
                for step,fn,parent in [('pca','tl.spectral',None),('graph','pp.knn','pca')]:
                    sources=[dict(target='function_name',source=dict(kind='registered_choice',choice=fn)),
                             dict(target='dataset',source=dict(kind='input',input=self.source) if parent is None
                                  else dict(kind='step_port',step=parent,source_port='dataset'))]
                    steps.append(dict(step_id=step,tool='run_snapatac2',sources=sources,control_dependencies=[]))
                return json.dumps(dict(schema_version=4,decision=dict(kind='plan',steps=steps,
                    products=[dict(name=title, step_id=step['step_id'], product='dataset', use=[])
                              for title,step in zip(('Spectral embedding','Neighbor graph'),steps,strict=True)])))
            raise RuntimeError('Generated prose is outside this simulated qualification')
    profile=PlanningModelProfile('test','scripted','scripted/native-scope');root=tmp_path/'workspace'
    app=InteractiveAgentApplication(root,model_profiles=(profile,),default_profile_id='test',approved_source_roots=(tmp_path,),planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda p:Model()}))
    app.create_session('mixed');local=LocalResourceAdmission(root,approved_source_roots=(tmp_path,))
    record=local.register('data',source,input_type='h5ad',label='data',attribution='simulated')
    group=local.compose_group([record.resource_id],attachment_candidates=True)
    done=app.submit_turn('mixed','first',utterance,expected_generation=0,registered_input=group,parameter_overrides=settings()).to_dict()
    state=app._application.sessions.load('mixed')
    assert len(state.revisions)==1 and len(calls)==2,done
    assert [o.name for o in state.revisions[0].outputs] == ['Spectral embedding', 'Neighbor graph', 'pca · matrix', 'graph · matrix']
    run=app._application.run_store.load(state.turns[-1].run_id)
    assert run.steps[0].resolved_arguments['kwargs']=={'n_comps':8}
    assert run.steps[1].resolved_arguments['kwargs']=={'n_neighbors':12,'use_rep':'X_spectral'}
    assert run.steps[1].resolved_arguments['input_path']==run.steps[0].result['matrix_path']
    explicit = state.interactions[-1].admitted['explicit_settings']
    assert [(v['step_id'],v['argument'],dict(v['value'])) for v in explicit] == [
        (r['step_id'],'kwargs',r['value']) for r in settings()]
    assert app._application.sessions.load('mixed').to_dict()==state.to_dict()


def compile_scoped_functions(tmp_path, *, registered_choice=False, crossed=False):
    from agent.orchestration.semantic_compiler import (SemanticPlanCandidate, SemanticPlanStep,
        SemanticRequestInputSource as Input, SemanticStepOutputSource as Output, SemanticRegisteredChoiceSource as Choice)
    registry=build_default_tool_registry()
    inputs=dict(input_path=str(tmp_path/'source.h5ad'),output_dir=str(tmp_path/'out'),
        run_snapatac2__tl_spectral__function_name='tl.spectral',run_snapatac2__tl_spectral__kwargs={'n_comps':8},
        run_snapatac2__pp_knn__function_name='pp.knn',run_snapatac2__pp_knn__kwargs={'n_neighbors':12,'use_rep':'X_spectral'})
    if not registered_choice:inputs['run_snapatac2__tl_umap__function_name']='tl.umap'
    steps=[]
    for name,fn,parent in [('pca','tl_spectral',None),('graph','pp_knn','pca'),('umap','tl_umap','graph')]:
        sources=[Input('dataset','input_path') if parent is None else Output('dataset',parent,'dataset')]
        sources.append(Choice('function_name','tl.umap') if name=='umap' and registered_choice
            else Input('function_name','run_snapatac2__'+fn+'__function_name'))
        if name!='umap' or crossed:
            sources.append(Input('kwargs','run_snapatac2__'+('pp_knn' if name=='umap' else fn)+'__kwargs'))
        steps.append(SemanticPlanStep(name,'run_snapatac2',tuple(sources)))
    return compile_semantic_plan(AgentRequest('task','PCA, graph, UMAP',inputs),SemanticPlanCandidate(tuple(steps)),
        registry)


@pytest.mark.parametrize('registered_choice',[False,True])
def test_unrequested_native_kwargs_remain_omitted_in_composed_tasks(tmp_path,registered_choice):
    plan=compile_scoped_functions(tmp_path,registered_choice=registered_choice)
    assert plan.steps[0].arguments['kwargs']=={'n_comps':8}
    assert plan.steps[1].arguments['kwargs']=={'n_neighbors':12,'use_rep':'X_spectral'}
    assert plan.steps[2].arguments['function_name']=='tl.umap'
    assert 'kwargs' not in plan.steps[2].arguments
    assert plan.steps[2].arguments['input_path'].step_id=='graph'


def test_explicit_cross_function_request_source_is_rejected(tmp_path):
    from agent.orchestration.semantic_compiler import SemanticPlanCompileError
    with pytest.raises(SemanticPlanCompileError) as rejected:
        compile_scoped_functions(tmp_path,crossed=True)
    assert rejected.value.code=='UNAUTHORIZED_REQUEST_INPUT'
