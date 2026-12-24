"""Grounded native calls share ordinary interpretation, compilation and admission."""
from dataclasses import asdict, replace
import json
import pytest
from agent.application.turn_decisions import _ground_declaration, _scientific_arguments, IntentError
from agent.application.dialogue_execution import _bind_arguments, _check_parameter_plan
from agent.orchestration import build_default_tool_registry, AgentRequest, AgentPlan, PlanStep
from agent.orchestration.semantic_wire_v4 import parse_semantic_wire_v4
from agent.orchestration.semantic_compiler import compile_semantic_plan


def declarations(raw_output=False):
    utterance = 'Run snapatac2.tl.spectral with n_comps=8, then snapatac2.pp.knn with n_neighbors=12 and use_rep="X_spectral".'
    raw=[]
    for fn, member, value in [('tl.spectral','n_comps','8'),('pp.knn','n_neighbors','12')]:
        raw.append(dict(tool='run_snapatac2',argument='function_name',native_function=fn,value=fn,literal=fn,evidence=fn))
        members=[dict(name=member,kind='number',literal=value,evidence=member+'='+value)]
        if fn=='pp.knn':members.append(dict(name='use_rep',kind='string',literal='X_spectral',evidence='use_rep="X_spectral"'))
        raw.append(dict(tool='run_snapatac2',argument='kwargs',native_function=fn,members=members))
    return utterance, raw if raw_output else _scientific_arguments([_ground_declaration(x,utterance) for x in raw])


def test_grounded_functions_preserve_distinct_kwargs_and_reject_substitution():
    registry=build_default_tool_registry();utterance,decl=declarations()
    inputs=_bind_arguments(registry,utterance,{},decl)
    assert inputs['run_snapatac2__tl_spectral__kwargs']=={'n_comps':8}
    assert inputs['run_snapatac2__pp_knn__kwargs']=={'n_neighbors':12,'use_rep':'X_spectral'}
    plan=AgentPlan('test','test','native composition',(
        PlanStep('pca','run_snapatac2',dict(function_name='tl.spectral',kwargs={'n_comps':8})),
        PlanStep('graph','run_snapatac2',dict(function_name='pp.knn',kwargs={'n_neighbors':12,'use_rep':'X_spectral'}))))
    admitted=dict(inputs=inputs,arguments=[asdict(x) for x in decl])
    assert len(_check_parameter_plan(registry,plan,admitted,()))==4
    for change in ({'function_name':'tl.umap'}, {'kwargs':{'n_neighbors':20,'use_rep':'X_spectral'}}):
        step=plan.steps[1]; bad=replace(plan,steps=(plan.steps[0],replace(step,arguments={**step.arguments,**change})))
        with pytest.raises(IntentError):_check_parameter_plan(registry,bad,admitted,())
    assert _scientific_arguments(json.loads(json.dumps(admitted['arguments'])))==decl


def test_scoped_native_sources_compile_with_exact_upstream_h5ad(tmp_path):
    registry=build_default_tool_registry();utterance,decl=declarations()
    inputs=_bind_arguments(registry,utterance,dict(input_path=str(tmp_path/'input.h5ad'),output_dir=str(tmp_path/'out')),decl)
    wire={'schema_version':4,'decision':{'kind':'plan','steps':[
        dict(step_id='pca',tool='run_snapatac2',sources=[dict(target='function_name',kind='input',input='tl.spectral'),dict(target='kwargs',kind='input',input='tl.spectral'),dict(target='dataset',kind='input',input='input_path')],control_dependencies=[]),
        dict(step_id='graph',tool='run_snapatac2',sources=[dict(target='function_name',kind='input',input='pp.knn'),dict(target='kwargs',kind='input',input='pp.knn'),dict(target='dataset',kind='step_port',step='pca',source_port='dataset')],control_dependencies=[])]}}
    candidate=parse_semantic_wire_v4(json.dumps(wire),AgentRequest('test',utterance,inputs),registry)
    plan=compile_semantic_plan(AgentRequest('test',utterance,inputs),candidate,registry)
    _check_parameter_plan(registry,plan,dict(inputs=inputs,arguments=[asdict(x) for x in decl]),())
    assert plan.steps[1].arguments['input_path'].step_id=='pca'


def test_flat_native_members_use_the_same_composed_plan_binding(tmp_path):
    from agent.application.turn_decisions import parse_decision

    registry = build_default_tool_registry()
    utterance = 'Use n_comps=8 for spectral and n_neighbors=12 for the graph.'
    arguments = [
        dict(tool='run_snapatac2', native_function='tl.spectral', argument='n_comps',
             literal='8', evidence='n_comps=8'),
        dict(tool='run_snapatac2', native_function='pp.knn', argument='n_neighbors',
             literal='12', evidence='n_neighbors=12'),
    ]
    payload = dict(turn_schema_version=1, decision=dict(
        kind='execute_plan', target='run_snapatac2', arguments=arguments))
    decision = parse_decision(json.dumps(payload), utterance=utterance)
    inputs = _bind_arguments(registry, utterance, {}, decision.arguments)
    assert inputs == {
        'run_snapatac2__tl_spectral__kwargs': {'n_comps': 8},
        'run_snapatac2__pp_knn__kwargs': {'n_neighbors': 12},
    }
    admitted = dict(inputs=inputs, arguments=[asdict(row) for row in decision.arguments])
    _check_parameter_plan(registry, compile_scoped_functions(tmp_path), admitted, ())


@pytest.mark.parametrize('name,function,value,result', [
    ('min_dist', 'tl.umap', 0.2, 'accepted'),
    ('min_dist', 'pp.neighbors', 0.2, 'invalid_parameter_value'),
    ('unregistered_kwarg', 'tl.umap', 0.2, 'invalid_parameter_value'),
])
def test_flat_native_member_accepts_only_registered_consumers(name, function, value, result):
    from agent.application.turn_decisions import parse_decision

    registry = build_default_tool_registry()
    utterance = f'{name}={value}'
    payload = dict(turn_schema_version=1, decision=dict(kind='execute_plan', target='run_scanpy',
        arguments=[dict(tool='run_scanpy', native_function=function, argument=name,
                        literal=str(value), evidence=utterance)]))
    decision = parse_decision(json.dumps(payload), utterance=utterance)
    if result == 'accepted':
        assert _bind_arguments(registry, utterance, {}, decision.arguments) == {
            'run_scanpy__tl_umap__kwargs': {name: value}}
    else:
        with pytest.raises(IntentError, match=result):
            _bind_arguments(registry, utterance, {}, decision.arguments)


def test_structured_unknown_parameter_uses_the_same_admission_error():
    from agent.application.turn_decisions import ExplicitArgument
    registry = build_default_tool_registry()
    declaration = ExplicitArgument(tool='run_scanpy', native_function='pp.pca',
                                   argument='unregistered_member', value=2)
    with pytest.raises(IntentError, match='invalid_parameter_value') as failure:
        _bind_arguments(registry, '', {}, (declaration,))
    assert failure.value.diagnostic_reason == 'unregistered_parameter'
    assert failure.value.parameters == ('run_scanpy.unregistered_member',)


@pytest.mark.parametrize('repeated_pca', [False, True])
def test_composed_unscoped_members_resolve_individually(tmp_path, repeated_pca):
    from agent.application import preparation_state as records
    from agent.application.session_state import Interaction
    from agent.application.structured_parameters import parameter_projection
    from agent.application.turn_decisions import parse_decision
    from agent.orchestration.active_context import ActivePlanningContext, planning_context
    from agent.orchestration.semantic_compiler import (
        SemanticPlanCandidate, SemanticPlanStep, SemanticRegisteredChoiceSource,
        SemanticRequestInputSource, SemanticStepOutputSource, analyze_candidate,
    )
    from agent.schemas.orchestration import _serialize

    registry = build_default_tool_registry()
    utterance = 'Scale using layer=counts, then run PCA with n_comps=12.'
    payload = dict(turn_schema_version=1, decision=dict(kind='execute_plan', target='run_scanpy',
        arguments=[dict(tool='run_scanpy', argument=name, literal=value, evidence=f'{name}={value}')
                   for name, value in (('layer', 'counts'), ('n_comps', '12'))]))
    decision = parse_decision(json.dumps(payload), utterance=utterance)
    inputs = _bind_arguments(registry, utterance, dict(input_path=str(tmp_path / 'source.h5ad'),
        output_dir=str(tmp_path / 'out')), decision.arguments)
    admitted = dict(kind='execute', tool='run_scanpy', inputs=inputs,
                    arguments=[asdict(item) for item in decision.arguments])
    first = Interaction('first', utterance, None, 0, {}, admitted=admitted)
    methods = [('scale', 'pp.scale'), ('pca', 'pp.pca')]
    if repeated_pca:
        methods.append(('other_pca', 'pp.pca'))
    candidate = SemanticPlanCandidate(tuple(SemanticPlanStep(step, 'run_scanpy', (
        SemanticRegisteredChoiceSource('function_name', function),
        SemanticRequestInputSource('output_dir', 'output_dir'),
        SemanticRequestInputSource('dataset', 'input_path') if step == 'scale'
        else SemanticStepOutputSource('dataset', 'scale', 'dataset'))) for step, function in methods))
    request = AgentRequest('composed', utterance, inputs)

    def analyze(interactions, current):
        settings, _ = parameter_projection(current.admitted, interactions, registry, interaction=current)
        scope = ActivePlanningContext('session', None, 0, (), task={'parameter_overrides': settings})
        with planning_context(scope):
            return analyze_candidate(request, candidate, registry)

    analysis = analyze((first,), first)
    if repeated_pca:
        assert analysis.disposition.value == 'NEEDS_INPUT', analysis.error
        requirement, = analysis.requirements
        assert requirement.member == 'n_comps' and requirement.choices == ('pca', 'other_pca')
        task = records.start('session', first, utterance, candidate=candidate)
        first = replace(first, preparation=task, admitted=dict(admitted,
            preparation_result=records.question(task, first, analysis.requirements)))
        answer = replace(first, turn_id='answer', admitted=None, preparation=None)
        answered = records.record_answers(first, answer, {requirement.requirement_id: 'other_pca'},
                                          provenance='exact_submission')
        continuation = records.continued_admission((first,), answered, 'continued')
        answer = replace(answer, preparation=answered, admitted=continuation)
        assert continuation['arguments'] == _serialize(admitted['arguments'])
        analysis = analyze((first, answer), answer)
    assert analysis.disposition.value == 'COMPLETE', analysis.error
    kwargs = {step.step_id: step.arguments.get('kwargs', {}) for step in analysis.operations}
    assert kwargs['scale'] == {'layer': 'counts'}
    if repeated_pca:
        assert kwargs['pca'] == {} and kwargs['other_pca'] == {'n_comps': 12}
    else:
        assert kwargs['pca'] == {'n_comps': 12}


def test_unscoped_native_member_resolves_after_method_selection(tmp_path):
    from agent.application.turn_decisions import parse_decision
    from agent.orchestration.active_context import ActivePlanningContext, planning_context
    from agent.orchestration.native_parameters import bind_structured_parameters
    from agent.orchestration.semantic_compiler import (
        SemanticPlanCandidate, SemanticPlanStep, SemanticRegisteredChoiceSource, SemanticRequestInputSource,
        analyze_candidate,
    )

    registry = build_default_tool_registry()
    utterance = 'Use random_state=11.'
    payload = dict(turn_schema_version=1, decision=dict(kind='execute_plan', target='run_scanpy',
        arguments=[dict(tool='run_scanpy', argument='random_state', native_function=None,
                        literal='11', evidence='random_state=11')]))
    decision = parse_decision(json.dumps(payload), utterance=utterance)
    inputs = _bind_arguments(registry, utterance, {}, decision.arguments)
    assert inputs == {'kwargs': {'random_state': 11}}
    rows = [dict(tool='run_scanpy', argument='kwargs', value=inputs['kwargs'])]
    operations = dict(scale=('run_scanpy', dict(function_name='pp.scale')),
                      layout=('run_scanpy', dict(function_name='tl.umap')))
    bound, _, ambiguous = bind_structured_parameters(operations, rows, registry, inputs)
    assert not ambiguous and 'kwargs' not in bound['scale'][1]
    assert bound['layout'][1]['kwargs'] == {'random_state': 11}
    operations['other_layout'] = operations['layout']
    pending, _, ambiguous = bind_structured_parameters(operations, rows, registry, inputs)
    assert ambiguous and pending == operations
    candidate = SemanticPlanCandidate(tuple(SemanticPlanStep(step, 'run_scanpy', (
        SemanticRegisteredChoiceSource('function_name', 'tl.umap'),
        SemanticRequestInputSource('dataset', 'input_path'),
        SemanticRequestInputSource('output_dir', 'output_dir')))
        for step in ('layout', 'other_layout')))
    request = AgentRequest('scope-request', utterance, dict(inputs,
        input_path=str(tmp_path / 'source.h5ad'), output_dir=str(tmp_path / 'out')))
    context = ActivePlanningContext('scope-session', None, 0, (), task={
        'parameter_overrides': [dict(rows[0], input_name='kwargs')]})
    with planning_context(context):
        analysis = analyze_candidate(request, candidate, registry)
    assert analysis.disposition.value == 'NEEDS_INPUT'
    scope, = [requirement for requirement in analysis.requirements if requirement.kind == 'scope']
    assert scope.member == 'random_state' and scope.choices == ('layout', 'other_layout')


def test_task_function_choice_is_registry_owned_and_explicit_function_is_protected(tmp_path):
    from agent.orchestration.semantic_compiler import SemanticPlanCandidate, SemanticPlanStep, SemanticRegisteredChoiceSource
    registry=build_default_tool_registry()
    candidate=SemanticPlanCandidate((SemanticPlanStep('pca','run_snapatac2',(SemanticRegisteredChoiceSource('function_name','tl.spectral'),)),))
    inputs=dict(input_path=str(tmp_path/'source.h5ad'),output_dir=str(tmp_path/'out'))
    plan=compile_semantic_plan(AgentRequest('task','Use Scanpy for PCA',inputs),candidate,registry)
    assert plan.steps[0].arguments['function_name']=='tl.spectral'
    with pytest.raises(ValueError):
        compile_semantic_plan(AgentRequest('task','Run neighbors',dict(inputs,function_name='pp.knn')),candidate,registry)


def test_native_declarations_survive_persisted_record_and_reject_fanout():
    from types import SimpleNamespace
    from agent.application.dialogue_execution import _validate_argument_record
    from agent.application.session_state import digest
    registry=build_default_tool_registry();utterance,decl=declarations()
    inputs=_bind_arguments(registry,utterance,{},decl)
    admitted=dict(kind='execute',operation='plan',inputs=inputs,arguments=[asdict(d) for d in decl],arguments_received_inputs_sha256=digest({}))
    record=SimpleNamespace(utterance=utterance,submission=None,admitted=admitted,preparation=None)
    _validate_argument_record(record)
    plan=AgentPlan('test','test','fanout',tuple(PlanStep(name,'run_snapatac2',dict(function_name=fn,kwargs=kw)) for name,fn,kw in [
        ('pca','tl.spectral',{'n_comps':8}),('graph','pp.knn',{'n_neighbors':12,'use_rep':'X_spectral'}),
        ('extra','tl.umap',{'n_comps':8})]))
    with pytest.raises(IntentError):_check_parameter_plan(registry,plan,admitted,())
    inputs['run_snapatac2__tl_spectral__kwargs']={'n_comps':9}
    with pytest.raises(ValueError):_validate_argument_record(record)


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
    utterance,raw=declarations(True);calls=[]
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
                return json.dumps(dict(turn_schema_version=1,decision=dict(kind='execute_plan',target='run_snapatac2',arguments=raw,roles=[dict(tool='run_snapatac2',port='dataset',source='source.0')])))
            if 'schema_version' in response_schema.get('properties',{}):
                steps=[]
                for step,fn,parent in [('pca','tl.spectral',None),('graph','pp.knn','pca')]:
                    sources=[dict(target=k,kind='input',input=fn) for k in ('function_name','kwargs')]
                    sources.append(dict(target='dataset',kind='input',input='input_path') if parent is None else dict(target='dataset',kind='step_port',step=parent,source_port='dataset'))
                    steps.append(dict(step_id=step,tool='run_snapatac2',sources=sources,control_dependencies=[]))
                return json.dumps(dict(schema_version=4,decision=dict(kind='plan',steps=steps,retain=[],
                    products=[dict(name=title, step_id=step['step_id'], product='dataset', use=[])
                              for title,step in zip(('Spectral embedding','Neighbor graph'),steps,strict=True)])))
            raise RuntimeError('Generated prose is outside this simulated qualification')
    profile=PlanningModelProfile('test','scripted','scripted/native-scope');root=tmp_path/'workspace'
    app=InteractiveAgentApplication(root,model_profiles=(profile,),default_profile_id='test',approved_source_roots=(tmp_path,),planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda p:Model()}))
    app.create_session('mixed');local=LocalResourceAdmission(root,approved_source_roots=(tmp_path,))
    record=local.register('data',source,input_type='h5ad',label='data',attribution='simulated')
    group=local.compose_group([record.resource_id],attachment_candidates=True)
    done=app.submit_turn('mixed','first',utterance,expected_generation=0,registered_input=group).to_dict()
    state=app._application.sessions.load('mixed')
    assert len(state.revisions)==1 and len(calls)==2,done
    assert [o.name for o in state.revisions[0].outputs] == ['Spectral embedding', 'Neighbor graph']
    run=app._application.run_store.load(state.turns[-1].run_id)
    assert run.steps[0].resolved_arguments['kwargs']=={'n_comps':8}
    assert run.steps[1].resolved_arguments['kwargs']=={'n_neighbors':12,'use_rep':'X_spectral'}
    assert run.steps[1].resolved_arguments['input_path']==run.steps[0].result['matrix_path']
    from agent.application.dialogue_evidence import _explicit_user_parameter_facts, _Unavailable
    run = run.to_run_result()
    for step, planned in zip(run.steps, run.plan.steps):
        facts = _explicit_user_parameter_facts(app._application.sessions, state, run, step, planned)
        assert facts and facts[0].value['parameters'] == {
            'function_name': 'explicit_user_instruction', 'kwargs': 'explicit_user_instruction'}
    # Accepted execution values cannot substitute for the exact user declaration.
    step = run.steps[1]
    changed = replace(step, resolved_arguments={**step.resolved_arguments, 'kwargs': {'n_neighbors': 13}})
    with pytest.raises(_Unavailable):
        _explicit_user_parameter_facts(app._application.sessions, state, run, changed, run.plan.steps[1])
    assert app._application.sessions.load('mixed').to_dict()==state.to_dict()


def test_upload_guard_rejects_literal_substitution_and_changed_upload(tmp_path):
    import anndata as ad
    import numpy as np
    from agent.application.local_resources import LocalResourceAdmission,ResourceAdmissionError
    path=tmp_path/'input.h5ad';ad.AnnData(np.ones((2,3))).write_h5ad(path)
    owner=LocalResourceAdmission(tmp_path/'workspace',approved_source_roots=(tmp_path,))
    entry=owner.register('data',path,input_type='h5ad',label='data',attribution='fixture')
    group=owner.compose_group([entry.resource_id],attachment_candidates=True)
    binding=owner.bind_group(group,[dict(tool='run_snapatac2',port='dataset',source='source.0')],verify_source=True)
    submission=dict(registered_input=binding.attribution(),execution_inputs=dict(binding.execution_inputs))
    args=dict(input_path=str(path),function_name='tl.spectral')
    step=PlanStep('pca','run_snapatac2',args)
    owner.validate_group_consumer(submission,step,args)
    other=dict(args,input_path=str(tmp_path/'other.h5ad'))
    with pytest.raises(ResourceAdmissionError):owner.validate_group_consumer(submission,PlanStep('bad','run_snapatac2',other),other)
    path.write_bytes(b'changed upload')
    with pytest.raises(ResourceAdmissionError):owner.validate_group_consumer(submission,step,args)


@pytest.mark.parametrize('tool,function', [('run_snapatac2','pp.knn'),('run_signac','Jaccard')])
def test_original_choice_literal_outranks_model_value_without_inventing_a_choice(tool,function):
    registry=build_default_tool_registry()
    text=f'Run {function}.'
    raw=dict(tool=tool,argument='function_name',native_function=function,literal=function,evidence=function)
    invalid=_scientific_arguments([_ground_declaration(raw,text)])
    with pytest.raises(IntentError) as rejected:
        _bind_arguments(registry,text,{},invalid)
    assert rejected.value.diagnostic_reason=='parameter_form_mismatch'
    assert rejected.value.operand=='parameter.form'
    valid=_scientific_arguments([_ground_declaration(dict(raw,value=function),text)])
    from agent.orchestration.native_parameters import input_name
    assert _bind_arguments(registry,text,{},valid)=={input_name(tool,function,'function_name'):function}
    other=next(fn for fn in registry.get(tool).required_arguments['function_name'].choices if fn!=function)
    wrong=_scientific_arguments([_ground_declaration(dict(raw,value=other),text)])
    assert _bind_arguments(registry,text,{},wrong)=={input_name(tool,function,'function_name'):function}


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


def test_prerequisite_projection_preserves_scopes_and_never_mutates_request():
    from agent.orchestration.native_parameters import prerequisite_inputs
    tool=build_default_tool_registry().get('run_snapatac2')
    inputs={'input_path':'original.h5ad','run_snapatac2__tl_spectral__function_name':'tl.spectral',
            'run_snapatac2__tl_spectral__kwargs':{'n_comps':8}}
    projected=prerequisite_inputs(tool,inputs)
    assert projected['function_name']=='tl.spectral' and projected['kwargs']=={'n_comps':8}
    assert 'function_name' not in inputs and 'kwargs' not in inputs
    assert prerequisite_inputs(tool,dict(inputs,run_snapatac2__tl_umap__function_name='tl.umap')) is None
    assert prerequisite_inputs(tool,dict(inputs,function_name='tl.umap')) is None
    assert prerequisite_inputs(tool,dict(inputs,kwargs={'n_comps':9})) is None
    ordinary={'input_path':'original.h5ad','kwargs':{'n_comps':8}}
    assert prerequisite_inputs(tool,ordinary)==ordinary
    from agent.application.dialogue_execution import _read_requested_parameters, _missing_parameter_inputs
    from agent.application.structured_parameters import parameter_slots, missing_slots
    registry=build_default_tool_registry()
    admitted={'tool':tool.name,'inputs':inputs}
    assert _missing_parameter_inputs(registry,tool.name,['kwargs'],inputs)==[]
    assert missing_slots(registry,parameter_slots(registry,tool.name,['kwargs']),inputs)==[]
    # The earlier false question remains readable, not new question authority.
    assert _read_requested_parameters(registry,admitted,['kwargs'])==['kwargs']


def test_function_scope_is_distinct_from_direct_original_source_scope(tmp_path):
    from dataclasses import asdict
    from agent.application.turn_decisions import _scientific_arguments, _ground_declaration
    plan=compile_scoped_functions(tmp_path)
    registry=build_default_tool_registry()
    utterance='Use 8 PCA components then 12 neighbors from X_spectral.'
    raw=[dict(tool='run_snapatac2',argument='kwargs',native_function='tl.spectral',source='source.0',port='dataset',
        members=[dict(name='n_comps',kind='number',literal='8',evidence='8 PCA components')]),
        dict(tool='run_snapatac2',argument='kwargs',native_function='pp.knn',members=[
            dict(name='n_neighbors',kind='number',literal='12',evidence='12 neighbors'),
            dict(name='use_rep',kind='string',literal='X_spectral',evidence='from X_spectral')])]
    declarations=_scientific_arguments([_ground_declaration(x,utterance) for x in raw])
    admitted=dict(inputs=_bind_arguments(registry,utterance,{},declarations),arguments=[asdict(d) for d in declarations],
        registered_input=dict(members=[dict(source_path=str(tmp_path/'source.h5ad'))]),
        roles=[dict(tool='run_snapatac2',port='dataset',source='source.0')])
    _check_parameter_plan(registry,plan,admitted,())
    # Downstream native output is not the exact original file even with shared ancestry.
    crossed={**admitted,'arguments':[admitted['arguments'][0],dict(admitted['arguments'][1],source='source.0',port='dataset')]}
    with pytest.raises(IntentError):_check_parameter_plan(registry,plan,crossed,())


def test_shared_native_scope_guard_preserves_defaults_and_independent_explicit_values(monkeypatch):
    from agent.orchestration.native_parameters import bind_structured_parameters
    from agent.application.structured_parameters import assert_parameter_projection
    registry=build_default_tool_registry()
    row=dict(tool='run_snapatac2',step_id='spectral',native_function='tl.spectral',argument='kwargs',value=dict(n_comps=8))
    # Controlled owner metadata from a real callable signature; no native science.
    from agent.tools.analysis.native_callable_worker import signature_metadata
    import sys
    from agent.tools.analysis import native_matrix
    def umap(adata,n_comps=2):pass
    monkeypatch.setenv('AGENT_SNAPATAC2_PYTHON', sys.executable)
    monkeypatch.setattr('agent.tools.analysis.native_callable.parameter_metadata',
                        lambda package, fn: signature_metadata(umap) if fn == 'tl.umap' else {})
    native=registry.get('run_snapatac2').native_functions
    default=native.parameter_metadata('tl.umap')['n_comps']['default_when_omitted']
    assert default!=8
    selected=dict(spectral=('run_snapatac2',dict(function_name='tl.spectral',kwargs=dict(n_comps=8))),
        umap=('run_snapatac2',dict(function_name='tl.umap')))
    def check(values,rows=(row,)):
        bound,_,ambiguous=bind_structured_parameters(values,rows,registry,{})
        assert not ambiguous
        plan=AgentPlan('p','r','scope-test',tuple(PlanStep(s,t,a) for s,(t,a) in bound.items()))
        assert_parameter_projection(plan,rows,registry,dict(inputs={}))
        return plan
    check(selected)
    for value in (default,3,8):
        candidate={**selected,'umap':('run_snapatac2',dict(function_name='tl.umap',kwargs=dict(n_comps=value)))}
        if value==default:check(candidate)
        else:
            with pytest.raises(IntentError):check(candidate)
        independent=dict(row,step_id='umap',native_function='tl.umap',value=dict(n_comps=value))
        check(candidate,(row,independent))
    # The same member name in a different package grants no cross-package scope.
    check({**selected,'other':('run_scanpy',dict(function_name='pp.pca',kwargs=dict(n_comps=8)))})

    monkeypatch.setattr('agent.tools.analysis.native_callable.parameter_metadata', lambda *args: {})
    assert 'n_comps' not in native.parameter_metadata('tl.umap')
    check(selected)
    with pytest.raises(IntentError):
        check({**selected,'umap':('run_snapatac2',dict(function_name='tl.umap',kwargs=dict(n_comps=default)))})


def test_scope_guard_respects_only_owner_registered_planned_group_bindings(monkeypatch):
    """Symbolic guarantees only; fake accepted ancestor is never observed/admitted."""
    import sys
    from agent.tools.analysis import native_matrix
    from agent.application.structured_parameters import assert_parameter_projection
    def check_projection(steps, settings):
        plan = AgentPlan('p', 'r', 'binding', tuple(replace(s, depends_on=tuple(
            v.step_id for v in s.arguments.values() if isinstance(v, StepOutputRef))) for s in steps))
        assert_parameter_projection(plan, settings, registry, {})
    from agent.schemas import StepOutputRef,PriorOutputRef,PriorOutputBinding
    monkeypatch.setenv('AGENT_SCANPY_PYTHON',sys.executable)
    monkeypatch.setattr('agent.tools.analysis.native_callable.parameter_metadata',lambda *a:dict(groupby=dict(required=True,types=['str'])))
    registry=build_default_tool_registry()
    binding=PriorOutputBinding('unobserved','source','inspect_scATAC','dataset','raw_scatac_dataset.v1','a'*64,'b'*64,'c'*64,'accepted-file.v1')
    ancestor=PriorOutputRef(binding,'input_path')
    producer=PlanStep('group','run_scanpy',dict(input_path=ancestor,function_name='tl.leiden',kwargs=dict(key_added='generated')))
    first=PlanStep('first','run_scanpy',dict(function_name='tl.rank_genes_groups',kwargs=dict(groupby='explicit')))
    second=PlanStep('second','run_scanpy',dict(input_path=StepOutputRef('group','matrix_path'),function_name='tl.rank_genes_groups',kwargs=dict(groupby='generated')))
    row=dict(tool='run_scanpy',step_id='first',native_function='tl.rank_genes_groups',argument='kwargs',value=dict(groupby='explicit'))
    def check(p=producer,s=second,rows=(row,)):
        check_projection((p,first,s),rows)
    check()
    retained=PlanStep('retained','run_scanpy',dict(input_path=StepOutputRef('group','matrix_path'),function_name='pp.log1p'))
    check_projection((producer,retained,first,replace(second,arguments={**second.arguments,'input_path':StepOutputRef('retained','matrix_path')})),(row,))
    for source in ('/existing-file.h5ad',ancestor):
        with pytest.raises(IntentError):check(s=replace(second,arguments={**second.arguments,'input_path':source}))
    with pytest.raises(IntentError):check(s=replace(second,arguments={**second.arguments,'kwargs':dict(groupby='wrong')}))
    for p in [replace(producer,arguments=dict(input_path=ancestor,function_name='pp.log1p')),
              replace(producer,tool_name='inspect_scATAC',arguments=dict(path=ancestor))]:
        with pytest.raises(IntentError):check(p=p)
    snap=replace(producer,tool_name='run_snapatac2',arguments=dict(input_path=ancestor,function_name='tl.leiden',kwargs=dict(key_added='generated')))
    check(p=snap)  # Compatible registered producer, no package priority.
    with pytest.raises(IntentError):check(p=replace(snap,arguments={**snap.arguments,'kwargs':dict(key_added='generated',inplace=False)}))
    custom=replace(second,arguments={**second.arguments,'kwargs':dict(groupby='custom')})
    check(s=custom,rows=(row,dict(row,step_id='second',value=dict(groupby='custom'))))
