"""SPP-1I current-context schema and clarification continuity, no native science."""
from tests.argument_examples import literal_values
from copy import deepcopy
import json
from pathlib import Path

import pytest

from agent.application.turn_decisions import decision_schema, interpret, _interpretation_public
from test_interpretation_protocol import context, execute, registry, accepts


def wire(value):
    return dict(turn_schema_version=1, decision=value)


def valid(schema, value):
    return accepts(schema, wire(value))


def strict_structure(schema):
    counts = dict(properties=0, enums=0, strings=0)
    def visit(node):
        if isinstance(node, dict):
            if '$ref' in node:
                assert node['$ref'].rsplit('/',1)[-1] in schema['$defs']
            if node.get('type') == 'object':
                assert node['additionalProperties'] is False
                assert set(node['required']) == set(node['properties'])
                counts['properties'] += len(node['properties'])
                counts['strings'] += sum(map(len,node['properties']))
            if 'enum' in node:
                assert node['enum'] and len(node['enum']) == len(set(node['enum']))
                counts['enums'] += len(node['enum'])
                counts['strings'] += sum(len(str(v)) for v in node['enum'])
            if 'anyOf' in node:
                assert node['anyOf']
            assert not {'allOf','not','if','then','else','dependentRequired','patternProperties'} & node.keys()
            for value in node.values(): visit(value)
        elif isinstance(node,list):
            for value in node: visit(value)
    visit(schema)
    def depth(node, level=0):
        if isinstance(node, dict):
            if '$ref' in node: return depth(schema['$defs'][node['$ref'].rsplit('/',1)[-1]],level)
            next_level = level + (node.get('type') in ('object','array'))
            return max([next_level]+[depth(v,next_level) for k,v in node.items() if k != '$defs'])
        if isinstance(node,list): return max([level]+[depth(v,level) for v in node])
        return level
    counts['depth'] = depth(schema)
    assert counts['properties'] <= 5000 and counts['enums'] <= 1000
    assert counts['strings'] + sum(map(len,schema['$defs'])) <= 120000
    assert counts['depth'] <= 10
    return counts


@pytest.mark.parametrize('sources', [0,1,2,16])
@pytest.mark.parametrize('shape', ['plain','parameters','resources','results'])
def test_current_schema_strict_validity_and_empty_offer_branches(registry,sources,shape):
    public=context(registry,sources)
    d=public['dialogue']
    if shape=='parameters':
        d['pending_prerequisite']=dict(handle='@parameters',field='parameters',tool='run_scanpy',
            missing=[dict(tool_name='run_scanpy',native_function='pp.scale',argument='kwargs',member='max_value',step_id='scale'),
                     dict(tool_name='run_scanpy',native_function='pp.scale',argument='count_slot',member=None,step_id='scale')])
    if shape=='resources':
        d['pending_prerequisite']=dict(handle='@resources',field='resources',tool='run_scanpy',
            choices=[dict(handle=f'spp.{i}',label=f'Choice {i}') for i in range(128)])
    if shape=='results':
        d['result_groups']=[dict(handle='g0',tool='run_scanpy',subjects=dict(candidates=[dict(id='branch.1',references=['branch.1','cluster branch.1'])]))]
    if shape=='resources':
        d['current_task']=dict(task_id='task', operations=[dict(step_id='scale', tool_name='run_scanpy', status='pending')],
                               choices=d.pop('pending_prerequisite')['choices'])
    schema=decision_schema(public,utterance='Explore these data.')
    strict_structure(schema)
    assert valid(schema,dict(kind='clarify',reason='ambiguous_subject',choices=[]))
    assert not valid(schema,dict(kind='clarify',reason='ambiguous_parameter',choices=['plausible.parameter']))
    assert valid(schema,dict(kind='clarify',reason='ambiguous_parameter',choices=['run_scanpy.kwargs']))==(shape=='parameters')
    selected = dict(kind='set_arguments',task_id='task',step_id='scale',tool='run_scanpy',choice='spp.127',evidence='Choice 127')
    assert valid(schema,selected) == (shape=='resources')
    assert not valid(schema,dict(selected, choice='spp.stale'))
    if shape=='plain':
        kinds={v['properties']['kind']['enum'][0] for v in schema['properties']['decision']['anyOf']}
        assert not {'answer_parameters','answer_roles','answer_resources','execute_candidate','navigate','set_arguments'} & kinds
    if shape=='results':
        target=schema['$defs']['target']
        assert accepts(target,dict(output='g0',subject='cluster branch.1'),schema)


def test_explicit_scale_function_member_schema_and_grounding(registry):
    text='Run run_scanpy pp.scale with max_value=4.'
    public=context(registry)
    from test_interpreter_contract_consolidation import scoped
    value=scoped(public,[
        dict(tool='run_scanpy',argument='function_name',native_function='pp.scale',value='pp.scale',literal='pp.scale',evidence='pp.scale'),
        dict(tool='run_scanpy',argument='kwargs',native_function='pp.scale',members=[dict(name='max_value',kind='number',literal='4',evidence='max_value=4')])])
    schema=decision_schema(public,utterance=text)
    assert valid(schema,value)
    changed=deepcopy(value)
    changed['arguments'][1]['tool']='fake'
    assert not valid(schema,changed)
    from agent.application.turn_decisions import IntentError
    for key in ('argument', 'member', 'native_function'):
        changed=deepcopy(value)
        row=changed['arguments'][1]
        if key == 'native_function':
            row[key]='pp.fabricated'
        elif key == 'member':
            row['members'][0]['name']='invented'
        else:
            row['argument']='made_up'
        from agent.application.scientific_task import _apply_settings
        from agent.orchestration.semantic_compiler import SemanticPlanCompileError
        from types import SimpleNamespace
        from dataclasses import asdict
        with pytest.raises((IntentError, SemanticPlanCompileError)):
            proposal=interpret(type('Model',(),{'complete':lambda self,**kw: json.dumps(wire(changed))})(),text,public)
            op=dict(tool_name='run_scanpy',sources=[dict(kind='SemanticRegisteredChoiceSource',target_port='function_name',choice='pp.scale')])
            _apply_settings(SimpleNamespace(utterance=text,turn_id='edit',snapshot={}),
                dict(argument_step='method',arguments=[asdict(i) for i in proposal.arguments]),registry,{'method':op})
    changed=deepcopy(value);changed['step_id']='unknown'
    assert not valid(schema,changed)
    class Model:
        def complete(self,**kwargs):
            assert kwargs['response_schema']==schema
            return json.dumps(wire(value))
    decision=interpret(Model(),text,public)
    assert literal_values(registry,text,{},decision.arguments)['run_scanpy__pp_scale__kwargs']=={'max_value':4}


def test_registry_method_names_expand_without_package_rank(registry):
    public=context(registry)
    d=_interpretation_public(public,'Use PCA with n_comps=10.')['dialogue']['capabilities']
    for tool, metadata in public['dialogue']['capabilities'].items():
        for function in metadata.get('functions',{}):
            if function.rsplit('.',1)[-1].lower()=='pca':
                assert function in d[tool]['functions'] and 'parameters' not in d[tool]
    assert set(d)==set(registry.planning_names)
    for word in ('epizoo','archr','chromvar','cicero','macs3','monalisa'):
        assert any(word in tool.lower() for tool in d)
    assert public==context(registry)


@pytest.mark.parametrize('invalid_middle',[False,True])
@pytest.mark.parametrize('unrelated',[False,True])
@pytest.mark.parametrize('scoped_reply',[False,True])
def test_ordinary_clarification_upload_precise_command_and_replay(tmp_path,invalid_middle,unrelated,scoped_reply):
    import anndata as ad
    import numpy as np
    from agent.application import InteractiveAgentApplication, ResearchAgentApplication
    from agent.orchestration import PlanningModelProfile,build_default_tool_registry
    from agent.providers import PlanningModelFactoryRegistry
    from test_human_epizoo_mapping import WithholdScience
    from test_response_contracts import OutcomeModel
    calls=[]; schemas=[]
    outcome=OutcomeModel('请说明希望执行的具体操作。尚未开始分析。')
    class Model:
        model_id='offline-interpreter-contract'
        def complete(self,*,prompt,response_schema):
            data=json.loads(prompt);calls.append(data)
            if 'turn_schema_version' in data:
                schemas.append(response_schema)
                if data['utterance']=='开始一个无关的新任务：为另一个查询文件转移标签，我稍后上传参考和查询文件。':
                    value=execute([],target='transfer_cell_labels', input_files=[])
                elif data['utterance'] in ('请检查上传的数据结构。','只做前一步，后面的暂缓。'):
                    value=execute([],target='inspect_scATAC',input_files=['source.' + source.resource_id])
                elif invalid_middle and 'H5AD' in data['utterance']:
                    value=dict(kind='clarify',reason='ambiguous_parameter',choices=['run_scanpy.kwargs'])
                else:
                    value=dict(kind='clarify',reason='ambiguous_subject',choices=[])
                return json.dumps(wire(value))
            if 'semantic_prompt_version' in data:
                if unrelated:
                    assert data['user_request']=='开始一个无关的新任务：为另一个查询文件转移标签，我稍后上传参考和查询文件。'
                    return json.dumps(dict(schema_version=4,decision=dict(kind='plan',
                    products=[dict(name='transfer',step_id='transfer',product='annotation',use=[])],steps=[dict(
                        step_id='transfer',tool='transfer_cell_labels',sources=[],control_dependencies=[])])))
                remembered=data['research_context']['task']['ordinary_clarification']
                assert remembered[0]['utterance']==original.utterance
                assert remembered[0]['question']==first.response.text
                assert 'ordinary_clarification' in ' '.join(data['instructions'])
                return json.dumps(dict(schema_version=4,decision=dict(kind='plan',
                    products=[dict(name='inspect',step_id='inspect',product='dataset',use=[])],steps=[dict(step_id='inspect',tool='inspect_scATAC',control_dependencies=[],sources=[dict(target='dataset',source=dict(kind='input',input='source.' + source.resource_id))])])))
            return outcome.complete(prompt=prompt,response_schema=response_schema)
    r=build_default_tool_registry();executor=WithholdScience(r);model=Model()
    app=InteractiveAgentApplication(tmp_path/'workspace',registry=r,executor=executor,
        model_profiles=(PlanningModelProfile('offline','scripted',model.model_id),),default_profile_id='offline',
        approved_source_roots=(tmp_path,),planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda _:model}))
    app.create_session('session')
    objective=('先检查数据结构，然后做预处理；预处理方法我还没确定。' if scoped_reply else '我有一个单细胞数据，想先做一下简单的处理，后面还要继续分析。')
    first=app.submit_turn('session','first',objective,expected_generation=0)
    state=app._application.sessions.load('session');original=state.interactions[0]
    assert first.status=='clarification' and original.preparation is None and not state.turns
    path=tmp_path/'counts.h5ad';ad.AnnData(np.ones((3,4))).write_h5ad(path);raw=path.read_bytes()
    source=app.resources.register('counts',path,input_type='h5ad',session_id='session',label='Counts',attribution='Fixture')
    group=app.resources.compose_group([source.resource_id],attachment_candidates=True)
    second=app.submit_turn('session','second','我上传的是 H5AD，里面是一个小的单细胞矩阵。先帮我做预处理就行。',expected_generation=0,registered_input=group,attachment_ids=[source.resource_id])
    state=app._application.sessions.load('session');saved=state.interactions
    assert state.interactions[0]==original and not state.turns and not state.revisions
    assert all(i.preparation is None for i in state.interactions)
    prompts=[p for p in calls if 'turn_schema_version' in p]
    d=prompts[1]['dialogue']
    assert d['predecessor'] is None
    assert d['ordinary_clarification']==[dict(turn_id='first',utterance=original.utterance,question=first.response.text)]
    assert d['selected_sources'][0]['source']=='source.' + source.resource_id
    assert not valid(schemas[1],dict(kind='clarify',reason='ambiguous_parameter',choices=['run_scanpy.kwargs']))
    if invalid_middle:
        assert second.error.code=='INTERACTIVE_INTENT_BINDING_INVALID'
        assert second.response.text=='INTERACTIVE_INTENT_BINDING_INVALID'
        assert not app._application.sessions.load('session').turns
    else: assert second.status=='clarification'
    command=('开始一个无关的新任务：为另一个查询文件转移标签，我稍后上传参考和查询文件。' if unrelated else '只做前一步，后面的暂缓。' if scoped_reply else '请检查上传的数据结构。')
    last=app.submit_turn('session','precise',command,expected_generation=0)
    if unrelated:
        state=app._application.sessions.load('session')
        assert last.status=='clarification',last.to_dict()
        assert state.interactions[:2]==saved and not state.turns and not executor.plans
        current=state.interactions[-1]
        assert state.current_task['objective']==command
        assert not current.admitted.get('roles', ()) and not current.admitted.get('arguments', ())
        assert 'input_path' not in current.admitted['inputs']
        assert current.preparation['task_id'] is not None
        assert {r['port'] for r in current.preparation['requirements']} >= {'reference_dataset','query_dataset'}
        assert sum('semantic_prompt_version' in p for p in calls)==1
        return
    assert last.error.code=='TEST_SCIENCE_WITHHELD',last.to_dict()
    state=app._application.sessions.load('session')
    assert state.interactions[:2]==saved and path.read_bytes()==raw
    assert len(executor.plans)==1 and executor.plans[0].steps[0].arguments['path']==str(path)
    assert sum('semantic_prompt_version' in p for p in calls)==1
    assert sum(i.preparation is not None for i in state.interactions)==1
    task=state.current_task
    assert task['objective']==command
    assert state.interactions[0].utterance == original.utterance
    assert ResearchAgentApplication(app._application.workspace_root).sessions.load('session')==state
    count=len(calls)
    assert app.submit_turn('session','precise',command,expected_generation=0)==last
    assert len(calls)==count


def test_ordinary_context_does_not_cross_other_activity_or_supply_authority():
    from types import SimpleNamespace as N
    from agent.application.turn_context import ordinary_clarification
    def item(turn,previous,kind='clarify'):
        return N(turn_id=turn,utterance='prior objective',preparation=None,prerequisite=None,
            admitted=dict(kind=kind,reason='ambiguous_subject'),status='clarification' if kind=='clarify' else 'answered',
            presentation=dict(text='actual question'),snapshot=dict(dialogue=dict(context=dict(previous_turn_id=previous))))
    state=N(interactions=[item('old',None),item('new','old','answer')])
    captured=dict(dialogue=dict(context=dict(previous_turn_id='new')))
    assert ordinary_clarification(captured,state)==[]
    captured['dialogue']['context']['previous_turn_id']='old'
    result=ordinary_clarification(captured,state)
    assert set(result[0])=={'turn_id','utterance','question'}
    assert not {'source','roles','arguments','task','candidate','predecessor'} & result[0].keys()


def test_many_exact_subjects_keep_membership_without_enum_overflow(registry):
    public=context(registry)
    public['dialogue']['result_groups']=[dict(handle=f'g{i}',tool='run_scanpy',subjects=dict(candidates=[
        dict(id=f'branch.{i}.{j}',references=[f'branch.{i}.{j}',f'cluster branch.{i}.{j}']) for j in range(32)])) for i in range(20)]
    schema=decision_schema(public)
    strict_structure(schema)
    target=schema['$defs']['target']
    assert accepts(target,dict(output='g19',subject='cluster branch.19.31'),schema)
    for bad in ('branch.20.0','cluster branch.19.31\n','prefix branch.19.31'):
        assert not accepts(target,dict(output='g19',subject=bad),schema)


def test_guidance_predecessor_without_scientific_target_is_valid(registry):
    public=context(registry)
    public['dialogue']['predecessor']=dict(target=None,previous=None,focus='question')
    public['dialogue']['guidance_predecessor']=[dict(handle='option 1',references=['option 1','candidate-id'])]
    public['dialogue']['execution_candidates']=[dict(candidate='candidate-id')]
    schema=decision_schema(public)
    strict_structure(schema)
    assert valid(schema,dict(kind='answer_guidance',targets=[],candidate='option 1'))
    assert valid(schema,dict(kind='execute_candidate',candidate='candidate-id',evidence='Run option 1.'))
    assert not valid(schema,dict(kind='execute_candidate',candidate='stale-id',evidence='Run option 1.'))


def test_scoped_resource_tokens_distinguish_same_offer_and_exclude_scalar_choices():
    from dataclasses import replace
    from types import SimpleNamespace as N
    from agent.application import preparation_state as records
    from agent.application.session_state import Interaction
    from agent.application.operation_questions import typed_answer
    from agent.application.session_state import SessionConflictError
    from agent.orchestration.semantic_compiler import ScientificRequirement, SemanticPlanCandidate, SemanticPlanStep
    from agent.orchestration import build_default_tool_registry
    candidate=SemanticPlanCandidate(tuple(SemanticPlanStep(s,'annotate_scATAC_cell_types') for s in ('left','right')))
    origin=Interaction('origin','Annotate both sources.',None,0,dict(relations={},bases={}))
    record=dict(version=3,task_id='task',task_version=1)
    reqs=[]
    for step in ('left','right'):
        req=ScientificRequirement('task',step,'annotate_scATAC_cell_types',None,'gene_anno','gene_anno_path','resource').to_dict()
        reqs.append(dict(req,offers=[dict(handle='resource.shared',label='Same installed reference')]))
    scalar=ScientificRequirement('task','left','annotate_scATAC_cell_types',None,'strict','strict','scalar',choices=('yes','no')).to_dict()
    reqs.append(scalar)
    record.update(version=4, requirements=reqs, question_version='e'*64)
    origin=replace(origin,status='clarification',preparation=record,admitted=dict(tool='annotate_scATAC_cell_types',kind='execute',operation='plan',inputs={}))
    answer=Interaction('answer','Use the shared reference for the left source.',None,0,{})
    offered=records.choices(origin)
    resource_tokens={c['handle'] for c in offered if c.get('choice_identity')=='resource.shared'}
    assert len(resource_tokens)==2
    before=repr(origin)
    for token in resource_tokens:
        task=dict(turn_id='origin',operations=[dict(step_id=step,status='pending',sources=[]) for step in ('left','right')])
        state=N(tasks={'task':task},generation=0,interactions=(origin,))
        evidence=typed_answer(None,answer,state,task,choice=token)
        selected=next(c for c in offered if c['handle']==token)
        assert [r['requirement_id'] for r in evidence]==[selected['requirement_id']]
        assert [op['step_id'] for op in task['operations'] if 'resources' in op]==[selected['step_id']]
        assert repr(origin)==before
    for bad in ['resource.shared','spp.stale']:
        with pytest.raises(SessionConflictError):
            records.selected_handles(origin,dict(handle=bad))


def test_global_enum_budget_across_many_offered_sets(registry):
    public=context(registry,16)
    public['dialogue']['outputs']=[dict(handle=f'r{i}',subjects=dict(candidates=[])) for i in range(128)]
    public['dialogue']['result_groups']=[dict(handle=f'g{i}',tool='run_scanpy',outputs=[f'r{i}'],canonical_output=f'r{i}') for i in range(128)]
    schema=decision_schema(public,utterance='run_scanpy run_episcanpy run_snapatac2')
    strict_structure(schema)
    assert accepts(schema['$defs']['target'],dict(output='g127',subject=None),schema)
    assert not accepts(schema['$defs']['target'],dict(output='g128',subject=None),schema)


def test_resource_handles_do_not_depend_on_keyword_matching(registry):
    public=context(registry)
    d=public['dialogue']
    d['sequence_models']=[dict(family='model-family',conditions=['condition-a','condition-b'])]
    d['epizoo_resources']=[dict(handle='resource.alpha',label='Alpha resource')]
    projected=_interpretation_public(public,'Explore the uploaded matrix.')['dialogue']
    assert projected['sequence_models']==d['sequence_models'] and projected['epizoo_resources']==d['epizoo_resources']
    assert decision_schema(public,utterance='Explore the uploaded matrix.') == decision_schema(public,utterance='Use resource.alpha.')
    named=_interpretation_public(public,'Use model-family for condition-a; use resource.alpha.')['dialogue']
    assert named['sequence_models']==d['sequence_models'] and named['epizoo_resources']==d['epizoo_resources']
    d['pending_prerequisite']=dict(handle='@roles',field='epizoo',tool='epizoo_embed_cells')
    assert _interpretation_public(public,'Use that reference.')['dialogue']['epizoo_resources']==d['epizoo_resources']


def test_empty_role_and_declaration_offers_disable_required_selections():
    public=dict(relations=[],dialogue=dict(outputs=[],tools=['inspect_scATAC'],capabilities={
        'inspect_scATAC':dict(description='Inspect a supplied matrix.')},scientific_parameters=[],input_roles=[],selected_sources=[]))
    schema=decision_schema(public)
    strict_structure(schema)
    for variant in schema['properties']['decision']['anyOf']:
        p=variant['properties']
        if p['kind']['enum']==['request_roles']:
            assert p['required_roles'].get('minItems',0)==0
        if 'arguments' in p:assert p['arguments']['maxItems']==0
        if 'roles' in p:assert p['roles']['maxItems']==0


def test_qualitative_active_result_preserves_recorded_function_and_discovery(registry):
    public=context(registry)
    public['dialogue']['outputs']=[dict(handle='r0'),dict(handle='r1')]
    public['dialogue']['result_groups']=[dict(handle='g0',tool='run_scanpy',is_active=True,outputs=['r0'],canonical_output='r0',
        parameters=[dict(argument='function_name',value='tl.leiden',native_function='tl.leiden')]),
        dict(handle='g1',tool='run_episcanpy',is_active=False,outputs=['r1'],canonical_output='r1',
        parameters=[dict(argument='function_name',value='tl.pca',native_function='tl.pca')])]
    text='Make this clustering finer.'
    projected=_interpretation_public(public,text)['dialogue']['capabilities']
    assert set(projected['run_scanpy']) == {'description'}
    assert _interpretation_public(public,text)['dialogue']['result_groups'] == public['dialogue']['result_groups']
    assert 'function_parameters' not in projected['run_episcanpy']
    value=execute([],target='run_scanpy',input_results=['g0'])
    assert valid(decision_schema(public,utterance=text),value)
    assert 'offered_function' not in decision_schema(public,utterance=text)['$defs']
