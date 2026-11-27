"""Production planning and exact resource binding; no native execution in this witness."""
import json
from types import SimpleNamespace
import pytest

pytestmark = pytest.mark.usefixtures("marker_options_fixture")
from agent.application import InteractiveAgentApplication
from agent.orchestration import PlanningModelProfile, build_default_tool_registry
from agent.providers import PlanningModelFactoryRegistry
from agent.schemas import StepOutputRef
from test_human_epizoo_mapping import WithholdScience


def gene_catalog(root, name='genes'):
    from agent.application.input_sets import ScientificInputSet
    from agent.tools._file_identity import file_sha256
    path = root / (name + '.gtf')
    path.write_text(f'chr1\tfixture\ttranscript\t1\t5\t.\t+\t.\tgene_id "{name}"; transcript_id "T";\n')
    return [ScientificInputSet(name, 'Gene annotation', dict(
        species='human', assembly='hg38', gene_anno_path=str(path), gene_anno_sha256=file_sha256(path))).definition()]


@pytest.mark.parametrize('species,expected',[(label,'NCBITaxon:9606') for label in ('human','Human','HUMAN','Homo sapiens')] +
    [(label,'NCBITaxon:10090') for label in ('mouse','Mouse','MOUSE','Mus musculus')])
def test_preparation_preserves_declared_species(monkeypatch,species,expected):
    from agent.application.annotation_preparation import preparer
    from agent.application.raw_handoff import AnnotationDeclaration,declaration_dict
    from agent.tools.analysis import sequence_prediction

    monkeypatch.setattr(sequence_prediction,'library',lambda:SimpleNamespace(choices=lambda: (),check=lambda entry: entry,entries=lambda:[dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    captured=dict(annotation=declaration_dict(AnnotationDeclaration(species=species,context='pancreas')))
    args=dict(group_column='original_groups',activity_path=StepOutputRef('activity','matrix_path'))
    prepare=preparer(None,None,captured)
    tool=build_default_tool_registry().get('annotate_scATAC_cell_types')
    bound=prepare(tool,args,{})
    assert bound['species']==expected
    assert prepare(tool,bound,{})==bound
    assert captured['annotation']['species']==species


@pytest.mark.parametrize('package,function',[('snapatac2','tl.leiden'),('scanpy','tl.leiden'),
    ('episcanpy','tl.louvain'),('episcanpy','tl.kmeans'),('episcanpy','tl.hc')])
def test_annotation_grouping_uses_the_actual_cluster_before_a_retaining_umap(monkeypatch,package,function):
    from agent.application.annotation_preparation import preparer
    from agent.application.raw_handoff import AnnotationDeclaration,declaration_dict
    from agent.tools.analysis import sequence_prediction

    monkeypatch.setattr(sequence_prediction,'library',lambda:SimpleNamespace(choices=lambda: (),check=lambda entry: entry,entries=lambda:[dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    captured=dict(annotation=declaration_dict(AnnotationDeclaration(species='Human',context='ALL')))
    cluster=StepOutputRef('cluster','matrix_path');umap=StepOutputRef('umap','matrix_path')
    args=dict(input_path=umap,grouping_path=umap,activity_path=StepOutputRef('activity','matrix_path'))
    selected=dict(cluster=('run_'+package,dict(function_name=function,input_path='/original.h5ad')),
        umap=('run_'+package,dict(function_name='tl.umap',input_path=cluster)))
    prepare=preparer(None,None,captured);tool=build_default_tool_registry().get('annotate_scATAC_cell_types')
    bound=prepare(tool,args,selected)
    assert bound['grouping_path']==cluster and bound['input_path']==umap
    assert args['grouping_path']==umap and prepare(tool,bound,selected)==bound


@pytest.mark.parametrize('function,kwargs',[('pp.log1p',{}),('tl.leiden',{'inplace':False})])
def test_annotation_grouping_does_not_invent_a_cluster_from_unqualified_slots(monkeypatch,function,kwargs):
    from agent.application.annotation_preparation import preparer
    from agent.orchestration.semantic_compiler import ScientificInputRequired
    from agent.application.raw_handoff import AnnotationDeclaration,declaration_dict
    from agent.tools.analysis import sequence_prediction

    monkeypatch.setattr(sequence_prediction,'library',lambda:SimpleNamespace(choices=lambda: (),check=lambda entry: entry,entries=lambda:[dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    captured=dict(annotation=declaration_dict(AnnotationDeclaration(species='Human',context='ALL')))
    ref=StepOutputRef('selected','matrix_path')
    args=dict(input_path=ref,grouping_path=ref,activity_path=StepOutputRef('activity','matrix_path'))
    selected=dict(selected=('run_scanpy',dict(function_name=function,kwargs=kwargs,input_path='/original.h5ad')))
    with pytest.raises(ScientificInputRequired,match='clustering'):
        preparer(None,None,captured)(build_default_tool_registry().get('annotate_scATAC_cell_types'),args,selected)


def test_compiled_annotation_records_the_prepared_clustering_dependency(monkeypatch,tmp_path):
    from agent.application.annotation_preparation import preparer
    from agent.application.raw_handoff import AnnotationDeclaration,declaration_dict
    from agent.tools.analysis import sequence_prediction

    from agent.orchestration.active_context import input_preparation
    from agent.orchestration.semantic_compiler import (SemanticPlanCandidate,SemanticPlanStep as Step,
        SemanticRequestInputSource as Input,SemanticStepOutputSource as Output,
        SemanticRegisteredChoiceSource as Choice,compile_semantic_plan,build_semantic_compiler_contract)
    from agent.schemas import AgentRequest
    monkeypatch.setattr(sequence_prediction,'library',lambda:SimpleNamespace(choices=lambda: (),check=lambda entry: entry,entries=lambda:[dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    registry=build_default_tool_registry()
    candidate=SemanticPlanCandidate((
        Step('cluster','run_snapatac2',(Input('dataset','input_path'),Choice('function_name','tl.leiden'))),
        Step('umap','run_snapatac2',(Output('dataset','cluster','dataset'),Choice('function_name','tl.umap'))),
        Step('annotation','annotate_scATAC_cell_types',(Output('source','umap','dataset'),Output('groups','umap','dataset'),
            Input('gene_anno','gene_anno_path')))))
    genes=tmp_path/'genes.gtf'
    genes.write_text('chr1\ttest\tgene\t1\t20\t.\t+\t.\tgene_id "X"; gene_name "X";\n')
    from agent.tools._file_identity import file_sha256
    request=AgentRequest('grouping-binding','Technical compilation only',dict(input_path='/original.h5ad',
        output_dir=str(tmp_path/'outputs'),gene_anno_path=str(genes),gene_anno_sha256=file_sha256(genes)))
    declared=AnnotationDeclaration(species='Human',assembly='hg38',context='pancreas')
    with input_preparation(preparer(None,None,dict(annotation=declaration_dict(declared)))):
        compiled=compile_semantic_plan(request,candidate,registry,build_semantic_compiler_contract(registry))
    annotation=compiled.steps[-1]
    assert annotation.arguments['tissue']=='UBERON:0001264' and annotation.arguments['marker_reference_id']=='installed'
    assert annotation.arguments['grouping_path']==StepOutputRef('cluster','matrix_path')
    assert annotation.arguments['input_path']==StepOutputRef('umap','matrix_path')
    assert set(annotation.depends_on)=={'cluster','umap'}


@pytest.mark.parametrize('different_input,changes', [
    (True, {}),
    (False, {'count_slot': 'layers.counts'}),
    (False, {'cell_subset': ['first']}),
    (False, {'function_name': 'tl.leiden', 'kwargs': {'key_added': 'groups'}}),
])
def test_umap_cannot_replace_a_different_annotation_object(different_input, changes):
    from agent.application.annotation_preparation import _umap_source
    source = '/annotation.h5ad'
    selected = {
        'prerequisite': ('run_snapatac2', dict(function_name='pp.select_features',
            input_path='/other.h5ad' if different_input else source) | changes),
        'umap': ('run_snapatac2', dict(function_name='tl.umap',
            input_path=StepOutputRef('prerequisite', 'matrix_path'))),
    }
    context = SimpleNamespace(selected=selected, registry=build_default_tool_registry())
    assert _umap_source(dict(input_path=source, group_column='groups'), context) == source


@pytest.mark.parametrize('choice,invalid_port', [('generate',None), ('skip',None), ('available',None),
                                               ('generate','activity_source'), ('generate','groups'),
                                               ('generate','ambiguous_native_dataset'), ('generate','omit_umap'),
                                               ('generate','omit_annotation'), ('generate','wrong_output'),
                                               ('generate','wrong_identity')])
def test_optional_umap_click_preserves_supplied_groups_and_ordinary_planning(tmp_path, monkeypatch, choice, invalid_port):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from agent.tools.analysis import sequence_prediction, annotation_input

    from agent.application.raw_handoff import AnnotationDeclaration, declaration_dict
    from agent.application.input_sets import ScientificInputSet
    monkeypatch.setattr(sequence_prediction, 'library', lambda: SimpleNamespace(choices=lambda: (),check=lambda entry: entry,
        entries=lambda: [dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    monkeypatch.setattr(annotation_input, 'observe', annotation_input._observe)
    calls = []
    class Model:
        model_id = 'optional-umap'
        def complete(self, *, prompt, response_schema):
            value = json.loads(prompt); calls.append(value)
            if 'grounding_review_version' in value:
                return json.dumps(dict(verdicts={row['id']:dict(verdict='entailed', independent=True)
                                                 for row in value['paragraphs']}))
            if value.get('focus') == 'outcome':
                return json.dumps(dict(support='supported', paragraphs=[dict(text='Generate UMAP? Choose Generate UMAP or Skip UMAP.',
                    kind='limitation', citations=[], comparisons=[])]))
            if 'turn_schema_version' in value:
                assert sum('turn_schema_version' in row for row in calls) == 1
                return json.dumps(dict(turn_schema_version=1, decision=dict(kind='request_roles',
                    target='annotate_scATAC_cell_types', required_roles=[], roles=[],
                    annotation=declaration_dict(AnnotationDeclaration(source='source.0',species='human',assembly='hg38',context='ALL')),
                    arguments=[dict(tool='annotate_scATAC_cell_types', argument='group_column',
                        source='source.0', mode='offered', value='groups', literal='groups', evidence='groups')])))
            if 'output_selection_schema_version' in value:
                assert value['question'] == 'Annotate using groups.'
                assert value['current_utterance'] == ('' if choice != 'available' else 'Annotate using groups.')
                outputs=[dict(name='annotation',step_id='annotation',output_key='annotated_h5ad_path')]
                if choice=='generate': outputs.append(dict(name='umap',step_id='umap',output_key='matrix_path'))
                if value.get('requested_output_uses'):
                    assert set(value['requested_output_uses']) == {'visualization_labels', 'visualization_coordinates'}
                    for output in outputs:
                        output['use'] = ['visualization_labels' if output['step_id']=='annotation' else 'visualization_coordinates']
                if invalid_port == 'omit_umap': outputs = [o for o in outputs if o['step_id'] != 'umap']
                if invalid_port == 'omit_annotation': outputs = [o for o in outputs if o['step_id'] != 'annotation']
                if invalid_port == 'wrong_output': outputs[1]['output_key'] = 'n_cells'
                if invalid_port == 'wrong_identity': outputs[1]['step_id'] = 'spectral'
                return json.dumps(dict(outputs=outputs))
            task=value['research_context']['task']
            if choice != 'available': assert task['annotation_umap']['generate'] == (choice=='generate')
            source=lambda target, **kw: dict(target=target,source=kw)
            steps=[]
            if choice=='generate':
                steps.append(dict(step_id='inspect',tool='inspect_scATAC',control_dependencies=[],
                    sources=[source('dataset',kind='input',input='input_path')]))
                for sid,function,parent in [('features','pp.select_features','inspect'),('spectral','tl.spectral','features'),('umap','tl.umap','spectral')]:
                    steps.append(dict(step_id=sid,tool='run_snapatac2',control_dependencies=[],sources=[
                        source('dataset',**(dict(kind='input',input='input_path') if parent is None else dict(kind='step_port',step=parent,source_port='dataset'))),
                        source('function_name',kind='registered_choice',choice=function)]))
            steps.append(dict(step_id='annotation',tool='annotate_scATAC_cell_types',control_dependencies=[],sources=[
                source('source',kind='input',input='input_path'),source('group_column',kind='input',input='group_column')]))
            if invalid_port == 'ambiguous_native_dataset' and 'repair' not in value:
                steps[2]['sources'][0]=source('dataset',kind='step',step='features')
            elif invalid_port in {'activity_source', 'groups'} and 'repair' not in value:
                # Reproduce both actual browser failures. The existing compiler
                # must reject inspection as a supplemental native annotation input.
                steps[-1]['sources'].append(source(invalid_port,kind='step_port',step='inspect',source_port='dataset'))
            if 'repair' in value:
                expected='AMBIGUOUS_SOURCE_PORT' if invalid_port=='ambiguous_native_dataset' else 'WRONG_SOURCE_PORT'
                assert expected in json.dumps(value['repair'])
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',steps=steps)))
    registry=build_default_tool_registry(); executor=WithholdScience(registry)
    profile=PlanningModelProfile('planning','scripted','optional-umap')
    app=InteractiveAgentApplication(tmp_path/'workspace',registry=registry,executor=executor,
        model_profiles=(profile,),default_profile_id='planning',approved_source_roots=(tmp_path,),
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda _:Model()}))
    app.create_session('session')
    a=ad.AnnData(sparse.eye(6,format='csr'),obs=pd.DataFrame(dict(groups=pd.Categorical(['A']*3+['B']*3)),
        index=[f'cell{i}' for i in range(6)]),uns=dict(species='human',assembly='hg38'))
    if choice=='available': a.obsm['X_umap']=np.arange(12,dtype=float).reshape(6,2)
    path=tmp_path/'peaks.h5ad';a.write_h5ad(path)
    record=app.resources.register('source',path,label='Peak counts',attribution='Synthetic interaction fixture')
    binding=app.resources.compose_group([record.resource_id],attachment_candidates=True)
    inputs=tuple(ScientificInputSet(**row) for row in gene_catalog(tmp_path))
    outcome=app.submit_turn('session','request','Annotate using groups.',expected_generation=0,registered_input=binding,input_sets=inputs)
    if choice!='available':
        assert outcome.status=='clarification',outcome.to_dict()
        assert outcome.response.text.startswith('Generate UMAP?')
        assert {row['label'] for row in outcome.clarification_choices} == {'Generate UMAP','Skip UMAP'}
        assert not executor.plans
        outcome=app.submit_turn('session','click','',expected_generation=0,input_sets=inputs,
            clarification_choice=dict(question_turn_id='request',handle=next(c['handle'] for c in outcome.clarification_choices if c['choice_identity']=='annotation-umap:'+choice)))
    if invalid_port in {'omit_umap', 'omit_annotation', 'wrong_output', 'wrong_identity'}:
        assert outcome.error.code == 'PLANNER_OUTPUT_INVALID', outcome.to_dict()
        assert not executor.plans
        return
    assert outcome.error.code=='TEST_SCIENCE_WITHHELD',outcome.to_dict()
    plan=executor.plans[0]
    assert [s.arguments.get('function_name') for s in plan.steps[:-1]] == (
        [None,'pp.select_features','tl.spectral','tl.umap'] if choice=='generate' else [])
    assert plan.steps[-1].arguments['group_column']=='groups'
    if choice == 'generate':
        assert plan.steps[-1].arguments['input_path'] == StepOutputRef('umap', 'matrix_path')
        assert 'umap' in plan.steps[-1].depends_on
    else:
        assert plan.steps[-1].arguments['input_path'] == str(path)
    assert 'grouping_path' not in plan.steps[-1].arguments
    assert 'activity_source_path' not in plan.steps[-1].arguments
    assert sum('repair' in row for row in calls)==int(invalid_port is not None)
    assert sum('turn_schema_version' in row for row in calls)==1


@pytest.mark.parametrize('selected', [None, 'resource.other'])
def test_annotation_reference_component_choices_and_exact_selection(monkeypatch, tmp_path, selected):
    from agent.application.annotation_preparation import preparer
    from agent.orchestration.semantic_compiler import ScientificInputRequired
    from agent.application.raw_handoff import AnnotationDeclaration, declaration_dict
    from agent.tools.analysis import sequence_prediction

    monkeypatch.setattr(sequence_prediction, 'library', lambda: SimpleNamespace(choices=lambda: (),check=lambda entry: entry,
        entries=lambda: [dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    rows = gene_catalog(tmp_path) + gene_catalog(tmp_path, 'other')
    prepare = preparer(None, None, dict(resource_catalog=rows,
        annotation=declaration_dict(AnnotationDeclaration(resource=selected,species='human',assembly='hg38',context='pancreas'))))
    args = dict(group_column='supplied',species='NCBITaxon:9606',tissue='ALL')
    tool = build_default_tool_registry().get('annotate_scATAC_cell_types')
    if selected is None:
        with pytest.raises(ScientificInputRequired) as failure:
            prepare(tool, args, {})
        assert {row['handle'] for row in failure.value.options} == {'resource.genes', 'resource.other'}
    else:
        bound = prepare(tool, args, {})
        assert bound['gene_anno_path'] == str(tmp_path/'other.gtf')
        assert bound['gene_anno_sha256'] == rows[-1]['execution_inputs']['gene_anno_sha256']


def test_unaccepted_activity_and_reuse_only_use_existing_scoped_question(monkeypatch):
    from agent.application.annotation_preparation import preparer
    from agent.orchestration.semantic_compiler import ScientificInputRequired
    from agent.application.raw_handoff import AnnotationDeclaration,declaration_dict
    from agent.tools.analysis import sequence_prediction

    lib=SimpleNamespace(choices=lambda: (),check=lambda entry: entry,entries=lambda:[dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')])
    monkeypatch.setattr(sequence_prediction,'library',lambda:lib)
    tool=build_default_tool_registry().get('annotate_scATAC_cell_types')
    prepare=preparer(None,None,dict(source_coordinates={'species':'Human'}, inputs={'tissue':'ALL'}))
    with pytest.raises(ScientificInputRequired,match='file locator alone'):
        prepare(tool,dict(grouping_path=StepOutputRef('groups','matrix_path'),activity_path='/loose/genes.h5ad',tissue='ALL'),{'groups':('run_snapatac2',dict(function_name='tl.leiden'))})
    prepare=preparer(None,None,dict(annotation=declaration_dict(AnnotationDeclaration(species='human',context='ALL',grouping_strategy='reuse_only'))))
    with pytest.raises(ScientificInputRequired,match='reuse existing groups'):
        prepare(tool,dict(grouping_path=StepOutputRef('groups','matrix_path')),{'groups':('run_snapatac2',dict(function_name='tl.leiden'))})


@pytest.mark.parametrize('selection', ['explicit', 'click'])
def test_uploaded_original_column_binding_and_deterministic_choice(tmp_path, monkeypatch, selection):
    import anndata as ad
    import pandas as pd
    import numpy as np
    from scipy import sparse
    from agent.tools.analysis import sequence_prediction, annotation_input

    from agent.application.raw_handoff import AnnotationDeclaration, declaration_dict
    lib=SimpleNamespace(choices=lambda: (),check=lambda entry: entry,entries=lambda:[dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')])
    monkeypatch.setattr(sequence_prediction,'library',lambda:lib)
    # Exercise actual observation reader without a process budget in this planning-only witness.
    monkeypatch.setattr(annotation_input,'observe',annotation_input._observe)
    calls=[]
    class Model:
        model_id='supplied-groups'
        def complete(self,*,prompt,response_schema):
            value=json.loads(prompt);calls.append(value)
            if 'turn_schema_version' in value:
                assert sum('turn_schema_version' in c for c in calls)==1, 'Click must not call interpreter'
                args=[]
                if selection in ('explicit', 'species'):
                    args=[dict(tool='annotate_scATAC_cell_types',argument='group_column',source='source.0',
                        mode='offered',value='my_groups',literal='supplied groups',evidence='supplied groups')]
                return json.dumps(dict(turn_schema_version=1,decision=dict(kind='request_roles',target='annotate_scATAC_cell_types',
                    required_roles=[],roles=[],arguments=args,
                    annotation=declaration_dict(AnnotationDeclaration(source='source.0',grouping_strategy='reuse_only',generate_umap=False,
                        species='Homo sapiens',assembly='hg38',context='ALL')))))
            if 'output_selection_schema_version' in value:
                return json.dumps(dict(outputs=[dict(name='annotation',step_id='annotation',output_key='annotated_h5ad_path')]))
            source=lambda target, **kw:dict(target=target,source=kw)
            sources=[source('source',kind='input',input='input_path')]
            # Compiler binds the exact user input; no model-supplied column text.
            if selection in ('explicit', 'species') or len([c for c in calls if 'schema_version' in c])>1:
                sources.append(source('group_column',kind='input',input='group_column'))
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',steps=[dict(step_id='annotation',
                tool='annotate_scATAC_cell_types',sources=sources,control_dependencies=[])])))
    profile=PlanningModelProfile('planning','scripted','supplied-groups')
    registry=build_default_tool_registry();executor=WithholdScience(registry)
    app=InteractiveAgentApplication(tmp_path/'workspace',registry=registry,executor=executor,
        model_profiles=(profile,),default_profile_id='planning',
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda _:Model()}),
        approved_source_roots=(tmp_path,))
    app.create_session('session')
    path=tmp_path/'peaks.h5ad'
    ad.AnnData(sparse.csr_matrix(np.eye(6)),obs=pd.DataFrame(dict(
        my_groups=pd.Categorical(['alpha']*3+['beta']*3),
        alternate=pd.Categorical(['one','two']*3)),index=[f'cell{i}' for i in range(6)]),
        uns=dict(species='human',assembly='hg38')).write_h5ad(path)
    record=app.resources.register('groups',path,label='Peak counts',attribution='Supplied grouping fixture')
    group=app.resources.compose_group([record.resource_id],attachment_candidates=True)
    from agent.application.input_sets import ScientificInputSet
    inputs=tuple(ScientificInputSet(**row) for row in gene_catalog(tmp_path))
    first=app.submit_turn('session','task','Annotate using supplied groups.',expected_generation=0,registered_input=group,input_sets=inputs)
    if selection=='click':
        assert first.status=='clarification',first.to_dict()
        assert {c['label'] for c in first.clarification_choices}=={'obs.my_groups','obs.alternate'}
        assert not executor.plans
        choice=next(c for c in first.clarification_choices if c['label']=='obs.my_groups')
        first=app.submit_turn('session','choice','',expected_generation=0,
            clarification_choice=dict(question_turn_id='task',handle=choice['handle']),input_sets=inputs)
    assert first.error and first.error.code=='TEST_SCIENCE_WITHHELD',first.to_dict()
    step,=executor.plans[0].steps
    assert step.arguments['group_column']=='my_groups'
    assert step.arguments['input_path']==record.source_path
    assert 'grouping_path' not in step.arguments
    assert sum('turn_schema_version' in c for c in calls)==1


@pytest.fixture
def accepted_native_groupings(monkeypatch):
    """Exercise real lineage traversal with a simulated accepted publication store."""
    from agent.application import annotation_groups, result_reading
    from agent.orchestration import verification_authority
    from agent.orchestration.prior_outputs import accepted_step_digest
    from agent.schemas import PlanStep, PriorOutputRef, StepExecutionResult, StepStatus
    from agent.schemas.prior_output import PriorOutputBinding
    from agent.schemas.verification_authority import AuthorityError
    from agent.tools.analysis import sequence_prediction


    monkeypatch.setattr(sequence_prediction, 'library', lambda: SimpleNamespace(choices=lambda: (),check=lambda entry: entry,
        entries=lambda: [dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    registry = build_default_tool_registry()
    tool_name = 'run_scanpy'
    run_id = 'accepted-run'
    state = SimpleNamespace(lifecycle_status=SimpleNamespace(value='SUCCEEDED'))
    rows = {}
    references = {}
    for index, (step_id, function, slot, parent, kwargs) in enumerate((
            ('ungrouped', 'pp.pca', 'obsm.X_pca', None, {}),
            ('cluster', 'tl.leiden', 'obs.leiden', 'ungrouped', {'resolution': 1.5}),
            ('alternative', 'tl.leiden', 'obs.leiden', None, {'resolution': 0.5}),
            ('umap', 'tl.umap', 'obsm.X_umap', 'cluster', {})), start=1):
        source_path = '/original.h5ad' if parent is None else rows[parent][0].result['matrix_path']
        source_sha = 'a'*64 if parent is None else rows[parent][0].result['matrix_sha256']
        step = StepExecutionResult(step_id, tool_name, StepStatus.SUCCEEDED,
            result=dict(contract_version='native-scanpy-matrix.v1', function_name='scanpy.' + function,
                        matrix_path=f'/{step_id}.h5ad', matrix_sha256=str(index)*64, n_cells=4,
                        n_clusters=2, source_identity={'sha256': source_sha},
                        parameters={'kwargs': kwargs}, result_slots=[slot]),
            resolved_arguments={'input_path': source_path, 'input_sha256': source_sha})
        plan = PlanStep(step_id, tool_name, {'input_path': source_path if parent is None
                        else StepOutputRef(parent, 'matrix_path')}, () if parent is None else (parent,))
        rows[step_id] = (step, plan, state)
        binding = PriorOutputBinding(run_id, step_id, tool_name, 'dataset', 'native_matrix_h5ad.v1',
            accepted_step_digest(step), 'b'*64, 'c'*64)
        references[step_id] = PriorOutputRef(binding, 'matrix_path')

    def accepted_step(store, bound_run, step):
        assert bound_run == run_id
        return rows[step]

    def validate(binding, **_):
        if binding != references[binding.step_id].binding:
            raise AuthorityError('Historical grouping anchor changed')

    monkeypatch.setattr(result_reading, '_accepted_step', accepted_step)
    monkeypatch.setattr(annotation_groups, '_accepted_step', accepted_step)
    monkeypatch.setattr(verification_authority, '_accepted', lambda store, rid, step: (
        None, SimpleNamespace(record={'resources': {'result_metadata': accepted_step(store, rid, step)[0].result}}),
        None, None))
    monkeypatch.setattr(annotation_groups, 'validate_binding', validate)
    monkeypatch.setattr(annotation_groups, 'bind_output', lambda store, reg, rid, step, port: references[step].binding)
    umap = references['umap'].binding
    revision = SimpleNamespace(revision_id='revision', outputs=[umap])
    sessions = SimpleNamespace(_application=SimpleNamespace(run_store=object(), registry=registry),
        _interaction_session_id='session', load=lambda _: SimpleNamespace(revisions=[revision]))
    interaction = SimpleNamespace(base_revision_id=revision.revision_id)
    return sessions, interaction, references


def test_annotation_prefers_exact_accepted_matrix_to_paired_ancestor(accepted_native_groupings):
    from agent.application import annotation_groups
    from agent.application.annotation_preparation import selected_grouped_source

    sessions, interaction, refs = accepted_native_groupings
    offer, = annotation_groups.choices(sessions, interaction)
    admitted = dict(annotation=dict(grouping_strategy='reuse_only', groups_result=offer['handle']))
    source = dict(accepted_results=[refs['umap'].binding.to_dict()])
    ancestor = dict(input_path=refs['ungrouped'], grouping_path=refs['ungrouped'])
    assert selected_grouped_source(sessions, admitted, source, ancestor) == refs['umap']
    unrelated = dict(input_path=refs['alternative'], grouping_path=refs['alternative'])
    assert selected_grouped_source(sessions, admitted, source, unrelated) is None
    assert selected_grouped_source(sessions, admitted, source, dict(ancestor, input_sha256='a'*64)) is None


@pytest.mark.parametrize('planned', ['umap', 'cluster', 'ungrouped', None])
def test_accepted_grouping_offer_binds_the_canonical_producer(accepted_native_groupings, planned):
    from agent.application import annotation_groups
    from agent.application.annotation_preparation import preparer
    from agent.application.raw_handoff import AnnotationDeclaration, declaration_dict

    sessions, interaction, refs = accepted_native_groupings
    offer, = annotation_groups.choices(sessions, interaction)
    admitted = dict(annotation=declaration_dict(AnnotationDeclaration(species='human',context='ALL',groups_result=offer['handle'])))
    tool = sessions._application.registry.get('annotate_scATAC_cell_types')
    args = dict(input_path=refs['umap'], activity_path=StepOutputRef('activity', 'matrix_path'))
    if planned is not None:
        args['grouping_path'] = refs[planned]
    prepare = preparer(sessions, interaction, admitted)
    bound = prepare(tool, args, {})
    assert bound['grouping_path'] == refs['cluster']
    assert bound['input_path'] == args['input_path']
    assert bound['activity_path'] == args['activity_path']
    assert prepare(tool, bound, {}) == bound


def test_accepted_grouping_rejects_a_different_clustering_on_the_same_source(accepted_native_groupings):
    from agent.application import annotation_groups
    from agent.application.annotation_preparation import preparer
    from agent.application.raw_handoff import AnnotationDeclaration, declaration_dict
    from agent.application.result_reading import handoff
    from agent.orchestration.scientific_inputs import ScientificDiagnostic

    sessions, interaction, refs = accepted_native_groupings
    app = sessions._application
    offered, = annotation_groups.choices(sessions, interaction)
    upstream = handoff(app.run_store, offered['run_id'], offered['step_id'])
    alternative = handoff(app.run_store, offered['run_id'], 'alternative')
    assert upstream['source'] == alternative['source']
    assert upstream['groups']['field'] == alternative['groups']['field'] == 'leiden'
    admitted = dict(annotation=declaration_dict(AnnotationDeclaration(species='human',context='ALL',groups_result=offered['handle'])))
    tool = app.registry.get('annotate_scATAC_cell_types')
    args = dict(input_path=refs['umap'], grouping_path=refs['alternative'],
                activity_path=StepOutputRef('activity', 'matrix_path'))
    with pytest.raises(ScientificDiagnostic, match='clustering conflicts') as caught:
        preparer(sessions, interaction, admitted)(tool, args, {})
    assert caught.value.code == 'ANNOTATION_GROUP_SOURCE_CONFLICT'


def test_accepted_grouping_requires_the_planned_anchor(accepted_native_groupings):
    from dataclasses import replace
    from agent.application import annotation_groups
    from agent.application.annotation_preparation import preparer
    from agent.application.raw_handoff import AnnotationDeclaration, declaration_dict
    from agent.schemas.verification_authority import AuthorityError

    sessions, interaction, refs = accepted_native_groupings
    offer, = annotation_groups.choices(sessions, interaction)
    admitted = dict(annotation=declaration_dict(AnnotationDeclaration(species='human',context='ALL',groups_result=offer['handle'])))
    tool = sessions._application.registry.get('annotate_scATAC_cell_types')
    stale = replace(refs['umap'], binding=replace(refs['umap'].binding, accepted_step_sha256='0'*64))
    with pytest.raises(AuthorityError, match='anchor changed'):
        preparer(sessions, interaction, admitted)(tool, dict(input_path=refs['umap'], grouping_path=stale), {})


def test_reuse_only_follows_selected_dependency_semantics(accepted_native_groupings):
    from agent.application.annotation_preparation import preparer
    from agent.orchestration.semantic_compiler import ScientificInputRequired
    from agent.application.raw_handoff import AnnotationDeclaration, declaration_dict

    sessions, interaction, refs = accepted_native_groupings
    prepare = preparer(sessions, interaction, dict(
        annotation=declaration_dict(AnnotationDeclaration(species='human',context='ALL',grouping_strategy='reuse_only'))))
    tool = sessions._application.registry.get('annotate_scATAC_cell_types')
    args = dict(grouping_path=StepOutputRef('identity', 'matrix_path'), activity_path=refs['umap'])
    selected = {'identity': ('run_scanpy', dict(function_name='tl.umap', input_path=refs['umap']))}
    assert prepare(tool, args, selected)['grouping_path'] == refs['cluster']
    selected['identity'][1]['input_path'] = StepOutputRef('new_groups', 'matrix_path')
    selected['new_groups'] = ('run_snapatac2', dict(function_name='tl.leiden', input_path=refs['umap']))
    with pytest.raises(ScientificInputRequired, match='reuse existing groups'):
        prepare(tool, args, selected)
