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


def invoke(arguments, selected, *, sessions=None, answers=None):
    from agent.orchestration.scientific_inputs import OperationPreparationContext
    registry = sessions._application.registry if hasattr(sessions, '_application') else build_default_tool_registry()
    tool = registry.get('annotate_scATAC_cell_types')
    context = OperationPreparationContext(tool, 'annotation', registry, selected, {}, answers or {}, [], sessions, None)
    return tool.preparation_owner(arguments, context)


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
    from agent.tools.analysis import sequence_prediction

    monkeypatch.setattr(sequence_prediction,'library',lambda:SimpleNamespace(choices=lambda: (),check=lambda entry: entry,entries=lambda:[dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    args=dict(species=species,tissue_context='pancreas', group_column='original_groups',
              activity_path=StepOutputRef('activity','matrix_path'))
    bound=invoke(args,{})
    assert bound['species']==expected
    assert invoke(bound,{})==bound
    assert args['species']==species


@pytest.mark.parametrize('package,function',[('snapatac2','tl.leiden'),('scanpy','tl.leiden'),
    ('episcanpy','tl.louvain'),('episcanpy','tl.kmeans'),('episcanpy','tl.hc')])
def test_annotation_grouping_uses_the_actual_cluster_before_a_retaining_umap(monkeypatch,package,function):
    from agent.tools.analysis import sequence_prediction

    monkeypatch.setattr(sequence_prediction,'library',lambda:SimpleNamespace(choices=lambda: (),check=lambda entry: entry,entries=lambda:[dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    cluster=StepOutputRef('cluster','matrix_path');umap=StepOutputRef('umap','matrix_path')
    args=dict(species='Human',tissue='ALL',input_path=umap,grouping_path=cluster,activity_path=StepOutputRef('activity','matrix_path'))
    selected=dict(cluster=('run_'+package,dict(function_name=function,input_path='/original.h5ad')),
        umap=('run_'+package,dict(function_name='tl.umap',input_path=cluster)))
    bound=invoke(args,selected)
    assert bound['grouping_path']==cluster and bound['input_path']==umap
    assert args['grouping_path']==cluster and invoke(bound,selected)==bound
    from agent.orchestration.semantic_compiler import ScientificInputRequired
    with pytest.raises(ScientificInputRequired,match='clustering'):
        invoke(dict(args,grouping_path=umap),selected)


@pytest.mark.parametrize('function,kwargs',[('pp.log1p',{}),('tl.leiden',{'inplace':False})])
def test_annotation_grouping_does_not_invent_a_cluster_from_unqualified_slots(monkeypatch,function,kwargs):
    from agent.orchestration.semantic_compiler import ScientificInputRequired
    from agent.tools.analysis import sequence_prediction

    monkeypatch.setattr(sequence_prediction,'library',lambda:SimpleNamespace(choices=lambda: (),check=lambda entry: entry,entries=lambda:[dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    ref=StepOutputRef('selected','matrix_path')
    args=dict(species='Human',tissue='ALL',input_path=ref,grouping_path=ref,activity_path=StepOutputRef('activity','matrix_path'))
    selected=dict(selected=('run_scanpy',dict(function_name=function,kwargs=kwargs,input_path='/original.h5ad')))
    with pytest.raises(ScientificInputRequired,match='clustering'):
        invoke(args,selected)


def test_compiled_annotation_records_the_prepared_clustering_dependency(monkeypatch,tmp_path):
    from agent.tools.analysis import sequence_prediction

    from agent.orchestration.semantic_compiler import (SemanticPlanCandidate,SemanticPlanStep as Step,
        SemanticRequestInputSource as Input,SemanticStepOutputSource as Output,
        SemanticRegisteredChoiceSource as Choice,compile_semantic_plan)
    from agent.schemas import AgentRequest
    monkeypatch.setattr(sequence_prediction,'library',lambda:SimpleNamespace(choices=lambda: (),check=lambda entry: entry,entries=lambda:[dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    registry=build_default_tool_registry()
    candidate=SemanticPlanCandidate((
        Step('cluster','run_snapatac2',(Input('dataset','input_path'),Choice('function_name','tl.leiden'))),
        Step('umap','run_snapatac2',(Output('dataset','cluster','dataset'),Choice('function_name','tl.umap'))),
        Step('annotation','annotate_scATAC_cell_types',(Output('source','umap','dataset'),Output('groups','cluster','dataset'),
            Input('gene_anno','gene_anno_path')))))
    genes=tmp_path/'genes.gtf'
    genes.write_text('chr1\ttest\tgene\t1\t20\t.\t+\t.\tgene_id "X"; gene_name "X";\n')
    from agent.tools._file_identity import file_sha256
    request=AgentRequest('grouping-binding','Technical compilation only',dict(input_path='/original.h5ad',
        output_dir=str(tmp_path/'outputs'),gene_anno_path=str(genes),gene_anno_sha256=file_sha256(genes)))
    compiled=compile_semantic_plan(request,candidate,registry,
        prepare_inputs=lambda tool, args, selected, **kw: invoke(
            dict(args, species='Human', assembly='hg38', tissue_context='pancreas'), selected)
            if tool.name=='annotate_scATAC_cell_types' else args)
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
    from agent.orchestration.semantic_compiler import (SemanticPlanCandidate, SemanticPlanStep, SemanticValue,
        SemanticRequestInputSource as Input, SemanticStepOutputSource as Output,
        SemanticRegisteredChoiceSource as Function, analyze_candidate)
    from agent.schemas import AgentRequest
    source = '/annotation.h5ad'
    fields = dict(function_name='pp.select_features') | changes
    first = SemanticPlanStep('prerequisite', 'run_snapatac2', (
        Input('dataset', 'query_input_path' if different_input else 'input_path'),
        Function('function_name', fields.pop('function_name')),
        *(SemanticValue(k,v) for k,v in fields.items())))
    umap = SemanticPlanStep('umap', 'run_snapatac2', (
        Function('function_name', 'tl.umap'), Output('dataset', 'prerequisite', 'dataset')))
    annotate = SemanticPlanStep('annotation', 'annotate_scATAC_cell_types', (Input('source', 'input_path'),))
    request = AgentRequest('source', 'Use original matrix.', dict(input_path=source, output_dir='/out',
        **(dict(query_input_path='/other.h5ad') if different_input else {})))
    resolved = analyze_candidate(request, SemanticPlanCandidate((first, umap, annotate)), build_default_tool_registry())
    if resolved.error:
        assert resolved.error.code in ('UNAUTHORIZED_REQUEST_INPUT', 'INVALID_REQUEST_BINDING'), resolved.error
        assert not resolved.operations
        return
    op, = (op for op in resolved.operations if op.step_id=='annotation')
    assert op.step_id == 'annotation' and op.arguments['input_path'] == source and not op.depends_on


@pytest.mark.parametrize('choice,invalid_port', [('generate',None), ('skip',None), ('available',None),
                                               ('generate','activity_source'), ('generate','groups'),
                                               ('generate','ambiguous_native_dataset'), ('generate','omit_umap'),
                                               ('generate','omit_annotation'), ('generate','wrong_output'),
                                               ('generate','wrong_identity')])
def test_explicit_umap_decision_preserves_supplied_groups_and_ordinary_planning(tmp_path, monkeypatch, choice, invalid_port):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from agent.tools.analysis import sequence_prediction, annotation_input

    from agent.application.input_sets import ScientificInputSet
    monkeypatch.setattr(sequence_prediction, 'library', lambda: SimpleNamespace(choices=lambda: (),check=lambda entry: entry,
        entries=lambda: [dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    monkeypatch.setattr(annotation_input, 'observe', annotation_input._observe)
    calls = []
    class Model:
        model_id = 'optional-umap'
        def complete(self, *, prompt, response_schema):
            value = json.loads(prompt); calls.append(value)
            if value.get('focus') == 'outcome':
                return json.dumps(dict(**({'language': 'en'} if 'language' in response_schema['properties'] else {}),
                    support='supported', paragraphs=[dict(text='Generate UMAP? Choose Generate UMAP or Skip UMAP.',
                    kind='limitation', citations=[], comparisons=[])]))
            if 'turn_schema_version' in value:
                handle = value['dialogue']['current_turn_sources'][0]
                return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan',
                    target='annotate_scATAC_cell_types', candidates=['annotate_scATAC_cell_types', 'inspect_scATAC', 'run_snapatac2'],
                    input_files=[handle], **(dict(visualization=dict(coordinates='new',labels='new',field='result:cluster'))
                                             if choice=='generate' else {}))))
            task=value['research_context']['task']
            source=lambda target, **kw: dict(target=target,source=kw)
            steps=[]
            if choice=='generate':
                steps.append(dict(step_id='inspect',tool='inspect_scATAC',control_dependencies=[],
                    sources=[source('dataset',kind='input',input='source.' + record.resource_id)]))
                for sid,function,parent in [('features','pp.select_features','inspect'),('spectral','tl.spectral','features'),('umap','tl.umap','spectral')]:
                    steps.append(dict(step_id=sid,tool='run_snapatac2',control_dependencies=[],sources=[
                        source('dataset',**(dict(kind='input',input='source.' + record.resource_id) if parent is None else dict(kind='step_port',step=parent,source_port='dataset'))),
                        source('function_name',kind='registered_choice',choice=function)]))
            steps.append(dict(step_id='annotation',tool='annotate_scATAC_cell_types',control_dependencies=[],sources=[
                (source('source',kind='step_port',step='umap',source_port='dataset') if choice=='generate'
                 else source('source',kind='input',input='source.' + record.resource_id)),
                source('species',kind='value',value='human'),source('assembly',kind='value',value='hg38'),
                source('gene_anno',kind='input',input='genes'),source('tissue',kind='value',value='ALL'),
                source('group_column',kind='value',value='groups')]))
            if invalid_port == 'ambiguous_native_dataset' and 'repair' not in value:
                steps[2]['sources'][0]=source('dataset',kind='step',step='features')
            elif invalid_port in {'activity_source', 'groups'} and 'repair' not in value:
                # Reproduce both actual browser failures. The existing compiler
                # must reject inspection as a supplemental native annotation input.
                steps[-1]['sources'].append(source(invalid_port,kind='step_port',step='inspect',source_port='dataset'))
            assert value['user_request'] == 'Annotate using groups.'
            products = [dict(name='annotation',step_id='annotation',product='dataset',use=[])]
            if task['product_uses']:
                assert set(task['product_uses']) == {'visualization_labels', 'visualization_coordinates'}
                products[0]['use'] = ['visualization_labels']
                products.append(dict(name='umap',step_id='umap',product='dataset',use=['visualization_coordinates']))
            if invalid_port == 'omit_umap': products = products[:1]
            if invalid_port == 'omit_annotation': products = products[1:]
            if invalid_port == 'wrong_output': products[1]['product'] = 'n_cells'
            if invalid_port == 'wrong_identity': products[1]['step_id'] = 'spectral'
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',steps=steps,products=products)))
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
    if invalid_port in {'omit_umap', 'omit_annotation', 'wrong_output', 'wrong_identity'}:
        assert outcome.error.code in ('PLANNER_OUTPUT_INVALID','INVALID_WIRE_RESPONSE'), outcome.to_dict()
        if invalid_port.startswith('wrong_'):
            prefix = ['inspect','features'] + (['spectral'] if invalid_port == 'wrong_output' else [])
            assert [s.step_id for s in executor.plans[0].steps] == prefix
            state = app._application.sessions.load('session')
            assert state.current_task['operations'][len(prefix)]['failure'] == 'PLANNER_OUTPUT_INVALID'
        else:
            assert not executor.plans
        return
    plan=executor.plans[0]
    if invalid_port:
        state = app._application.sessions.load('session')
        bad = 'spectral' if invalid_port == 'ambiguous_native_dataset' else 'annotation'
        expected = 'AMBIGUOUS_SOURCE_PORT' if bad == 'spectral' else 'WRONG_SOURCE_PORT'
        ops = {op['step_id']: op for op in state.current_task['operations']}
        assert ops[bad]['failure'] == outcome.error.code == expected
        assert [s.step_id for s in plan.steps] == list(ops)[:list(ops).index(bad)]
        assert not any('repair' in row for row in calls)
        return
    assert outcome.error.code=='TEST_SCIENCE_WITHHELD',outcome.to_dict()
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


@pytest.mark.parametrize('selected', [None, 'other'])
def test_annotation_reference_component_choices_and_exact_selection(monkeypatch, tmp_path, selected):
    from agent.orchestration.semantic_compiler import ScientificInputRequired
    from agent.tools.analysis import sequence_prediction

    monkeypatch.setattr(sequence_prediction, 'library', lambda: SimpleNamespace(choices=lambda: (),check=lambda entry: entry,
        entries=lambda: [dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')]))
    rows = gene_catalog(tmp_path) + gene_catalog(tmp_path, 'other')
    from agent.application.input_sets import ScientificInputSet
    from agent.application.shared_resources import resource_evidence
    sessions = SimpleNamespace(_resources=resource_evidence(tuple(ScientificInputSet(**row) for row in rows)))
    answers = {'gene_anno_path':dict(handle=selected)} if selected else {}
    args = dict(group_column='supplied',species='NCBITaxon:9606',tissue='ALL',assembly='hg38')
    if selected is None:
        with pytest.raises(ScientificInputRequired) as failure:
            invoke(args, {}, sessions=sessions, answers=answers)
        assert {row['handle'] for row in failure.value.options} == {'genes', 'other'}
    else:
        bound = invoke(args, {}, sessions=sessions, answers=answers)
        assert bound['gene_anno_path'] == str(tmp_path/'other.gtf')
        assert bound['gene_anno_sha256'] == rows[-1]['execution_inputs']['gene_anno_sha256']


def test_unaccepted_activity_and_reuse_only_use_existing_scoped_question(monkeypatch):
    from agent.orchestration.semantic_compiler import ScientificInputRequired
    from agent.tools.analysis import sequence_prediction

    lib=SimpleNamespace(choices=lambda: (),check=lambda entry: entry,entries=lambda:[dict(kind='unified_marker_reference', version='phase6b-v2', resource={}, id='installed')])
    monkeypatch.setattr(sequence_prediction,'library',lambda:lib)
    tool=build_default_tool_registry().get('annotate_scATAC_cell_types')
    with pytest.raises(ScientificInputRequired,match='file locator alone'):
        invoke(dict(grouping_path=StepOutputRef('groups','matrix_path'),activity_path='/loose/genes.h5ad',
                    species='human',tissue='ALL'),{'groups':('run_snapatac2',dict(function_name='tl.leiden'))})
    with pytest.raises(ScientificInputRequired,match='grouping column'):
        invoke(dict(species='human',tissue='ALL'),{})


@pytest.mark.parametrize('selection', ['explicit', 'click'])
def test_uploaded_original_column_binding_and_deterministic_choice(tmp_path, monkeypatch, selection):
    import anndata as ad
    import pandas as pd
    import numpy as np
    from scipy import sparse
    from agent.tools.analysis import sequence_prediction, annotation_input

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
                handle = value['dialogue']['current_turn_sources'][0]
                if selection in ('explicit', 'species') and 'object_details' not in value:
                    return json.dumps(dict(turn_schema_version=1, decision=dict(kind='inspect_capabilities',
                        requests=[dict(object=handle)])))
                return json.dumps(dict(turn_schema_version=1,decision=dict(kind='execute_plan',target='annotate_scATAC_cell_types',
                    candidates=['annotate_scATAC_cell_types'],
                    input_files=[handle])))
            source=lambda target, **kw:dict(target=target,source=kw)
            sources=[source('source',kind='input',input='source.' + record.resource_id),
                source('species',kind='value',value='human'),source('assembly',kind='value',value='hg38'),
                source('gene_anno',kind='input',input='genes'),source('tissue',kind='value',value='ALL')]
            # Compiler binds the exact user input; no model-supplied column text.
            if selection in ('explicit', 'species') or len([c for c in calls if 'schema_version' in c])>1:
                sources.append(source('group_column',kind='value',value='my_groups'))
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',
                products=[dict(name='annotation',step_id='annotation',product='dataset',use=[])],steps=[dict(step_id='annotation',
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
    assert sum('turn_schema_version' in c for c in calls)==(1 if selection == 'click' else 2)


@pytest.fixture
def accepted_native_groupings(monkeypatch):
    """Exercise real lineage traversal with a simulated accepted publication store."""
    from agent.orchestration import prior_outputs
    from agent.application import result_reading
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
    state = SimpleNamespace(run_id=run_id, lifecycle_status=SimpleNamespace(value='SUCCEEDED'))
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

    state.plan = SimpleNamespace(steps=tuple(row[1] for row in rows.values()))
    state.steps = tuple(row[0] for row in rows.values())

    def accepted_step(store, bound_run, step, **kwargs):
        assert bound_run == run_id
        return rows[step]

    def validate(binding, **_):
        if binding != references[binding.step_id].binding:
            raise AuthorityError('Historical grouping anchor changed')

    monkeypatch.setattr(result_reading, '_accepted_step', accepted_step)
    monkeypatch.setattr(verification_authority, '_step_authority', lambda store, step, plan, state, registry: (
        None, SimpleNamespace(record={'resources': {'result_metadata': step.result}}),
        None, None))
    monkeypatch.setattr(prior_outputs, 'validate_binding', validate)
    from agent.orchestration.scientific_inputs import OperationPreparationContext
    monkeypatch.setattr(OperationPreparationContext, 'coordinate_context', lambda *a, **k: {})
    umap = references['umap'].binding
    revision = SimpleNamespace(revision_id='revision', outputs=[umap])
    sessions = SimpleNamespace(_application=SimpleNamespace(run_store=object(), registry=registry),
        _interaction_session_id='session', load=lambda _: SimpleNamespace(revisions=[revision]))
    interaction = SimpleNamespace(base_revision_id=revision.revision_id)
    return sessions, interaction, references


@pytest.mark.parametrize('planned', ['umap', 'cluster', 'alternative'])
def test_selected_grouping_is_never_replaced_by_an_ancestor(accepted_native_groupings, planned):
    sessions, interaction, refs = accepted_native_groupings
    args = dict(species='human', tissue='ALL', input_path=refs['umap'], grouping_path=refs[planned],
                activity_path=StepOutputRef('activity', 'matrix_path'))
    bound = invoke(args, {}, sessions=sessions)
    assert bound['grouping_path'] == args['grouping_path']
    assert bound['input_path'] == args['input_path']
    assert bound['activity_path'] == args['activity_path']


def test_accepted_grouping_requires_the_planned_anchor(accepted_native_groupings):
    from dataclasses import replace
    from agent.schemas.verification_authority import AuthorityError
    sessions, interaction, refs = accepted_native_groupings
    stale = replace(refs['umap'], binding=replace(refs['umap'].binding, accepted_step_sha256='0'*64))
    with pytest.raises(AuthorityError, match='anchor changed'):
        invoke(dict(species='human', tissue='ALL', input_path=refs['umap'], grouping_path=stale), {}, sessions=sessions)
