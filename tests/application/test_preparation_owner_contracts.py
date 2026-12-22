"""Selected-owner/source contracts with canonical questions and real acceptance."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from agent.application import InteractiveAgentApplication
from agent.orchestration import PlanningModelProfile, build_default_tool_registry
from agent.providers import PlanningModelFactoryRegistry
from agent.schemas import StepOutputRef, PriorOutputRef
from agent.application.session_state import Interaction
from agent.application import preparation_state as records
from test_human_epizoo_mapping import WithholdScience
from test_response_contracts import OutcomeModel


class Model:
    model_id='selected-owner-contract'
    def __init__(self, tool='run_macs3', function='bdgcmp', roles=True):
        self.tool=tool; self.function=function; self.roles=roles; self.calls=[]
    def complete(self, *, prompt, response_schema):
        value=json.loads(prompt); self.calls.append(value)
        if 'turn_schema_version' in value:
            d=dict(kind='execute_plan',target=self.tool)
            if self.roles: d['roles']=[dict(tool=self.tool,port='dataset',source='source.0')]
            return json.dumps(dict(turn_schema_version=1,decision=d))
        if 'semantic_prompt_version' in value:
            return json.dumps(dict(schema_version=4,decision=dict(kind='plan',steps=[dict(
                step_id='method',tool=self.tool,sources=[dict(target='dataset',source=dict(kind='input',input='input_path')),
                dict(target='function_name',source=dict(kind='registered_choice',choice=self.function))],control_dependencies=[])])))
        if 'output_selection_schema_version' in value:
            return json.dumps(dict(outputs=[dict(name='result',step_id='method',output_key='matrix_path' if self.tool in ('run_scanpy','run_episcanpy','run_snapatac2') else 'table_path')]))
        return OutcomeModel('Provide the requested input. Scientific execution has not started.').complete(prompt=prompt,response_schema=response_schema)
    def close(self): pass


def setup(tmp_path, model, registry=None):
    registry=registry or build_default_tool_registry(); executor=WithholdScience(registry)
    app=InteractiveAgentApplication(tmp_path/'workspace',registry=registry,executor=executor,
        approved_source_roots=(tmp_path,),model_profiles=(PlanningModelProfile('offline','scripted',model.model_id),),
        default_profile_id='offline',planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda _:model}))
    app.create_session('session')
    return app,executor


@pytest.mark.parametrize('package,function,steps,expected', [
    (None, 'tl.umap', [('run_scanpy', 'pp.neighbors'), ('run_scanpy', 'tl.umap')], 'TEST_SCIENCE_WITHHELD'),
    (None, 'tl.umap', [('run_snapatac2', 'tl.umap')], 'TEST_SCIENCE_WITHHELD'),
    ('SnapATAC2', 'tl.umap', [('run_scanpy', 'pp.neighbors'), ('run_scanpy', 'tl.umap')], 'PLANNER_OUTPUT_INVALID'),
    ('Scanpy', 'tl.umap', [('run_episcanpy', 'pp.neighbors'), ('run_scanpy', 'tl.umap')], 'TEST_SCIENCE_WITHHELD'),
    ('Scanpy', 'tl.umap', [('run_episcanpy', 'pp.neighbors'), ('run_scanpy', 'tl.tsne')], 'PLANNER_OUTPUT_INVALID'),
    (None, 'tl.umap', [('run_scanpy', 'pp.neighbors'), ('run_scanpy', 'tl.tsne')], 'PLANNER_OUTPUT_INVALID'),
    (None, 'pp.normalize_total', [('run_scanpy', 'pp.normalize_total')], 'TEST_SCIENCE_WITHHELD'),
    (None, 'pp.pca', [('run_episcanpy', 'tl.pca')], 'TEST_SCIENCE_WITHHELD'),
])
def test_registered_plan_preserves_explicit_requirements_without_binding_the_tool_hint(
        tmp_path, package, function, steps, expected):
    target = {'pp.normalize_total': 'run_episcanpy', 'pp.pca': 'run_scanpy'}.get(
        function, 'run_scanpy' if package == 'Scanpy' else 'run_snapatac2')
    literal = {'tl.umap': 'UMAP', 'pp.pca': 'PCA'}.get(function, function.rsplit('.', 1)[-1])
    prompt = f'Use {package} for {literal}.' if package else f'Compute {literal}.'
    start = prompt.index(literal)

    class Candidate(Model):
        def complete(self, *, prompt, response_schema):
            value = json.loads(prompt)
            self.calls.append(value)
            if 'turn_schema_version' in value:
                decision = dict(kind='execute_plan', target=target,
                    arguments=[dict(tool=target, argument='function_name', native_function=function,
                        value=function, literal=literal, start=start, end=start + len(literal))])
                offered = response_schema['$defs'].get('requested_implementation_name')
                if package:
                    assert offered['enum'] == [package]
                    decision['implementation_evidence'] = package
                else:
                    assert offered is None
                return json.dumps(dict(turn_schema_version=1, decision=decision))
            if 'semantic_prompt_version' in value:
                from agent.orchestration.native_parameters import input_name
                planned = []
                for index, (tool, name) in enumerate(steps):
                    dataset = (dict(kind='step_port', step='step0', source_port='dataset') if index
                               else dict(kind='input', input='input_path'))
                    selector = (dict(kind='input', input=input_name(tool, name, 'function_name'))
                                if (tool, name) == (target, function)
                                else dict(kind='registered_choice', choice=name))
                    planned.append(dict(step_id=f'step{index}', tool=tool, control_dependencies=[], sources=[
                        dict(target='dataset', source=dataset),
                        dict(target='function_name', source=selector)]))
                return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=planned)))
            if 'output_selection_schema_version' in value:
                return json.dumps(dict(outputs=[dict(name='result', step_id=f'step{len(steps) - 1}', output_key='matrix_path')]))
            return OutcomeModel('Analysis has not started.').complete(prompt=prompt, response_schema=response_schema)

    model = Candidate()
    app, executor = setup(tmp_path, model)
    source = tmp_path/'cells.h5ad'
    ad.AnnData(np.arange(40, dtype='float32').reshape(10, 4), obsm={'X_spectral': np.ones((10, 3))}).write_h5ad(source)
    result = app.submit_turn('session', 'task', prompt, expected_generation=0,
                             execution_inputs={'input_path': str(source)})
    assert result.error.code == expected, result.to_dict()
    state = app._application.sessions.load('session')
    ready = expected == 'TEST_SCIENCE_WITHHELD'
    assert state.interactions[-1].admitted['preparation_result']['status'] == ('READY' if ready else 'INVALID')
    assert len(executor.plans) == ready
    assert len(state.turns) == ready
    if ready:
        assert [(s.tool_name, s.arguments['function_name']) for s in executor.plans[0].steps] == steps
    assert sum('semantic_prompt_version' in call for call in model.calls) == 1


@pytest.mark.parametrize('supplied',[False,True])
def test_missing_macs_control_has_file_control_and_exact_candidate_continuation(tmp_path,supplied):
    model=Model(); app,executor=setup(tmp_path,model)
    members=[]
    for name in ('treatment','control') if supplied else ('treatment',):
        path=tmp_path/(name+'.tsv');path.write_text('chr1\t0\t10\t1\n')
        record=app.resources.register(name,path,input_type='attachment',label=name,session_id='session',attribution='controlled fixture')
        members.append(record.resource_id)
    group=app.resources.compose_group(members,attachment_candidates=True)
    first=app.submit_turn('session','task','Compare these signal tracks.',expected_generation=0,registered_input=group)
    assert first.status=='clarification',first.to_dict()
    state=app._application.sessions.load('session'); candidate=state.interactions[-1].preparation['candidate_id']
    options=[o for o in first.clarification_choices if o['argument']=='control_path' and o.get('source_input')]
    assert options and all(o.get('source_input') for o in options)
    chosen=next(o for o in options if o['label']==('control' if supplied else 'treatment'))
    done=app.submit_turn('session','answer','',expected_generation=0,
        clarification_choice=dict(question_turn_id='task',handle=chosen['handle']))
    assert done.error.code=='TEST_SCIENCE_WITHHELD',done.to_dict()
    assert len(executor.plans)==1
    assert executor.plans[0].steps[0].arguments['control_path']==str(tmp_path/('control.tsv' if supplied else 'treatment.tsv'))
    assert sum('turn_schema_version' in c for c in model.calls)==1
    assert sum('semantic_prompt_version' in c for c in model.calls)==1
    state=app._application.sessions.load('session')
    assert state.interactions[-1].preparation['candidate_id']==candidate


def test_empty_external_file_requirement_has_upload_action(tmp_path):
    from agent.orchestration.scientific_inputs import parameter_requirements
    tool=build_default_tool_registry().get('run_macs3')
    requirement,=parameter_requirements(tool,('control_path',))
    assert requirement.kind=='external_input'
    from agent.application.scientific_preparation import _owner_requirements
    r,=_owner_requirements('candidate','step',tool,{'function_name':'bdgcmp'},
        __import__('agent.orchestration.scientific_inputs',fromlist=['ScientificInputRequired']).ScientificInputRequired(requirement))
    turn=Interaction('q','compare',None,0,{})
    start=records.start('s',turn,'compare')
    turn=replace(turn,preparation=start,admitted=dict(preparation_result=records.question(start,turn,[r])))
    action,=records.choices(turn)
    assert action['action']=='upload_source' and action['argument']=='control_path'


def test_qc_population_question_resumes_exact_candidate_without_replanning(tmp_path):
    model=Model('run_snapatac2','pp.filter_cells',roles=False)
    app,executor=setup(tmp_path,model)
    source=tmp_path/'source.h5ad'
    data=ad.AnnData(np.eye(4))
    data.obs['n_fragment']=[300,500,1000,2000]
    data.obs['tsse']=[2.0,3.0,6.0,9.0]
    data.write_h5ad(source)
    first=app.submit_turn('session','task','Filter these cells.',expected_generation=0,
                          execution_inputs={'input_path':str(source)})
    assert first.status=='clarification',first.to_dict()
    before=app._application.sessions.load('session').interactions[0]
    choices=[option for option in first.clarification_choices if option['argument']=='qc_population']
    assert choices
    choice=next(option for option in choices if option.get('value')=='uncalled_single_sample')
    done=app.submit_turn('session','answer','',expected_generation=0,
        clarification_choice=dict(question_turn_id='task',handle=choice['handle']))
    assert done.error.code=='TEST_SCIENCE_WITHHELD',done.to_dict()
    assert executor.plans[0].steps[0].arguments['qc_selection']['method']=='otsu'
    after=app._application.sessions.load('session').interactions
    assert after[-1].preparation['candidate_id']==before.preparation['candidate_id']
    assert sum('semantic_prompt_version' in call for call in model.calls)==1


def test_byte_transparency_is_explicit_and_invalid_metadata_is_rejected():
    from agent.application.source_observations import identity_source
    from agent.orchestration.registry import ToolRegistry
    registry=build_default_tool_registry(); tool=registry.get('inspect_scATAC')
    selected={'inspect':('inspect_scATAC',dict(path='/same.h5ad')),
        'transform':('run_scanpy',dict(input_path='/same.h5ad',function_name='pp.log1p'))}
    assert identity_source(StepOutputRef('inspect','input_path'),selected,registry)=='/same.h5ad'
    assert identity_source(StepOutputRef('transform','matrix_path'),selected,registry) is None
    producer=replace(tool.semantic_planning.producer_ports[0],identity_from_port='absent')
    with pytest.raises(ValueError,match='transparent'):
        ToolRegistry((replace(tool,semantic_planning=replace(tool.semantic_planning,producer_ports=(producer,))),))


def test_cicero_existing_representation_offers_actual_obsm(tmp_path):
    from agent.orchestration.scientific_inputs import OperationPreparationContext,ScientificInputRequired
    path=tmp_path/'source.h5ad'; data=ad.AnnData(np.eye(4));data.obsm['X_umap']=np.ones((4,2));data.write_h5ad(path)
    registry=build_default_tool_registry(); tool=registry.get('run_cicero_cds')
    args=dict(input_path=str(path),function_name='make_cicero_cds')
    context=OperationPreparationContext(tool,'method',registry,{}, {},{},[],None,None,{})
    with pytest.raises(ScientificInputRequired) as missing:tool.preparation_owner(args,context)
    req,=missing.value.requirements
    from agent.application.scientific_preparation import source_field_offers
    offers=source_field_offers(registry,Interaction('q','make cicero',None,0,{}),(),tool,req.argument,args,{})
    assert [o['value'] for o in offers]==['X_umap']
    assert offers[0]['source_field']['axis']=='obsm'


def test_accepted_h5ad_observation_uses_actual_published_object_and_explicit_store(tmp_path,monkeypatch):
    from agent.application import ResearchAgentApplication,OutputSelection
    from agent.application.workspace import ManagedWorkspace
    from agent.orchestration import AgentPlan,AgentRequest,PlanStep
    from agent.orchestration.prior_outputs import bind_output
    from agent.tools.analysis import native_matrix
    from agent.tools import _native_process
    from agent.application.source_observations import existing_object
    path=tmp_path/'source.h5ad';ad.AnnData(np.eye(3),obs=pd.DataFrame({'original':['a','b','a']},index=['a','b','c'])).write_h5ad(path)
    def native(self, args, stage, matrix, *, direct_input):
        import anndata as ad
        matrix = ad.read_h5ad(direct_input['path'] if direct_input else stage / 'input.h5ad')
        matrix.obs['produced_group']=pd.Categorical(['x','y','x']);del matrix.obs['original']
        matrix.write_h5ad(stage/'result.h5ad')
        return dict(n_cells=matrix.n_obs, n_features=matrix.n_vars, completion='succeeded',versions={'scanpy':'SIMULATED'},implementation=[],native_output_type='NoneType',result_slots=[],measurement='unchanged fixture')
    monkeypatch.setattr(native_matrix.MatrixPackage,'native',native)
    monkeypatch.setattr(_native_process,'call',lambda operation,arguments,local:local())
    root=tmp_path/'workspace';out=root/'runs'/ManagedWorkspace.run_digest('first:run')/'scientific'/'method'
    class Planner:
        def plan(self,request,registry):
            return AgentPlan('p',request.request_id,'fixture',(PlanStep('method','run_scanpy',dict(input_path=str(path),output_dir=str(out),function_name='pp.log1p')),))
    app=ResearchAgentApplication(root,planner=Planner());app.sessions.create('s')
    state=app.sessions.run('s','first',AgentRequest('first','produce fixture',{}),(OutputSelection('result','method','matrix_path'),),expected_generation=0)
    assert state.turn('first').status=='activated',app.run_store.load('first:run').errors
    binding=bind_output(app.run_store,app.registry,'first:run','method','dataset')
    reference=PriorOutputRef(binding,'matrix_path')
    observed=existing_object(reference,{},app.registry,store=app.run_store)
    assert observed.path!=str(path) and observed.accepted_binding==binding
    assert observed.fields('obs')==('produced_group',)
    from agent.application.scientific_preparation import source_field_offers
    tool=app.registry.get('evaluate_cell_clustering')
    offers=source_field_offers(app.registry,Interaction('q','evaluate',None,1,{}),(),tool,'label_key',
        dict(reference_h5ad_path=reference),{},store=app.run_store)
    assert [o['value'] for o in offers]==['produced_group']
    assert offers[0]['source_field']['accepted_binding']==binding.to_dict()
    Path(observed.path).write_bytes(Path(observed.path).read_bytes()+b'changed')
    with pytest.raises(ValueError):observed.fields('obs')
    with pytest.raises(ValueError):existing_object(reference,{},app.registry,store=app.run_store)


def test_selected_chromvar_owner_has_exact_slots_and_qualified_resources(tmp_path, monkeypatch):
    from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificInputRequired
    from agent.tools.analysis import sequence_reference
    path=tmp_path/'source.h5ad'; data=ad.AnnData(np.eye(3))
    data.uns.update(assembly='hg38', coordinate_system='zero_based_half_open', matrix_semantics='normalized')
    data.layers['counts']=np.eye(3);data.write_h5ad(path)
    entries=[dict(kind='genome',id='genome.'+str(i),label='genome '+str(i),files=[],
        resource=dict(assembly='hg38',species=dict(taxonomy_id=9606))) for i in range(2)]
    monkeypatch.setattr(sequence_reference,'qualified_genome_entries',lambda:entries)
    registry=build_default_tool_registry();tool=registry.get('compute_motif_accessibility')
    context=OperationPreparationContext(tool,'method',registry,{}, {},{},[],None,None,{})
    with pytest.raises(ScientificInputRequired) as missing:
        tool.preparation_owner(dict(input_path=str(path)),context)
    reqs={r.argument:r for r in missing.value.requirements}
    assert reqs['count_slot'].choices==('X','layers/counts')
    assert reqs['matrix_semantics'].choices==('peak_counts','fragment_counts','insertion_counts','binary_accessibility')
    assert [o['value'] for o in reqs['genome_resource'].offers]==['genome.0','genome.1']
    assert {'source:bytes','declaration:assembly','declaration:taxonomy_id'} <= set(reqs['genome_resource'].dependencies)
    assert missing.value.bindings==dict(input_path=str(path))


def test_selected_genome_retains_finite_motif_choices_and_taxonomy_conflict(tmp_path, monkeypatch):
    from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificInputRequired, ScientificDiagnostic
    from agent.tools.analysis import sequence_reference
    path=tmp_path/'source.h5ad';data=ad.AnnData(np.eye(3));data.uns.update(assembly='hg38',coordinate_system='zero_based_half_open');data.write_h5ad(path)
    entries=[dict(kind='genome',id='genome.'+str(i),label='genome '+str(i),files=[],resource=dict(assembly='hg38',species=dict(taxonomy_id=9606))) for i in range(2)]
    entries += [dict(kind='motif_collection',id='motif.'+str(i),label='motif '+str(i),files=[],resource=dict(applicable_taxonomy_ids=[9606])) for i in range(2)]
    monkeypatch.setattr(sequence_reference,'qualified_genome_entries',lambda:entries)
    registry=build_default_tool_registry();tool=registry.get('run_motifmatchr')
    context=OperationPreparationContext(tool,'method',registry,{}, {},{},[],None,None,{})
    args=dict(input_path=str(path),genome_resource='genome.0')
    with pytest.raises(ScientificInputRequired) as missing:tool.preparation_owner(args,context)
    req,=missing.value.requirements
    assert req.argument=='motif_collection' and [o['value'] for o in req.offers]==['motif.0','motif.1']
    with pytest.raises(ScientificDiagnostic,match='Declared species'):
        tool.preparation_owner(dict(args,taxonomy_id=10090),context)

    monkeypatch.setattr(sequence_reference,'qualified_genome_entries',lambda:[entries[0],entries[2]])
    with pytest.raises(ScientificDiagnostic,match='Declared species'):
        tool.preparation_owner(dict(args,taxonomy_id=10090),context)


def confirm_settings(app, turn, edits=None, choices=None):
    options = turn.clarification_choices
    items = turn.preparation_question.get('items')
    keys = [r['requirement_id'] for r in items] if items else [turn.preparation_question['requirement_id']]
    settings, handles = [], []
    for key in keys:
        offered = [c for c in options if c['requirement_id'] == key]
        c = offered[0]
        arg = c['argument']
        if c.get('action') == 'parameter':
            settings.append(dict(tool=c['tool'], step_id=c['step_id'], argument=arg,
                                 value=(edits or {}).get(arg, c.get('previous_value'))))
        elif choices and arg in choices:
            c = next(o for o in offered if o['choice_identity'] == choices[arg])
        handles.append(c['handle'])
    selection = dict(handles=handles) if items else dict(handle=handles[0])
    return app.submit_turn(turn.session_id, turn.turn_id+'-review', '', expected_generation=turn.base_generation,
        clarification_choice=dict(question_turn_id=turn.turn_id, **selection), parameter_overrides=settings)


def representation_confirmation(tmp_path, monkeypatch, language='en'):
    from agent.tools.analysis import cell_representation as representation

    class TrainingModel(Model):
        def complete(self, *, prompt, response_schema):
            public = json.loads(prompt)
            if 'turn_schema_version' in public:
                self.calls.append(public)
                utterance = public['utterance']
                if utterance == 'Actually, these cells are 小鼠.':
                    assert public['dialogue']['pending_prerequisite']['correction']
                    argument = dict(tool=self.tool, argument='species', literal='小鼠', native_function=None,
                                    start=utterance.index('小鼠'), end=utterance.index('小鼠') + 2)
                    decision = dict(kind='answer_parameters', pending='@parameters', arguments=[argument])
                else:
                    arguments = [dict(tool=self.tool, argument='method', literal='EpiAgent', value='epiagent',
                                      native_function=None, start=0, end=8)]
                    for name, literal in [('steps', '9'), ('batch_size', '7')]:
                        start = utterance.index(literal)
                        arguments.append(dict(tool=self.tool, argument=name, literal=literal,
                                              native_function=None, start=start, end=start + 1))
                    decision = dict(kind='execute_plan', target=self.tool, arguments=arguments)
                return json.dumps(dict(turn_schema_version=1, decision=decision, language=language))
            if 'semantic_prompt_version' in public:
                self.calls.append(public)
                sources = [dict(target='dataset', source=dict(kind='input', input='input_path'))]
                return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[
                    dict(step_id='train', tool=self.tool, sources=sources, control_dependencies=[])])))
            if 'output_selection_schema_version' in public:
                return json.dumps(dict(outputs=[dict(name='model', step_id='train', output_key='manifest_path')]))
            return super().complete(prompt=prompt, response_schema=response_schema)

    entries = [dict(id=method + species, kind='representation_model',
                    resource=dict(method=method, species=species, assembly=assembly))
               for method, species, assembly in [('epiagent', 'human', 'hg38'), ('epizoo', 'mouse', 'mm10')]]
    monkeypatch.setattr(representation, 'library', lambda: SimpleNamespace(
        entries=lambda: entries, check=lambda entry: entry['resource']))
    model = TrainingModel(representation.TRAIN, roles=False)
    app, executor = setup(tmp_path, model)
    matrix = tmp_path / 'cells.h5ad'
    data = ad.AnnData(np.eye(3))
    data.uns['matrix_semantics'] = 'fragment_counts'
    data.write_h5ad(matrix)
    initial = app.submit_turn('session', 'original', 'EpiAgent unsupervised fine-tuning for 9 steps with batch size 7.',
                              expected_generation=0, execution_inputs={'input_path': str(matrix)})
    assert initial.status == 'clarification', initial.to_dict()
    assert [option.get('value') for option in initial.clarification_choices
            if option['argument'] == 'species'] == ['human']
    return app, executor, model, matrix, initial


def test_representation_confirmation_correction_reuses_the_candidate(tmp_path, monkeypatch):
    app, executor, model, matrix, initial = representation_confirmation(tmp_path, monkeypatch)
    corrected = app.submit_turn('session', 'correction', 'Actually, these cells are 小鼠.',
        expected_generation=0, clarification_choice=dict(question_turn_id='original',
            handle=initial.preparation_question['correction_handle']))
    assert corrected.status == 'clarification', corrected.to_dict()
    alternate = next(option for option in corrected.clarification_choices if option['argument'] == 'method')
    assert alternate['value'] == 'epizoo'
    assert 'incompatible' in corrected.preparation_question['text']
    switched = app.submit_turn('session', 'switch', '', expected_generation=0,
        clarification_choice=dict(question_turn_id='correction', handle=alternate['handle']))
    assert switched.status == 'clarification', switched.to_dict()
    assembly, = [option for option in switched.clarification_choices if option['argument'] == 'assembly']
    assert assembly['value'] == 'mm10'
    assert not executor.plans
    review = app.submit_turn('session', 'assembly', '', expected_generation=0,
        clarification_choice=dict(question_turn_id='switch', handle=assembly['handle']))
    assert not executor.plans
    done = confirm_settings(app, review)
    assert done.error.code == 'TEST_SCIENCE_WITHHELD', done.to_dict()
    state = app._application.sessions.load('session')
    origin, correction, switch, assembly_turn, confirmed = state.interactions
    assert len({row.preparation['candidate_id'] for row in (origin, correction, switch, confirmed)}) == 1
    assert origin.admitted['inputs'] == confirmed.admitted['inputs']
    plan, = executor.plans
    step, = plan.steps
    expected = dict(method='epizoo', species='mouse', assembly='mm10',
                    batch_size=7, steps=9, input_path=str(matrix))
    assert {key: step.arguments[key] for key in expected} == expected
    assert sum('semantic_prompt_version' in call for call in model.calls) == 1


def test_sankey_compiles_five_exact_captured_sources(tmp_path):
    tool = 'evaluate_cell_predictions'
    stages = json.dumps([f'source.{i}:label' for i in (0, 1, 2, 3, 4, 0)])
    utterance = 'Create a Sankey for ' + stages

    class Candidate(Model):
        def complete(self, *, prompt, response_schema):
            payload = json.loads(prompt)
            if 'turn_schema_version' in payload:
                return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan', target=tool,
                    roles=[dict(tool=tool, port='predictions', source='source.0')],
                    arguments=[dict(tool=tool, argument='label_stages', literal=stages,
                                    start=utterance.index(stages), end=len(utterance))])))
            if 'semantic_prompt_version' in payload:
                selectors = [dict(target=port, source=dict(kind='input', input=argument))
                             for port, argument in [('predictions', 'input_path'), ('label_stages', 'label_stages')]]
                selectors.append(dict(target='evaluation', source=dict(kind='registered_choice', choice='label_correspondence')))
                return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[dict(
                    step_id='sankey', tool=tool, sources=selectors, control_dependencies=[])])))
            if 'output_selection_schema_version' in payload:
                outputs = [dict(name='Label correspondence', step_id='sankey', output_key='manifest_path')]
                return json.dumps(dict(outputs=outputs, **({'retain': []}
                    if payload['output_selection_schema_version'] == 2 else {})))
            return super().complete(prompt=prompt, response_schema=response_schema)

    app, executor = setup(tmp_path, Candidate(tool=tool))
    sources = []
    for i in range(5):
        path = tmp_path / f'source-{i}.h5ad'
        ad.AnnData(obs=pd.DataFrame({'label': ['A', 'B']}, index=['a', 'b'])).write_h5ad(path)
        sources.append(app.resources.register(f's{i}', path, input_type='h5ad', label=path.name,
                                              session_id='session', attribution='controlled fixture'))
    group = app.resources.compose_group([source.resource_id for source in sources], attachment_candidates=True)
    outcome = app.submit_turn('session', 'task', utterance, expected_generation=0, registered_input=group)
    assert outcome.error and outcome.error.code == 'TEST_SCIENCE_WITHHELD', outcome.to_dict()
    args = executor.plans[0].steps[0].arguments
    assert args['stage_sources'] == {
        f'source.{i}': {'path': source.source_path, 'sha256': source.source_sha256}
        for i, source in enumerate(sources)}
