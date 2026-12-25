"""Controlled interpretation, real preparation and plan preflight. No model execution."""
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
from test_preparation_owner_contracts import confirm_settings

from agent.application import InteractiveAgentApplication
from agent.application.shared_resources import ScientificResourceLibrary
from agent.orchestration import PlanningModelProfile
from agent.providers import PlanningModelFactoryRegistry
from agent.tools._file_identity import file_closure
from agent.tools.analysis import cell_representation as rep, perturbation_panel as panel
from agent.tools.analysis.unified_annotation import Gene, Vocabulary
from test_session_scientific_context import Replay, request_source
from test_interpretation_protocol import execute

TRAIN = rep.PT_TRAIN
SUBSET = 'subset_cells'
SETTINGS = dict(method='epiagent', species='human', assembly='hg38', matrix_semantics='peak_counts',
                steps=60, save_steps=50, batch_size=2, learning_rate=5e-5, warmup_steps=10,
                feature_mode='all', ot_max_iterations=10000000)


class Proposal(Replay):
    target = TRAIN
    subset = False
    keep_subset = False
    current = False
    arguments = ()

    def complete(self, *, prompt, response_schema):
        value = json.loads(prompt)
        if 'turn_schema_version' in value:
            self.calls.append(value)
            self.files = value['dialogue'].get('current_turn_sources', [])
            return json.dumps(dict(turn_schema_version=1, language='zh', decision=dict(
                kind='execute_plan', target=self.target, candidates=[self.target, SUBSET], input_files=self.files, input_results=[])))
        if 'semantic_prompt_version' in value:
            self.calls.append(value)
            sources = [] if self.current else [request_source('dataset', self.files[0])]
            steps = []
            if self.subset:
                steps.append(dict(step_id='population', tool=SUBSET, sources=sources, control_dependencies=[]))
                sources = [dict(target='dataset', source=dict(kind='step_port', step='population', source_port='dataset'))]
            if self.keep_subset:
                sources = [request_source('dataset', self.files[0])]
                if self.independent_qc:
                    steps.append(dict(step_id='reference', tool=SUBSET, control_dependencies=[],
                        sources=sources+[dict(target='criteria', source=dict(kind='json',
                            json=json.dumps(dict(field_1='batch', notna_1=True))))]))
                    sources = [dict(target='dataset',source=dict(kind='step_port', step='reference',source_port='dataset'))]
            for argument in self.arguments:
                op = steps[0]['sources'] if argument['tool'] == SUBSET else sources
                if 'items' in argument:
                    setting = argument['items']
                elif 'members' in argument:
                    setting = {member['name']:member['literal'] for member in argument['members']}
                else:
                    setting = argument.get('value', argument.get('literal'))
                op.append(dict(target=argument['argument'],source=dict(kind='json',json=json.dumps(setting))))
            if self.target in (TRAIN, rep.OSP_TRAIN):
                catalog = value['research_context']['task']['shared_resources']
                base, = [r for r in catalog if r['kind'] == 'representation_model']
                sources.append(dict(target=base['argument'],source=dict(kind='value',value=base['id'])))
            steps.append(dict(step_id='fit', tool=self.target, sources=sources, control_dependencies=[]))
            products = [dict(name='trained', step_id=steps[-1]['step_id'],
                             product=value['products'][self.target]['complete'], use=[])]
            if self.keep_subset:
                subset = next(op for op in steps if op['step_id'] == 'population')
                assert 'dataset' in value['products'][SUBSET]['choices']
                products.append(dict(name='Requested cells', step_id=subset['step_id'], product='dataset', use=[]))
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', products=products, steps=steps)))
        return super().complete(prompt=prompt, response_schema=response_schema)


def application(tmp_path, monkeypatch, provider):
    from agent.tools import _native_process
    monkeypatch.setattr(_native_process, "call", lambda operation, arguments, local: local())
    catalog = ScientificResourceLibrary(tmp_path/'library')
    paths = {key: tmp_path/key for key in ('checkpoint', 'vocabulary', 'frequency')}
    for key, path in paths.items():
        path.write_text(key)
    catalog.install('representation_model', dict(method='epiagent', species='human', assembly='hg38',
        files={k:file_closure([v])[0] for k,v in paths.items()}),
        label='panel', version='1', provenance='synthetic', usage='binding only')
    monkeypatch.setattr(rep, 'library', lambda:catalog)
    app = InteractiveAgentApplication(tmp_path/'workspace', approved_source_roots=(tmp_path,), scientific_resource_root=tmp_path/'library',
        model_profiles=(PlanningModelProfile('offline','scripted',provider.model_id),), default_profile_id='offline',
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda _:provider}))
    app.create_session('s')
    plans = []
    executor = app._application.runtime.executor
    original = executor.execute
    def withhold(plan, **kwargs):
        if any(step.tool_name in (TRAIN, rep.OSP_TRAIN) for step in plan.steps):
            from agent.orchestration.executor import ExecutionOutcome
            from agent.orchestration.error_policy import classified_agent_error
            from agent.schemas import ErrorCategory
            assert executor.preflight(plan).passed
            plans.append(plan)
            return ExecutionOutcome((), (classified_agent_error(category=ErrorCategory.USER_INPUT_ERROR,
                code='TEST_SCIENCE_WITHHELD', exception_type='TestBoundary'),), ())
        assert all(step.tool_name == SUBSET for step in plan.steps)
        return original(plan, **kwargs)
    monkeypatch.setattr(executor, 'execute', withhold)
    return app, plans


def upload(app, path):
    record = app.resources.register('source',path,input_type='h5ad',label='Reference',session_id='s',attribution='test')
    group = app.resources.compose_group([record.resource_id], attachment_candidates=True)
    return dict(registered_input=group, attachment_ids=[record.resource_id])


def settings(**kwargs):
    return [dict(step_id='fit',tool=TRAIN, argument=k, value=v) for k,v in kwargs.items()]


def choose(app, previous, turn, question, value, *, generation=0):
    options = question.clarification_choices
    assert options, question.to_dict()
    option, = [o for o in options if o.get('choice_identity') == value or o.get('value') == value]
    return app.submit_turn('s', turn, '', expected_generation=generation,
        clarification_choice=dict(question_turn_id=previous, handle=option['handle']))


@pytest.fixture
def lab(tmp_path, monkeypatch):
    vocab = Vocabulary([Gene('HGNC:1','SUN',aliases=('SOL',)), Gene('HGNC:2','MOON'), Gene('HGNC:3','STAR')])
    monkeypatch.setattr(panel, 'hgnc_resource', lambda _:dict(path='fixture'))
    monkeypatch.setattr(panel, 'vocabulary', lambda *_:vocab)
    data = ad.AnnData(np.eye(6))
    data.obs['treatment'] = ['vehicle', 'SUN', 'MOON', 'STAR', 'STAR', 'vehicle']
    data.obs['batch'] = ['x','x','x','y','y','y']
    path = tmp_path/'panel.h5ad'
    data.write_h5ad(path)
    provider = Proposal()
    app, plans = application(tmp_path, monkeypatch, provider)
    return app, plans, provider, path


def test_holdout(lab):
    app, plans, provider, path = lab
    text = 'Keep MOON and STAR for prediction only.'
    provider.arguments = [dict(tool=TRAIN, argument='held_out_genes', items=['MOON','STAR'], evidence=text)]
    result = app.submit_turn('s','initial',text,expected_generation=0, **upload(app,path),
        parameter_overrides=settings(**SETTINGS))
    assert result.status == 'clarification', result.to_dict()
    result = choose(app,'initial','field',result,'treatment')
    assert {o['value'] for o in result.clarification_choices} == {'vehicle','SUN','MOON','STAR'}
    result = choose(app,'field','control',result,'vehicle')
    result = confirm_settings(app, result)
    assert plans, result.to_dict()
    step, = plans[0].steps
    assert step.arguments['input_path'] == str(path)
    assert step.arguments['training_genes'] == ('SUN',)
    assert 'held_out_genes' not in step.arguments
    assert all(step.arguments[k] == v for k,v in SETTINGS.items())



@pytest.mark.parametrize('remove', [False, True])
def test_explicit_reference_and_supervision(lab, remove):
    app, plans, provider, path = lab
    provider.subset = remove
    if remove:
        provider.arguments = [dict(tool=SUBSET, argument='criteria',
                                   value=dict(field_1='treatment', out_1_1='STAR'))]
    else:
        provider.arguments = [dict(tool=TRAIN, argument='held_out_genes', items=['STAR'])]
    result = app.submit_turn('s', 'initial',
        'Remove STAR cells.' if remove else 'Withhold STAR labels only.',
        expected_generation=0, **upload(app, path), parameter_overrides=settings(
            **SETTINGS, condition_column='treatment', control_label='vehicle',
            **({'supervision': 'all'} if remove else {})))
    result = confirm_settings(app, result)
    assert plans, result.to_dict()
    fit = plans[0].steps[-1]
    assert fit.arguments['training_genes'] == ('MOON', 'SUN')
    state = app._application.sessions.load('s')
    operations = state.current_task['operations']
    submitted = [step for turn in state.turns for step in app._application.run_store.load(turn.run_id).plan.steps]
    assert [(op['step_id'], op['tool_name']) for op in operations] == [
        (step.step_id, step.tool_name) for step in submitted]
    if remove:
        subset, _ = submitted
        assert fit.arguments['input_path'].binding.step_id == subset.step_id
        from agent.tools.analysis.cell_subsetting import positions
        obs = ad.read_h5ad(path).obs
        assert list(obs.index[positions(obs, subset.arguments['filters'])]) == ['0', '1', '2', '5']
    else:
        assert len(plans[0].steps) == 1 and fit.arguments['input_path'] == str(path)
        assert list(ad.read_h5ad(path).obs['treatment']).count('STAR') == 2


def test_changed_reference_after_condition_selection(lab):
    app, plans, provider, path = lab
    result = app.submit_turn('s','initial','Hold out one gene',expected_generation=0, **upload(app,path),
        parameter_overrides=settings(**SETTINGS, held_out_genes=['SUN']))
    result = choose(app,'initial','field',result,'treatment')
    with path.open('ab') as stream:
        stream.write(b'changed')
    result = choose(app,'field','control',result,'vehicle')
    assert result.status == 'failed' and not plans


def test_explicit_all(lab):
    app, plans, provider, path = lab
    result = app.submit_turn('s','initial','Train on every perturbation.',expected_generation=0, **upload(app,path),
        parameter_overrides=settings(**SETTINGS, condition_column='treatment', control_label='vehicle', supervision='all'))
    result = confirm_settings(app, result)
    assert plans, result.to_dict()
    step, = plans[0].steps
    assert step.arguments['training_genes'] == ('MOON','STAR','SUN')
    assert 'supervision' not in step.arguments


def test_canonical_split_conflicts_and_aliases():
    vocab = Vocabulary([Gene('HGNC:1','SUN', aliases=('SOL','shared')),
                        Gene('HGNC:2','MOON', aliases=('shared',)), Gene('HGNC:3','STAR')])
    def selection(**values):
        return panel.supervision({'SUN','MOON'},vocab,**values)

    assert selection(positive=['SOL'],held_out=['MOON']) == ['SUN']
    assert selection(held_out=['SOL']) == ['MOON']
    assert selection() == ['MOON','SUN']
    for value in ([], ['SUN','MOON'], ['SUN','SOL'], ['STAR'], ['shared'], ['missing']):
        with pytest.raises(ValueError):
            selection(held_out=value)
    with pytest.raises(ValueError):
        selection(positive=[])
    with pytest.raises(ValueError):
        selection(positive=['SUN'],held_out=['SOL'])
    with pytest.raises(ValueError):
        selection(all_genes=True,held_out=['SOL'])


def test_checkpoint_preparation_preserves_supervision(lab,monkeypatch):
    from agent.orchestration import prior_outputs
    from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificDiagnostic
    from agent.tools.models import training_checkpoint

    app, _, _, path = lab
    registry = app._application.registry
    ctx = OperationPreparationContext(registry.get(TRAIN),'fit',registry,{}, {}, {}, [],None,None)
    args = dict(**SETTINGS, input_path=str(path), condition_column='treatment',control_label='vehicle')
    args['model_resource_id'] = app.resources.library.entries()[0]['id']
    previous = rep.prepare_operation(dict(args,held_out_genes=['SOL']),ctx,tool=TRAIN)
    checkpoint = 'a'*64
    monkeypatch.setattr(prior_outputs, 'training_attempts', lambda *a,**kw:[({},previous,{})])
    monkeypatch.setattr(training_checkpoint, 'available', lambda *a:[
        (dict(checkpoint=checkpoint), dict(step=10,horizon=60,source_sha256=ctx.existing(str(path)).sha256))])
    def prepare(**values):
        return rep.prepare_operation(dict(input_path=str(path),resume_checkpoint=checkpoint,**values),ctx,tool=TRAIN)

    restored = prepare(held_out_genes=['SUN'])
    assert restored['training_genes'] == previous['training_genes'] == ['MOON','STAR']
    assert prepare()['training_genes'] == previous['training_genes']
    with pytest.raises(ScientificDiagnostic):
        prepare(held_out_genes=['MOON'])
    warm = dict(warm_start=True, steps=20, batch_size=4, learning_rate=.001, warmup_steps=3)
    restarted = prepare(**warm, held_out_genes=['SUN'])
    assert restarted['training_genes'] == previous['training_genes']
    assert all(restarted[key] == value for key, value in warm.items())
    for conflict in (dict(training_genes=['SUN','STAR']), dict(held_out_genes=['MOON']), dict(supervision='all')):
        with pytest.raises(ScientificDiagnostic):
            prepare(**warm, **conflict)
    previous.update(feature_mode='explicit', features=['ccre2', 'ccre1'])
    assert prepare(features=('ccre2', 'ccre1'))['features'] == ('ccre2', 'ccre1')
    with pytest.raises(ScientificDiagnostic):
        prepare(features=('ccre1', 'ccre2'))
    for declaration in (('STAR', 'MOON'), 'STAR, MOON', '["MOON", "STAR"]'):
        assert prepare(training_genes=declaration)['training_genes'] == previous['training_genes']
    previous['training_genes'] = ['STAR', 'SOL']
    assert prepare(training_genes=['SUN', 'STAR'])['training_genes'] == previous['training_genes']
    assert prepare(**warm, training_genes=['SUN', 'STAR'])['training_genes'] == previous['training_genes']
    previous['training_genes'] = ['STAR', 'SOL', 'MOON']
    assert prepare(supervision='all')['training_genes'] == previous['training_genes']
    del previous['training_genes']
    assert 'training_genes' not in prepare(training_genes=['SUN', 'MOON', 'STAR'])
    assert 'training_genes' not in prepare()
    assert 'training_genes' not in prepare(**warm)
    with pytest.raises(ScientificDiagnostic):
        prepare(**warm, training_genes=['MOON','STAR'])
    with pytest.raises(ScientificDiagnostic):
        prepare(held_out_genes=['SUN'])


def test_osp_categories_use_only_projected_cells(lab):
    from agent.schemas import StepOutputRef
    from agent.application.operation_questions import _category_source
    from agent.application.source_observations import category_choices
    from agent.tools._file_identity import file_sha256

    app, _, _, path = lab
    registry = app._application.registry
    source = StepOutputRef('filter','matrix_path')
    args = dict(input_path=source, condition_column='treatment')
    refs = []
    for batch, expected in [('x', {'vehicle','SUN','MOON'}), ('y', {'vehicle','STAR'})]:
        selected = {'filter':(SUBSET,dict(input_path=str(path),input_sha256=file_sha256(path),
            filters=[dict(field='batch', mode='in', values=[batch])]))}
        obj, identity, _ = _category_source(registry.get(rep.OSP_TRAIN),'condition_column',args,selected,registry,None)
        assert set(category_choices(obj,'obs','treatment',(str,))) == expected
        refs.append(identity)
    assert refs[0] != refs[1]


def test_unresolved_future_panel_cannot_default_to_all(lab):
    from agent.schemas import StepOutputRef
    from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificDiagnostic

    app, _, _, path = lab
    registry = app._application.registry
    selected = {'filter':(SUBSET,dict(input_path=str(path)))}
    ctx = OperationPreparationContext(registry.get(TRAIN),'fit',registry,selected, {}, {}, [],None,None)
    args = dict(input_path=StepOutputRef('filter','matrix_path'), condition_column='treatment',
                control_label='vehicle', **SETTINGS)
    args['model_resource_id'] = app.resources.library.entries()[0]['id']
    with pytest.raises(ScientificDiagnostic, match='filtered Reference'):
        rep.prepare_operation(args,ctx,tool=TRAIN)


def test_training_report_does_not_infer_holdouts():
    from agent.report.analysis_report import report_fact_fields

    facts = dict(graph_gene_count=2, supervised=['SUN','MOON'], held_out=[], training_cells=4, training_rows=7)
    assert set(facts) <= set(report_fact_fields(TRAIN, facts))
    assert 'held_out' not in report_fact_fields(TRAIN, {})


@pytest.mark.parametrize('selection', ['implicit','full','partial','holdout'])
def test_checkpoint_signature_before_state_load(lab,monkeypatch,tmp_path,selection):
    """Exercise the real signature gate with a synthetic receipt, stopping before torch.load."""
    import torch
    from types import SimpleNamespace
    from agent.orchestration import prior_outputs
    from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificDiagnostic
    from agent.tools.models import training_checkpoint as ck
    from agent.tools._file_identity import file_sha256

    app, _, _, path = lab
    monkeypatch.setattr(torch.cuda,'device_count',lambda:0)
    registry = app._application.registry
    ctx = OperationPreparationContext(registry.get(TRAIN),'fit',registry,{}, {}, {}, [],None,None)
    args=dict(SETTINGS,input_path=str(path),condition_column='treatment',control_label='vehicle')
    args['model_resource_id'] = app.resources.library.entries()[0]['id']
    previous=rep.prepare_operation(dict(args,held_out_genes=['SUN']),ctx,tool=TRAIN)
    if selection!='holdout':
        previous.pop('training_genes')
        if selection=='full':
            previous['training_genes']=['SUN','STAR','MOON']
        elif selection=='partial':
            previous['training_genes']=['STAR','MOON']
    pin=file_sha256(path)
    pins=[dict(path=str(path),sha256=pin)]
    def effective(values):
        return rep.effective_options(TRAIN, dict(values, output_dir='unused'))

    loader=torch.utils.data.DataLoader([1,2],batch_size=2)
    deps=dict(graph=['SUN','MOON','STAR'],supervised=previous.get('training_genes', ['MOON','STAR','SUN']))
    def state(name,contract,parent=None,warm=False,dependencies=deps):
        stub=SimpleNamespace()
        ck.attach(stub,dict(_checkpoint=ck.TrainingState(attempt=dict(root=str(tmp_path/name),run=name),contract=contract,
            parent=parent,warm_start=warm,source_sha256=pin)),**dependencies)
        return stub._agent_resume

    old=state('parent',rep.training_contract(TRAIN,effective(previous),pins))
    old.begin(loader,60,50,{}, {})
    dummy=old.folder/'000000000050.pt'
    dummy.write_bytes(b'never loaded')
    dummy.chmod(0o600)
    record=dict(version=ck.VERSION,supervision=old.supervision,attempt=dict(run='parent'),step=50,horizon=60,split=False,
        continuation=old.continuation,source_sha256=pin,files=dict(state=file_sha256(dummy)))
    selector=ck.digest(record)
    receipt=old.folder/('000000000050-'+selector+'.json')
    receipt.write_text(json.dumps(record))
    receipt.chmod(0o600)
    monkeypatch.setattr(prior_outputs,'training_attempts',lambda *a,**kw:
        [(old.attempt,previous,{})] if kw.get('with_arguments') else [old.attempt])
    class GatePassed(Exception):
        pass
    def no_load(*a,**kw):
        raise GatePassed
    monkeypatch.setattr(torch,'load',no_load)
    for warm in (False,True):
        requested=dict(input_path=str(path),resume_checkpoint=selector,steps=100,warm_start=warm)
        if not warm:
            requested['extra_steps']=50
        prepared=rep.prepare_operation(requested,ctx,tool=TRAIN)
        assert prepared['steps']==100
        options=effective(prepared)
        contract=rep.training_contract(TRAIN,options,pins)
        child=state('child'+str(warm),contract,ck.parent(TRAIN,prepared),warm)
        with pytest.raises(GatePassed):
            child.begin(loader,prepared['steps'],50,dict(model=torch.nn.Linear(1,1)), {})
        if not warm:
            old_contract = contract
            assert child.continuation == old.continuation
        with pytest.raises(ScientificDiagnostic):
            rep.prepare_operation(dict(requested,held_out_genes=['STAR']),ctx,tool=TRAIN)
    changed_split = state('split', contract, child.parent, warm=True, dependencies=dict(deps,supervised=['SUN']))
    with pytest.raises(ValueError, match='supervision'):
        changed_split.begin(loader,100,50,{}, {})
    changed=state('changed',old_contract,child.parent,dependencies=dict(deps,graph=['MOON','STAR']))
    with pytest.raises(ValueError,match='Incompatible checkpoint'):
        changed.begin(loader,100,50,{}, {})
    with path.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ScientificDiagnostic,match='No valid checkpoint'):
        rep.prepare_operation(requested,ctx,tool=TRAIN)


@pytest.mark.parametrize('empty',[False,True])
def test_materialized_osp_fields(lab,empty):
    app, plans, provider, path = lab
    provider.target = rep.OSP_TRAIN
    data = ad.AnnData(np.eye(4))
    field = 'stimulus' if empty else 'stimulus_' + 'a'*75
    data.obs[field] = [1,2,1,2] if empty else ['a','b','a','b']
    data.write_h5ad(path)
    spec = dict(method='epiagent', species='human', assembly='hg38', matrix_semantics='peak_counts',
                steps=1, matching_mode='global')
    if empty:
        spec.update(condition_column=field)
    result=app.submit_turn('s','osp','Train OSP',expected_generation=0,**upload(app,path),
        parameter_overrides=[dict(step_id='fit',tool=provider.target,argument=k,value=v) for k,v in spec.items()])
    print('materialized',empty,result.status,result.error,flush=True)
    if empty:
        assert result.status=='failed' and 'categor' in result.error.message and 'first' not in result.error.message
    else:
        assert result.status=='clarification'
        option,=result.clarification_choices
        assert option['argument']=='condition_column'
        result=app.submit_turn('s','field','',expected_generation=0,
            clarification_choice=dict(question_turn_id='osp',handle=option['handle']))
        reqs=app._application.sessions.load('s').interactions[-1].preparation['requirements']
        print('outside offers',[(r['argument'],r['choices']) for r in reqs])
        assert reqs and all(set(r['choices'])=={'a','b'} for r in reqs)
    assert not plans


@pytest.mark.parametrize('role,mode', [('pt.hold','out'),('pt.remove','out'),('pt.remove','in')])
def test_mixed_condition_selection(lab,role,mode):
    app, plans, provider, path = lab
    provider.subset=True
    data=ad.read_h5ad(path)
    data.obs['copy']=data.obs['treatment']
    data.obs.loc['1','batch']=None  # independent QC removes SUN
    data.write_h5ad(path)
    criteria=dict(field_1='copy',field_2='batch',notna_2=True)
    criteria.update(dict(out_1_1='STAR') if mode=='out' else dict(in_1_1='vehicle',in_1_2='MOON'))
    if role == 'pt.hold':
        criteria = dict(field_1='batch', notna_1=True)
    choice=dict(supervision='all') if role=='pt.remove' else dict(training_genes=['MOON'])
    result=app.submit_turn('s','initial','Select the training population',expected_generation=0,**upload(app,path),
        parameter_overrides=[dict(step_id='population',tool=SUBSET,argument='criteria',value=criteria),
             *settings(**SETTINGS,condition_column='treatment',control_label='vehicle',**choice)])
    assert result.status=='clarification',result.to_dict()
    subset, = app._application.run_store.load(result.run_id).plan.steps
    result = confirm_settings(app, result)
    assert plans,result.to_dict()
    fit, = plans[0].steps
    assert fit.arguments['input_path'].binding.step_id == subset.step_id
    assert fit.arguments['condition_column']=='treatment'
    assert fit.arguments['training_genes']==('MOON',)
    from agent.tools.analysis.cell_subsetting import positions
    actual=list(data.obs.index[positions(data.obs,subset.arguments['filters'])])
    print(mode,role,'rows',actual,'supervised',fit.arguments['training_genes'])
    assert actual==(['0','2','3','4','5'] if role=='pt.hold' else ['0','2','5'])


@pytest.mark.parametrize('independent_qc', [False, True])
def test_requested_population_survives_training_reference_change(lab, independent_qc):
    from agent.schemas.orchestration import _serialize
    from agent.tools.analysis import cell_subsetting

    def published_cells(step):
        return list(ad.read_h5ad(step.result['matrix_path']).obs_names)

    app, plans, provider, path = lab
    provider.subset = provider.keep_subset = True
    provider.independent_qc = independent_qc
    criteria = dict(field_1='treatment', out_1_1='STAR')
    if independent_qc:
        criteria.update(field_2='batch', notna_2=True)
        data = ad.read_h5ad(path)
        data.obs.loc['1', 'batch'] = None
        data.write_h5ad(path)
    result = app.submit_turn('s', 'initial', 'Keep the subset and withhold STAR from supervision.',
        expected_generation=0, **upload(app, path), parameter_overrides=[
            dict(step_id='population',tool=SUBSET, argument='criteria', value=criteria),
            *settings(**SETTINGS, condition_column='treatment', control_label='vehicle',
                      training_genes=['MOON'] if independent_qc else ['MOON', 'SUN'])])
    final = confirm_settings(app, result)
    assert plans, final.to_dict()
    state = app._application.sessions.load('s')
    steps = {op.step_id: op for op in app._application.run_store.load(result.run_id).steps}
    selections = [selection for turn in state.turns for selection in turn.selections]
    assert {'Requested cells', 'trained'} <= {p.name for p in selections}
    subset = steps[next(p.step_id for p in selections if p.name == 'Requested cells')]
    fit, = plans[0].steps
    assert published_cells(subset) == (
        ['0','2','5'] if independent_qc else ['0','1','2','5'])
    assert subset.step_id not in fit.depends_on
    if independent_qc:
        reference = steps[fit.arguments['input_path'].binding.step_id]
        assert published_cells(reference) == ['0','2','3','4','5']
    else:
        assert fit.arguments['input_path'] == str(path)
