"""Exercise the actual preparation ledger, stopping at the Executor boundary."""
import json
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

from agent.tools.analysis import cell_representation as owner
from test_preparation_owner_contracts import Model, setup, confirm_settings


class Integration(Model):
    grouping = None
    existing_batches = False

    def complete(self, *, prompt, response_schema):
        data = json.loads(prompt)
        if 'turn_schema_version' in data:
            self.files = data['dialogue'].get('current_turn_sources', [])
            decision = dict(kind='execute_plan', target=owner.RDI_TRAIN, candidates=[owner.RDI_TRAIN, 'concat_cells'], input_results=[],
                            input_files=self.files)
            return json.dumps(dict(turn_schema_version=1, decision=decision, language='zh'))
        if 'semantic_prompt_version' in data:
            sources = [dict(target='datasets', source=dict(kind='input', input=handle))
                       for handle in self.files]
            if not self.explicit and not self.existing_batches:
                sources.append(dict(target='source_label', source=dict(kind='registered_choice', choice='dataset')))
            if self.grouping == 'batch.files':
                sources.append(dict(target='label', source=dict(kind='value', value='source_file_')))
            steps = [dict(step_id='combine', tool='concat_cells', sources=sources, control_dependencies=[]),
                     dict(step_id='train', tool=owner.RDI_TRAIN, control_dependencies=[], sources=[
                         dict(target='dataset', source=dict(kind='step_port', step='combine', source_port='dataset'))])]
            if self.grouping:
                batch = 'source_file_' if self.grouping == 'batch.files' else self.grouping
                steps[1]['sources'].append(dict(target='batch_label', source=dict(kind='value', value=batch)))
            if self.explicit:
                steps[1]['sources'].extend(dict(target=key, source=dict(kind='review', member=None))
                    for key in ('steps','batch_size','learning_rate','warmup_steps'))
            products = [dict(name=label, step_id=step['step_id'], product=port, use=[])
                        for step, label, port in zip(steps, ['Combined reference cells','Trained reference model'],
                                                     ['dataset','model'], strict=True)]
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=steps, products=products)))
        return super().complete(prompt=prompt, response_schema=response_schema)


@pytest.mark.parametrize('explicit,grouping', [(False, None), (True, None), (True, 'dataset'),
                                              (True, 'study'), (True, 'batch.files')])
def test_integrate_references(tmp_path, monkeypatch, explicit, grouping):
    model = Integration()
    model.explicit = explicit
    model.grouping = grouping
    app, executor = setup(tmp_path, model)
    from agent.orchestration.executor import PlanExecutor
    stop = executor.execute
    from agent.tools import _native_process
    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    def execute(plan, **kwargs):
        if [s.tool_name for s in plan.steps] == ['concat_cells']:
            executor.plans.append(plan)
            return PlanExecutor.execute(executor, plan, **kwargs)
        return stop(plan, **kwargs)
    monkeypatch.setattr(executor, 'execute', execute)
    entries = [dict(id='model', kind='representation_model', resource=dict(method='epiagent', species='human', assembly='hg38'))]
    monkeypatch.setattr(owner, 'library', lambda: SimpleNamespace(entries=lambda: entries, check=lambda entry: entry['resource']))
    ids = []
    for i in range(2):
        path = tmp_path/f'{i}.h5ad'
        data = ad.AnnData(sparse.csr_matrix(np.eye(3) * (0.2 if explicit else 1)))
        data.obs_names = [f'{i}-{j}' for j in range(3)]
        data.obs['cell_type'] = ['A', 'A', 'B']
        if grouping:
            data.obs['dataset'] = ['batch1', 'batch2', 'batch1']
            data.obs['study'] = f'study-{i}'
            data.obs['source_file'] = 'original'
        elif explicit:
            data.obs['dataset'] = f'sample-{i}'
        data.write_h5ad(path)
        ids.append(app.resources.register(f'file{i}', path, input_type='h5ad', label=path.name,
            session_id='session', attribution='synthetic').resource_id)
    text = '我想用 EpiAgent 整合这两个数据集' + ('，训练步数、batch size、学习率和预热步数由我来设置，请在训练前询问我。' if explicit else '。')
    turn = app.submit_turn('session', 'initial', text, expected_generation=0, attachment_ids=ids,
                           registered_input=app.resources.compose_group(ids, attachment_candidates=True))
    answers = dict(matrix_semantics='native_tfidf', model_resource_id='model')
    reviewed = False
    seen = set()
    for _ in range(6):
        if turn.status != 'clarification':
            break
        assert all(s.tool_name == "concat_cells" for plan in executor.plans for s in plan.steps)
        options = turn.clarification_choices
        keys = {o['argument'] for o in options}
        assert not keys & seen, keys
        seen.update(keys)
        assert not keys & {'label', 'batch_label'}
        assert 'source_label' not in keys
        if 'steps' in keys:
            values = {o['argument']:o.get('previous_value') for o in options}
            assert values.items() >= dict(steps=200000, batch_size=5, learning_rate=5e-4, warmup_steps=30000,
                                          save_steps=50000, log_steps=1000).items(), values
            reviewed = True
        turn = confirm_settings(app, turn, {'steps':42} if explicit else {}, answers)
    assert reviewed and turn.error.code == 'TEST_SCIENCE_WITHHELD', (seen, turn.to_dict())
    assert ('matrix_semantics' in seen) == explicit
    combine, train = [step for plan in executor.plans for step in plan.steps]
    selected = [selection for t in app._application.sessions.load('session').turns for selection in t.selections]
    assert [(s.step_id, s.output_key) for s in selected] == [('combine', 'matrix_path'), ('train', 'model_path')]
    assert ('source_label' in combine.arguments) != explicit
    assert 'model_resource_id' in seen
    if grouping == 'batch.files':
        assert combine.arguments['label'] == train.arguments['batch_label'] == 'source_file_'
    else:
        assert 'label' not in combine.arguments
        assert train.arguments.get('batch_label', 'dataset') == (grouping or 'dataset')
    assert 'batch_size' not in train.arguments
    if explicit:
        assert train.arguments['steps'] == 42 and train.arguments['matrix_semantics'] == 'native_tfidf'
    else:
        assert 'steps' not in train.arguments


def test_effective_model_settings():
    from agent.orchestration import build_default_tool_registry
    from epiagent import train
    from epizoo.train.finetune import FineTuneConfig
    from inspect import signature

    registry = build_default_tool_registry()

    def review(name, method='epiagent', **values):
        return owner.training_review(registry.get(name), dict(method=method, **values))

    from agent.tools.analysis import epizoo_sequence
    seq = review(epizoo_sequence.TRAIN, device='cpu', training_options={'epochs':5, 'lr_head':.002})
    assert seq['warmup_epochs'] == 1 and seq['epochs'] == 5 and seq['lr_head'] == .002
    assert not review(owner.EMBED)
    assert review(owner.CLASSIFIER)['steps'] is None
    assert review(owner.CLASSIFIER)['learning_rate'] == signature(train.fine_tune_epiagent_for_SCA).parameters['learning_rate'].default
    assert review(owner.DI)['scheduler'] == 'NoamLR'
    assert review(owner.OSP_TRAIN)['save_steps'] == signature(train.fine_tune_epiagent_for_OSP).parameters['save_steps'].default
    assert review(owner.PT_TRAIN)['scheduler'] == 'LambdaLR'
    zoo = review(owner.TRAIN, 'epizoo')
    assert zoo['steps'] is None and zoo['learning_rate'] == FineTuneConfig.lr
    assert zoo['strategy'] == 'FFT/LoRA/LoRA' and 'scheduler' not in zoo and 'save_steps' not in zoo
    cancer = review(owner.TRAIN, 'epizoo', model_type=owner.cancer.MODEL_TYPE, steps=40)
    assert cancer['warmup_steps'] == 8 and cancer['use_amp'] and cancer['batch_size'] == 4
    assert review(owner.species_models.POSTTRAIN, 'epizoo', steps=1500)['warmup_steps'] == 300
    assert review(owner.RDI_TRAIN, resume_checkpoint='a'*64)['steps'] is None
    resume = review(owner.TRAIN, resume_checkpoint='a'*64, steps=45, extra_steps=5)
    assert resume['extra_steps'] == 5 and 'steps' not in resume and 'learning_rate' not in resume
    assert review(owner.TRAIN, resume_checkpoint='a'*64, warm_start=True, learning_rate=.01)['learning_rate'] == .01


@pytest.mark.parametrize('signals,declared,expected', [
    (('native_tfidf', 'native_tfidf'), None, 'native_tfidf'),
    (('fragment_counts', 'fragment_counts'), None, 'fragment_counts'),
    ((None, None), 'native_tfidf', 'native_tfidf'),
    (('native_tfidf', None), None, 'ask'),
    (('native_tfidf', 'peak_counts'), None, 'conflict'),
    (('peak_counts', None), 'native_tfidf', 'conflict'),
])
def test_future_matrix(tmp_path, monkeypatch, signals, declared, expected):
    from agent.orchestration import build_default_tool_registry
    from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificDiagnostic, ScientificInputRequired
    from agent.orchestration.concat_registry import prepare_operation
    from agent.schemas import StepOutputRef
    from agent.tools.data import model_ccre_matrix

    registry = build_default_tool_registry()
    combined = dict(label='file_id')
    for i, signal in enumerate(signals, 1):
        path = tmp_path / f'{i}.h5ad'
        data = ad.AnnData(sparse.eye(4, format='csr') * (1 if signal and signal.endswith('counts') else .1))
        if signal:
            data.uns['matrix_semantics'] = signal
        if i == 1:
            data.obs['dataset'] = 'keep'
            data.obs['source_file'] = 'keep'
        data.write_h5ad(path)
        combined.setdefault('input_paths', []).append(str(path))
    args = dict(input_path=StepOutputRef('combine', 'matrix_path'), batch_label='file_id')
    if declared:
        args['matrix_semantics'] = declared
    selected = dict(combine=('concat_cells', combined), train=(owner.RDI_TRAIN, args))
    def context(step):
        return OperationPreparationContext(registry.get(selected[step][0]), step, registry, selected, {}, {}, [], None, None)
    prepared = prepare_operation(combined, context('combine'))
    assert prepared['label'] not in ('source', 'source_file', 'dataset')
    selected['combine'] = ('concat_cells', prepared)
    monkeypatch.setattr(model_ccre_matrix, 'count_like_matrix', lambda _: pytest.fail('unnecessary X scan'))
    def measure():
        return owner._prepare_measurement(args, context('train'), dict(args), rdi=True)
    if expected == 'conflict':
        with pytest.raises(ScientificDiagnostic):
            measure()
    elif expected == 'ask':
        with pytest.raises(ScientificInputRequired) as exc:
            measure()
        assert exc.value.requirements[0].argument == 'matrix_semantics'
    else:
        result = measure()
        assert result['matrix_semantics'] == expected
        assert result['batch_label'] == prepared['label']


def test_reselection_after_failed_integration(tmp_path, monkeypatch):
    """Real concat, verified publication, failed model boundary, then fresh or historical input."""
    from agent.application import InteractiveAgentApplication
    from agent.orchestration import PlanningModelProfile
    from agent.providers import PlanningModelFactoryRegistry
    from agent.tools import _native_process

    class Retry(Integration):
        existing_batches = True
        explicit = False
        history = False
        propose_history = False
        reverse = False
        repairs = 0

        def complete(self, *, prompt, response_schema):
            data = json.loads(prompt)
            if 'turn_schema_version' in data:
                result = json.loads(super().complete(prompt=prompt, response_schema=response_schema))
                decision = result['decision']
                decision['context'] = 'current'
                if self.history:
                    saved = [r for r in data['dialogue']['result_groups'] if r['tool']=='concat_cells']
                    decision.update(context='current', input_results=[saved[-1]['handle']])
                elif self.reverse:
                    self.files = self.files[::-1]
                    decision['input_files'] = self.files
                return json.dumps(result)
            if 'semantic_prompt_version' in data:
                task = data['research_context']['task']
                if not self.history:
                    assert [r['source'] for r in task['selected_sources']] == self.files
                    assert str(tmp_path) not in prompt
                if self.history or self.propose_history:
                    if self.history:
                        saved = next(o for o in data['active_outputs'] if o['producer_tool'] == 'concat_cells')
                    else:
                        assert not data.get('active_outputs')
                        saved = {'handle':'ctx.0'}  # unoffered historical substitution
                    self.propose_history = False
                    self.repairs += not self.history
                    return json.dumps(dict(schema_version=4, decision=dict(kind='plan',
                        products=[dict(name='Reference model', step_id='train', product='model', use=[])], steps=[
                        dict(step_id='train', tool=owner.RDI_TRAIN, control_dependencies=[], sources=[
                            dict(target='dataset', source=dict(kind='context', handle=saved['handle']))])])))
            return super().complete(prompt=prompt, response_schema=response_schema)

    model = Retry()
    app = InteractiveAgentApplication(tmp_path/'workspace', approved_source_roots=(tmp_path,),
        model_profiles=(PlanningModelProfile('offline', 'scripted', model.model_id),),
        default_profile_id='offline', planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda _:model}))
    app.create_session('session')
    entries = [dict(id='model', kind='representation_model', resource=dict(method='epiagent', species='human', assembly='hg38'))]
    monkeypatch.setattr(owner, 'library', lambda: SimpleNamespace(entries=lambda: entries, check=lambda entry: entry['resource']))
    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    consumed = []
    def stop(operation, payload, local):
        assert payload['tool'] == owner.RDI_TRAIN
        consumed.append(payload['values'])
        raise ValueError('Controlled downstream failure before training')
    monkeypatch.setattr(owner, 'call', stop)
    ids, paths = [], []
    for i in range(2):
        path = tmp_path/f'{i}.h5ad'
        paths.append(str(path))
        data = ad.AnnData(sparse.csr_matrix(np.eye(3) * .125))
        data.obs_names = [f'{i}-{j}' for j in range(3)]
        data.obs['cell_type'] = ['A', 'A', 'B']
        data.obs['dataset'] = f'sample-{i}'
        data.obs['cell_sentences'] = '1 2'
        data.obs['batch'] = 'shared'
        data.write_h5ad(path)
        ids.append(app.resources.register(f'file{i}', path, input_type='h5ad', label=path.name,
            session_id='session', attribution='synthetic').resource_id)
    outputs = []
    for i in range(5):
        model.reverse = i == 2
        model.propose_history = i in (1, 2, 3)
        model.history = i == 4
        # Reverse both selection and roles, then only selection.
        selected = ids[::-1] if i in (2, 3) else ids
        order = (1, 0) if i == 3 else (0, 1)
        source = {} if model.history else dict(attachment_ids=selected,
            registered_input=app.resources.compose_group(selected, attachment_candidates=True))
        settings = dict(species='human', assembly='hg38', model_resource_id='model')
        if i:
            settings.update(matrix_semantics='native_tfidf', batch_label='dataset',
                            steps=50, batch_size=4, learning_rate=.0001, warmup_steps=10)
        question = app.submit_turn('session', f'integrate{i}',
            'Continue from the verified concatenation using EpiAgent.' if model.history else '我想用 EpiAgent 整合这两个数据集。',
            expected_generation=app._application.sessions.load('session').generation, **source, parameter_overrides=[
                dict(step_id='train', tool=owner.RDI_TRAIN, argument=k, value=v) for k,v in settings.items()])
        assert question.status == 'clarification', question.to_dict()
        keys = {c['argument'] for c in question.clarification_choices}
        assert ('steps' in keys) == (i == 0) and ('matrix_semantics' in keys) == (i == 0), keys
        assert len(consumed) == i
        result = confirm_settings(app, question, choices={'matrix_semantics':'native_tfidf'})
        assert result.status == 'failed' and len(consumed) == i+1, result.to_dict()
        run = app._application.run_store.load(result.run_id)
        if not model.history:
            combine, = app._application.run_store.load(question.run_id).steps
            downstream, = run.steps
            assert combine.verification.passed
            if i == 0:
                assert question.revision_id
                files = app.scientific_artifacts_for_turn('session', question.turn_id)
                assert files and all(item.revision_id == question.revision_id and
                    item.source_step['step_id'] == combine.step_id for item in files)
                dataset = next(item for item in files if item.filename.endswith('.h5ad'))
                published = app._application.sessions.load('session').turn(question.turn_id).outputs
                assert set(dataset.source_step['object_ids']) == {o.identity for o in published if o.step_id == combine.step_id}
                handle = dataset.handle
                with app.prepare_turn_scientific_artifact('session', question.turn_id, handle) as saved:
                    target = tmp_path/'download.h5ad'
                    target.write_bytes(b''.join(saved.iter_chunks()))
                assert ad.read_h5ad(target).n_obs == 6
                app.create_session('other')
                assert not app.scientific_artifacts_for_turn('other', question.turn_id)
                from agent.application.interactive import InteractiveBoundaryError
                with pytest.raises(InteractiveBoundaryError):
                    app.prepare_turn_scientific_artifact('other', question.turn_id, handle)
                assert len(app._application.sessions.load('session').results) == 1
            assert list(combine.resolved_arguments['input_paths']) == [paths[j] for j in order]
            output = combine.result['matrix_path']
            assert consumed[-1]['input_path'] == output and output not in outputs
            outputs.append(output)
            actual = ad.read_h5ad(output)
            assert actual.obs_names.tolist() == [f'{j}-{k}' for j in order for k in range(3)]
            assert actual.obs.dataset.tolist() == [f'sample-{j}' for j in order for _ in range(3)]
            assert set(actual.obs) == {'dataset', 'batch', 'cell_type', 'cell_sentences'}
        else:
            assert len(run.steps) == 1 and consumed[-1]['input_path'] == outputs[-1]
        assert consumed[-1]['matrix_semantics'] == 'native_tfidf'
        assert all(consumed[-1][k] == v for k,v in settings.items())
    assert model.repairs == 3


def test_rejected_candidate_does_not_establish_source_facts(tmp_path, monkeypatch):
    from test_session_scientific_context import Replay
    from agent.application.scientific_context import ScientificContext

    app, executor = setup(tmp_path, Replay())
    path = tmp_path / 'source.h5ad'
    data = ad.AnnData(np.eye(2))
    data.uns['matrix_semantics'] = 'peak_counts'
    data.write_h5ad(path)
    source = app.resources.register('source', path, input_type='h5ad', label=path.name,
                                    session_id='session', attribution='fixture')
    entries = [dict(id='model', kind='representation_model', resource=dict(method='epiagent', species='human', assembly='hg38'))]
    monkeypatch.setattr(owner, 'library', lambda: SimpleNamespace(entries=lambda:entries))
    failed = app.submit_turn('session', 'invalid', 'Train EpiAgent.', expected_generation=0,
        attachment_ids=[source.resource_id], parameter_overrides=[dict(step_id='model_step',tool=owner.TRAIN, argument=k, value=v)
            for k,v in dict(method='epiagent', model_resource_id='model', steps=2, species='human', assembly='hg38', matrix_semantics='fragment_counts').items()])
    assert failed.error.code == 'SCIENTIFIC_INPUT_PROPERTY_REQUIRED' and not executor.plans
    sessions = app._application.sessions
    state = sessions.load('session')
    next_turn = SimpleNamespace(turn_id='next', preparation=None, snapshot={}, submission={})
    group = app.resources.compose_group([source.resource_id])
    context = SimpleNamespace(items=(), files={'source.' + source.resource_id:group.members[0]})
    view = ScientificContext.for_task(sessions, state, next_turn, context, {})
    assert not view.source_facts(str(path))


def test_overlapping_batch_annotations_require_a_decision(tmp_path):
    from agent.orchestration import build_default_tool_registry
    from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificInputRequired
    from agent.orchestration.concat_registry import prepare_operation
    from agent.schemas import StepOutputRef

    registry = build_default_tool_registry()
    inputs = dict(source_label='dataset')
    for i in (1, 2):
        path = tmp_path / f'{i}.h5ad'
        data = ad.AnnData(np.eye(2))
        data.obs['dataset'] = ['a', 'b']
        data.obs['study'] = str(i)
        data.write_h5ad(path)
        inputs.setdefault('input_paths', []).append(str(path))
    args = dict(input_path=StepOutputRef('combine', 'matrix_path'))
    selected = dict(combine=('concat_cells', inputs), train=(owner.RDI_TRAIN, args))
    context = OperationPreparationContext(registry.get('concat_cells'), 'combine', registry,
                                          selected, {}, {}, [], None, None)
    explicit = dict(inputs, label='file_id', keys=['x', 'y'])
    with pytest.raises(ScientificInputRequired) as question:
        prepare_operation(inputs, context)
    assert question.value.requirements[0].argument == 'label'
    args['batch_label'] = 'study'
    with pytest.raises(ScientificInputRequired):
        prepare_operation(inputs, context)
    assert prepare_operation(explicit, context) == explicit
    selected['combine'] = ('concat_cells', explicit)
    train = OperationPreparationContext(registry.get(owner.RDI_TRAIN), 'train', registry,
                                        selected, {}, {}, [], None, None)
    assert owner._prepare_measurement(args, train, dict(args), rdi=True)['batch_label'] == 'study'
    with pytest.raises(ScientificInputRequired):
        prepare_operation(dict(inputs, label='study'), context)


def test_ordered_assignment_cannot_silently_replace_unavailable_history():
    from agent.orchestration import (AgentRequest, SemanticPlanCandidate, SemanticPlanStep,
                                     SemanticRequestInputSource, build_default_tool_registry)
    from agent.orchestration.active_context import ActivePlanningContext, planning_context
    from agent.orchestration.semantic_compiler import SemanticContextSource, analyze_candidate

    roles = [dict(tool='concat_cells', port='datasets', source='source.0', input='source.0')]
    request = AgentRequest('request', 'Combine the selected files.', dict(input_paths={'source.0':'first.h5ad'}))
    candidate = SemanticPlanCandidate((SemanticPlanStep('combine', 'concat_cells', (
        SemanticContextSource('datasets', 'ctx.0'),
        SemanticRequestInputSource('datasets', 'source.0'))),))
    with planning_context(ActivePlanningContext('session', None, 0, (), task=dict(input_roles=roles))):
        analysis = analyze_candidate(request, candidate, build_default_tool_registry())
    assert analysis.error.code == 'PRIOR_OUTPUT_INVALID'


def test_automatic_warmup_keeps_omission_after_editing_steps():

    rule = owner.automatic_warmup(owner.TRAIN, dict(model_type=owner.cancer.MODEL_TYPE))
    assert not owner.automatic_warmup(owner.TRAIN, dict(model_type=owner.cancer.MODEL_TYPE, warmup_steps=8))
    details = dict(previous_value=200, automatic_warmup=rule)
    assert owner.unchanged_training_default('warmup_steps', 8, {'steps': 40}, details)
    assert not owner.unchanged_training_default('warmup_steps', 7, {'steps': 40}, details)
    assert not owner.unchanged_training_default('steps', 40, {}, dict(previous_value=1000))


@pytest.mark.parametrize('measurement', [None, 'peak_counts', 'native_tfidf'])
def test_subset_to_training_preserves_matrix_evidence(tmp_path, monkeypatch, measurement):
    from agent.schemas import StepOutputRef
    from agent.tools.data import model_ccre_matrix

    class Subset(Integration):
        explicit = False

        def complete(self, *, prompt, response_schema):
            response = json.loads(super().complete(prompt=prompt, response_schema=response_schema))
            decision = response.get('decision', {})
            if 'turn_schema_version' in response:
                decision['candidates'] = ['subset_cells', owner.RDI_TRAIN]
            elif 'steps' in decision:
                decision['steps'][0] = dict(step_id='combine', tool='subset_cells', control_dependencies=[],
                    sources=[dict(target='dataset', source=dict(kind='input', input=self.files[0]))])
            return json.dumps(response)

    app, executor = setup(tmp_path, Subset())
    from agent.orchestration.executor import PlanExecutor
    from agent.tools import _native_process
    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    stop = executor.execute
    def execute(plan, **kwargs):
        if [s.tool_name for s in plan.steps] == ['subset_cells']:
            return PlanExecutor.execute(executor, plan, **kwargs)
        return stop(plan, **kwargs)
    monkeypatch.setattr(executor, 'execute', execute)
    path = tmp_path / 'cells.h5ad'
    data = ad.AnnData(sparse.eye(6, format='csr') * (.125 if measurement == 'native_tfidf' else 1))
    data.obs['dataset'] = ['a', 'b'] * 3
    data.obs['keep'] = [True] * 4 + [False] * 2
    if measurement:
        data.uns['matrix_semantics'] = measurement
    data.write_h5ad(path)
    entries = [dict(id='model', kind='representation_model',
                    resource=dict(method='epiagent', species='human', assembly='hg38'))]
    monkeypatch.setattr(owner, 'library', lambda: SimpleNamespace(entries=lambda:entries, check=lambda e:e['resource']))
    # A published subset with no measurement guarantee requires inspection
    # once. Established measurement declarations must avoid that scan.
    checked = []
    inspect_counts = model_ccre_matrix.count_like_matrix
    def scan(values):
        assert not measurement and not checked
        checked.append(True)
        return inspect_counts(values)
    monkeypatch.setattr(model_ccre_matrix, 'count_like_matrix', scan)
    resource = app.resources.register('cells', path, input_type='h5ad', label=path.name,
                                      session_id='session', attribution='synthetic')
    turn = app.submit_turn('session', 'subset', 'Select the retained cells and integrate with EpiAgent.',
        expected_generation=0, attachment_ids=[resource.resource_id], parameter_overrides=[
            dict(step_id='combine', tool='subset_cells', argument='criteria', value=dict(field_1='keep', in_1_1=True)),
            dict(step_id='train',tool=owner.RDI_TRAIN, argument='species', value='human'),
            dict(step_id='train',tool=owner.RDI_TRAIN, argument='assembly', value='hg38'),
            dict(step_id='train',tool=owner.RDI_TRAIN, argument='model_resource_id', value='model')])
    assert turn.status == 'clarification' and not executor.plans, turn.to_dict()
    keys = {o['argument'] for o in turn.clarification_choices}
    assert 'steps' in keys and 'matrix_semantics' not in keys
    done = confirm_settings(app, turn)
    assert done.error.code == 'TEST_SCIENCE_WITHHELD', done.to_dict()
    subset, = app._application.run_store.load(turn.run_id).plan.steps
    train, = executor.plans[0].steps
    assert subset.arguments['filters']
    assert train.arguments['input_path'].binding.step_id == subset.step_id
    assert train.arguments.get('matrix_semantics') == measurement


def test_training_labels_in_all_catalogs():
    from agent.application.preparation_state import operand_label
    from agent.locales import catalog_names, message

    for locale in catalog_names():
        for argument, key in [('batch_size', 'batchSize'), ('learning_rate', 'learningRate'),
                              ('warmup_steps', 'warmupSteps'), ('log_steps', 'logInterval'),
                              ('save_steps', 'checkpointInterval'), ('epochs', 'epochs'), ('lr_head', 'headRate')]:
            requirement = dict(argument=argument, applicability=dict(training_review=True))
            assert operand_label(requirement, locale) == message(locale, 'preparation.' + key) != argument
