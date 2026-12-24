import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


def reference():
    obs = pd.DataFrame({'study':['B']*3 + ['A']*4,
                        'cell_sentences':[json.dumps([4+i]) for i in range(7)]},
                       index=[f'cell-{i}' for i in range(7)])
    values = sparse.diags(np.arange(1,8), format='csr', dtype=np.float32)
    return ad.AnnData(values, obs=obs, obsm={'latent':np.random.default_rng(13).normal(size=(7,4))})


def test_ot_lineage_and_targets_match_direct_native_cost():
    import ot
    import torch
    from sklearn.mixture import GaussianMixture
    from epiagent.utils import generate_adata_for_RDI
    from epiagent.dataset import CellDatasetForRDI
    data = reference()
    raw = data.copy()
    training = generate_adata_for_RDI(data,'latent','study')
    first, second = data.obsm['latent'][:3], data.obsm['latent'][3:]
    cost = ot.dist(first, second, metric='cosine')
    plan = ot.emd(torch.ones(3)/3, torch.ones(4)/4, torch.tensor(cost,dtype=torch.float32), numItermax=2000000)
    matches = plan.argmax(1).numpy()
    distances = cost[np.arange(3),matches].reshape(-1,1)
    gmm = GaussianMixture(n_components=2,random_state=0).fit(distances)
    chosen = np.flatnonzero(gmm.predict(distances) == gmm.means_.argmin())
    selected = training.obs.query("source == 'simulated data'")
    assert list(zip(selected.original_cell_id,selected.matched_cell_id)) == [
        (data.obs_names[a],data.obs_names[b]) for a,b in
        [*((i,3+matches[i]) for i in chosen), *((3+matches[i],i) for i in chosen)]]
    assert training.obs_names.is_unique and list(training.obs_names[:7]) == list(data.obs_names)
    for row in selected.itertuples():
        assert row.study == data.obs.loc[row.matched_cell_id,'study']
        assert row.cell_sentences == data.obs.loc[row.matched_cell_id,'cell_sentences']
        assert row.predicted_cell_sentences == data.obs.loc[row.original_cell_id,'cell_sentences']
    ds = CellDatasetForRDI(training,training.obs.cell_sentences,training.obs.predicted_cell_sentences,
                           num_cCRE=7,batch_ids=[0]*len(training))
    for i,row in enumerate(training.obs.itertuples()):
        np.testing.assert_array_equal(ds[i][1],(data[row.original_cell_id].X.toarray()>0).ravel())
    np.testing.assert_array_equal(data.X.toarray(),raw.X.toarray())
    pd.testing.assert_frame_equal(data.obs,raw.obs)
    np.testing.assert_array_equal(training.X[:7].toarray(),raw.X.toarray())


@pytest.mark.parametrize('bad', ['missing','singleton','zeros','infinite','one_batch'])
def test_matching_rejects_invalid_reference(bad):
    from epiagent.utils import generate_adata_for_RDI
    data = reference()
    if bad == 'missing':
        del data.obsm['latent']
    elif bad == 'singleton':
        data.obs.iloc[0,0] = 'C'
    elif bad == 'one_batch':
        data.obs['study'] = 'A'
    else:
        data.obsm['latent'][0] = 0 if bad == 'zeros' else np.inf
    with pytest.raises(ValueError):
        generate_adata_for_RDI(data,'latent','study')


def test_random_sentence_sampling_preserves_full_target():
    from epiagent.dataset import CellDatasetForRDI
    data = ad.AnnData(sparse.csr_matrix([[2,3,4,5,6,7,0]]))
    ds = CellDatasetForRDI(data,[list(range(4,10))],[list(range(4,10))],
                           max_length=4,num_cCRE=7,batch_ids=[0],is_random=True)
    np.random.seed(117)
    first = ds[0]
    np.random.seed(117)
    second = ds[0]
    for a,b in zip(first,second):
        np.testing.assert_array_equal(a,b)
    assert len(first[0]) == 4 and len(first[3]) == 12
    np.testing.assert_array_equal(first[1],[1,1,1,1,1,1,0])


def test_trainer_crosses_epoch_boundary_and_counts_each_optimizer(tmp_path):
    import torch
    from torch.utils.data import DataLoader
    from epiagent.dataset import CellDatasetForRDI, collate_fn_for_RDI
    from epiagent.model import classifier
    from epiagent.train import fine_tune_epiagent_for_RDI

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.token = torch.nn.Embedding(12, 8)

        def forward(self, input_ids, batch_ids, **kwargs):
            features = self.token(input_ids)
            result = dict(transformer_outputs=features)
            if kwargs.get('calculate_cca_loss'):
                result.update(cca_loss=features.square().mean(), sr_loss=features.abs().mean())
            return result

    data = reference()
    ds = CellDatasetForRDI(data,data.obs.cell_sentences,data.obs.cell_sentences,
                           num_cCRE=7,batch_ids=[0,0,0,1,1,1,1])
    loader = DataLoader(ds,batch_size=4,collate_fn=collate_fn_for_RDI)
    model = Encoder()
    head = classifier(8,2)
    fine_tune_epiagent_for_RDI(model,head,loader,num_steps=3,device='cpu',save_dir=tmp_path,
                               warmup_steps=1,is_logging=False)
    assert model.training_observations == dict(executed_iterations=3, optimizer_updates=3,
        classifier_optimizer_updates=3, amp_skipped_updates=0, classifier_amp_skipped_updates=0)


def test_missing_default_batch_column_requests_the_source_field():
    from types import SimpleNamespace
    from agent.tools.analysis.cell_representation import _prepare_measurement
    from agent.orchestration.scientific_inputs import ScientificInputRequired
    context = SimpleNamespace(properties=lambda *args: {'measurement.X':'native_tfidf', 'obs.dataset':False})
    with pytest.raises(ScientificInputRequired) as exc:
        _prepare_measurement({}, context, {'model_resource_id':'selected'}, rdi=True)
    assert exc.value.requirements[0].argument == 'batch_label'
    assert exc.value.bindings['model_resource_id'] == 'selected'


def test_three_batch_lineage_uses_model_indices_with_native_match_direction():
    from epiagent.utils import generate_adata_for_RDI

    data = reference()
    data.obs['study'] = ['C', 'C', 'A', 'A', 'A', 'B', 'B']
    training = generate_adata_for_RDI(data, 'latent', 'study')
    rows = training.obs.query("source == 'simulated data'")
    # C is processed before B for the equal-size pair; A is the largest batch.
    assert set(rows.batch_pair) == {'2/0', '2/1', '1/0'}
    classes = ['A', 'B', 'C']
    for row in rows.itertuples():
        first, second = (classes[int(i)] for i in row.batch_pair.split('/'))
        original, counterpart = (first, second) if row.Index.endswith('/A') else (second, first)
        assert row.original_batch == data.obs.at[row.original_cell_id, 'study'] == original
        assert row.study == data.obs.at[row.matched_cell_id, 'study'] == counterpart


def test_pinned_rdi_metric_fields_have_representation_meanings():
    from agent.application.dialogue_evidence import field_semantics
    from agent.orchestration import build_default_tool_registry

    registry = build_default_tool_registry()
    for key, meaning in [('X_epiagent_zero_shot', 'pretrained EpiAgent'),
                         ('X_epiagent_rdi', 'fine-tuned EpiAgent_BC'),
                         ('X_epiagent_rdi_pca', 'Independent PCA baseline')]:
        for metric in ('nmi', 'ari', 'ilisi_graph'):
            semantics = field_semantics(registry, 'integrate_reference_data', f'integration_metrics.{key}.{metric}')
            assert meaning in semantics['description']


@pytest.mark.parametrize('precomputed', [True, False])
def test_rdi_frequency_usage_tracks_actual_preprocessing(tmp_path, monkeypatch, precomputed):
    from agent.tools.models import epiagent_rdi

    data = reference()
    path = tmp_path / 'source.h5ad'
    data.write_h5ad(path)
    frequency = tmp_path / 'frequency.npy'
    if not precomputed:
        from functools import partial
        from epiagent import tokenization
        monkeypatch.setattr(tokenization, 'tokenization', partial(tokenization.tokenization, num_cCREs=data.n_vars))
        np.save(frequency, np.ones(data.n_vars))
    provenance = {'preparation': 'ordered_native_tfidf' if precomputed else 'aligned_ccre_counts'}

    class Prepared(Exception):
        pass

    def stop_before_model(*args, **kwargs):
        raise Prepared

    monkeypatch.setattr(epiagent_rdi, 'load_model', stop_before_model)
    options = dict(batch_label='study', label_column=None, max_length=12, device='cpu', input_path=path)
    with pytest.raises(Prepared):
        epiagent_rdi.integrate(data, {}, frequency, tmp_path, options, provenance, {}, original=data)
    expected = 'precomputed_input_frequency_unverified' if precomputed else 'applied_managed_frequency'
    assert provenance['tfidf_frequency_usage'] == expected


def controlled_reference(tmp_path, monkeypatch, annotated):
    from functools import partial
    from types import SimpleNamespace
    import torch
    from epiagent import dataset, train, tokenization
    from agent.tools.analysis import cell_representation as owner, integration_evaluation as evaluation
    from agent.tools.models import epiagent_rdi
    from agent.tools._file_identity import file_closure

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.token = torch.nn.Embedding(12, 512)

        def forward(self, input_ids, batch_ids=None, **kwargs):
            features = self.token(input_ids[:, 1:2])
            if batch_ids is not None:
                features = features + batch_ids[:, None, None]
            result = dict(transformer_outputs=features)
            if kwargs.get('calculate_cca_loss'):
                result.update(cca_loss=features.square().mean(), sr_loss=features.abs().mean())
            return result

    data = reference()
    data.var_names = [f'chr1:{i}-{i+1}' for i in range(7)]
    if annotated:
        data.obs['cell_type'] = ['B', 'B', 'T', 'T', 'B', 'B', 'T']
    source = tmp_path/'source.h5ad'
    data.write_h5ad(source)
    (tmp_path/'vocabulary').write_text(''.join(f'chr1\t{i}\t{i+1}\n' for i in range(7)))
    torch.save({}, tmp_path/'checkpoint')
    np.save(tmp_path/'frequency.npy', np.ones(7))
    files = file_closure([tmp_path/name for name in ('vocabulary', 'checkpoint', 'frequency.npy')])
    bindings = {Path(row['path']).stem: row for row in files}
    resource = dict(method='epiagent', species='human', assembly='hg38', files=bindings)
    entry = dict(resource=resource, id='fixture', files=files, kind='representation_model')
    monkeypatch.setattr(owner, 'library', lambda: SimpleNamespace(get=lambda _: entry, entries=lambda: [entry]))
    def load_encoder(checkpoint, config, device, *, from_backbone):
        model = Encoder()
        model._agent_rdi_config = dict(config, max_rank_embeddings=8192)
        model.batch_embedding = SimpleNamespace(num_embeddings=config['batch_num'])
        if not from_backbone:
            from agent.tools.models.weights import state_dict
            model.load_state_dict(state_dict(checkpoint))
        return model

    monkeypatch.setattr(epiagent_rdi, 'load_model', load_encoder)
    monkeypatch.setattr(dataset, 'CellDatasetForRDI', partial(dataset.CellDatasetForRDI, num_cCRE=7))
    monkeypatch.setattr(tokenization, 'tokenization', partial(tokenization.tokenization, num_cCREs=7))
    monkeypatch.setattr(train, 'fine_tune_epiagent_for_RDI', partial(train.fine_tune_epiagent_for_RDI, is_logging=False))
    root = tmp_path/'integration'
    args = dict(input_path=str(source), output_dir=str(root), method='epiagent', species='human',
                assembly='hg38', model_resource_id='fixture', batch_label='study', device='cpu',
                steps=1, warmup_steps=1, log_steps=1, matrix_semantics='native_tfidf' if annotated else 'peak_counts')
    monkeypatch.setattr(owner, 'call', lambda operation, args, local: local())
    monkeypatch.setattr(evaluation, 'call', lambda operation, args, local: local())
    return data, args


@pytest.mark.parametrize('annotated', [False, True])
def test_reference_publication_then_requested_comparison(tmp_path, monkeypatch, annotated):
    from types import SimpleNamespace
    from agent.tools.analysis import cell_representation as owner, integration_evaluation as evaluation
    from agent.tools._file_identity import file_sha256
    from agent.orchestration import (AgentPlan, AgentRequest, AgentRuntime, FileRunStore, PlanStep,
                                     RunStatus, StepOutputRef, build_default_tool_registry)
    from agent.orchestration.prior_outputs import bind_output, companion_output_bindings
    data, args = controlled_reference(tmp_path, monkeypatch, annotated)
    root = Path(args['output_dir'])
    registry = build_default_tool_registry()
    store = FileRunStore(tmp_path/'store')
    steps = [PlanStep('rdi', owner.RDI, args)]
    if not annotated:
        steps.append(PlanStep('compare', evaluation.TOOL, dict(input_path=StepOutputRef('rdi', 'analysis_path'),
            output_dir=str(tmp_path/'failed'), metrics='ARI', label_key='missing'), ('rdi',)))
    plan = AgentPlan('integration', 'request', 'fixture', tuple(steps))
    runtime = AgentRuntime(planner=SimpleNamespace(plan=lambda request, registry: plan), registry=registry, run_store=store)
    run = runtime.run(AgentRequest('request', 'Integrate reference', {}))
    assert run.steps and run.steps[0].verification.passed, run.errors
    assert run.status is (RunStatus.SUCCEEDED if annotated else RunStatus.FAILED)
    result = run.steps[0].result
    dataset_binding = bind_output(store, registry, run.run_id, 'rdi', 'dataset')
    assert dataset_binding.manifest_sha256 == result['manifest_sha256']
    if annotated:
        from agent.report.evidence import build_analysis_evidence
        from agent.report.analysis_report import build_analysis_report
        evidence = build_analysis_evidence(run, tmp_path/'evidence', registry=registry)
        report = build_analysis_report(run, evidence, tmp_path/'report', registry=registry)
        text = Path(report['report_path']).read_text()
        assert 'X_epiagent_zero_shot' in text and 'Integration metrics' not in text
        model, = companion_output_bindings(dataset_binding, store, registry)
        assert model.source_port == 'model' and companion_output_bindings(model, store, registry) == (dataset_binding,)
    assert not (root/'metrics.json').exists() and not list(root.glob('rdi-*.png'))
    saved = ad.read_h5ad(result['analysis_path'])
    assert set(saved.obsm) == {'latent', 'X_epiagent_rdi', 'X_epiagent_zero_shot'} | (
        set() if annotated else {'X_epiagent_rdi_tfidf'})
    assert saved.obs_names.equals(data.obs_names) and set(saved.obs) == set(data.obs)
    assert (saved.X != data.X).nnz == 0
    training = json.loads((root/'training.json').read_text())
    assert training['label_column'] == ('cell_type' if annotated else None)
    assert training['is_random'] and training['classifier_optimizer_updates'] == training['optimizer_updates'] == 1
    assert (root/'matching.tsv').is_file()
    assert len(pd.read_csv(root/'training_history.tsv', sep='\t')) == 1
    assert not np.array_equal(saved.obsm['X_epiagent_rdi'], saved.obsm['X_epiagent_zero_shot'])
    options = dict(input_path=result['analysis_path'], output_dir=str(tmp_path/'evaluation'), plot=False)
    if annotated:
        options.update(metrics=['NMI', 'ARI'], label_key='cell_type',
                       representations=['zero_shot', 'integrated', 'pca'])
    else:
        options.update(metrics='iLISI', representations='pca')
    report = evaluation._execute(options, 'eval')
    evaluation.verify_result(options, report)
    scores = json.loads(Path(report['metrics_path']).read_text())['representations']
    comparison = ad.read_h5ad(report['analysis_path'])
    assert comparison.obs_names.equals(saved.obs_names)
    assert set(scores) == ({'X_epiagent_rdi', 'X_epiagent_zero_shot', 'X_epiagent_rdi_pca'} if annotated else {'X_epiagent_rdi_pca'})
    for key, values in scores.items():
        assert ('ari' in values) == annotated and 'ami' not in values and 'kBET' not in values
    assert set(comparison.obsm) == {'X_epiagent_rdi_pca'}
    assert not list((tmp_path/'evaluation').glob('*.png'))
    if annotated:
        monkeypatch.setattr(evaluation, '_pca', lambda *args: pytest.fail('PCA already available'))
        later = evaluation._execute(dict(input_path=report['analysis_path'], output_dir=str(tmp_path/'later'),
            representations='pca', metrics='homogeneity', label_key='cell_type', resolution=.8), 'later')
        summary = json.loads(Path(later['metrics_path']).read_text())
        assert summary['pca_source'] == 'stored'
        assert summary['representations']['X_epiagent_rdi_pca']['resolution'] == .8
    assert result['analysis_sha256'] == file_sha256(result['analysis_path'])
    owner.OWNERS[owner.RDI].verify_result(args, result)


def _reference_session(tmp_path, monkeypatch):
    from agent.application import ResearchAgentApplication
    from agent.orchestration import LLMPlanner
    from agent.tools.analysis import cell_representation as owner, prediction_evaluation as classification

    data, args = controlled_reference(tmp_path, monkeypatch, True)
    # Settings are already fixed for this failure-recovery fixture. Interactive
    # review of these settings is exercised in test_training_review.
    monkeypatch.setattr(owner,'training_review',lambda *_:{})
    del args['output_dir']
    data.obs_names = [f'q{i}' for i in range(len(data))]
    data.write_h5ad(tmp_path/'query.h5ad')
    monkeypatch.setattr(classification, 'call', lambda operation, args, local: local())

    def source(target, kind, **kw):
        return dict(target=target, source=dict(kind=kind, **kw))

    def step(name, tool, *sources):
        return dict(step_id=name, tool=tool, sources=list(sources), control_dependencies=[])

    class Script:
        model_id = 'scripted:session'
        def complete(self, *, prompt, response_schema):
            request = json.loads(prompt)
            if 'turn_schema_version' in request:
                self.offers = [g['handle'] for g in request['dialogue']['result_groups']
                               if g['tool'] == getattr(self, 'producer', None)]
                return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan',
                    target=self.steps[0]['tool'], input_results=self.offers, context='current' if self.offers else 'none')))
            if 'selection_schema_version' in response_schema.get('properties', {}):
                return json.dumps(dict(selection_schema_version=1, decision=dict(kind='select',
                    capability_ids=list(request['capabilities']))))
            if 'semantic_prompt_version' in request:
                for op in self.steps:
                    for row in op['sources']:
                        if row['source']['kind'] == 'context':
                            port = row['source']['handle']
                            item, = [o for o in request['active_outputs'] if o['source_port'] == port and o['producer_tool'] == self.producer]
                            row['source']['handle'] = item['handle']
                products = []
                for op in self.steps:
                    offer = request['products'][op['tool']]
                    port = offer.get('complete', 'metrics')
                    assert port in offer['choices']
                    products.append(dict(step_id=op['step_id'],name=op['step_id'],product=port,use=[]))
                return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=self.steps,
                                       products=products)))
            if 'dialogue_schema_version' in request:
                return json.dumps(dict(support='insufficient_evidence', paragraphs=[dict(kind='limitation',
                    text='Controlled session test.', citations=[], comparisons=[])]))
            raise AssertionError(tuple(request))

    model = Script()
    workspace = tmp_path/'workspace'
    app = ResearchAgentApplication(workspace, planner=LLMPlanner(model))
    app.sessions.create('s')

    def submit(turn, inputs, steps, text):
        model.steps = steps
        app = ResearchAgentApplication(workspace, planner=LLMPlanner(model))
        outcome = app.sessions.respond('s', turn, text, interpreter=model, expected_generation=app.sessions.load('s').generation,
            execution_inputs=inputs, submission=dict(request=dict(inputs=inputs), profile_id='scripted'))
        state = app.sessions.load('s')
        assert state.turns and state.turns[-1].turn_id == turn, (outcome, state.interactions[-1].admitted)
        return outcome, app.run_store.load(state.turns[-1].run_id)

    train = step('train', owner.RDI_TRAIN, source('dataset', 'input', input='input_path'),
                 *(source(key, 'input', input=key) for key in ('matrix_semantics', 'batch_label', 'device', 'model_resource_id')))
    return app, model, args, submit, source, step, train


def forbid_weights(monkeypatch, *, resolve=False):
    from agent.tools import _file_identity
    from agent.tools.analysis import cell_representation
    from agent.tools.models import epiagent, epiagent_rdi
    def unexpected(*args, **kwargs):
        pytest.fail('Reused fixed embeddings must not resolve or run models')
    if not resolve:
        monkeypatch.setattr(cell_representation, 'library', unexpected)
    for owner, names in ((epiagent, ('embed','prepare','load_model')),
                         (epiagent_rdi, ('load_model','prepare_sentences'))):
        for name in names:
            monkeypatch.setattr(owner, name, unexpected)
    def guard(operation):
        def check(path, *args, **kwargs):
            if Path(path).name in ('checkpoint','model.pth','classifier.pth'):
                pytest.fail(f'{operation} accessed {path}')
            return operation(path, *args, **kwargs)
        return check
    monkeypatch.setattr(Path, 'open', guard(Path.open))
    monkeypatch.setattr(_file_identity, 'file_sha256', guard(_file_identity.file_sha256))


def test_matching_prior_dataset(tmp_path, monkeypatch):
    from agent.tools.analysis import cell_representation as owner, integration_evaluation as comparison
    app, model, args, submit, source, step, train = _reference_session(tmp_path, monkeypatch)
    outcome, run = submit('training', args, [train], 'Train the reference integration model.')
    assert outcome.status == 'activated', outcome
    result = run.steps[0].result
    assert Path(result['analysis_path']).name == 'matching.h5ad'
    model.producer = owner.RDI_TRAIN
    forbid_weights(monkeypatch)
    from agent.application.turn_context import revision_results
    state = app.sessions.load('s')
    from agent.orchestration.prior_outputs import bindings_for_outputs
    bindings = {b.source_port:b for _, ports in bindings_for_outputs(state.results[-1].outputs,
                app.run_store, app.registry) for b in ports}
    for role in ('model', 'dataset'):
        assert bindings[role].manifest_sha256 == result['manifest_sha256']
    saved, = revision_results(app.sessions, state, state.revisions[-1])
    assert saved['cell_capabilities']['representations'] == {'initial':'X_epiagent_initial'}
    assert 'cell_type' in saved['cell_capabilities']['obs_fields']
    outcome, scores = submit('score', dict(metrics='ARI', use_rep='X_epiagent_initial', label_key='cell_type'),
        [step('comparison', comparison.TOOL, source('dataset', 'context', handle='dataset'))],
        'Evaluate ARI on the initial X_epiagent_initial matching embeddings against cell_type.')
    assert outcome.status == 'activated', outcome
    score, = scores.steps
    assert score.verification.passed and score.resolved_arguments['input_path'] == result['analysis_path']
    metrics = json.loads(Path(score.result['metrics_path']).read_text())
    assert metrics['batch_label'] == 'study'
    assert 'ari' in metrics['representations']['X_epiagent_initial']


def test_continue_after_failed_evaluations_before_first_revision(tmp_path, monkeypatch):
    from agent.tools.analysis import cell_representation as owner, integration_evaluation as comparison, prediction_evaluation as classification
    from agent.tools._file_identity import file_sha256
    app, model, args, submit, source, step, train = _reference_session(tmp_path, monkeypatch)
    model.producer = owner.RDI_INFER
    failed_inputs = []

    def fail(arguments, execution_identity):
        failed_inputs.append(arguments['input_path'])
        raise ValueError('Controlled downstream evaluation failure')

    with monkeypatch.context() as patch:
        patch.setattr(comparison, '_execute', fail)
        outcome, integration = submit('integration', dict(args, metrics='ARI', label_key='cell_type'), [
            train,
            step('rdi', owner.RDI_INFER, source('dataset', 'input', input='input_path'),
                 source('model', 'step_port', step='train', source_port='model')),
            step('comparison', comparison.TOOL, source('dataset', 'step_port', step='rdi', source_port='dataset'))],
            'Integrate the reference and calculate ARI against cell_type.')
    assert outcome.status == 'failed' and integration.steps[0].verification.passed
    assert integration.steps[1].verification.passed, integration.errors
    trained, rdi = (s.result for s in integration.steps[:2])
    with monkeypatch.context() as patch:
        patch.setattr(classification, '_execute', fail)
        outcome, mapping = submit('mapping', dict(input_path=str(tmp_path/'query.h5ad'), k=2,
            species='human', assembly='hg38', method='epiagent', matrix_semantics='native_tfidf', reference_label='cell_type'), [
            step('qdm', owner.QDM, source('dataset', 'input', input='input_path'), source('model', 'context', handle='model')),
            step('evaluate', classification.TOOL, source('predictions', 'step_port', step='qdm', source_port='dataset'),
                 source('evaluation', 'registered_choice', choice='classification'),
                 source('reference_label', 'input', input='reference_label'),
                 source('prediction_method', 'registered_choice', choice='L2'))],
            'Map this query with the completed RDI model and evaluate L2 against query cell_type.')
    assert {row['source_port'] for row in model.offers} == {'model', 'dataset'}
    assert outcome.status == 'failed' and mapping.steps[0].verification.passed
    qdm = mapping.steps[0]
    assert failed_inputs == [rdi['analysis_path'], qdm.result['analysis_path']]
    assert qdm.resolved_arguments['trained_model_path'] == rdi['manifest_path']
    assert qdm.resolved_arguments['trained_model_sha256'] == rdi['manifest_sha256']
    assert ad.read_h5ad(qdm.result['analysis_path']).uns['epiagent_qdm']['reference_sha256'] == rdi['analysis_sha256']
    model.producer = owner.QDM
    outcome, evaluation = submit('evaluate', dict(reference_label='cell_type'), [
        step(method, classification.TOOL, source('predictions', 'context', handle='dataset'),
             source('evaluation', 'registered_choice', choice='classification'),
             source('reference_label', 'input', input='reference_label'),
             source('prediction_method', 'registered_choice', choice=method)) for method in ('L2', 'cosine')],
        'Evaluate both predictions on the saved query against cell_type.')
    assert outcome.status == 'activated', outcome
    assert len(evaluation.steps) == 2
    for result in evaluation.steps:
        assert result.resolved_arguments['input_path'] == qdm.result['analysis_path']
        assert result.verification.passed
    assert file_sha256(trained['model_path']) == trained['model_sha256']
    assert file_sha256(qdm.result['analysis_path']) == qdm.result['analysis_sha256']

    from agent.application.scientific_context import accepted_objects
    revision, = app.sessions.load('s').revisions
    for _, dependencies in accepted_objects(app.sessions, [revision]).values():
        assert {(item.tool_name, item.source_port) for item in dependencies} >= {
            (owner.QDM, 'dataset'), (owner.RDI_INFER, 'model'), (owner.RDI_INFER, 'dataset')}


@pytest.mark.parametrize('separate', [True, False])
def test_reference_input_routes(tmp_path, monkeypatch, separate):
    """Compile both reference routes and run the same controlled CPU RDI owner."""
    from types import SimpleNamespace
    from agent.orchestration import AgentRequest, AgentRuntime, FileRunStore, RunStatus, build_default_tool_registry
    from agent.orchestration.semantic_compiler import (SemanticPlanCandidate, SemanticPlanStep, SemanticRegisteredChoiceSource,
        SemanticRequestInputSource as Input, SemanticStepOutputSource as Output,
        compile_semantic_plan)
    from agent.tools.analysis import cell_representation as owner
    from agent.tools import _native_process

    data, args = controlled_reference(tmp_path, monkeypatch, True)
    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    steps = []
    if separate:
        del args['input_path'], args['batch_label']
        for i, key in enumerate(['B', 'A'], 1):
            path = tmp_path / f'{key}.h5ad'
            data[data.obs.study == key].copy().write_h5ad(path)
            args.setdefault('input_paths', {})[f'source.{i-1}'] = str(path)
        steps.append(SemanticPlanStep('combine', 'concat_cells', (
            Input('datasets', 'source.0'), Input('datasets', 'source.1'), Input('output_dir', 'output_dir'),
            SemanticRegisteredChoiceSource('source_label', 'dataset'))))
        source = Output('dataset', 'combine', 'dataset')
    else:
        source = Input('dataset', 'input_path')
    steps.append(SemanticPlanStep('rdi', owner.RDI, (source, *(Input(k, k) for k in args if k != 'input_paths' and not k.endswith('_path')))))
    registry = build_default_tool_registry()
    request = AgentRequest('reference', 'Integrate the selected reference batches.', args)
    plan = compile_semantic_plan(request, SemanticPlanCandidate(tuple(steps)), registry)
    runtime = AgentRuntime(planner=SimpleNamespace(plan=lambda request, registry: plan),
                           registry=registry, run_store=FileRunStore(tmp_path/'store'))
    run = runtime.run(request)
    assert run.status is RunStatus.SUCCEEDED, run.errors
    assert [step.tool_name for step in run.steps] == (['concat_cells'] if separate else []) + [owner.RDI]
    actual = ad.read_h5ad(run.steps[-1].result['analysis_path'])
    assert actual.obs_names.equals(data.obs_names) and actual.obs.study.tolist() == data.obs.study.tolist()
    assert 'X_epiagent_rdi' in actual.obsm
    if separate:
        assert actual.obs.dataset.tolist() == ['0'] * 3 + ['1'] * 4
