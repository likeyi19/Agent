import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from agent.tools.models.cell_prediction import encode_labels, imputation_features, reference_labels
from agent.tools.analysis.prediction_evaluation import evaluate


def data(matrix, cells, features):
    return ad.AnnData(sparse.csr_matrix(matrix, dtype=np.float32),
                      obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=features))


def test_label_table_order_and_native_class_order(tmp_path):
    ref = data([[1],[2]], ['B','A'], ['chr1:1-2'])
    table = tmp_path/'labels.tsv'
    table.write_text('barcode\tname\nA\tZ T cell\nB\tB cell\n')
    labels = reference_labels(ref,'name',table,'barcode')
    assert list(labels) == ['B cell','Z T cell']
    assert encode_labels(labels) == (['B cell','Z T cell'],[0,1])
    table.write_text('barcode\tname\nA\tZ T cell\nC\tB cell\n')
    with pytest.raises(ValueError,match='cell identity'):
        reference_labels(ref,'name',table,'barcode')


def test_feature_selection_uses_full_observed_signals_and_stable_ties():
    observed = data([[0,2,0,1],[1,0,1,0]], ['a','b'], ['w','x','y','z'])
    assert imputation_features(observed,'top',3,None).tolist() == [1,0,2]
    assert imputation_features(observed,'all',50000,None).tolist() == [0,1,2,3]
    assert imputation_features(observed,'explicit',50000,['z','w']).tolist() == [3,0]
    assert imputation_features(observed,'explicit',50000,'z, w').tolist() == [3,0]
    with pytest.raises(ValueError,match='unknown'):
        imputation_features(observed,'explicit',50000,['unknown'])
    with pytest.raises(ValueError,match='Top N'):
        imputation_features(observed,'top',5,None)


def test_evaluation_aligns_both_axes_and_exposes_undefined_correlations():
    reference = data([[0,1,2],[0,2,1]], ['a','b'], ['x','y','z'])
    reference.uns.update(matrix_semantics='native_tfidf',model_resource='mouse-ccre')
    reference.obs['labels']=['A','B']
    prediction = reference[[1,0],[2,0,1]].copy()
    prediction.uns.update(matrix_semantics='imputed_tfidf',imputation=dict(model_resource='mouse-ccre',assembly='mm10'))
    scores=evaluate(prediction,reference,dict(evaluation='imputation',reference_label='labels'))
    assert scores['cell_corr']['mean'] == pytest.approx(1)
    assert scores['feature_corr']['undefined'] == 1
    assert scores['cell_type_corr']['mean'] == pytest.approx(1)
    reference.var_names=['x','y','u']
    with pytest.raises(ValueError,match='identities'):
        evaluate(prediction,reference,dict(evaluation='imputation'))
    reference.uns['matrix_semantics']='peak_counts'
    with pytest.raises(ValueError,match='TF-IDF'):
        evaluate(prediction,reference,dict(evaluation='imputation'))


@pytest.mark.parametrize('method', ['epiagent', 'epizoo'])
def test_reconstruction_progress_counts_written_batches(tmp_path, monkeypatch, method):
    import h5py
    import numpy as np
    from agent.tools.models import cell_prediction, scientific_figures
    from agent.tools import training_progress as progress
    from epiagent import inference
    from epizoo.inference import signals

    source = data([[1, 0], [2, 3], [0, 2]], ['a', 'b', 'c'], ['x', 'y'])
    path = tmp_path / 'result.h5ad'
    events = []
    monkeypatch.setattr(cell_prediction, 'inference_loader', lambda method, sentence, *_: sentence)
    def predict(model, loader):
        return {'predicted_signals': np.full((len(loader), 2), -1, dtype=np.float32)}
    monkeypatch.setattr(inference, 'infer_reconstructed_signals',
                       lambda model, device, loader, **kw: predict(model, loader))
    monkeypatch.setattr(signals, 'predict_signals', lambda model, loader, **kw: predict(model, loader))
    monkeypatch.setattr(scientific_figures, 'imputation', lambda *a, **kw: pytest.fail('unexpected distribution scan'))
    def save(identity, observation):
        if observation['phase'] == 'signal_reconstruction':
            done = observation['completed']
            if done:
                with h5py.File(path) as handle:
                    assert np.all(handle['X'][:done] == -1)
            events.append((done, observation['total']))
    monkeypatch.setattr(progress, '_write', save)
    with progress.scope(progress.identity('run', 'impute', 1, tmp_path)):
        from types import SimpleNamespace
        model = SimpleNamespace(signal_decoder=SimpleNamespace(out_features=2), vocab_size=6)
        cell_prediction.reconstruct(path, source, model, source, [[], [], []],
            dict(method=method, batch_size=2, species='human', max_length=8, device='cpu'),
            mode='all', top_n=2, features=None, embeddings=False)
    assert events == [(0, 3), (2, 3), (3, 3)]


def test_classifier_preparation_binds_official_scope_and_excludes_other_tasks(monkeypatch):
    from types import SimpleNamespace
    from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequired
    from agent.schemas import StepOutputRef
    from agent.tools.analysis import cell_representation as owner

    args = dict(method='epiagent', species='human', assembly='hg38', input_path='query')
    context = SimpleNamespace(properties=lambda *_: {'measurement.X':'fragment_counts'},
                              coordinate_context=lambda *_,**__: {'conflicts':()}, admitted={},
                              selected={'train':(owner.DI, args)})
    entries = [dict(id='base', kind='representation_model', resource=dict(args, files={}))]
    for variant, tissue in [('B','brain'), ('NT','other')]:
        entries.append(dict(id=variant, kind='representation_model',
            resource=dict(args, files={'classes':{}}, official_classifier='EpiAgent-'+variant,
                          tissue_scope=tissue)))
    monkeypatch.setattr(owner,'library',lambda: SimpleNamespace(entries=lambda:entries, check=lambda e:e['resource']))
    with pytest.raises(ScientificInputRequired) as exc:
        owner.prepare_operation(args,context,tool=owner.PREDICT)
    assert exc.value.requirements[0].choices == ('brain','other')
    for tissue, expected in [('brain','B'), ('other','NT')]:
        bound = owner.prepare_operation(dict(args,tissue_scope=tissue),context,tool=owner.PREDICT)
        assert bound['model_resource_id'] == expected
    bound = owner.prepare_operation(dict(args,model_resource_id='EpiAgent-NT'),context,tool=owner.PREDICT)
    assert bound['model_resource_id'] == 'NT'
    assert owner.prepare_operation(args,context,tool=owner.DI)['model_resource_id'] == 'base'
    with pytest.raises(ScientificDiagnostic,match='incompatible'):
        owner.prepare_operation(dict(args,trained_model_path=StepOutputRef('train','manifest_path')),
                                context,tool=owner.PREDICT)
    table_args = dict(args,label_table_path='labels.tsv')
    for field in ('table_label_column', 'cell_id_column'):
        with pytest.raises(ScientificInputRequired) as missing:
            owner.prepare_operation(table_args, context, tool=owner.CLASSIFIER)
        assert missing.value.requirements[0].argument == field
        table_args[field] = 'cell_type' if field == 'table_label_column' else 'barcode'
    assert owner.prepare_operation(table_args,context,tool=owner.CLASSIFIER)['model_resource_id'] == 'base'


def test_exact_classifier_method_conflict_precedes_query_coordinate_questions(monkeypatch):
    from types import SimpleNamespace
    from agent.orchestration.scientific_inputs import ScientificDiagnostic
    from agent.tools.analysis import cell_representation as owner

    monkeypatch.setitem(owner.OWNERS, owner.CLASSIFIER, SimpleNamespace(
        load=lambda path, pin: ({'training': {'method': 'epiagent'}}, pin)))
    with pytest.raises(ScientificDiagnostic, match='different method'):
        owner.prepare_operation(dict(method='epizoo', trained_model_path='classifier',
                                     trained_model_sha256='a' * 64), None, tool=owner.PREDICT)


@pytest.mark.parametrize(('requested', 'effective'), [
    ('cpu', 'cpu'), ('CPU', 'cpu'), ('cuda', 'cuda'), ('CUDA', 'cuda'),
    ('CUDA:1', 'cuda:1'), ('cuda:2', 'cuda:2'), ('mps', 'mps'),
])
def test_native_device_spelling_preserves_device_selection(requested, effective):
    from agent.tools.analysis.cell_representation import native_device

    assert native_device(requested) == effective


@pytest.mark.parametrize('threshold', [-0.01, 1.01, float('nan'), float('inf'), -float('inf'), True, None])
def test_predict_rejects_invalid_rare_threshold_before_model_preparation(threshold):
    from agent.orchestration.scientific_inputs import ScientificDiagnostic
    from agent.tools.analysis import cell_representation as owner

    args = dict(method='epiagent', species='human', rare_threshold=threshold, filter_rare=False)
    with pytest.raises(ScientificDiagnostic, match='finite frequency between 0 and 1'):
        owner.prepare_operation(args, None, tool=owner.PREDICT)
    args.update(input_path='query', output_dir='unused', assembly='hg38')
    with pytest.raises(ValueError, match='finite frequency between 0 and 1'):
        owner.predict_cell_types(**args)


@pytest.mark.parametrize(('threshold', 'labels', 'filtered'), [
    (None, [0, 0, 1], None),
    (0, [0, 0, 1], [0, 0, 1]),
    (1 / 3, [0, 0, 1], [0, 0, 1]),
    (0.5, [0, 0, 1], [0, 0, 0]),
    (2 / 3, [0, 0, 1], [0, 0, 0]),
    (1, [0, 0, 0], [0, 0, 0]),
    (1, [0, 0, 1], 'all removed'),
])
def test_official_native_filter_preserves_raw_outputs(monkeypatch, threshold, labels, filtered):
    from epiagent import inference
    from agent.tools.models import epiagent
    from agent.tools.analysis.cell_representation import _validate_rare_threshold

    expected = np.array([[.8, .2] if label == 0 else [.3, .7] for label in labels])
    original = expected.copy()
    source_labels = labels.copy()
    monkeypatch.setattr(inference, 'infer_cell_types', lambda *a, **k:
        dict(predicted_labels=source_labels, predicted_probabilities=original))
    options = dict(device='cpu', batch_size=2, max_length=64, rare_threshold=threshold)
    if threshold is not None:
        _validate_rare_threshold(threshold)
    if filtered == 'all removed':
        def unexpected_filter(*args, **kwargs):
            pytest.fail('Native filtering would assign a class after masking every category')
        monkeypatch.setattr(inference, 'filter_rare_cell_types', unexpected_filter)
        with pytest.raises(ValueError, match='every predicted category.*or disable'):
            epiagent.classify(None, [[4]] * len(labels), **options)
    else:
        result = epiagent.classify(None, [[4]] * len(labels), **options)
        assert result.get('filtered_labels') == filtered
    np.testing.assert_array_equal(original, expected)
    assert source_labels == labels


@pytest.mark.parametrize('consumer', [
    'extract_cell_embeddings', 'predict_cell_types', 'impute_accessibility',
    'map_query_data', 'predict_osp_response', 'predict_pt_response',
])
def test_same_species_resource_belongs_to_selected_model(consumer, monkeypatch):
    from types import SimpleNamespace
    from agent.orchestration.active_context import ActivePlanningContext, planning_context
    from agent.orchestration.scientific_inputs import ScientificDiagnostic
    from agent.tools.analysis import cell_representation as owner
    from agent.schemas import StepOutputRef

    checkpoint = {'sha256': 'a'*64}
    entries = [dict(id=key, kind='representation_model', resource=dict(method='epiagent', species='human',
               assembly='hg38', files=dict(checkpoint=checkpoint))) for key in ('base', 'alternative')]
    monkeypatch.setattr(owner, 'library', lambda: SimpleNamespace(entries=lambda: entries,
                                                                   check=lambda entry: entry['resource']))
    training = dict(model_resource='base', method='epiagent', species='human', resources=dict(checkpoint=checkpoint),
                    annotation_resources=dict(hgnc='c'*64), supervised=['ATF1'], graph=dict(genes=['ATF1'], hgnc=dict(ATF1='HGNC:783')))
    monkeypatch.setattr(owner,'_model_owner',lambda *_:owner.OWNERS[owner.MODEL_SOURCE[consumer]])
    monkeypatch.setitem(owner.OWNERS, owner.MODEL_SOURCE[consumer], SimpleNamespace(
        load=lambda path, pin: (dict(training=training, result=dict(n_cells=64)), pin)))
    context = SimpleNamespace(tool=SimpleNamespace(name=consumer), step_id='query',
        properties=lambda *_: {'measurement.X':'fragment_counts'}, existing=lambda _: None,
        coordinate_context=lambda *_,**__: {'conflicts':()}, admitted={},
        interaction=SimpleNamespace(submission={}), selected={})
    args = dict(method='epiagent', species='human', assembly='hg38', input_path='cells',
                trained_model_path='model', trained_model_sha256='a'*64, model_resource_id='alternative')
    # Separate coverage for the gene checklist and OT population, independent of resource binding.
    args['target_genes'] = ['ATF1']
    from agent.tools.analysis import perturbation_panel as panel
    from agent.tools.analysis.unified_annotation import Gene, Vocabulary
    def vocabulary(*, expected):
        assert expected == training['annotation_resources']['hgnc']
        return Vocabulary([Gene('HGNC:783', 'ATF1')])
    monkeypatch.setattr(panel, 'vocabulary', vocabulary)
    explicit = dict(tool=consumer, argument='model_resource_id', value='alternative')
    args.pop('method')
    if consumer == owner.EMBED:
        monkeypatch.setattr(owner.species_models, 'parent_operation', lambda path, pin: None)
    with planning_context(ActivePlanningContext('session',None,0,(),task={})):
        assert owner.prepare_operation(args, context, tool=consumer)['model_resource_id'] == 'base'
        context.selected['fit'] = (owner.MODEL_SOURCE[consumer], dict(method='epiagent', species='human'))
        planned = dict(args, trained_model_path=StepOutputRef('fit', 'manifest_path'))
        assert 'model_resource_id' not in owner.prepare_operation(planned, context, tool=consumer)
        context.selected['fit'][1]['model_resource_id'] = 'base'
        assert owner.prepare_operation(planned, context, tool=consumer)['model_resource_id'] == 'base'
    with planning_context(ActivePlanningContext('session',None,0,(),task=dict(parameter_overrides=[explicit]))):
        with pytest.raises(ScientificDiagnostic, match='resource differ'):
            owner.prepare_operation(args, context, tool=consumer)
    if consumer == owner.EMBED:
        monkeypatch.setattr(owner.species_models, 'parent_operation', lambda path, pin: None)  # Standard training fixture.
        training.update(method='epizoo')
        entries.extend(dict(id=key, kind='representation_model', resource=dict(species='mouse', method='epizoo',
            assembly='mm10', files=dict(checkpoint=chk))) for key, chk in [('mouse', checkpoint), ('other', {'sha256':'b'*64})])
        cross = dict(args, method='epizoo', species='mouse', assembly='mm10', model_resource_id='mouse')
        assert owner.prepare_operation(cross, context, tool=consumer)['model_resource_id'] == 'mouse'
        with pytest.raises(ScientificDiagnostic, match='specified model resource'):
            owner.prepare_operation(dict(cross, model_resource_id='other'), context, tool=consumer)


@pytest.mark.parametrize('mode,features', [('explicit', ['x']), ('all', None)])
def test_reduced_decoder_needs_ordered_features(tmp_path, monkeypatch, mode, features):
    import torch
    from epiagent.model import EpiAgent
    from agent.tools.models import cell_prediction, scientific_figures, epiagent

    monkeypatch.setattr(scientific_figures, 'imputation', lambda *a, **kw: pytest.fail('unexpected distribution scan'))
    source = data([[1, 0, 2]], ['a'], ['x', 'y', 'z'])
    cfg = dict(vocab_size=7, embedding_dim=16, num_layers=1, max_rank_embeddings=8,
               num_attention_heads=2, use_flash_attn=False, decoder_features=2)
    model = EpiAgent(**cfg)
    with torch.no_grad():
        model.signal_decoder.weight.zero_()
        model.signal_decoder.bias.copy_(torch.tensor([30., 10.]))
    torch.save(model.state_dict(), tmp_path/'weights')
    cfg.pop('decoder_features')
    model = epiagent.load_model(tmp_path/'weights', 'cpu', config=cfg, continuous=True, from_backbone=True)
    if mode == 'all':
        assert epiagent.embed(model, [[4,6]], device='cpu', batch_size=1, max_length=8).shape == (1, 16)
    path = tmp_path/'result.h5ad'
    def reconstruct(**kwargs):
        cell_prediction.reconstruct(path, source, model, source, [[4,6]],
            dict(method='epiagent', batch_size=1, species='human', max_length=8, device='cpu'),
            mode=mode, top_n=1, features=features, embeddings=False, **kwargs)
    with pytest.raises(ValueError, match='decoder'):
        reconstruct()
    with pytest.raises(ValueError, match='decoder'):
        reconstruct(decoder_ccres=['x', 'x'])
    assert not path.exists()
    reconstruct(decoder_ccres=['z', 'x'])
    output = ad.read_h5ad(path)
    assert list(output.var_names) == (features or ['z', 'x'])
    np.testing.assert_array_equal(output.X, [[10.]] if features else [[30.,10.]])


def test_fixed_imputation_distribution_and_native_correlations(tmp_path, monkeypatch):
    from pathlib import Path
    import json
    from agent.tools.analysis import prediction_evaluation as ev, sequence_prediction
    from epizoo.metrics.correlations import compute_imputation_correlations
    from agent.tools._file_identity import file_sha256

    monkeypatch.setattr(sequence_prediction,'library', lambda:pytest.fail('unneeded model lookup'))
    rng = np.random.default_rng(78)
    reference = ad.AnnData(sparse.random(65, 63, density=.25, random_state=rng, dtype='f4',format='csr'))
    reference.obs['cell_type'] = ['a']*25 + ['b']*40
    identity = dict(frequency_sha256='f'*64, vocabulary_sha256='b'*64, assembly='hg38')
    reference.uns.update(identity, matrix_semantics='native_tfidf', model_resource='alternate')
    from agent.tools.analysis import sequence_reference
    entries = [dict(kind='genome', resource=dict(assembly=name, species={'taxonomy_id':9606},
        genome=dict(fasta={'sha256':'a'*64}, fai={'sha256':'b'*64}))) for name in ('hg38','GRCh38')]
    monkeypatch.setattr(sequence_reference, 'qualified_genome_entries', lambda: entries)
    reference.uns['assembly'] = 'GRCh38'
    reference.uns['resources'] = {k: {'sha256': reference.uns.pop(k + '_sha256')}
                                  for k in ('frequency', 'vocabulary')}
    ordered = reference[::-1, ::2].copy()
    prediction = ad.AnnData(rng.normal(size=ordered.shape).astype('f4'), obs=ordered.obs, var=ordered.var,
        uns=dict(matrix_semantics='imputed_tfidf', imputation=dict(identity,model_resource='original')))
    expected = compute_imputation_correlations(ordered, prediction, return_summary=False)
    measured, fixed = tmp_path/'measured.h5ad', tmp_path/'fixed.h5ad'
    prediction.obsm['X_epizoo'] = rng.normal(size=(prediction.n_obs,4))
    reference.layers['other'] = reference.X
    reference.write_h5ad(measured)
    prediction.write_h5ad(fixed)
    before = file_sha256(fixed)
    import h5py
    read = h5py.Dataset.__getitem__
    def signals_only(dataset, key):
        assert not dataset.name.startswith(('/obsm/', '/layers/'))
        return read(dataset, key)
    monkeypatch.setattr(h5py.Dataset, '__getitem__', signals_only)
    for mode in ('imputation_distribution', 'imputation'):
        root = tmp_path/mode
        result = ev._execute(dict(input_path=str(fixed),reference_path=str(measured),output_dir=str(root),
                                  evaluation=mode), None)
        scores = json.loads(Path(result['metrics_path']).read_text())
        assert scores['n_features'] == ordered.n_vars
        assert (root/'signal-distributions.png').exists() == (mode == 'imputation_distribution')
        assert (root/'cell-corr.tsv').exists() == (mode == 'imputation')
    for key, values in expected.items():
        table = pd.read_csv(root/(key.replace('_','-')+'.tsv'), sep='\t')
        np.testing.assert_allclose(table.pearson_r, values, atol=1e-6)
    reference.uns['frequency_sha256'] = 'e'*64
    reference.write_h5ad(measured)
    with pytest.raises(ValueError,match='frequency'):
        ev._execute(dict(input_path=str(fixed),reference_path=str(measured),output_dir=str(tmp_path/'invalid'),
                         evaluation=mode), None)
    assert file_sha256(fixed) == before
