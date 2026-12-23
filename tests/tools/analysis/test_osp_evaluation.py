"""Independent stimulation response evaluation, using small fixed operands."""
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.linear_model import LinearRegression

from agent.orchestration.scientific_inputs import ScientificInputRequired
from agent.tools._file_identity import file_sha256
from agent.tools.analysis import prediction_evaluation as evaluation, response_evaluation as response
from agent.tools.models import epiagent_osp


def test_fitted_change_and_native_feature_order():
    rng = np.random.default_rng(738)
    measured = rng.random((4, 2400))
    truth = measured.mean(axis=0)
    rest = 0.8*truth + np.repeat([0., 1.], 1200)
    prediction = measured[::-1] - 0.6
    mean = prediction.mean(axis=0)
    indices = rng.permutation(2400)
    scores = np.sign(truth-rest)[indices]
    metrics, table = response.osp_metrics(mean, rest, truth, prediction, sparse.csr_matrix(measured),
                                          indices, scores, 2_000_000)
    assert set(table.loc[table.top1000, 'feature_index']) == set(indices[:1000])
    for subset, scope in ((slice(None), 'all'), (indices[:1000], 'top1000')):
        x, y = (mean-rest)[subset, None], (truth-rest)[subset]
        assert metrics['change_r2_'+scope] == pytest.approx(LinearRegression().fit(x, y).score(x, y))
        assert metrics['r2_'+scope] == pytest.approx(1)
    assert metrics['wasserstein_top1000'] == pytest.approx(np.sqrt(1000)*0.6)
    for n, entry in metrics['direction_accuracy'].items():
        assert entry['combined'] == .5 and entry['up'] == 0 and entry['down'] == 1
        assert entry['combined_count'] == 2*min(int(n),1200)
        assert entry['complete'] == (int(n) <= 1200)


def test_one_sided_and_missing_da():
    x = np.array([1.,2.,3.])
    for n in (2, 0):
        metrics, _ = response.osp_metrics(x, x-1, x+2, x[None], sparse.csr_matrix(x[None]),
                                           np.arange(n), np.ones(n), 100)
        entry = metrics['direction_accuracy']['100']
        assert metrics['change_r2_all'] is None
        assert 'top1000_unavailable' in metrics and 'change_r2_top1000' not in metrics
        assert entry['down'] is None and entry['down_count'] == 0
        assert entry['combined_count'] == n and entry['combined'] == (1 if n else None)


def test_unpaired_alternate_reference_and_no_model_load(tmp_path, monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail('signal evaluation cannot run a model')
    monkeypatch.setattr(epiagent_osp, 'load_model', forbidden)
    monkeypatch.setattr(epiagent_osp, 'predict', forbidden)
    monkeypatch.setattr(response, 'rank_measured_features', lambda r,t: (np.arange(3),np.array([2.,1.,-1.])))
    from agent.tools.models import osp_figure
    monkeypatch.setattr(osp_figure, 'draw_evaluation', lambda *args: None)
    identity = dict(frequency_sha256='a'*64, vocabulary_sha256='b'*64)
    p = ad.AnnData(np.array([[-2.,8.,1.]]), var=pd.DataFrame(index=['x','y','z']),
        uns=dict(assembly='hg38',matrix_semantics=epiagent_osp.MEASUREMENT,
            osp_prediction=dict(**identity,source_sha256='1'*64, measurement=epiagent_osp.MEASUREMENT,
                                trained_manifest_sha256='f'*64)))
    r = ad.AnnData(sparse.csr_matrix([[3,2,1],[3,1,0],[1,4,3],[0,6,2],[2,5,4]]),
        var=pd.DataFrame(index=['z','y','x']), obs=pd.DataFrame(dict(wave=['a','a','b','b','b']),
        index=list('mnopq')))
    metrics = response.evaluate_osp(p,r,dict(reference_label='wave',control_label='a',stimulated_label='b'),
                                    tmp_path,dict(**identity,source_sha256='2'*64))
    assert (metrics['predicted_cells'],metrics['truth_cells'],metrics['resting_cells']) == (1,3,2)
    assert metrics['prediction_resting_cells'] == 1
    assert metrics['prediction_source_sha256'] == '1'*64
    assert 'measured reference resting mean' in metrics['change_baseline']
    frame = pd.read_csv(tmp_path/'da_ccres.tsv.gz',sep='\t')
    assert list(frame.ccre) == ['x','y','z']
    np.testing.assert_allclose(frame.observed_change, [2.5,3.5,-2])
    np.testing.assert_allclose(frame.predicted_change, [-2.5,6.5,-2])
    with pytest.raises(ValueError, match='identities'):
        response.evaluate_osp(p,r,dict(reference_label='wave',control_label='a',stimulated_label='b'),
                              tmp_path,dict(**identity,source_sha256='1'*64))


def test_observed_osp_sampling_uses_prediction_seed(tmp_path, monkeypatch):
    from epiagent import inference
    from agent.tools.analysis import response_projection as project, model_inputs
    from agent.tools.analysis import prediction_evaluation
    reference = tmp_path/'truth.h5ad'
    info = dict(device='cpu', batch_size=1, max_length=8, source_sha256='orig', model_resource='id',
                vocabulary_sha256='v', frequency_sha256='f', seed=17)
    truth = ad.AnnData(sparse.csr_matrix(np.ones((1,12))), uns=info)
    truth.obs['cell_sentences'] = [str(list(range(4,16)))]
    truth.obs['wave'] = ['stim']
    truth.write_h5ad(reference)
    monkeypatch.setattr(project, 'library', lambda:None)
    monkeypatch.setattr(model_inputs, 'prediction_encoder', lambda *a,**k: ('weights', {'architecture':{}}))
    monkeypatch.setattr(prediction_evaluation, '_prepare_native_reference',
                        lambda *a,**kw: (truth, {}, {'resource':'v'}))
    monkeypatch.setattr(epiagent_osp, 'load_model', lambda *a, **kw: None)
    monkeypatch.setattr(inference, 'infer_cell_embeddings', lambda m, d, loader: next(iter(loader)).numpy())
    np.random.seed(93)
    _, _, tokens, _ = project.measured(truth, reference, 'different',
        dict(reference_label='wave',stimulated_label='stim', seed=123), dict(provenance=info), {}, False)
    expected = np.random.RandomState(17).choice(range(4,16), 6, replace=False)
    np.testing.assert_array_equal(tokens[0], [1, *sorted(expected), 2])


@pytest.mark.parametrize('budget', [None, 321])
def test_exact_source_contrast_and_ot_preparation(tmp_path, budget):
    from agent.orchestration import build_default_tool_registry
    spec = build_default_tool_registry().get(evaluation.TOOL)
    source, prediction = tmp_path/'one', tmp_path/'two'
    ad.AnnData(np.ones((2,2)),obs=pd.DataFrame({'wave':['s','t']},index=['A','B'])).write_h5ad(source)
    ad.AnnData(np.ones((1,2)),uns=dict(matrix_semantics=epiagent_osp.MEASUREMENT,
        osp_prediction=dict(source_sha256=file_sha256(source),input_measurement='peak_counts',
            assembly='hg38',condition_column='wave',query_resting_label='s',query_stimulated_label='t'))).write_h5ad(prediction)
    context = SimpleNamespace(existing=lambda path: SimpleNamespace(path=path,sha256=file_sha256(path)),
                              properties=lambda *a: {})
    args = dict(input_path=prediction,reference_path=source,evaluation='perturbation_response')
    if budget:
        args['ot_max_iterations'] = budget
    prepared = spec.preparation_owner(args,context)
    assert prepared.keys()-args.keys() <= spec.application_inputs
    assert prepared['ot_max_iterations'] == (budget or 2_000_000)
    assert (prepared['reference_label'],prepared['control_label'],prepared['stimulated_label']) == ('wave','s','t')
    ad.AnnData(np.ones((2,2)),obs=pd.DataFrame({'other':['g','h']},index=['U','V'])).write_h5ad(source)
    with pytest.raises(ScientificInputRequired) as exc:
        spec.preparation_owner(dict(args,reference_label='other'),context)
    assert {r.argument:r.choices for r in exc.value.requirements} == {
        'control_label':('g','h'), 'stimulated_label':('g','h')}


def test_uploaded_osp_signals_without_model_or_history(tmp_path, monkeypatch):
    import json
    from agent.tools.analysis import sequence_prediction
    from pathlib import Path

    identity = dict(frequency_sha256='a'*64, vocabulary_sha256='b'*64)
    fixed = ad.AnnData(np.array([[.5,.1,.9],[.6,.2,.8]]), obs=pd.DataFrame(index=['c','d']),
        uns=dict(matrix_semantics=epiagent_osp.MEASUREMENT, assembly='hg38', osp_prediction=identity))
    truth = ad.AnnData(sparse.csr_matrix([[.1,.2,.3],[.3,.4,.2],[.4,.1,.8],[.7,.2,.6]]),
        obs=pd.DataFrame(dict(condition=['r','r','s','s']), index=list('abcd')),
        uns=dict(identity,assembly='hg38',matrix_semantics='native_tfidf'))
    fixed.write_h5ad(tmp_path/'fixed.h5ad')
    truth.write_h5ad(tmp_path/'truth.h5ad')
    monkeypatch.setattr(sequence_prediction,'library',lambda: pytest.fail('model lookup'))
    monkeypatch.setattr(response, 'rank_measured_features', lambda r,t: (np.arange(3),np.array([2.,1.,-1.])))
    result = evaluation._execute(dict(input_path=str(tmp_path/'fixed.h5ad'),reference_path=str(tmp_path/'truth.h5ad'),
        evaluation='perturbation_response',reference_label='condition',control_label='r',stimulated_label='s',
        output_dir=str(tmp_path/'scores')),None)
    scores = json.loads(Path(result['metrics_path']).read_text())
    assert scores['response_model'] == 'OSP' and scores['truth_cells'] == 2
    assert not scores.get('trained_manifest_sha256') and not scores.get('prediction_source_sha256')
    assert not (tmp_path/'scores/osp-states.png').exists()
    from agent.tools.analysis import response_projection
    fits = []
    def fit(x, seed):
        fits.append(seed)
        return x, 3
    monkeypatch.setattr(response_projection, 'state_projection', fit)
    fixed.obsm['X_epiagent_osp'] = np.eye(2)
    fixed.obsm['X_epiagent_resting'] = -np.eye(2)
    fixed.write_h5ad(tmp_path/'paired.h5ad')
    for name, settings in [('all', {}), ('static', dict(plot_umap=False)), ('plain', dict(plot=False))]:
        root = tmp_path/name
        actual = evaluation._execute(dict(input_path=str(tmp_path/'paired.h5ad'),reference_path=str(tmp_path/'truth.h5ad'),
            evaluation='perturbation_response',reference_label='condition',control_label='r',stimulated_label='s',
            output_dir=str(root), umap_seed=19, **settings), None)
        assert actual['metrics_sha256'] == result['metrics_sha256']
        assert (root/'osp-fitting.png').exists() == (name != 'plain')
        assert (root/'state.png').exists() == (root/'condition.png').exists() == (name == 'all')
    reused = tmp_path/'reused'
    evaluation._execute(dict(input_path=str(tmp_path/'paired.h5ad'),reference_path=str(tmp_path/'truth.h5ad'),
        evaluation='perturbation_response',reference_label='condition',control_label='r',stimulated_label='s',
        output_dir=str(reused), coordinates_path=str(tmp_path/'all/states.h5ad')),None)
    assert (reused/'state.png').is_file() and not (reused/'states.h5ad').exists()
    assert fits == [19]
