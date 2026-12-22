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
                                    tmp_path,dict(**identity,source_sha256='2'*64),{})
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
                              tmp_path,dict(**identity,source_sha256='1'*64),{})


def test_observed_osp_sampling_uses_prediction_seed(tmp_path, monkeypatch):
    from epiagent import inference
    from agent.tools.analysis import cell_representation as rep

    path = str(tmp_path/'predicted.h5ad')
    checkpoint = tmp_path/'model.pth'
    checkpoint.touch()
    (tmp_path/'manifest.json').write_text('{}')
    pin = file_sha256(checkpoint)
    parent = dict(arguments=dict(trained_model_path='trained', trained_model_sha256='parent'),
                  provenance=dict(trained_manifest_sha256='parent',checkpoint_sha256=pin))
    monkeypatch.setattr(rep.OWNERS[rep.OSP_PREDICT].publication, 'selected',
                        lambda *_: (parent, dict(analysis_path=path, analysis_sha256='prediction')))
    monkeypatch.setattr(rep.OWNERS[rep.OSP_TRAIN].publication, 'selected',
                        lambda *_: ({'training':{'architecture':epiagent_osp.ARCHITECTURE}}, dict(model_path=str(checkpoint), model_sha256=pin)))
    monkeypatch.setattr(epiagent_osp, 'load_model', lambda *a, **kw: None)
    monkeypatch.setattr(inference, 'infer_cell_embeddings', lambda m, d, loader: next(iter(loader)).numpy())
    pred = ad.AnnData(uns=dict(osp_prediction=dict(trained_manifest_sha256='parent', checkpoint_sha256=pin,
                         device='cpu', batch_size=1, max_length=8, seed=17)))
    truth = ad.AnnData(sparse.csr_matrix(np.ones((1,12))))
    truth.obs['cell_sentences'] = [str(list(range(4,16)))]
    np.random.seed(93)
    tokens, _ = response._observed_embeddings(pred, truth, dict(input_path=path), False, {path:'prediction'})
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
