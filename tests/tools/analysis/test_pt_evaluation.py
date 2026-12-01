import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from agent.tools.analysis import prediction_evaluation as owner


def test_native_metrics_use_measured_directions_and_report_each_denominator():
    from epiagent.utils import pt_response_metrics
    prediction = np.array([-1, 5, 3, 1, 9.])
    control = np.array([2, 2, 2, 2, 9.])
    observed = np.array([3, 4, 1, 0, 9.])
    metrics, changes = pt_response_metrics(prediction, control, observed, [3, 0, 1, 2, 4], [-2, 3, 5, -1, 0])
    direction = metrics['direction_accuracy']['100']
    assert direction == dict(up=dict(count=2, correct=1, accuracy=.5),
                             down=dict(count=2, correct=1, accuracy=.5), combined=.5, complete=False)
    assert metrics['pearson_top1000'] is None
    from scipy.stats import pearsonr
    assert metrics['pearson_available_da'] == pytest.approx(pearsonr(observed[:4], prediction[:4]).statistic)
    assert metrics['control_pearson_top1000'] is None
    assert set(changes.feature_index) == {0, 1, 2, 3}
    assert pt_response_metrics([1, 1], [1, 1], [1, 1], [], [])[0]['pearson_all'] is None
    with pytest.raises(ValueError, match='distinct valid'):
        pt_response_metrics(prediction, control, observed, [-1], [1])


def test_top1000_selection_is_independent_of_prediction():
    from epiagent.utils import pt_response_metrics
    control = np.ones(2400)
    measured = np.tile([.5, 1.5], 1200)
    score = (measured - control) * np.arange(1, 2401)
    for prediction, expected in [(measured, 1.), (2 - measured, -1.)]:
        report, changes = pt_response_metrics(prediction, control, measured, np.arange(2400), score)
        assert report['pearson_top1000'] == pytest.approx(expected)
        assert changes.loc[changes.top1000].feature_index.tolist() == list(range(1400, 2400))
        assert report['direction_accuracy']['1000']['complete']
        assert report['direction_accuracy']['2000']['up']['count'] == 1200
        assert not report['direction_accuracy']['2000']['complete']


def test_unpaired_evaluation_aligns_features_and_contexts(tmp_path, monkeypatch):
    from agent.tools.analysis import perturbation_panel as panel
    from agent.tools.analysis.unified_annotation import Gene, Vocabulary
    vocab = Vocabulary([Gene('HGNC:1', 'G', aliases=('old-G','ambiguous')),
                        Gene('HGNC:2', 'missing', aliases=('ambiguous',))])
    monkeypatch.setattr(panel, 'vocabulary', lambda: vocab)
    # A prediction from one cell can be evaluated against unrelated cells.
    # Distinct directions in B would reverse the result if it leaked into A.
    keys = dict(assembly='hg38', frequency_sha256='a'*64, vocabulary_sha256='b'*64)
    def cells(ids, **labels):
        return pd.DataFrame(labels, index=ids)
    pred = ad.AnnData(np.array([[2., -1.], [1., 1.]]),
        obs=cells(['prediction-1','prediction-2'], target_gene=['G','missing'], line=['A','B']),
        var=cells(['y','x']), uns=dict(keys, matrix_semantics='pt_predicted_tfidf'))
    truth = ad.AnnData(sparse.csr_matrix([[1., 1., 0.], [0., 2., 0.], [2., 0., 0.], [1., 1., 1.], [2., 2., 2.]]),
        obs=cells(['ctrl-A','obs-A','obs-B','u','v'], condition=['control','old-G','HGNC:1','unresolved','ambiguous'], line=['A','A','B',None,None]),
        var=cells(['x','y','z']), uns=dict(keys, matrix_semantics='native_tfidf'))
    args = dict(evaluation='perturbation_response', reference_label='condition', control_label='control', context_column='line')
    scores = owner.evaluate(pred, truth, args, figure_dir=tmp_path)
    a, b = scores['comparisons']
    assert (a['predicted_cells'], a['control_cells'], a['measured_perturbed_cells']) == (1, 1, 1)
    assert a['pearson_all'] == pytest.approx(1.)
    assert a['top_da_features'] == 0 and a['control_pearson_all'] is None
    assert b['status'] == 'unavailable' and b['control_cells'] == 0
    assert list(tmp_path.iterdir()) == []
    pred.obs['cell_line'] = pred.obs['line']
    truth.obs['cell_line'] = truth.obs['line']
    automatic = owner.evaluate(pred, truth, dict(args, context_column=None))
    assert automatic['context_source'] == 'pooled'
    assert automatic['comparisons'][0]['measured_perturbed_cells'] == 2
    assert a['target_hgnc_id'] == 'HGNC:1'
    assert automatic['unmatched_labels']['ambiguous']['candidate_hgnc_ids'] == ['HGNC:1', 'HGNC:2']
    assert automatic['unmatched_labels']['unresolved']['status'] == 'unresolved'
    for key in ('frequency_sha256', 'vocabulary_sha256'):
        old = truth.uns.pop(key)
        with pytest.raises(ValueError, match=key):
            owner.evaluate(pred, truth, args)
        truth.uns[key] = old
    truth.var_names = ['absent', 'y', 'z']
    with pytest.raises(ValueError, match='decoder feature'):
        owner.evaluate(pred, truth, args)


def test_raw_reference_prepares_observed_peaks_on_full_vocabulary(tmp_path):
    import types
    from epiagent.preprocessing import global_TFIDF
    from agent.tools._file_identity import file_sha256
    bed = tmp_path/'ccre.bed'
    bed.write_text('chr1\t0\t2\nchr1\t2\t4\nchr1\t4\t6\n')
    freq = tmp_path/'frequency.npy'
    np.save(freq, np.array([2., 4., 1.]))
    files = {k:dict(path=str(p), sha256=file_sha256(p)) for k, p in [('frequency',freq),('vocabulary',bed)]}
    entry = dict(id='model', kind='representation_model', resource=dict(method='epiagent', species='human',
                 assembly='hg38', files=files))
    catalog = types.SimpleNamespace(get=lambda _: entry)
    data = ad.AnnData(sparse.csr_matrix([[2., 2., 96.]],dtype='f4'),
        var=pd.DataFrame(index=['chr1:0-2', 'chr1:2-4', 'chr1:4-6']),
        uns=dict(assembly='hg38', matrix_semantics='fragment_counts'))
    predicted = data[:, [1,0]].copy()
    predicted.uns.update(pt_prediction=dict(model_resource='model'),
                         **{k+'_sha256':v['sha256'] for k,v in files.items()})
    path = tmp_path/'reference.h5ad'
    args = dict(reference_path=str(path))
    reordered = data[:, [2,1,0]].copy()
    reordered.write_h5ad(path)
    result, trace, _ = owner.prepare_pt_reference(predicted, reordered, args, file_sha256(path), catalog)
    expected = global_TFIDF(data, np.load(freq))
    assert trace['route'] == 'reordered_cCRE_matrix' and trace['canonical_features'] == 3
    np.testing.assert_array_equal(result.X.toarray(), expected.X.toarray())
    prepared = result[:, [1,0]].copy()
    assert owner.prepare_pt_reference(predicted, prepared, args, 'unused', None)[0] is prepared
    with pytest.raises(ValueError, match='conflicts'):
        owner.prepare_pt_reference(predicted, prepared, dict(args, reference_matrix_semantics='peak_counts'), '', None)
    coincident = data[:, [0, 1]].copy()
    coincident.write_h5ad(path)
    result, trace, _ = owner.prepare_pt_reference(predicted, coincident, args, file_sha256(path), catalog)
    observed = data.copy()
    observed.X = sparse.csr_matrix([[2., 2., 0.]], dtype='f4')
    np.testing.assert_array_equal(result.X.toarray(), global_TFIDF(observed, np.load(freq)).X.toarray())
    assert trace['route'] == 'summed_peak_signal' and result.var_names.equals(data.var_names)

    peaks = data[:, [0,2]].copy()
    peaks.var_names = ['chr1:0-1', 'chr1:4-6']
    peaks.write_h5ad(path)
    result, trace, _ = owner.prepare_pt_reference(predicted, peaks, args, file_sha256(path), catalog)
    assert trace['route'] == 'summed_peak_signal' and result.n_vars == 3
    assert result.X[0, 1] == 0 and result.X[0, 2] > 0


def test_direction_figure_includes_combined_fraction_and_measured_scope(tmp_path, monkeypatch):
    from epiagent.utils import pt_response_metrics
    from agent.tools.analysis.response_evaluation import _draw
    from agent.tools.models import scientific_figures
    metrics, changes = pt_response_metrics([0., 0., 2.], [1., 1., 1.], [2., 0., 2.],
                                          [0, 1, 2], [2., -1., 1.])
    changes['target_gene'] = 'A'
    changes['context'] = 'X'
    figures = {}
    monkeypatch.setattr(scientific_figures, 'save', lambda fig, root, name: figures.update({name: fig}))
    _draw(changes, [dict(metrics, target_gene='A', context='X')], tmp_path, 'batch')
    fig = figures['pt-direction.png']
    assert [ax.get_title() for ax in fig.axes] == ['Upward', 'Downward', 'Combined']
    assert 'Measured controls grouped by batch' == fig.get_suptitle()
    for axis, accuracy in zip(fig.axes, [.5, 1., 2/3]):
        np.testing.assert_allclose(axis.lines[0].get_ydata(), accuracy)


def test_evaluation_keeps_only_requested_reference_resource(tmp_path):
    from types import SimpleNamespace
    from agent.tools._file_identity import file_sha256
    from agent.orchestration.active_context import ActivePlanningContext, planning_context

    ref = ad.AnnData(np.ones((2, 1)), obs=pd.DataFrame({'condition':['control','gene']}, index=['a','b']),
                     uns=dict(assembly='hg38', matrix_semantics='native_tfidf'))
    path = tmp_path/'reference.h5ad'
    ref.write_h5ad(path)
    source = SimpleNamespace(path=path, sha256=file_sha256(path))
    context = SimpleNamespace(tool=SimpleNamespace(name=owner.TOOL), step_id='evaluate',
        properties=lambda *_: {'measurement.X':'native_tfidf'}, existing=lambda _: source,
        interaction=SimpleNamespace(submission={}))
    args = dict(evaluation='perturbation_response', reference_path=str(path), reference_label='condition',
                control_label='control', reference_model_resource_id='other')
    row = dict(tool=owner.TOOL, argument='reference_model_resource_id', value='other')
    prediction = ad.AnnData(uns=dict(pt_prediction=dict(model_resource='bound')))
    with planning_context(ActivePlanningContext('session',None,0,(),task={})):
        prepared = owner.prepare_operation(args, context)
        assert 'reference_model_resource_id' not in prepared
        assert owner.prepare_pt_reference(prediction, ref, prepared, source.sha256, None)[0] is ref
    with planning_context(ActivePlanningContext('session',None,0,(),task=dict(parameter_overrides=[row]))):
        prepared = owner.prepare_operation(args, context)
        assert prepared['reference_model_resource_id'] == 'other'
        with pytest.raises(ValueError, match='differs from prediction'):
            owner.prepare_pt_reference(prediction, ref, prepared, source.sha256, None)
