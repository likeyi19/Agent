from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from agent.orchestration.registry import ScientificDeliverySpec
from agent.tools import training_progress as progress
from agent.tools.models import osp_figure, scientific_figures as plots


def declaration(figures):
    files = {name: (name, mime) for name, mime in [
        ('legacy.png', 'image/png'), ('first.png', 'image/png'), ('metadata.json', 'application/json')]}
    return ScientificDeliverySpec('contract.v1', 'artifact', files, dict, dict, figures=figures)


@pytest.mark.parametrize('figures', [(), (('legacy.png','old'),), (('legacy.png','old'),('first.png','new'))])
def test_figure_declaration_cardinality(figures):
    assert declaration(figures).figures == figures


@pytest.mark.parametrize('figures', [(('first.png','a'),('first.png','b')), (('metadata.json','a'),), (('absent.png','a'),)])
def test_figure_declaration_requires_independent_pngs(figures):
    with pytest.raises(ValueError):
        declaration(figures)


def test_pinned_figures_include_only_real_members_and_keep_revision(tmp_path, monkeypatch):
    from agent.application import native_delivery as delivery
    from agent.orchestration import verification_authority, prior_outputs
    from agent.tools._file_identity import file_closure
    spec = declaration((('legacy.png','old'),('first.png','new')))
    output = SimpleNamespace(run_id='run', step_id='step', name='result', accepted_step_sha256='step-sha')
    step = SimpleNamespace(step_id='step',tool_name='science')
    revision = SimpleNamespace(outputs=[output,output],revision_id='rev')
    app = SimpleNamespace(_application=SimpleNamespace(
        registry={'science':SimpleNamespace(scientific_delivery=spec)},
        run_store=SimpleNamespace(load=lambda _:SimpleNamespace(steps=[step]))))
    manifest = {'files':[]}
    monkeypatch.setattr(delivery,'_publication',lambda *_, **kw: (
        None,'run','step',step,None,'accepted',tmp_path,manifest,'manifest-sha',manifest,spec))
    monkeypatch.setattr(verification_authority,'_accepted',lambda *_, **kw: (None,None,None,'accepted'))
    monkeypatch.setattr(prior_outputs,'accepted_step_digest',lambda _: 'step-sha')
    accepted = lambda: delivery.accepted_figures(app,output,revision)
    assert accepted() == ()
    for name, kind in spec.figures:
        path = tmp_path/name
        path.write_bytes(name.encode())
        manifest['files'].extend(file_closure([path]))
        figures = accepted()
        assert figures[-1]['sha256'] == manifest['files'][-1]['sha256']
        meta = figures[-1]['metadata']
        assert (meta['figure_id'],meta['kind'],meta['revision_id'],meta['manifest_sha256']) == (name,kind,'rev','manifest-sha')
    assert len(figures) == 2
    # Inventory describes accepted metadata. The download verifies the bytes.
    path.write_bytes(b'changed')
    assert accepted() == figures
    output.accepted_step_sha256 = 'different-step'
    with pytest.raises(ValueError, match='anchor'):
        accepted()


def test_classifier_and_independent_aligned_confusion(monkeypatch, tmp_path):
    figures = {}
    monkeypatch.setattr(plots,'save',lambda fig,root,name: figures.update({name:fig}))
    import anndata as ad
    data = ad.AnnData(obs=pd.DataFrame({'x_predicted_cell_type':['A','B','A'],
        'x_filtered_cell_type':['A','A','A']}), obsm={'x_class_probabilities':np.array([[.9,.1],[.4,.6],[.75,.25]])})
    data.write_h5ad(tmp_path/'input.h5ad')
    plots.probability(tmp_path/'input.h5ad',None,tmp_path)
    figures['composition.png'] = plots.composition(pd.DataFrame({'Original':[2,1],'Rare-filtered':[3,0]}, index=['A','B']),
                      'Predicted cell types')
    original, filtered = figures['composition.png'].axes[0].containers
    np.testing.assert_array_equal([p.get_width() for p in original],[1,2])
    np.testing.assert_array_equal([p.get_width() for p in filtered],[0,3])
    np.testing.assert_allclose([p.get_width() for p in figures['composition.png'].axes[1].containers[0]],[1/3,2/3])
    histogram = figures['probability.png'].axes[0].patches
    np.testing.assert_array_equal([p.get_height() for p in histogram],np.histogram([.9,.6,.75],np.linspace(0,1,41))[0])
    assert 'classification-umap.png' not in figures
    figures['confusion.png'] = plots.confusion(np.array([[1,0],[1,1]]), ['A','B'], ['A','B'])
    np.testing.assert_array_equal(figures['confusion.png'].axes[0].images[0].get_array(),[[1,0],[1,1]])


def test_imputation_counts_delivered_order_zeros_and_signed_values(monkeypatch,tmp_path):
    figures = {}
    monkeypatch.setattr(plots,'save',lambda fig,root,name: figures.update({name:fig}))
    data = SimpleNamespace(X=csr_matrix([[99,0,2],[98,4,0]]))
    output = np.array([[-2,1],[0,-1]])
    plots.imputation(data.X[:, [2,1]], output, tmp_path)
    measured, decoded = [p.get_data() for p in figures['signal-distributions.png'].axes[0].patches]
    np.testing.assert_equal(measured.edges,decoded.edges)
    np.testing.assert_equal(measured.values,np.histogram([2,0,0,4],measured.edges)[0])
    np.testing.assert_equal(decoded.values,np.histogram(output,measured.edges)[0])
    arrays = {'cell_corr':np.array([-.75,np.nan]),'feature_corr':np.array([.2,.8])}
    from agent.tools.analysis.prediction_evaluation import CORRELATION_TITLES
    arrays['cell_type_corr']=np.array([1.])
    figures.update({key.replace('_','-')+'.png': plots.correlation(x, CORRELATION_TITLES[key]) for key, x in arrays.items()})
    for key, values in arrays.items():
        stem = key.replace('_', '-')
        ax, = figures[stem+'.png'].axes
        valid = np.isfinite(values).sum()
        assert ax.get_title() == f'{CORRELATION_TITLES[key]}\n{valid} valid · {len(values)-valid} undefined'
        assert ax.get_ylim() == (-1.02, 1.02)
    assert figures['cell-corr.png'].axes[0].collections[0].get_offsets()[0,1] == -.75


def test_osp_truth_controls_independent_figures(monkeypatch,tmp_path):
    figures = {}
    monkeypatch.setattr(osp_figure,'save',lambda fig,root,name: figures.update({name:fig}))
    predicted, resting = np.array([-.5,.1]), np.array([.2,.1])
    figures['osp-signal.png'] = osp_figure.prediction_figure(predicted, False)
    figures['osp-change.png'] = osp_figure.prediction_figure(predicted-resting, True)
    assert set(figures) == {'osp-change.png', 'osp-signal.png'}
    change = figures['osp-change.png'].axes[0]
    zero, = change.lines
    np.testing.assert_array_equal(zero.get_xdata(), [0, 0])
    np.testing.assert_array_equal([bar.get_height() for bar in change.patches],
                                  np.histogram(predicted - resting, bins=80)[0])
    assert not figures['osp-signal.png'].axes[0].lines
    features = pd.DataFrame(dict(feature_index=[1],top1000=[True],observed_change=[.4],predicted_change=[0.]))
    scores = dict(r2_all=None, r2_top1000=.1, change_r2_all=.2, change_r2_top1000=None,
                  direction_accuracy={'1': dict(up=0., down=None, combined=0.)})
    means = pd.DataFrame(dict(predicted_mean=predicted, resting_mean=resting, observed_mean=[.7, .5]))
    osp_figure.draw_evaluation(tmp_path, scores, means, features)
    assert len(figures['osp-change-fitting.png'].axes) == 2
    assert len(figures['osp-direction.png'].axes[0].lines) == 2
    assert len(figures)==5 and len(figures['osp-fitting.png'].axes)==2


def test_training_attempt_and_terminal_state(tmp_path,monkeypatch):
    run = SimpleNamespace(run_id='training',lifecycle_status=SimpleNamespace(value='RUNNING'))
    step = SimpleNamespace(step_id='train',attempt_count=1,tool_name='train_osp_model',
        resolved_arguments={'output_dir':str(tmp_path/'stage')},status=SimpleNamespace(value='RUNNING'),
        started_at=datetime.now(timezone.utc).isoformat())
    owner = SimpleNamespace()
    value = progress.identity(run.run_id,step.step_id,1,tmp_path/'stage')
    monkeypatch.setattr(progress.time,'monotonic',lambda: 20.)
    with progress.scope(value):
        progress.phase('preparing_data')
        assert 'total' not in progress.view(run,step)
        progress.observe_trainer(owner)
    run.steps = [step]
    owner._iteration_observer(1,4,0)
    token = progress.view(run, step)['finish_token']
    owner._iteration_observer(2,4,1)
    assert progress.view(run,step)['completed']==1
    owner._validation_observer()
    assert not progress.request_finish(run, token)
    owner._iteration_observer(3,4,2)
    assert progress.view(run, step)['finish_token'] == token
    owner._iteration_observer(4,4,3)
    assert not progress.request_finish(run, token)
    owner._checkpoint_observer()
    assert progress.view(run,step)==dict(phase='saving_checkpoint',completed=4,total=4,updates=3,skipped=1,elapsed_seconds=0)
    step.attempt_count=2
    assert progress.view(run,step) is None
    second = SimpleNamespace()
    with progress.scope(dict(value, attempt=2)):
        progress.observe_trainer(second)
    second._iteration_observer(0,4,0)
    assert not progress.request_finish(run, token)
    assert progress.request_finish(run, progress.view(run, step)['finish_token'])
    assert second._finish_requested(1)
    second._iteration_observer(1,4,0)
    final = progress.view(run, step)
    assert final['phase'] == 'iterations_complete' and 'finish_token' not in final
    assert final['completed'] == final['skipped'] == 1 and final['updates'] == 0
    step.attempt_count=1
    step.step_id='other'
    assert progress.view(run,step) is None
    step.step_id='train'
    for status in ('SUCCEEDED','FAILED','SKIPPED'):
        step.status.value=status
        assert progress.view(run,step) is None
    step.status.value='RUNNING'
    run.lifecycle_status.value='CANCELLED'
    assert progress.view(run,step) is None


def test_classification_reuses_only_matching_cell_axis_and_origin(tmp_path):
    import anndata as ad
    import hashlib
    import json
    from agent.report.annotation_visualization import classifier_projections

    def artifact(kind, sid, path):
        return dict(producing_step_id=sid, tool_name='predict_cell_types' if sid=='sca' else 'run_scanpy',
                    result_field='analysis_path', artifact_kind=kind, artifact_path=str(path),
                    integrity=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

    obs = pd.DataFrame({'x_predicted_cell_type':['A','B','B']},index=['one','two','three'])
    source = tmp_path/'annotation.h5ad'
    ad.AnnData(obs=obs).write_h5ad(source)
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps(dict(output_files=["composition.png"],provenance=dict(source_sha256='original',method='x'))))
    coordinate = tmp_path/'umap.h5ad'
    xy = np.array([[0.,1.],[.5,.4],[1.,0.]])
    ad.AnnData(obs=obs,obsm={'X_umap':xy}).write_h5ad(coordinate)
    artifacts = [artifact('supervised_cell_annotation','sca',source),
                 artifact('supervised_cell_annotation_manifest','sca',manifest),
                 artifact('native_matrix_h5ad','map',coordinate)]
    cap = dict(coordinates='X_umap',cell_source_sha256='original')
    snapshot = SimpleNamespace(payload={'artifacts':artifacts},
                               cell_results={'sca':dict(cell_source_sha256='sca-output'),'map':cap})
    projection, = classifier_projections(snapshot,'sca')
    assert projection.source_step_ids == ('sca','map')
    assert projection.data.value['labels'] == ['A','B','B']
    np.testing.assert_array_equal(projection.data.value['coordinates'],xy)
    cap['cell_source_sha256']='unrelated'
    assert classifier_projections(snapshot,'sca') == []
    cap['cell_source_sha256']='original'
    ad.AnnData(obs=obs.iloc[::-1],obsm={'X_umap':xy}).write_h5ad(coordinate)
    artifacts[-1]=artifact('native_matrix_h5ad','map',coordinate)
    assert classifier_projections(snapshot,'sca') == []


@pytest.mark.parametrize('tool,phase', [('extract_cell_embeddings', 'embedding_inference'),
                                        ('predict_cell_types', 'classification_inference')])
def test_inference_counts_only_finished_batches_and_final_partial_batch(tmp_path, monkeypatch, tool, phase):
    from torch.utils.data import DataLoader
    from agent.tools._cancellation import ToolWorkCancelled, cancellation_scope

    run = SimpleNamespace(run_id='embedding', lifecycle_status=SimpleNamespace(value='RUNNING'))
    step = SimpleNamespace(step_id='infer', attempt_count=1, tool_name=tool,
        resolved_arguments={'output_dir': str(tmp_path/'stage')}, status=SimpleNamespace(value='RUNNING'),
        started_at=datetime.now(timezone.utc).isoformat())
    value = progress.identity(run.run_id, step.step_id, 1, tmp_path/'stage')
    loader = DataLoader(range(7), batch_size=3, shuffle=False)
    clock = [20.]
    monkeypatch.setattr(progress.time, 'monotonic', lambda: clock[0])
    assert progress.observe_inference(loader) is loader

    with progress.scope(value):
        observed = progress.observe_inference(loader, phase=phase)
        assert len(observed) == 3
        batches = iter(observed)
        assert next(batches).tolist() == [0, 1, 2]
        assert progress.view(run, step)['phase'] == phase
        assert progress.view(run, step)['completed'] == 0
        clock[0] += 1
        assert next(batches).tolist() == [3, 4, 5]
        assert progress.view(run, step)['completed'] == 3
        assert next(batches).tolist() == [6]
        assert progress.view(run, step)['completed'] == 3  # Throttled.
        clock[0] += 1
        with pytest.raises(StopIteration):
            next(batches)
        progress.phase('saving_result')
        saved = progress.step_fields(run, step)['inference_progress']
        assert (saved['phase'], saved['completed'], saved['total'], saved['cells_per_second']) == (
            'saving_result', 7, 7, 3.5)

        batches = iter(progress.observe_inference(loader))
        assert next(batches).tolist() == [0, 1, 2]
        batches.close()  # The native consumer failed before finishing this batch.
        assert progress.view(run, step)['completed'] == 0

        batches = iter(progress.observe_inference(loader))
        next(batches)
        with cancellation_scope(lambda: True), pytest.raises(ToolWorkCancelled):
            next(batches)
        assert progress.view(run, step)['completed'] == 3

    run.lifecycle_status.value = 'CANCELLED'
    assert progress.step_fields(run, step) == {}
