"""Trajectory and general observation delivery against installed scientific owners."""

import json
import os
from pathlib import Path
import subprocess

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from agent.tools.analysis import observation_statistics
from agent.tools.analysis.native_matrix import SCANPY

from test_execution_consolidation import _scanpy_runtime


def test_scanpy_paga_plot_root_and_umap_match_direct_calls(tmp_path, monkeypatch):
    _scanpy_runtime(monkeypatch)
    rng = np.random.default_rng(10)
    embedding = rng.normal(size=(48, 6)).astype('float32')
    group = pd.Categorical(np.repeat(['early', 'middle', 'late'], 16))
    source = tmp_path / 'latent.h5ad'
    ad.AnnData(obs=pd.DataFrame({'state': group}, index=[f'cell-{i}' for i in range(48)]),
               obsm={'latent': embedding}).write_h5ad(source)

    def run(name, path, **args):
        return SCANPY._execute(dict(input_path=str(path), output_dir=str(tmp_path / name), **args))

    graph = run('graph', source, function_name='pp.neighbors', kwargs={'use_rep': 'latent', 'n_neighbors': 8})
    paga = run('paga', graph['matrix_path'], function_name='tl.paga', kwargs={'groups': 'state'})
    plotted = run('layout', paga['matrix_path'], function_name='pl.paga', kwargs={'threshold': .15, 'layout': 'fr'})
    dpt = run('dpt', plotted['matrix_path'], function_name='tl.dpt', root_group_field='state', root_group='early')
    umap = run('umap', dpt['matrix_path'], function_name='tl.umap', kwargs={'init_pos': 'paga', 'maxiter': 30})
    no_pos = run('no-pos', paga['matrix_path'], function_name='tl.umap', kwargs={'init_pos': 'paga', 'maxiter': 30})
    assert (tmp_path / 'layout' / 'paga.png').read_bytes().startswith(b'\x89PNG')
    assert umap['parameters']['paga_layout'] == 'retained'
    assert no_pos['parameters']['paga_layout'] == 'computed_with_scanpy.pl.paga'
    assert dpt['parameters']['diffusion_map'] == 'native_dpt_fallback'
    result = ad.read_h5ad(umap['matrix_path'])
    assert np.array_equal(result.obsm['latent'], embedding)
    assert result.obs_names.tolist() == [f'cell-{i}' for i in range(48)]
    selected = embedding[:16].astype('float64')
    distances = np.linalg.norm(selected - selected.mean(0), axis=1)
    root = int(distances.argmin())
    assert dpt['parameters']['root_selection']['observation_id'] == f'cell-{root}'
    assert dpt['parameters']['root_selection']['distance'] == pytest.approx(distances[root])

    from agent.tools.analysis.native_matrix import subset_input

    reordered, _ = subset_input(result, dict(input_path=umap['matrix_path'],
        cell_subset=dict(positions=[47, root])), dict(sha256=umap['matrix_sha256']))
    assert reordered.obs_names[reordered.uns['iroot']] == f'cell-{root}'
    without_root, _ = subset_input(result, dict(input_path=umap['matrix_path'],
        cell_subset=dict(positions=[47])), dict(sha256=umap['matrix_sha256']))
    assert 'iroot' not in without_root.uns

    direct = tmp_path / 'direct.h5ad'
    subprocess.run([str(SCANPY.python_executable()), '-I', '-c', """
import sys
import anndata as ad
import scanpy as sc
a = ad.read_h5ad(sys.argv[1])
sc.pp.neighbors(a, use_rep='latent', n_neighbors=8)
sc.tl.paga(a, groups='state')
sc.pl.paga(a, threshold=.15, layout='fr', plot=False, show=False)
a.uns['iroot'] = int(sys.argv[3])
sc.tl.dpt(a)
sc.tl.umap(a, init_pos='paga', maxiter=30)
a.write_h5ad(sys.argv[2])
""", str(source), str(direct), str(root)], check=True, env=dict(os.environ, MPLBACKEND='Agg'))
    expected = ad.read_h5ad(direct)
    assert (result.obsp['connectivities'] != expected.obsp['connectivities']).nnz == 0
    assert (result.uns['paga']['connectivities'] != expected.uns['paga']['connectivities']).nnz == 0
    np.testing.assert_allclose(result.uns['paga']['pos'], expected.uns['paga']['pos'])
    np.testing.assert_allclose(result.obs['dpt_pseudotime'], expected.obs['dpt_pseudotime'])
    np.testing.assert_allclose(result.obsm['X_umap'], expected.obsm['X_umap'])

    from agent.tools.analysis import cell_subsetting
    from agent.tools.data.authority_context import ScientificProof, VerificationContext, authority_operation

    subset = cell_subsetting._execute(dict(input_path=umap['matrix_path'],
        output_dir=str(tmp_path / 'subset'),
        filters=[dict(field='state', mode='in', values=['early', 'middle'])]), 'fixture')
    fresh_graph = run('subset-graph', subset['matrix_path'], function_name='pp.neighbors',
                      kwargs={'use_rep': 'latent', 'n_neighbors': 8})
    inherited = ad.read_h5ad(fresh_graph['matrix_path'])
    assert 'X_diffmap' in inherited.obsm and 'paga' in inherited.uns
    authority = VerificationContext()
    for kind, publication, original in [(cell_subsetting.KIND, subset, umap), (SCANPY.KIND, fresh_graph, subset)]:
        authority.proofs[kind] = ScientificProof(kind, kind,
            dict(manifest=dict(arguments=dict(input_path=original['matrix_path']))), publication)
    with authority_operation(authority):
        local_dpt = run('subset-dpt', fresh_graph['matrix_path'], function_name='tl.dpt', root_cell='cell-0')
    assert local_dpt['parameters']['diffusion_map'] == 'native_dpt_fallback'
    actual = ad.read_h5ad(local_dpt['matrix_path'])
    assert list(actual.obs_names) == list(inherited.obs_names)
    assert not np.allclose(actual.obsm['X_diffmap'], inherited.obsm['X_diffmap'])
    assert 'X_diffmap' in ad.read_h5ad(subset['matrix_path']).obsm


def test_grouped_finite_statistics_and_continuous_plot(tmp_path):
    from matplotlib.figure import Figure
    from agent.report.visualization import _cell_plot, _render_umap

    data = pd.DataFrame(dict(group=pd.Categorical(['A', 'A', 'A', 'B', 'B', 'C']),
                             score=[2., 6., float('inf'), -float('inf'), np.nan, -5.]))
    stats = observation_statistics.aggregate(data, 'group', 'score', 'mean')
    assert stats.total_count.tolist() == [3, 2, 1]
    assert stats.valid_count.tolist() == [2, 0, 1]
    np.testing.assert_equal(stats.value.to_numpy(), np.array([4., np.nan, -5.]))

    xy = np.arange(12, dtype='float32').reshape(6, 2)
    ids = tuple(f'cell-{i}' for i in range(6))
    projection = _cell_plot(dict(coordinates=xy, cell_ids=ids, labels=data.score, field='result:score',
        sources=[dict(producing_step_id='coordinates'), dict(producing_step_id='observations')], correspondence={}))
    assert projection.presentation['nonfinite_count'] == 3
    assert projection.presentation['finite_count'] == 3
    np.testing.assert_equal(projection.data.continuous_values, data.score)
    fig = Figure()
    _render_umap(fig, projection.data, legend_columns=1)
    np.testing.assert_equal(fig.axes[0].collections[1].get_offsets(), xy[[0, 1, 5]])
    assert fig.axes[1].get_ylabel() == 'score'
    source = tmp_path / 'numeric.h5ad'
    ad.AnnData(obs=data.rename(index=str)).write_h5ad(source)
    result = observation_statistics._execute(dict(input_path=str(source), output_dir=str(tmp_path / 'stats'),
        groupby='group', value_field='score', statistic='mean', figure='plot'), None)
    assert result['statistics'][1] == dict(group='B', total_count=2, valid_count=0, value=None)
    with (tmp_path / 'stats' / 'metadata.json').open() as handle:
        assert json.load(handle)['summary']['statistics'][0]['value'] == 4.


def test_observed_grouping_preserves_explicit_and_distinguishes_different_fields(tmp_path):
    from agent.application.observation_preparation import grouping_field, numerical_field
    from agent.application.source_observations import ExistingObject
    from agent.tools._file_identity import file_sha256

    path = tmp_path / 'observed.h5ad'
    obs = pd.DataFrame({'stage': pd.Categorical(['A', 'A', 'B']),
                        'stage_copy': pd.Categorical(['A', 'A', 'B']),
                        'score': [1., 2., 4.], 'score_copy': [1., 2., 4.]}, index=['c0', 'c1', 'c2'])
    data = ad.AnnData(obs=obs)
    data.write_h5ad(path)
    source = ExistingObject(str(path), file_sha256(path))
    assert grouping_field(source) == ('stage', ())
    assert numerical_field(source, None) == ('score', ())
    data.obs['batch'] = pd.Categorical(['C', 'D', 'D'])
    data.obs['leiden'] = pd.Categorical(['0', '0', '1'])
    data.obs['reads'] = [2, 4, 5]
    data.uns['paga'] = {'groups': 'leiden'}
    data.write_h5ad(path)
    source = ExistingObject(str(path), file_sha256(path))
    assert grouping_field(source, requested='batch') == ('batch', ())
    assert grouping_field(source, value='C') == ('batch', ())
    assert numerical_field(source, 'reads') == ('reads', ())
    field, choices = grouping_field(source)
    assert field is None
    assert set(choices) == {'stage', 'stage_copy', 'batch', 'leiden'}
    field, choices = numerical_field(source, None)
    assert field is None
    assert set(choices) == {'score', 'score_copy', 'reads'}
    from types import SimpleNamespace
    from agent.orchestration.observation_statistics_registry import prepare_operation
    from agent.orchestration.scientific_inputs import ScientificInputRequired

    context = SimpleNamespace(existing=lambda _: source, interaction=SimpleNamespace(utterance='By clusters, use pseudotime.'),
                              selected={}, registry=None)
    args = dict(input_path=str(path), statistic='mean')
    with pytest.raises(ScientificInputRequired) as question:
        prepare_operation(args, context)
    assert set(question.value.requirements[0].choices) == {'stage', 'stage_copy', 'batch', 'leiden'}
    with pytest.raises(ScientificInputRequired) as question:
        prepare_operation(dict(args, groupby='batch'), context)
    assert set(question.value.requirements[0].choices) == {'score', 'score_copy', 'reads'}
    assert prepare_operation(dict(args, groupby='batch', value_field='reads'), context)['value_field'] == 'reads'
    assert 'groups' not in SCANPY.native_arguments({'function_name': 'tl.paga'})
