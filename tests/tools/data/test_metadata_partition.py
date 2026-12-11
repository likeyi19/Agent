import anndata as ad
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from scipy import sparse
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from agent.tools.analysis.cell_partition import partition, split_cells
from agent.tools.analysis.observation_statistics import summarize_cell_observations
from agent.tools.data.scatac import inspect_scATAC


@pytest.fixture
def observations():
    return pd.DataFrame({
        'label': pd.Categorical(np.tile(['red', 'blue', 'green'], 12)),
        'donor': pd.Categorical(np.repeat(['d1', 'd2', 'd3', 'd4', 'd5', 'd6'], 6)),
        'quality': np.arange(36, dtype=float),
    }, index=[f'cell-{i}' for i in range(36)])


@pytest.mark.parametrize('method', ['random', 'stratified'])
def test_successive_native_cell_partitions(observations, method):
    options = dict(method=method, proportions='1/2和1/3和1/6')
    labels = None
    if method == 'stratified':
        options['field'] = 'label'
        labels = pd.factorize(observations.label, sort=False)[0]
    indices, summary = partition(observations, **options)
    assert [row['n_cells'] for row in summary] == [18, 12, 6]
    assert partition(observations, **options)[0] == indices
    remaining = np.arange(len(observations))
    rng = np.random.RandomState(42)
    for size, assigned in zip([18, 12], indices):
        selected, remaining = train_test_split(remaining, train_size=size, random_state=rng,
            stratify=None if labels is None else labels[remaining])
        assert assigned == sorted(selected)
    assert indices[-1] == sorted(remaining)


def test_exact_group_and_remainder_units(observations):
    indices, summary = partition(observations, method='groupwise', field='donor', counts=[2, 1, 'remainder'])
    assert [(row['allocation_units'], row['n_cells']) for row in summary] == [(2, 12), (1, 6), (3, 18)]
    labels = observations.donor
    assert sum(len(set(labels.iloc[rows])) for rows in indices) == labels.nunique()
    selected, _ = next(GroupShuffleSplit(n_splits=1, train_size=2, random_state=42).split(
        np.arange(len(labels)), groups=pd.factorize(labels, sort=False)[0]))
    assert indices[0] == sorted(selected)

    groups = [['d1', 'd3', 'd6'], ['d2'], ['d4', 'd5']]
    indices, _ = partition(observations, method='groupwise', field='donor', groups=groups)
    for group, positions in zip(groups, indices):
        assert positions == np.flatnonzero(labels.isin(group)).tolist()
    with pytest.raises(ValueError, match='every observed group'):
        partition(observations, method='groupwise', field='donor', groups=[['d1'], ['d2']])
    with pytest.raises(ValueError, match='cannot allocate'):
        partition(observations, method='stratified', field='label', counts=[35, 1])


@pytest.fixture
def dataset(tmp_path, observations):
    source = ad.AnnData(sparse.csr_matrix(np.arange(36 * 4).reshape(36, 4)), obs=observations,
        var=pd.DataFrame({'family': ['p', 'q', 'p', 'q']}, index=['x', 'y', 'z', 'w']))
    source.obsm['coordinates'] = np.arange(72).reshape(36, 2)
    source.obsp['edges'] = sparse.eye(36, format='csr')
    source.varm['loadings'] = np.arange(8).reshape(4, 2)
    source.layers['counts'] = source.X.copy()
    source.raw = source.copy()
    path = tmp_path / 'dataset.h5ad'
    source.write_h5ad(path)
    return source, path


def test_partition_publishes_exact_h5ad_slices_and_assignments(dataset, tmp_path, monkeypatch):
    from agent.tools import _native_process
    from agent.tools._file_identity import file_sha256

    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    source, path = dataset
    result = split_cells(path, tmp_path / 'split', method='groupwise', field='donor',
                         groups={'left': ['d1', 'd6'], 'right': ['d2', 'd3', 'd4', 'd5']})
    assert result['source_identity']['sha256'] == file_sha256(path)
    assert result['output_collection'] == ['left', 'right']
    assert result['parameters']['seed'] is None
    random = split_cells(path, tmp_path / 'stratified', method='stratified', field='label', proportions='2:1')
    assert random['parameters']['seed'] == 42
    membership = pd.read_csv(tmp_path / 'split/assignments.tsv', sep='\t')
    assert membership.cell_id.tolist() == source.obs_names.tolist()
    assert membership.position.is_unique
    for ordinal in (1, 2):
        actual = ad.read_h5ad(result[f'dataset_{ordinal}_path'])
        indices = membership.loc[membership.subset_ordinal.eq(ordinal), 'position'].to_numpy()
        expected = source[indices].copy()
        assert actual.obs_names.equals(expected.obs_names)
        assert actual.var_names.equals(source.var_names)
        assert_frame_equal(actual.obs, expected.obs)
        assert (actual.X != expected.X).nnz == 0
        assert (actual.layers['counts'] != expected.layers['counts']).nnz == 0
        assert (actual.raw.X != expected.raw.X).nnz == 0
        assert (actual.obsp['edges'] != expected.obsp['edges']).nnz == 0
        np.testing.assert_array_equal(actual.obsm['coordinates'], expected.obsm['coordinates'])
        np.testing.assert_array_equal(actual.varm['loadings'], expected.varm['loadings'])
        assert result[f'dataset_{ordinal}_sha256'] == file_sha256(result[f'dataset_{ordinal}_path'])


def test_compact_and_metadata_axes(dataset, tmp_path, monkeypatch):
    from agent.tools import _native_process

    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    source, path = dataset
    compact = ad.AnnData(obs=source.obs, obsm=source.obsm)
    compact_path = tmp_path / 'compact.h5ad'
    compact.write_h5ad(compact_path)
    inspection = inspect_scATAC(compact_path)
    assert inspection['x_storage_type'] == 'absent'
    assert inspection['n_features'] == 0
    assert inspection['structures']['obsm']['members']['coordinates'] == [36, 2]
    fields = inspection['obs_metadata']['fields']
    assert fields['label']['n_unique'] == 3
    assert fields['quality']['numerical']['mean'] == 17.5

    result = summarize_cell_observations(path, tmp_path / 'var', axis='var', analysis='counts',
                                         fields=['family'], figure='proportion')
    assert result['parameters']['n_entities'] == 4
    assert {row['category']: row['count'] for row in result['statistics']} == {'p': 2, 'q': 2}
    comparison = summarize_cell_observations(path, tmp_path / 'cross', analysis='comparison',
                                              fields=['label'], groupby='donor', figure='plot')
    expected = pd.crosstab(source.obs.donor, source.obs.label)
    actual = pd.DataFrame(comparison['statistics']).pivot(index='group', columns='category', values='count')
    assert np.array_equal(actual.sort_index().sort_index(axis=1), expected.sort_index().sort_index(axis=1))


def test_missing_and_finite_numerical_values(dataset, tmp_path, monkeypatch):
    from agent.tools import _native_process

    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    source, path = dataset
    source.obs.loc[source.obs_names[:2], 'quality'] = np.nan, np.inf
    source.write_h5ad(path)
    result = summarize_cell_observations(path, tmp_path / 'numerical', analysis='numerical',
                                         fields='quality', metrics=['mean', 'std'])
    row, = result['statistics']
    finite = source.obs.quality[np.isfinite(source.obs.quality)]
    assert row['n_missing'] == 1
    assert row['n_valid'] == len(finite)
    assert row['mean'] == pytest.approx(finite.mean())
    assert row['std'] == pytest.approx(finite.std())
