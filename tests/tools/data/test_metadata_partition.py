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


@pytest.mark.parametrize(('names', 'expected'), [
    (None, ['Subset 1', 'Subset 2']),
    ('North,South', ['North', 'South']),
    (['North', 'South'], ['North', 'South']),
    ({'name_2': '验证', 'name_1': 'North and South'}, ['North and South', '验证']),
    ({'name_3': '確認', 'name_1': 'Pilot cohort', 'name_2': '第二组'}, ['Pilot cohort', '第二组', '確認']),
])
def test_subset_names_follow_explicit_order_without_splitting_members(observations, names, expected):
    _, summary = partition(observations, proportions=[1] * len(expected), names=names)
    assert [row['name'] for row in summary] == expected


def test_research_admits_grounded_name_members_and_preserves_legacy_history(dataset):
    from agent.application.dialogue_execution import _bind_arguments
    from agent.application.turn_decisions import (ArgumentMember, IntentError, ScopedArgument,
                                                  StructuredArgument)
    from agent.orchestration.partition_registry import prepare_operation
    from agent.orchestration.registry import build_default_tool_registry
    from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificDiagnostic

    registry = build_default_tool_registry()
    utterance = '用训练集和测试集'
    legacy = ScopedArgument('split_cells', 'names', '训练集和测试集', 1, 8)
    structured = StructuredArgument('split_cells', 'names', legacy.literal, 1, 8, (
        ArgumentMember('name_2', 'string', '测试集', 5, 8),
        ArgumentMember('name_1', 'string', '训练集', 1, 4),
    ))
    with pytest.raises(IntentError):
        _bind_arguments(registry, utterance, {}, (legacy,))
    assert _bind_arguments(registry, utterance, {}, (legacy,),
                           recorded_inputs={'names': legacy.literal})['names'] == legacy.literal
    names = _bind_arguments(registry, utterance, {}, (structured,))['names']
    assert names == {'name_1': '训练集', 'name_2': '测试集'}
    tool = registry.get('split_cells')
    context = OperationPreparationContext(tool, 'split', registry, {}, {}, {}, [], None, None, {})
    args = dict(input_path=str(dataset[1]), proportions='2:1', names=names)
    assert prepare_operation(args, context)['names'] == names
    for invalid in ({'name_1': legacy.literal}, {'name_1': 'Pilot', 'name_2': ' pilot '},
                    {'name_1': 'Pilot', 'name_3': 'Validation'}):
        with pytest.raises(ScientificDiagnostic, match='distinct printable name'):
            prepare_operation(dict(args, names=invalid), context)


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


def test_explicit_complement_resolves_after_observed_choices(dataset):
    from agent.orchestration.partition_registry import prepare_operation
    from agent.orchestration.registry import build_default_tool_registry
    from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificDiagnostic
    from agent.tools.analysis.cell_partition import _explicit_groups

    source, path = dataset
    registry = build_default_tool_registry()
    tool = registry.get('split_cells')
    context = OperationPreparationContext(tool, 'split', registry, {}, {}, {}, [], None, None, {})
    args = dict(input_path=str(path), method='groupwise', field='label')
    groups = dict(group_1_1='red', remainder_2='all unassigned colors', group_3_1='green')
    tool.optional_arguments['groups'].validate('groups', groups)
    prepared = prepare_operation(dict(args, groups=groups, selections={'1': ['"blue"']}), context)
    positions, summary = partition(source.obs, method='groupwise', field='label', groups=_explicit_groups(prepared))
    assert [row['name'] for row in summary] == ['Subset 1', 'Subset 2', 'Subset 3']
    for label, rows in zip(['blue', 'red', 'green'], positions):
        assert rows == np.flatnonzero(source.obs.label == label).tolist()
    with pytest.raises(ScientificDiagnostic, match='distinct printable name'):
        prepare_operation(dict(args, groups={'group_1_1': 'red'}, names=['East', 'West']), context)
    for invalid in (dict(groups, remainder_4='rest'), dict(groups, group_2_1='blue'),
                    dict(groups, group_1_2='blue'), {'remainder_1': 'all'}):
        with pytest.raises(ScientificDiagnostic, match='complement'):
            prepare_operation(dict(args, groups=invalid), context)
    with pytest.raises(ValueError, match='exactly once'):
        partition(source.obs, method='groupwise', field='label', groups=[['red'], ['red'], None])


@pytest.mark.parametrize('options', [
    dict(groups={'left': ['d1', 'd6'], 'right': ['d2', 'd3', 'd4', 'd5']}),
    dict(groups={'group_1_1': 'd1', 'group_1_2': 'd6', 'remainder_2': 'all others'},
         names={'name_1': 'left', 'name_2': 'right'}),
])
def test_partition_publishes_exact_h5ad_slices_and_assignments(dataset, tmp_path, monkeypatch, options):
    from agent.tools import _native_process
    from agent.tools._file_identity import file_sha256

    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    source, path = dataset
    result = split_cells(path, tmp_path / 'split', method='groupwise', field='donor', **options)
    assert result['source_identity']['sha256'] == file_sha256(path)
    assert result['output_collection'] == ['left', 'right']
    assert result['parameters']['seed'] is None
    random = split_cells(path, tmp_path / 'stratified', method='stratified', field='label', proportions='2:1')
    assert random['parameters']['seed'] == 42
    membership = pd.read_csv(tmp_path / 'split/assignments.tsv', sep='\t')
    assert membership.cell_id.tolist() == source.obs_names.tolist()
    assert membership.position.is_unique
    assert membership.subset_name.tolist() == np.where(source.obs.donor.isin(['d1', 'd6']), 'left', 'right').tolist()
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
    expected = pd.crosstab(source.obs.donor, source.obs.label)
    for mode in ('counts', 'comparison'):
        result = summarize_cell_observations(path, tmp_path / mode, analysis=mode,
                                             fields='label', groupby='donor', figure='plot')
        actual = pd.DataFrame(result['statistics']).pivot(index='group', columns='category', values='count')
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


def test_one_subset_per_observed_value(dataset):
    from agent.orchestration import build_default_tool_registry
    from agent.orchestration.partition_registry import prepare_operation
    from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificInputRequired

    registry = build_default_tool_registry()
    context = OperationPreparationContext(registry.get('split_cells'), 'split', registry, {}, {}, {}, [], None, None, {})
    args = dict(input_path=str(dataset[1]), method='groupwise')
    with pytest.raises(ScientificInputRequired) as error:
        prepare_operation(args, context)
    assert {'label', 'donor'} <= set(error.value.requirements[0].choices)
    assert prepare_operation(dict(args, field='donor'), context)['field'] == 'donor'
    values = pd.Categorical([42, 3, 42, 7, 3, 42], categories=[3, 42, 8, 7], ordered=True)
    obs = pd.DataFrame({'batch': values}, index=list('aabcde'))
    options = dict(method='groupwise', field='batch')
    indices, rows = partition(obs, **options)
    assert indices == [[0, 2, 5], [1, 4], [3]]
    assert [row['composition'] for row in rows] == [
        [dict(label=label, count=count, proportion=1.)] for label, count in [(42, 3), (3, 2), (7, 1)]]
    with pytest.raises(ValueError, match='3 subsets, but 2'):
        partition(obs, n_subsets=2, **options)
    obs.loc[2, 'batch'] = None
    with pytest.raises(ValueError, match='missing values'):
        partition(obs, **options)
