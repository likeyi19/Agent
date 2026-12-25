import json
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, f1_score)

from agent.orchestration.scientific_inputs import ScientificInputRequired
from agent.tools._file_identity import file_sha256
from agent.tools.analysis import annotation_evaluation as classification
from agent.tools.analysis import prediction_evaluation as owner
from agent.tools.analysis.identity_decision import Ontology


def h5ad(path, columns, ids, *, uns=None, umap=None):
    data = ad.AnnData(obs=pd.DataFrame(columns, index=ids), uns=uns or {})
    if umap is not None:
        data.obsm['X_umap'] = np.asarray(umap)
    data.write_h5ad(path)
    return str(path)


def context():
    return SimpleNamespace(existing=lambda path: SimpleNamespace(path=path, sha256=file_sha256(path)))


@pytest.mark.parametrize('method', ('epiagent', 'epizoo'))
def test_historical_classifier_role_resolves_a100_missing_parameter(tmp_path, method):
    name = method + '_predicted_cell_type'
    path = h5ad(tmp_path / 'annotation.h5ad', {name: ['B cell', 'T cell'], 'cell_type': ['B cell', 'B cell']},
                ['a', 'b'], uns={method + '_classifier': {'classes': ['B cell', 'T cell']}})
    args = dict(input_path=path, reference_label='cell_type', evaluation='classification')
    prepared = owner.prepare_operation(args, context())
    assert prepared['prediction_label'] == name
    assert prepared['reference_path'] == path
    assert prepared['reference_label'] == 'cell_type'


@pytest.mark.parametrize('transferred', [True, False])
def test_selected_fields_are_independent_of_mapping_roles(tmp_path, transferred):
    columns = dict(other_prediction=[1, 2], annotation=[1, 1])
    if transferred:
        columns.update(predicted_label_L2_k5=['B', 'B'], predicted_label_cosine_k5=['B', 'T'])
    metadata = dict(k=5, transfer_status='performed' if transferred else 'unavailable')
    path = h5ad(tmp_path / 'mapped.h5ad', columns, ['a', 'b'], uns={'epiagent_qdm': metadata})
    args = dict(input_path=path, prediction_label='other_prediction', reference_label='annotation',
                evaluation='classification')
    prepared = owner.prepare_operation(args, context())
    result = owner._execute(dict(prepared, output_dir=str(tmp_path / 'result')), None)
    with open(result['metrics_path']) as stream:
        metrics = json.load(stream)
    assert metrics['accuracy'] == .5
    for side in classification.SIDES:
        field = metrics['evaluation_fields'][side]
        assert field['label'] == args[side + '_label']
        assert field['source_role'] is None


@pytest.mark.parametrize('method', ['L2', 'cosine'])
def test_prediction_method_does_not_establish_reference_labels(tmp_path, method):
    path = h5ad(tmp_path / 'mapped.h5ad',
                dict(dataset=['a', 'b'], cell_sentences=['[4]', '[5]'],
                     predicted_label_L2_k5=['B', 'T'], predicted_label_cosine_k5=['B', 'B']),
                ['one', 'two'], uns={'epiagent_qdm': dict(k=5, transfer_status='performed')})
    args = dict(input_path=path, evaluation='classification', prediction_method=method)
    with pytest.raises(ScientificInputRequired) as missing:
        owner.prepare_operation(args, context())
    requirement, = missing.value.requirements
    assert requirement.argument == 'reference_label'
    assert missing.value.bindings['prediction_label'] == f'predicted_label_{method}_k5'
    assert 'reference_label' not in missing.value.bindings
    assert 'dataset' in requirement.choices
    with pytest.raises(ValueError, match='Select the reference label field'):
        classification.resolve_fields(args)
    assert owner.prepare_operation(dict(args, reference_label='dataset'), context())['reference_label'] == 'dataset'


@pytest.mark.parametrize('side', classification.SIDES)
def test_remaining_metadata_does_not_establish_a_label_role(tmp_path, side):
    path = h5ad(tmp_path / 'cells.h5ad', dict(site=['A', 'B'], assignment=['T', 'B']), ['one', 'two'])
    other = 'reference' if side == 'prediction' else 'prediction'
    args = dict(input_path=path, evaluation='classification', **{other + '_label': 'assignment'})
    with pytest.raises(ScientificInputRequired) as missing:
        owner.prepare_operation(args, context())
    requirement, = missing.value.requirements
    assert requirement.argument == side + '_label'
    assert requirement.choices == ('site',)


def test_distinct_accepted_fields_use_scoped_question(tmp_path):
    original, filtered = 'epiagent_predicted_cell_type', 'epiagent_filtered_cell_type'
    path = h5ad(tmp_path / 'annotation.h5ad',
                {original: ['T cell'], filtered: ['B cell'], 'cell_type': ['T cell']},
                ['a'], uns={'epiagent_classifier': {'classes': ['B cell', 'T cell']}})
    args = dict(input_path=path, reference_label='cell_type', evaluation='classification')
    with pytest.raises(ScientificInputRequired) as failure:
        owner.prepare_operation(args, context())
    requirement, = failure.value.requirements
    assert requirement.argument == 'prediction_label'
    assert set(requirement.choices) == {original, filtered}
    assert owner.prepare_operation(dict(args, prediction_label=filtered), context())['prediction_label'] == filtered


def test_retired_figure_selection_is_read_only():
    from agent.orchestration import build_default_tool_registry
    from agent.tools.analysis import observation_statistics

    registry = build_default_tool_registry()
    from agent.orchestration.historical_evaluation import recorded_registry
    from types import SimpleNamespace
    for tool, retired in [(owner.TOOL, 'visualize_states'), ('transfer_cross_species_cell_labels','label_correspondence')]:
        historical = recorded_registry(registry, SimpleNamespace(tool_name=tool, arguments={retired:None}))
        assert retired not in registry.get(tool).optional_arguments
        assert retired in historical.get(tool).optional_arguments and historical.get(tool).durable_hooks is None
    assert not {'classification_figure', 'classification_figures'} & registry.get(owner.TOOL).optional_arguments.keys()
    summary = registry.get(observation_statistics.TOOL).optional_arguments
    assert summary['figure'].choices == ('plot', 'proportion')
    assert 'sankey_stages' not in summary
    manifest = dict(profile=owner.digest([owner.KIND, 3]), result={'evaluation': 'classification'},
                    arguments={'classification_figure': 'sankey'})
    assert set(owner.SANKEY_FILES) <= set(owner.evaluation_files(manifest))
    assert 'composition.png' not in owner.evaluation_files(manifest)
    assert set(owner.SANKEY_FILES) <= set(observation_statistics.files({'arguments': {'figure': 'sankey'}}))


@pytest.mark.parametrize('suffix', ('tsv', 'attachment'))
def test_ordered_label_table_and_all_denominators(tmp_path, monkeypatch, suffix):
    def forbidden(*args):
        raise AssertionError('Original labels must not load the ontology resource')
    monkeypatch.setattr(classification, 'identity_reference', forbidden)
    source = h5ad(tmp_path / 'external.h5ad',
        dict(predicted=pd.Categorical(['T cell', 'Unknown', None, 'opt out', 'T cell', 'B cell'])),
        list('abcdef'), umap=np.arange(12).reshape(6, 2))
    reference = tmp_path / ('reference.' + suffix)
    pd.DataFrame(dict(barcode=list('gfbecad'),
                      truth=['extra', 'B cell', 'Unknown', 'B cell', '', 'T cell', 'Never predicted'])
                 ).to_csv(reference, sep='\t', index=False)
    root = tmp_path / 'result'
    args = dict(input_path=source, reference_path=str(reference), evaluation='classification',
                prediction_label='predicted', reference_cell_id_column='barcode')
    assert owner.prepare_operation(args, context())['reference_label'] == 'truth'
    result = owner._execute(dict(input_path=source, reference_path=str(reference), output_dir=str(root),
        evaluation='classification', prediction_label='predicted', reference_label='truth',
        reference_cell_id_column='barcode', prediction_abstentions=['opt out']), None)
    assert result['n_cells'] == 6
    metrics = json.loads((root / 'metrics.json').read_text())
    assert metrics['annotation_coverage'] == 4 / 6
    assert metrics['reference_population_coverage'] == 6 / 7
    assert metrics['paired_labeled_cells'] == 4
    assert metrics['evaluation_coverage'] == 1
    truth = ['T cell', 'Unknown', 'Missing reference label', 'Never predicted', 'B cell', 'B cell']
    prediction = ['T cell', 'Unknown', 'Missing prediction label', 'Abstained prediction', 'T cell', 'B cell']
    assert metrics['accuracy'] == accuracy_score(truth, prediction)
    assert metrics['macro_f1'] == pytest.approx(f1_score(truth, prediction, average='macro'))
    assert metrics['micro_f1'] == f1_score(truth, prediction, average='micro')
    assert metrics['weighted_f1'] == f1_score(truth, prediction, average='weighted')
    assert metrics['cohen_kappa'] == cohen_kappa_score(truth, prediction)
    with pytest.warns(UserWarning, match='classes not in'):
        assert metrics['balanced_accuracy'] == balanced_accuracy_score(truth, prediction)
    names = metrics['label_set']
    expected = classification_report(truth, prediction, labels=names, output_dict=True, zero_division=0)
    actual = pd.read_csv(root / 'per-class.tsv', sep='\t').set_index('label')
    for name in names:
        assert actual.loc[name].to_dict() == {key: expected[name]['f1-score' if key == 'f1' else key] for key in actual.columns}
    for name, normalization in [('confusion-counts', None), ('confusion-reference-normalized', 'true')]:
        observed = pd.read_csv(root / (name + '.tsv'), sep='\t', index_col=0)
        assert list(observed.columns) == list(observed.index) == names
        np.testing.assert_allclose(observed, confusion_matrix(truth, prediction, labels=names, normalize=normalization))
    evidence = pd.read_csv(root / 'cell-comparison.tsv', sep='\t', keep_default_na=False)
    assert list(evidence.cell_id) == list('abcdef')
    assert evidence.loc[1, 'prediction_label'] == 'Unknown'
    assert evidence.loc[3, 'prediction_status'] == 'abstained'
    assert evidence.loc[2, 'reference_status'] == 'missing'
    assert (root / 'umap-comparison.png').read_bytes().startswith(b'\x89PNG')
    assert metrics['n_correct'] == sum(a == b for a, b in zip(truth, prediction))
    assert all((root / name).read_bytes().startswith(b'\x89PNG') for name in owner.CLASSIFICATION_FIGURES)
    assert (root / 'sankey.svg').read_text().startswith('<svg')
    flow = pd.read_csv(root / 'sankey.tsv', sep='\t').set_index(['from_label', 'to_label']).cells.to_dict()
    from collections import Counter
    assert flow == Counter(zip(truth, prediction))



def test_default_umap_uses_a_compatible_existing_source(tmp_path):
    predictions = h5ad(tmp_path / 'prediction.h5ad', {'assignment': ['B', 'T']},
                       ['a', 'b'], umap=[[0, 1], [0, np.nan]])
    reference = h5ad(tmp_path / 'reference.h5ad', {'truth': ['T', 'B', 'T']},
                     ['b', 'a', 'extra'], umap=[[1, 2], [3, 4], [5, 6]])
    root = tmp_path / 'evaluation'
    owner._execute(dict(input_path=predictions, reference_path=reference, output_dir=str(root),
        evaluation='classification', prediction_label='assignment', reference_label='truth'), None)
    metrics = json.loads((root / 'metrics.json').read_text())
    assert metrics['umap'] == dict(slot='X_umap', source_sha256=file_sha256(reference), n_cells=2)
    assert (root / 'umap-comparison.png').is_file()


def test_hierarchy_uses_exact_is_a_and_scoped_identity_overrides(tmp_path, monkeypatch):
    from agent.tools.analysis import unified_annotation
    terms = {'CL:1': 'T cell', 'CL:2': 'CD4 T cell', 'CL:3': 'B cell'}
    ontology = Ontology(terms, [('CL:2', 'CL:1')])
    hit = lambda key: dict(identity=key, cell_ontology_id=key)
    matches = {'T cell': hit('CL:1'), 'CD4 T cell': hit('CL:2'), 'B cell': hit('CL:3'), 'T lymphocyte': hit('CL:1')}
    db = tmp_path / 'db'
    db.write_bytes(b'test pin')
    monkeypatch.setattr(classification, 'identity_reference',
        lambda mode: (dict(id='test', resource=dict(database=dict(path=str(db), sha256=file_sha256(db)))), ontology, None))
    monkeypatch.setattr(unified_annotation, 'observed_cell_identities',
        lambda entry, names: {k: matches[k] for k in names if k in matches})
    index = list('abcdefg')
    paths = dict(
        input_path=h5ad(tmp_path / 'icta.h5ad',
            dict(cell_type_final=['T lymphocyte', 'T cell', 'CD4 T cell', 'local B', 'unverified', 'Unknown', 'B cell'],
                 annotation_status=['assigned'] * 5 + ['unresolved', 'assigned'],
                 agcell_id=[None, 'AGCELL1', None, None, None, None, None],
                 cell_ontology_id=[None, 'CL:1', None, None, None, None, None],
                 cell_ontology_mapping=[None, 'equivalent', None, None, None, None, None]),
            index, uns={'agent_hierarchical_annotation': {'maximum_levels': 1}}),
        reference_path=h5ad(tmp_path / 'truth.h5ad',
                            dict(truth=['T cell', 'CD4 T cell', 'T cell', 'B cell', 'other', 'B cell', 'T cell']),
                            index))
    root = tmp_path / 'hierarchical'
    owner._execute(dict(paths, output_dir=str(root), evaluation='classification', classification_mode='hierarchical',
                        label_mappings={'prediction': {'local B': 'B cell'}},
                        incompatible_pairs={'B cell': 'T cell'}), None)
    metrics = json.loads((root / 'metrics.json').read_text())
    assert metrics['original']['accuracy'] == 0
    assert metrics['standardized']['accuracy'] == 2 / 7
    assert metrics['hierarchical']['exact_agreement'] == 2 / 7
    assert metrics['hierarchical']['exact_or_broader_compatible'] == 3 / 7
    assert metrics['hierarchical']['counts'] == dict(
        equivalent=2, broader_compatible=1, finer_unverified=1, unresolved=1, incompatible=1, prediction_abstained=1)
    records = pd.read_csv(root / 'cell-comparison.tsv', sep='\t', keep_default_na=False)
    assert records.loc[1, 'is_a_path'] == 'CL:2 > CL:1'
    assert records.loc[3, 'prediction_mapping_source'] == 'researcher'
    assert (root / 'sankey.png').is_file()
    assert (root / 'composition.png').is_file()
    assert not (root / 'umap-comparison.png').exists()
    assert records.loc[6, 'relationship_source'] == 'researcher'


def test_mismatched_identifiers_never_fall_back_to_positions():
    with pytest.raises(ValueError, match='lacks 1 of 2'):
        classification.matching_positions(('a', 'b'), ('a', 'c'))


def test_flow_accepts_ordered_json_array_from_exact_text_declaration():
    from agent.tools.analysis.categorical_flow import flow_stages
    args = dict(label_stages='["reference type","reference.assignment","dataset.cluster_level"]')
    assert flow_stages(args) == [('dataset', 'reference type'), ('reference', 'assignment'),
                                 ('dataset', 'cluster_level')]


def test_captured_sankey_aligns_five_sources_in_six_stages(tmp_path, monkeypatch):
    pytest.importorskip('plotly')
    pytest.importorskip('kaleido')
    from agent.application.local_resources import RegisteredInputGroup
    members = []
    for i in range(5):
        order = ['c', 'a', 'b'] if i else ['a', 'b', 'c']
        path = h5ad(tmp_path / f'stage-{i}.h5ad',
                    {'label': [f'{i}-{cell}' for cell in order]}, order)
        members.append(dict(resource_id=f'local-{i + 1:064x}', record_sha256='a' * 64,
                            source_path=path, source_sha256=file_sha256(path), input_type='h5ad',
                            label=f'Stage {i}'))
    group = RegisteredInputGroup(members, {}, attachment_candidates=True)
    selected = context()
    from types import SimpleNamespace
    selected.admitted = dict(scientific_context=SimpleNamespace(
        files={'source.' + m['resource_id']:m for m in group.members}))
    output = tmp_path / 'output'
    stages = ['source.' + members[i]['resource_id'] + ':label' for i in (0, 1, 2, 3, 4, 0)]
    args = owner.prepare_operation(dict(input_path=members[0]['source_path'], output_dir=str(output),
                                       evaluation='label_correspondence', label_stages=stages), selected)
    assert len(args['stage_sources']) == 5
    from agent.tools.analysis import categorical_flow
    read = categorical_flow.selected_observations
    reads = []
    def observe(handle, columns):
        reads.append(handle.filename)
        return read(handle, columns)
    monkeypatch.setattr(categorical_flow, 'selected_observations', observe)
    owner._execute(args, None)
    assert sorted(reads) == sorted(m['source_path'] for m in members)
    manifest = json.loads((output / 'manifest.json').read_text())
    assert len(manifest['sources']) == 5
    figure = json.loads((output / 'sankey.json').read_text())
    assert len(figure['stages']) == 6
    flows = pd.read_csv(output / 'sankey.tsv', sep='\t')
    assert flows.groupby('from_stage')['cells'].sum().tolist() == [3] * 5
    assert all(a[-1] == b[-1] for a, b in zip(flows['from_label'], flows['to_label']))
    assert (output / 'sankey.png').read_bytes().startswith(b'\x89PNG\r\n\x1a\n')


def test_preparation_prefers_published_label_role_with_arbitrary_field_name(tmp_path):
    path = h5ad(tmp_path / 'prediction.h5ad',
                {'assigned': ['T'], 'epizoo_predicted_cell_type': ['B'], 'truth': ['T']}, ['cell'],
                uns={'epizoo_classifier': {'label_fields': {'assigned': 'predicted'}}})
    args = dict(input_path=path, reference_label='truth', evaluation='classification')
    assert owner.prepare_operation(args, context())['prediction_label'] == 'assigned'


@pytest.mark.parametrize('method', ('epiagent', 'epizoo'))
def test_native_classification_observes_partial_batch_and_cancels(tmp_path, monkeypatch, method):
    import torch
    from datetime import datetime, timezone
    from agent.tools._cancellation import ToolWorkCancelled, cancellation_scope
    from agent.tools.models.cell_prediction import annotation_result
    from agent.tools import training_progress as progress

    run = SimpleNamespace(run_id='classification', lifecycle_status=SimpleNamespace(value='RUNNING'))
    step = SimpleNamespace(step_id='predict', attempt_count=1, tool_name='predict_cell_types',
        resolved_arguments={'output_dir': str(tmp_path / 'stage')}, status=SimpleNamespace(value='RUNNING'),
        started_at=datetime.now(timezone.utc).isoformat())
    identity = progress.identity(run.run_id, step.step_id, 1, tmp_path/'stage')
    source = ad.AnnData(obs=pd.DataFrame(index=[f'cell-{i}' for i in range(5)]))
    provenance = dict(method=method, species='human', device='cpu', batch_size=2, max_length=8)
    cells = [[4, 5]] * source.n_obs

    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.batches = []

        def forward(self, input_ids, **options):
            state = progress.step_fields(run, step)['inference_progress']
            self.batches.append((len(input_ids), state['completed']))
            logits = torch.zeros(len(input_ids), 2)
            return logits if method == 'epiagent' else dict(logits=logits)

    # Make each accepted native batch visible independently of machine speed.
    monkeypatch.setattr(progress, '_due', lambda *_: True)
    native = Classifier()
    with progress.scope(identity):
        result = annotation_result(source.copy(), native, cells, ['B', 'T'], provenance,
                                   embeddings=False, rare_threshold=None)
        assert result.n_obs == 5
        assert native.batches == [(2, 0), (2, 2), (1, 4)]
        saved = progress.step_fields(run, step)['inference_progress']
        assert (saved['phase'], saved['completed'], saved['total']) == ('saving_result', 5, 5)
        cancelled = Classifier()
        with cancellation_scope(lambda: bool(cancelled.batches)), pytest.raises(ToolWorkCancelled):
            annotation_result(source.copy(), cancelled, cells, ['B', 'T'], provenance,
                              embeddings=False, rare_threshold=None)
        assert cancelled.batches == [(2, 0)]
        assert progress.view(run, step)['completed'] == 2
    run.lifecycle_status.value = 'CANCELLED'
    assert progress.step_fields(run, step) == {}


def test_same_h5ad_evaluation_uses_positions_and_existing_layout(tmp_path):
    path = h5ad(tmp_path/'shared.h5ad', dict(predicted=['A','B','B'], truth=['A','A','B']),
                ['duplicate','duplicate','c'], umap=[[0,1],[1,2],[2,3]])
    root = tmp_path/'display'
    owner._execute(dict(evaluation='classification', input_path=path, prediction_label='predicted',
                        reference_label='truth', output_dir=str(root)), None)
    metrics = json.loads((root/'metrics.json').read_text())
    assert metrics['denominators']['population'] == 'all selected prediction cells'
    assert metrics['accuracy'] == 2/3 and metrics['umap']['n_cells'] == 3
    flows = pd.read_csv(root/'sankey.tsv', sep='\t')
    assert list(zip(flows.from_label, flows.to_label, flows.cells)) == [('A','A',1), ('A','B',1), ('B','B',1)]


def test_label_graph_only_and_numerical_controls(tmp_path, monkeypatch):
    import scanpy as sc
    data = ad.AnnData(obs=pd.DataFrame(dict(truth=['a','b']*8, predicted=['a','a','b','b']*4),
        index=[str(i) for i in range(16)]), obsm={'fixed':np.random.default_rng(0).normal(size=(16,4))})
    sc.pp.neighbors(data, use_rep='fixed', n_neighbors=5, key_added='used')
    from agent.tools.analysis.native_clustering import layout_graphs
    import h5py
    del data.obsm['fixed']
    path = tmp_path/'labels.h5ad'
    data.write_h5ad(path)
    with h5py.File(path) as handle:
        assert layout_graphs(handle, None, 'fixed') == ['used']
        assert not layout_graphs(handle, None, 'other')
    monkeypatch.setattr(sc.pp,'neighbors',lambda *a,**kw:pytest.fail('unexpected neighbors'))
    tables = []
    for name, settings in [('all', {}), ('static', dict(plot_umap=False)), ('plain', dict(plot=False))]:
        root = tmp_path/name
        owner._execute(dict(input_path=str(path), output_dir=str(root), evaluation='classification',
                            prediction_label='predicted', reference_label='truth', **settings), None)
        assert (root/'layout.h5ad').exists() == (root/'umap-comparison.png').exists() == (name == 'all')
        assert (root/'sankey.png').exists() == (name != 'plain')
        assert bool(list(root.glob('*.png'))) == (name != 'plain')
        tables.append({p.name:p.read_bytes() for p in root.glob('*.tsv')})
    assert tables[0] == tables[1] == tables[2]


def test_layout_selection_uses_scientific_slots_and_honors_ambiguity(tmp_path, monkeypatch):
    from agent.tools.analysis import native_clustering as native
    path = str(tmp_path/'layouts.h5ad')
    ids = pd.Index(list('abcd'))
    data = ad.AnnData(obs=pd.DataFrame(index=ids), obsm={'X_pca': np.ones((4, 4)), 'X_epiagent': np.eye(4)})
    data.write_h5ad(path)
    calls = []
    def fit(view, key, seed):
        calls.append((key, seed))
        return view.obsm[key][:, :2]
    monkeypatch.setattr(native, 'umap_layout', fit)
    args = dict(input_path=path)
    assert native.label_layout([path], ids, args) is None
    native.label_layout([path], ids, dict(args, use_rep='X_epiagent', umap_seed=3))
    data.obsm['X_umap_3d'] = np.ones((4, 3))
    data.obsm['X_umap_selected'] = np.arange(8).reshape(4, 2)
    data.write_h5ad(path)
    xy, _, _ = native.label_layout([path], ids, args)
    np.testing.assert_array_equal(xy, data.obsm['X_umap_selected'])
    data.obsm['X_umap'] = xy + 1
    data.write_h5ad(path)
    assert native.label_layout([path], ids, args) is None
    assert calls == [('X_epiagent', 3)]


def test_renderer_failure_keeps_selected_tables_and_layout(tmp_path, monkeypatch):
    from agent.tools.models import scientific_figures
    from agent.tools._file_identity import file_sha256

    source = h5ad(tmp_path/'cells.h5ad', dict(truth=['A','B'], predicted=['A','A']),
                  ['one','two'], umap=[[2, 1], [3, 4]])
    def unavailable(*args, **kwargs):
        raise RuntimeError('renderer unavailable')
    monkeypatch.setattr(scientific_figures, 'save', unavailable)
    root = tmp_path/'scores'
    result = owner._execute(dict(input_path=source, output_dir=str(root), evaluation='classification',
                                 prediction_label='predicted', reference_label='truth'), None)
    manifest, _ = owner.publication.load(result['manifest_path'], result['manifest_sha256'])
    pins = {Path(p['path']).name:p['sha256'] for p in manifest['files']}
    for name in ('metrics.json', 'confusion-counts.tsv', 'per-class.tsv', 'layout.h5ad'):
        assert pins[name] == file_sha256(root/name)
    assert not (root/'confusion.png').exists() and not (root/'umap-comparison.png').exists()
