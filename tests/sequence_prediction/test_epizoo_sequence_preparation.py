from types import SimpleNamespace

import numpy as np

from agent.schemas.orchestration import freeze_json_mapping
from agent.report.analysis_report import report_fact_fields
from agent.report.evidence import tool_projection
from agent.tools.analysis import epizoo_sequence, epizoo_sequence_inputs, sequence_prediction, sequence_reference


def test_group_options_preserve_types_for_exact_structured_answers():
    values = np.asarray(['Asc', 'Ogc', 'Asc', '', 'L23.b'])
    groups = epizoo_sequence_inputs.groups_from(values, None)
    assert groups == ['Asc', 'Ogc', 'L23.b']
    assert all(type(group) is str for group in groups)
    assert epizoo_sequence_inputs.groups_from(values, 'L23.b,Asc') == ['L23.b', 'Asc']


def test_prepare_genome_ignores_other_installed_resource_kinds(monkeypatch):
    entries = (
        dict(kind='seam', label='SEAM', resource={}),
        dict(kind='genome', label='Mouse mm10', id='installed-mm10',
             resource=dict(assembly='mm10', species=dict(taxonomy_id=10090, scientific_name='Mus musculus'))),
    )
    monkeypatch.setattr(sequence_reference, 'qualified_genome_entries', lambda: entries)
    arguments = dict(assembly='mm10')
    assert epizoo_sequence.prepare_genome(arguments, SimpleNamespace(), 'mouse') == arguments


def test_exact_genome_choice_and_qualified_alternate():
    entries = [dict(kind='genome', id=k, label=k, resource=dict(assembly=k, species={'taxonomy_id': 9606},
        genome=dict(fasta={'sha256': 'a'*64}, fai={'sha256': 'b'*64}))) for k in ('hg38', 'GRCh38')]
    assert sequence_reference.genome_choices(entries, 'hg38') == entries[:1]
    assert sequence_reference.genome_choices(entries, 'hg38', resource='GRCh38') == entries[1:]
    entries[1]['resource']['genome']['fai']['sha256'] = 'c'*64
    assert not sequence_reference.genome_choices(entries, 'hg38', resource='GRCh38')


def test_training_binds_native_species_for_the_selected_representation(monkeypatch):
    entry = dict(kind='representation_model', label='Mouse EpiZoo', id='mouse-model',
                 resource=dict(method='epizoo', species='mouse', assembly='mm10'))
    monkeypatch.setattr(epizoo_sequence.shared, 'library', lambda: SimpleNamespace(entries=lambda: (entry,)))
    genome = dict(kind='genome', id='mouse-genome', resource=dict(
        assembly='mm10', species=dict(taxonomy_id=10090, scientific_name='Mus musculus')))
    monkeypatch.setattr(sequence_reference, 'qualified_genome_entries', lambda: (genome,))
    context = SimpleNamespace(coordinate_arguments=lambda args, _source: args, existing=lambda _source: None)
    arguments = dict(input_path='cells', species='小鼠', assembly='mm10')
    prepared = epizoo_sequence.prepare_training(arguments, context)
    assert prepared == dict(arguments, species='mouse', representation_model_resource_id='mouse-model')


def test_frozen_group_arguments_match_the_published_list(tmp_path):
    supplied = dict(output_dir=str(tmp_path), groups=['Asc', 'Ogc'])
    frozen = freeze_json_mapping(supplied, 'test arguments')
    assert sequence_prediction.arguments(frozen) == sequence_prediction.arguments(supplied)


def test_epizoo_report_uses_its_verified_measurement_fields():
    fields = report_fact_fields('predict_regulatory_sequences', {'model_family': 'EpiZooSeq'})
    assert 'query_assembly' in fields and 'max_tokens' in fields
    assert 'head' not in fields and 'folds' not in fields
    assert 'head' in report_fact_fields('predict_regulatory_sequences', {})
    native = tool_projection('predict_regulatory_sequences', {'contract_version': 'epizoo-sequence-prediction.v1'})
    historical = tool_projection('predict_regulatory_sequences', {'contract_version': sequence_prediction.CONTRACT})
    assert set(fields) <= set(native.fact_fields)
    assert 'folds' in historical.fact_fields and 'folds' not in native.fact_fields


def test_native_genomic_track_has_its_own_verified_scientific_facts():
    tool = 'predict_regulatory_sequences'
    summary = {'model_family': 'EpiZooSeq', 'n_genomic_positions': 1237, 'coverage_radius': 528}
    report = report_fact_fields(tool, summary)
    projection = tool_projection(tool, {'contract_version': 'epizoo-genomic-track.v1'})
    assert {'n_genomic_positions', 'coverage_radius'} <= set(report) <= set(projection.fact_fields)
    assert any(item.result_field == 'track_path' for item in projection.artifacts)
    comparison = tool_projection('evaluate_regulatory_predictions', {'evaluation_level': 'genomic_position'})
    assert 'evaluation_level' in comparison.fact_fields


def test_installed_epizoo_groups_are_exposed_to_research_planning(monkeypatch):
    from agent.application.shared_resources import ScientificResourceLibrary
    from agent.tools.models import epizoo_sequence as model

    monkeypatch.setattr(model, 'bundle_metadata', lambda _path: dict(
        groups=['Asc', 'Ogc'], measurement='pseudobulk_peak_count_cpm', cell_context_species='mouse'))
    catalog = SimpleNamespace(entries=lambda: (
        dict(kind='genome', resource=dict(assembly='mm10')),
        dict(kind='sequence_predictor', label='Reviewed predictor',
             resource=dict(family='EpiZooSeq', bundle=dict(path='model.zip'))),
    ))
    assert ScientificResourceLibrary.sequence_models(catalog) == [
        dict(family='EpiZooSeq', kind='sequence_predictor', label='Reviewed predictor',
             conditions=['Asc', 'Ogc'], measurement={'output': 'pseudobulk_peak_count_cpm'},
             cell_context_species='mouse', genome_assemblies=['mm10']),
    ]


def test_sparse_count_layer_and_embedding_alignment(tmp_path):
    import anndata as ad
    from scipy import sparse
    from agent.tools._file_identity import file_sha256

    data = ad.AnnData(sparse.csr_matrix((3, 3)), layers={'counts': sparse.csr_matrix(
        [[1, 0, 3], [0, 4, 0], [3, 0, 1]])})
    data.obs['group'] = ['A', 'B', 'A']
    data.uns['layer_semantics'] = {'counts': 'peak_counts'}
    data.write_h5ad(tmp_path/'cells.h5ad')
    embedded = ad.AnnData(obs=data.obs.iloc[::-1], obsm={'X_epizoo': np.array([[4, 1], [0, 2], [2, 3]], dtype='f4')},
                          uns={'representation': {'source_sha256': file_sha256(tmp_path/'cells.h5ad')}})
    embedded.write_h5ad(tmp_path/'vectors.h5ad')
    args = dict(input_path=str(tmp_path/'cells.h5ad'), embedding_path=str(tmp_path/'vectors.h5ad'),
                group_key='group', groups=['B', 'A'], count_slot='layers.counts')
    var, targets, groups, embeddings, _, evidence, sources = epizoo_sequence_inputs.training_data(args, tmp_path)
    assert groups == ['B', 'A'] and var.index.equals(data.var_names)
    np.testing.assert_array_equal(targets, [[0, 500000], [1000000, 0], [0, 500000]])
    np.testing.assert_array_equal(embeddings, [[0, 2], [3, 2]])
    assert evidence['denominator']['group_totals'] == {'B': 4, 'A': 8}
    assert len(sources) == 2


def test_backed_csc_counts_select_noncontiguous_cells_across_blocks(tmp_path, monkeypatch):
    import anndata as ad
    import h5py
    import pytest
    from scipy import sparse

    rows = np.arange(3300)
    counts = sparse.csc_matrix((rows % 5 + 1, (rows, rows % 1103)), shape=(len(rows), 1103))
    data = ad.AnnData(shape=counts.shape, layers={'counts': counts})
    data.obs['label'] = np.resize(['A', 'skip', 'B'], len(rows))
    path = tmp_path/'counts.h5ad'
    data.write_h5ad(path)
    with h5py.File(path) as source:
        backed = type(ad.io.sparse_dataset(source['layers/counts']))
    monkeypatch.setattr(backed, 'to_memory', lambda self: pytest.fail('materialized full CSC layer'))

    args = dict(input_path=str(path), group_key='label', count_slot='layers.counts')
    previous = dict(groups=['B', 'A'], measurement='pseudobulk_peak_count_cpm')
    var, targets, groups, _, _, evidence, _ = epizoo_sequence_inputs.training_data(args, tmp_path, previous)
    assert groups == ['B', 'A'] and var.index.equals(data.var_names)
    assert evidence['cell_membership'] == data.obs.label[data.obs.label != 'skip'].to_dict()
    raw = np.stack([np.asarray(counts[data.obs.label.values == group].sum(axis=0)).ravel() for group in groups])
    totals = raw.sum(axis=1)
    assert evidence['denominator']['group_totals'] == dict(zip(groups, totals))
    np.testing.assert_array_equal(targets, raw.T * (1e6 / totals))
