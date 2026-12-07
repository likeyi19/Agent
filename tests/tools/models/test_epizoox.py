import numpy as np
import pytest
import torch


def test_empty_mapping_keeps_native_initialization_and_owns_its_shared_weights():
    from epizoo.models.transfer import transfer_epizoox_state_dict, transfer_epizoox_state_dict_with_map
    source = {'ccre_emb.weight':torch.randn(9, 8), 'seq_emb.weight':torch.randn(9, 8),
              'rank_emb.weight':torch.randn(12, 8),
              'signal_decoder.decoders.human.weight':torch.randn(5, 8),
              'signal_decoder.decoders.human.bias':torch.randn(5)}
    sequences = torch.randn(3, 8)
    torch.manual_seed(42)
    direct = transfer_epizoox_state_dict(source, sequences)
    torch.manual_seed(42)
    mapped = transfer_epizoox_state_dict_with_map(source, sequences, {}, source_species='human')
    for name, value in direct.items():
        torch.testing.assert_close(mapped[name], value, atol=0, rtol=0)
    torch.testing.assert_close(mapped['seq_emb.weight'][4:], sequences)
    assert mapped['rank_emb.weight'].data_ptr() != source['rank_emb.weight'].data_ptr()


def test_vocabulary_keeps_feature_order_and_checks_declared_assembly(tmp_path):
    import anndata as ad
    from agent.tools.models.epizoox import target_vocabulary
    data = ad.AnnData(np.ones((1, 2)), uns={'assembly':'danRer11'})
    data.var_names = ['chr1:20-30', 'chr1:2-8']
    matrix = tmp_path/'cells.h5ad'
    data.write_h5ad(matrix)
    bed = tmp_path/'features.bed'
    names = target_vocabulary(bed, matrix=matrix, assembly='danRer11')
    assert list(names) == list(data.var_names)
    assert bed.read_text().splitlines() == ['chr1\t20\t30', 'chr1\t2\t8']
    with pytest.raises(ValueError, match='assembly'):
        target_vocabulary(bed, matrix=matrix, assembly='macFas5')


def test_missing_chain_keeps_mapped_strategy_until_researcher_switches(monkeypatch):
    from types import SimpleNamespace
    from agent.orchestration.scientific_inputs import ScientificInputRequired
    from agent.tools.analysis import species_model
    from agent.tools.models.epizoox import OFFICIAL_CHECKPOINT

    species = dict(scientific_name='Danio rerio', taxonomy_id=7955)
    genome = dict(id='genome', kind='genome', resource=dict(species=species, assembly='danRer11',
        genome={'fai': {'sha256': 'a' * 64}}))
    ref = dict(id='epizoo', kind='representation_model', resource=dict(species='human', assembly='hg38',
        method='epizoo', files={'checkpoint': {'sha256': OFFICIAL_CHECKPOINT}}))
    entries = [ref, dict(kind='seam', id='seam')]
    monkeypatch.setattr(species_model, 'library', lambda: SimpleNamespace(entries=lambda: entries))
    context = SimpleNamespace(answers={})
    inputs = dict(strategy='mapped', reference_species='人类', assembly='danRer11', species='Danio rerio')
    with pytest.raises(ScientificInputRequired) as missing:
        species_model.prepare(species_model.INITIALIZE, inputs, context)
    requirement, = missing.value.requirements
    assert requirement.argument == 'genome_resource_id'
    assert requirement.applicability['reference_upload']['species'] == 'Danio rerio'
    entries.append(genome)
    with pytest.raises(ScientificInputRequired) as missing:
        species_model.prepare(species_model.INITIALIZE, dict(inputs, species='NCBITaxon:7955'), context)
    requirement, = missing.value.requirements
    assert requirement.argument == 'chain_resource_id'
    assert missing.value.bindings['strategy'] == 'mapped'
    assert missing.value.bindings['species'] == 'Danio rerio'
    assert missing.value.bindings['reference_species'] == 'human'
    assert requirement.applicability['reference_upload']['destination_assembly'] == 'hg38'
    context.answers[requirement.argument] = requirement.offers[0]
    ready = species_model.prepare(species_model.INITIALIZE, missing.value.bindings, context)
    assert ready['strategy'] == 'de_novo'
    assert ready['genome_resource_id'] == 'genome'
    assert 'reference_species' not in ready and 'chain_resource_id' not in ready


def test_compressed_chain_with_opaque_upload_name_keeps_native_encoding(tmp_path):
    import gzip
    from agent.tools.data.liftover_chain import native_chain_path
    source = tmp_path / 'session.attachment'
    source.write_bytes(gzip.compress(b'chain data'))
    work = tmp_path / 'work'
    work.mkdir()
    from pathlib import Path
    native = Path(native_chain_path(source, work))
    assert native.suffix == '.gz'
    assert native.read_bytes() == source.read_bytes()


def test_in_plan_embedding_inherits_initialization_through_posttraining(monkeypatch):
    from types import SimpleNamespace
    from agent.schemas import StepOutputRef
    from agent.orchestration.scientific_inputs import ScientificDiagnostic
    from agent.tools.analysis import species_model
    context = SimpleNamespace(selected={
        'init': (species_model.INITIALIZE, dict(species='Danio rerio', assembly='danRer11', model_resource_id='official')),
        'train': (species_model.POSTTRAIN, dict(trained_model_path=StepOutputRef('init','manifest_path')))},
        properties=lambda *args: {'measurement.X':'binary_accessibility'})
    args = dict(trained_model_path=StepOutputRef('train','manifest_path'), model_resource_id='official')
    result = species_model.prepare('extract_cell_embeddings', args, context)
    assert (result['species'], result['assembly'], result['method']) == ('Danio rerio','danRer11','epizoo')
    with pytest.raises(ScientificDiagnostic, match='conflicts'):
        species_model.prepare('extract_cell_embeddings', dict(args, model_resource_id='other'), context)
