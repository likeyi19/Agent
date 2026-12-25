from types import SimpleNamespace

import anndata as ad
import pandas as pd
import pytest

from agent.application.source_observations import ExistingObject
from agent.orchestration.dna_variant_registry import tool_spec
from agent.orchestration.scientific_inputs import ScientificInputRequired
from agent.tools._file_identity import file_sha256
from agent.tools.analysis import dna_variants


def test_group_question_returns_exact_labeled_values(tmp_path):
    path = tmp_path/'observations.h5ad'
    ad.AnnData(obs=pd.DataFrame({'cluster': pd.Categorical(['two', 'one', 'one'])},
                                index=['a', 'b', 'c'])).write_h5ad(path)
    source = ExistingObject(str(path), file_sha256(path))
    tool = tool_spec()
    args = dict(population_scope='groups', group_column='cluster')
    with pytest.raises(ScientificInputRequired) as error:
        dna_variants._prepare_population(args, SimpleNamespace(tool=tool), source)
    requirement, = error.value.requirements
    assert requirement.argument == 'groups'
    assert requirement.applicability['multiple_selection'] == (
        {'value': 'one', 'label': 'one'}, {'value': 'two', 'label': 'two'})
    selected = dict(args, groups=['two', 'one'])
    assert dna_variants._prepare_population(selected, SimpleNamespace(tool=tool), source) == selected
    assert 'groups' not in tool.application_inputs


def test_resource_question_uses_the_owned_exact_offers():
    resources = [{'id': 'first', 'label': 'First indexed genome'},
                 {'id': 'second', 'label': 'Second indexed genome'}]
    catalog = SimpleNamespace(check=lambda entry: entry)
    args = {}
    with pytest.raises(ScientificInputRequired) as error:
        dna_variants._resource(args, catalog, 'genome_resource_id', resources, 'Choose the reference.')
    requirement, = error.value.requirements
    assert requirement.kind == 'resource'
    offer = requirement.offers[1]
    assert offer == {'handle': 'second', 'label': 'Second indexed genome',
                     'parameter_change': {'genome_resource_id': 'second'}}
    selected = dna_variants._resource(offer['parameter_change'], catalog, 'genome_resource_id',
                                      resources, 'Choose the reference.')
    assert selected == resources[1]


def test_directional_ranking_keeps_increases_and_native_magnitudes():
    result = dna_variants._rank_rows([
        dict(population='one', match=1, directional_loa=-2., score=2.),
        dict(population='one', match=2, directional_loa=1., score=1.),
        dict(population='one', match=3, directional_loa=0., score=0.),
        dict(population='two', match=1, directional_loa=2., score=2.),
        dict(population='two', match=2, directional_loa=-3., score=3.),
    ])
    assert [(r['population'], r['match'], r['rank'], r['score']) for r in result] == [
        ('one', 2, 1, 1.), ('one', 3, 2, 0.), ('one', 1, 3, 2.),
        ('two', 1, 1, 2.), ('two', 2, 2, 3.),
    ]
    assert dna_variants._leading_effects(result)[0]['directional_loa'] == 1.


def test_vcf_reference_claims_match_the_specific_qualified_genome(tmp_path):
    from agent.orchestration.scientific_inputs import ScientificDiagnostic

    def genome(identifier, assembly, pin):
        return dict(id=identifier, label=identifier, kind='genome', resource={
            'assembly': assembly, 'species': {'scientific_name': 'Homo sapiens', 'taxonomy_id': 9606},
            'genome': {key: {'sha256': pin+key} for key in ('fasta', 'fai')},
        })

    first = genome('first hg38', 'hg38', 'first')
    second = genome('second hg38', 'hg38', 'second')
    named_alias = genome('second GRCh38', 'GRCh38', 'second')
    entries = [first, second, named_alias]
    catalog = SimpleNamespace(check=lambda entry: entry)
    args = dict(species='human', assembly='hg38')
    vcf = tmp_path/'upload'
    header = '##fileformat=VCFv4.2\n{metadata}#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
    vcf.write_text(header.format(metadata='##reference=file:///not-needed/GRCh38.fa\n'))
    observed = dna_variants._variant_assembly_observations(vcf, entries)
    dna_variants._reconcile_assembly(args, entries, None, observed)
    assert dna_variants._genome(args, catalog, entries, None, observed) == second
    with pytest.raises(ScientificDiagnostic):
        dna_variants._genome(dict(args, genome_resource_id=first['id']), catalog, entries, None, observed)
    vcf.write_text(header.format(metadata='##reference=file:///not-needed/genome.fa\n'))
    assert dna_variants._variant_assembly_observations(vcf, entries) == []
    assert dna_variants._genome(dict(args, genome_resource_id=first['id']), catalog, entries, None) == first
    vcf.write_text(header.format(metadata='##assembly=mm10\n'))
    with pytest.raises(ScientificDiagnostic, match='conflicts'):
        dna_variants._reconcile_assembly(args, entries, None, dna_variants._variant_assembly_observations(vcf, entries))


def test_variant_model_uses_qualified_assembly_equivalence():
    from agent.orchestration.scientific_inputs import ScientificDiagnostic

    def genome(label, index):
        return dict(kind='genome', resource=dict(assembly=label, species=dict(taxonomy_id=9606),
            genome=dict(fasta=dict(sha256='same'), fai=dict(sha256=index))))
    resource = dict(method='epizoo', species='human', assembly='hg38', files={})
    entry = dict(kind='representation_model', id='m', resource=resource)
    args = dict(assembly='GRCh38', model_resource_id=entry['id'], weights_path='weights', seam_weights_path='seam', seam_weights_sha256='pin')
    training = dict(species='human', assembly='GRCh38')
    def resolve(index):
        entries = [entry, genome('hg38', 'index'), genome('GRCh38', index)]
        return dna_variants._model_options(args.copy(), None, entries, training, False)[0]
    assert resolve('index') == resource
    with pytest.raises(ScientificDiagnostic):
        resolve('different')


def test_variant_figures_use_existing_ordered_effects(tmp_path, monkeypatch):
    import numpy as np
    from agent.tools.analysis import dna_variant_figures as figures
    saved = {}
    monkeypatch.setattr(figures, 'save_figure', lambda fig, path, **kwargs: saved.update({path.stem: fig}))
    matches = [dict(id='variant', ccre='chr1:1-5', ref_sequence='AACGT', alt_sequence='AATGT', offset=2)]
    rows = [dict(rank=1, population='001', match=1, signed_mean_local_log2_fold_change=-.2,
                 directional_loa=.2, chrom='chr1', pos=3)]
    xy = np.array([[3., 2.], [1., 4.]])
    point = np.array([-.35, .1])
    options = dict(figure_match=1, figure_limit=3)
    assert figures.figure_match(options, matches) == 1
    figures.render(tmp_path, options, matches, rows, point, xy)
    assert set(saved) == {'sequence', 'ranking', 'genomic', 'cells'}
    scatter = saved['cells'].axes[0].collections[0]
    np.testing.assert_array_equal(scatter.get_offsets(), xy)
    np.testing.assert_array_equal(scatter.get_array(), point)
    assert '001' in saved['ranking'].axes[1].get_yticklabels()[0].get_text()
    assert saved['ranking'].axes[1].patches[0].get_width() == .2
