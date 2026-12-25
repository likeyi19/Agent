import csv
from collections import Counter
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
import gzip
import json
import shutil

import numpy as np
import pytest

from agent.orchestration.registry import build_default_tool_registry
from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificDiagnostic, ScientificInputRequired
from agent.tools.analysis import gwas_catalog, gwas_catalog_build, gwas_enrichment, gwas_inputs, gwas_statistics


def test_explicit_population_pools_preserve_members_and_trait_unions_deduplicate_loci():
    reference = {'id': 'stable-reference'}
    scope = ('9606', 'grch38-primary')
    first = ('chr1', 0, 3, '1', 'first', 'token-a')
    second = ('chr1', 2, 5, '2', 'second', 'token-b')
    populations = [dict(id=key, population_id=key, label=key, scope=scope, background=reference,
                        default_background=True, rows=rows)
                   for key, rows in [('a', [first]), ('b', [first, second])]]
    pool, = gwas_enrichment.assemble_groups(populations, {'combined': ['b', 'a']}, trait_mode=False)
    reverse, = gwas_enrichment.assemble_groups(populations, {'combined': ['a', 'b']}, trait_mode=False)
    assert pool['id'] == reverse['id'] and set(pool['rows']) == {first, second}
    traits = [dict(id='a', label='A', scope=scope, loci={('chr1', 1, 2)}),
              dict(id='b', label='B', scope=scope, loci={('chr1', 1, 2), ('chr1', 4, 5)})]
    union, = gwas_enrichment.assemble_groups(traits, {'combined': ['a', 'b']}, trait_mode=True)
    assert union['loci'] == traits[1]['loci']
    with pytest.raises(ValueError, match='mix coordinate scopes'):
        gwas_enrichment.assemble_groups([traits[0], dict(traits[1], scope=('10090', 'mm10'))],
                                       {'combined': ['a', 'b']}, trait_mode=True)


def test_hypergeometric_matches_explicit_sampling_without_replacement():
    population = [1, 1, 1, 0, 0, 0, 0]
    exact = Counter(map(sum, combinations(population, 3)))
    explicit = np.random.default_rng(7)
    sampled = Counter(sum(explicit.choice(population, 3, replace=False)) for _ in range(12000))
    row, draws = gwas_statistics.estimate(7, 3, 3, 2, 12000, 12, 'comparison')
    for hit, count in exact.items():
        assert abs(Counter(draws)[hit] / 12000 - count / 35) < .02
        assert abs(sampled[hit] / 12000 - count / 35) < .02
    assert row['expected'] == sum(draws) / len(draws)
    assert row['fold_enrichment'] == 2 / row['expected']
    assert row['empirical_p'] == (1 + sum(value >= 2 for value in draws)) / (1 + len(draws))


def test_estimation_boundaries_and_stable_independent_streams():
    zero, draws = gwas_statistics.estimate(5, 0, 2, 0, 50, 0, 'zero')
    assert (zero['empirical_p'], zero['fold_status'], draws) == (1.0, 'undefined', [0] * 50)
    infinite, _ = gwas_statistics.estimate(5, 0, 2, 1, 50, 0, 'infinite')
    assert (infinite['fold_status'], infinite['fold_enrichment'], infinite['empirical_p']) == ('infinite', None, 1/51)
    full, draws = gwas_statistics.estimate(5, 5, 5, 0, 50, 0, 'full')
    assert (full['fold_status'], full['fold_enrichment'], draws) == ('finite', 0, [5] * 50)
    assert gwas_statistics.estimate(5, 2, 5, 2, 50, 0, 'equal')[1] == [2] * 50
    assert gwas_statistics.estimate(5, 1, 0, 0, 50, 0, 'empty')[0]['statistical_status'] == 'empty_target'
    assert gwas_statistics.estimate(0, 0, 1, 0, 50, 0, 'empty')[0]['statistical_status'] == 'empty_background'
    assert gwas_statistics.estimate(5, 2, 6, 2, 50, 0, 'larger')[0]['statistical_status'] == 'target_exceeds_background'
    expected = {key: gwas_statistics.estimate(700, 250, 25, 10, 100, 13, key) for key in ('one', 'two')}
    actual = {key: gwas_statistics.estimate(700, 250, 25, 10, 100, 13, key) for key in ('two', 'one')}
    assert expected == actual
    assert expected['one'][1] != expected['two'][1]
    rows = [dict(test_id=key, empirical_p=value) for key, value in (('a', .01), ('b', .03), ('c', None), ('d', .09))]
    family = gwas_statistics.adjust(rows)
    assert family['test_ids'] == ['a', 'b', 'd']
    assert [row.get('bh_p') for row in rows if row['empirical_p'] is not None] == pytest.approx([.03, .045, .09])
    assert 'bh_p' not in rows[2]


@pytest.mark.skipif(shutil.which('bedtools') is None, reason='requires native bedtools')
def test_standalone_original_interval_identities_and_replot(tmp_path):
    target = tmp_path / 'target.bed'
    background = tmp_path / 'background.bed'
    snps = tmp_path / 'snps.tsv'
    target.write_text('chr1\t10\t13\tt1\nchr1\t10\t13\tt2\nchr1\t14\t16\tt3\n')
    background.write_text('chr1\t10\t13\tnot_the_target\nchr1\t12\t13\tnear\nchr1\t13\t14\tedge\nchr1\t16\t17\tother\n')
    snps.write_text('chrom\tposition\ttrait\tref\talt\nchr1\t11\tA\tA\tG\nchr1\t12\tA\tT\tC\nchr1\t12\tA\tT\tG\n'
                    'chr1\t15\tA\tA\tGC\nchr1\t16\tB\tT\tC\nchr1\t14\tB\tG\tT\n')
    arguments = dict(output_dir=str(tmp_path / 'run'), target_path=str(target), background_path=str(background),
        snps_path=str(snps), species='Mus musculus', assembly='mm10',
        input_options={'snps': {'coordinate_system': 'one_based_closed'}})
    arguments = gwas_inputs.prepare(arguments, preparation_context())
    assert 'catalog_binding' not in arguments
    output = gwas_enrichment._execute(arguments, 'test')
    gwas_enrichment.verify_result(arguments, output)
    rows = {row['trait_label']: row for row in output['summary']['tests']}
    assert (rows['A']['N'], rows['A']['K'], rows['A']['n'], rows['A']['O']) == (4, 1, 3, 2)
    assert (rows['B']['N'], rows['B']['K'], rows['B']['n'], rows['B']['O']) == (4, 1, 3, 1)
    records = json.loads((Path(arguments['output_dir']) / 'gwas-statistics.json').read_text())
    assert [trait['locus_count'] for trait in records['provenance']['traits']] == [2, 2]
    assert records['correction']['size'] == 2
    root = Path(arguments['output_dir'])
    replot = dict(output_dir=str(tmp_path / 'replot'), plot_source_path=output['manifest_path'],
                  plot_source_sha256=output['manifest_sha256'], significance_measure='bh')
    changed = gwas_enrichment._execute(replot, 'replot')
    assert changed['table_sha256'] == output['table_sha256']
    for name in gwas_enrichment.SCIENCE_FILES:
        assert (root / name).read_bytes() == (Path(replot['output_dir']) / name).read_bytes()
    assert (root / 'gwas-heatmap.png').read_bytes() != (Path(replot['output_dir']) / 'gwas-heatmap.png').read_bytes()


def test_vcf_retains_non_snp_status_and_unique_multiallelic_locus(tmp_path):
    path = tmp_path / 'test.vcf.gz'
    with gzip.open(path, 'wt') as stream:
        stream.write('##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n'
                     'chr1\t2\t.\tG\tC,A\t.\tPASS\t.\nchr1\t3\trs1\tGA\tG\t.\tPASS\t.\n')
    args = dict(snps_path=str(path), species='mouse', assembly='mm10')
    sets, evidence = gwas_inputs.read_user_traits(args, gwas_inputs.source_info(args, 'snps'))
    assert sets[0]['loci'] == {('chr1', 1, 2)}
    assert [row[2] for row in evidence] == ['qualified', 'non_snp']


def test_catalog_archive_preserves_main_traits_and_filters_associations_before_deduplication(tmp_path):
    from zipfile import ZipFile
    from agent.application.shared_resources import ScientificResourceLibrary
    from agent.tools._file_identity import file_sha256

    ontology = tmp_path / 'efo.obo'
    ontology.write_text('format-version: 1.2\ndata-version: vTEST\n\n[Term]\nid: MONDO:0000001\nname: parent\n'
                        'synonym: "official parent name" EXACT []\n\n[Term]\nid: efo:EFO_0000002\nname: child\n'
                        'is_a: MONDO:0000001 ! parent\n\n[Typedef]\nid: RO:0000001\n')
    mapping = tmp_path / 'mapping.tsv'
    mapping.write_text('Disease trait\tEFO term\tEFO URI\tParent term\tParent URI\n'
                       'reported\tchild\thttp://www.ebi.ac.uk/efo/EFO_0000002\tnot ancestry\tignored\n')
    source = tmp_path / 'catalog.tsv'
    parent = 'http://purl.obolibrary.org/obo/MONDO_0000001'
    child = 'http://www.ebi.ac.uk/efo/EFO_0000002'
    with source.open('w') as stream:
        table = csv.writer(stream, delimiter='\t')
        table.writerow(('SNPS', 'STRONGEST SNP-RISK ALLELE', 'SNP_ID_CURRENT', 'MAPPED_TRAIT_URI',
                        'MAPPED_TRAIT', 'DISEASE/TRAIT', 'STUDY ACCESSION', 'CHR_ID', 'CHR_POS', 'P-VALUE',
                        'MAPPED_BACKGROUND_TRAIT_URI', 'CONTEXT'))
        table.writerows([
            ('rs1', 'rs1-T', '2', parent, 'parent', 'original A', 'GCST1', '1', 2, .03, child, ''),
            ('unregistered', '', '', child, 'child', 'original B', 'GCST2', 'chr1', 2, .001, '', ''),
            ('rs3', 'rs3-AT', '3', child, 'child', 'original C', 'GCST2', '1', 3, .01, '', ''),
            ('rs4', '', '4', child, 'child', 'original D', 'GCST2', '1', '', .01, '', ''),
            ('rs2 x rs3', 'rs2-T x rs3-AT', '', parent, 'parent', 'original E', 'GCST1', '1', 2, .03, '', ''),
            ('rs5', '', '5', parent + ',' + child, 'parent,child', 'original F', 'GCST3', '1', 8, .1, '', 'inframe_deletion'),
        ])
    archive = tmp_path / 'catalog.zip'
    with ZipFile(archive, 'w') as file:
        file.write(source, source.name)
    paths = dict(associations=archive, trait_mapping=mapping, ontology=ontology)
    release = dict(release='test', archive_date='2026-12-03', assembly='GRCh38.p14', ontology_version='vTEST',
        urls={}, acquired_on='2026-12-03', association_archive_sha256=file_sha256(archive), expected_association_rows=6)
    with pytest.raises(ValueError, match='checksum'):
        gwas_catalog_build.build(tmp_path / 'wrong.sqlite', paths, dict(release, association_archive_sha256='wrong'))
    resource = gwas_catalog_build.build(tmp_path / 'catalog.sqlite', paths, release)
    gwas_catalog.qualify(resource)
    assert resource['counts']['association_status'] == dict(mapped=3, reported_non_snp=1, missing_coordinates=1, compound=1)
    assert resource['counts']['distinct_mapped_loci'] == 2
    assert resource['counts']['association_trait_links'] == 7
    with gwas_catalog.connection(resource['index']['path']) as db:
        assert gwas_catalog.select_rows(db, 'official parent name', exact=True)[0]['id'] == 'MONDO:0000001'
        assert gwas_catalog.scope_ids(db, 'MONDO:0000001', 'descendants') == ['MONDO:0000001', 'EFO:0000002']
        assert gwas_catalog.scoped_counts(db, 'MONDO:0000001', 'descendants')['association_count'] == 6
        assert gwas_catalog.scoped_counts(db, 'MONDO:0000001', 'descendants', .01) == dict(
            association_count=3, study_count=1, locus_count=2)
        assert gwas_catalog.scoped_counts(db, 'MONDO:0000001', 'exact', .01)['locus_count'] == 0
        assert gwas_catalog.select_rows(db, 'efo:EFO_0000002', exact=True)[0]['id'] == 'EFO:0000002'
        query, params = gwas_catalog.association_query(['EFO:0000002'], None)
        assert {row['id'] for row in db.execute(query, params)} == {2, 3, 4, 6}
        assert tuple(db.execute('SELECT variant_id,contig,start FROM association WHERE id=1').fetchone()) == ('rs2', 'chr1', 1)

    # A future resource owner can publish the same index contract for another species.
    import sqlite3
    mouse_path = tmp_path / 'mouse.sqlite'
    shutil.copyfile(resource['index']['path'], mouse_path)
    coordinates = dict(species='Mus musculus', assembly='GRCm39')
    with sqlite3.connect(mouse_path) as db:
        db.executemany('UPDATE metadata SET value = ? WHERE key = ?',
                       [(json.dumps(value), key) for key, value in coordinates.items()])
    mouse = dict(resource, **coordinates, index=dict(path=str(mouse_path), sha256=file_sha256(mouse_path)))
    library = ScientificResourceLibrary(tmp_path / 'library')
    entry = library.install(gwas_catalog.KIND, mouse, label='Mouse fixture', version='1', provenance='test', usage='test')
    assert library.check(entry)['species'] == 'Mus musculus'


@pytest.mark.parametrize('fields,expected', [
    ({'CHR_ID': 'chrMT', 'CHR_POS': '1'}, ('mapped', 'chrM', 0)),
    ({'CHR_ID': '2;3'}, ('ambiguous_coordinates', None, None)),
    ({'CHR_POS': '4;5'}, ('ambiguous_coordinates', None, None)),
    ({'CHR_POS': '4;4'}, ('mapped', 'chr1', 3)),
    ({'CHR_POS': ''}, ('missing_coordinates', None, None)),
    ({'CHR_POS': '0'}, ('malformed_coordinates', None, None)),
    ({'CHR_ID': 'not_a_chromosome'}, ('malformed_coordinates', None, None)),
    ({'SNPS': 'rs12 x chr12:123'}, ('compound', None, None)),
    ({'SNPS': 'chr1:4:DEL'}, ('reported_non_snp', None, None)),
    ({'CONTEXT': 'frameshift_variant'}, ('reported_non_snp', None, None)),
    ({'STRONGEST SNP-RISK ALLELE': 'rs12-AT'}, ('mapped', 'chr1', 3)),
])
def test_curated_catalog_sites_are_not_independent_molecular_classifications(fields, expected):
    row = dict(SNPS='rs12', CHR_ID='1', CHR_POS='4')
    assert gwas_catalog_build.mapped_locus(row | fields) == expected


def test_position_tables_and_ambiguous_background_require_exact_input(tmp_path):
    source = tmp_path / 'snps.tsv'
    source.write_text('chrom\tPOS\nchr1\t4\n')
    pin = dict(path=str(source), sha256='exact-fixture')
    args = dict(species='human', assembly='hg38')
    with pytest.raises(ValueError, match='coordinate convention'):
        gwas_inputs.read_user_traits(args, pin)
    for convention, position in [('one_based_closed', 3), ('zero_based_half_open', 4)]:
        traits, _ = gwas_inputs.read_user_traits(dict(args, coordinate_system=convention), pin)
        assert traits[0]['loci'] == {('chr1', position, position + 1)}
    scope = ('9606', 'grch38-primary')
    with pytest.raises(ValueError, match='one background'):
        gwas_enrichment.resolve_background({scope: [{}, {}]}, scope, optional=True)


def catalog_entry(identity, species, assembly, *, label=None):
    return dict(id=identity, kind=gwas_catalog.KIND, label=label or identity, version=identity,
                resource=dict(schema=gwas_catalog.SCHEMA, species=species, assembly=assembly))


def preparation_context():
    registry = build_default_tool_registry()
    return OperationPreparationContext(registry.get(gwas_enrichment.TOOL), 'gwas', registry,
                                       {}, {}, {}, [], None, None)


def test_catalog_preparation_keeps_user_operands_and_binds_exact_release(monkeypatch):
    offers = [{'id': 'MONDO:0000001', 'scope': 'exact'}]
    entry = catalog_entry('immutable-selected-id', 'human', 'hg38', label='release label')
    monkeypatch.setattr(gwas_catalog, 'installed_catalogs', lambda: (entry,))
    monkeypatch.setattr(gwas_catalog, 'bind_traits', lambda *_, **__: offers)

    args = {'catalog_resource': 'release label', 'catalog_traits': ['parent']}
    groups = [{gwas_inputs.scope_id('human', 'hg38')}]
    gwas_inputs.prepare_catalog(args, groups, set())
    assert args == dict(catalog_resource='release label', catalog_traits=['parent'],
        catalog_binding={'immutable-selected-id': offers})
    with pytest.raises(ScientificInputRequired) as question:
        gwas_inputs.prepare_catalog({}, groups, set())
    offer, = question.value.requirements[0].offers
    defaults = {offer['argument']: offer['value']}
    gwas_inputs.prepare_catalog(defaults, groups, set())
    assert defaults['catalog_binding'] == args['catalog_binding']
    assert gwas_inputs.selected_parameter('ontology_scope', defaults)
    from agent.schemas import PlanStep

    frozen = PlanStep('gwas', gwas_enrichment.TOOL, defaults, ())
    build_default_tool_registry().validate_arguments(gwas_enrichment.TOOL, frozen.arguments, require_complete=False)


def test_generic_catalog_reference_uses_the_installed_release_but_invalid_id_does_not(monkeypatch):
    entry = catalog_entry('exact', 'human', 'hg38', label='NHGRI-EBI GWAS Catalog dated release')
    mouse = catalog_entry('mouse', 'mouse', 'mm10')
    monkeypatch.setattr(gwas_catalog, 'library', lambda: SimpleNamespace(entries=lambda: [mouse, entry]))
    monkeypatch.setattr(gwas_catalog, 'validate_selection', lambda resource, selection: resource == 'exact')
    traits = [dict(id='MONDO:0000001', scope='exact')]
    args = dict(catalog_traits=traits, catalog_resource='installed NHGRI-EBI GWAS Catalog')
    groups = [{gwas_inputs.scope_id('human', 'hg38')}]
    with pytest.raises(ScientificInputRequired) as question:
        gwas_inputs.prepare_catalog(args, groups, set())
    offer, = question.value.requirements[0].offers
    assert offer['handle'] == 'exact'
    args[offer['argument']] = offer['value']
    gwas_inputs.prepare_catalog(args, groups, set())
    assert args['catalog_binding'] == {'exact': traits}
    with pytest.raises(ValueError, match='exact installed'):
        gwas_inputs.prepare_catalog(dict(catalog_traits=traits, catalog_resource='unknown release'), groups, set())


@pytest.mark.parametrize('species, assembly', [
    ('Homo sapiens', 'GRCh38.p14'), ('Mus musculus', 'mm10'), ('Macaca fascicularis', 'macFas5'),
    ('Danio rerio', 'GRCz11'), ('Example genus', 'declared_v1'),
])
def test_standalone_preparation_uses_only_applicable_resources(tmp_path, monkeypatch, species, assembly):
    target = tmp_path / 'target.tsv'
    reference = tmp_path / 'background.bed'
    snps = tmp_path / 'associations.tsv'
    target.write_text(f'chrom\tstart\tend\tspecies\tassembly\tcoordinate_system\n'
                      f'chr1\t1\t4\t{species}\t{assembly}\tzero_based_half_open\n')
    reference.write_text('chr1\t1\t4\n')
    snps.write_text(f'chrom\tposition\tspecies\tassembly\tcoordinate_system\n'
                    f'chr1\t2\t{species}\t{assembly}\tone_based_closed\n')
    args = dict(target_path=str(target), background_path=str(reference))
    unrelated = catalog_entry('unrelated', 'NCBITaxon:9031', 'galGal6')
    compatible = catalog_entry('compatible', species, assembly)
    entries = [unrelated]
    monkeypatch.setattr(gwas_catalog, 'library', lambda: SimpleNamespace(entries=lambda: entries))
    monkeypatch.setattr(gwas_catalog, 'open_index', lambda _: pytest.fail('do not open any Catalog for this path'))
    with pytest.raises(ScientificInputRequired) as missing:
        gwas_inputs.prepare(args, preparation_context())
    req, = missing.value.requirements
    assert req.argument == 'snps_path' and req.kind == 'external_input'
    assert req.applicability['association_scopes']
    with pytest.raises(ScientificDiagnostic, match='no compatible selected genomic scope'):
        gwas_inputs.prepare(dict(args, catalog_resource='unrelated'), preparation_context())

    entries.append(compatible)
    from contextlib import nullcontext
    monkeypatch.setattr(gwas_catalog, 'open_index', lambda entry: nullcontext() if entry == compatible else
                        pytest.fail('an inapplicable index was opened'))
    with pytest.raises(ScientificInputRequired) as choice:
        gwas_inputs.prepare(args, preparation_context())
    offer, = choice.value.requirements[0].offers
    assert offer['handle'] == 'compatible'
    with pytest.raises(ScientificInputRequired) as indexed:
        gwas_inputs.prepare(dict(args, **{offer['argument']:offer['value']}), preparation_context())
    req, = indexed.value.requirements
    assert req.applicability['indexed_selection']['resource_id'] == 'compatible'
    args['snps_path'] = str(snps)
    prepared = gwas_inputs.prepare(args, preparation_context())
    assert prepared['snps_path'] == str(snps) and 'catalog_binding' not in prepared
    with pytest.raises(ScientificDiagnostic, match='no compatible selected genomic scope'):
        gwas_inputs.prepare(dict(args, catalog_resource='unrelated'), preparation_context())


def test_association_file_offers_exclude_consumed_intervals_and_known_incompatible_scopes(tmp_path):
    candidates = []
    for label, species, assembly in [('target', 'mouse', 'mm10'), ('inapplicable', 'human', 'hg38'),
                                     ('loci', 'mouse', 'mm10')]:
        path = tmp_path / (label + '.tsv')
        path.write_text(f'chrom\tposition\tspecies\tassembly\nchr1\t2\t{species}\t{assembly}\n')
        candidates.append(dict(label=label, component=dict(path=str(path), sha256='fixture')))
    matches = gwas_inputs.association_source_offers(candidates, {'target_path': candidates[0]['component']['path']},
                                                  [[gwas_inputs.scope_id('mouse', 'mm10')]])
    assert [row['label'] for row in matches] == ['loci']


def test_landscape_scopes_bind_only_selected_species_and_optional_shared_projections(tmp_path, monkeypatch):
    from agent.tools._file_identity import file_sha256

    species = {'anchor': ('human', 'hg38'), 'query': ('Macaca fascicularis', 'macFas5')}
    roles = gwas_inputs.ccre.ROLES
    species = dict(zip(roles, species.values()))
    pins = {}
    for role in roles:
        name = role + '-cluster-members.tsv.gz'
        path = tmp_path / name
        with gzip.open(path, 'wt') as stream:
            stream.write(f'cluster\tcategory\toriginal_index\tregion\tjoint_token\n'
                         f'1\t{role}_specific\t0\tchr1:1-3\t1\n2\tshared\t1\tchr1:4-5\t2\n')
        pins[name] = dict(path=str(path), sha256=file_sha256(path))
    landscape = tmp_path / 'accepted-landscape.json'
    landscape.write_text('{}')
    monkeypatch.setattr(gwas_inputs.ccre, '_published_source', lambda *_: {'provenance': {'model': {'species': {
        role: dict(species=taxon, assembly=assembly) for role, (taxon, assembly) in species.items()}}}})
    monkeypatch.setattr(gwas_inputs.ccre, '_pins', lambda *_: pins)
    context = SimpleNamespace(tool=preparation_context().tool, answers={}, accepted_input=lambda _, args: args,
                              existing=preparation_context().existing, coordinate_context=lambda *_, **__: {})
    args = dict(landscape_path=str(landscape), landscape_sha256=file_sha256(landscape))
    choices = gwas_inputs.population_choices(args)
    macaque = next(row['value'] for row in choices if row['species'] == 'Macaca fascicularis')
    shared = next(row['value'] for row in choices if row['category'] == 'shared')
    human = next(row['value'] for row in choices if row['species'] == 'human')
    entries = [catalog_entry('human-release', 'human', 'hg38')]
    monkeypatch.setattr(gwas_catalog, 'installed_catalogs', lambda: entries)
    monkeypatch.setattr(gwas_catalog, 'validate_selection', lambda *_: True)
    trait = [{'id': 'EXAMPLE:1', 'scope': 'exact'}]
    with pytest.raises(ScientificInputRequired) as missing:
        gwas_inputs.prepare(dict(args, population_ids=[macaque]), context)
    assert missing.value.requirements[0].argument == 'snps_path'
    with pytest.raises(ScientificInputRequired) as mixed:
        gwas_inputs.prepare(dict(args, population_ids=[human, macaque, shared]), context)
    assert mixed.value.requirements[0].argument == 'snps_path'
    snps = tmp_path / 'macaque-loci.bed'
    snps.write_text('chr1\t1\t2\n')
    upload = dict(snps_path=str(snps), input_options={'snps': dict(species='Macaca fascicularis', assembly='macFas5')})
    for selected in ([macaque], [macaque, shared], [shared]):
        result = gwas_inputs.prepare(dict(args, population_ids=selected, **upload), context)
        assert 'catalog_binding' not in result
    result = gwas_inputs.prepare(dict(args, population_ids=[human, macaque, shared], **upload,
        association_selections={'human-release': trait}), context)
    assert result['catalog_binding'] == {'human-release': trait}
    entries.append(catalog_entry('macaque-release', 'Macaca fascicularis', 'macFas5'))
    result = gwas_inputs.prepare(dict(args, population_ids=[human, macaque, shared], association_selections={
        'human-release': trait, 'macaque-release': trait}), context)
    assert result['catalog_binding'] == {'human-release': trait, 'macaque-release': trait}


def test_resource_offers_and_directed_same_species_assembly_conversion(monkeypatch):
    from agent.tools.analysis import gwas_coordinates

    entries = [catalog_entry('grcm38-a', 'mouse', 'GRCm38'), catalog_entry('grcm38-b', 'mouse', 'GRCm38'),
               catalog_entry('macaque', 'Macaca fascicularis', 'macFas5')]
    monkeypatch.setattr(gwas_catalog, 'installed_catalogs', lambda: entries)
    monkeypatch.setattr(gwas_catalog, 'validate_selection', lambda *_: True)
    old, target = (gwas_inputs.scope_id('mouse', assembly) for assembly in ('GRCm38', 'GRCm39'))
    monkeypatch.setattr(gwas_coordinates, 'chains', lambda ids: {(old, target): {}} if ids else {})
    args = {'chain_resources': ['exact-directed-chain']}
    with pytest.raises(ScientificInputRequired) as error:
        gwas_inputs.prepare_catalog(args, [{target}], set())
    requirement, = error.value.requirements
    assert [offer['handle'] for offer in requirement.offers] == ['grcm38-a', 'grcm38-b']
    traits = [dict(id='MOUSE:1', scope='exact')]
    args['association_selections'] = dict(requirement.offers[1]['value'], **{'grcm38-b': traits})
    gwas_inputs.prepare_catalog(args, [{target}], set())
    assert args['catalog_binding'] == {'grcm38-b': traits}
    for args in ({}, {'chain_resources': ['exact-directed-chain']}):
        with pytest.raises(ScientificInputRequired) as missing:
            gwas_inputs.prepare_catalog(args, [{gwas_inputs.scope_id('mouse', 'unknown-assembly')}], set())
        assert missing.value.requirements[0].argument == 'snps_path'


def test_research_registration_keeps_native_primitive_distinct():
    from agent.application.structured_parameters import declarations
    from agent.tools.analysis.native_callable_worker import functions

    registry = build_default_tool_registry()
    tool = registry.get(gwas_enrichment.TOOL)
    assert tool.preparation_owner is gwas_inputs.prepare
    assert declarations([dict(tool=tool.name, step_id=tool.name, argument='population_ids',
                              value=['captured-exact-population'])], registry)
    assert gwas_inputs.selected_parameter('landscape_populations', {'population_ids': ['captured-exact-population']})
    assert gwas_inputs.selected_parameter('population_ids', {'landscape_populations': {'entries': [{'cluster': '1'}]}})
    assert not gwas_inputs.selected_parameter('landscape_populations', {})
    assert 'random.hypergeometric' in functions('numpy')
    assert gwas_enrichment.TOOL not in functions('numpy')
