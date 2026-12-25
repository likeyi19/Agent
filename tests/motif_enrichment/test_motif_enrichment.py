"""Regression coverage for sequence, native file and authority boundaries."""
import csv
import gzip

import pytest

from agent.orchestration.registry import build_default_tool_registry
from agent.orchestration.scientific_inputs import ScientificInputRequired
from agent.tools.analysis import meme_suite, motif_enrichment, motif_inputs, motif_resources, motif_results


def test_registered_inputs_and_complete_publication():
    registry = build_default_tool_registry()
    spec = registry.get(motif_enrichment.TOOL)
    assert spec.scientific_delivery.complete_output == ('manifest_path', 'Motif discovery and enrichment')
    sources = {(name, port.name) for name in registry.planning_names for port in spec.input_ports.values()
               for output in registry.get(name).semantic_planning.producer_ports if port.accepts_output(output)}
    assert {
        ('call_scATAC_peaks', 'primary'),
        ('prepare_scatac_regulatory_sequences', 'primary'),
        ('run_macs3', 'primary_table'),
        ('analyze_ccre_evolution', 'landscape'),
        ('merge_clusters', 'landscape'),
        (spec.name, 'plot_source'),
    } <= sources


def test_comparison_download_descriptors_follow_published_files():
    from agent.application.interactive_schemas import ScientificArtifactHandle

    spec = build_default_tool_registry().get(motif_enrichment.TOOL).scientific_delivery
    manifest = dict(result={'n_groups': 2}, parameters={'compare_de_novo': False}, output_files=[
        'known-motif-comparison.tsv.gz', 'motif-enrichment-2.pdf', 'motif-enrichment-3.png',
        'tomtom-comparison.tsv.gz', 'motif-enrichment-0.pdf', 'motif-enrichment-2.pdf/foreign'])
    dynamic = {name: definition for name, definition in spec.file_definitions(manifest).items() if name not in spec.files}
    assert dynamic == {
        'known-motif-comparison.tsv.gz': ('Complete known-motif comparison panel', 'application/gzip'),
        'motif-enrichment-2.pdf': ('Ranked motif enrichment · group 2', 'application/pdf'),
        'motif-enrichment-3.png': ('Ranked motif enrichment · group 3', 'image/png'),
    }
    for name, (label, _) in dynamic.items():
        assert ScientificArtifactHandle('handle', spec.artifact_type, 'a' * 64, 'revision', 'turn', 1,
                                        name, label).filename == name
    with pytest.raises(ValueError, match='Unsupported scientific artifact descriptor'):
        ScientificArtifactHandle('handle', spec.artifact_type, 'a' * 64, 'revision', 'turn', 1,
                                 'motif-enrichment-2.pdf', 'Unreviewed label')


def test_full_interval_boundaries_and_original_rows(tmp_path):
    import pysam

    genome = tmp_path / 'reference.fa'
    genome.write_text('>chr1\nAACGTTGCANNACGT\n')
    pysam.faidx(str(genome))
    bed = tmp_path / 'intervals.bed'
    bed.write_text('chr1\t1\t7\tfirst\t0\t+\nchr1\t1\t7\tsecond\t0\t-\nchr1\t9\t13\tambig\n'
                   'chr1\t9\t17\tout-of-bounds\nchr2\t1\t3\tmissing\n')
    control = tmp_path / 'control.csv'
    control.write_text('chrom,start,end,strand,id\nchr1,2,7,-,control-closed\n')
    options = {'control': {'species': 'human', 'assembly': 'test1', 'coordinate_system': 'one_based_closed'}}
    arguments = dict(primary_path=bed, control_path=control, species='human', assembly='test1', input_options=options)
    sources = tuple(motif_inputs.independent(arguments))
    entry = dict(kind='genome', resource=dict(assembly='test1', species={'scientific_name': 'Homo sapiens', 'taxonomy_id': 9606},
         genome={'fasta': {'path': str(genome)}, 'fai': {'path': str(genome) + '.fai'}}))
    root = tmp_path / 'outputs'
    root.mkdir()
    groups, controls, _ = motif_inputs.prepare_sequences(arguments, sources, {'9606:test1': entry}, [entry], root)
    primary, = groups.values()
    control_population, = controls.values()
    assert primary['invalid_coordinates'] == 1
    assert primary['unresolved_contigs'] == 1
    assert primary['ambiguous_bases'] == 2
    assert primary['sequences'] == 3
    assert control_population['sequences'] == 1
    assert (root / 'group-1/primary.fasta').read_text().splitlines()[1::2] == ['ACGTTG', 'CAACGT', 'NNAC']
    assert (root / 'control-1/control.fasta').read_text().splitlines()[1::2] == ['CAACGT']
    with gzip.open(root / 'sequence-records.tsv.gz', 'rt') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    assert len({row['record_id'] for row in rows}) == len(rows) == 6
    assert [row['original_id'] for row in rows] == ['first', 'second', 'ambig', 'out-of-bounds', 'missing', 'control-closed']
    assert [row['status'] for row in rows] == [
        'prepared', 'prepared', 'prepared', 'invalid_coordinates', 'unresolved_contig', 'prepared']
    assert rows[-1]['input_coordinate_system'] == 'one_based_closed'
    assert ':' not in rows[-1]['record_id']


@pytest.mark.parametrize('pool, sizes', [(False, {'First': 2, 'Second': 1}), (True, {'Pooled': 3})])
def test_explicit_fasta_groups_and_pooling(tmp_path, pool, sizes):
    fasta = tmp_path / 'sequences.fasta'
    fasta.write_text('>a chr1:2-6\nAACG\n>b\nAACGN\n>c\nAAAC\n')
    group_labels = {'a': 'First', 'b': 'Second', 'c': 'First'}
    args = dict(primary_path=fasta, pool=pool, input_options={'primary': {'fasta_groups': group_labels}})
    root = tmp_path / 'result'
    root.mkdir()
    groups, controls, _ = motif_inputs.prepare_sequences(args, motif_inputs.independent(args), {}, (), root)
    assert {row['name']: row['sequences'] for row in groups.values()} == sizes
    assert not controls


def test_direct_fasta_explicit_motif_resource_needs_no_assembly(tmp_path):
    source = motif_inputs.Source('primary', str(tmp_path / 'provided.fasta'), None, {}, 'fasta')
    resource = dict(kind='motif_collection', id='exact', label='JASPAR 2026 CORE vertebrates nonredundant', version='2026',
                    resource=dict(applicable_taxonomy_ids=[9606], release='JASPAR2026', collection='CORE', tax_group='vertebrates'))
    args = {'motif_collection': 'JASPAR 2026 CORE vertebrate motifs'}
    genomes, collection = motif_inputs.bind_resources(args, [source], [resource], {}, context=object())
    assert not genomes
    assert collection == resource
    assert args['motif_collection_id'] == 'exact'
    with pytest.raises(ScientificInputRequired) as question:
        motif_inputs.bind_resources({}, [source], [resource], {}, context=object())
    assert question.value.requirements[0].offers[0]['parameter_change'] == {'motif_collection_id': 'exact'}


def test_versioned_native_matrix_conversion_and_missing_scores(tmp_path):
    source = tmp_path / 'original.pfm'
    source.write_text('>MA0001.2 Name\nT [ 0 1 ]\nC [ 0 1 ]\nG [ 0 1 ]\nA [ 4 1 ]\n')
    path = tmp_path / 'known.meme'
    path.write_text('MEME version 5.5.9\nALPHABET= ACGT\n'
                    'MOTIF MA0001.2 Name\nletter-probability matrix: alength= 4 w= 2\n1 0 0 0\n.25 .25 .25 .25\n')
    assert motif_resources.validate_conversion(source, path) == 1
    known = meme_suite.matrices(path)
    known['MA0001.3'] = dict(known['MA0001.2'], name='Name')
    (tmp_path / 'sea.html').write_text(
        '<script>var data = {"sequence_db":{"count":10,"holdout":2},"control_db":{"count":8,"holdout":2}};</script>')
    (tmp_path / 'sea.tsv').write_text('ID\tDB\tPVALUE\tEVALUE\tQVALUE\tTP\tFP\nMA0001.2\tknown.meme\t0.1\t0.2\t0.3\t4\t1\n')
    first, missing = motif_results.comparison(dict(name='Group', population_id='population', species=[]), known, tmp_path)
    assert (first['p_value'], first['primary_denominator'], first['control_denominator']) == ('0.1', 8, 6)
    assert not missing['evaluated']
    assert 'p_value' not in missing
    path.write_text(path.read_text().replace('MA0001.2', 'MA0001.3'))
    with pytest.raises(ValueError, match='accessions'):
        motif_resources.validate_conversion(source, path)


def test_native_default_width_interaction_and_option_contract():
    actual = motif_enrichment.apply_settings({'max_width': 5})
    assert actual['effective_xstreme']['minw'] == 5
    assert actual['xstreme_arguments'] == {'maxw': 5}
    assert meme_suite.settings('xstreme', {'order': 2, 'seed': 0, 'meme-mod': 'zoops'}) == [
        '--order', '2', '--seed', '0', '--meme-mod', 'zoops']
    with pytest.raises(ValueError, match='supported native options'):
        meme_suite.settings('xstreme', {'custom_command': 'pwd'})

def test_actual_landscape_group_species_and_category_are_offered_together():
    observed = {'result': {'summary': {'clusters': [{'cluster': 'Confirmed group'}, {'cluster': '9'}]}}}
    lineage = {'anchor': {'species': 'Homo sapiens'}, 'partner': {'species': 'Macaca fascicularis'}}
    with pytest.raises(ScientificInputRequired) as question:
        motif_inputs.landscape_options({}, observed, lineage, ())
    assert [row.argument for row in question.value.requirements] == [
        'motif_clusters', 'motif_species', 'motif_category']
    assert [row['value'] for row in question.value.requirements[0].applicability['multiple_selection']] == [
        'Confirmed group', '9']
    assert [row['value'] for row in question.value.requirements[1].applicability['multiple_selection']] == [
        'Homo sapiens', 'Macaca fascicularis']
    assert motif_inputs.landscape_options(
        dict(motif_clusters='Confirmed group', motif_species='all', motif_category='all'), observed, lineage, ()) == (
        ('Confirmed group',), ('Homo sapiens', 'Macaca fascicularis'), 'all')

def test_exact_group_filter_retains_original_record_index(tmp_path):
    fasta = tmp_path / 'grouped.fasta'
    fasta.write_text('>a\nACTT\n>b\nCCAA\n>c\nCACA\n')
    args = dict(primary_path=fasta, input_options={'primary': {
        'fasta_groups': {'a': 'First', 'b': 'Second', 'c': 'First'}, 'groups': ['Second']}})
    root = tmp_path / 'result'
    root.mkdir()
    groups, _, _ = motif_inputs.prepare_sequences(args, motif_inputs.independent(args), {}, (), root)
    assert [group['name'] for group in groups.values()] == ['Second']
    with gzip.open(root / 'sequence-records.tsv.gz', 'rt') as stream:
        row, = csv.DictReader(stream, delimiter='\t')
    assert row['original_id'] == 'b' and row['source_row'] == '2'


def test_meme_secondary_identity_preserves_coincident_consensus(tmp_path):
    path = tmp_path / 'meme.txt'
    path.write_text('MEME version 5.5.9\nALPHABET= ACGT\n'
                    'MOTIF AAA MEME-1\nletter-probability matrix: alength= 4 w= 1\n1 0 0 0\n'
                    'MOTIF AAA MEME-2\nletter-probability matrix: alength= 4 w= 1\n0.9 0.1 0 0\n')
    result = meme_suite.matrices(path, alternate_identity=True)
    assert list(result) == ['MEME-1', 'MEME-2']
    assert result['MEME-1']['id'] == result['MEME-2']['id'] == 'AAA'
    assert result['MEME-1']['matrix'] != result['MEME-2']['matrix']

def test_ambiguous_reference_offer_includes_other_qualified_species():
    def genome(name, species, taxon, assembly):
        return dict(kind='genome', id=name, label=name, version='1', resource={
            'species': {'scientific_name': species, 'taxonomy_id': taxon}, 'assembly': assembly})
    primary = motif_inputs.Source('primary', '', None, dict(species='Homo sapiens', assembly='hg38'), 'landscape')
    other = motif_inputs.Source('primary', '', None, dict(species='Macaca fascicularis', assembly='macFas5'), 'landscape')
    resources = [
        genome('hg38-a', 'Homo sapiens', 9606, 'hg38'),
        genome('hg38-b', 'Homo sapiens', 9606, 'hg38'),
        genome('macFas5', 'Macaca fascicularis', 9541, 'macFas5'),
        dict(kind='motif_collection', id='known', label='known', version='1',
             resource={'applicable_taxonomy_ids': [9606, 9541]}),
    ]
    with pytest.raises(ScientificInputRequired) as question:
        motif_inputs.bind_resources({}, [primary, other], resources, {})
    bindings = question.value.requirements[0].offers[0]
    expected = {'9606:hg38': 'hg38-a', '9541:macFas5': 'macFas5'}
    assert bindings['parameter_change']['genome_resources'] == {'9606:hg38':'hg38-a'}
    actual = {'motif_collection_id':'known'}
    with pytest.raises(ScientificInputRequired) as next_question:
        motif_inputs.bind_resources(actual, [primary, other], resources, {'genome_resources': bindings})
    second, = next_question.value.requirements[0].offers
    assert second['parameter_change']['genome_resources'] == expected
    motif_inputs.bind_resources(actual, [primary, other], resources, {'genome_resources': second})
    assert actual['genome_resources'] == expected


def test_observed_populations_and_exact_cross_species_controls(tmp_path):
    import pysam

    def table(name, fields, records):
        path = tmp_path / name
        path.write_text('\t'.join(fields) + '\n' + '\n'.join('\t'.join(row) for row in records) + '\n')
        return path

    fields = ('chrom', 'start', 'end', 'species', 'assembly', 'group')
    primary = table('primary.tsv', (*fields, 'condition'), [
        ('chr1', '0', '8', 'human', 'hg38', 'A', 'case'),
        ('chr1', '0', '8', 'mouse', 'mm10', 'A', 'control'),
        ('chr1', '1', '9', 'human', 'hg19', 'A', 'case'),
    ])
    control = table('control.tsv', fields, [
        ('chr1', '1', '8', 'mouse', 'mm10', 'Ref A'),
        ('chr1', '2', '9', 'human', 'hg38', 'Ref B'),
    ])
    args = dict(primary_path=primary, control_path=control)
    sources = list(motif_inputs.independent(args))
    with pytest.raises(ScientificInputRequired) as question:
        motif_inputs.populations(args, sources, (), interactive=True)
    assert question.value.requirements[0].choices == ('group', 'condition', 'unstratified')
    args.update(group_column='group')
    with pytest.raises(ScientificInputRequired) as question:
        motif_inputs.populations(args, list(motif_inputs.independent(args)), (), interactive=True)
    assert question.value.requirements[0].argument == 'coordinate_system'
    args.update(coordinate_system='zero_based_half_open', control_coordinate_system='one_based_closed')
    sources = list(motif_inputs.independent(args))
    with pytest.raises(ScientificInputRequired) as question:
        motif_inputs.populations(args, sources, (), interactive=True)
    offers = question.value.requirements[0].applicability['multiple_selection']
    assert [row['label'] for row in offers] == [
        'A · human · hg38 · 1 intervals', 'A · mouse · mm10 · 1 intervals', 'A · human · hg19 · 1 intervals']
    args.update(primary_groups=[offers[0]['value'], offers[1]['value']])
    with pytest.raises(ScientificInputRequired) as question:
        motif_inputs.populations(args, list(motif_inputs.independent(args)), (), interactive=True)
    assert question.value.requirements[0].argument == 'pool'
    args.update(pool=False)
    with pytest.raises(ScientificInputRequired) as question:
        motif_inputs.populations(args, list(motif_inputs.independent(args)), (), interactive=True)
    rows = question.value.requirements[0].applicability['selection_mapping']
    assert len(rows) == 2
    chosen = {rows[0]['key']: rows[0]['choices'][1]['value'], rows[1]['key']: rows[1]['choices'][2]['value']}
    args.update(control_bindings=chosen)
    sources = list(motif_inputs.independent(args))
    observations, assignments = motif_inputs.populations(args, sources, (), interactive=True)
    assert assignments == chosen
    staged = tmp_path / 'staged.tsv'
    staged.write_bytes(primary.read_bytes())
    moved = dict(args, primary_path=staged)
    _, moved_assignments = motif_inputs.populations(moved, list(motif_inputs.independent(moved)), (), interactive=True)
    assert moved_assignments == chosen
    one_control = dict(args, control_bindings={}, input_options={'control': {'groups': ['Ref A']}})
    selected_control, shared_bindings = motif_inputs.populations(
        one_control, list(motif_inputs.independent(one_control)), (), interactive=True)
    shared, = selected_control[-1][2].values()
    assert shared['label'] == 'Ref A' and set(shared_bindings.values()) == {shared['id']}
    all_args = dict(args, primary_groups='all', control_path=None, control_bindings={})
    all_populations, _ = motif_inputs.populations(all_args, list(motif_inputs.independent(all_args)), (), interactive=True)
    assert len(all_populations[0][2]) == 3
    assert all(row['available_members']==row['input_members']==1 and row['member_selection']=='all_members'
               for row in all_populations[0][2].values())
    names = [row['label'] for _, _, groups in observations for row in groups.values()]
    assert names == ['A · human · hg38', 'A · mouse · mm10', 'Ref A', 'Ref B']
    genomes = {}
    for species, assembly, sequence in [('human', 'hg38', 'AACCTTGGAA'), ('mouse', 'mm10', 'GGTTCCAAGG')]:
        fasta = tmp_path / (assembly + '.fa')
        fasta.write_text('>chr1\n' + sequence + '\n')
        pysam.faidx(str(fasta))
        genomes[motif_inputs.genome_key(species, assembly, ())] = {'resource': {'genome': {
            'fasta': {'path': str(fasta)}, 'fai': {'path': str(fasta) + '.fai'}}}}
    extracted = tmp_path / 'extracted'
    extracted.mkdir()
    groups, controls, _ = motif_inputs.prepare_sequences(args, sources, genomes, (), extracted, observations=observations)
    assert [row['name'] for row in groups.values()] == names[:2]
    assert [row['name'] for row in controls.values()] == names[2:]
    assert tuple(groups) == tuple(chosen)
    assert (extracted / 'group-1/primary.fasta').read_text().splitlines()[1] == 'AACCTTGG'
    assert (extracted / 'control-1/control.fasta').read_text().splitlines()[1] == 'GGTTCCAA'
    assert (extracted / 'control-2/control.fasta').read_text().splitlines()[1] == 'ACCTTGGA'
    with gzip.open(extracted / 'sequence-records.tsv.gz', 'rt') as f:
        records = list(csv.DictReader(f, delimiter='\t'))
    assert [row['species'] for row in records] == ['human', 'mouse', 'mouse', 'human']
    assert [row['source_row'] for row in records] == ['1', '2', '1', '2']


def test_population_labels_distinguish_source_and_single_shared_control(tmp_path):
    study = tmp_path / 'source1.fa'
    second = tmp_path / 'source2.fa'
    control = tmp_path / 'reference.fa'
    for source in (study, second, control):
        source.write_text('>a\nACGT\n>b\nACGA\n')
    args = dict(primary_path=study, second_path=second, control_path=control,
                input_options={'primary': {'label': 'Study'}, 'second': {'label': 'Study'}})
    sources = list(motif_inputs.independent(args))
    observations, bindings = motif_inputs.populations(args, sources, (), interactive=True)
    groups = [next(iter(row[2].values())) for row in observations]
    assert len({group['id'] for group in groups}) == 3
    assert len({group['label'] for group in groups}) == 3
    assert bindings == {group['id']: groups[-1]['id'] for group in groups[:2]}
    pooled, binding = motif_inputs.populations(dict(args, pool=True), sources, ())
    assert pooled == observations
    assert binding == {motif_inputs.pooled_population(groups[:2])['id']: groups[-1]['id']}


@pytest.mark.parametrize('code, component_code, timed_out, expected', [
    (0, 0, False, 'succeeded'), (0, 1, False, 'partial'), (0, 0, True, 'partial'),
    (2, 0, False, 'failed')])
def test_xstreme_status_preserves_zero_motifs_and_disabled_components(tmp_path, code, component_code, timed_out, expected):
    import json
    data = dict(programs=[dict(name='sea', status=component_code, oot=timed_out)], motifs=[])
    (tmp_path / 'xstreme.html').write_text('<script>var data = ' + json.dumps(data) + ';</script>')
    status, _ = meme_suite.observe_xstreme(tmp_path, {'return_code': code}, {'mea-only': True, 'fimo-skip': True})
    assert status['status'] == expected and status['reported_motifs'] == 0
    assert status['disabled'] == ['meme', 'streme', 'fimo']
    assert status['component_failures'] == (['sea'] if component_code or timed_out else [])


def test_label_collision_preserves_native_populations_and_original_members(tmp_path, monkeypatch):
    import json
    import pysam

    study = tmp_path / 'collision.tsv'
    study.write_text('chrom\tstart\tend\tgroup\tspecies\tassembly\tid\tcoordinate_system\n'
                     'chr1\t0\t4\tA\thuman\thg38\ta\tzero_based_half_open\n'
                     'chr1\t0\t4\tA\tmouse\tmm10\tb\tzero_based_half_open\n'
                     'chr1\t4\t8\tA · human · hg38\thuman\thg38\tc\tzero_based_half_open\n')
    control = tmp_path / 'control.fasta'
    control.write_text('>x\nGGGG\n>y\nTTTT\n')
    args = dict(primary_path=study, control_path=control,
                input_options={'control': {'fasta_groups': {'x': 'Reference X', 'y': 'Reference Y'}}})
    sources = list(motif_inputs.independent(args))
    with pytest.raises(ScientificInputRequired) as question:
        motif_inputs.populations(args, sources, (), interactive=True)
    ids = [row['value'] for row in question.value.requirements[0].applicability['multiple_selection']]
    args.update(primary_groups=ids, pool=False)
    with pytest.raises(ScientificInputRequired) as question:
        motif_inputs.populations(args, list(motif_inputs.independent(args)), (), interactive=True)
    mappings = question.value.requirements[0].applicability['selection_mapping']
    args['control_bindings'] = {row['key']: row['choices'][i]['value']
                                for row, i in zip(mappings, (1, 2, 2))}
    sources = list(motif_inputs.independent(args))
    observations, bindings = motif_inputs.populations(args, sources, ())
    observed = list(observations[0][2].values())
    assert len(set(ids)) == 3
    assert observed[0]['label'] == observed[2]['label']
    genomes = {}
    for species, assembly, bases in [('human', 'hg38', 'AACCGTCA'), ('mouse', 'mm10', 'CCAGCCCC')]:
        fasta = tmp_path / f'{assembly}.fa'
        fasta.write_text('>chr1\n' + bases + '\n')
        pysam.faidx(str(fasta))
        genomes[motif_inputs.genome_key(species, assembly, ())] = {'resource': {'genome': {
            'fasta': {'path': str(fasta)}, 'fai': {'path': str(fasta) + '.fai'}}}}
    root = tmp_path / 'result'
    root.mkdir()
    known = {'MA1.1': dict(id='MA1.1', name='Synthetic', width=1)}
    (root / 'known.meme').touch()
    groups, controls, _ = motif_inputs.prepare_sequences(args, sources, genomes, (), root, observations=observations)
    calls = []

    def invoke(_, tool, directory, inputs, parameters, *, output):
        assert tool == 'xstreme'
        calls.append((directory.name, (directory / inputs['p']).read_text().splitlines()[1],
                      (directory / inputs['n']).read_text().splitlines()[1]))
        native = directory / output
        native.mkdir()
        (native / 'xstreme.html').write_text('var data = ' + json.dumps(
            dict(programs=[dict(name='sea', status=0, oot=False)], motifs=[dict(pgm='sea', id='MA1.1')])))
        return {'return_code': 0}

    monkeypatch.setattr(meme_suite, 'invoke', invoke)
    summaries, terms = [], []
    for identity, group in groups.items():
        summary, rows, _ = motif_enrichment.run_group(None, root, group, controls[bindings[identity]],
                                                      {'xstreme_arguments': {}}, known)
        summaries.append(summary)
        terms.extend(rows)
    assert list(groups) == ids
    assert calls == [('group-1', 'AACC', 'GGGG'), ('group-2', 'CCAG', 'TTTT'), ('group-3', 'GTCA', 'TTTT')]
    assert [row['population_id'] for row in terms] == ids
    assert [row['status'] for row in summaries] == ['completed'] * 3
    with gzip.open(root / 'sequence-records.tsv.gz', 'rt') as stream:
        primary = [row for row in csv.DictReader(stream, delimiter='\t') if row['source_role'] == 'primary']
    assert [row['original_id'] for row in primary] == ['a', 'b', 'c']
    assert [row['analysis_population_id'] for row in primary] == ids
    rendered = []
    monkeypatch.setattr(motif_enrichment.motif_figures, 'figures',
                        lambda root, axes, terms, *_args, **_kwargs: rendered.append((axes, terms)))
    motif_enrichment.render(root, summaries, terms, [], [],
                            dict(ranking_metric='p_value', top_motifs=1, effective_xstreme={'evt': .05}))
    assert list(rendered[0][0]) == ids and len(rendered[0][1]) == 3


@pytest.mark.parametrize('control_format', ['header_only', 'empty_fasta', 'invalid_interval'])
def test_unavailable_control_requires_explicit_shuffle(tmp_path, monkeypatch, control_format):
    import pysam

    study = tmp_path / 'study.fasta'
    study.write_text('>one\nACGTACGT\n')
    control = tmp_path / 'control'
    table = 'chrom\tstart\tend\tgroup\tcoordinate_system\tspecies\tassembly\n'
    value = {'header_only': table, 'empty_fasta': '>no-bases\n\n',
             'invalid_interval': table + 'chr1\t0\t100\tBad\tzero_based_half_open\thuman\thg38\n'}[control_format]
    control.write_text(value)
    args = dict(primary_path=study)
    first, default = motif_inputs.populations(args, list(motif_inputs.independent(args)), ())
    assert not default
    identity, = (row['id'] for row in first[0][2].values())
    args['control_path'] = control
    sources = list(motif_inputs.independent(args))
    unavailable = ()
    if control_format == 'invalid_interval':
        fasta = tmp_path / 'reference.fa'
        fasta.write_text('>chr1\nACGT\n')
        pysam.faidx(str(fasta))
        genomes = {'9606:hg38': {'resource': {'genome': {
            'fasta': {'path': str(fasta)}, 'fai': {'path': str(fasta) + '.fai'}}}}}
        observed, _ = motif_inputs.populations(args, sources, ())
        unavailable = motif_inputs.invalid_interval_controls(observed, genomes, ())
        assert len(unavailable) == 1
        effective = tmp_path / 'invalid'
        effective.mkdir()
        bad_groups, bad_controls, _ = motif_inputs.prepare_sequences(args, sources, genomes, (), effective)
        monkeypatch.setattr(meme_suite, 'invoke',
                            lambda *_args, **_kwargs: pytest.fail('Invalid control reached native execution'))
        (effective / 'known.meme').touch()
        summary, _, _ = motif_enrichment.run_group(None, effective, bad_groups[identity],
                                                    next(iter(bad_controls.values())), {}, {})
        assert summary['status'] == 'invalid_or_unbound_control' and summary['control'] == 'supplied'
    with pytest.raises(ScientificInputRequired) as question:
        motif_inputs.populations(args, sources, (), interactive=True, unavailable=unavailable)
    applicability = question.value.requirements[0].applicability
    assert applicability['unavailable_control']
    row, = applicability['selection_mapping']
    assert row['key'] == identity
    assert [choice['value'] for choice in row['choices']] == [motif_inputs.SHUFFLE]
    with pytest.raises(ValueError, match='supplied control has no usable population'):
        motif_inputs.populations(args, sources, (), unavailable=unavailable)
    args['control_bindings'] = {identity: 'native_shuffle'}
    observed, bound = motif_inputs.populations(args, sources, ())
    assert bound == {identity: 'native_shuffle'}
    effective = tmp_path / 'explicit-shuffle'
    effective.mkdir()
    groups, controls, _ = motif_inputs.prepare_sequences(args, sources, {}, (), effective, observations=observed)
    assert not controls
    actual = []
    (effective / 'known.meme').touch()

    def invoke(_bin, _tool, _directory, inputs, _parameters, **_kwargs):
        actual.append(inputs)
        return {'return_code': 2}

    monkeypatch.setattr(meme_suite, 'invoke', invoke)
    summary, _, _ = motif_enrichment.run_group(None, effective, groups[identity], None, {'xstreme_arguments': {}}, {})
    assert summary['control'] == 'native_shuffle'
    assert actual == [dict(p='primary.fasta', m='motif-panel.meme')]


def test_plot_reading_maps_legacy_accepted_rows_without_editing_them(tmp_path, monkeypatch):
    original = [dict(group='Historical group', motif_id='MA1.1')]
    result = []
    monkeypatch.setattr(motif_enrichment.motif_figures, 'figures',
                        lambda root, axes, terms, *_args, **_kwargs: result.append((axes, terms)))
    motif_enrichment.render(tmp_path, [dict(name='Historical group', directory='group-1', population_id='exact')],
                            original, [], [], dict(ranking_metric='p_value', top_motifs=1, effective_xstreme={'evt': .05}))
    assert original == [dict(group='Historical group', motif_id='MA1.1')]
    assert result == [({'exact': 'Historical group'}, [dict(original[0], population_id='exact')])]


def test_missing_selected_control_offers_actual_alternative(tmp_path):
    study = tmp_path / 'study.fa'
    study.write_text('>primary\nACGT\n')
    control = tmp_path / 'control.fa'
    control.write_text('>valid\nCCCA\n')
    args = dict(primary_path=study, control_path=control, input_options={
        'control': {'fasta_groups': {'valid': 'Replacement'}, 'groups': ['Absent']}})
    sources = list(motif_inputs.independent(args))
    with pytest.raises(ScientificInputRequired) as question:
        motif_inputs.populations(args, sources, (), interactive=True)
    selector = question.value.requirements[0].applicability
    assert selector['unavailable_control']
    row, = selector['selection_mapping']
    alternate = next(choice for choice in row['choices'] if choice.get('name') == 'Replacement')
    args['control_bindings'] = {row['key']: alternate['value']}
    observations, bindings = motif_inputs.populations(args, sources, (), interactive=True)
    assert bindings == args['control_bindings']
    assert [item['label'] for item in observations[1][2].values()] == ['Replacement']


def test_common_panel_plots_statistics_by_identity_with_equal_labels(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    figures = motif_enrichment.motif_figures
    plotted = {}

    def save(figure, root, name):
        if name == 'motif-scatter':
            plotted[name] = figure.axes[0].collections[0].get_offsets().tolist()
        plt.close(figure)

    monkeypatch.setattr(figures, 'save', save)
    panel = [dict(population_id='first', group='Equal', motif_id='MA1.1', name='TF', p_value='.01'),
             dict(population_id='second', group='Equal', motif_id='MA1.1', name='TF', p_value='.001')]
    figures.known_comparison(tmp_path, dict(first='Equal', second='Equal'), panel, 'p_value', 1,
                             lambda row: [(1, 0, 0, 0)])
    assert plotted == {'motif-scatter': [[2.0, 3.0]]}
