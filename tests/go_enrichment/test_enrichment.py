"""Controlled GOATOOLS parity, experimental denominator and accepted delivery."""
import csv
import gzip
from pathlib import Path

import pytest

from agent.tools.analysis import go_enrichment as go
from agent.tools.data import go_resources as refs


@pytest.fixture
def resources(tmp_path):
    pytest.importorskip('goatools')
    from agent.application.shared_resources import ScientificResourceLibrary
    ontology = tmp_path / 'fixture.obo'
    ontology.write_text("""format-version: 1.2
data-version: fixture/1

[Term]
id: GO:0000001
name: biological parent
namespace: biological_process

[Term]
id: GO:0000002
name: biological child
namespace: biological_process
alt_id: GO:0000008
is_a: GO:0000001 ! biological parent

[Term]
id: GO:0000003
name: molecular term
namespace: molecular_function

[Term]
id: GO:0000004
name: distinct biological term
namespace: biological_process

[Term]
id: GO:0000009
name: obsolete term
namespace: biological_process
is_obsolete: true
""")
    annotations = tmp_path / 'gene2go'
    rows = [(1, '0000002', 'IDA', '-', 'Process'), (2, '0000008', 'IEA', '-', 'Process'),
            (3, '0000003', 'IDA', '-', 'Function'), (4, '0000002', 'IDA', 'NOT', 'Process'),
            (5, '0000002', 'ND', '-', 'Process'), (6, '0000009', 'IDA', '-', 'Process'),
            (7, '0000004', 'IDA', '-', 'Process'), (8, '0000004', 'IDA', '-', 'Process')]
    annotations.write_text(refs.GENE2GO_HEADER + '\n' + ''.join(
        f'9606\t{gene}\tGO:{term}\t{ev}\t{qual}\tlabel\t-\t{ns}\n'
        for gene, term, ev, qual, ns in rows))
    mapping = tmp_path / 'mapping.tsv'
    mapping.write_text('source_id\ttarget_id\nA\t1\nA2\t1\nB\t2\nC\t3\n'
                       'D\t4\nU\t4\nU\t5\nF\t6\nG\t7\nH\t8\nI\t9\n')
    lib = ScientificResourceLibrary(tmp_path / 'library')
    declarations = {
        refs.ONTOLOGY: (ontology, {}),
        refs.ANNOTATION: (annotations, {'taxonomy_id': 9606}),
        refs.MAPPING: (mapping, {'format': 'gene_mapping_tsv', 'taxonomy_id': 9606, 'source_namespace': 'gene_symbol'}),
    }
    for kind, (path, args) in declarations.items():
        resource = refs.descriptor(kind, path, source_url='simulated fixture', release='1', retrieved='fixture', **args)
        lib.install(kind, resource, label=kind, version='1', provenance='simulated fixture', usage='verification')
    return lib


def selected(resources, *, symbols=False):
    ids = {e['kind']:e['id'] for e in resources.entries()}
    chosen = dict(ontology_resource=ids[refs.ONTOLOGY], annotation_resources={'9606':ids[refs.ANNOTATION]})
    if symbols:
        chosen['mapping_resources'] = {'9606:gene_symbol':ids[refs.MAPPING]}
    return chosen


def read(directory, name):
    with gzip.open(directory / name, 'rt') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def test_native_go_terms_and_custom_populations(tmp_path, resources, monkeypatch):
    from scipy.stats import fisher_exact
    from statsmodels.stats.multitest import multipletests
    from agent.application.shared_resources import scientific_resource_scope

    monkeypatch.setattr(go, 'call', lambda _operation, _arguments, local: local())
    root = tmp_path / 'result'
    options = dict(**selected(resources, symbols=True), output_dir=str(root), species='human', identifier_namespace='gene_symbol', namespaces=['BP', 'MF'],
        gene_sets={'Annotated': ['A', 'A2', 'B', 'B', 'U', 'Unknown', 'F'],
                   'Custom': {'genes': ['A', 'I', 'G'], 'background': ['A', 'B', 'C', 'D', 'F', 'I', 'H']},
                   'Empty': ['Unknown']})
    with scientific_resource_scope(resources):
        result = go.execute(options, 'fixture-run')
    go.verify_result(options, result)
    groups = {row['name']: row for row in result['go_groups']}
    assert groups['Annotated']['effective_background_count'] == 5  # Includes MF-only gene 3.
    assert groups['Annotated']['effective_study_count'] == 2
    assert groups['Annotated']['resolved_genes'] == 3
    assert groups['Annotated']['ambiguous_inputs'] == 1
    assert groups['Annotated']['unresolved_inputs'] == 1
    assert groups['Annotated']['outside_background_count'] == 1
    assert groups['Custom']['effective_background_count'] == 7  # Includes 4, 6 and 9 without GO.
    assert groups['Custom']['effective_study_count'] == 2
    assert groups['Custom']['study_annotated_count'] == 1
    assert groups['Empty']['condition'] == 'empty_effective_study'
    assert {(r['group'], r['gene_id']) for r in read(root, 'effective-study.tsv.gz')} == {
        ('Annotated', '1'), ('Annotated', '2'), ('Custom', '1'), ('Custom', '9')}
    assert {(r['original_id'], r['status']) for r in read(root, 'input-gene-mapping.tsv.gz')} >= {
        ('A2', 'resolved'), ('U', 'ambiguous'), ('Unknown', 'unresolved')}
    rows = read(root, 'go-enrichment.tsv.gz')
    for group, population_size in [('Annotated', 5), ('Custom', 7)]:
        group_rows = [r for r in rows if r['group'] == group]
        assert len(group_rows) == 4
        for row in group_rows:
            a, s, p, n = map(int, (row['study_count'], row['study_n'], row['population_count'], row['population_n']))
            assert (s, n) == (2, population_size)
            assert float(row['raw_p_value']) == pytest.approx(fisher_exact([[a, s-a], [p-a, n-p-s+a]],
                                                                       alternative='two-sided').pvalue)
            fold = (a / s) / (p / n)
            assert float(row['fold_enrichment']) == pytest.approx(fold)
            assert row['direction'] == ('enriched' if fold > 1 else 'depleted_or_equal')
        for namespace in ('BP', 'MF'):
            sub = [r for r in group_rows if r['namespace'] == namespace]
            corrected = multipletests([float(r['raw_p_value']) for r in sub], method='fdr_bh')[1]
            assert [float(r['adjusted_p_value']) for r in sub] == pytest.approx(corrected)
    parent, = [r for r in rows if r['group'] == 'Annotated' and r['go_id'] == 'GO:0000001']
    assert int(parent['study_count']) == 2
    assert {(r['gene_id'], r['in_study']) for r in read(root, 'go-term-genes.tsv.gz')
            if r['group'] == 'Annotated' and r['go_id'] == 'GO:0000001'} == {('1', 'True'), ('2', 'True')}
    assert groups['Annotated']['significant_terms'] == 0


def test_registry_run_acceptance_and_reuse(tmp_path, resources, monkeypatch):
    from agent.application import OutputSelection, ResearchAgentApplication
    from agent.application.native_delivery import accepted_artifacts
    from agent.application.shared_resources import scientific_resource_scope
    from agent.application.workspace import ManagedWorkspace
    from agent.orchestration import AgentPlan, AgentRequest, PlanStep
    from agent.orchestration.prior_outputs import bind_output
    from agent.schemas import PriorOutputRef

    monkeypatch.setattr(go, 'call', lambda _operation, _arguments, local: local())
    workspace = tmp_path / 'workspace'

    class Planner:
        def plan(self, request, registry):
            return AgentPlan(request.request_id, request.request_id, 'Fixture GOEA', (PlanStep('go', go.TOOL, self.args),))

    planner = Planner()
    app = ResearchAgentApplication(workspace, planner=planner)
    app.sessions.create('go-fixture')

    def analyze(request, args, generation):
        output = workspace / 'runs' / ManagedWorkspace.run_digest(request + ':run') / 'scientific'
        planner.args = dict(args, **selected(resources), output_dir=str(output), propagate_counts=False)
        state = app.sessions.run('go-fixture', request, AgentRequest(request, 'Fixture GOEA', {}),
            (OutputSelection('go_result', 'go', 'manifest_path'),), expected_generation=generation)
        if state.turn(request).status == 'run_succeeded':
            run = app.run_store.load(request + ':run').to_run_result()
            result = app._complete(run, app._workspace.run_paths(request + ':run'))
            pytest.fail(repr(result.error))
        return state

    with scientific_resource_scope(resources):
        state = analyze('first', dict(genes=['1', '2'], species='human', identifier_namespace='ncbi_gene'), 0)
        assert state.turn('first').status == 'activated', app.run_store.load('first:run').errors
        binding = bind_output(app.run_store, app.registry, 'first:run', 'go', 'study_genes')
        state = analyze('second', dict(study_path=PriorOutputRef(binding, 'study_table_path')), 1)
        assert state.turn('second').status == 'activated', app.run_store.load('second:run').errors
    artifacts = accepted_artifacts(app.sessions, 'go-fixture', state.revisions[-1], state.turn('second'), None, step_id='go')
    assert {r.role for r in artifacts} == set(go.FILES) | {'go-dotplot.png', 'go-dotplot.pdf'}
    table = next(r.path for r in artifacts if r.role == 'go-enrichment.tsv.gz')
    assert {r['go_id'] for r in read(Path(table).parent, Path(table).name)} == {'GO:0000002', 'GO:0000004'}


def test_render_only_reuses_identical_scientific_files(tmp_path, resources, monkeypatch):
    from agent.application.shared_resources import scientific_resource_scope
    from agent.tools._file_identity import file_sha256

    monkeypatch.setattr(go, 'call', lambda _operation, _arguments, local: local())
    root = tmp_path / 'original'
    new_root = tmp_path / 'rendered'
    arguments = dict(**selected(resources), genes=['1', '2'], species='human', identifier_namespace='ncbi_gene', alpha=.9)
    with scientific_resource_scope(resources):
        result = go.execute(dict(arguments, output_dir=str(root)), 'original')

    def cannot_repeat(*args, **kwargs):
        pytest.fail('Presentation-only edit reached native enrichment')

    monkeypatch.setattr(go, 'native_study', cannot_repeat)
    replot = dict(arguments, output_dir=str(new_root), ranking_metric='fold_enrichment', top_terms=1,
                  plot_source_path=result['manifest_path'], plot_source_sha256=result['manifest_sha256'])
    rerendered = go.execute(replot, 'figure-edit')
    go.verify_result(replot, rerendered)
    for name in set(go.FILES) - {'metrics.json'}:
        assert file_sha256(root / name) == file_sha256(new_root / name)
    assert file_sha256(root / 'go-dotplot.png') != file_sha256(new_root / 'go-dotplot.png')
    with pytest.raises(ValueError, match='differs in a scientific input'):
        go.execute(dict(replot, species='mouse', output_dir=str(tmp_path / 'incompatible')), 'invalid-edit')


def test_macro_group_and_direction_selection_keeps_both_identifiers(tmp_path):
    from agent.orchestration.scientific_inputs import ScientificInputRequired
    from agent.tools.analysis import go_inputs

    species = {
        'anchor': dict(species='Homo sapiens', assembly='hg38',
                       identity=dict(scientific_name='Homo sapiens', taxonomy_id=9606)),
        'partner': dict(species='Mus musculus', assembly='mm39',
                        identity=dict(scientific_name='Mus musculus', taxonomy_id=10090)),
    }
    relation = dict(species_a='human', species_b='Mus musculus', namespace_a='ensembl_gene',
                    namespace_b='annotation_gene')
    directions = ['anchor_to_partner', 'partner_to_anchor']
    manifest = dict(parameters={'homology_analysis': True},
        provenance=dict(model=dict(species=species), resources={'relationship': {'resource': relation}}),
        result=dict(summary=dict(clusters=['A', 'B'], comparisons=[
            dict(cluster=group, direction=direction) for group in ('A', 'B') for direction in directions])))
    with pytest.raises(ScientificInputRequired) as missing:
        go_inputs.macro_groups(manifest, {}, choose=True)
    assert missing.value.requirements[0].argument == 'go_clusters'
    groups = go_inputs.macro_groups(manifest, dict(go_clusters='B', go_species='all',
        go_directions='partner_to_anchor', identifier_namespace='gene_symbol'), choose=True)
    pins = {}
    for role in species:
        name = role + '-homologous-genes.tsv.gz'
        path = tmp_path / name
        pins[name] = {'path': path}
        with gzip.open(path, 'wt') as stream:
            stream.write('species\tassembly\tcluster\tdirection\tannotation_gene_id\trelationship_gene_id\n')
            for cluster in ('A', 'B'):
                for direction in directions:
                    stream.write(
                        f'{species[role]["species"]}\t{species[role]["assembly"]}\t{cluster}\t{direction}\t'
                        f'original-{cluster}\tmatched-{cluster}\n')
    go_inputs.macro_rows(manifest, groups, pins)
    assert groups['Homo sapiens · B']['genes'] == ['matched-B']
    assert groups['Mus musculus · B']['genes'] == ['original-B']
    assert {row['relationship_gene_id'] for row in groups['Mus musculus · B']['macro_rows']} == {'matched-B'}


@pytest.mark.parametrize(('name', 'data', 'expected'), [
    ('input.csv', 'entrez_id\n123\n456\n', ['123', '456']),
    ('input.tsv', 'gene_symbol\nA\nB\n', ['A', 'B']),
    ('input.txt', 'gene_id\nBRCA2\n', ['gene_id', 'BRCA2']),
    ('input.tsv.gz', 'arbitrary label\nBRCA1\nBRCA2\n', ['BRCA1', 'BRCA2']),
])
def test_single_column_formats(tmp_path, name, data, expected):
    from agent.tools.analysis.go_inputs import read_table

    path = tmp_path / name
    if name.endswith('.gz'):
        with gzip.open(path, 'wt') as stream:
            stream.write(data)
    else:
        path.write_text(data)
    assert read_table(path)['Study']['genes'] == expected


def test_explicit_and_ambiguous_file_structure(tmp_path):
    from agent.tools.analysis.go_inputs import GeneFileFormatRequired, read_table

    path = tmp_path / 'managed.attachment'
    path.write_text('BRCA1\nBRCA2\n')
    with pytest.raises(GeneFileFormatRequired):
        read_table(path)
    assert read_table(path, input_format='list')['Study']['genes'][0] == 'BRCA1'
    assert read_table(path, column='BRCA1')['Study']['genes'] == ['BRCA2']
    path.write_text('group,gene_symbol,species,identifier_namespace\n'
                    'A,BRCA1,Homo sapiens,gene_symbol\nA,BRCA2,9606,gene_symbol\nB,Trp53,mouse,gene_symbol\n')
    groups = read_table(path, column='gene_symbol', group_column='group')
    assert groups['A']['genes'] == ['BRCA1', 'BRCA2']
    assert groups['B']['genes'] == ['Trp53']


def test_background_species_conflict_and_namespace_ambiguity(tmp_path):
    from agent.orchestration.scientific_inputs import ScientificDiagnostic, ScientificInputRequired
    from agent.tools.analysis.go_inputs import load_inputs

    path = tmp_path / 'mouse.tsv'
    path.write_text('gene_id\tspecies\tidentifier_namespace\n123\tMus musculus\tncbi_gene\n')
    with pytest.raises(ScientificDiagnostic, match='Mus musculus') as conflict:
        load_inputs(dict(genes=['123'], species='human', identifier_namespace='ncbi_gene', background_path=str(path)))
    assert conflict.value.code == 'GO_BACKGROUND_SPECIES_CONFLICT'

    args = dict(species='human', background=['1', '2'], gene_sets={
        'Symbols': dict(genes=['A'], identifier_namespace='gene_symbol'),
        'Entrez': dict(genes=['1'], identifier_namespace='ncbi_gene')})
    with pytest.raises(ScientificInputRequired) as missing:
        load_inputs(args)
    assert missing.value.requirements[0].argument == 'background_identifier_namespace'
    groups, _ = load_inputs(dict(args, background_identifier_namespace='ncbi_gene'))
    assert {group['background']['identifier_namespace'] for group in groups.values()} == {'ncbi_gene'}
    inherited, _ = load_inputs(dict(genes=['1'], species='human', identifier_namespace='ncbi_gene', background=['1', '2']))
    assert inherited['Study']['background']['species'] == 'human'
    assert inherited['Study']['background']['identifier_namespace'] == 'ncbi_gene'
    pooled, _ = load_inputs(dict(species='human', identifier_namespace='ncbi_gene', pool=True,
        gene_sets={'A': dict(genes=['1'], background=['1','2']), 'B': dict(genes=['2'], background=['2','1'])}))
    assert len(pooled) == 1 and next(iter(pooled.values()))['genes'] == ['1','2']


def test_mixed_background_identity_and_independent_numerics(tmp_path, resources, monkeypatch):
    from scipy.stats import fisher_exact
    from statsmodels.stats.multitest import multipletests
    from agent.application.shared_resources import scientific_resource_scope
    from agent.tools.analysis.sequence_prediction import read as read_json

    monkeypatch.setattr(go, 'call', lambda *args: args[-1]())
    study = tmp_path / 'study.csv'
    study.write_text('entrez_id\n1\n2\n2\n7\ninvalid\n')
    background = tmp_path / 'symbols.tsv'
    background.write_text('gene_id\tspecies\tidentifier_namespace\n' + ''.join(
        f'{gene}\tHomo sapiens\tgene_symbol\n' for gene in ['A', 'A2', 'B', 'C', 'D', 'I', 'U', 'unknown']))
    root = tmp_path / 'result'
    with scientific_resource_scope(resources):
        args = dict(**selected(resources, symbols=True), study_path=str(study), background_path=str(background), species='9606',
                    identifier_namespace='ncbi_gene', namespaces=['BP','MF'], output_dir=str(root))
        result = go.execute(args, 'mixed')
    go.verify_result(args, result)
    group, = result['go_groups']
    assert group['background_identifier_namespace'] == 'gene_symbol'
    assert group['study_mapping_resource'] is None
    assert group['background_mapping_resource']
    assert group['background_ambiguous_inputs'] == group['background_unresolved_inputs'] == 1
    assert group['outside_background_count'] == 1 and group['effective_study_count'] == 2
    assert {r['gene_id'] for r in read(root, 'effective-background.tsv.gz')} == {'1','2','3','4','9'}
    assert {r['gene_id'] for r in read(root, 'effective-study.tsv.gz')} == {'1','2'}
    assert {r['identifier_namespace'] for r in read(root, 'input-gene-mapping.tsv.gz') if r['role'] == 'background'} == {'gene_symbol'}
    provenance = read_json(root / 'metrics.json')['provenance']['group_inputs']['Study']
    assert provenance['study']['input_column'] == 'entrez_id'
    assert provenance['background']['species'] == 'Homo sapiens'
    rows = read(root, 'go-enrichment.tsv.gz')
    assert {r['go_id'] for r in rows} == {'GO:0000001','GO:0000002','GO:0000003'}
    for ns in ('BP','MF'):
        family = [r for r in rows if r['namespace'] == ns]
        p_values = []
        for row in family:
            a, s, b, n = map(int, (row['study_count'], row['study_n'], row['population_count'], row['population_n']))
            assert (s,n) == (2,5)
            p_values.append(fisher_exact([[a,s-a],[b-a,n-b-s+a]], alternative='two-sided').pvalue)
            assert float(row['fold_enrichment']) == pytest.approx((a/s)/(b/n))
        assert [float(r['raw_p_value']) for r in family] == pytest.approx(p_values)
        assert [float(r['adjusted_p_value']) for r in family] == pytest.approx(multipletests(p_values, method='fdr_bh')[1])


def test_planned_macro_prepares_actual_choices_and_reference_versions(resources, monkeypatch):
    from types import SimpleNamespace
    from agent.orchestration.scientific_inputs import ScientificInputRequired
    from agent.schemas import StepOutputRef
    from agent.tools.analysis import go_inputs
    from agent.tools.analysis import ccre_evolution as ccre

    species = {
        'anchor': dict(species='Homo sapiens', assembly='hg38',
                       identity=dict(scientific_name='Homo sapiens', taxonomy_id=9606)),
        'partner': dict(species='Mus musculus', assembly='mm39',
                        identity=dict(scientific_name='Mus musculus', taxonomy_id=10090)),
    }
    landscape = dict(result=dict(summary=dict(clusters=[{'cluster': 'A'}, {'cluster': 'B'}])))
    monkeypatch.setattr(ccre, '_preparation_source', lambda *_: (landscape, {'species': species}))
    from agent.tools.analysis import sequence_prediction
    relation = dict(id='relation', kind='gene_relationship', resource=dict(species_a='Homo sapiens',
                    species_b='Mus musculus', namespace_a='ncbi_gene', namespace_b='ncbi_gene'))
    catalog = [relation, *resources.entries()]
    monkeypatch.setattr(sequence_prediction, 'library', lambda: SimpleNamespace(entries=lambda: catalog))
    context = SimpleNamespace(accepted_input=lambda _, args: args, answers={}, selected={
        'pair': (ccre.MACRO, dict(homology_analysis='include', clusters=['A','B'], gene_relationship_id='relation'))
    })
    args = dict(macro_path=StepOutputRef('pair','manifest_path'), macro_sha256=StepOutputRef('pair','manifest_sha256'))
    with pytest.raises(ScientificInputRequired) as groups:
        go_inputs.prepare(args, context)
    assert groups.value.requirements[0].argument == 'go_clusters'
    assert [o['value'] for o in groups.value.requirements[0].applicability['multiple_selection']] == ['A','B']
    with pytest.raises(ScientificInputRequired) as taxa:
        go_inputs.prepare(dict(args, go_clusters='all'), context)
    assert taxa.value.requirements[0].argument == 'go_species'
    catalog[:] = [row for row in catalog if row['kind'] != refs.ONTOLOGY]
    args.update(go_clusters='all', go_species='human')
    with pytest.raises(ScientificInputRequired) as missing:
        go_inputs.prepare(args, context)
    assert missing.value.requirements[0].applicability['reference_upload']['kind'] == refs.ONTOLOGY
    catalog.append(next(row for row in resources.entries() if row['kind'] == refs.ONTOLOGY))
    with pytest.raises(ScientificInputRequired) as ontology:
        go_inputs.prepare(args, context)
    choice, = ontology.value.requirements[0].offers
    args[choice['argument']] = choice['value']
    annotation = next(row for row in catalog if row['kind'] == refs.ANNOTATION)
    catalog.append(dict(annotation, id='alternate', label='Second version'))
    with pytest.raises(ScientificInputRequired) as multiple:
        go_inputs.prepare(args, context)
    assert {row['handle'] for row in multiple.value.requirements[0].offers} == {annotation['id'], 'alternate'}
    context.answers['annotation_resources'] = {'value': {'9606': 'alternate'}}
    output = go_inputs.prepare(args, context)
    assert output['annotation_resources'] == {'9606': 'alternate'}
    assert output['macro_path'] == args['macro_path']


def test_planned_gene_table_prepares_using_producer_schema(resources, monkeypatch):
    from agent.orchestration.registry import build_default_tool_registry
    from agent.orchestration.scientific_inputs import OperationPreparationContext
    from agent.schemas import StepOutputRef
    from agent.schemas.orchestration import _freeze_plan_arguments
    from agent.tools.analysis import go_inputs, sequence_prediction

    monkeypatch.setattr(sequence_prediction, 'library', lambda: resources)
    registry = build_default_tool_registry()
    annotation = next(row['id'] for row in resources.entries() if row['kind'] == refs.ANNOTATION)
    source = StepOutputRef('producer', 'study_table_path')
    context = OperationPreparationContext(
        registry.get(go.TOOL), 'consumer', registry,
        {'producer': (go.TOOL, {'annotation_resources': {'9606': annotation}})},
        {}, {}, [], None, None)
    options = go_inputs.prepare(dict(**selected(resources), study_path=source, output_dir='/output'), context)
    assert options['study_path'] == source
    assert options['gene_table_schema']['study'] == {'column': 'gene_id', 'group_column': 'group'}
    assert options['annotation_resources'] == {'9606': annotation}
    assert 'mapping_resources' not in options
    registry.validate_arguments(go.TOOL, _freeze_plan_arguments(options))


@pytest.mark.parametrize(('metric', 'enriched', 'depleted', 'equal'), [
    ('raw_p_value', 4, -4, 0),
    ('adjusted_p_value', 3, -3, 0),
    ('fold_enrichment', 2, .2, 1),
])
def test_signed_heatmap_preserves_two_sided_direction(tmp_path, monkeypatch, metric, enriched, depleted, equal):
    import matplotlib.pyplot as plt
    from agent.tools.analysis import go_figures

    def term(fold, p, q, significant=True):
        return dict(go_id='GO:0000002', name='Directional term', namespace='BP',
                    fold_enrichment=fold, raw_p_value=p, adjusted_p_value=q, study_count=2,
                    direction='enriched' if fold > 1 else 'depleted_or_equal', significant=significant)

    groups = [dict(name=name, species='Homo sapiens') for name in ('High','Low','Equal','Missing')]
    rows = {'High':[term(2, 1e-4, 1e-3)], 'Low':[term(.2, 1e-4, 1e-3)],
            'Equal':[term(1, 1, 1, False)], 'Missing':[]}
    selected = {name: go_figures.leading(results, metric, 10) for name, results in rows.items()}
    matrices = []
    save = go_figures.save_pair

    def capture(fig, stem, **kwargs):
        image, = fig.axes[0].images
        matrices.append((image.get_array(), image.norm.vcenter))
        save(fig, stem, **kwargs)

    monkeypatch.setattr(go_figures, 'save_pair', capture)
    go_figures._heatmap(plt, tmp_path, groups, rows, selected, metric)
    (matrix, center), = matrices
    assert matrix[0,:3].tolist() == [enriched, depleted, equal]
    assert matrix.mask[0,3]
    assert center == (1 if metric == 'fold_enrichment' else 0)
    assert (tmp_path / 'go-comparison.png').is_file()
    assert (tmp_path / 'go-comparison.pdf').is_file()
    assert abs(go_figures.heatmap_score(term(.2, 0, 0), 'raw_p_value')) > 300
