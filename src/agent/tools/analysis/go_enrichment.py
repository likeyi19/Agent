"""Classic GOATOOLS enrichment and complete Agent scientific publications."""
from collections import Counter
from contextlib import redirect_stdout
import csv
import gzip
from importlib.metadata import version
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._cancellation import cancellation_checkpoint
from agent.tools._file_identity import file_closure, unchanged, snapshots
from agent.tools._native_process import call
from agent.tools.data import go_resources as refs
from . import ccre_evolution as ccre, go_inputs
from .native_publication import NativePublication
from .sequence_prediction import library, read, write

TOOL = 'enrich_gene_ontology'
KIND = 'gene_ontology_enrichment'
CONTRACT = KIND + '.v1'
VERIFIER = dict(id='agent.' + KIND, compatibility_version='1')
PROFILE = digest([CONTRACT, 'GOATOOLS classic two-sided Fisher with namespace-local fdr_bh'])
NAMESPACES = {'BP': 'biological_process', 'MF': 'molecular_function', 'CC': 'cellular_component'}
METRICS = ('adjusted_p_value', 'raw_p_value', 'fold_enrichment')
PLOT_PARAMETERS = frozenset(('ranking_metric', 'top_terms'))
PLOT_SOURCE = frozenset(('plot_source_path', 'plot_source_sha256'))
FACT_FIELDS = ('n_groups', 'tested_terms', 'go_groups', 'correction_scope')
FILES = {
    'go-enrichment.tsv.gz': 'Complete native tested GO terms',
    'input-gene-mapping.tsv.gz': 'Original study and background identifiers and mapping outcomes',
    'effective-study.tsv.gz': 'Exact effective study gene sets',
    'effective-background.tsv.gz': 'Exact effective background populations',
    'go-term-genes.tsv.gz': 'Tested GO terms and associated study and background genes',
    'metrics.json': 'Enrichment summary, parameters and resource provenance',
    'native.log': 'GOATOOLS execution diagnostics',
}
PLOTS = {'go-dotplot': 'GO enrichment dot plot', 'go-comparison': 'GO enrichment comparison heatmap'}
DELIVERY_FILES = {
    name: (label, {'.gz': 'application/gzip', '.pdf': 'application/pdf', '.png': 'image/png',
                   '.log': 'text/plain', '.json': 'application/json'}[Path(name).suffix])
    for name, label in (FILES | {stem + ext: label for stem, label in PLOTS.items() for ext in ('.png', '.pdf')}).items()
}
FIGURES = tuple((stem + '.png', label) for stem, label in PLOTS.items())
RESULT_FIELDS = dict(status=(str,), n_groups=(int,), tested_terms=(int,), runtime_seconds=(float,),
                     go_groups=(list,), correction_scope=(str,), manifest_path=(str,), manifest_sha256=(str,),
                     table_path=(str,), table_sha256=(str,), study_table_path=(str,), study_table_sha256=(str,))

TERM_FIELDS = ('group', 'species', 'go_id', 'name', 'namespace', 'direction', 'study_count', 'study_n',
               'population_count', 'population_n', 'study_ratio', 'population_ratio', 'fold_enrichment',
               'raw_p_value', 'adjusted_p_value', 'significant', 'depth', 'level', 'parents')
INPUT_FIELDS = ('group', 'species', 'role', 'input_index', 'original_id', 'resolved_id', 'status',
                'in_background', 'candidates', 'identifier_namespace', 'annotation_gene_id',
                'relationship_gene_id', 'cluster', 'direction', 'assembly')
MEMBER_FIELDS = ('group', 'species', 'identifier_namespace', 'gene_id')
CORRECTION_SCOPE = 'All native tested terms within each namespace and gene set'


def publication_files(manifest):
    stems = list(PLOTS) if manifest['result']['n_groups'] > 1 else ['go-dotplot']
    return (*FILES, *(stem + ext for stem in stems for ext in ('.png', '.pdf')))


publication = NativePublication(tool=TOOL, kind=KIND, contract=CONTRACT, profile=PROFILE, verifier=VERIFIER,
    files=publication_files, arguments=_serialize, outputs={'table': 'go-enrichment.tsv.gz', 'study_table': 'effective-study.tsv.gz'})
load, result, verify_result = publication.load, publication.result, publication.verify_result
arguments = _serialize


def enrich_gene_ontology(output_dir, *, study_path=None, study_sha256=None, background_path=None,
        background_sha256=None, macro_path=None, macro_sha256=None, genes=None, gene_sets=None,
        background=None, species=None, identifier_namespace=None, gene_column=None, group_column=None,
        study_format=None, background_format=None, background_identifier_namespace=None, gene_table_schema=None,
        background_column=None, go_clusters=None, go_species=None, go_directions=None,
        pool=False, namespaces='BP', propagate_counts=True, alpha=.05, ranking_metric='adjusted_p_value',
        top_terms=20, ontology_resource=None, annotation_resources=None, mapping_resources=None,
        plot_source_path=None, plot_source_sha256=None):
    return execute({key: value for key, value in locals().items() if value is not None})


def execute(values, execution_identity=None):
    args = _serialize(values)
    return call('go_enrichment', dict(values=args, execution_identity=execution_identity),
                lambda: _execute(args, execution_identity))


def ontology(resource, temp):
    import sys
    from goatools.obo_parser import GODag
    path = temp / 'go-basic.obo'
    with refs.open_text(resource['file']['path']) as source, path.open('w', encoding='utf-8') as target:
        for line in source:
            target.write(line)
    return GODag(str(path), prt=sys.stdout)


def annotations(resource, godag, temp):
    """Project NCBI Taxonomy without changing native annotation field semantics."""
    from goatools.anno.genetogo_reader import Gene2GoReader

    taxon = resource['taxonomy_id']
    path = resource['file']['path']
    if resource['format'] == 'gene2go':
        native_path = temp / f'gene2go-{taxon}.tsv'
        prefix = str(taxon) + '\t'
        with refs.open_text(path) as source, native_path.open('w', encoding='utf-8') as target:
            target.write(source.readline())
            count = 0
            for line in source:
                if line.startswith(prefix):
                    target.write(line)
                    count += 1
        if not count:
            raise ValueError(f'No gene2go annotations for NCBI taxonomy ID {taxon}.')
        reader = Gene2GoReader(str(native_path), taxids=[taxon])
        native = reader.get_ns2assc(taxid=taxon)
    else:
        native = {}
        with refs.open_text(path) as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                term = godag.get(row['go_id'])
                if term is None:
                    native.setdefault('unrecognized', {}).setdefault(row['gene_id'], set()).add(row['go_id'])
                    continue
                ns = next(short for short, long in NAMESPACES.items() if long == term.namespace)
                native.setdefault(ns, {}).setdefault(row['gene_id'], set()).add(row['go_id'])
    # Match the actual DAG namespaces. An obsolete/missing term cannot make a
    # gene valid for the default population, while an alternate ID is resolvable.
    clean = {key: {} for key in NAMESPACES}
    coverage = Counter()
    for ns, association in native.items():
        for gene, terms in association.items():
            gene = refs.normalize(str(gene), resource['namespace'])
            if gene is None:
                coverage['invalid_gene_associations'] += len(terms)
                continue
            for go in terms:
                term = godag.get(go)
                if term is None:
                    coverage['missing_or_obsolete_associations'] += 1
                elif NAMESPACES.get(ns) != term.namespace:
                    coverage['namespace_mismatch_associations'] += 1
                else:
                    coverage['valid_associations'] += 1
                    coverage['alternative_id_associations'] += int(term.id != go)
                    clean[ns].setdefault(gene, set()).add(term.id)
    return clean, dict(coverage)


def resolved(ids, namespace, index):
    genes, rows = set(), []
    for name in ids:
        key = refs.normalize(name, namespace)
        matches = sorted((index.get(key, ()) if index is not None else (key,)) if key else ())
        gene = matches[0] if len(matches) == 1 else None
        if gene is not None:
            genes.add(gene)
        rows.append((name, gene, 'resolved' if gene else 'ambiguous' if matches else 'unresolved',
                     '|'.join(matches) if len(matches) > 1 else ''))
    return genes, rows


def native_study(population, association, dag, *, propagate_counts, alpha, log):
    from goatools.goea.go_enrichment_ns import GOEnrichmentStudyNS

    # Native propagation updates the gene-to-term sets in place. Each native
    # object owns its copy, and all groups with this universe may reuse it.
    return GOEnrichmentStudyNS(sorted(population),
        {ns: {gene: set(terms) for gene, terms in by_gene.items() if gene in population}
         for ns, by_gene in association.items() if population.intersection(by_gene)},
        dag, propagate_counts=propagate_counts, alpha=alpha, methods=['fdr_bh'],
        algorithm='classic', alternative='two-sided', log=log)


def terms_for(native, study, name, taxon, alpha):
    for record in native.run_study(sorted(study), name=name):
        sc, sn = record.ratio_in_study
        pc, pn = record.ratio_in_pop
        yield dict(group=name, species=taxon, go_id=record.GO, name=record.name, namespace=record.NS,
            direction={'e': 'enriched', 'p': 'depleted_or_equal'}[record.enrichment], study_count=sc, study_n=sn,
            population_count=pc, population_n=pn, study_ratio=sc / sn, population_ratio=pc / pn,
            fold_enrichment=record.fold_enrichment, raw_p_value=record.p_uncorrected,
            adjusted_p_value=float(record.p_fdr_bh), significant=bool(record.p_fdr_bh <= alpha),
            depth=record.depth, level=record.goterm.level,
            parents='|'.join(sorted(parent.id for parent in record.goterm.parents))), record.study_items, record.pop_items


def _writer(root, stack, name, fields):
    stream = stack.enter_context(gzip.open(root / name, 'xt', encoding='utf-8', newline=''))
    writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', lineterminator='\n')
    writer.writeheader()
    return writer


def _group(name, group, opts, reference, indices, native, log, writers):
    result_writer, mapping_writer, study_writer, background_writer, association_writer = writers
    ns, taxon = group['identifier_namespace'], refs.taxonomy(group['species'])
    association, coverage, target = reference
    annotated = set().union(*association.values())
    selected = {key: association[key] for key in opts['namespaces']}
    selected_annotated = set().union(*selected.values())
    study_key = f'{taxon}:{ns}'
    mapped, study_rows = resolved(group['genes'], ns, indices.get(study_key))
    custom = group['background']
    background_ns = target if custom is None else custom['identifier_namespace']
    background_key = f'{taxon}:{background_ns}'
    population, background_rows = (annotated, []) if custom is None else resolved(
        custom['genes'], background_ns, indices.get(background_key))
    effective = mapped & population
    base = dict(group=name, species=taxon)
    for role, rows, input_ns in (('study', study_rows, ns), ('background', background_rows, background_ns)):
        provenance = group.get('macro_rows', ()) if role == 'study' else ()
        for i, (original, gene, status, candidates) in enumerate(rows):
            lineage = {k: v for k, v in provenance[i].items() if k not in ('species',)} if provenance else {}
            mapping_writer.writerow(dict(base, **lineage, role=role, input_index=i + 1, original_id=original,
                resolved_id=gene, status=status, candidates=candidates, in_background=gene in population,
                identifier_namespace=input_ns))
    members = dict(base, identifier_namespace=target)
    study_writer.writerows(dict(members, gene_id=gene) for gene in sorted(effective))
    background_writer.writerows(dict(members, gene_id=gene) for gene in sorted(population))
    terms = []
    if effective and population & selected_annotated:
        key = (taxon, frozenset(population))
        if key not in native:
            native[key] = native_study(population, selected, opts['dag'],
                propagate_counts=opts['propagate_counts'], alpha=opts['alpha'], log=log)
        for row, study_genes, pop_genes in terms_for(native[key], effective, name, taxon, opts['alpha']):
            result_writer.writerow(row)
            terms.append(row)
            # Each background association is listed once with exact study membership.
            association_writer.writerows(dict(base, go_id=row['go_id'], gene_id=gene, in_study=gene in study_genes)
                                          for gene in sorted(pop_genes))
    expected = Counter(row[2] for row in study_rows)
    background_counts = Counter(row[2] for row in background_rows)
    summary = dict(name=name, species=refs.species_name(taxon), taxonomy_id=taxon,
        identifier_namespace=ns, annotation_namespace=target,
        background_identifier_namespace=background_ns, background_taxonomy_id=taxon,
        study_mapping_resource=opts.get('mapping_resources', {}).get(study_key),
        background_mapping_resource=opts.get('mapping_resources', {}).get(background_key),
        input_count=len(study_rows),
        unique_input_count=len({row[0] for row in study_rows}), resolved_genes=len(mapped),
        unresolved_inputs=expected['unresolved'], ambiguous_inputs=expected['ambiguous'],
        original_background_count=len(background_rows) if custom is not None else len(annotated),
        effective_background_count=len(population), background_kind='custom' if custom is not None else 'annotated',
        background_unresolved_inputs=background_counts['unresolved'], background_ambiguous_inputs=background_counts['ambiguous'],
        outside_background_count=len(mapped - population), outside_background_genes=sorted(mapped - population),
        effective_study_count=len(effective), study_annotated_count=len(effective & annotated),
        study_selected_namespace_annotated_count=len(effective & selected_annotated),
        background_annotated_count=len(population & annotated),
        background_selected_namespace_annotated_count=len(population & selected_annotated),
        reference_coverage=coverage, tested_terms=len(terms),
        tested_by_namespace=dict(Counter(row['namespace'] for row in terms)),
        significant_enriched=sum(row['significant'] and row['direction'] == 'enriched' for row in terms),
        significant_terms=sum(row['significant'] for row in terms),
        condition='tested' if terms else ('empty_effective_study' if not effective else 'no_selected_associations'))
    return summary, terms


def _execute(args, identity):
    from contextlib import ExitStack
    from . import go_figures

    start = time.monotonic()
    opts = dict(args)
    root = Path(opts.pop('output_dir'))
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Select an empty scientific output directory.')
    namespaces = go_inputs.values(opts.get('namespaces', ['BP']))
    opts['namespaces'] = list(dict.fromkeys(namespaces))
    opts.setdefault('propagate_counts', True)
    opts.setdefault('alpha', .05)
    opts.setdefault('ranking_metric', 'adjusted_p_value')
    opts.setdefault('top_terms', 20)
    if (not opts['namespaces'] or set(namespaces) - set(NAMESPACES) or opts['ranking_metric'] not in METRICS
            or type(opts['top_terms']) is not int or opts['top_terms'] < 1
            or type(opts['propagate_counts']) is not bool or not 0 < opts['alpha'] < 1):
        raise ValueError('Select valid GO namespaces, significance level, and figure parameters.')
    if opts.get('plot_source_path') is not None:
        return _replot(args, opts, root, identity, start)
    paths = {str(opts[role + '_path']): opts.get(role + '_sha256')
             for role in ('macro', 'study', 'background') if opts.get(role + '_path') is not None}
    before = snapshots(paths)
    groups, macro = go_inputs.load_inputs(opts)
    pins = {}
    if macro is not None:
        roles = {group['role'] for group in groups.values()}
        pins = ccre._pins(macro, (role + '-homologous-genes.tsv.gz' for role in roles))
        paths.update({row['path']: row['sha256'] for row in pins.values()})
    lib = library()
    go_inputs.bind_resources(opts, groups, lib.entries(), {})
    entries = {'ontology': lib.get(opts['ontology_resource'])}
    for role in ('annotation', 'mapping'):
        entries.update({f'{role}:{key}': lib.get(value) for key, value in opts.get(role + '_resources', {}).items()})
    for entry in entries.values():
        paths.update({row['path']: row['sha256'] for row in entry['files']})
    before.update(snapshots(set(paths) - before.keys()))
    sources = file_closure(paths)
    if any(paths[row['path']] not in (None, row['sha256']) for row in sources):
        raise ValueError('A selected gene source or GO reference differs from its pinned bytes.')
    if macro is not None:
        go_inputs.macro_rows(macro, groups, pins)
    parsed, indices, native, summaries, all_terms = {}, {}, {}, [], {}
    with TemporaryDirectory(prefix='.go-enrichment-', dir=root) as staging, (root / 'native.log').open('x') as log, redirect_stdout(log), ExitStack() as stack:
        dag = ontology(entries['ontology']['resource'], Path(staging))
        writers = (
            _writer(root, stack, 'go-enrichment.tsv.gz', TERM_FIELDS),
            _writer(root, stack, 'input-gene-mapping.tsv.gz', INPUT_FIELDS),
            _writer(root, stack, 'effective-study.tsv.gz', MEMBER_FIELDS),
            _writer(root, stack, 'effective-background.tsv.gz', MEMBER_FIELDS),
            _writer(root, stack, 'go-term-genes.tsv.gz', ('group', 'species', 'go_id', 'gene_id', 'in_study')),
        )
        for name, group in groups.items():
            cancellation_checkpoint()
            taxon, ns = refs.taxonomy(group['species']), group['identifier_namespace']
            if taxon not in parsed:
                resource = entries[f'annotation:{taxon}']['resource']
                association, coverage = annotations(resource, dag, Path(staging))
                parsed[taxon] = association, coverage, resource['namespace']
            background_ns = (group.get('background') or {}).get('identifier_namespace')
            for identifier_namespace in dict.fromkeys((ns, background_ns)):
                key = f'{taxon}:{identifier_namespace}'
                mapping_key = 'mapping:' + key
                if mapping_key in entries and key not in indices:
                    indices[key] = refs.mapping(entries[mapping_key]['resource'], identifier_namespace)
            summary, rows = _group(name, group, dict(opts, dag=dag), parsed[taxon], indices, native, log, writers)
            all_terms[name] = rows
            summary['leading_enriched_terms'] = [
                {key: row[key] for key in ('go_id', 'name', 'namespace', 'study_count', 'adjusted_p_value', 'fold_enrichment')}
                for row in go_figures.leading(rows, 'adjusted_p_value', 5)
            ]
            summaries.append(summary)
    go_figures.render(root, all_terms, summaries, opts['ranking_metric'], opts['top_terms'])
    unchanged(before)
    lineage = {}
    if macro is not None:
        lineage = dict(source=dict(path=opts['macro_path'], sha256=opts['macro_sha256']),
            grouping_field=macro['provenance'].get('grouping_field', 'louvain'),
            landscape=macro['provenance']['parent'], upstream_resources=macro['provenance']['resources'],
            selections={name: {key: group[key] for key in ('clusters', 'directions', 'assembly', 'role', 'input_column')}
                        for name, group in groups.items()})
    group_inputs = {}
    for name, group in groups.items():
        def input_identity(data):
            return {key: data[key] for key in ('species', 'identifier_namespace', 'input_format', 'input_column', 'group_column')
                    if key in data}
        background = group['background']
        group_inputs[name] = dict(study=input_identity(group), background=input_identity(background) if background is not None else None)
    provenance = dict(resources=entries, macro_lineage=lineage, group_inputs=group_inputs,
        software={name: version(name) for name in ('goatools', 'scipy', 'statsmodels', 'matplotlib')},
        ontology_release=dag.data_version)
    parameters = {key: value for key, value in opts.items() if key not in ('genes', 'gene_sets', 'background')}
    parameters.update(method='classic', fisher_alternative='two-sided', correction='fdr_bh')
    output = dict(status='success', n_groups=len(groups), tested_terms=sum(group['tested_terms'] for group in summaries),
                  go_groups=[{k: v for k, v in group.items() if k != 'outside_background_genes'} for group in summaries],
                  correction_scope=CORRECTION_SCOPE, runtime_seconds=time.monotonic() - start)
    write(root / 'metrics.json', dict(summary=summaries, parameters=parameters, provenance=provenance,
        correction_scope=CORRECTION_SCOPE, comparison='Exact GO IDs; independent tests for each group and species.'))
    return _publish(root, args, identity, parameters, provenance, sources, output)


def _publish(root, args, identity, parameters, provenance, sources, output):
    manifest = dict(arguments=args, parameters=parameters, provenance=provenance, sources=sources,
        execution_identity=identity, contract=CONTRACT, profile=PROFILE, native_completion='succeeded', result=output)
    manifest['files'] = file_closure(root / name for name in publication_files(manifest))
    path = root / 'manifest.json'
    return result(manifest, path, write(path, manifest))


def _replot(args, opts, root, identity, start):
    from . import go_figures

    parent = dict(path=opts['plot_source_path'], sha256=opts['plot_source_sha256'])
    saved, _ = load(parent['path'], parent['sha256'])
    ignored = PLOT_SOURCE | PLOT_PARAMETERS | {'output_dir'}
    requested = {key: value for key, value in args.items() if key not in ignored}
    original = {key: value for key, value in saved['arguments'].items() if key not in ignored}
    if requested != original:
        raise ValueError('The accepted GO enrichment differs in a scientific input or parameter.')
    pins = {Path(row['path']).name: row for row in saved['files']}
    required = {name: pins[name] for name in FILES}
    paths = [parent['path'], *(row['path'] for row in required.values())]
    before = snapshots(paths)
    sources = file_closure(paths)
    if sources != sorted([*required.values(), {**parent, 'size_bytes': Path(parent['path']).stat().st_size}],
                         key=lambda row: row['path']):
        raise ValueError('An accepted GO publication file changed.')
    report = read(pins['metrics.json']['path'], pins['metrics.json']['sha256'])
    for name, pin in required.items():
        if name != 'metrics.json':
            shutil.copyfile(pin['path'], root / name)
    groups = report['summary']
    rows = {group['name']: [] for group in groups}
    with refs.open_text(root / 'go-enrichment.tsv.gz') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            fields = ('raw_p_value', 'adjusted_p_value', 'fold_enrichment')
            rows[row['group']].append({**row, **{key: float(row[key]) for key in fields},
                'study_count': int(row['study_count']), 'significant': row['significant'] == 'True'})
    go_figures.render(root, rows, groups, opts['ranking_metric'], opts['top_terms'])
    unchanged(before)
    parameters = dict(saved['parameters'], **{key: opts[key] for key in PLOT_PARAMETERS})
    provenance = dict(saved['provenance'], reused_enrichment=parent)
    write(root / 'metrics.json', dict(report, provenance=provenance, parameters=parameters))
    output = dict(saved['result'], runtime_seconds=time.monotonic() - start)
    return _publish(root, args, identity, parameters, provenance, sources, output)
