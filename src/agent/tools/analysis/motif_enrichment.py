"""Independent sequence motif analyses owned by native MEME Suite."""
from itertools import chain, combinations, product
import csv
import gzip
from pathlib import Path
import re
from shutil import copyfile
from time import monotonic

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._cancellation import cancellation_checkpoint
from agent.tools._file_identity import file_closure, snapshots, unchanged
from agent.tools._native_process import call
from . import meme_suite, motif_figures, motif_inputs, motif_resources, motif_results
from .native_publication import NativePublication
from .sequence_prediction import library, read, write

TOOL = 'analyze_motif_enrichment'
KIND = 'motif_enrichment'
CONTRACT = KIND + '.v1'
VERIFIER = {'id': 'agent.' + KIND, 'compatibility_version': '1'}
PROFILE = digest([CONTRACT, 'MEME Suite', meme_suite.VERSION, 'native DNA XSTREME and comparison'])
PLOT_PARAMETERS = frozenset(('ranking_metric', 'top_motifs'))
PLOT_SOURCE = frozenset(('plot_source_path', 'plot_source_sha256'))
FACT_FIELDS = ('status', 'n_groups', 'completed_groups', 'motif_groups', 'panel_rows', 'similarity_matches')
RESULT_FIELDS = dict(status=(str,), n_groups=(int,), completed_groups=(int,), motif_groups=(list,),
    panel_rows=(int,), similarity_matches=(int,), runtime_seconds=(float,),
    manifest_path=(str,), manifest_sha256=(str,), table_path=(str,), table_sha256=(str,),
    archive_path=(str,), archive_sha256=(str,))
TABLES = {
    'motif-enrichment.tsv.gz': ('Native motif enrichment and discovery results', motif_results.TERM_FIELDS),
    'known-motif-comparison.tsv.gz': ('Complete known-motif comparison panel', motif_results.PANEL_FIELDS),
    'tomtom-comparison.tsv.gz': ('Native Tomtom matches across groups', motif_results.TOMTOM_FIELDS),
}
PLOTS = {
    'motif-enrichment': 'Ranked motif enrichment and sequence logos',
    'motif-bilateral': 'Bilateral motif enrichment comparison',
    'motif-scatter': 'Known motif comparison scatter plot',
    'motif-heatmap': 'Known motif comparison heatmap',
    'motif-alignments': 'Native Tomtom motif alignments',
}
FIGURES = tuple((stem + '.png', title) for stem, title in PLOTS.items())
DELIVERY_FILES = {
    'motif-enrichment.tsv.gz': (TABLES['motif-enrichment.tsv.gz'][0], 'application/gzip'),
    'sequence-records.tsv.gz': ('Original sequence and genomic interval identities', 'application/gzip'),
    'native-results.zip': ('Complete native reports, sequences, matrices and assets', 'application/zip'),
    'known.meme': ('Exact known DNA motif matrices in MEME format', 'text/plain'),
    'known-motif-metadata.tsv': ('Registered motif release and transcription-factor annotations', 'text/plain'),
    'metrics.json': ('Motif analysis methods, provenance and execution', 'application/json'),
    **{stem + extension: (title, mime) for stem, title in PLOTS.items()
       for extension, mime in (('.png', 'image/png'), ('.pdf', 'application/pdf'))},
}


def delivery_file_definition(filename):
    if filename in ('known-motif-comparison.tsv.gz', 'tomtom-comparison.tsv.gz'):
        return TABLES[filename][0], 'application/gzip'
    group = re.fullmatch(r'motif-enrichment-([2-9]|[1-9][0-9]+)\.(png|pdf)', filename)
    if group:
        index, format_name = group.groups()
        return 'Ranked motif enrichment · group ' + index, {'png': 'image/png', 'pdf': 'application/pdf'}[format_name]
    return None


def delivery_files(value):
    outputs = {}
    if value['result']['n_groups'] > 1:
        for setting, file in (('compare_known', 'known-motif-comparison.tsv.gz'),
                              ('compare_de_novo', 'tomtom-comparison.tsv.gz')):
            if value['parameters'].get(setting, True):
                outputs[file] = delivery_file_definition(file)
    for file in value['output_files']:
        if file.startswith('motif-enrichment-'):
            definition = delivery_file_definition(file)
            if definition is not None:
                outputs[file] = definition
    return outputs


LIMITATIONS = ('Sequence motif enrichment and motif similarity supply sequence evidence. '
               'They do not establish experimental TF binding, activity, or functional conservation. '
               'Joint SEA and discovery-only SEA statistics retain distinct correction families. '
               'XSTREME reporting E-value is a native inclusion setting. '
               'The common SEA panel compares independent enrichment evidence descriptively.')
NATIVE_SETTINGS = {
    'shuffle_order': 'order', 'seed': 'seed', 'min_width': 'minw', 'max_width': 'maxw',
    'enrichment_evalue': 'evt', 'meme_nmotifs': 'meme-nmotifs', 'streme_nmotifs': 'streme-nmotifs',
    'meme_evalue': 'meme-evt', 'streme_evalue': 'streme-evt', 'meme_model': 'meme-mod',
}


def publication_files(value):
    names = value['output_files']
    if any(Path(name).is_absolute() or '..' in Path(name).parts for name in names):
        raise ValueError('Motif publication files escape the managed destination.')
    return names


def arguments(values):
    return _serialize({key: str(value) if isinstance(value, Path) else value for key, value in values.items()})


publication = NativePublication(tool=TOOL, kind=KIND, contract=CONTRACT, profile=PROFILE,
    verifier=VERIFIER, files=publication_files, arguments=arguments,
    outputs={'table': 'motif-enrichment.tsv.gz', 'archive': 'native-results.zip'})
load, result, verify_result = publication.load, publication.result, publication.verify_result


def analyze_motif_enrichment(output_dir, *, primary_path=None, primary_sha256=None, primary_table_path=None,
        second_path=None, second_sha256=None, second_table_path=None, control_path=None, control_sha256=None,
        control_table_path=None, landscape_path=None, landscape_sha256=None, plot_source_path=None,
        plot_source_sha256=None, species=None, assembly=None, coordinate_system=None, group_column=None,
        input_options=None, source_declarations=None, genome_resource=None, genome_resources=None, motif_collection=None, motif_collection_id=None,
        motif_clusters=None, motif_species=None, motif_category=None, pool=None, compare_known=None,
        compare_de_novo=None, tomtom_qvalue=None, ranking_metric=None, top_motifs=None, shuffle_order=None,
        seed=None, min_width=None, max_width=None, enrichment_evalue=None, meme_nmotifs=None, streme_nmotifs=None,
        meme_evalue=None, streme_evalue=None, meme_model=None, primary_groups=None,
        second_groups=None, second_group_column=None, control_group_column=None, second_coordinate_system=None,
        control_coordinate_system=None, control_bindings=None, motif_member_ids=None):
    return execute({key: value for key, value in locals().items() if value is not None})


def execute(values, execution_identity=None):
    args = arguments(values)
    return call('motif_enrichment', dict(values=args, execution_identity=execution_identity),
                lambda: _execute(args, execution_identity))


def apply_settings(args):
    metric, top = args.get('ranking_metric', 'p_value'), args.get('top_motifs', 20)
    q = args.get('tomtom_qvalue', .05)
    if metric not in motif_figures.METRICS or type(top) is not int or top < 1:
        raise ValueError('Select an available figure metric and a positive number of displayed motifs.')
    if type(q) not in (float, int) or not 0 < q <= 1:
        raise ValueError('The native Tomtom q-value threshold must be greater than zero and at most one.')
    override = {option: args[k] for k, option in NATIVE_SETTINGS.items() if k in args}
    meme_suite.settings('xstreme', override)
    effective = {name: override.get(name, default) for name, (_, default) in meme_suite.XSTREME.items()}
    if 'minw' not in override:
        effective['minw'] = min(effective['minw'], effective['maxw'])
    if 'maxw' not in override:
        effective['maxw'] = max(effective['maxw'], effective['minw'])
    if effective['order'] > 4 or effective['minw'] > effective['maxw'] or effective['evt'] <= 0:
        raise ValueError('Use native XSTREME order 0–4, ordered discovery widths and a positive E-value.')
    return dict(ranking_metric=metric, top_motifs=top, tomtom_qvalue=q,
                xstreme_arguments=override, effective_xstreme=effective)


def write_table(path, fields, rows):
    with gzip.open(path, 'wt', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read_table(path):
    with gzip.open(path, 'rt', newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def publish(args, identity, root, parameters, provenance, sources, summary, start):
    value = dict(arguments=args, parameters=parameters, provenance=provenance, sources=sources,
                 execution_identity=identity, contract=CONTRACT, profile=PROFILE,
                 native_completion='succeeded')
    value['output_files'] = sorted(str(path.relative_to(root)) for path in root.rglob('*')
                                   if not path.is_dir() and path.name != 'manifest.json')
    value['files'] = file_closure(root / name for name in publication_files(value))
    value['result'] = dict(summary, runtime_seconds=monotonic() - start)
    path = root / 'manifest.json'
    return result(value, path, write(path, value))


def _replot(args, identity, root, parameters, start):
    parent = dict(path=args['plot_source_path'], sha256=args['plot_source_sha256'])
    saved, _ = load(parent['path'], parent['sha256'])
    ignored = PLOT_SOURCE | PLOT_PARAMETERS | {'output_dir'}
    if ({k: v for k, v in args.items() if k not in ignored}
            != {k: v for k, v in saved['arguments'].items() if k not in ignored}):
        raise ValueError('The accepted motif result used different scientific inputs or settings.')
    parent_root = Path(parent['path']).parent
    required = {str(Path(pin['path']).relative_to(parent_root)): pin for pin in saved['files']
                if not Path(pin['path']).name.startswith('motif-') or Path(pin['path']).suffix not in ('.pdf', '.png')
                or Path(pin['path']).parent != parent_root}
    before = snapshots([parent['path'], *(pin['path'] for pin in required.values())])
    pins = file_closure(before)
    if any(row['sha256'] != (parent['sha256'] if row['path'] == parent['path']
           else required[str(Path(row['path']).relative_to(parent_root))]['sha256']) for row in pins):
        raise ValueError('An accepted motif scientific file changed.')
    for name, pin in required.items():
        if name == 'metrics.json':
            continue
        destination = root / name
        destination.parent.mkdir(exist_ok=True, parents=True)
        copyfile(pin['path'], destination)
    report = read(parent_root / 'metrics.json', required['metrics.json']['sha256'])
    provenance = dict(saved['provenance'], reused_motif_analysis=parent)
    actual = dict(saved['parameters'], **{key: parameters[key] for key in PLOT_PARAMETERS})
    render(root, report['groups'], *(read_table(root / file) for file in TABLES), actual)
    write(root / 'metrics.json', dict(report, provenance=provenance, parameters=actual))
    unchanged(before)
    summary = {key: value for key, value in saved['result'].items() if key != 'runtime_seconds'}
    return publish(args, identity, root, actual, provenance, pins, summary, start)


def render(root, groups, terms, panel, matches, parameters):
    axes = {group.get('population_id', group['directory']): group['name'] for group in groups}
    if any('population_id' not in row for row in chain(terms, panel)):
        # Older accepted tables recorded their original distinct group labels.
        # This is a read-only presentation index, not a new scientific binding.
        historical = {name: identity for identity, name in axes.items()}
        terms = [row if 'population_id' in row else dict(row, population_id=historical[row['group']]) for row in terms]
        panel = [row if 'population_id' in row else dict(row, population_id=historical[row['group']]) for row in panel]
    motif_figures.figures(root, axes, terms, panel, matches, metric=parameters['ranking_metric'],
        top=parameters['top_motifs'], threshold=parameters['effective_xstreme']['evt'])


def run_group(bin_dir, root, group, control, parameters, known):
    directory = group['directory']
    summary = {k: v for k, v in group.items() if k not in ('directory', 'filename', 'source_grouped')}
    summary.update(directory=directory.name, status='pending',
                   control='supplied' if control is not None else 'native_shuffle')
    if group['invalid_coordinates'] or group['unresolved_contigs']:
        summary.update(status='invalid_intervals')
        return summary, [], {}
    if group['sequences'] == 0:
        summary.update(status='empty_primary')
        return summary, [], {}
    inputs = dict(p=group['filename'], m='motif-panel.meme')
    copyfile(root / 'known.meme', directory / inputs['m'])
    if control is not None:
        summary['control_input'] = {k: v for k, v in control.items() if k not in ('directory', 'source_grouped')}
        if not control['sequences'] or control['invalid_coordinates'] or control['unresolved_contigs']:
            summary.update(status='invalid_or_unbound_control')
            return summary, [], {}
        inputs['n'] = control['filename']
        copyfile(control['directory'] / inputs['n'], directory / inputs['n'])
    receipt = meme_suite.invoke(bin_dir, 'xstreme', directory, inputs, parameters['xstreme_arguments'], output='xstreme')
    native_status, report = meme_suite.observe_xstreme(directory / 'xstreme', receipt, parameters['xstreme_arguments'])
    receipt['native_execution'] = native_status['status']
    summary.update(xstreme=receipt, native_status=native_status)
    if report is None:
        summary['status'] = 'native_failed' if receipt['return_code'] else 'partial_native_result'
        return summary, [], {}
    diagnostics = native_status['diagnostics']
    terms, discovered = motif_results.enrich(group, root, directory, known, report, diagnostics)
    if diagnostics and native_status['status'] == 'succeeded':
        native_status['status'] = receipt['native_execution'] = 'partial'
    summary.update(status={'succeeded': 'completed', 'partial': 'partial_native_result', 'failed': 'native_failed'}
                          [native_status['status']], component_failures=native_status['component_failures'],
        native_programs=report['programs'], native_motif_counts=report.get('motif_count'),
        native_primary=report.get('sequence_db'), native_control=report.get('neg_sequence_db'),
        reported_motifs=sum(bool(row['xstreme_rank']) for row in terms),
        discovered_motifs=sum(map(len, discovered.values())))
    return summary, terms, discovered


def compare_panel(bin_dir, root, group, known, parameters):
    directory = root / group['directory']
    order = parameters['effective_xstreme']['order']
    seed = parameters['effective_xstreme']['seed']
    panel = 'motif-panel.meme' if (directory / 'motif-panel.meme').is_file() else 'known.meme'
    inputs = dict(p='primary.fasta', m=panel, bfile='xstreme/background')
    if group['control'] == 'supplied':
        inputs['n'] = 'control.fasta'
    receipt = meme_suite.invoke(bin_dir, 'sea', directory, inputs,
        {'pvalue': True, 'thresh': 1, 'order': order, 'seed': seed, 'motif-pseudo': .01, 'noseqs': True},
        output='sea-panel')
    group['common_panel'] = receipt
    if receipt['return_code']:
        return []
    try:
        return motif_results.comparison(group, known, directory / 'sea-panel')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        receipt['projection_error'] = type(exc).__name__
        return []


def comparison_input(bin_dir, directory, path, motifs, destination):
    """Keep run-local matrix identities when MEME consensus IDs coincide."""
    if len({motif['id'] for motif in motifs.values()}) == len(motifs):
        copyfile(path, directory / destination)
        return {motif['id']: identity for identity, motif in motifs.items()}
    original = 'original-' + destination
    copyfile(path, directory / original)
    executable = meme_suite.utility(bin_dir, 'meme2meme')
    argv = [str(executable), '-numbers', original]
    receipt = directory / (destination + '-conversion.json')
    log = directory / (destination + '-conversion.log')
    from agent.tools._native_process import run
    status = run(argv, log, cwd=directory, environment=meme_suite.environment(bin_dir),
                 stdout_path=directory / destination)
    write(receipt, dict(argv=argv, return_code=status))
    if status:
        raise ValueError('Native meme2meme could not assign distinct comparison identifiers.')
    converted = meme_suite.matrices(directory / destination)
    if len(converted) != len(motifs) or any(converted_row['matrix'] != original_row['matrix']
            for converted_row, original_row in zip(converted.values(), motifs.values())):
        raise ValueError('Native comparison representation changed an original motif matrix.')
    return dict(zip(converted, motifs))


def compare_discovery(bin_dir, root, group_sources, q):
    matches, receipts = [], []
    for ((query, query_sources), (target, target_sources)) in combinations(group_sources, 2):
        for qsource, tsource in product(query_sources, target_sources):
            if not query_sources[qsource] or not target_sources[tsource]:
                continue
            cancellation_checkpoint()
            directory = root / ('tomtom-' + str(len(receipts) + 1))
            directory.mkdir()
            query_ids = comparison_input(bin_dir, directory,
                root / query['directory'] / 'xstreme' / motif_results.DISCOVERY[qsource], query_sources[qsource], 'query.meme')
            target_ids = comparison_input(bin_dir, directory,
                root / target['directory'] / 'xstreme' / motif_results.DISCOVERY[tsource], target_sources[tsource], 'target.meme')
            receipt = meme_suite.invoke(bin_dir, 'tomtom', directory,
                dict(query='query.meme', target='target.meme'), dict(thresh=q, png=True), output='tomtom')
            receipts.append(dict(receipt, query_group=query['name'], target_group=target['name'],
                                 query_population_id=query['population_id'], target_population_id=target['population_id'],
                                 query_source=qsource, target_source=tsource,
                                 query_matrix_identities=query_ids, target_matrix_identities=target_ids))
            if receipt['return_code'] == 0:
                matches.extend(motif_results.tomtom(query, target, (query['directory'], qsource),
                    (target['directory'], tsource), directory / 'tomtom', root, q, query_ids, target_ids))
    return matches, receipts


def _execute(args, identity):
    start = monotonic()
    root = Path(args['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Select an empty scientific result directory.')
    parameters = apply_settings(args)
    if args.get('plot_source_path'):
        return _replot(args, identity, root, parameters, start)
    lib = library()
    entries = lib.entries()
    sources = list(motif_inputs.independent(args))
    parent = None
    if args.get('landscape_path'):
        if any(source.role != 'control' for source in sources):
            raise ValueError('Select either independent primary sets or a landscape publication.')
        selected_sources, parent = motif_inputs.landscape(args, entries)
        sources.extend(selected_sources)
    if not any(source.role != 'control' for source in sources):
        raise ValueError('Select primary sequences or the exact accepted regulatory interval population.')
    pins = motif_inputs.identities(sources)
    bound = dict(args)
    observations, control_bindings = motif_inputs.populations(bound, sources, entries)
    genomes, motif_collection = motif_inputs.bind_resources(bound, sources, entries, {}, observations=observations)
    for entry in genomes.values():
        lib.check(entry)
    pins.extend(pin for entry in (*genomes.values(), motif_collection) for pin in entry['files'])
    if parent is not None:
        pin, = file_closure([parent['path']])
        if pin['sha256'] != parent['sha256']:
            raise ValueError('Selected landscape identity changed.')
        pins.append(pin)
    pins = sorted({row['path']: row for row in pins}.values(), key=lambda row: row['path'])
    before = snapshots(pin['path'] for pin in pins)
    bin_dir = meme_suite.runtime()
    versions = meme_suite.versions(bin_dir, root)
    conversion = motif_resources.prepare(lib, motif_collection, bin_dir, root)
    copyfile(motif_collection['resource']['metadata']['path'], root / 'known-motif-metadata.tsv')
    known = meme_suite.matrices(root / 'known.meme')
    groups, controls, extraction_seconds = motif_inputs.prepare_sequences(
        bound, sources, genomes, entries, root, observations=observations)
    summaries, terms, panel, discovery = [], [], [], []
    explicit_control = any(source.role == 'control' for source in sources)
    for population_id, group in groups.items():
        cancellation_checkpoint()
        selected_control = control_bindings[population_id] if explicit_control else motif_inputs.SHUFFLE
        control = None if selected_control == motif_inputs.SHUFFLE else controls[selected_control]
        summary, group_terms, found = run_group(bin_dir, root, group, control, parameters, known)
        summaries.append(summary)
        terms.extend(group_terms)
        discovery.append((summary, found))
    if args.get('compare_known', True) and len(groups) > 1:
        for group in summaries:
            evaluated = []
            if group['status'] in ('completed', 'partial_native_result'):
                if (root / group['directory'] / 'xstreme' / 'background').is_file():
                    evaluated = compare_panel(bin_dir, root, group, known, parameters)
                else:
                    group['common_panel'] = {'projection_error': 'Native background unavailable'}
            panel.extend(evaluated or [dict(**motif_results.population_fields(group), source='known',
                motif_id=identifier, accession=identifier, name=matrix['name'], width=matrix['width'],
                matrix_file='known.meme', evaluated=False) for identifier, matrix in known.items()])
    matches, comparisons = (compare_discovery(bin_dir, root, discovery, parameters['tomtom_qvalue'])
                            if args.get('compare_de_novo', True) else ([], []))
    for (filename, (_, fields)), rows in zip(TABLES.items(), (terms, panel, matches)):
        write_table(root / filename, fields, rows)
    figure_start = monotonic()
    render(root, summaries, terms, panel, matches, parameters)
    figure_seconds = monotonic() - figure_start
    archive_start = monotonic()
    members = sorted(path for path in root.rglob('*') if path.is_file()
                     and (path.parent != root or path.suffix not in ('.png', '.pdf')))
    meme_suite.archive(root / 'native-results.zip', root, members)
    archive_seconds = monotonic() - archive_start
    unchanged(before)
    provenance = dict(software=versions, conversion=conversion, parent=parent, genome_resources=genomes,
                      motif_collection=motif_collection, control_bindings=control_bindings)
    measurements = dict(sequence_preparation_seconds=extraction_seconds, figures_seconds=figure_seconds,
        archive_seconds=archive_seconds, uncompressed_bytes=sum(path.stat().st_size for path in members),
        archive_bytes=(root / 'native-results.zip').stat().st_size)
    complete = sum(row['status'] == 'completed' for row in summaries)
    partial_comparison = any(row.get('common_panel', {}).get('return_code')
                             or row.get('common_panel', {}).get('projection_error') for row in summaries) or any(
        row['return_code'] for row in comparisons)
    status = ('success' if complete == len(groups) and groups and not partial_comparison else
              'partial' if any(row['status'] in ('completed', 'partial_native_result') for row in summaries) else
              'native_failed' if any(row.get('xstreme') for row in summaries) else 'no_analyzable_groups')
    parameters.update(pool=bool(args.get('pool')), compare_known=args.get('compare_known', True),
        compare_de_novo=args.get('compare_de_novo', True), alphabet='DNA',
        background_mode=next(iter({row['control'] for row in summaries}), 'native_shuffle')
        if len({row['control'] for row in summaries}) < 2 else 'mixed')
    write(root / 'metrics.json', dict(status=status, groups=summaries, parameters=parameters, provenance=provenance,
        timings=measurements, comparisons=comparisons, limitations=LIMITATIONS,
        known_comparison_method='Separate common-panel SEA, P-value threshold 1, with matching XSTREME order, seed, '
        'background and supplied controls. When no control was supplied, SEA performs its native shuffle from the '
        'same primary input. Native XSTREME does not publish generated control FASTA in this version.'))
    previews, discovery_examples = {}, {}
    ordered = sorted((row for row in terms if row.get('p_value')),
                     key=lambda row: (row['population_id'], int(row.get('xstreme_rank') or 0), row['motif_identity']))
    for row in ordered:
        if row.get('xstreme_rank'):
            preview = previews.setdefault(row['population_id'], [])
        elif row.get('sea_family') == 'discovered_only':
            preview = discovery_examples.setdefault(row['population_id'], [])
        else:
            continue
        if len(preview) < 3:
            preview.append({k: row.get(k) for k in ('source', 'motif_id', 'name', 'p_value', 'e_value', 'q_value',
                                                     'sea_family', 'annotation_motif')})
    collection = motif_collection['resource']
    source_lineage = None if parent is None else dict(
        sha256=parent['sha256'], grouping_field=parent['grouping_field'], grouping_type=(
            'original_louvain' if parent['grouping_field'] == 'louvain' else 'confirmed_refinement'),
        category=parent['category'])
    facts = [dict(name=row['name'], status=row['status'], species=row['species'], sequences=row['sequences'],
                  reported_motifs=row.get('reported_motifs'), discovered_motifs=row.get('discovered_motifs'),
                  top_native_motifs=previews.get(row['population_id'], []) if index < 8 else [],
                  discovery_only_examples=discovery_examples.get(row['population_id'], []) if index < 8 else [],
                  control=row['control'], population_id=row['population_id'], primary_sources=row['populations'],
                  total_bases=row['bases'], lineage=source_lineage, native_primary=row.get('native_primary'),
                  native_control=row.get('native_control'),
                  component_failures=row.get('component_failures', []),
                  disabled_components=row.get('native_status', {}).get('disabled', []),
                  native_execution=row.get('xstreme', {}).get('native_execution'),
                  control_sources=row.get('control_input', {}).get('populations', []),
                  motif_collection=dict(id=motif_collection['id'], release=collection['release']))
             for index, row in enumerate(summaries)]
    summary = dict(status=status, n_groups=len(groups), completed_groups=complete, motif_groups=facts[:50],
                   panel_rows=sum(row['evaluated'] for row in panel), similarity_matches=len(matches))
    return publish(args, identity, root, parameters, provenance, pins, summary, start)
