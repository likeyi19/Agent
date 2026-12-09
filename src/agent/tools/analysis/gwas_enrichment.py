"""Composite research operation for original-interval GWAS enrichment."""
from collections import defaultdict
from contextlib import ExitStack
from itertools import chain
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic
import csv
import gzip
import json
import re

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._cancellation import cancellation_checkpoint
from agent.tools._file_identity import file_closure, snapshots, unchanged
from agent.tools._native_process import call
from . import ccre_annotations, gwas_figures, gwas_inputs, gwas_statistics as statistics
from .native_publication import NativePublication
from .sequence_prediction import read, write

TOOL = 'analyze_gwas_enrichment'
KIND = 'gwas_enrichment'
CONTRACT = KIND + '.v1'
VERIFIER = {'id': 'agent.' + KIND, 'compatibility_version': '1'}
PROFILE = digest([CONTRACT, 'original interval identities', 'bedtools', 'numpy.PCG64.hypergeometric', 'fdr_bh'])
PLOT_PARAMETERS = frozenset(('significance_measure', 'figure_page'))
PLOT_SOURCE = frozenset(('plot_source_path', 'plot_source_sha256'))
FACT_FIELDS = ('status', 'n_tests', 'n_valid_tests', 'summary')
RESULT_FIELDS = dict(status=(str,), n_tests=(int,), n_valid_tests=(int,), summary=(dict,), runtime_seconds=(float,),
    manifest_path=(str,), manifest_sha256=(str,), table_path=(str,), table_sha256=(str,))
FIGURES = tuple((stem + '.png', title) for stem, title in gwas_figures.PLOTS.items())
DELIVERY_FILES = {
    'gwas-enrichment.tsv.gz': ('Complete GWAS enrichment statistics', 'application/gzip'),
    'gwas-random-counts.tsv.gz': ('All actual random overlap counts per test', 'application/gzip'),
    'gwas-members.tsv.gz': ('Target and reference interval identities and coordinates', 'application/gzip'),
    'gwas-loci.tsv.gz': ('Distinct mapped trait-associated loci', 'application/gzip'),
    'gwas-variant-evidence.tsv.gz': ('Original association or input records and mapping status', 'application/gzip'),
    'gwas-overlaps.tsv.gz': ('Detailed native interval-to-SNP overlaps', 'application/gzip'),
    'gwas-statistics.json': ('Exact statistics, test family and scientific provenance', 'application/json'),
    **{stem + suffix: (label, mime) for stem, label in gwas_figures.PLOTS.items()
       for suffix, mime in (('.png', 'image/png'), ('.pdf', 'application/pdf'))},
}
SCIENCE_FILES = tuple(name for name in DELIVERY_FILES if not name.endswith(('.png', '.pdf')))
TABLE_FIELDS = ('test_id', 'population_id', 'projection_id', 'population_label', 'background_id',
    'species', 'assembly', 'trait_id', 'trait_label', 'N', 'K', 'n', 'O', 'B', 'expected', 'fold_enrichment',
    'fold_status', 'empirical_p', 'bh_p', 'statistical_status', 'stream_id', 'bh_family_id', 'bh_family_size',
    'target_overlap_source')


def delivery_file_definition(name):
    match = re.fullmatch(r'gwas-random-overlaps-([2-4])\.(png|pdf)', name)
    if match:
        return ('Random overlap counts and observed overlap · ' + match[1],
                'image/png' if match[2] == 'png' else 'application/pdf')
    return DELIVERY_FILES.get(name)


def publication_files(value):
    names = value['output_files']
    if len(names) != len(set(names)) or not set(DELIVERY_FILES) <= set(names) or any(
            delivery_file_definition(name) is None for name in names):
        raise ValueError('Invalid GWAS publication file membership.')
    return names


def delivery_files(value):
    return {name: delivery_file_definition(name) for name in publication_files(value)}


def arguments(values):
    return _serialize({key: str(value) if isinstance(value, Path) else value for key, value in values.items()})


publication = NativePublication(tool=TOOL, kind=KIND, contract=CONTRACT, profile=PROFILE, verifier=VERIFIER,
    files=publication_files, arguments=arguments, outputs={'table': 'gwas-enrichment.tsv.gz'})
load, result, verify_result = publication.load, publication.result, publication.verify_result


def analyze_gwas_enrichment(output_dir, *, target_path=None, target_sha256=None, background_path=None,
        background_sha256=None, snps_path=None, snps_sha256=None, landscape_path=None, landscape_sha256=None,
        plot_source_path=None, plot_source_sha256=None, species=None, assembly=None, coordinate_system=None,
        input_options=None, source_declarations=None, target_groups=None, landscape_populations=None, population_pools=None,
        population_ids=None, catalog_resource=None, catalog_traits=None, ontology_scope=None, association_p_max=None,
        catalog_binding=None, association_selections=None,
        trait_bindings=None, trait_unions=None, chain_resources=None, seed=None, permutations=None,
        significance_measure=None, figure_page=None):
    return execute({key: value for key, value in locals().items() if value is not None})


def execute(values, execution_identity=None):
    args = arguments(values)
    return call('gwas_enrichment', dict(values=args, execution_identity=execution_identity),
                lambda: _execute(args, execution_identity))


def writer(root, stack, name, header):
    stream = stack.enter_context(gzip.open(root / name, 'wt', encoding='utf-8', newline=''))
    table = csv.writer(stream, delimiter='\t', lineterminator='\n')
    table.writerow(header)
    return table


def publish(root, args, identity, start, parameters, sources, scientific, pages):
    rows = scientific['tests']
    n_valid = scientific['correction']['size']
    value = dict(arguments=args, parameters=parameters, provenance=scientific['provenance'], sources=sources,
        execution_identity=identity, contract=CONTRACT, profile=PROFILE, native_completion='succeeded',
        output_files=sorted(path.name for path in root.iterdir() if delivery_file_definition(path.name)),
        result=dict(status='success' if n_valid else 'no_valid_tests', n_tests=len(rows), n_valid_tests=n_valid,
                    runtime_seconds=monotonic() - start, summary=dict(tests=rows[:24],
                        additional_tests=max(0, len(rows) - 24), figure_pages=pages,
                        correction_family_size=n_valid, method='Empirical upper-tail hypergeometric resampling')))
    value['files'] = file_closure(root / name for name in publication_files(value))
    path = root / 'manifest.json'
    return result(value, path, write(path, value))


def replot(root, args, identity, start, options):
    path, sha = args['plot_source_path'], args['plot_source_sha256']
    saved, _ = load(path, sha)
    scientific_arguments = set(args) - {'output_dir', *PLOT_SOURCE, *PLOT_PARAMETERS}
    if scientific_arguments and any(args[key] != saved['arguments'].get(key) for key in scientific_arguments):
        raise ValueError('A figure-only edit cannot change the original scientific arguments.')
    required = {Path(pin['path']).name: pin for pin in saved['files'] if Path(pin['path']).name in SCIENCE_FILES}
    before = snapshots([path, *(pin['path'] for pin in required.values())])
    sources = file_closure(before)
    expected = {pin['path']: pin['sha256'] for pin in required.values()}
    expected[path] = sha
    if any(expected[pin['path']] != pin['sha256'] for pin in sources):
        raise ValueError('The accepted statistical artifacts changed.')
    for name, pin in required.items():
        copyfile(pin['path'], root / name)
    scientific = read(root / 'gwas-statistics.json', required['gwas-statistics.json']['sha256'])
    draws = defaultdict(list)
    with gzip.open(root / 'gwas-random-counts.tsv.gz', 'rt', encoding='utf-8') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            draws[row['test_id']].append(int(row['overlap_count']))
    effective = {key: options[key] if key in args else saved['parameters'][key] for key in PLOT_PARAMETERS}
    pages = gwas_figures.render(root, scientific['tests'], draws, **effective)
    parameters = dict(saved['parameters'], **effective)
    scientific['provenance'] = dict(scientific['provenance'], reused_statistics=dict(path=path, sha256=sha))
    unchanged(before)
    return publish(root, args, identity, start, parameters, sources, scientific, pages)


def measurement_inputs(args):
    if set(args.get('input_options', {})) - set(gwas_inputs.ROLES):
        raise ValueError('Coordinate options address target, background or snps.')
    pins = {role: pin for role in gwas_inputs.ROLES if (pin := gwas_inputs.source_info(args, role))}
    reference = defaultdict(list)
    if 'background' in pins:
        for row in gwas_inputs.read_populations(args, 'background', pins['background']):
            reference[row['scope']].append(row)
    sources = list(pins.values())
    populations = []
    if args.get('landscape_path'):
        if 'target' in pins:
            raise ValueError('Select a single target source: a landscape or a supplied interval file.')
        selected, lineage = gwas_inputs.member_selections(args)
        sources.extend(lineage)
        for row in selected:
            for part in row['projections'].values():
                default_background = part.pop('background')
                background = resolve_background(reference, part['scope'], optional=True) if 'background' in pins else default_background
                label = row['label'] if row['species'] else row['label'] + ' · ' + part['species']
                populations.append(dict(part, population_id=row['id'], label=label, background=background,
                    category=row['category'], cluster=row['cluster'], default_background='background' not in pins))
    else:
        if 'target' not in pins or 'background' not in pins:
            raise ValueError('Standalone enrichment requires target and explicit reference interval populations.')
        for row in gwas_inputs.target_populations(args, pins['target']):
            populations.append(dict(row, population_id=row['id'],
                background=resolve_background(reference, row['scope']), default_background=False))
    if not populations:
        raise ValueError('No exact target populations were selected.')
    traits, evidence = gwas_inputs.read_user_traits(args, pins['snps']) if 'snps' in pins else ([], [])
    bindings = args.get('catalog_binding') or {}
    if bindings.get('catalog_resource') and bindings.get('catalog_traits'):
        bindings = {bindings['catalog_resource']: bindings['catalog_traits']}
    if not bindings and (args.get('catalog_traits') or args.get('catalog_resource') or args.get('association_selections')):
        resolved = dict(args)
        gwas_inputs.prepare_catalog(resolved, gwas_inputs.population_scope_groups(populations),
                                    {trait['scope'] for trait in traits})
        bindings = resolved.get('catalog_binding', {})
    from .gwas_catalog import bind_traits, entry_for, read_catalog_traits
    for identity, selections in bindings.items():
        entry = entry_for(identity)
        selections = bind_traits(entry, selections)
        catalog_traits, catalog_evidence, catalog_sources = read_catalog_traits(entry, selections, args.get('association_p_max'))
        traits.extend(catalog_traits)
        sources.extend(catalog_sources)
        evidence = chain(evidence, catalog_evidence)
    if not bindings and args.get('association_p_max') is not None:
        raise ValueError('An association P-value filter applies to indexed Catalog associations only.')
    if not traits:
        raise ValueError('Select actual Catalog traits or supply a trait-associated SNP file.')
    if args.get('chain_resources'):
        from .gwas_coordinates import project
        traits, mapping_evidence, mapping_sources = project(populations, traits, args['chain_resources'])
        evidence = chain(evidence, mapping_evidence)
        sources.extend(mapping_sources)
    populations = assemble_groups(populations, args.get('population_pools'), trait_mode=False)
    traits = assemble_groups(traits, args.get('trait_unions'), trait_mode=True)
    return populations, traits, evidence, sources


def resolve_background(reference, scope, *, optional=False):
    choices = reference.get(scope, ())
    if optional and not choices:
        return None
    if len(choices) != 1:
        raise ValueError('Each target projection requires one background in its own declared coordinate scope.')
    return choices[0]


def assemble_groups(rows, declarations, *, trait_mode):
    if not declarations:
        return rows
    combined, consumed = [], set()
    for label, members in sorted(declarations.items()):
        if not label.strip() or not isinstance(members, (list, tuple)) or len(members) < 2 or not all(
                isinstance(key, str) and key.strip() for key in members) or len(set(members)) != len(members):
            raise ValueError('Each explicit pool or union needs a label and at least two distinct selected identities.')
        selected = []
        for key in members:
            candidates = [row for row in rows if key in (row['id'], row.get('population_id'), row['label'])]
            if len(candidates) != 1:
                raise ValueError('Each pool or union member must name a unique exact selected projection or trait.')
            selected.append(candidates[0])
        keys = sorted(row['id'] for row in selected)
        if len(set(keys)) != len(keys) or len({row['scope'] for row in selected}) != 1:
            raise ValueError('Pools and unions cannot repeat identities or mix coordinate scopes.')
        consumed.update(keys)
        identity = digest(['gwas-trait-union-v1' if trait_mode else 'gwas-population-pool-v1', keys])
        base = dict(id=identity, scope=selected[0]['scope'], label=label, component_ids=keys)
        if trait_mode:
            combined.append(dict(base, loci=set().union(*(row['loci'] for row in selected))))
            continue
        backgrounds = [row['background'] for row in selected]
        if any(background is None for background in backgrounds) or len({row['id'] for row in backgrounds}) != 1:
            raise ValueError('An explicit population pool needs the same reference for every member.')
        intervals = {}
        for population in selected:
            for record in population['rows']:
                if intervals.setdefault(record[3], record) != record:
                    raise ValueError('The same original interval identity disagrees across pooled populations.')
        combined.append(dict(base, population_id=identity, rows=list(intervals.values()), background=backgrounds[0],
                             default_background=all(row['default_background'] for row in selected)))
    if len({row['id'] for row in combined}) != len(combined):
        raise ValueError('The same membership cannot define multiple pools or unions.')
    return [*(row for row in rows if row['id'] not in consumed), *combined]


def tests_for(populations, traits, bindings):
    available = {row['id'] for row in populations} | {row['population_id'] for row in populations}
    if set(bindings) - available:
        raise ValueError('Population/trait correspondence must use a selected scientific population identity.')
    planned, missing, used = [], [], set()
    for population in populations:
        selected = bindings.get(population['id'], bindings.get(population['population_id']))
        if selected is not None and (not isinstance(selected, (list, tuple)) or not selected or
                                     set(selected) - {trait['id'] for trait in traits}):
            raise ValueError('Trait correspondence must use exact selected trait identities.')
        matches = [trait for trait in traits if trait['scope'] == population['scope'] and (
            selected is None or trait['id'] in selected)]
        if not matches:
            missing.append(population)
        for trait in matches:
            if population['background'] is None:
                raise ValueError('Supply a reference population in the selected projection coordinate scope.')
            planned.append((population, trait))
            used.add(trait['id'])
    present = {population['population_id'] for population, _ in planned}
    if any(population['population_id'] not in present or population.get('category') != 'shared'
           and population.get('category') != 'all' for population in missing):
        raise ValueError('Every selected population needs compatible trait-associated variants in its genomic coordinate scope.')
    if used != {trait['id'] for trait in traits}:
        raise ValueError('A selected trait has no compatible selected target population.')
    return planned


def _execute(args, identity):
    import numpy as np
    import statsmodels

    start = monotonic()
    root = Path(args['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    opts = dict(significance_measure=args.get('significance_measure', 'raw'), figure_page=args.get('figure_page', 1))
    if opts['significance_measure'] not in ('raw', 'bh') or type(opts['figure_page']) is not int:
        raise ValueError('Select raw or BH significance and an integer figure page.')
    if PLOT_SOURCE & args.keys():
        return replot(root, args, identity, start, opts)
    parameters = dict(opts, seed=args.get('seed', 0), permutations=args.get('permutations', 1000))
    start_guard = snapshots(args[key] for key in ('target_path', 'snps_path', 'background_path', 'landscape_path')
                            if args.get(key))
    populations, traits, evidence, pins = measurement_inputs(args)
    before = snapshots(pin['path'] for pin in pins)
    sources = file_closure(before)
    expected = {pin['path']: pin['sha256'] for pin in pins}
    if any(expected[pin['path']] != pin['sha256'] for pin in sources):
        raise ValueError('A scientific input changed before overlap.')
    planned = tests_for(populations, traits, args.get('trait_bindings') or {})
    rows, draws = [], {}
    backgrounds = {population['background']['id']: population['background'] for population, _ in planned}
    targets = {population['id']: population for population, _ in planned}
    software = dict(bedtools=ccre_annotations.bedtools_version(), numpy=np.__version__, statsmodels=statsmodels.__version__)
    with ExitStack() as stack:
        stage = Path(stack.enter_context(TemporaryDirectory(prefix='.gwas-enrichment-', dir=root)))
        members = writer(root, stack, 'gwas-members.tsv.gz',
                         ('population_id', 'role', 'species', 'assembly', 'contig', 'start', 'end',
                          'interval_id', 'original_id', 'joint_token'))
        loci = writer(root, stack, 'gwas-loci.tsv.gz', ('trait_id', 'species', 'assembly', 'contig', 'start', 'end'))
        variants = writer(root, stack, 'gwas-variant-evidence.tsv.gz',
                          ('trait_id', 'source_row', 'status', 'contig', 'start', 'end', 'variant_id', 'original_evidence'))
        overlap_table = writer(root, stack, 'gwas-overlaps.tsv.gz',
                               ('population_id', 'trait_id', 'interval_id', 'contig', 'snp_start', 'snp_end'))
        random_table = writer(root, stack, 'gwas-random-counts.tsv.gz', ('test_id', 'replicate', 'overlap_count'))
        stats = writer(root, stack, 'gwas-enrichment.tsv.gz', TABLE_FIELDS)
        for role, items in (('background', backgrounds), ('target', targets)):
            for key, population in items.items():
                cancellation_checkpoint()
                member_ids = {row[3] for row in population['rows']}
                if len(member_ids) != len(population['rows']):
                    raise ValueError('A population repeats an original interval identity.')
                statistics.write_bed(stage / (key + '.bed'), (row[:4] for row in population['rows']))
                members.writerows((key, role, *population['scope'], *row) for row in population['rows'])
        for trait in traits:
            loci.writerows((trait['id'], *trait['scope'], *locus) for locus in sorted(trait['loci']))
            statistics.write_bed(stage / (trait['id'] + '.bed'), trait['loci'])
        variants.writerows((*record[:-1], json.dumps(record[-1], ensure_ascii=False)) for record in evidence)
        cache = {}

        def measure(population_id, trait_id):
            ids = set()
            for hit in statistics.overlaps(stage / (population_id + '.bed'), stage / (trait_id + '.bed'), details=True):
                ids.add(hit[3])
                overlap_table.writerow((population_id, trait_id, hit[3], *hit[4:]))
            return ids

        for population, trait in planned:
            cancellation_checkpoint()
            background = population['background']
            cache_key = background['id'], trait['id']
            if cache_key not in cache:
                cache[cache_key] = measure(*cache_key)
            background_hits = cache[cache_key]
            if population['default_background']:
                observed = sum(row[3] in background_hits for row in population['rows'])
                measured_in = background['id']
            else:
                observed = len(measure(population['id'], trait['id']))
                measured_in = population['id']
            test_id = digest([population['id'], background['id'], trait['id']])
            estimate, values = statistics.estimate(len(background['rows']), len(background_hits),
                len(population['rows']), observed, parameters['permutations'], parameters['seed'], test_id)
            row = dict(estimate, test_id=test_id, projection_id=population['id'], population_id=population['population_id'],
                population_label=population['label'], background_id=background['id'], species=population['scope'][0],
                assembly=population['scope'][1], trait_id=trait['id'], trait_label=trait['label'],
                target_overlap_source=measured_in)
            rows.append(row)
            draws[test_id] = values
            random_table.writerows((test_id, number, count) for number, count in enumerate(values, 1))
        family = statistics.adjust(rows)
        stats.writerows(tuple(row.get(key) for key in TABLE_FIELDS) for row in rows)
    pages = gwas_figures.render(root, rows, draws, **opts)
    provenance = dict(software=software, random_generator='numpy.random.PCG64',
        seed_derivation='SHA-256 of canonical [gwas-hypergeometric-pcg64-v1, seed, test_id], as integer',
        overlap='bedtools intersect -sorted -wa -wb, binary per original interval; exact vocabulary members reuse marks',
        coordinate_system='zero_based_half_open', units='original genomic intervals',
        populations=[{key: value for key, value in row.items() if key not in ('rows', 'background')}
                     for row in populations],
        backgrounds=[{key: value for key, value in row.items() if key != 'rows'} for row in backgrounds.values()],
        traits=[dict({key: value for key, value in trait.items() if key != 'loci'}, locus_count=len(trait['loci']))
                for trait in traits])
    scientific = dict(parameters={key: value for key, value in parameters.items() if key not in PLOT_PARAMETERS},
                      tests=rows, correction=family, provenance=provenance)
    write(root / 'gwas-statistics.json', scientific)
    unchanged(before)
    unchanged(start_guard)
    return publish(root, args, identity, start, parameters, sources, scientific, pages)
