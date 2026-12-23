"""Publish downstream analyses of exact, accepted EpiZoo mutation scores."""

from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic
import csv
import gzip
import json
import math
import re
import shutil

from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins as file_pins, snapshots, unchanged
from agent.tools._native_process import call
from agent.tools.data.authority_context import current
from . import dna_variants
from .native_publication import NativePublication
from .sequence_prediction import library, write

PRIORITIZATION = 'analyze_variant_prioritization'
ENRICHMENT = 'analyze_driver_gene_enrichment'
DRIVER_RESOURCE = 'cosmic_gene_census'
PLOT_PARAMETERS = frozenset({'figure_limit'})
PLOT_SOURCE = ('plot_source_path', 'plot_source_sha256')
INPUT_ROLES = ('scores', 'comparison_scores')
FACT_FIELDS = ('status', 'n_evaluated', 'n_high_impact', 'n_tests', 'summary')
RESULT_FIELDS = dict(status=(str,), n_evaluated=(int,), n_high_impact=(int,), n_tests=(int,),
                     summary=(dict,), runtime_seconds=(float,), manifest_path=(str,),
                     manifest_sha256=(str,), table_path=(str,), table_sha256=(str,),
                     genes_path=(str,), genes_sha256=(str,))
SCIENCE = {
    'prioritization.tsv.gz': ('Evaluated mutation–cCRE rows with threshold and gene evidence', 'application/gzip'),
    'candidate-genes.tsv': ('Candidate gene sets by result and population', 'text/tab-separated-values'),
    'mutation-comparison.tsv.gz': ('Evaluated and high-impact mutation membership by result', 'application/gzip'),
    'candidate-comparison.tsv': ('Candidate gene membership by result', 'text/tab-separated-values'),
    'driver-tests.tsv': ('Mutation contingency tables and two-sided Fisher tests', 'text/tab-separated-values'),
    'driver-membership.tsv': ('Assigned genes and their matching COSMIC Tier 1 symbols', 'text/tab-separated-values'),
    'comparisons.json': ('Comparison controls, counts and proportions', 'application/json'),
}
FIGURE_LABELS = {
    'loa': 'Directional LoA by evaluated mutation',
    'genomic': 'Directional LoA by genomic position',
    'candidates': 'Shared and result-specific candidate proportions',
    'driver-bubbles': 'Driver enrichment by population and model',
    'driver-odds': 'Mutation-level odds ratios across models',
    'driver-loa': 'Cumulative LoA of high-impact Tier 1 hits',
}
FIGURES = tuple((name + '.png', name) for name in FIGURE_LABELS)
DELIVERY = SCIENCE | {name + '.png': (title, 'image/png') for name, title in FIGURE_LABELS.items()}
CONTROLS = ('species', 'assembly', 'reference_cells_sha256', 'measured_source_sha256',
            'population_scope', 'group_column', 'preparation', 'decoder_features',
            'genome_resource', 'seam_resource', 'seam_config', 'top_k', 'window_size',
            'eps', 'max_length', 'cell_max_length', 'batch_size', 'seed', 'use_amp', 'device')


def publication_files(value):
    names = set(value['output_files'])
    if not {'prioritization.tsv.gz', 'comparisons.json', 'candidate-genes.tsv'} <= names <= DELIVERY.keys() or len(names) != len(value['output_files']):
        raise ValueError('Invalid downstream mutation analysis publication membership.')
    if value['contract'] == OWNERS[ENRICHMENT].CONTRACT and not {'driver-tests.tsv', 'driver-membership.tsv'} <= names:
        raise ValueError('A driver enrichment publication requires statistical and membership evidence.')
    return names


def delivery_files(value):
    return {name: DELIVERY[name] for name in publication_files(value)}


def _outputs(value):
    return {'table': 'prioritization.tsv.gz', 'genes': 'candidate-genes.tsv'}


def analyze_variant_prioritization(output_dir, *, scores_path=None, scores_sha256=None,
        comparison_scores_path=None, comparison_scores_sha256=None, comparison_mode=None, populations=None, population_scope=None,
        mutation_cancers=None, stratify_mutation_cancer=False, top_fraction=0.025,
        gene_assignment=None, gene_annotation_id=None, resource_binding=None, figure_limit=25,
        plot_source_path=None, plot_source_sha256=None):
    return OWNERS[PRIORITIZATION].execute({k: v for k, v in locals().items() if v is not None})


def analyze_driver_gene_enrichment(output_dir, *, scores_path=None, scores_sha256=None,
        comparison_scores_path=None, comparison_scores_sha256=None, comparison_mode=None, populations=None, population_scope=None,
        mutation_cancers=None, stratify_mutation_cancer=False, top_fraction=0.025,
        gene_annotation_id=None, driver_census_id=None, resource_binding=None, figure_limit=25,
        plot_source_path=None, plot_source_sha256=None):
    return OWNERS[ENRICHMENT].execute({k: v for k, v in locals().items() if v is not None})


class Analysis:
    PLOT_PARAMETERS, PLOT_SOURCE, FIGURES = PLOT_PARAMETERS, PLOT_SOURCE, FIGURES
    FACT_FIELDS, RESULT_FIELDS = FACT_FIELDS, RESULT_FIELDS
    delivery_files = staticmethod(delivery_files)
    DELIVERY_FILES = DELIVERY
    arguments = staticmethod(_serialize)

    def __init__(self, function):
        self.function = function
        self.TOOL = function.__name__
        self.KIND = self.TOOL.removeprefix('analyze_')
        self.CONTRACT = self.KIND + '.v1'
        self.PROFILE = digest([self.CONTRACT, 'linear quantile on evaluated mutation–cCRE rows',
                               'PyRanges nearest gene', 'SciPy two-sided Fisher'])
        self.is_enrichment = self.TOOL == ENRICHMENT
        self.VERIFIER = dict(id='agent.' + self.KIND, compatibility_version='1')
        self.publication = NativePublication(tool=self.TOOL, kind=self.KIND, contract=self.CONTRACT,
            profile=self.PROFILE, verifier=self.VERIFIER,
            files=publication_files, arguments=_serialize, outputs=_outputs)
        self.load = self.publication.load
        self.result = self.publication.result
        self.verify_result = self.publication.verify_result

    def execute(self, values, execution_identity=None):
        args = _serialize(values)
        return call('variant_prioritization', dict(tool=self.TOOL, values=args, execution_identity=execution_identity),
                    lambda: self.run(args, execution_identity))

    def prepare(self, arguments, context):
        from agent.orchestration.scientific_inputs import (
            ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement,
        )

        args = dict(arguments)
        if args.get('plot_source_path'):
            return args
        for key in ('gene_annotation_id', 'driver_census_id', 'populations'):
            if key in context.answers.get(key, {}).get('parameter_change', {}):
                args[key] = context.answers[key]['parameter_change'][key]
        args = context.accepted_input('scores', args)
        if args.get('comparison_mode') == 'pair':
            args = context.accepted_input('comparison_scores', args)
        manifests = []
        pending = False
        for role in INPUT_ROLES:
            if not args.get(role + '_path'):
                continue
            source = context.existing(args[role + '_path'])
            if source:
                manifests.append(dna_variants.load(source.path, source.sha256)[0])
            else:
                pending = True
        offered = sorted({group for item in manifests for group in item['result']['summary']['populations']})
        if not pending and args.get('populations') is not None:
            try:
                _selection(args['populations'], offered)
            except ValueError as exc:
                raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
        if args.get('population_scope') == 'selected' and not args.get('populations') and offered:
            offers = tuple(dict(handle=group, label=group, parameter_change={'populations': group})
                           for group in offered)
            raise ScientificInputRequired(ScientificInputRequirement('populations', 'populations', 'resource',
                offers=offers, messages=('Select an observed reference population.',)), bindings=args)
        if self.is_enrichment or args.get('gene_assignment') == 'nearest' or args.get('gene_annotation_id'):
            scopes = {(v['provenance']['species'], v['provenance']['assembly']) for v in manifests}
            if scopes or args.get('gene_annotation_id') and (not self.is_enrichment or args.get('driver_census_id')):
                selected = self.resources(args, scopes)
                args['resource_binding'] = {
                    key: dict(selection=args.get(key), identity=entry['id']) for key, entry in selected.items()
                }
        return args

    def resources(self, args, scopes):
        if not (self.is_enrichment or args.get('gene_assignment') == 'nearest' or args.get('gene_annotation_id')):
            return {}
        from .gwas_inputs import scope_id

        lib = library()
        index = lib.entries()
        scopes = {scope_id(species, assembly) for species, assembly in scopes}
        if len(scopes) > 1:
            raise ValueError('Select scoring results from one compatible species and assembly for gene annotation.')
        result = {}
        for key, kind, label in (
            ('gene_annotation_id', 'gene_annotation', 'gene annotation GTF'),
            *([('driver_census_id', DRIVER_RESOURCE, 'licensed COSMIC Cancer Gene Census TSV')] if self.is_enrichment else []),
        ):
            matches = [entry for entry in index if entry['kind'] == kind and
                       (not scopes or scope_id(entry['resource']['species'],
                                                       entry['resource']['assembly']) in scopes)]
            requested = args.get(key)
            bound = (args.get('resource_binding') or {}).get(key)
            selection = dict(args)
            if bound and bound['selection'] == requested:
                identity = bound['identity']
                entry = next((row for row in matches if row['id'] == identity), None)
                if entry is None or (requested is not None and requested != identity
                                     and requested.casefold() != entry['label'].casefold()):
                    raise ValueError(f'The bound {label} is unavailable or incompatible with the selection.')
                selection[key] = identity
            elif key == 'gene_annotation_id' and not requested and len(matches) > 1:
                basic = [entry for entry in matches if entry['version'] == 'GENCODE v49 basic']
                if len(basic) == 1:
                    selection[key] = basic[0]['id']
            dna_variants._resource(selection, lib, key, matches, f'Select or install a compatible {label}.')
            result[key] = lib.get(selection[key])
        return result

    def run(self, args, identity):
        import inspect
        from .variant_prioritization_figures import render

        start = monotonic()
        bound = inspect.signature(self.function).bind(**args)
        bound.apply_defaults()
        options = bound.arguments
        root = Path(options['output_dir'])
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise ValueError('Downstream mutation analysis requires an empty result directory.')
        if options['plot_source_path']:
            return self.replot(root, args, options, identity, start)
        if not options['scores_path'] or not options['scores_sha256']:
            raise ValueError('Select an accepted mutation scoring publication with its checksum.')
        if options['population_scope'] == 'selected' and not options['populations']:
            raise ValueError('Select observed reference population labels.')
        if options['comparison_mode'] == 'pair' and not options['comparison_scores_path']:
            raise ValueError('Select a second accepted mutation scoring publication for comparison.')
        if bool(options['comparison_scores_path']) != bool(options['comparison_scores_sha256']):
            raise ValueError('The comparison result requires its publication and checksum.')
        chosen = [(options[role + '_path'], options[role + '_sha256']) for role in INPUT_ROLES
                  if options[role + '_path']]
        if len({sha for _, sha in chosen}) != len(chosen):
            raise ValueError('Select distinct mutation scoring publications for comparison.')
        sources = {}
        sets = [_read_scores(label, path, sha, sources) for label, (path, sha) in zip(('A', 'B'), chosen)]
        scopes = {(item['provenance']['species'], item['provenance']['assembly']) for item in sets}
        resources = self.resources(options, scopes)
        annotation = resources.get('gene_annotation_id')
        census = resources.get('driver_census_id')
        for entry in resources.values():
            sources.update((pin['path'], pin['sha256']) for pin in entry['files'])
        before = snapshots(sources)
        pins = file_pins(sources)
        if any(pin['sha256'] != sources[pin['path']] for pin in pins):
            raise ValueError('An accepted scoring artifact or selected resource changed.')
        result, provenance, rows, pairs = _analyze(root, options, sets, annotation, census)
        render(root, options['figure_limit'], result['summary'], rows, pairs)
        unchanged(before)
        return self.publish(root, args, identity, start, pins, result, provenance)

    def publish(self, root, args, identity, start, sources, result, provenance):
        names = sorted(p.name for p in root.iterdir() if p.name in DELIVERY)
        path = root/'manifest.json'
        sha = write(path, dict(arguments=args, execution_identity=identity, contract=self.CONTRACT,
            profile=self.PROFILE, native_completion='succeeded', sources=sources, output_files=names,
            files=file_pins(root/name for name in names), provenance=provenance,
            result=dict(result, runtime_seconds=monotonic()-start)))
        if current() is not None:
            current().register_execution(self.KIND, root, identity)
        return self.publication.verify_publication(path, expected_sha256=sha)

    def replot(self, root, args, options, identity, start):
        from .variant_prioritization_figures import render
        path, sha = options['plot_source_path'], options['plot_source_sha256']
        previous, _ = self.publication.load(path, sha)
        science_args = set(args) - {'output_dir', *PLOT_PARAMETERS, *PLOT_SOURCE}
        old_args = set(previous['arguments']) - {'output_dir', *PLOT_PARAMETERS, *PLOT_SOURCE}
        if science_args != old_args or any(args[key] != previous['arguments'][key] for key in science_args):
            raise ValueError('A figure edit must retain the accepted science parameters.')
        files = [pin for pin in previous['files'] if Path(pin['path']).name in SCIENCE]
        before = snapshots([path, *(pin['path'] for pin in files)])
        pins = file_pins(before)
        expected = {pin['path']: pin['sha256'] for pin in files} | {path: sha}
        if any(pin['sha256'] != expected[pin['path']] for pin in pins):
            raise ValueError('An accepted downstream science artifact changed.')
        for pin in files:
            shutil.copyfile(pin['path'], root/Path(pin['path']).name)
        rows = list(_table_rows(root/'prioritization.tsv.gz'))
        for row in rows:
            row['directional_loa'] = float(row['directional_loa'])
            row['threshold'] = float(row['threshold'])
            row['high_impact'] = row['high_impact'] == 'True'
            row['is_tier1'] = row['is_tier1'] == 'True' if row['is_tier1'] else None
        comparison = root/'mutation-comparison.tsv.gz'
        pairs = _table_rows(comparison) if comparison.exists() else None
        render(root, options['figure_limit'], previous['result']['summary'], rows, pairs)
        unchanged(before)
        return self.publish(root, args, identity, start, pins, previous['result'],
                            dict(previous['provenance'], figure_source_sha256=sha, figure_limit=options['figure_limit']))


OWNERS = {fn.__name__: Analysis(fn) for fn in (analyze_variant_prioritization, analyze_driver_gene_enrichment)}


def _table_rows(path):
    # IDs and population labels are exact text, even when they look numeric.
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream, delimiter='\t')


def _read_scores(label, path, sha, sources):
    import h5py

    value, _ = dna_variants.load(path, sha)
    sources[path] = sha
    files = {Path(pin['path']).name: pin for pin in value['files']}
    for name in dna_variants.REQUIRED:
        pin = files[name]
        sources[pin['path']] = pin['sha256']
    before = snapshots([path, *(files[name]['path'] for name in dna_variants.REQUIRED)])
    if any(pin['sha256'] != sources[pin['path']] for pin in file_pins(before)):
        raise ValueError('An accepted mutation scoring artifact changed.')
    with open(files['variant-evidence.json']['path'], encoding='utf-8') as source:
        evidence = json.load(source)['scored_candidates']
    with h5py.File(files['cell-effects.h5']['path'], 'r') as source:
        cells = source['cell_id'].asstr()[:]
        populations = {str(g.attrs['label']): digest(cells[g['cell_indices'][:]].tolist())
                       for g in source.get('populations', {}).values()}
    rows = []
    for row in _table_rows(files['variant-effects.tsv.gz']['path']):
        record = evidence[int(row['match']) - 1]
        if (record['ccre'] != row['ccre'] or record['input_index'] != int(row['input_index'])
                or row['population'] not in populations):
            raise ValueError('Accepted score and mutation evidence identities disagree.')
        row.update(directional_loa=float(row['directional_loa']), record=record)
        rows.append(row)
    unchanged(before)
    variant_path = value['arguments'].get('variant_path')
    variant_identity = next((pin['sha256'] for pin in value['sources'] if pin['path'] == variant_path), None)
    if not variant_path:
        variant_identity = digest(value['arguments'].get('variants'))
    return dict(label=label, sha256=sha, table_sha256=files['variant-effects.tsv.gz']['sha256'],
                rows=rows, populations=populations,
                provenance=dict(value['provenance'], matrix_semantics=value['arguments'].get('matrix_semantics')),
                variant_identity=variant_identity,
                n_input=value['result']['n_variants'], n_unscored=value['result']['n_unscored'])


def _selection(value, offered):
    if value is None:
        return set(offered)
    if isinstance(value, str):
        value = [value] if value in offered else [part.strip() for part in value.split(',')]
    if not value or set(value) - set(offered):
        raise ValueError('Use exact values from the observed populations or mutation cancer labels.')
    return set(value)


def _interval(record):
    if type(record.get('pos')) is not int or not record.get('chrom'):
        return None
    return (record.get('resolved_chrom') or record['chrom'], record['pos'] - 1,
            record.get('maf_end') or record['pos'])


def _biological_key(row, scope):
    record = row['record']
    return (scope, _interval(record), record.get('ref'), record.get('alt'),
            record.get('reference_ccre') or record['ccre'], record.get('sample'), record.get('cancer_type'),
            record.get('variant_classification'),
            digest([record['ref_sequence'], record['alt_sequence']]) if _interval(record) is None else None)


def _group_rows(sets, options):
    populations = _selection(options['populations'], {key for item in sets for key in item['populations']})
    cancer_labels = {row['record']['cancer_type'] for item in sets for row in item['rows']
                     if row['record'].get('cancer_type')}
    cancers = _selection(options['mutation_cancers'], cancer_labels) if options['mutation_cancers'] is not None else None
    grouped = {}
    for item in sets:
        groups = defaultdict(list)
        prov = item['provenance']
        for row in item['rows']:
            record = row['record']
            cancer = record.get('cancer_type')
            if row['population'] not in populations or cancers is not None and cancer not in cancers:
                continue
            key = (row['population'], (cancer or '') if options['stratify_mutation_cancer'] else None)
            row.update(result=item['label'], mutation_cancer=cancer, selection_cancer=key[1],
                       sample=record.get('sample'), variant_classification=record.get('variant_classification'),
                       source_record=record.get('source_record'), source_assembly=record.get('source_assembly'),
                       maf_end=record.get('maf_end'), interval=_interval(record),
                       biological_key=_biological_key(row, (prov['species'], prov['assembly'])))
            groups[key].append(row)
        grouped[item['label']] = groups
    return grouped


def _resource_identity(entry):
    return {key: entry[key] for key in ('id', 'label', 'version', 'provenance', 'resource')} if entry else None


def _gene_assign(rows, annotation, census):
    from epizoo.inference.variant_prioritization import (
        CGC_V103_GENCODE_V49_SYMBOLS, HUMAN_MAIN_CHROMOSOMES, nearest_genes, read_cgc_tier1,
    )

    intervals = sorted({row['interval'] for row in rows if row['interval'] is not None})
    genes = {}
    if annotation:
        human = annotation['resource']['species'].casefold() in {'human', 'homo sapiens', 'homo_sapiens', '9606'}
        # Match standard GENCODE main chromosome names to genomic contig aliases.
        queries = [(chrom if chrom.startswith('chr') else 'chr' + chrom, start, end)
                   if human else (chrom, start, end) for chrom, start, end in intervals]
        genes = dict(zip(intervals, nearest_genes(queries, annotation['resource']['file']['path'],
                                               chromosomes=HUMAN_MAIN_CHROMOSOMES if human else None)))
    members = defaultdict(dict)
    if census:
        historical = (re.search(r'\bv?103\b', census['version'], re.IGNORECASE)
                      and re.search(r'\bv?49\b', annotation['version'], re.IGNORECASE))
        aliases = CGC_V103_GENCODE_V49_SYMBOLS if historical else None
        for member in read_cgc_tier1(census['resource']['file']['path'], symbol_aliases=aliases):
            members[member['gene_name']][member['source_symbol']] = member['source_gene_id']
    for row in rows:
        gene = genes.get(row['interval'], {})
        symbol = gene.get('gene_name')
        row.update(gene_id=gene.get('gene_id'), gene_name=symbol, distance=gene.get('distance'),
                   nearest_ties=gene.get('ties', []), is_tier1=symbol in members if census else None,
                   cosmic_symbols=sorted(members.get(symbol, ())),
                   cosmic_gene_ids=sorted({gene_id for gene_id in members.get(symbol, {}).values() if gene_id}))
    return members


def _test_rows(rows, threshold, members):
    from epizoo.inference.variant_prioritization import driver_gene_enrichment

    result = driver_gene_enrichment([row['high_impact'] for row in rows], [row['gene_name'] for row in rows], members)
    odds = result['odds_ratio']
    result['odds_ratio'] = odds if math.isfinite(odds) else 'Infinity' if math.isinf(odds) else None
    return dict(result, threshold=threshold, background='remaining evaluated mutation–cCRE rows',
                alternative='two-sided', n_background=len(rows) - sum(row['high_impact'] for row in rows))


def _write_table(root, name, fields, rows):
    opener = gzip.open if name.endswith('.gz') else open
    with opener(root/name, 'wt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, delimiter='\t', fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, tuple, dict))
                             else value for key, value in row.items() if key in fields})


def _candidate_genes(rows):
    selected = {}
    for row in rows:
        if row['high_impact'] and row['gene_id']:
            key = (row['result'], row['population'], row['selection_cancer'], row['gene_id'])
            gene = selected.setdefault(key, {field: row[field] for field in
                ('result', 'population', 'selection_cancer', 'gene_id', 'gene_name', 'is_tier1', 'cosmic_symbols', 'cosmic_gene_ids')})
            gene['n_high_impact_mutations'] = gene.get('n_high_impact_mutations', 0) + 1
    return list(selected.values())


def _comparison(sets, grouped, annotated, with_drivers):
    from epizoo.inference.variant_prioritization import compare_candidate_hits

    if len(sets) < 2:
        return [], [], []
    left, right = sets
    common_input = bool(left['variant_identity'] and left['variant_identity'] == right['variant_identity'])
    a, b = (item['provenance'] for item in sets)
    differences = [key for key in CONTROLS if key not in a or key not in b or a[key] != b[key]]
    if 'matrix_semantics' in a or 'matrix_semantics' in b:
        if a.get('matrix_semantics') != b.get('matrix_semantics'):
            differences.append('matrix_semantics')
    # Historical scoring binds the same immutable ordered base resource, or
    # the exact post-trained publication for adapted single-species models.
    vocabulary = [(v.get('vocabulary_sha256'), v.get('vocabulary_filter_sha256')) for v in (a, b)]
    if not all(identity[0] for identity in vocabulary):
        vocabulary = [v.get('model_resource') or v.get('model_publication_sha256') for v in (a, b)]
    if not vocabulary[0] or vocabulary[0] != vocabulary[1]:
        differences.append('model_vocabulary')
    comparisons, mutations, genes = [], [], []
    for population_key in sorted(set(grouped['A']) | set(grouped['B']), key=str):
        pop, cancer = population_key
        rows = [grouped[label].get(population_key, ()) for label in ('A', 'B')]
        duplicate_keys = {key for branch in rows for key, n in Counter(r['biological_key'] for r in branch).items()
                          if n > 1}
        indexed = []
        for branch in rows:
            indexed.append({
                (row['biological_key'], row['input_index'] if common_input else
                 f"{row['result']}:{row['input_index']}" if row['biological_key'] in duplicate_keys else None): row
                for row in branch
            })
        first, second = indexed
        comparable = set(first) & set(second)
        context = dict(population=pop, selection_cancer=cancer)
        changes = list(differences)
        if not common_input:
            changes.append('variant_source')
        if left['populations'].get(pop) != right['populations'].get(pop) or pop not in left['populations']:
            changes.append('ordered_population_cells')
        if set(first) != set(second):
            changes.append('evaluated_mutations')
        both_evaluated = bool(first and second)
        complete = both_evaluated and len(first) == len(second) == len(comparable)
        coverage = ('complete' if complete else 'partial' if comparable else
                    'disjoint' if both_evaluated else 'missing_operand')
        comparison = dict(context, controlled=complete and not changes, differences=changes,
                          evaluation_coverage=coverage, evaluated_a=len(first), evaluated_b=len(second),
                          evaluated_shared=len(comparable),
                          high_impact_shared=sum(first[k]['high_impact'] and second[k]['high_impact'] for k in comparable)
                          if both_evaluated else None)
        for key in sorted(set(first) | set(second), key=str):
            a_row, b_row = first.get(key), second.get(key)
            row = a_row or b_row
            detail = dict(context, evaluated_a=a_row is not None, evaluated_b=b_row is not None,
                          chrom=row.get('resolved_chrom') or row.get('chrom'), pos=row.get('pos'),
                          ref=row.get('ref'), alt=row.get('alt'), ccre=row.get('ccre'), sample=row.get('sample'),
                          gene_name=row.get('gene_name'))
            for side, item in zip(('a', 'b'), (a_row, b_row)):
                for field in ('match', 'input_index', 'high_impact', 'directional_loa'):
                    detail[f'{field}_{side}'] = item[field] if item else None
            mutations.append(detail)
        for side, branch, other in zip(('a', 'b'), indexed, indexed[::-1]):
            comparison[f'high_impact_{side}_only_among_shared'] = sum(
                branch[k]['high_impact'] and not other[k]['high_impact'] for k in comparable)
            comparison[f'high_impact_{side}_unpaired'] = sum(branch[k]['high_impact'] for k in set(branch) - comparable)
        if annotated:
            for driver_only in ([False, True] if with_drivers else [False]):
                hits = [[r for r in branch if r['high_impact'] and r['gene_id']
                         and (not driver_only or r['is_tier1'])] for branch in rows]
                names = {row['gene_id']: row['gene_name'] for branch in hits for row in branch}
                scope = 'tier1' if driver_only else 'all'
                result = compare_candidate_hits(*(
                    [row['gene_id'] for row in branch] if evaluated else None
                    for branch, evaluated in zip(hits, indexed)
                ), complete_coverage=complete)
                comparison[scope] = result['counts']
                genes.extend(dict(context, **row, scope=scope, evaluation_coverage=coverage,
                                  gene_name=names[row['gene_id']]) for row in result['memberships'])
        comparisons.append(comparison)
    return comparisons, mutations, genes


def _analyze(root, options, sets, annotation, census):
    from epizoo.inference.variant_prioritization import select_high_impact

    grouped = _group_rows(sets, options)
    all_rows = [row for groups in grouped.values() for rows in groups.values() for row in rows]
    members = _gene_assign(all_rows, annotation, census)
    summaries, tests = [], []
    for label, groups in grouped.items():
        for (population, cancer), rows in groups.items():
            selected = select_high_impact([row['directional_loa'] for row in rows], options['top_fraction'])
            threshold = selected['threshold']
            for row, high in zip(rows, selected['high_impact']):
                row.update(threshold=threshold, high_impact=high)
            scope = dict(result=label, population=population, selection_cancer=cancer)
            summaries.append(dict(scope, threshold=threshold, n_evaluated=len(rows),
                                  n_high_impact=sum(selected['high_impact']),
                                  n_unmapped=sum(row['gene_id'] is None for row in rows) if annotation else None,
                                  n_ambiguous=sum(len(row['nearest_ties']) > 1 for row in rows)))
            if census:
                tests.append(dict(scope, **_test_rows(rows, threshold, members)))
    candidates = _candidate_genes(all_rows)
    comparisons, mutation_comparison, gene_comparison = _comparison(sets, grouped, annotation, census)
    models = {item['label']: dict(item['provenance'], scoring_manifest_sha256=item['sha256'],
                                scoring_table_sha256=item['table_sha256'], variant_input_sha256=item['variant_identity'],
                                ordered_population_cell_digests=item['populations'],
                                n_input=item['n_input'], n_unscored=item['n_unscored']) for item in sets}
    group_fields = ('population', 'selection_cancer')
    gene_fields = ('gene_id', 'gene_name')
    _write_table(root, 'prioritization.tsv.gz', ('result', *group_fields, *(key for key in dna_variants.TABLE_FIELDS[:13] if key != 'population'),
        'resolved_chrom', 'reference_ccre', 'source_record', 'source_assembly', 'maf_end', 'mutation_cancer', 'sample',
        'variant_classification', 'directional_loa', 'threshold', 'high_impact', *gene_fields, 'distance',
        'nearest_ties', 'is_tier1', 'cosmic_symbols', 'cosmic_gene_ids'), all_rows)
    _write_table(root, 'candidate-genes.tsv', ('result', *group_fields, *gene_fields, 'is_tier1',
                 'cosmic_symbols', 'cosmic_gene_ids', 'n_high_impact_mutations'), candidates)
    if len(sets) > 1:
        _write_table(root, 'mutation-comparison.tsv.gz', (*group_fields, 'chrom', 'pos', 'ref', 'alt', 'ccre',
            'sample', 'gene_name', *(f'{field}_{side}' for side in ('a', 'b')
            for field in ('evaluated', 'match', 'input_index', 'high_impact', 'directional_loa'))), mutation_comparison)
        if annotation:
            _write_table(root, 'candidate-comparison.tsv', (*group_fields, 'scope', *gene_fields,
                         'evaluation_coverage', 'candidate_a', 'candidate_b'), gene_comparison)
    if census:
        _write_table(root, 'driver-tests.tsv', ('result', *group_fields, 'a', 'b', 'c', 'd', 'odds_ratio',
                     'p_value', 'threshold', 'background', 'n_background', 'alternative'), tests)
        evidence = {(row['gene_id'], row['gene_name']): row for row in all_rows if row['gene_id']}
        _write_table(root, 'driver-membership.tsv', (*gene_fields, 'is_tier1', 'cosmic_symbols', 'cosmic_gene_ids'),
                     (evidence[key] for key in sorted(evidence)))
    model_labels = {label: f"{label} · {model['model']} ({model['model_state']})" for label, model in models.items()}
    summary = dict(populations=summaries, tests=tests, comparisons=comparisons, models=model_labels,
                   n_candidate_memberships=len(candidates), top_fraction=options['top_fraction'],
                   gene_annotation_release=annotation['version'] if annotation else None,
                   driver_census_release=census['version'] if census else None)
    write(root/'comparisons.json', summary)
    provenance = dict(models=models, gene_annotation=_resource_identity(annotation), driver_census=_resource_identity(census),
                      quantile_interpolation='linear', quantile_inclusive=True, evaluated_unit='mutation–cCRE row',
                      nearest_gene_method='PyRanges 0.1.4 nearest; raw GTF gene starts; strand ignored' if annotation else None,
                      figure_limit=options['figure_limit'], mutation_cancers=options['mutation_cancers'],
                      stratify_mutation_cancer=options['stratify_mutation_cancer'])
    result = dict(status='success' if all_rows else 'no_evaluated_variants', n_evaluated=len(all_rows),
                  n_high_impact=sum(row['high_impact'] for row in all_rows), n_tests=len(tests), summary=summary)
    return result, provenance, all_rows, mutation_comparison if len(sets) > 1 else None


def execute(tool, values, execution_identity=None):
    return OWNERS[tool].run(values, execution_identity)
