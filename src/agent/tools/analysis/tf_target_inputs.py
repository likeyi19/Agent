"""Exact standalone and accepted variant candidate gene lists for Metascape."""

from collections.abc import Mapping
import csv
from itertools import zip_longest
from pathlib import Path

from agent.orchestration.scientific_inputs import (
    ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement, parameter_requirements,
)
from agent.tools._file_identity import checked_file, identifier
from . import go_inputs, variant_prioritization

CANDIDATE_PORTS = ('candidates', 'comparison_candidates')
FILTERS = ('model_results', 'populations', 'mutation_cancers')
SCOPES = ('model_scope', 'population_scope', 'mutation_cancer_scope')
FILES = ('study', 'archive', 'submitted')
STANDALONE = ('study_path', 'genes', 'gene_sets')


def candidate_lists(path, binding):
    checked_file(path, binding['table_sha256'])
    owner = variant_prioritization.OWNERS[binding['tool']]
    manifest_path = Path(path).with_name('manifest.json')
    manifest, _ = owner.load(manifest_path, binding['manifest_sha256'])
    result = owner.result(manifest, manifest_path, binding['manifest_sha256'])
    if (result['genes_path'], result['genes_sha256']) != (str(path), binding['table_sha256']):
        raise ValueError('The candidate table differs from its producing publication.')
    models = manifest['provenance']['models']
    groups = {}
    scopes = result['summary']['populations']
    observed_scopes = {(row['population'], row['selection_cancer'] or '') for row in scopes}
    for label, model in models.items():
        by_group = {(row['population'], row['selection_cancer'] or ''): row
                    for row in scopes if row['result'] == label}
        for population, cancer in sorted(observed_scopes):
            groups[label, population, cancer] = dict(row_scope=by_group.get((population, cancer)), source=dict(
                candidate_table_sha256=binding['table_sha256'], publication_sha256=binding['manifest_sha256'],
                scoring_manifest_sha256=model['scoring_manifest_sha256'], result=label,
                model=model['model'], model_state=model['model_state'], population=population,
                selection_cancer=cancer or None), genes=[], members=[],
                species=model['species'], identifier_namespace='Symbol')
    with open(path, encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream, delimiter='\t'):
            group = groups[row['result'], row['population'], row['selection_cancer']]
            group['members'].append({field: row[field] for field in
                                     ('gene_id', 'gene_name', 'n_high_impact_mutations')})
            if row['gene_name']:
                group['genes'].append(row['gene_name'])
    return list(groups.values())


def select(groups, args, *, preparing=False):
    selectors = (
        ('model_results', 'model_scope', 'model', 'model result',
         lambda g: {g['source']['result'], g['source']['model'], g['source']['model_state']}),
        ('populations', 'population_scope', 'population', 'reference population',
         lambda g: {g['source']['population']}),
        ('mutation_cancers', 'mutation_cancer_scope', 'selection_cancer', 'mutation-cancer stratum',
         lambda g: {g['source']['selection_cancer']}),
    )
    for field, scope, display, title, labels in selectors:
        value = args.get(field)
        if value is None and args.get(scope) == 'selected':
            available = sorted({g['source'][display] for g in groups} - {None})
            if preparing and available:
                raise ScientificInputRequired(ScientificInputRequirement(field, field, 'resource',
                    offers=tuple(dict(handle=name, label=name, parameter_change={field: name}) for name in available),
                    messages=(f'Select an observed {title}.',)), bindings=args)
            raise ValueError(f'Select an observed {title}.')
        if value is None:
            continue
        requested = [value] if isinstance(value, str) and any(value in labels(group) for group in groups) else go_inputs.values(value)
        if not requested or set(requested) - {label for group in groups for label in labels(group)}:
            raise ValueError(f'{field} must refer to actual recorded candidate groups.')
        groups = [group for group in groups if labels(group).intersection(requested)]
    return groups


def prepare(arguments, context):
    args = dict(arguments)
    try:
        return _prepare(args, context)
    except ScientificInputRequired as exc:
        raise ScientificInputRequired(*exc.requirements, bindings=exc.bindings or args) from exc
    except ScientificDiagnostic:
        raise
    except (OSError, ValueError, KeyError) as exc:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc


def _prepare(args, context):
    if args.get('plot_source_path'):
        return args
    answers = context.answers
    for field in (*FILTERS, 'study_format', 'gene_column', 'group_column', 'msbio_resource'):
        change = answers.get(field, {}).get('parameter_change', {})
        if field in change:
            args[field] = change[field]
    if args.get('mode') in ('candidates', 'compare_candidates') and not args.get('prepared_path'):
        args = context.accepted_input('candidates', args)
        if args['mode'] == 'compare_candidates' and not args.get('comparison_candidates_path'):
            args = context.accepted_input('comparison_candidates', args)
    if not any(args.get(field) is not None for field in (*STANDALONE, 'prepared_path',
                                                         *(port + '_path' for port in CANDIDATE_PORTS))):
        raise ScientificInputRequired(*parameter_requirements(context.tool, ('study_path',)), bindings=args)
    if args.get('action') == 'import' or args.get('archive_path') or args.get('submitted_path'):
        missing = tuple(field for field in ('archive_path', 'submitted_path') if not args.get(field))
        if missing:
            raise ScientificInputRequired(*parameter_requirements(context.tool, missing), bindings=args)
    bindings = {}
    groups = []
    for port in CANDIDATE_PORTS:
        path = args.get(port + '_path')
        if path is None:
            continue
        observed = context.existing(path)
        if observed is None and not context.observe_existing:
            continue
        if observed is None or observed.accepted_binding is None:
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', 'Select an accepted candidate gene publication.')
        from agent.orchestration.prior_outputs import validate_binding
        stored = validate_binding(observed.accepted_binding, store=context.sessions._application.run_store,
                                  registry=context.registry)
        binding = dict(tool=stored.tool_name, manifest_sha256=stored.result['manifest_sha256'],
                       table_sha256=observed.sha256)
        bindings[port] = binding
        groups.extend(candidate_lists(observed.path, binding))
    if bindings:
        args['candidate_bindings'] = bindings
        if not select(groups, args, preparing=True):
            raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
                                       'The selected candidate result has no matching evaluated group.')
    for port in FILES:
        source = context.existing(args.get(port + '_path'))
        if source is not None:
            args[port + '_sha256'] = source.sha256
            if port == 'study':
                observed = go_inputs._file_arguments(args, context, 'study_path', 'study')
                go_inputs.input_table(args | observed, 'study')
            elif port == 'submitted' and not args.get('submission_format'):
                with open(source.path, encoding='utf-8-sig') as stream:
                    if '\t' in stream.readline(65536):
                        args['submission_format'] = 'tsv'
    if args.get('action') == 'native':
        from . import msbio
        try:
            entry = msbio.resolve(args.get('msbio_resource'))
        except ScientificInputRequired as exc:
            raise ScientificInputRequired(*exc.requirements, bindings=args) from exc
        previous = args.get('msbio_resource_id')
        if previous and entry['id'] != previous:
            raise ValueError('The accepted MSBio resource selection changed.')
        args['msbio_resource_id'] = entry['id']
    return args


def gene_lists(args):
    available, unavailable = {}, []
    candidate_groups = []
    for port in CANDIDATE_PORTS:
        if args.get(port + '_path'):
            binding = args.get('candidate_bindings', {}).get(port)
            if binding is None:
                raise ValueError('A candidate table requires its application-bound accepted identity.')
            candidate_groups.extend(candidate_lists(args[port + '_path'], binding))
    supplied = [field for field in STANDALONE if args.get(field) is not None]
    if len(supplied) + bool(candidate_groups) != 1:
        raise ValueError('Supply one standalone gene input or accepted candidate publications.')
    if candidate_groups:
        groups = select(candidate_groups, args)
        selection_keys = set()
        for index, item in enumerate(groups, 1):
            source = item['source']
            key = (source['publication_sha256'], source['result'], source['population'], source['selection_cancer'])
            if key in selection_keys:
                raise ValueError('Select distinct candidate publications.')
            selection_keys.add(key)
            name = f'List{index}'
            label = f"{source['model']} ({source['model_state']}) · {source['population']} · {source['result']}"
            if source['selection_cancer']:
                label += f" · {source['selection_cancer']}"
            item.update(label=label)
            if item['genes']:
                item['genes'] = list(dict.fromkeys(item['genes']))
                available[name] = item
            else:
                status = 'not_evaluated' if item['row_scope'] is None else 'no_assigned_candidate_genes'
                unavailable.append(dict(item, name=name, status=status))
    else:
        if any(args.get(field) is not None for field in (*FILTERS, *SCOPES)):
            raise ValueError('Candidate selection parameters require accepted candidate gene lists.')
        if args.get('study_path'):
            available = go_inputs.input_table(args, 'study')
            for item in available.values():
                item['source'] = dict(study_sha256=args['study_sha256'])
        elif args.get('genes') is not None:
            available = {'Study': dict(genes=go_inputs.values(args['genes']))}
        else:
            for name, value in args['gene_sets'].items():
                value = value if isinstance(value, Mapping) else dict(genes=value)
                if 'genes' not in value or set(value) - {'genes', 'species', 'identifier_namespace'}:
                    raise ValueError('Named gene lists accept genes, species and identifier_namespace.')
                available[name] = dict(value, genes=go_inputs.values(value['genes']))
    if not available:
        raise ValueError('There are no assigned candidate genes or supplied gene identifiers to submit.')
    for name, item in available.items():
        identifier(name)
        if name.startswith('_') or any(c in name for c in ',\t\r\n'):
            raise ValueError('Use distinct Metascape list names without leading underscores or delimiters.')
        item.setdefault('label', name)
        for field in ('species', 'identifier_namespace'):
            if not item.get(field) and args.get(field):
                item[field] = args[field]
        if not item['genes']:
            raise ValueError(f'The gene list {name} is empty.')
        for gene in item['genes']:
            identifier(gene)
    return dict(lists=available, unavailable=unavailable)


def write_submission(path, prepared):
    lists = prepared['lists']
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(lists)
        writer.writerows(zip_longest(*(item['genes'] for item in lists.values()), fillvalue=''))


def check_submission(path, prepared, *, delimiter=','):
    with open(path, encoding='utf-8-sig', newline='') as stream:
        rows = csv.reader(stream, delimiter=delimiter, strict=True)
        lists = prepared['lists']
        names = next(rows, [])
        if len(names) != len(lists) or set(names) != set(lists):
            raise ValueError('The submitted file must have the exact prepared list names and no custom background.')
        actual = {name: [] for name in names}
        for row in rows:
            if len(row) != len(names):
                raise ValueError('The submitted file is not a rectangular gene-list table.')
            for name, value in zip(names, row):
                if value:
                    actual[name].append(value)
        if actual != {name: entry['genes'] for name, entry in lists.items()}:
            raise ValueError('Submitted gene identifiers, order or multiplicity differ from the prepared lists.')
