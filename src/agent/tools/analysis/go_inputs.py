"""Prepare gene sets, group selections and GO reference bindings."""
import csv
from itertools import chain
from pathlib import Path

from agent.orchestration.scientific_inputs import (
    ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement, parameter_requirements,
)
from agent.schemas import PriorOutputRef, StepOutputRef
from agent.tools.data import go_resources as refs
from . import ccre_evolution as ccre


def values(value):
    if isinstance(value, str):
        return [item for line in value.splitlines() for item in (g.strip() for g in line.split(',')) if item]
    if not isinstance(value, (list, tuple)) or any(type(gene) not in (str, int) for gene in value):
        raise ValueError('Supply gene identifiers as text or a list of strings or integers.')
    return [str(gene) for gene in value]


class GeneTableColumnRequired(ValueError):
    def __init__(self, choices, group=False):
        self.choices = tuple(choices)
        self.group = group
        super().__init__('Select the exact column from the gene table.')


FORMATS = ('csv', 'tsv', 'list')


class GeneFileFormatRequired(ValueError):
    """A single field without an authoritative table or list declaration."""


def table_format(name):
    suffix = Path(str(name).lower().removesuffix('.gz')).suffix
    return {'.csv': 'csv', '.tsv': 'tsv', '.txt': 'list', '.list': 'list'}.get(suffix)


def read_table(path, column=None, group_column=None, *, input_format=None):
    with refs.open_text(path) as stream:
        header = stream.readline()
        declared = input_format or table_format(path)
        if declared not in (*FORMATS, None):
            raise ValueError('Select CSV, TSV or a plain gene list.')
        if input_format == 'list' and (column or group_column):
            raise ValueError('Column selection requires a headered gene table.')
        delimiter = '\t' if '\t' in header else ',' if ',' in header else None
        if input_format is None and declared in (None, 'list') and (column or group_column or delimiter):
            declared = 'csv' if delimiter == ',' else 'tsv'
        if declared is None:
            if header and delimiter is None:
                raise GeneFileFormatRequired('Is this a headered gene table or a headerless gene list?')
            declared = 'tsv' if delimiter == '\t' else 'csv' if delimiter else 'list'
        if declared == 'list':
            return {'Study': dict(genes=[s for line in chain((header,), stream) if (s := line.strip())],
                                  input_format=declared)}
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter='\t' if declared == 'tsv' else ',')
        fields = reader.fieldnames or ()
        if any(not field or not field.strip() for field in fields) or len(fields) != len(set(fields)):
            raise ValueError('Gene tables require distinct nonempty column headers.')
        column = column or (fields[0] if len(fields) == 1 else 'gene_id')
        if fields and column not in fields:
            raise GeneTableColumnRequired(fields)
        if group_column and group_column not in fields:
            raise GeneTableColumnRequired(fields, group=True)
        structure = dict(input_format=declared, input_column=column, group_column=group_column)
        groups = {}
        for row in reader:
            label = row[group_column] if group_column else 'Study'
            if not label or not row[column]:
                continue
            metadata = {key: row[key].strip() for key in ('species', 'identifier_namespace') if row.get(key)}
            target = groups.setdefault(label, dict(genes=[], **metadata, **structure))
            for key in ('species', 'identifier_namespace'):
                value = metadata.get(key)
                if not value:
                    continue
                previous = target.get(key)
                equivalent = previous == value or (key == 'species' and refs.taxonomy(value) is not None
                                                   and refs.taxonomy(previous) == refs.taxonomy(value))
                if previous and not equivalent:
                    raise ValueError('Use separate gene sets for distinct species and identifier namespaces.')
                target.setdefault(key, value)
            target['genes'].append(row[column])
        return groups or {'Study': dict(genes=[], **structure)}


def input_table(args, role):
    path = args[role + '_path']
    column = 'gene_column' if role == 'study' else 'background_column'
    format_field = role + '_format'
    schema = args.get('gene_table_schema', {}).get(role, {})
    try:
        return read_table(path, args.get(column) or schema.get('column'),
                          (args.get('group_column') or schema.get('group_column')) if role == 'study' else None,
                          input_format=args.get(format_field) or schema.get('format'))
    except GeneFileFormatRequired as exc:
        raise ScientificInputRequired(ScientificInputRequirement(format_field, format_field, 'scalar',
            choices=FORMATS, messages=(str(exc),))) from exc
    except GeneTableColumnRequired as exc:
        field = 'group_column' if exc.group else column
        raise ScientificInputRequired(ScientificInputRequirement(field, field, 'scalar',
            choices=exc.choices, messages=(f'Select a column from the exact {role} gene table.',))) from exc


def selection(opts, name, available, *, choose=False):
    requested = opts.get(name)
    if requested is None:
        if len(available) == 1 or not choose:
            return list(available)
        raise ScientificInputRequired(ScientificInputRequirement(name, name, 'scalar',
            applicability={'multiple_selection': [{'value': k, 'label': k} for k in available], 'select_all': True},
            messages=(f'Select one or more available {name} from the accepted macro-cCRE result.',)), bindings=opts)
    if isinstance(requested, str):
        selected = [requested] if requested in available else [item.strip() for item in requested.split(',')]
    else:
        selected = list(requested)
    if selected == ['all']:
        return list(available)
    if not selected or set(selected) - set(available):
        raise ValueError(f'Select actual {name} from the accepted macro-cCRE result.')
    return list(dict.fromkeys(selected))


def macro_groups(value, opts, *, choose=False):
    if not value['parameters']['homology_analysis']:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
            'The selected result has no homologous-gene evidence. Select macro-cCRE pairing with homology analysis included.')
    clusters = selection(opts, 'go_clusters', value['result']['summary']['clusters'], choose=choose)
    directions = list(dict.fromkeys(row['direction'] for row in value['result']['summary']['comparisons']
                                    if row['cluster'] in clusters))
    return _macro_groups(value['provenance']['model']['species'],
                         value['provenance']['resources']['relationship']['resource'],
                         clusters, directions, opts, choose=choose)


def _macro_groups(species, relationship, clusters, directions, opts, *, choose):
    directions = selection(opts, 'go_directions', directions)
    if opts.get('go_species') is not None:
        requested = ([name.strip() for name in opts['go_species'].split(',')]
                     if isinstance(opts['go_species'], str) else opts['go_species'])
        by_taxon = {species[role]['identity']['taxonomy_id']: species[role]['species'] for role in ccre.ROLES}
        opts = dict(opts, go_species=[by_taxon.get(refs.taxonomy(name), name) for name in requested])
    selected = selection(opts, 'go_species', [species[k]['species'] for k in ccre.ROLES], choose=choose)
    from .sequence_reference import genome_species_names
    groups = {}
    for role in ccre.ROLES:
        item = species[role]
        if item['species'] not in selected:
            continue
        side = 'a' if relationship['species_a'] in genome_species_names(item['identity']) else 'b'
        ns = relationship['namespace_' + side]
        column = 'relationship_gene_id'
        if ns == 'annotation_gene':
            # The pairing receipt records this as an opaque annotation namespace.
            column, ns = 'annotation_gene_id', opts.get('identifier_namespace')
        sets = {'Pooled': clusters} if opts.get('pool') else {cluster: [cluster] for cluster in clusters}
        for group, members in sets.items():
            groups[f'{item["species"]} · {group}'] = dict(genes=[], species=item['identity']['taxonomy_id'],
                identifier_namespace=ns, role=role, clusters=members, directions=directions,
                assembly=item['assembly'], input_column=column)
    return groups


def macro_rows(value, groups, pins):
    for role in ccre.ROLES:
        name = role + '-homologous-genes.tsv.gz'
        selected = [group for group in groups.values() if group['role'] == role]
        if selected:
            with refs.open_text(pins[name]['path']) as stream:
                for row in csv.DictReader(stream, delimiter='\t'):
                    for group in selected:
                        if row['cluster'] in group['clusters'] and row['direction'] in group['directions']:
                            group['genes'].append(row[group['input_column']])
                            group.setdefault('macro_rows', []).append(row)


def study_inputs(args, *, choose=True):
    path = args.get('study_path')
    macro = args.get('macro_path')
    sources = sum(source is not None for source in (path, macro, args.get('genes'), args.get('gene_sets')))
    if sources != 1:
        raise ValueError('Select one source of study genes: a list, named sets, a gene table, or a macro-cCRE result.')
    manifest = None
    if macro is not None:
        manifest = ccre.OWNERS[ccre.MACRO].load(macro, args['macro_sha256'])[0]
        groups = macro_groups(manifest, args, choose=choose)
    elif path is not None:
        groups = input_table(args, 'study')
    elif 'gene_sets' in args:
        groups = {label: dict(genes=values(item)) if not hasattr(item, 'keys') else dict(item, genes=values(item['genes']))
                  for label, item in args['gene_sets'].items()}
        if not groups or any(not label.strip() for label in groups):
            raise ValueError('Supply at least one named gene set and give each group a nonempty name.')
        if any(set(group) - {'genes', 'background', 'species', 'identifier_namespace'} for group in groups.values()):
            raise ValueError('Named sets use genes, background, species and identifier_namespace.')
    else:
        groups = {'Study': dict(genes=values(args['genes']))}
    return groups, manifest


def load_inputs(args, *, choose=True):
    groups, manifest = study_inputs(args, choose=choose)
    apply_backgrounds(args, groups)
    if args.get('pool') and manifest is None:
        pooled = {}
        for group in groups.values():
            taxon = refs.taxonomy(group['species'])
            result = pooled.setdefault(taxon, dict(group, genes=[]))
            def background_identity(item):
                if item is None:
                    return None
                return (refs.taxonomy(item['species']), item['identifier_namespace'], set(item['genes']))
            if (group['identifier_namespace'] != result['identifier_namespace']
                    or background_identity(group['background']) != background_identity(result['background'])):
                raise ValueError('Pooling requires matching gene identifier namespaces and background populations within each species.')
            result['genes'].extend(group['genes'])
        groups = {f'{refs.species_name(taxon)} · Pooled': group for taxon, group in pooled.items()}
    return groups, manifest


def _background_object(value):
    if value is None:
        return None
    if hasattr(value, 'keys'):
        if set(value) - {'genes', 'species', 'identifier_namespace'} or 'genes' not in value:
            raise ValueError('A custom background accepts genes, species and identifier_namespace.')
        return dict(value, genes=values(value['genes']))
    return dict(genes=values(value))


def apply_backgrounds(args, groups):
    common = _background_object(args.get('background'))
    if args.get('background_path') is not None:
        if common is not None:
            raise ValueError('Select one shared background source.')
        common = input_table(args, 'background')['Study']
    for group in groups.values():
        group['species'] = group.get('species') or args.get('species')
        group['identifier_namespace'] = group.get('identifier_namespace') or args.get('identifier_namespace')
    shared = [g for g in groups.values() if 'background' not in g]
    if common is not None and shared:
        taxa = {refs.taxonomy(g['species']) for g in shared} - {None}
        if len(taxa) > 1:
            raise ScientificDiagnostic('GO_BACKGROUND_SPECIES_CONFLICT',
                'The common background would be used for several species. Supply a separate background for each species.')
        declared = {g['identifier_namespace'] for g in shared} - {None}
        if not common.get('identifier_namespace') and not args.get('background_identifier_namespace') and len(declared) > 1:
            field = 'background_identifier_namespace'
            raise ScientificInputRequired(ScientificInputRequirement(field, field, 'scalar', choices=refs.NAMESPACES,
                messages=('The study sets use different identifier namespaces. Select the common background namespace.',)))
    for group in groups.values():
        is_shared = 'background' not in group
        background = common if is_shared else _background_object(group['background'])
        if background is not None:
            declared = background.get('identifier_namespace')
            override = args.get('background_identifier_namespace') if is_shared else None
            if declared and override and declared != override:
                raise ScientificDiagnostic('GO_BACKGROUND_NAMESPACE_CONFLICT',
                    f'The background declares {declared}, which conflicts with the selected {override} namespace.')
            ns = declared or override or group['identifier_namespace']
            if ns is not None and ns not in refs.NAMESPACES:
                raise ScientificDiagnostic('GO_BACKGROUND_NAMESPACE_INVALID', f'Unsupported background namespace {ns}.')
            study_taxon = refs.taxonomy(group['species'])
            background_species = background.get('species') or group['species']
            background_taxon = refs.taxonomy(background_species)
            if background.get('species') and background_taxon is None:
                raise ScientificDiagnostic('GO_BACKGROUND_SPECIES_UNRESOLVED',
                    f'The background species declaration {background_species} needs a recognized name or NCBI taxonomy ID.')
            if study_taxon and background_taxon and study_taxon != background_taxon:
                raise ScientificDiagnostic('GO_BACKGROUND_SPECIES_CONFLICT',
                    f'A {refs.species_name(study_taxon)} study requires a same-species background. '
                    f'The supplied background declares {refs.species_name(background_taxon)}.')
            background = dict(background, species=background_species, identifier_namespace=ns)
        group['background'] = background


def _resource(args, entries, answers, field, kind, *, key=None, details=None, applicable=lambda row: True):
    options = [row for row in entries if row['kind'] == kind and applicable(row['resource'])]
    answer = answers.get(field, {}).get('value')
    if key is None:
        current = args.get(field, answer)
        bindings = None
    else:
        bindings = dict(answer or {}, **args.get(field, {}))
        current = bindings.get(key)
    if current is None and len(options) == 1:
        current = options[0]['id']
    if current not in {row['id'] for row in options}:
        requirement = dict(port=field, argument=field, kind='resource')
        if options:
            offers = tuple(dict(handle=row['id'], argument=field, label=row['label'] + ' · ' + row['version'],
                                value=row['id'] if key is None else dict(bindings, **{key: row['id']})) for row in options)
            requirement.update(offers=offers, messages=('Select a compatible versioned GO reference.',))
        else:
            upload = {'kind': kind, 'species': 'Gene Ontology', **(details or {})}
            if key is not None:
                upload.update(selection_key=key, selections=bindings)
            fmt = {refs.ONTOLOGY: 'go-basic.obo', refs.ANNOTATION: 'NCBI gene2go', refs.MAPPING: 'NCBI gene_info or a versioned mapping TSV'}[kind]
            requirement.update(applicability={'reference_upload': upload},
                               messages=(f'Add a reusable {fmt} reference for {upload["species"]}.',))
        raise ScientificInputRequired(ScientificInputRequirement(**requirement), bindings=args)
    args[field] = current if key is None else dict(bindings, **{key: current})
    return next(row['resource'] for row in options if row['id'] == current)


def bind_resources(args, groups, entries, answers):
    _resource(args, entries, answers, 'ontology_resource', refs.ONTOLOGY)
    annotations, mappings = set(), set()
    for group in groups.values():
        taxon = refs.taxonomy(group['species'])
        ns = group['identifier_namespace']
        if taxon is None or ns not in refs.NAMESPACES:
            raise ValueError('Each gene set needs a species (name or NCBI taxonomy ID) and a gene identifier namespace.')
        details = dict(species=refs.species_name(taxon), taxonomy_id=taxon)
        annotation = _resource(args, entries, answers, 'annotation_resources', refs.ANNOTATION, key=str(taxon),
            details=details, applicable=lambda row: row['taxonomy_id'] == taxon)
        annotations.add(str(taxon))
        target = annotation['namespace']
        background = group.get('background') or {}
        for source_ns in dict.fromkeys((ns, background.get('identifier_namespace'))):
            if source_ns is None or source_ns == target:
                continue
            key = f'{taxon}:{source_ns}'
            mappings.add(key)
            _resource(args, entries, answers, 'mapping_resources', refs.MAPPING, key=key,
                details=dict(details, source_namespace=source_ns, namespace=target),
                applicable=lambda row: row['taxonomy_id'] == taxon and refs.supports_mapping(row, source_ns, target))
    for field, used in (('annotation_resources', annotations), ('mapping_resources', mappings)):
        if field in args:
            args[field] = {key: value for key, value in args[field].items() if key in used}


def _file_arguments(args, context, field, role):
    """Carry the exact source's format through the upload's managed filename."""
    from agent.tools._file_identity import checked_file

    source = args[field]
    observed = context.existing(source)
    if observed is None:
        return {}
    fmt = role + '_format'
    observed_sha = role + '_sha256'
    if observed_sha not in args:
        args[observed_sha] = observed.sha256
    checked_file(observed.path, observed.sha256)
    gene_set = observed.accepted_binding and observed.accepted_binding.semantic_type == 'gene_set_table.v1'
    schema = {}
    if role == 'study' and gene_set:
        schema['group_column'] = 'group'
    if fmt not in args:
        member = next((m for m in (context.admitted.get('registered_input') or {}).get('members', ())
                       if m['source_path'] == observed.path and m['source_sha256'] == observed.sha256), None)
        declared = table_format(member['label']) if member is not None else table_format(observed.path)
        if declared == 'list':
            # Text attachments have also carried delimited tables. A delimiter
            # in the first record takes precedence over the generic text suffix.
            with refs.open_text(observed.path) as stream:
                first = stream.readline()
            column = args.get('gene_column' if role == 'study' else 'background_column')
            if '\t' in first or ',' in first or column or role == 'study' and args.get('group_column'):
                declared = 'csv' if ',' in first and '\t' not in first else 'tsv'
        if declared in FORMATS:
            schema['format'] = declared
    if schema:
        args['gene_table_schema'] = dict(args.get('gene_table_schema', {}), **{role: schema})
    return {field: observed.path, observed_sha: observed.sha256}


def _planned_macro(args, context, entries):
    from .ccre_pairs import DIRECTIONS, _selection

    name, pairing = context.selected[args['macro_path'].step_id]
    if name != ccre.MACRO or not ccre.included(pairing.get('homology_analysis')):
        raise ScientificDiagnostic('GO_HOMOLOGY_REQUIRED', 'The selected pairing must include homologous-gene analysis.')
    landscape, lineage = ccre._preparation_source(context, name, pairing)
    if lineage is None or pairing.get('clusters') is None or pairing.get('gene_relationship_id') is None:
        # The pairing has its own upstream preparation questions.
        return {}
    if landscape is not None:
        available = [row['cluster'] for row in landscape['result']['summary']['clusters']]
        clusters = _selection(pairing['clusters'], available)
        clusters = selection(args, 'go_clusters', clusters, choose=True)
    elif pairing['clusters'] == 'all' and args.get('go_clusters') == 'all':
        # Only species and namespaces are needed for reference preparation.
        # The runtime binds the actual cluster identities from the produced manifest.
        clusters = ['all']
    else:
        raise ScientificDiagnostic('GO_UPSTREAM_GROUPS_REQUIRED',
            'Publish the selected upstream grouping before choosing its actual groups for GO enrichment.')
    relationship_id = pairing['gene_relationship_id']
    relationship = next(entry['resource'] for entry in entries if entry['id'] == relationship_id)
    directions = ['_to_'.join(pair) for pair in DIRECTIONS[pairing.get('direction', 'anchor_to_partner')]]
    return _macro_groups(lineage['species'], relationship, clusters, directions, args, choose=True)


def _planned_study(args, context):
    """A selected future table contributes only its producer's declared schema."""
    properties = context.planned(args['study_path'])
    schema = {key: properties[prop] for key, prop in (('column', 'gene_column'), ('group_column', 'group_column'))
              if prop in properties}
    if schema:
        args['gene_table_schema'] = dict(args.get('gene_table_schema', {}), study=schema)
    if not (args.get('gene_column') or schema.get('column') or args.get('study_format') == 'list'):
        raise ScientificInputRequired(*parameter_requirements(context.tool, ('gene_column',)))
    if properties.get('gene_groups'):
        return {key: dict(value) for key, value in properties['gene_groups'].items()}
    return {'Study': dict(species=args.get('species'), identifier_namespace=args.get('identifier_namespace'))}


def _planned_background(args, context):
    properties = context.planned(args['background_path'])
    groups = properties.get('gene_groups', {})
    if len(groups) > 1:
        raise ScientificDiagnostic('GO_BACKGROUND_GROUP_REQUIRED',
            'Select a single compatible background from the published gene sets.')
    if properties.get('gene_column'):
        args['gene_table_schema'] = dict(args.get('gene_table_schema', {}),
                                         background=dict(column=properties['gene_column']))
    if not (args.get('background_column') or properties.get('gene_column') or args.get('background_format') == 'list'):
        raise ScientificInputRequired(*parameter_requirements(context.tool, ('background_column',)))
    metadata = next(iter(groups.values()), {})
    return dict(args, background_path=None, background=dict(metadata, genes=[]))


def prepare(arguments, context):
    from .sequence_prediction import library

    args = dict(arguments)
    try:
        if args.get('macro_path') is not None:
            args = context.accepted_input('macro', args)
        if not any(args.get(name) is not None for name in ('genes', 'gene_sets', 'macro_path', 'study_path')):
            args = context.accepted_input('macro', args) if context.answers.get('macro_path') else args
            if args.get('macro_path') is None:
                raise ScientificInputRequired(*parameter_requirements(context.tool, ('study_path',)), bindings=args)
        available, deferred = {}, []
        for role in ('macro', 'study', 'background'):
            field = role + '_path'
            source = args.get(field)
            if isinstance(source, StepOutputRef):
                deferred.append(role)
            elif isinstance(source, PriorOutputRef) and role == 'macro':
                observed = context.existing(source)
                available.update({field: observed.path, 'macro_sha256': observed.sha256})
            elif source is not None and role != 'macro':
                available.update(_file_arguments(args, context, field, role))
        inputs = dict(args, **available)
        entries = library().entries()
        if deferred:
            if 'macro' in deferred:
                groups = _planned_macro(args, context, entries)
            elif 'study' in deferred:
                groups = _planned_study(inputs, context)
            else:
                groups, _ = study_inputs(inputs)
            background_inputs = _planned_background(inputs, context) if 'background' in deferred else inputs
            apply_backgrounds(background_inputs, groups)
            if 'gene_table_schema' in inputs:
                args['gene_table_schema'] = inputs['gene_table_schema']
        else:
            groups, _ = load_inputs(inputs)
        missing = tuple(field for field, invalid in (
            ('species', any(refs.taxonomy(g['species']) is None for g in groups.values())),
            ('identifier_namespace', any(g['identifier_namespace'] not in refs.NAMESPACES for g in groups.values())))
            if invalid)
        if missing:
            raise ScientificInputRequired(*parameter_requirements(context.tool, missing))
        bind_resources(args, groups, entries, context.answers)
    except ScientificInputRequired as exc:
        raise ScientificInputRequired(*exc.requirements, bindings=args) from exc
    except ScientificDiagnostic:
        raise
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
    return args

def planned_output(port, context, *, seen=(), names=()):
    if port != 'study_genes' or not context.observe_existing:
        return {}
    _, args = context.selected[context.step_id]
    annotations = args.get('annotation_resources') or {}
    if not annotations:
        return {}
    from .sequence_prediction import library
    entries = library().entries()
    metadata = {entry['resource']['taxonomy_id']: entry['resource']
                for entry in entries if entry['id'] in annotations.values()}
    return dict(gene_column='gene_id', group_column='group', gene_groups={
        str(taxon): dict(species=taxon, identifier_namespace=row['namespace'])
        for taxon, row in metadata.items()
    })
