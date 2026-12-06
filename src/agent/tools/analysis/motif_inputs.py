"""Exact sequence and interval binding for motif enrichment."""
import csv
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import gzip
from functools import lru_cache
from itertools import chain
import json
from pathlib import Path
import re
from time import monotonic

from agent.orchestration.scientific_inputs import (
    ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement, parameter_requirements,
)
from agent.schemas import StepOutputRef
from agent.schemas.verification_authority import digest
from agent.tools._cancellation import cancellation_checkpoint
from agent.tools._file_identity import file_closure
from agent.tools.data.scatac_reference import canonical_species
from . import ccre_evolution as ccre, ccre_refinement, sequence_reference
from .sequence_prediction import library

ROLES = ('primary', 'second', 'control')
COORDINATES = ('zero_based_half_open', 'one_based_closed')
CATEGORIES = ('species_specific', 'shared', 'all')
FIELDS = ('species', 'assembly', 'coordinate_system', 'group_column')
GROUP_FIELDS = frozenset(('group', 'cluster', 'cell_type', 'condition', 'population', 'celltype', 'louvain', 'leiden'))
UNSTRATIFIED = 'unstratified'
SHUFFLE = 'native_shuffle'
REGION = re.compile(r'([^:]+):(\d+)-(\d+)')


@lru_cache(maxsize=256)
def taxon(species):
    identity = canonical_species(species)
    if identity is not None and identity.startswith('NCBITaxon:'):
        return int(identity.split(':')[-1])
    if str(species).isdecimal():
        return int(species)
    return None


def same_species(left, right, entries=()):
    if str(left).casefold() == str(right).casefold():
        return True
    for entry in entries:
        if entry['kind'] == 'genome':
            names = {name.casefold() for name in sequence_reference.genome_species_names(entry['resource']['species'])}
            if {str(left).casefold(), str(right).casefold()} <= names:
                return True
    return taxon(left) is not None and taxon(left) == taxon(right)


@contextmanager
def open_input(path):
    with Path(path).open('rb') as raw:
        compressed = raw.read(2) == b'\x1f\x8b'
    opener = gzip.open if compressed else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield stream


def content(first):
    if first.startswith('>'):
        return 'fasta'
    if {'chrom', 'start', 'end'} <= set(re.split(r'[\t,]', first.strip().lower())):
        return 'table'
    return 'bed'


def input_format(path):
    with open_input(path) as stream:
        first = next((line for line in stream if meaningful(line)), None)
        return 'empty' if first is None else content(first)


def meaningful(line):
    return bool(line.strip()) and not line.startswith(('#', 'track ', 'browser '))


def role_options(args, role):
    options = args.get('input_options') or {}
    if options.keys() - set(ROLES):
        raise ValueError('Input metadata keys are primary, second and control.')
    declared = dict(options.get(role, {}))
    if declared.keys() - {*FIELDS, 'label', 'strand_column', 'fasta_groups', 'groups'}:
        raise ValueError('Unknown motif input declaration.')
    if ('groups' in declared and (declared['groups'] != 'all' and (not isinstance(declared['groups'], (list, tuple)) or
            not declared['groups'] or any(type(group) is not str or not group.strip() for group in declared['groups'])))):
        raise ValueError('Specify the exact selected input groups as a nonempty list of names.')
    if role == 'primary':
        for field in FIELDS:
            if args.get(field) is not None:
                if field in declared and declared[field] != args[field]:
                    raise ValueError('Conflicting primary ' + field + ' declarations.')
                declared[field] = args[field]
    for field in ('group_column', 'coordinate_system', 'groups'):
        argument = field if role == 'primary' and field != 'groups' else role + '_' + field
        if argument in args:
            declared[field] = args[argument]
    for key, value in (args.get('source_declarations') or {}).get(role, {}).items():
        declared.setdefault(key, value)
    return declared


@dataclass(frozen=True)
class Source:
    role: str
    path: str
    sha256: str | None
    options: dict
    kind: str
    landscape_role: str | None = None


def source_path(args, role):
    direct, table = (args.get(role + suffix) for suffix in ('_path', '_table_path'))
    if direct is not None and table is not None:
        raise ValueError(f'Select one source for the {role} population.')
    return direct if direct is not None else table


def independent(args):
    for role in ROLES:
        if (path := source_path(args, role)) is not None:
            options = role_options(args, role)
            yield Source(role, str(path), args.get(role + '_sha256'), options, input_format(path))


def choice(args, field, values, *, ask=True, multi=True, aliases=None):
    values = tuple(dict.fromkeys(values))
    selected = args.get(field)
    if selected == 'all':
        return values
    if selected is None:
        if len(values) <= 1 or not ask:
            return values
        choices = [dict(value=value, label=value) for value in values]
        raise ScientificInputRequired(ScientificInputRequirement(field, field, 'scalar',
            applicability={'multiple_selection': choices, 'select_all': False} if multi else {},
            choices=() if multi else values,
            messages=('Select ' + field.removeprefix('motif_').replace('_', ' ') + ' for motif enrichment.',)))
    if isinstance(selected, str):
        selected = (selected,) if selected in values or not multi else tuple(s.strip() for s in selected.split(','))
    if not multi and len(selected) != 1:
        raise ValueError('Select one ' + field + '.')
    resolved = tuple(aliases(value, values) if aliases else str(value) for value in selected)
    if not resolved or any(value not in values for value in resolved):
        if ask:
            revised = dict(args)
            revised.pop(field, None)
            if len(values) > 1:
                return choice(revised, field, values, ask=True, multi=multi, aliases=aliases)
        raise ValueError('Selected ' + field + ' is absent. Available: ' + ', '.join(values))
    return tuple(dict.fromkeys(resolved))


def landscape_options(args, value, lineage, entries):
    available = [] if value is None else [row['cluster'] for row in value['result']['summary']['clusters']]
    choices = (
        ('motif_clusters', available, True, None),
        ('motif_species', [lineage[role]['species'] for role in ccre.ROLES], True,
         lambda name, actual: next((label for label in actual if same_species(name, label, entries)), str(name))),
        ('motif_category', CATEGORIES, False, None),
    )
    resolved, requirements = {}, []
    for field, values, multi, aliases in choices:
        if field == 'motif_clusters' and value is None:
            resolved[field] = ('all',)
            continue
        if field == 'motif_category' and args.get(field) == 'all':
            resolved[field] = ('all',)
            continue
        try:
            resolved[field] = choice(args, field, values, multi=multi, aliases=aliases)
        except ScientificInputRequired as exc:
            requirements.extend(exc.requirements)
    if requirements:
        raise ScientificInputRequired(*requirements)
    category, = resolved['motif_category']
    return resolved['motif_clusters'], resolved['motif_species'], category


def landscape(args, entries):
    path, sha = args['landscape_path'], args['landscape_sha256']
    value = ccre._published_source(ccre.MACRO, path, sha)
    lineage = value['provenance']['model']['species']
    clusters, species, category = landscape_options(args, value, lineage, entries)
    pins = ccre._pins(value, (role + '-cluster-members.tsv.gz' for role in ccre.ROLES))
    subsets = args.get('motif_member_ids') or {}
    selected_roles = {role for role in ccre.ROLES if lineage[role]['species'] in species}
    if set(subsets) - selected_roles:
        raise ValueError('Member selections must address an exact selected landscape source role.')
    sources = []
    for role in ccre.ROLES:
        row = lineage[role]
        if row['species'] not in species:
            continue
        pin = pins[role + '-cluster-members.tsv.gz']
        options = dict(species=row['species'], assembly=row['assembly'], coordinate_system=COORDINATES[0],
                       clusters=clusters, category=category, grouping_field=ccre_refinement.grouping(value))
        if role in subsets:
            ids = subsets[role]
            if (not isinstance(ids, (list, tuple)) or not ids or any(type(item) is not str or not item for item in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError('Specify distinct exact original landscape member IDs per selected role.')
            options['member_ids'] = frozenset(ids)
        sources.append(Source('primary', pin['path'], pin['sha256'], options, 'landscape', role))
    return sources, dict(path=path, sha256=sha, grouping_field=ccre_refinement.grouping(value),
                         clusters=clusters, species=species, category=category, **({'member_ids': subsets} if subsets else {}))


def fasta_records(stream):
    title, lines = None, []
    for line in stream:
        if line.startswith('>'):
            if title is not None:
                yield title, ''.join(lines)
            title, lines = line[1:].rstrip('\r\n'), []
        elif title is not None:
            lines.append(line.rstrip('\r\n'))
        elif line.strip():
            raise ValueError('Expected a FASTA record header before sequence text.')
    if title is not None:
        yield title, ''.join(lines)


def table_records(stream, kind):
    lines = (line for line in stream if meaningful(line))
    if kind == 'bed':
        for index, row in enumerate(csv.reader(lines, delimiter='\t'), 1):
            if len(row) < 3:
                raise ValueError(f'BED row {index} requires tab-separated chrom, start and end.')
            yield dict(chrom=row[0], start=row[1], end=row[2], id=row[3] if len(row) > 3 else '',
                       strand=row[5] if len(row) > 5 else '.', original_fields=row)
        return
    first = next(lines, '')
    reader = csv.DictReader(chain((first,), lines), delimiter='\t' if '\t' in first else ',')
    names = reader.fieldnames or []
    if len(names) != len(set(names)) or not all(names):
        raise ValueError('Interval tables require distinct nonempty column names.')
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError('Interval row does not match its header.')
        yield row


def declaration(source, row, key, entries=()):
    observed = row.get(key)
    declared = source.options.get(key)
    if declared and observed:
        if key == 'species':
            equal = same_species(declared, observed, entries)
        elif key == 'assembly':
            equal = sequence_reference.assembly_labels_match((declared, observed), entries)
        else:
            equal = declared == observed
        if not equal:
            raise ValueError(f'Conflicting {source.role} {key} declarations: {declared} and {observed}.')
    return declared or observed or (COORDINATES[0] if key == 'coordinate_system' and source.kind == 'bed' else None)


def scope(source, row, entries):
    return (declaration(source, row, 'species', entries), declaration(source, row, 'assembly', entries))


def role_argument(source, field):
    return field if source.role == 'primary' and field != 'groups' else source.role + '_' + field


def header(source):
    with open_input(source.path) as stream:
        first = next((line for line in stream if meaningful(line)), '')
    return next(csv.reader([first], delimiter='\t' if '\t' in first else ','))


def grouping_field(source, interactive):
    if source.kind == 'landscape':
        return source.options['grouping_field']
    explicit = source.options.get('group_column')
    if explicit == UNSTRATIFIED:
        return None
    if source.kind == 'fasta':
        return 'fasta_groups' if source.options.get('fasta_groups') is not None else None
    if source.kind != 'table':
        return None
    columns = header(source)
    if explicit is not None:
        if explicit not in columns:
            raise ValueError(f'Selected {source.role} group field is absent: {explicit}.')
        return explicit
    fields = [column for column in columns if column.casefold() in GROUP_FIELDS or column.casefold().startswith('ccre_refined_')]
    if len(fields) > 1:
        if not interactive:
            raise ValueError(f'Select the {source.role} grouping field or declare the source unstratified.')
        field = role_argument(source, 'group_column')
        raise ScientificInputRequired(ScientificInputRequirement(field, field, 'scalar',
            choices=(*fields, UNSTRATIFIED), applicability={'observed_selection': True, 'field_selection': True}))
    return fields[0] if fields else None


def group_key(source, row, field, entries, aliases):
    name = row.get('cluster' if source.kind == 'landscape' else 'group' if field == 'fasta_groups' else field)
    if field is not None and not name:
        raise ValueError(f'{source.role} row lacks its selected group field {field}.')
    species, assembly = scope(source, row, entries)
    if (species, assembly) not in aliases:
        aliases[species, assembly] = genome_key(species, assembly, entries)
    return name, aliases[species, assembly], species, assembly


def population_rows(source, field, entries):
    aliases = {}
    for index, row in enumerate(rows(source), 1):
        key = group_key(source, row, field, entries, aliases)
        yield key, row, row['source_row'] if source.kind == 'landscape' else index


def observe(source, entries, *, interactive=False):
    field = grouping_field(source, interactive)
    pin = source.sha256 or file_closure([source.path])[0]['sha256']
    groups = {}
    missing_coordinates = False

    def register(name, scope_id, species, assembly):
        key = name, scope_id
        if key not in groups:
            identity = digest([source.role, source.landscape_role, pin, field, name, scope_id,
                               source.options.get('category'), sorted(source.options.get('member_ids', ()))])
            label = name or source.options.get('label', source.role.title())
            groups[key] = dict(id=identity, source_role=source.landscape_role or source.role,
                source_sha256=pin, source_name=Path(source.path).name, field=field,
                value=name, label=label, species=species, assembly=assembly, input_members=0,
                available_members=0, member_selection='explicit_members' if 'member_ids' in source.options else 'all_members',
                input_unit='sequences' if source.kind == 'fasta' else 'intervals',
                category=source.options.get('category'), coordinate_systems=set())
        return groups[key]

    subset = source.options.get('member_ids')
    matched = set()
    for (name, scope_id, species, assembly), row, _ in population_rows(source, field, entries):
        coordinate = declaration(source, row, 'coordinate_system', entries)
        group = register(name, scope_id, species, assembly)
        group['available_members'] += 1
        if subset is not None:
            if row['id'] not in subset:
                continue
            matched.add(row['id'])
        group['input_members'] += 1
        if source.role == 'control' and source.kind == 'fasta' and row['sequence'].strip():
            group['nonempty_members'] = group.get('nonempty_members', 0) + 1
        if coordinate is not None:
            group['coordinate_systems'].add(coordinate)
        if source.kind not in ('fasta', 'empty') and coordinate not in COORDINATES:
            if coordinate is not None:
                raise ValueError(f'Invalid {source.role} coordinate convention.')
            missing_coordinates = True
    if subset is not None and matched != subset:
        raise ValueError('Some original members are absent in the exact selected landscape groups or category.')
    if missing_coordinates:
        if interactive:
            field_name = role_argument(source, 'coordinate_system')
            raise ScientificInputRequired(ScientificInputRequirement(field_name, field_name, 'scalar',
                choices=COORDINATES, applicability={'observed_selection': True}))
        raise ValueError(f'{source.role} interval tables require an exact coordinate convention.')
    if source.kind == 'landscape' or not groups and field is None:
        species, assembly = scope(source, {}, entries)
        for name in source.options.get('clusters', (None,)):
            register(name, genome_key(species, assembly, entries), species, assembly)
    for group in groups.values():
        group['coordinate_systems'] = sorted(group['coordinate_systems'])
    return field, groups


def group_labels(groups):
    from collections import Counter
    base = Counter(row['label'] for row in groups)
    for row in groups:
        if base[row['label']] > 1 or row['category'] is not None:
            row['label'] = ' · '.join(filter(None, (row['label'], row['species'], row['assembly'])))
    qualified = Counter(row['label'] for row in groups)
    for row in groups:
        if qualified[row['label']] > 1:
            row['display_source'] = True
            row['label'] += f" · {row['source_role']} / {row['source_name']}"


def group_offer(group):
    name = group.get('value') or group['label']
    if group.get('value') == 'pooled' and 'source_role' not in group:
        name = group['label']
    details = [group[key] for key in ('species', 'assembly') if group.get(key)]
    if group.get('display_source'):
        details.append(group['source_role'] + ' / ' + group['source_name'])
    unit = group.get('input_unit', 'records')
    count = f"{group['input_members']:,} {unit}"
    return dict(value=group['id'], label=' · '.join((name, *details, count)),
                name=name, detail=' · '.join(details), count=count, confirmation_label=group['label'])


def resolve_group(value, groups):
    candidates = [row for row in groups if value == row['id']]
    if not candidates:
        candidates = [row for row in groups if value in (row['label'], row.get('value'))]
    return candidates[0] if len(candidates) == 1 else None


def pooled_population(groups):
    groups = tuple(groups)
    return dict(id=digest(['pooled', sorted(row['id'] for row in groups)]), label='Pooled', value='pooled',
                input_members=sum(row['input_members'] for row in groups))


def populations(args, sources, entries, *, interactive=False, unavailable=()):
    observations = [(source, *observe(source, entries, interactive=interactive)) for source in sources]
    for is_control in (False, True):
        group_labels([group for source, _, groups in observations
                      if (source.role == 'control') == is_control for group in groups.values()])
    selected, controls = [], []
    updated = []
    control_selection_unavailable = False
    for source, field, groups in observations:
        available = list(groups.values())
        if source.kind != 'landscape':
            wanted = source.options.get('groups')
            if isinstance(wanted, str) and wanted != 'all':
                wanted = (wanted,)
            if wanted == 'all':
                chosen = available
            else:
                chosen = [resolve_group(value, available) for value in wanted or ()]
                if (source.role != 'control' and (wanted is None or not all(chosen))
                        and interactive and len(available) > 1):
                    argument = role_argument(source, 'groups')
                    raise ScientificInputRequired(ScientificInputRequirement(argument, argument, 'scalar',
                        applicability={'multiple_selection': [group_offer(row) for row in available],
                                       'select_all': False, 'offer_select_all': True}))
                if wanted is not None and (not chosen or not all(chosen)):
                    if source.role != 'control':
                        raise ValueError(f'Select exact, unambiguous {source.role} groups from the actual source.')
                    control_selection_unavailable = True
                    chosen = available
                if wanted is None:
                    chosen = available
            ids = {row['id'] for row in chosen}
            groups = {key: row for key, row in groups.items() if row['id'] in ids}
        (controls if source.role == 'control' else selected).extend(groups.values())
        updated.append((source, field, groups))
    if interactive and len(selected) > 1 and 'pool' not in args and any(role_argument(s, 'groups') in args for s in sources):
        raise ScientificInputRequired(ScientificInputRequirement('pool', 'pool', 'scalar', choices=(False, True),
            applicability={'observed_selection': True}))
    targets = [pooled_population(selected)] if args.get('pool') and selected else selected
    unavailable = set(unavailable)
    empty = {row['id'] for row in controls
             if not (row.get('nonempty_members', 0) if row['input_unit'] == 'sequences' else row['input_members'])}
    explicit = any(source.role == 'control' for source, _, _ in observations)
    available_controls = [row for row in controls if row['id'] not in empty | unavailable]
    has_unavailable = bool(empty or unavailable or explicit and not controls or control_selection_unavailable)
    declared = args.get('control_bindings') or {}
    bound = {}
    for key, value in declared.items():
        group = resolve_group(key, targets)
        control = None if value == SHUFFLE else resolve_group(value, controls)
        if group is None or group['id'] in bound:
            raise ValueError('Control mappings must identify exact selected primary populations.')
        if value != SHUFFLE and control is None:
            if not explicit:
                raise ValueError('A selected control population is unavailable.')
            has_unavailable = True
            continue
        if control is None or control['id'] not in empty | unavailable:
            bound[group['id']] = SHUFFLE if control is None else control['id']
    if not explicit:
        return updated, bound
    if len(available_controls) == 1 and not declared and not has_unavailable:
        bound = {row['id']: available_controls[0]['id'] for row in targets}
    if len(bound) < len(targets):
        if not interactive:
            if has_unavailable:
                raise ValueError('A supplied control has no usable population. Select another control or explicitly choose native shuffle.')
            raise ValueError('Select an exact control for each primary population or explicitly choose native shuffle.')
        from agent.locales import message
        preferred = [dict(value=SHUFFLE, label=message('en', 'preparation.shuffledControl')),
                     *(group_offer(row) for row in available_controls)]
        raise ScientificInputRequired(ScientificInputRequirement('control_bindings', 'control_bindings', 'scalar',
            applicability={'unavailable_control': has_unavailable,
                           'selection_mapping': [dict(key=row['id'], **{k: v for k, v in group_offer(row).items() if k != 'value'},
                                                      choices=preferred, value=bound.get(row['id'])) for row in targets]}))
    selected_controls = set(bound.values())
    return [(source, field, {key: row for key, row in groups.items() if row['id'] in selected_controls}
              if source.role == 'control' else groups) for source, field, groups in updated], bound


def invalid_interval_controls(observations, genomes, entries):
    """Check selected control coordinates against the same indexed reference as extraction."""
    from pysam import FastaFile

    invalid = set()
    with ExitStack() as stack:
        handles = {}
        for source, field, groups in observations:
            if source.role != 'control' or source.kind in ('empty', 'fasta') or not groups:
                continue
            for (name, scope_id, species, assembly), row, _ in population_rows(source, field, entries):
                population = groups.get((name, scope_id))
                if population is None or population['id'] in invalid:
                    continue
                if scope_id not in handles:
                    genome = genomes[scope_id]['resource']['genome']
                    handles[scope_id] = stack.enter_context(FastaFile(genome['fasta']['path'],
                                                                      filepath_index=genome['fai']['path']))
                try:
                    start = int(row['start']) - int(declaration(source, row, 'coordinate_system', entries) == COORDINATES[1])
                    end = int(row['end'])
                except (TypeError, ValueError):
                    invalid.add(population['id'])
                    continue
                strand = row.get(source.options.get('strand_column') or 'strand') or '.'
                if not sequence_reference.interval_in_reference(handles[scope_id], row['chrom'], start, end, strand):
                    invalid.add(population['id'])
    return invalid


def scopes(source, entries):
    return {scope(source, {}, entries)}


def genome_key(species, assembly, entries):
    observed = next((entry['resource']['species']['taxonomy_id'] for entry in entries
                     if entry['kind'] == 'genome' and same_species(species, entry['resource']['species']['taxonomy_id'], entries)), None)
    return str(observed or taxon(species) or species).casefold() + ':' + str(assembly)


def select_resource(args, entries, answers, field, kind, options, *, key=None, details=None, select_unique=True):
    offer = answers.get(field, {})
    answer = offer.get('parameter_change', {}).get(field, offer.get('value'))
    if key is None:
        current = answer or args.get(field) or args.get('motif_collection')
        bindings = None
    else:
        bindings = dict(args.get(field, {}), **(answer or {}))
        current = bindings.get(key, args.get('genome_resource'))
    matches = [entry for entry in options if current in (entry['id'], entry['label'])]
    if not matches and kind == 'motif_collection' and isinstance(current, str):
        def name(text):
            return re.sub(r'[^a-z0-9]+', '', text.casefold().removesuffix(' motifs').removesuffix(' collection'))
        for entry in options:
            resource = entry['resource']
            for group in {resource['tax_group'], resource['tax_group'].removesuffix('s')}:
                qualified = name(f'{resource["release"]} {resource["collection"]} {group}')
                if name(current) == qualified:
                    matches.append(entry)
                    break
    if current is None and len(options) == 1 and select_unique:
        matches = options
    if len(matches) != 1:
        if not options and details is None:
            raise ScientificDiagnostic('MOTIF_COLLECTION_UNAVAILABLE',
                'Install a qualified motif collection for the selected sequence populations.')
        requirement = dict(port=field, argument=field, kind='resource')
        if options:
            requirement.update(offers=tuple(dict(handle=row['id'], argument=field,
                label=row['label'] + ' · ' + row['version'],
                parameter_change={field: row['id'] if key is None else dict(bindings, **{key: row['id']})})
                for row in options),
                messages=('Select the exact compatible ' + kind.replace('_', ' ') + ' version.',))
        else:
            requirement.update(applicability={'reference_upload': dict(kind=kind, **details,
                selection_key=key, selections=bindings)},
                messages=(f'Add an indexed reference for {details["species"]} ({details["assembly"]}).',))
        raise ScientificInputRequired(ScientificInputRequirement(**requirement), bindings=args)
    entry, = matches
    args[field] = entry['id'] if key is None else dict(bindings, **{key: entry['id']})
    return entry


def bind_resources(args, sources, entries, answers, context=None, *, observations=()):
    taxa, genomes, requested_genomes = set(), {}, {}
    primary_species = set()
    observed = {(source.role, source.path): {(row['species'], row['assembly']) for row in groups.values()}
                for source, _, groups in observations}
    for source in sources:
        for species, assembly in sorted(observed.get((source.role, source.path), scopes(source, entries)), key=str):
            if source.kind not in ('fasta', 'empty'):
                if not species or not assembly:
                    missing = 'species' if not species else 'assembly'
                    if context is not None and source.role == 'primary':
                        raise ScientificInputRequired(*parameter_requirements(context.tool, (missing,)))
                    if context is not None:
                        raise ScientificInputRequired(*parameter_requirements(context.tool, ('input_options',)))
                    raise ValueError(f'{source.role} intervals require independent species and assembly declarations.')
                key = genome_key(species, assembly, entries)
                if key not in requested_genomes:
                    options = [entry for entry in entries if entry['kind'] == 'genome'
                               and entry['resource']['assembly'] == assembly
                               and same_species(species, entry['resource']['species']['taxonomy_id'], entries)]
                    requested_genomes[key] = (species, assembly, options)
                options = requested_genomes[key][2]
                species_id = options[0]['resource']['species']['taxonomy_id'] if options else taxon(species)
            else:
                species_id = taxon(species)
                if species and species_id is None:
                    species_id = next((entry['resource']['species']['taxonomy_id'] for entry in entries
                        if entry['kind'] == 'genome' and same_species(species, entry['resource']['species']['taxonomy_id'], entries)), None)
            if source.role != 'control' and species:
                primary_species.add(str(species))
                if species_id:
                    taxa.add(species_id)
    # Bind uniquely qualified scopes before offering ambiguous scopes. The
    # captured resource answer must carry the complete effective selection.
    ordered = sorted(requested_genomes, key=lambda key: len(requested_genomes[key][2]) != 1)
    for key in ordered:
        species, assembly, options = requested_genomes[key]
        genomes[key] = select_resource(args, entries, answers, 'genome_resources', 'genome', options,
            key=key, details=dict(species=str(species), assembly=assembly))
    panels = [entry for entry in entries if entry['kind'] == 'motif_collection' and
              (not taxa or taxa <= set(entry['resource']['applicable_taxonomy_ids']))]
    collection = select_resource(args, entries, answers, 'motif_collection_id', 'motif_collection', panels,
                                 select_unique=bool(primary_species) or context is None)
    return genomes, collection


def prepare(arguments, context):
    args = dict(arguments)
    entries = library().entries()
    try:
        if args.get('landscape_path') is not None or context.answers.get('landscape_path'):
            args = context.accepted_input('landscape', args)
        if not (source_path(args, 'primary') or args.get('landscape_path')):
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('primary_path',)))
        visible = dict(args)
        for role in (*ROLES, 'landscape'):
            key = role + ('_table_path' if args.get(role + '_table_path') is not None else '_path')
            source = args.get(key)
            if isinstance(source, StepOutputRef):
                if role == 'landscape':
                    name, options = context.selected[source.step_id]
                    _, inherited = ccre._preparation_source(context, name, options)
                    if inherited is None:
                        return args
                    lineage = inherited['species']
                    if name == ccre.MERGE and options.get('mapping'):
                        # A complete confirmed mapping already fixes the actual
                        # future labels. Membership still comes from publication.
                        value = {'result': {'summary': {'clusters': [
                            {'cluster': label} for label in dict.fromkeys(options['mapping'].values())]}}}
                    elif args.get('motif_clusters') == 'all':
                        value = None
                    else:
                        raise ScientificDiagnostic('MOTIF_UPSTREAM_GROUPS_REQUIRED',
                            'Publish the selected cCRE grouping before selecting its actual groups.')
                    clusters, species, category = landscape_options(args, value, lineage, entries)
                    deferred = [Source('primary', '', None, lineage[role], 'landscape')
                                for role in ccre.ROLES if lineage[role]['species'] in species]
                else:
                    props = context.planned(source)
                    known = dict(role_options(args, role))
                    lineage = context.coordinate_context(source, observe=True).get('accepted_source', {})
                    props = {**lineage.get('coordinates', {}), **props}
                    for field in FIELDS:
                        if props.get(field):
                            known.setdefault(field, props[field])
                    inferred = {key: value for key, value in known.items() if key not in role_options(args, role)}
                    if inferred:
                        args['source_declarations'] = dict(args.get('source_declarations', {}), **{role: inferred})
                    # Explicit DNA semantic ports guarantee a sequence input.
                    producer = context.registry.get(context.selected[source.step_id][0])
                    is_fasta = any(port.semantic_type == 'dna_sequences.v1' and
                                   any(item.field_name == source.output_key for item in port.members)
                                   for port in producer.semantic_planning.producer_ports)
                    deferred = [Source(role, '', None, known, 'fasta' if is_fasta else 'bed')]
                visible.pop(key)
                visible.setdefault('_deferred', []).extend(deferred)
            elif source is not None:
                observed = context.existing(source)
                if observed is not None:
                    visible.update({key: observed.path, role + '_sha256': observed.sha256})
                    if role != 'landscape':
                        args.setdefault(role + '_sha256', observed.sha256)
                        observed_kind = input_format(observed.path)
                        if observed_kind != 'fasta':
                            metadata = context.coordinate_context(source, observe=True)
                            declared = role_options(args, role)
                            # Scope defaults can fill missing source metadata.
                            # Per-record declarations in an actual table retain
                            # their own scientific authority.
                            per_row = header(Source(role, observed.path, observed.sha256, {}, observed_kind)) if observed_kind == 'table' else ()
                            inherited = metadata.get('accepted_source', {}).get('coordinates', {})
                            applicable = metadata if role == 'primary' else inherited
                            inferred = {item: applicable[item] for item in ('assembly', 'species', 'coordinate_system')
                                        if applicable.get(item) is not None and item not in declared and item not in per_row}
                            if inferred:
                                for target in (args, visible):
                                    target['source_declarations'] = dict(target.get('source_declarations', {}), **{role: inferred})
        sources = list(independent(visible))
        if visible.get('landscape_path'):
            landscape_sources, _ = landscape(visible, entries)
            sources.extend(landscape_sources)
        observations, bindings = populations(args, sources, entries, interactive=True)
        if bindings:
            args['control_bindings'] = bindings
        genomes, _ = bind_resources(args, sources + visible.get('_deferred', []), entries, context.answers, context,
                                    observations=observations)
        unavailable = invalid_interval_controls(observations, genomes, entries)
        if unavailable:
            populations(args, sources, entries, interactive=True, unavailable=unavailable)
    except ScientificInputRequired as exc:
        raise ScientificInputRequired(*exc.requirements, bindings=args) from exc
    except (OSError, ValueError, KeyError) as exc:
        if isinstance(exc, ScientificDiagnostic):
            raise
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
    return args


MAP_FIELDS = ('record_id', 'source_role', 'source_path', 'source_row', 'original_id', 'group', 'species',
              'assembly', 'chrom', 'start', 'end', 'input_coordinate_system', 'strand', 'length', 'ambiguous_bases',
              'category', 'joint_token', 'original_fields', 'status', 'population_id', 'analysis_population_id')


def rows(source):
    if source.kind == 'empty':
        return
    with open_input(source.path) as stream:
        if source.kind == 'fasta':
            groups = source.options.get('fasta_groups') if source.options.get('group_column') != UNSTRATIFIED else None
            for title, sequence in fasta_records(stream):
                name = title.split(maxsplit=1)[0] if title.split() else ''
                if groups is not None and name not in groups:
                    raise ValueError(f'FASTA record {name} lacks an exact supplied grouping.')
                yield dict(id=title, sequence=sequence, group=groups.get(name) if groups is not None else None)
        elif source.kind == 'landscape':
            for source_row, row in enumerate(table_records(stream, 'landscape'), 1):
                if row['cluster'] not in source.options['clusters']:
                    continue
                category = source.options['category']
                if category == 'shared' and row['category'] != 'shared' or (
                        category == 'species_specific' and row['category'] != source.landscape_role + '_specific'):
                    continue
                match = REGION.fullmatch(row['region'])
                if match is None:
                    raise ValueError('Invalid exact cCRE member interval.')
                yield dict(row, id=row['original_index'], chrom=match[1], start=match[2], end=match[3],
                           original_fields=row, source_row=source_row, group=row['cluster'] + ' · ' + row['species'])
        else:
            yield from table_records(stream, source.kind)


def identities(sources):
    paths = file_closure(source.path for source in sources)
    expected = {source.path: source.sha256 for source in sources if source.sha256}
    if any(row['path'] in expected and expected[row['path']] != row['sha256'] for row in paths):
        raise ValueError('Exact motif sequence or interval source bytes changed.')
    return paths


def prepare_sequences(args, sources, genomes, entries, root, *, observations=None):
    """Stream original records into complete FASTA files and a lossless row map."""
    from pysam import FastaFile

    if observations is None:
        observations, _ = populations(args, sources, entries)
    groups, controls = {}, {}
    genome_keys = {}
    start_time = monotonic()
    genome_handles = {}
    with ExitStack() as stack:
        mapping = stack.enter_context(gzip.open(root / 'sequence-records.tsv.gz', 'wt', newline='', encoding='utf-8'))
        writer = csv.DictWriter(mapping, fieldnames=MAP_FIELDS, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        record_index = 0

        def register(target, source, population_id, label):
            prefix = 'control' if source.role == 'control' else 'group'
            directory = root / (prefix + '-' + str(len(target) + 1))
            directory.mkdir()
            name = 'control.fasta' if source.role == 'control' else 'primary.fasta'
            stream = stack.enter_context((directory / name).open('w', encoding='utf-8', newline='\n'))
            return dict(directory=directory, filename=name, stream=stream, sequences=0, bases=0,
                        ambiguous_bases=0, invalid_coordinates=0, unresolved_contigs=0,
                        species=set(), populations=[], population_id=population_id, name=label)

        pooled = pooled_population(row for source, _, observed in observations if source.role != 'control'
                                   for row in observed.values()) if args.get('pool') else None
        for source, field, observed in observations:
            target = controls if source.role == 'control' else groups
            pool = pooled if source.role != 'control' else None
            for population in observed.values():
                identity = pool['id'] if pool else population['id']
                if identity not in target:
                    label = pool['label'] if pool else population['label']
                    target[identity] = register(target, source, identity, label)
                summary = target[identity]
                summary['populations'].append(population)
                if population['species']:
                    summary['species'].add(str(population['species']))
            for (name, scope_id, species, assembly), row, index in population_rows(source, field, entries):
                cancellation_checkpoint()
                population = observed.get((name, scope_id))
                subset = source.options.get('member_ids')
                if population is None or subset is not None and row['id'] not in subset:
                    continue
                identity = pool['id'] if pool else population['id']
                summary = target[identity]
                coordinate = declaration(source, row, 'coordinate_system', entries)
                record_index += 1
                record_id = f'agentseq{record_index:012d}'
                strand = row.get(source.options.get('strand_column') or 'strand') or '.'
                status = 'prepared'
                sequence = row.get('sequence', '')
                if source.role == 'control' and source.kind == 'fasta' and not sequence.strip():
                    status = 'empty_sequence'
                if source.kind != 'fasta':
                    if coordinate not in COORDINATES:
                        raise ValueError(f'{source.role} interval tables require an exact coordinate convention.')
                    if (species, assembly) not in genome_keys:
                        genome_keys[species, assembly] = genome_key(species, assembly, entries)
                    key = genome_keys[species, assembly]
                    if key not in genome_handles:
                        genome = genomes[key]['resource']['genome']
                        genome_handles[key] = stack.enter_context(FastaFile(genome['fasta']['path'],
                                                                          filepath_index=genome['fai']['path']))
                    fasta = genome_handles[key]
                    try:
                        sequence = sequence_reference.extract(fasta, row['chrom'],
                            int(row['start']) - int(coordinate == COORDINATES[1]), int(row['end']), strand)
                    except (ValueError, KeyError):
                        status = 'unresolved_contig' if row.get('chrom') not in fasta.references else 'invalid_coordinates'
                        summary['unresolved_contigs' if status == 'unresolved_contig' else status] += 1
                length = sum(not char.isspace() for char in sequence)
                ambiguous = sum(not char.isspace() and char.upper() not in 'ACGT' for char in sequence)
                writer.writerow(dict(record_id=record_id, source_role=source.landscape_role or source.role,
                    source_path=Path(source.path).name, source_row=index, original_id=row.get('id'), group=summary['name'], species=species,
                    assembly=assembly, chrom=row.get('chrom'), start=row.get('start'), end=row.get('end'),
                    input_coordinate_system=coordinate, population_id=population['id'], analysis_population_id=identity,
                    strand=strand, length=length, ambiguous_bases=ambiguous,
                    category=row.get('category'), joint_token=row.get('joint_token'), status=status,
                    original_fields=json.dumps(row.get('original_fields', {k: v for k, v in row.items() if k != 'sequence'}),
                                               ensure_ascii=False)))
                if status == 'prepared':
                    summary['stream'].write(f'>{record_id}\n{sequence}\n')
                    summary['sequences'] += 1
                    summary['bases'] += length
                    summary['ambiguous_bases'] += ambiguous
    for summary in (*groups.values(), *controls.values()):
        summary.pop('stream')
        summary['species'] = sorted(summary['species'])
    return groups, controls, monotonic() - start_time
