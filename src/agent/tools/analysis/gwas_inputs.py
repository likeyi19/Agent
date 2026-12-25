"""Bind GWAS populations to original intervals, never to joint-token counts."""
import re
from collections import defaultdict

from agent.orchestration.scientific_inputs import (
    ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement, parameter_requirements,
)
from agent.schemas import StepOutputRef
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins as file_pins
from agent.tools.data.scatac_reference import standardized_scope_mappings
from . import ccre_evolution as ccre, ccre_refinement, motif_inputs as intervals

ROLES = ('target', 'background', 'snps')
NUCLEOTIDES = frozenset('ACGT')


def population_ids(args):
    selected = args.get('population_ids') or ()
    return (selected,) if isinstance(selected, str) else selected


def selected_parameter(argument, args):
    if argument in ('catalog_resource', 'catalog_traits', 'ontology_scope'):
        # The scope-aware owner supplies the indexed picker when it applies.
        return True
    if argument == 'landscape_populations':
        return bool(population_ids(args))
    if argument == 'population_ids':
        return bool((args.get('landscape_populations') or {}).get('entries'))
    return False


def catalog_choice(options, key, selections):
    chosen = selections.get(key)
    if chosen is not None:
        for entry in options:
            if entry['id'] == chosen:
                return entry['id']
        raise ValueError('The selected association resource is no longer applicable to its genomic scope.')
    field = 'association_selections'
    raise ScientificInputRequired(ScientificInputRequirement(field, field, 'resource', member=key,
        offers=tuple(dict(handle=e['id'], label=f"{e['label']} · {e['version']} · {e['resource']['species']} "
            f"({e['resource']['assembly']})", argument=field, value=dict(selections, **{key: e['id']})) for e in options),
        messages=(f'Select an installed association resource for {key}.',)))


def prepare_catalog(args, scope_groups, supplied_scopes):
    from .gwas_catalog import bind_traits, installed_catalogs, matching_catalogs
    from .gwas_coordinates import chains

    targets = set().union(*scope_groups)
    conversions = chains(args.get('chain_resources'))
    coverage = defaultdict(set)
    for source, destination in conversions:
        coverage[source].add(destination)

    def applies(scope):
        return ({scope} | coverage[scope]) & targets

    covered = set().union(*(applies(scope) for scope in supplied_scopes))
    if any(not applies(scope) for scope in supplied_scopes):
        raise ValueError('Supplied association loci have a genomic scope incompatible with the selected populations.')
    explicit = args.get('catalog_resource') or args.get('catalog_traits') or args.get('association_p_max') is not None
    selections = args.get('association_selections') or {}
    if not (explicit or selections) and all(group & covered for group in scope_groups):
        args.pop('catalog_binding', None)
        return
    entries = installed_catalogs()
    by_id = {entry['id']: entry for entry in entries}
    compatible = {key: applies(scope_id(row['resource']['species'], row['resource']['assembly']))
                  for key, row in by_id.items()}
    chosen = {}
    if explicit:
        matches = matching_catalogs(entries, args.get('catalog_resource'))
        if args.get('catalog_resource') and not matches:
            raise ValueError('Select one exact installed GWAS Catalog release.')
        candidates = [entry for entry in matches if compatible[entry['id']]]
        if not candidates:
            raise ValueError('The requested indexed association resource or traits have no compatible selected genomic scope.')
        requested = args.get('catalog_resource')
        exact = [e['id'] for e in candidates if requested and requested in (e['id'], e['label'], e['version'])]
        identity = exact[0] if len(exact) == 1 else catalog_choice(candidates, 'requested association resource', selections)
        chosen[identity] = args.get('catalog_traits')
        covered.update(compatible[identity])
    for key, value in selections.items():
        identity = value if isinstance(value, str) else key
        if not compatible.get(identity):
            raise ValueError('A selected association resource is incompatible with the selected genomic scopes.')
        chosen.setdefault(identity, None)
        covered.update(compatible[identity])

    def describe(group):
        names = standardized_scope_mappings()['species']
        return ' or '.join(f"{names.get(f'NCBITaxon:{species}', species)} ({assembly})"
                           for species, assembly in sorted(group))

    pending = [(group, [entry for entry in entries if group & compatible[entry['id']]])
               for group in scope_groups if not group & covered]
    missing = sorted((group for group, options in pending if not options), key=describe)
    if missing:
        labels = [describe(group) for group in missing]
        raise ScientificInputRequired(ScientificInputRequirement('snps', 'snps_path', 'external_input',
            applicability={'association_scopes': labels, 'association_source_scopes': [sorted(
                group | {source for source, destination in conversions if destination in group})
                for group in missing]},
            messages=('Supply trait-associated genomic coordinates for ' + ', '.join(labels) + '.',)))
    for group, options in sorted(pending, key=lambda item: (len(item[0]), len(item[1]), describe(item[0]))):
        if not group & covered:
            identity = catalog_choice(options, describe(group), selections)
            chosen[identity] = None
            covered.update(compatible[identity])

    args['catalog_binding'] = {identity: bind_traits(by_id[identity], selections.get(identity, queries),
        args.get('ontology_scope', 'exact'), args.get('association_p_max'), member=identity)
        for identity, queries in chosen.items()}


def scope_id(species, assembly):
    if not species or not assembly:
        raise ValueError('Declare species and genome assembly for each interval or SNP source.')
    taxon = intervals.taxon(str(species))
    assembly = str(assembly).casefold()
    if taxon == 9606 and assembly in ('hg38', 'grch38', 'grch38.p14'):
        assembly = 'grch38-primary'
    return str(taxon or str(species).casefold()), assembly


def chrom_name(value, scope):
    if not value or not re.fullmatch(r'[A-Za-z0-9_.|+-]+', value):
        raise ValueError(f'Invalid chromosome name: {value!r}.')
    if scope == ('9606', 'grch38-primary'):
        primary = value.removeprefix('chr')
        if primary in {*(str(number) for number in range(1, 23)), 'X', 'Y', 'M', 'MT'}:
            return 'chr' + ('M' if primary == 'MT' else primary)
    return value


def settings(args, role):
    result = {key: args[key] for key in ('species', 'assembly', 'coordinate_system') if key in args}
    result.update((args.get('source_declarations') or {}).get(role, {}))
    result.update((args.get('input_options') or {}).get(role, {}))
    return result


def source_info(args, role):
    path = args.get(role + '_path')
    if not path:
        return None
    pin, = file_pins([path])
    if args.get(role + '_sha256', pin['sha256']) != pin['sha256']:
        raise ValueError(f'The selected {role} file changed.')
    return pin


def normalize(source, row):
    species, assembly = intervals.scope(source, row, ())
    scope = scope_id(species, assembly)
    coordinate = intervals.declaration(source, row, 'coordinate_system')
    if coordinate not in intervals.COORDINATES:
        raise ValueError(f'Declare an exact coordinate convention for {source.role}.')
    start, end = int(row['start']) - (coordinate == 'one_based_closed'), int(row['end'])
    if not 0 <= start < end:
        raise ValueError(f'Invalid {source.role} interval: {row["chrom"]}:{row["start"]}-{row["end"]}.')
    return scope, (chrom_name(row['chrom'], scope), start, end)


def read_populations(args, role, pin, *, scopes_only=False):
    path = pin['path']
    kind = intervals.input_format(path)
    if kind not in ('bed', 'table', 'empty'):
        raise ValueError('Genomic interval sources must be BED or headered interval tables.')
    source = intervals.Source(role, path, pin['sha256'], settings(args, role), kind)
    group_field = intervals.grouping_field(source, False)
    if role == 'background' and group_field:
        raise ValueError('Supply one reference population or explicitly declare its file unstratified.')
    populations = {}
    for number, row in enumerate(intervals.rows(source), 1):
        if scopes_only:
            scope = scope_id(*intervals.scope(source, row, ()))
        else:
            scope, locus = normalize(source, row)
        group = row.get(group_field) if group_field else None
        if group_field and not group:
            raise ValueError(f'Missing value of {group_field} in {role} source.')
        key = digest(['gwas-interval-population-v1', role, pin['sha256'], group_field, group, scope,
                      intervals.declaration(source, row, 'coordinate_system')])
        population = populations.setdefault(key, dict(id=key, label=group or role.title(), scope=scope,
            source=pin, rows=[], group=group))
        if not scopes_only:
            population['rows'].append((*locus, str(number), row.get('id') or str(number), None))
    if not populations:
        scope = scope_id(source.options.get('species'), source.options.get('assembly'))
        key = digest(['gwas-empty-interval-population-v1', role, pin['sha256'], scope])
        populations[key] = dict(id=key, label=role.title(), scope=scope, source=pin, rows=[], group=None)
    return list(populations.values())


def target_populations(args, pin, *, scopes_only=False):
    populations = read_populations(args, 'target', pin, scopes_only=scopes_only)
    groups = args.get('target_groups') or ()
    if isinstance(groups, str):
        groups = (groups,)
    if not groups or tuple(groups) == ('all',):
        return populations
    if set(groups) - {value for row in populations for value in (row['id'], row['group'])}:
        raise ValueError('A selected target group did not match the actual input.')
    return [row for row in populations if row['id'] in groups or row['group'] in groups]


def read_user_traits(args, pin, *, scopes_only=False):
    options = settings(args, 'snps')
    with intervals.open_input(pin['path']) as stream:
        first = next((line for line in stream if intervals.meaningful(line) or line.startswith('##fileformat=VCF')), '')
    vcf = first.startswith('##fileformat=VCF')
    columns = set(re.split(r'[\t,]', first.casefold().strip()))
    positioned = 'chrom' in columns and bool(columns & {'position', 'pos'}) and not {'start', 'end'} <= columns
    kind = 'vcf' if vcf else 'table' if positioned else intervals.input_format(pin['path'])
    source = intervals.Source('snps', pin['path'], pin['sha256'], options, kind)
    traits = {}
    evidence = []
    default_scope = scope_id(options.get('species'), options.get('assembly')) if vcf or kind == 'empty' else None
    group_field = options.get('group_column', 'trait')
    default_label = options.get('label', 'Supplied SNPs')
    if kind == 'fasta':
        raise ValueError('Recognized SNP inputs are single-base BED, headered coordinates or VCF.')
    if scopes_only:
        if default_scope:
            return {default_scope}
        return {scope_id(*intervals.scope(source, row, ())) for row in intervals.rows(source)} or {
            scope_id(options.get('species'), options.get('assembly'))}

    def trait(scope, label):
        identity = digest(['gwas-user-trait-v1', pin['sha256'], scope, label, options])
        return traits.setdefault(identity, dict(id=identity, scope=scope, label=label, loci=set(), source=pin))

    with intervals.open_input(pin['path']) as stream:
        if vcf:
            for number, line in enumerate(stream, 1):
                if line.startswith('#'):
                    continue
                chrom, pos, rsid, ref, alt, *_ = line.rstrip('\r\n').split('\t')
                start = int(pos) - 1
                locus = (chrom_name(chrom, default_scope), start, start + 1)
                if start < 0:
                    raise ValueError('VCF POS must be positive.')
                alleles = alt.upper().split(',')
                status = ('qualified' if ref.upper() in NUCLEOTIDES and all(
                    base in NUCLEOTIDES - {ref.upper()} for base in alleles) else 'non_snp')
                selected = trait(default_scope, default_label)
                if status == 'qualified':
                    selected['loci'].add(locus)
                evidence.append((selected['id'], number, status, *locus, rsid, line.rstrip('\r\n')))
        else:
            for number, row in enumerate(intervals.table_records(stream, kind), 1):
                if positioned:
                    coordinates = {key.casefold(): value for key, value in row.items()}
                    row['chrom'] = coordinates['chrom']
                    position = int(coordinates.get('position', coordinates.get('pos')))
                    coordinate = intervals.declaration(source, row, 'coordinate_system')
                    if coordinate not in intervals.COORDINATES:
                        raise ValueError('Declare an exact coordinate convention for the SNP position table.')
                    row = dict(row, start=position, end=position + (coordinate == 'zero_based_half_open'))
                scope, locus = normalize(source, row)
                selected = trait(scope, row.get(group_field) or default_label)
                ref, alt = row.get('ref'), row.get('alt')
                valid = (not ref and not alt or (ref or '').upper() in NUCLEOTIDES and bool(alt) and all(
                    base in NUCLEOTIDES - {ref.upper()} for base in alt.upper().split(',')))
                status = 'qualified' if locus[2] - locus[1] == 1 and valid else 'non_snp'
                if status == 'qualified':
                    selected['loci'].add(locus)
                evidence.append((selected['id'], number, status, *locus, row.get('id', ''), row))
    if not traits:
        trait(default_scope or scope_id(options.get('species'), options.get('assembly')), default_label)
    return list(traits.values()), evidence


def landscape_info(args):
    path, sha = args['landscape_path'], args['landscape_sha256']
    value = ccre._published_source(ccre.MACRO, path, sha)
    lineage = value['provenance']['model']
    embedding = ccre_refinement.embeddings(value)
    model = ccre.posttrained(lineage['model_manifest_path'], lineage['model_manifest_sha256'])
    if ccre.model_lineage(model, lineage['model_manifest_path'], lineage['model_manifest_sha256']) != lineage:
        raise ValueError('The landscape does not bind the exact original model vocabularies.')
    pins = ccre._pins(value, (role + '-cluster-members.tsv.gz' for role in ccre.ROLES))
    beds = ccre._pins(model, ('anchor.bed', 'vocabulary.bed'))
    return value, lineage, embedding, pins, beds


def member_selections(args, *, counts_only=False):
    if counts_only:
        path, sha = args['landscape_path'], args['landscape_sha256']
        value = ccre._published_source(ccre.MACRO, path, sha)
        lineage = value['provenance']['model']
        pins = ccre._pins(value, (role + '-cluster-members.tsv.gz' for role in ccre.ROLES))
        source_pins = list(pins.values())
        beds = {}
    else:
        _, lineage, embedding, pins, beds = landscape_info(args)
        source_pins = [*pins.values(), *beds.values(), embedding,
            dict(path=args['landscape_path'], sha256=args['landscape_sha256']),
            dict(path=lineage['model_manifest_path'], sha256=lineage['model_manifest_sha256'])]
    actual = {row['path']: row['sha256'] for row in file_pins(pin['path'] for pin in source_pins)}
    if any(actual[pin['path']] != pin['sha256'] for pin in source_pins):
        raise ValueError('An accepted model or landscape file changed on disk.')
    selections, backgrounds = {}, {}
    wanted = population_ids(args)
    declarations = (args.get('landscape_populations') or {}).get('entries', ())
    if any(not isinstance(decl, dict) or not decl.get('cluster') or decl.get('category') not in intervals.CATEGORIES
           or (decl['category'] == 'species_specific') != bool(decl.get('species')) for decl in declarations):
        raise ValueError('Each landscape entry needs an actual cluster, category and species only if species-specific.')
    offering = counts_only and not (wanted or declarations)
    matched, selection_cache = set(), {}
    for role, bed_name in zip(ccre.ROLES, ('anchor.bed', 'vocabulary.bed')):
        meta = lineage['species'][role]
        species, assembly = meta['species'], meta['assembly']
        scope = scope_id(species, assembly)
        if not counts_only:
            pin = beds[bed_name]
            background = dict(id=digest(['gwas-vocabulary-v1', scope, pin['sha256']]), label=species + ' original vocabulary',
                              source=pin, scope=scope, rows=[], group=None)
            with intervals.open_input(pin['path']) as stream:
                for index, row in enumerate(intervals.table_records(stream, 'bed')):
                    background['rows'].append((chrom_name(row['chrom'], scope), int(row['start']), int(row['end']),
                                               str(index), str(index), None))
            if len(background['rows']) != meta['n_features']:
                raise ValueError('Original vocabulary differs from accepted model feature count.')
            backgrounds[role] = background
        pin = pins[role + '-cluster-members.tsv.gz']
        with intervals.open_input(pin['path']) as stream:
            for row in intervals.table_records(stream, 'landscape'):
                cluster = row['cluster']
                shared = row['category'] == 'shared'
                category = 'shared' if shared else 'species_specific'
                if row['category'] not in ('shared', role + '_specific'):
                    raise ValueError('Unexpected original cCRE member category.')
                for mode in (category, 'all') if declarations else (category,):
                    selected_species = species if mode == 'species_specific' else None
                    cache_key = cluster, mode, selected_species
                    if cache_key not in selection_cache:
                        key = digest(['gwas-landscape-population-v1', args['landscape_sha256'], *cache_key])
                        bindings = {index for index, decl in enumerate(declarations)
                                    if str(decl['cluster']) in (cluster, 'all') and decl['category'] == mode
                                    and (mode != 'species_specific' or intervals.same_species(decl['species'], species))}
                        matched.update(bindings)
                        selection_cache[cache_key] = key if offering or key in wanted or bindings else None
                    if (key := selection_cache[cache_key]) is None:
                        continue
                    item = selections.setdefault(key, dict(id=key, cluster=cluster, category=mode, species=selected_species,
                        label=' · '.join(filter(None, (cluster, mode.replace('_', ' '), selected_species))), projections={}))
                    projection = item['projections'].setdefault(role, dict(id=digest([key, role, scope]),
                        scope=scope, species=species, assembly=assembly, source=pin, rows=[], count=0,
                        background=backgrounds.get(role), role=role))
                    projection['count'] += 1
                    if counts_only:
                        continue
                    index = int(row['original_index'])
                    region = intervals.REGION.fullmatch(row['region'])
                    if region is None or not 0 <= index < len(background['rows']):
                        raise ValueError('Member does not address an original vocabulary interval.')
                    locus = (chrom_name(region[1], scope), int(region[2]), int(region[3]))
                    if locus != background['rows'][index][:3]:
                        raise ValueError('Member coordinates differ from accepted original vocabulary.')
                    projection['rows'].append((*locus, str(index), row['original_index'], row['joint_token']))
    if set(wanted) - selections.keys():
        raise ValueError('A selected population is absent from the exact landscape.')
    if len(matched) != len(declarations):
        raise ValueError('A requested cluster/category/species combination is not present in the exact landscape.')
    return list(selections.values()), source_pins


def population_choices(args):
    selections, _ = member_selections(args, counts_only=True)
    return [dict(value=row['id'], label=row['label'], cluster=row['cluster'], category=row['category'],
                 species=row['species'], detail=' · '.join(
                     f"{part['species']}: {part['count']:,} intervals" for part in row['projections'].values()))
            for row in selections]


def population_scope_groups(populations):
    groups = defaultdict(set)
    for population in populations:
        identity = population['population_id'] if population.get('category') in ('shared', 'all') else population['id']
        groups[identity].add(population['scope'])
    return {frozenset(scopes) for scopes in groups.values()}


def association_source_offers(offers, args, source_scope_groups):
    required = [{tuple(scope) for scope in group} for group in source_scope_groups]
    interval_sources = {str(args.get(role + '_path')) for role in ('target', 'background')}
    matches = []
    for offer in offers:
        pin = offer['component']
        if pin['path'] in interval_sources:
            continue
        try:
            scopes = read_user_traits(args, pin, scopes_only=True)
        except ValueError:
            # An offered attachment can still need explicit coordinate declarations.
            pass
        except OSError:
            continue
        else:
            if any(not scopes & group for group in required):
                continue
        matches.append(offer)
    return tuple(matches)


def prepare(arguments, context):
    args = dict(arguments)
    try:
        if args.get('plot_source_path'):
            return context.accepted_input('plot_source', args)
        if args.get('landscape_path') is not None or context.answers.get('landscape_path'):
            args = context.accepted_input('landscape', args)
        landscape = args.get('landscape_path')
        if isinstance(landscape, StepOutputRef):
            raise ScientificDiagnostic('GWAS_UPSTREAM_GROUPS_REQUIRED',
                                       'Publish the selected cCRE grouping before using its original members.')
        if not landscape and not args.get('target_path'):
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('target_path',)))
        if not landscape and not args.get('background_path'):
            raise ScientificInputRequired(*parameter_requirements(context.tool, ('background_path',)))
        visible = dict(args)
        if landscape:
            observed = context.existing(landscape)
            if observed:
                visible.update(landscape_path=observed.path, landscape_sha256=observed.sha256)
        if landscape and not ((args.get('landscape_populations') or {}).get('entries') or population_ids(args)):
            offers = population_choices(visible)
            raise ScientificInputRequired(ScientificInputRequirement('population_ids', 'population_ids', 'scalar',
                applicability={'selection_builder': dict(items=offers, fields=[
                    dict(key='cluster', label='Cluster'), dict(key='category', label='Category',
                        labels={'shared': 'Shared', 'species_specific': 'Species-specific'}),
                    dict(key='species', label='Species', when={'category': 'species_specific'})])},
                messages=('Add the actual regulatory populations to analyze.',)))
        pins = {}
        for role in ROLES:
            source = args.get(role + '_path')
            if source is None:
                continue
            observed = context.existing(source)
            if observed is not None:
                pins[role] = dict(path=observed.path, sha256=observed.sha256)
                args[role + '_sha256'] = observed.sha256
            metadata = context.coordinate_context(source, observe=True)
            props = dict(metadata.get('accepted_source', {}).get('coordinates', {}))
            if role == 'target':
                props.update({key: metadata[key] for key in ('species', 'assembly', 'coordinate_system') if metadata.get(key)})
            inferred = {key: value for key, value in props.items() if key not in settings(args, role)}
            if inferred:
                declarations = args.get('source_declarations', {})
                args['source_declarations'] = dict(declarations, **{role: dict(declarations.get(role, {}), **inferred)})
        if landscape:
            selected, _ = member_selections(visible, counts_only=True)
            populations = [dict(part, population_id=row['id'], category=row['category'])
                           for row in selected for part in row['projections'].values()]
        elif 'target' in pins:
            populations = target_populations(args, pins['target'], scopes_only=True)
        else:
            options = settings(args, 'target')
            missing = tuple(key for key in ('species', 'assembly') if not options.get(key))
            if missing:
                raise ScientificInputRequired(*parameter_requirements(context.tool, missing))
            populations = [dict(id='target', scope=scope_id(options['species'], options['assembly']))]
        if not populations:
            raise ValueError('No exact target populations were selected.')
        supplied_scopes = set()
        if 'snps' in pins:
            supplied_scopes = read_user_traits(args, pins['snps'], scopes_only=True)
        elif args.get('snps_path'):
            options = settings(args, 'snps')
            if not (options.get('species') and options.get('assembly')):
                raise ScientificInputRequired(*parameter_requirements(context.tool, ('input_options',)))
            supplied_scopes.add(scope_id(options['species'], options['assembly']))
        prepare_catalog(args, population_scope_groups(populations), supplied_scopes)
        return args
    except ScientificInputRequired as exc:
        raise ScientificInputRequired(*exc.requirements, bindings=args) from exc
    except (KeyError, OSError, ValueError) as exc:
        if isinstance(exc, ScientificDiagnostic):
            raise
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', str(exc)) from exc
