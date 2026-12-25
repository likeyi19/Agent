"""Project captured raw files and existing reference resources into native ports.

This adapter selects no scientific functions and executes no scientific work.
"""
from dataclasses import asdict
from pathlib import Path

from agent.schemas.orchestration import _serialize
from agent.orchestration.semantic_compiler import ScientificInputRequired, ScientificInputRequirement
from agent.orchestration.scientific_inputs import ScientificDiagnostic

def historical_binding(owner, records, binding):
    """Read captured legacy source associations; never authorize new consumption.

    Session replay separately checks exact typed intent and accepted execution.
    There are no legacy input builders, workflow guards or scientific file reads.
    """
    from .local_resources import ResourceAdmissionError
    values = _serialize(binding.execution_inputs)
    def invalid(): raise ResourceAdmissionError('LOCAL_RESOURCE_BINDING_INVALID')
    if binding.composition is None and binding.tool_name == 'prepare_scATAC_fragments':
        spec=owner._group_registry().get(binding.tool_name)
        known=dict(spec.required_arguments) | dict(spec.optional_arguments)
        if set(values)-set(known) or set(spec.required_arguments)-{'output_dir'}-set(values): invalid()
        for name,value in values.items():
            try: known[name].validate(name,value)
            except (TypeError,ValueError): invalid()
        return values
    if len(records) != 1: invalid()
    record=records[0]
    source = dict(source_path=record.source_path,source_sha256=record.source_sha256)
    if record.source_index is not None:
        source.update(source_index_path=record.source_index['path'],source_index_sha256=record.source_index['sha256'])
    if any(values.get(k) != v for k,v in source.items()): invalid()
    return values


# Native task resource projection. This is a view of ScientificResourceLibrary
# and captured InputSets, not another catalog or scientific qualification pass.
def _context_matches(row, receipt):
    from agent.tools.data.scatac_reference import species_match
    # Unknown declarations are not biological mismatches; known declarations
    # remain authoritative. Exact component identity owns alias equivalence.
    for key in ('species','assembly'):
        declared = receipt.get(key)
        if declared is None: continue
        if key == 'species':
            if not species_match(row.get(key), declared):
                return False
            continue
        expected = declared
        if row.get(key) != expected:
            if key != 'assembly' or row.get('component_identity_version', 1) < 2:
                return False
            def genome_identity(candidate):
                components = candidate.get('components', {})
                fasta, sizes = components.get('reference', {}), components.get('chrom_sizes', {})
                return (fasta.get('sha256'), sizes.get('sha256'), sizes.get('ordered_sizes'))
            identity = genome_identity(row)
            if (not all(identity) or not any(other is not None and other.get('component_identity_version', 1) >= 2 and other.get('assembly') == expected
                    and species_match(other.get('species'), row.get('species')) and genome_identity(other) == identity
                    for other in receipt.get('catalog', {}).values())):
                return False
    return True


def coordinates(rows):
    """Common declared coordinates of exact qualified resource choices."""
    rows = [row for row in rows if row is not None]
    result = {}
    from agent.tools.data.scatac_reference import species_match
    for key in ('species', 'assembly', 'tissue_context'):
        if rows and rows[0].get(key) is not None and all(
                species_match(row.get(key), rows[0][key]) if key == 'species' else row.get(key) == rows[0][key]
                for row in rows):
            value = rows[0][key]
            if key == 'species' and isinstance(value, dict):
                value = next((name for name in ('human', 'mouse') if species_match(name, value)),
                             value['scientific_name'])
            result[key] = value
    return result


def _component(receipt, port, description='The exact reference file for this native input.', *, require_assembly=True):
    from agent.tools.analysis.snapatac_raw import PORTS
    def missing(messages, options=()):
        offers = tuple(dict(option, component=_serialize(row['components'][port]), reference_component=True)
                       for option in options
                       for row in (receipt['catalog'][option['handle']],))
        return ScientificInputRequired(ScientificInputRequirement(
            port, 'reference_path' if port == 'reference' else PORTS[port][0], dependencies=('source:bytes', 'declaration:species', 'declaration:assembly',
                *(['reference:fasta'] if port == 'chrom_sizes' else []),
                *('declaration:' + field for field in {
                    'peaks': ('feature_source', 'feature_category'),
                    'chrom_sizes': ('genome_source', 'genome_index_source'),
                    'reference': ('genome_source', 'genome_index_source'),
                }.get(port, ()))),
            applicability={key: _serialize(receipt.get(key)) for key in ('species', 'assembly', 'source_reference')},
            offers=offers, messages=tuple(messages)))
    if require_assembly and port == 'gene_anno' and not receipt.get('assembly'):
        raise missing(['Establish the source genome assembly from consistent source metadata or an explicit researcher declaration before selecting a gene annotation reference.'])
    requested = receipt.get('component_selections', {}).get(port)
    mapped = receipt.get('source_reference') if port == 'chrom_sizes' else None
    def applicable(key, row):
        return (row and port in row['components'] and _context_matches(row, receipt)
                and (not mapped or row['components'][port].get('fasta_sha256') == mapped['sha256'])
                and (port not in receipt.get('eligible_components', {}) or key in receipt['eligible_components'][port]))
    catalog = receipt['catalog']
    if requested is not None and applicable(requested, catalog.get(requested)):
        return catalog[requested]['components'][port], requested, 'explicit'
    options = [dict(handle=key, label=row['label'], description=description, port=port)
               for key, row in catalog.items() if applicable(key, row)]
    message = ('The selected reference is unavailable or incompatible with the source genome.'
               if requested is not None else f'Select the {port} reference. {description}')
    raise missing([message], options)


def gene_annotation_component(receipt, source, *, source_sha256=None, supplied=None, supplied_sha256=None):
    """Qualify a GTF choice against this consumer's source claims and bytes."""
    from agent.tools._file_identity import checked_file, file_sha256
    from agent.tools.analysis.sequence_reference import assembly_observations, assembly_labels_match
    receipt = dict(receipt)
    def missing(message):
        return ScientificInputRequired(ScientificInputRequirement('gene_anno', 'gene_anno_path',
            dependencies=('source:bytes', 'declaration:species', 'declaration:assembly'),
            applicability=dict(assembly=receipt.get('assembly')), messages=(message,)))
    observations = None
    if isinstance(source, (str, Path)):
        observations = assembly_observations(source, source_sha256)
    mapped = receipt.get('source_reference')
    mapped_labels = set()
    if mapped is not None:
        for row in receipt['catalog'].values():
            if row is None or row.get('component_identity_version', 1) < 2:
                continue
            components = row['components']
            fasta, sizes = components.get('reference', {}), components.get('chrom_sizes', {})
            if ((fasta.get('path'), fasta.get('sha256')) == (mapped['path'], mapped['sha256'])
                    and sizes.get('fasta_sha256') == mapped['sha256'] and sizes.get('ordered_sizes')
                    and sizes.get('sha256') and row.get('assembly')):
                mapped_labels.add(row['assembly'])
        if mapped_labels:
            observations = dict(observations or dict(observations=[]), planned_mapping_reference=_serialize(mapped))
    claims = [] if observations is None else observations['observations']
    labels = {value for row in claims for value in row['values']}
    labels.update(mapped_labels)
    if receipt.get('source_assembly') is not None:
        labels.add(receipt['source_assembly'])
    declared_labels = labels | ({receipt['assembly']} if receipt.get('assembly') is not None else set())
    if not assembly_labels_match(declared_labels, receipt['catalog'].values()):
        raise missing('Declared assembly conflicts with source assembly observations; no exact qualified reference establishes equivalence.')
    if labels:
        if receipt.get('assembly') is None and not mapped_labels and not any(row['complete'] for row in claims if row['values']):
            raise missing('Incomplete source assembly observations require an explicit researcher assembly declaration.')
        receipt['assembly'] = receipt.get('assembly') or sorted(labels)[0]
        receipt.setdefault('eligible_components', {})['gene_anno'] = [key for key,row in receipt['catalog'].items()
            if row is not None and all(_context_matches(row, dict(receipt, assembly=label)) for label in labels)]
    if supplied is not None:
        if receipt.get('assembly') is None:
            raise missing('Establish the source genome assembly to use the supplied gene annotation in its coordinate system.')
        sha256 = supplied_sha256 or file_sha256(supplied)
        checked_file(supplied, sha256)
        known = [row for row in receipt['catalog'].values() if row is not None
                 and row['components'].get('gene_anno', {}).get('sha256') == sha256]
        if known and not any(_context_matches(row, receipt) for row in known):
            raise missing('The supplied gene annotation conflicts with the source genome assembly.')
        return dict(path=str(supplied), sha256=sha256), None, 'supplied_file', observations, receipt['assembly']
    component, chosen, reason = _component(receipt, 'gene_anno',
        'Native Gene Activity requires its applicable gene annotation reference.')
    return component, chosen, reason, observations, receipt['assembly']


def bind_operation(tool_name, function, arguments, receipt, *, step_id, bindings=None):
    """Resolve one selected operation's exact native inputs, without a Plan."""
    from agent.tools.analysis.snapatac_raw import APPLIES, PORTS, peak_region_key
    from agent.schemas import StepOutputRef, PriorOutputRef
    args = dict(arguments)
    if tool_name not in ('run_snapatac2', 'run_episcanpy'):
        return args
    applies = APPLIES if tool_name == 'run_snapatac2' else {'tl.geneactivity': ('gene_anno',)}
    missing = []
    resolved = []
    for port in applies.get(function, ()):
        if port == 'whitelist':
            continue  # Optional native input; never auto cell calling.
        path_key, sha_key, _ = PORTS[port]
        if port == 'peaks' and peak_region_key(args) is not None:
            requested = receipt.get('component_selections', {}).get(port)
            if args.get(path_key) is not None or requested is not None:
                raise ScientificDiagnostic('NATIVE_PEAK_REGIONS_CONFLICT','Use either a BED input or kwargs.use_rep, not both.')
            continue
        if isinstance(args.get(path_key), (StepOutputRef, PriorOutputRef)):
            continue
        if port in args.get('kwargs', {}):
            if port in receipt.get('component_selections', {}) or path_key in args:
                missing.append(ScientificInputRequirement(port, path_key,
                    dependencies=('source:bytes',),
                    messages=('Both a native value and an explicit reference supply the same input. Please choose which source should be used.',)))
            continue
        if args.get(path_key) is not None and port != 'gene_anno' and port not in receipt.get('component_selections', {}):
            from agent.tools._file_identity import checked_file, file_sha256
            path = args[path_key]
            sha = args.get(sha_key) or file_sha256(path)
            checked_file(path, sha)
            fasta = receipt.get('source_reference', {}).get('sha256')
            if port == 'chrom_sizes' and fasta is not None:
                sizes = [row['components'].get(port, {}) for row in receipt['catalog'].values() if row is not None]
                if not any(entry.get('sha256') == sha and entry.get('fasta_sha256') == fasta for entry in sizes):
                    missing.append(ScientificInputRequirement(port, path_key,
                        dependencies=('source:bytes', 'reference:fasta'),
                        messages=('Select chromosome sizes associated with the supplied or mapped FASTA.',)))
                    continue
            args[sha_key] = sha
            resolved.append(dict(step_id=step_id, tool=tool_name, function=function, port=port,
                resource=None, reason='supplied_file', path=str(path), sha256=sha))
            continue
        try:
            if port == 'gene_anno':
                source = args.get('input_path')
                if isinstance(source, PriorOutputRef):
                    from agent.orchestration.prior_outputs import resolve
                    source = resolve(source, integrity=True)
                component, chosen, reason, observations, assembly = gene_annotation_component(receipt, source,
                    source_sha256=args.get('input_sha256'), supplied=None if port in receipt.get('component_selections', {}) else args.get(path_key),
                    supplied_sha256=args.get(sha_key))
            else:
                component, chosen, reason = _component(receipt, port, PORTS[port][2])
        except ScientificInputRequired as exc:
            missing.extend(exc.requirements)
            continue
        if path_key in args and (str(args[path_key]) != component['path'] or args.get(sha_key, component['sha256']) != component['sha256']):
            raise ValueError('Plan cannot substitute a captured native reference input')
        args[path_key], args[sha_key] = component['path'], component['sha256']
        resolved.append(dict(step_id=step_id, tool=tool_name, function=function, port=port,
            resource=chosen, reason=reason, path=component['path'], sha256=component['sha256']))
        resolved[-1].update({key: receipt[key] for key in ('species','assembly') if receipt.get(key) is not None})
        if port == 'gene_anno':
            resolved[-1].update(source_observations=observations, assembly=assembly)
    if bindings is not None:
        bindings.extend(resolved)
    if missing:
        raise ScientificInputRequired(*missing, bindings=args)
    return args


def prepare_operation(arguments, context):
    """Selected native/raw owner; only its registered functions need resources."""
    from agent.tools.analysis.snapatac_raw import APPLIES
    function = arguments.get('function_name')
    uses_reference = (context.tool.name == 'run_snapatac2' and function in APPLIES
                      or context.tool.name == 'run_episcanpy' and function == 'tl.geneactivity')
    if uses_reference:
        arguments = context.coordinate_arguments(arguments, arguments.get('input_path'))
    receipt = dict(catalog=context.sessions._resources if uses_reference and context.sessions is not None else {})
    for key in ('species', 'assembly'):
        if arguments.get(key) is not None:
            receipt[key] = arguments[key]
        elif receipt.get(key) is None:
            receipt[key] = context.admitted.get('source_coordinates', {}).get(key)
    receipt['component_selections'] = {a['port']: a['handle'] for a in context.answers.values()
                                       if a.get('reference_component')}
    mapped = context.planned(arguments.get('input_path')).get('source_reference')
    if mapped is not None:
        receipt['source_reference'] = mapped
        matching = [row for row in receipt['catalog'].values() if row is not None
                    and row['components'].get('reference', {}).get('sha256') == mapped['sha256']]
        for key, value in coordinates(matching).items():
            if receipt.get(key) is None:
                receipt[key] = value
    if uses_reference:
        arguments = {**arguments, **{key: receipt[key] for key in ('species', 'assembly')
                                   if key not in arguments and receipt.get(key) is not None}}
        if type(arguments.get('species')) is int:
            arguments['species'] = str(arguments['species'])
    if context.tool.name == 'run_snapatac2' and function in ('pp.import_fragments', 'pp.make_fragment_file'):
        anatomy = context.admitted.get('source_coordinates', {}).get('tissue_context')
        if anatomy is not None:
            arguments.setdefault('tissue_context', anatomy)
    bound = bind_operation(context.tool.name, arguments.get('function_name'), arguments, receipt,
        step_id=context.step_id, bindings=context.receipts)
    if context.tool.native_functions is not None:
        from agent.tools.analysis.native_matrix import PACKAGES
        owner = next((p for p in PACKAGES if p.package==context.tool.native_functions.package), None)
        if owner is not None:
            return owner.prepare_operation(bound, context)
    return bound
