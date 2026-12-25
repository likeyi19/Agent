"""Materialize selected annotation inputs at the application/compiler boundary.

The planner selects operations and sources. This owner binds existing qualified
resources to those selections; the scientific owner still qualifies and executes.
"""
from agent.orchestration.scientific_inputs import ScientificDiagnostic
from dataclasses import replace
from pathlib import Path
import sqlite3

from agent.locales import message as ui_message
from agent.schemas import PriorOutputRef, StepOutputRef
from agent.schemas.orchestration import _serialize
from agent.orchestration.semantic_compiler import ScientificInputRequired, ScientificInputRequirement


def accepted_producer(sessions, reference):
    """Resolve a planned accepted dataset to its recorded grouping producer."""
    if not isinstance(reference, PriorOutputRef) or reference.output_key != 'matrix_path':
        return None
    from agent.orchestration.prior_outputs import validate_binding
    from .result_reading import handoff
    app = sessions._application
    binding = reference.binding
    validate_binding(binding, store=app.run_store, registry=app.registry)
    view = handoff(app.run_store, binding.run_id, binding.step_id)
    return None if view is None else view['groups']


def _native_grouping_reference(reference, selected):
    """Validate the selected grouping output without replacing it by an ancestor."""
    from agent.tools.analysis.cell_result import NATIVE, grouping_key
    if isinstance(reference, PriorOutputRef):
        return reference
    if not isinstance(reference, StepOutputRef) or reference.output_key != 'matrix_path':
        return None
    if reference.step_id not in (selected or {}):
        return reference
    tool, arguments = selected[reference.step_id]
    kwargs = arguments.get('kwargs', {})
    if tool in NATIVE and kwargs.get('inplace', True) is not False and grouping_key(
            tool.removeprefix('run_'), arguments.get('function_name'), kwargs):
        return reference
    return None


def _check_activity_population(source, activity, context):
    from agent.orchestration.prior_outputs import merge_context
    from agent.orchestration.verification_authority import accepted_authorities
    from agent.schemas.verification_authority import AuthorityError
    from agent.tools.analysis.local_subdivision import _metadata
    from agent.tools.analysis.native_gene_activity import corresponding_positions

    original = context.existing(source)
    selected = context.existing(activity)
    if original is None or selected is None:  # A planned input remains symbolic.
        return
    store = context.sessions._application.run_store
    try:
        with accepted_authorities(store, selected.accepted_binding.run_id) as authority:
            if original.accepted_binding is not None and original.accepted_binding.run_id != selected.accepted_binding.run_id:
                with accepted_authorities(store, original.accepted_binding.run_id) as parent:
                    merge_context(authority, parent)
            positions = corresponding_positions(original.path, original.sha256, selected.path, selected.sha256, authority)
        obs, = _metadata(dict(matrix_path=original.path), 'obs')
        if positions != list(range(len(obs))):
            raise AuthorityError('Activity must retain every source cell in its original order.')
    except AuthorityError as exc:
        raise ScientificDiagnostic('ANNOTATION_ACTIVITY_POPULATION_CONFLICT',
            'The selected Gene Activity input does not share the exact ordered annotation population.') from exc


def _prepare_activity(arguments, context):
    """Bind a selected activity input or explicit method. Native annotation owns defaults."""
    source = arguments.get('input_path')
    if source is None:
        return arguments
    activity = arguments.get('activity_path')
    alternate = arguments.get('activity_source_path')
    kwargs = arguments.get('activity_kwargs') or {}
    if activity is not None:
        if alternate is not None:
            raise ScientificDiagnostic('ANNOTATION_ACTIVITY_CONFLICT',
                'Choose either existing Gene Activity or its source for construction.')
        if isinstance(activity, PriorOutputRef) and kwargs:
            obj = context.existing(activity)
            recorded = obj.publication_parameters.get('gene_activity', {}).get('construction', {})
            effective = recorded.get('effective_parameters', {})
            if any(k not in effective or effective[k] != v for k, v in kwargs.items()):
                raise ScientificDiagnostic('ANNOTATION_ACTIVITY_CONFLICT',
                    'The selected Gene Activity does not record the requested construction settings.')
    for selected in (activity, alternate):
        if isinstance(selected, PriorOutputRef):
            _check_activity_population(source, selected, context)
    return arguments


def prepare_operation(arguments, context):
    sessions, tool, selected = context.sessions, context.tool, context.selected
    step_id, answers, bindings = context.step_id, context.answers, context.receipts
    source = arguments.get('input_path')
    arguments = _prepare_activity(arguments, context)
    source_coordinates = context.coordinate_context(source,
        reference_roles=() if arguments.get('activity_path') is not None else ('gene_anno',))
    accepted_source = source_coordinates.get('accepted_source', {})
    if accepted_source and (accepted_source['coordinates'] or accepted_source['references']):
        bindings.append(dict(tool=tool.name, step_id=step_id, port='source', accepted_source=accepted_source))
    admitted = context.admitted
    from agent.tools.analysis.sequence_prediction import library
    from agent.tools.analysis import unified_annotation as marker
    from agent.tools.data.scatac_reference import canonical_species, species_match
    values = dict(arguments)
    def missing(port, argument, messages, options=(), *, kind='resource'):
        return ScientificInputRequired(ScientificInputRequirement(port, argument, kind,
            dependencies=(('source:bytes', 'declaration:groups_source', 'declaration:groups_result',
                           'declaration:grouping_strategy', 'declaration:grouping_provenance') if argument in ('group_column', 'grouping_path') else
                          ('source:bytes', 'declaration:species', 'declaration:assembly')),
            applicability=dict(source=_serialize(values.get('input_path')),
                species=values.get('species'), marker_reference_id=values.get('marker_reference_id')),
            offers=tuple(options), messages=tuple(messages)), bindings=values)
    resource = answers.get('gene_anno_path', {}).get('handle')
    reference_id = values.get('marker_reference_id')
    answered_references = {answers[field]['handle'].split(':', 2)[1] for field in ('species', 'tissue')
                           if field in answers and answers[field]['handle'].startswith(f'annotation-{field}:')}
    if reference_id is not None:
        answered_references.add(reference_id)
    if len(answered_references) > 1:
        raise ScientificDiagnostic('ANNOTATION_SCOPE_CHANGED',
            'The selected species and tissue choices must use the same bound marker resource.')
    from agent.tools._native_process import NativeExecutionError
    from .reference_supplementation import ReferenceSupplementError
    try:
        lib = library()
        entry = marker.installed(lib, next(iter(answered_references), None))
        species_options, tissue_options = marker.options(lib.check(entry))
    except (OSError, ValueError, sqlite3.Error, NativeExecutionError) as exc:
        reason = exc.message if isinstance(exc, ReferenceSupplementError) else str(exc)
        raise ScientificDiagnostic('ANNOTATION_MARKER_RESOURCE_UNAVAILABLE',
            'The managed unified marker reference could not be bound: ' + reason) from exc
    values['marker_reference_id'] = entry['id']
    source_species = source_coordinates.get('species')
    raw_species = values.get('species') or source_species
    def offered_scope(field, options):
        answer = answers.get(field)
        if answer is None:
            return None
        chosen = answer['value']
        if answer['handle'] != f'annotation-{field}:{entry["id"]}:{chosen}' or chosen not in options:
            raise ScientificDiagnostic('ANNOTATION_SCOPE_CHANGED', f'The selected {field} is not available in the bound marker resource.')
        return chosen

    species = offered_scope('species', species_options) or marker.species_scope(raw_species, species_options)
    known_source = canonical_species(source_species)
    claimed = species or canonical_species(raw_species)
    if known_source is not None and claimed is not None and not species_match(claimed, known_source):
        raise ScientificDiagnostic('ANNOTATION_SPECIES_CONFLICT',
            'The requested species conflicts with the selected source identity. Select the intended scientific source or correct its species declaration.')
    if species not in species_options:
        values.pop('species', None)
        prefix = f'annotation-species:{entry["id"]}:'
        raise ScientificInputRequired(ScientificInputRequirement('species', 'species', 'resource',
            dependencies=('source:bytes', 'declaration:species'),
            applicability=dict(marker_reference_id=entry['id']),
            offers=tuple(dict(handle=prefix+key, label=name, value=key)
                         for key, name in species_options.items() if known_source in (None, key)),
            messages=('Select the specimen species.',)), bindings=values)
    values['species'] = species
    declared_anatomy = values.get('tissue_context')
    inherited_anatomy = source_coordinates.get('tissue_context')
    original_anatomy = next((v for v in (declared_anatomy, inherited_anatomy)
                             if v and not marker.unrestricted_tissue(v)), None)
    if original_anatomy is not None:
        values['tissue_context'] = original_anatomy
    else:
        values.pop('tissue_context', None)
    options = dict(tissue_options)
    options.pop(marker.ALL, None)
    options[marker.ALL] = ui_message('en', 'preparation.tissueUnrestricted')
    override = offered_scope('tissue', options)
    explicit = values.get('tissue')
    if override is not None:
        scope, origin = override, 'scoped_answer'
    elif explicit is not None:
        scope = marker.tissue_scope(explicit, tissue_options, species=species)
        origin = 'researcher_unrestricted' if scope == marker.ALL else 'researcher_scope'
    elif marker.unrestricted_tissue(declared_anatomy or inherited_anatomy):
        scope, origin = marker.ALL, 'researcher_unrestricted'
    else:
        scope, origin = marker.tissue_scope(original_anatomy, tissue_options, species=species), 'anatomical_context'
    if scope is None:
        values.pop('tissue', None)
        prefix = f'annotation-tissue:{entry["id"]}:'
        raise ScientificInputRequired(ScientificInputRequirement('tissue', 'tissue', 'resource',
            dependencies=('source:bytes', 'declaration:species', 'declaration:context', 'declaration:tissue_scope'),
            applicability=dict(source=_serialize(values.get('input_path')), species=species,
                marker_reference_id=entry['id'], tissue_context=original_anatomy),
            offers=tuple(dict(handle=prefix + key, label=name, value=key) for key, name in options.items()),
            messages=('Select the tissue scope for cell-type annotation.',)), bindings=values)
    values['tissue'] = scope
    if bindings is not None:
        bindings.append(dict(tool=tool.name, step_id=step_id, port='tissue', resource=entry['id'],
                             tissue=scope, tissue_context=original_anatomy, reason=origin))
    supplied = values.get('group_column')
    if supplied is not None and values.get('grouping_path') == values.get('input_path'):
        values.pop('grouping_path', None)
    if supplied is not None and 'grouping_path' in values:
        raise ScientificDiagnostic('ANNOTATION_GROUP_SOURCE_CONFLICT', 'An explicit source grouping must be reused directly; do not plan another initial clustering')
    if (supplied is None
            and isinstance(values.get('grouping_path'), (StepOutputRef, PriorOutputRef))):
        grouping = _native_grouping_reference(values['grouping_path'], selected)
        if isinstance(grouping, PriorOutputRef):
            producer = accepted_producer(sessions, grouping)
            if producer is None:
                grouping = None
        if grouping is None:
            raise missing('groups', 'grouping_path', ('Select compatible accepted native clustering or plan its registered prerequisites.',))
    if supplied is None and 'grouping_path' not in values:
        raise missing('group_column', 'group_column', ('Select an original obs grouping column, compatible initial clustering, or plan the necessary registered native clustering steps.',))
    for name, label in (('grouping_path','initial clustering'),('activity_path','Gene Activity'),('activity_source_path','native Gene Activity source')):
        if name in values and not isinstance(values[name],(PriorOutputRef,StepOutputRef)):
            raise missing({'grouping_path': 'groups', 'activity_path': 'activity', 'activity_source_path': 'activity_source'}[name], name, ('Select compatible accepted ' + label + '; a file locator alone does not establish its scientific source identity.',))
    if 'activity_path' not in values:
        catalog = sessions._resources if sessions else {}
        receipt = dict(catalog=catalog, species=values['species'],
            assembly=values.get('assembly') or source_coordinates.get('assembly'),
            component_selections={'gene_anno': resource} if resource else {})
        receipt['source_assembly'] = source_coordinates.get('assembly') or accepted_source.get('coordinates', {}).get('assembly')
        # Read claims only from this consumer's exact source (or its
        # identity-preserving inspection handoff), never another upload.
        source = values.get('activity_source_path', values.get('input_path'))
        seen = set()
        while isinstance(source, StepOutputRef) and source.step_id in (selected or {}) and source.step_id not in seen:
            seen.add(source.step_id)
            producer, arguments = selected[source.step_id]
            if producer != 'inspect_scATAC' or source.output_key != 'input_path':
                break
            source = arguments.get('path')
        if isinstance(source, PriorOutputRef):
            from agent.orchestration.prior_outputs import resolve
            source = resolve(source, integrity=True)
        from .native_raw_handoff import gene_annotation_component
        resource, chosen, reason, observations, assembly = gene_annotation_component(receipt, source,
            source_sha256=None if 'activity_source_path' in values else values.get('input_sha256'),
            supplied=None if resource else values.get('gene_anno_path'),
            supplied_sha256=values.get('gene_anno_sha256'))
        values.update(gene_anno_path=resource['path'], gene_anno_sha256=resource['sha256'])
        if bindings is not None:
            bindings.append(dict(tool=tool.name, step_id=step_id, port='gene_anno', resource=chosen, reason=reason,
                path=resource['path'], sha256=resource['sha256'], assembly=assembly,
                source_declared_assembly=receipt['source_assembly'],
                source_observations=observations))
    return values
