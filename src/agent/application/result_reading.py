"""Resolve categorical reads through accepted outputs and recorded dependencies.

Identity and access live here; observation decoding and statistics live with the
scientific owner. Optional figure delivery uses the existing composer and pins.
"""
from agent.schemas import StepOutputRef, PriorOutputRef
from agent.orchestration.prior_outputs import accepted_step_digest, validate_binding
from agent.orchestration.verification_authority import _accepted_step

from agent.tools.analysis.cell_result import TOOLS, describe, file as result_file, unit_input_step, unresolved_grouping


CATEGORICAL_TOOLS = (*TOOLS, 'extract_cell_embeddings', 'subset_cells', 'inspect_scATAC', 'summarize_cell_observations', 'split_cells')

def _input_step(state, stored, planned, argument):
    if not stored.result.get('scientific_operations'):
        return planned
    return unit_input_step(planned.step_id, argument, {step.step_id: step for step in state.plan.steps},
                           {result.step_id: result for result in state.steps})


def dependency(store, run_id, step_id, argument):
    stored, planned, current = _accepted_step(store, run_id, step_id)
    planned = _input_step(current, stored, planned, argument)
    ref = planned.arguments.get(argument)
    if isinstance(ref, StepOutputRef):
        if ref.step_id not in planned.depends_on:
            raise ValueError('Scientific dependency is not declared.')
        source_run, source_step, output = run_id, ref.step_id, ref.output_key
    elif isinstance(ref, PriorOutputRef):
        validate_binding(ref.binding, store=store)
        source_run, source_step, output = ref.binding.run_id, ref.binding.step_id, ref.output_key
    else:
        raise ValueError('Reading requires recorded scientific source lineage.')
    source, _, state = _accepted_step(store, source_run, source_step)
    if (state.lifecycle_status.value != 'SUCCEEDED'
            or source.result[output] != stored.resolved_arguments[argument]):
        raise ValueError('Accepted scientific dependency changed.')
    return source_run, source_step


def analysis_lineage(store, run_id, step_id, *, cell_axis=False):
    """The recorded cell-analysis chain, shared by source and method readers."""
    stored, planned, state = _accepted_step(store, run_id, step_id)
    lineage = [(run_id, stored, planned)]
    seen = {(run_id, step_id)}
    while True:
        descriptor = describe(stored.tool_name, stored.result)
        if stored.tool_name in ('annotate_scATAC_cell_types','predict_cell_types') or (cell_axis and stored.tool_name == 'impute_accessibility'):
            argument = 'input_path'
        elif descriptor and descriptor['preserves_cell_identity' if cell_axis else 'preserves_counts'] and stored.tool_name != 'annotate_scATAC_cell_types':
            argument = descriptor['input_argument']
            if stored.result['source_identity']['sha256'] != stored.resolved_arguments.get('input_sha256', stored.result['source_identity']['sha256']):
                raise ValueError('Accepted native input digest changed.')
        else:
            break
        if not isinstance(_input_step(state, stored, planned, argument).arguments.get(argument), (StepOutputRef, PriorOutputRef)):
            break
        parent_run, parent_step = dependency(store, run_id, step_id, argument)
        parent, parent_plan, state = _accepted_step(store, parent_run, parent_step)
        # Inspection passes the original file through; it neither constructs
        # a new scientific matrix nor terminates that file's native ancestry.
        if parent.tool_name=='inspect_scATAC' or (cell_axis and describe(parent.tool_name,parent.result) is None):
            break
        if (parent_run, parent_step) in seen:
            raise ValueError('Cyclic accepted scientific lineage.')
        run_id, step_id = parent_run, parent_step
        seen.add((run_id, step_id))
        stored, planned = parent, parent_plan
        lineage.append((run_id, stored, planned))
    return tuple(lineage)


def observation_choices(store, registry, run_id, step_id):
    """Recorded observation operands along the exact accepted cell lineage."""
    from .structured_parameters import operation_arguments
    choices, seen = [], set()
    for source_run, step, _ in analysis_lineage(store, run_id, step_id, cell_axis=True):
        tool = registry.get(step.tool_name)
        arguments = operation_arguments(step)
        for name, spec in (*tool.required_arguments.items(), *tool.optional_arguments.items()):
            semantics = spec.planning
            value = arguments.get(name)
            if (semantics and semantics.observation_source and isinstance(value, str)
                    and semantics.observation_axis == 'obs' and len(value) <= 256):
                identity = tool.name, name, value, semantics.provenance_role
                if identity in seen:
                    continue
                seen.add(identity)
                choices.append(dict(tool=tool.name, argument=name, field=value,
                    role=semantics.provenance_role, run_id=source_run, step_id=step.step_id))
    return choices


def observation_input(store, registry, choice, *, axis):
    '''Locate the exact source of a recorded observation argument.'''
    from .structured_parameters import operation_arguments

    stored, planned, state = _accepted_step(store, choice['run_id'], choice['step_id'])
    if stored.tool_name != choice['tool']:
        return None
    tool = registry.get(stored.tool_name)
    name = choice['argument']
    spec = tool.required_arguments.get(name, tool.optional_arguments.get(name))
    plan = None if spec is None else spec.planning
    args = operation_arguments(stored)
    if (plan is None or plan.observation_source is None or plan.observation_axis != axis
            or plan.provenance_role != choice['role'] or args.get(name) != choice['field']):
        return None
    port = next(p for p in tool.semantic_planning.consumer_ports if p.name == plan.observation_source)
    source = port.members[0].field_name
    path = args.get(source)
    if not path:
        return None
    proof = stored.verification.artifact_authority or {}
    sha = next((pin['sha256'] for pin in proof.get('historical_sources', ()) if pin['path'] == path), None)
    if sha is None:
        sha = next((args.get(m.field_name) for m in port.members if m.name in ('sha256', 'manifest_sha256')), None)
    previous = _input_step(state, stored, planned, source).arguments.get(source)
    return str(path), sha, previous.binding if isinstance(previous, PriorOutputRef) else None


def accepted_parent_source(store, registry, source):
    """The exact input of a producer that declares a dataset lineage port."""
    from agent.orchestration.prior_outputs import source_port
    from agent.orchestration.verification_authority import _accepted

    binding = source.binding
    producer = source_port(registry, binding.tool_name, binding.source_port)
    if not producer.lineage_from_port:
        return None
    semantic = registry.get(binding.tool_name).semantic_planning
    port = next(p for p in semantic.consumer_ports if p.name == producer.lineage_from_port)
    validate_binding(binding, store=store, registry=registry)
    stored, authority, _, _ = _accepted(store, binding.run_id, binding.step_id, registry=registry)
    path = stored.resolved_arguments.get(port.members[0].field_name)
    return next((pin for pin in authority.record['historical_sources'] if pin['path'] == path), None)


def original_source(store, run_id, step_id, *, cell_axis=False):
    """Follow only exact accepted source identities."""
    run_id, stored, _ = analysis_lineage(store, run_id, step_id,cell_axis=cell_axis)[-1]
    if stored.tool_name in ('predict_cell_types','impute_accessibility','extract_cell_embeddings'):
        from agent.tools.analysis.cell_representation import OWNERS
        manifest, _ = OWNERS[stored.tool_name].load(stored.result['manifest_path'], stored.result['manifest_sha256'])
        if stored.tool_name == 'impute_accessibility' and not cell_axis:
            return None
        path = manifest['arguments']['input_path']
        pin = next(f for f in manifest['sources'] if f['path'] == path)
        return dict(path=path, sha256=pin['sha256'])
    if stored.tool_name == 'annotate_scATAC_cell_types':
        if stored.resolved_arguments.get('input_path'):
            return dict(path=stored.resolved_arguments['input_path'],
                        sha256=stored.resolved_arguments.get('input_sha256') or _annotation_source_sha(stored))
        return None
    descriptor = describe(stored.tool_name, stored.result)
    if descriptor and stored.tool_name.startswith('run_'):
        from agent.orchestration.verification_authority import _accepted
        _accepted(store, run_id, stored.step_id)
        if descriptor['preserves_cell_identity' if cell_axis else 'preserves_counts']:
            identity = stored.result['source_identity']
            if identity['sha256'] != stored.resolved_arguments.get('input_sha256', identity['sha256']):
                raise ValueError('Native source identity changed.')
            return dict(path=stored.resolved_arguments['input_path'], sha256=identity['sha256'])
        return result_file(stored.tool_name, stored.result)
    if stored.result.get('matrix_path') and stored.result.get('matrix_sha256'):
        from agent.orchestration.verification_authority import _accepted
        _accepted(store, run_id, stored.step_id)
        return dict(path=stored.result['matrix_path'], sha256=stored.result['matrix_sha256'])
    return None


def handoff(store, run_id, step_id, *, include_inherited_coordinates=False):
    """Transient accepted cell result, with produced slots and count ancestry.

    Each ancestor is an accepted execution. No fields are discovered to grant
    scientific capability, and no upstream algorithm or publication is replayed.
    """
    from agent.orchestration.verification_authority import _accepted
    stored, _, _ = _accepted_step(store, run_id, step_id)
    descriptor = describe(stored.tool_name, stored.result)
    if descriptor is None:
        return None
    if stored.tool_name.startswith('run_'):
        _, authority, _, _ = _accepted(store, run_id, step_id)
        if authority.record['resources']['result_metadata'] != stored.result:
            raise ValueError('Accepted native result metadata changed.')
    grouping = None
    for parent_run, parent, _ in analysis_lineage(store, run_id, step_id):
        if unresolved_grouping(parent.tool_name, parent.result):
            break
        item = describe(parent.tool_name, parent.result)
        if item and item['grouping']:
            if parent.tool_name.startswith('run_'):
                _accepted(store, parent_run, parent.step_id)
            grouping = dict(run_id=parent_run, step_id=parent.step_id,
                accepted_step_sha256=accepted_step_digest(parent), field=item['grouping'],
                **result_file(parent.tool_name, parent.result))
            break
    coordinate_origin = None
    if include_inherited_coordinates and descriptor['coordinates'] is None and descriptor['preserves_cell_identity']:
        from agent.tools.analysis.peak_h5ad import scientific_properties
        written = set(stored.result.get('result_slots', ()))
        file = result_file(stored.tool_name, stored.result)
        for parent_run, parent, _ in analysis_lineage(store, run_id, step_id, cell_axis=True)[1:]:
            parent_descriptor = describe(parent.tool_name, parent.result)
            slot = parent_descriptor.get('coordinates') if parent_descriptor else None
            if slot:
                key = 'obsm.' + slot
                if key not in written and scientific_properties(file['path'], (key,)).get(key):
                    _accepted(store, parent_run, parent.step_id)
                    descriptor = dict(descriptor, coordinates=slot,
                                      coordinate_method=parent_descriptor['coordinate_method'])
                    coordinate_origin = dict(run_id=parent_run, step_id=parent.step_id)
                    break
            written.update(parent.result.get('result_slots', ()))
    source = original_source(store, run_id, step_id)
    return dict(**descriptor, file=result_file(stored.tool_name, stored.result), source=source, groups=grouping,
        cell_source=original_source(store,run_id,step_id,cell_axis=True) if descriptor['coordinates'] else None,
        **({'coordinate_origin': coordinate_origin} if coordinate_origin else {}))


def _files(sessions, run, step, output_key=None):
    result = step.result
    files = {}
    if step.tool_name == 'inspect_scATAC' and result.get('source_sha256'):
        files['source'] = dict(path=result['input_path'], sha256=result['source_sha256'],
                               role='supplied_source_observation; biological validity not assessed')
    elif step.tool_name == 'split_cells':
        spec = sessions._application.registry.get(step.tool_name)
        for _, port in spec.collection_members(result):
            path, sha = (member.field_name for member in port.members)
            if path == output_key:
                files['result'] = dict(path=result[path], sha256=result[sha], role='retained_observation')
                break
    elif step.tool_name == 'summarize_cell_observations':
        files['source'] = dict(path=step.resolved_arguments['input_path'], sha256=result['source_identity']['sha256'],
                               role='supplied_source_observation; biological validity not assessed')
    elif step.tool_name == 'extract_cell_embeddings':
        files['result'] = dict(path=result['analysis_path'], sha256=result['analysis_sha256'],
                               role='copied_supplied_source_observation; biological validity not assessed')
    elif step.tool_name == 'annotate_scATAC_cell_types':
        files['result'] = dict(path=result['annotated_h5ad_path'], sha256=result['annotated_h5ad_sha256'],
            role='accepted_result_observation')
    elif result_file(step.tool_name, result) is not None:
        files['result'] = dict(**result_file(step.tool_name, result), role='computational_assignment')
    try:
        original = original_source(sessions._application.run_store, run.run_id, step.step_id)
    except (ValueError, OSError, KeyError):
        original = None  # Missing lineage limits association, not independent facts.
    if original is not None:
        files['source'] = dict(original, role='supplied_source_observation; biological validity not assessed')
    return files


def _role(step, location, name, file, *, classifier_fields=None):
    if location == 'result' and step.tool_name in ('predict_cell_types','impute_accessibility'):
        method = step.resolved_arguments['method']
        if step.tool_name == 'predict_cell_types':
            from agent.tools.analysis.categorical import annotation_fields, classifier_label_fields
            if classifier_fields is None:
                classifier_fields = annotation_fields(file['path'], (name,))
            if name in classifier_fields or name in {
                    f'{method}_{role}_index' for role in classifier_label_fields(method).values()}:
                return 'computational_assignment'
        return 'copied_supplied_source_observation; biological validity not assessed'
    if location == 'result' and step.tool_name == 'annotate_scATAC_cell_types':
        from agent.tools.analysis.hierarchical_annotation import annotation_column
        return 'computational_assignment' if annotation_column(name) else 'copied_supplied_source_observation; biological validity not assessed'
    if location == 'result' and step.tool_name.startswith('run_'):
        descriptor = describe(step.tool_name, step.result)
        return ('computational_assignment' if descriptor and name == descriptor['grouping']
                else 'retained_observation; not a newly produced assignment')
    return file['role']


def inventory(sessions, run, step, *, offset=0, limit=32, field=None, include_numeric=False, output_key=None):
    from agent.tools.analysis.categorical import annotation_fields, fields
    if step.tool_name not in CATEGORICAL_TOOLS:
        return dict(fields=[], complete=True)
    from .dialogue_evidence import _unsafe_fact_field, _unsafe_fact_value
    entries, unavailable = [], []
    previous = None
    for location, file in _files(sessions, run, step, output_key).items():
        # Metadata discovery is shallow. Selected reading checks the exact bytes.
        try:
            identity = file['path'], file['sha256']
            if previous != identity:
                names = fields(file['path'], include_numeric=include_numeric)
                previous = identity
            classifier_fields = (annotation_fields(file['path'], names)
                                 if location == 'result' and step.tool_name == 'predict_cell_types' else None)
        except (ValueError, OSError, KeyError):
            unavailable.append(location)
            continue
        for name in names:
            if _unsafe_fact_field(name) or _unsafe_fact_value(name):
                unavailable.append(location)
                continue
            handle = location + ':' + name
            if field is None or field == handle:
                entries.append(dict(field=handle, label=name,
                                    role=_role(step, location, name, file, classifier_fields=classifier_fields)))
    page = entries[offset:offset+limit]
    return dict(fields=page, total_fields=len(entries), offset=offset, returned_fields=len(page),
                next_offset=offset+len(page) if offset+len(page) < len(entries) else None,
                complete=offset == 0 and len(entries) <= limit and not unavailable,
                unavailable_locations=sorted(set(unavailable)))


def _identity(sessions, run, step, location, name, file, files, *, associate):
    origin = files.get('source')
    if associate and origin is None:
        # Figure association follows the accepted cell axis through changes to X.
        # The overlay still validates the identities and order of every cell.
        try:
            origin = original_source(sessions._application.run_store, run.run_id, step.step_id, cell_axis=True)
        except (ValueError, OSError, KeyError):
            origin = None
    identity = dict(artifact_sha256=file['sha256'], field=name, location=location, role=_role(step, location, name, file),
                    accepted_step_sha256=accepted_step_digest(step),
                    run_id=run.run_id, step_id=step.step_id,
                    source_sha256=None if origin is None else origin['sha256'])
    return identity


def _column(sessions, run, step, selected, *, associate=False, include_numeric=False, output_key=None):
    from agent.tools.analysis.categorical import observations
    location, name = selected.split(':', 1)
    files = _files(sessions, run, step, output_key)
    file = files[location]
    ids, values = observations(file['path'], file['sha256'], name, include_numeric=include_numeric)
    identity = _identity(sessions, run, step, location, name, file, files, associate=associate)
    if location == 'source':
        # A source field must describe the exact entity axis of this result.
        own = files.get('result')
        if own is not None and (own['path'], own['sha256']) != (file['path'], file['sha256']):
            from agent.tools.analysis.categorical import axis, require_same_cells
            require_same_cells(ids, axis(own['path'], own['sha256']),
                left_source=file['sha256'], right_source=own['sha256'])
    return ids, values, identity


def qualified_sources(left, right):
    """The existing W2 publication relationship, without entity matching."""
    if (left['artifact_sha256'] == right['artifact_sha256']
            and all(left[k] == right[k] for k in ('run_id', 'step_id', 'accepted_step_sha256'))):
        return 'same_accepted_artifact'
    if left['source_sha256'] is not None and left['source_sha256'] == right['source_sha256']:
        return 'exact_original_source'
    if (left.get('neighbors_identity_sha256') is not None
            and left.get('neighbors_identity_sha256') == right.get('neighbors_identity_sha256')):
        return 'same_qualified_neighbors'
    raise ValueError('Accepted sources have no qualified scientific population relationship.')


def _coordinate_input(sessions, coordinate, *, include_tsne=False):
    """Read exact accepted coordinates and their existing source qualification."""
    from agent.tools.analysis import categorical as owner
    store = sessions._application.run_store
    cs, _, cr = _accepted_step(store, coordinate['run_id'], coordinate['step_id'])
    if (accepted_step_digest(cs) != coordinate['accepted_step_sha256']
            or coordinate['output_key'] not in cs.result):
        raise ValueError('Changed accepted visualization input.')
    capability = handoff(store, cr.run_id, cs.step_id, include_inherited_coordinates=True)
    if (capability is None or capability['coordinates'] is None
            or not include_tsne and capability.get('coordinate_method') == 'tl.tsne'):
        raise ValueError('Select a compatible accepted coordinate result.')
    files = _files(sessions, cr, cs)
    file = files['result']
    slot = capability['coordinates']
    ids, xy = owner.coordinates(file['path'], file['sha256'], slot)
    origin = capability.get('coordinate_origin')
    if origin:
        producer, _, _ = _accepted_step(store, origin['run_id'], origin['step_id'])
        parent = result_file(producer.tool_name, producer.result)
        original_ids, original_xy = owner.coordinates(parent['path'], parent['sha256'], slot)
        owner.require_same_cells(ids, original_ids)
        import numpy as np
        if xy.dtype != original_xy.dtype or not np.array_equal(xy, original_xy):
            raise ValueError('Retained coordinates differ from the accepted coordinate producer.')
    identity = _identity(sessions, cr, cs, 'result', slot, file, files, associate=True)
    coordinate_source = dict(producing_step_id=cs.step_id, tool_name=cs.tool_name,
        result_field=capability['path_field'], artifact_kind=('native_matrix_h5ad'
            if capability['path_field'] == 'matrix_path' else 'cell_umap_h5ad'),
        artifact_path=file['path'], integrity=dict(sha256=file['sha256']),
        role='coordinates', accepted_output=dict(coordinate), field='obsm:' + slot,
        source_sha256=identity['source_sha256'],
        **({'coordinate_method': 't-SNE'} if capability.get('coordinate_method') == 'tl.tsne' else {}),
        **({'neighbors_identity_sha256': identity['neighbors_identity_sha256']}
           if identity.get('neighbors_identity_sha256') is not None else {}))
    return ids, xy, identity, coordinate_source


def cell_overlay(sessions, coordinate, categories, field, *, coordinate_data=None):
    """Read exact accepted coordinates and explicitly qualified categories."""
    from agent.tools.analysis import categorical as owner
    from agent.tools.analysis.embedding_analysis import _cell_order_digest
    store = sessions._application.run_store
    ids, xy, identity, coordinate_source = (coordinate_data if coordinate_data is not None
                                           else _coordinate_input(sessions, coordinate))
    if 'registered_source' in categories:
        if not field.startswith('source:'):
            raise ValueError('A registered source selects an exact original observation field.')
        from .local_resources import LocalResourceAdmission
        selected = categories['registered_source']
        record = LocalResourceAdmission(sessions._application._workspace).load(selected['resource_id'])
        if record.record_sha256 != selected['record_sha256'] or record.source_sha256 != selected['source_sha256']:
            raise ValueError('Changed registered visualization source.')
        name = field.split(':', 1)[1]
        from .dialogue_evidence import _unsafe_fact_field, _unsafe_fact_value
        if _unsafe_fact_field(name) or _unsafe_fact_value(name) or name not in owner.fields(record.source_path, include_numeric=True):
            raise ValueError('Select an exact eligible observation field.')
        other_ids, labels = owner.observations(record.source_path, record.source_sha256, name, include_numeric=True)
        other_identity = dict(artifact_sha256=record.source_sha256, source_sha256=record.source_sha256,
                              run_id=None, step_id=None, accepted_step_sha256=None)
        category_source = dict(role='categories', field=field, artifact_kind='categorical_observations',
            artifact_path=record.source_path, integrity=dict(sha256=record.source_sha256),
            registered_source=dict(selected), source_sha256=record.source_sha256,
            observation_role='supplied_source_observation; biological validity not assessed')
    else:
        ls, _, lr = _accepted_step(store, categories['run_id'], categories['step_id'])
        if (accepted_step_digest(ls) != categories['accepted_step_sha256']
                or categories['output_key'] not in ls.result):
            raise ValueError('Changed accepted visualization input.')
        if not inventory(sessions, lr, ls, field=field, include_numeric=True)['fields']:
            raise ValueError('Select an exact eligible observation field.')
        other_ids, labels, other_identity = _column(sessions, lr, ls, field, associate=True, include_numeric=True)
        artifact = _files(sessions, lr, ls)[field.split(':', 1)[0]]
        category_source = dict(producing_step_id=ls.step_id, tool_name=ls.tool_name,
            **({'result_field': describe(ls.tool_name, ls.result)['path_field']} if field.startswith('result:') else {}),
            artifact_kind='categorical_observations', artifact_path=artifact['path'],
            integrity=dict(sha256=artifact['sha256']), role='categories',
            observation_role=other_identity['role'],
            **(dict(run_id=lr.run_id, accepted_step_sha256=categories['accepted_step_sha256'])
               if categories.get('accepted_dependency') else dict(accepted_output=dict(categories))),
            field=field, source_sha256=other_identity['source_sha256'],
            **({'neighbors_identity_sha256': other_identity['neighbors_identity_sha256']}
               if other_identity.get('neighbors_identity_sha256') is not None else {}))
    basis = qualified_sources(identity, other_identity)
    owner.require_same_cells(ids, other_ids, left_source=identity['artifact_sha256'], right_source=other_identity['artifact_sha256'])
    from .dialogue_evidence import _unsafe_fact_value
    if not owner.is_continuous(labels) and _unsafe_fact_value(labels.tolist()):
        raise ValueError('Selected labels are ineligible for public figure delivery.')
    return dict(cell_ids=ids, coordinates=xy, labels=labels, field=field,
        sources=[coordinate_source, category_source],
        correspondence=dict(basis=basis, n_cells=len(ids), cell_order_sha256=_cell_order_digest(ids)))


def marker_activity_overlay(sessions, coordinate, activity):
    """Combine accepted UMAP and native Gene Activity through existing source qualification."""
    from agent.tools.analysis import hierarchical_annotation
    from agent.report.annotation_visualization import marker_activity_input
    store = sessions._application.run_store
    ids, xy, identity, coordinate_source = _coordinate_input(sessions, coordinate)
    step, _, run = _accepted_step(store, activity['run_id'], activity['step_id'])
    if (accepted_step_digest(step) != activity['accepted_step_sha256']
            or step.tool_name != 'annotate_scATAC_cell_types' or activity['output_key'] not in step.result):
        raise ValueError('Select an accepted native annotation with per-cell Gene Activity.')
    result = step.result
    data = hierarchical_annotation.presentation_data(result['manifest_path'], result['manifest_sha256'])
    other_identity = dict(artifact_sha256=result['manifest_sha256'], source_sha256=data['source_sha256'],
        run_id=run.run_id, step_id=step.step_id, accepted_step_sha256=activity['accepted_step_sha256'])
    basis = qualified_sources(identity, other_identity)
    sources = [coordinate_source]
    for pin in data['sources']:
        manifest = pin['path'] == result['manifest_path']
        sources.append(dict(producing_step_id=step.step_id, tool_name=step.tool_name,
            artifact_kind='scatac_cell_type_annotation_manifest_json' if manifest else 'native_annotation_sidecar',
            artifact_path=pin['path'], integrity=dict(sha256=pin['sha256']), role='activity',
            source_sha256=data['source_sha256'],
            **(dict(accepted_output=dict(activity), field='native:GeneActivity') if manifest else {})))
    return marker_activity_input(data, ids, xy, sources, basis=basis)


def captured_group(state, captured, handle):
    """Resolve a captured group or one of its exact offered output aliases."""
    from .turn_context import result_groups
    matches = [g for g in result_groups(captured, state)
               if handle == g['handle'] or any(handle == m.get('handle') for m in g['members'])]
    if len(matches) != 1:
        raise ValueError('Select an explicitly captured accepted result.')
    return matches[0]


def _captured_output(sessions, state, origin, handle):
    """Resolve the shared captured result selection to its accepted locator."""
    from dataclasses import asdict
    item = captured_group(state, origin.snapshot, handle)['canonical']
    revision = next(r for r in state.revisions if r.revision_id == item['revision_id'])
    output = next(o for o in revision.outputs if o.name == item['output_name'])
    sessions._validate_locator(output)
    return dict(asdict(output), revision_id=revision.revision_id)


def _selected_output(sessions, state, interaction, purpose):
    """Resolve an explicit output purpose without tool/order inference."""
    from dataclasses import asdict
    from .session_state import selection_uses
    from .dialogue_execution import delivery_source
    turn = state.turn(interaction.turn_id)
    source, _ = delivery_source(state, interaction)
    selected = [s for s in state.turn(source.turn_id).selections if purpose in selection_uses(s)]
    if len(selected) != 1:
        raise ValueError('Select exactly one new result for the requested purpose.')
    revisions = [r for r in state.revisions if r.revision_id == turn.revision_id
                 and r.turn_id == interaction.turn_id and r.run_id == turn.run_id]
    if len(revisions) != 1:
        raise ValueError('The requested new result has not been accepted.')
    choice = selected[0]
    outputs = [o for o in revisions[0].outputs if (o.name, o.step_id, o.output_key)
               == (choice.name, choice.step_id, choice.output_key)]
    if len(outputs) != 1:
        raise ValueError('The selected result is unavailable.')
    output = outputs[0]
    sessions._validate_locator(output)
    return dict(asdict(output), revision_id=revisions[0].revision_id)


def _captured_source_binding(origin):
    """Use the exact ordered source offer shown to the interpreter."""
    from .local_resources import available_input_view, LocalResourceAdmission
    if (origin.submission or {}).get('candidate_input') is not None:
        from .raw_handoff import _candidate_view
        viewed = _candidate_view(origin)
    else:
        viewed = available_input_view(origin, allow_empty=True)
    return LocalResourceAdmission._submission_binding(viewed.submission)


def _captured_source(sessions, session_id, origin, handle):
    """Resolve the same captured registration offered by typed role admission."""
    from .local_resources import LocalResourceAdmission
    binding = _captured_source_binding(origin)
    members = (binding.members if hasattr(binding, 'members') else
               (dict(resource_id=binding.resource_id, record_sha256=binding.record_sha256),))
    index = int(handle.split('.')[1])
    if not 0 <= index < len(members):
        raise ValueError('Select an explicitly captured source.')
    member = members[index]
    owner = LocalResourceAdmission(sessions._application._workspace)
    record = owner.load(member['resource_id'])
    if record.record_sha256 != member['record_sha256'] or record.session_id not in (None, session_id):
        raise ValueError('Changed or unavailable captured visualization source.')
    return dict(registered_source=dict(resource_id=record.resource_id,
        record_sha256=record.record_sha256, source_sha256=record.source_sha256))


def comparison_inputs(sessions, session_id, interaction):
    """Bind captured/new comparison operands to exact accepted targets.

    This selects sources only. Existing evidence readers still own scientific
    field eligibility, population correspondence and ordered-axis checks.
    """
    from .dialogue_execution import delivery_source
    from agent.schemas.orchestration import _serialize
    state = sessions.load(session_id)
    _, origin = delivery_source(state, interaction)
    request = (origin.admitted or {}).get('comparison')
    if request is None:
        return None
    def target(operand):
        output = (_selected_output(sessions, state, interaction, 'comparison_result')
                  if operand == 'new' else _captured_output(sessions, state, origin, operand))
        return dict(revision_id=output['revision_id'], output_name=output['name'],
                    accepted_step_sha256=output['accepted_step_sha256'], subject=None)
    return target(request['left']), target(request['right']), _serialize(request['detail'])


def visualization_inputs(sessions, session_id, interaction):
    """Resolve one precise request against its accepted outputs and capture."""
    from .dialogue_execution import delivery_source
    state = sessions.load(session_id)
    _, origin = delivery_source(state, interaction)
    drawing = (origin.admitted or {}).get('visualization')
    if drawing is None:
        return None
    if drawing.get('kind') == 'qc':
        return (_captured_output(sessions, state, origin, drawing['source']),)
    if drawing.get('kind') == 'marker_activity_umap':
        return tuple(_captured_output(sessions, state, origin, drawing[role]) for role in ('coordinates', 'activity'))
    coordinates = (_selected_output(sessions, state, interaction, 'visualization_coordinates')
                   if drawing['coordinates'] == 'new' else _captured_output(sessions, state, origin, drawing['coordinates']))
    if drawing['labels'].startswith('source.'):
        labels = _captured_source(sessions, session_id, origin, drawing['labels'])
    else:
        labels = (_selected_output(sessions, state, interaction, 'visualization_labels')
                  if drawing['labels'] == 'new' else _captured_output(sessions, state, origin, drawing['labels']))
    return coordinates, labels, drawing['field']


def coordinate_plot_request(sessions, session_id, interaction):
    """Bind the captured plot request to the exact accepted science turn."""
    from .dialogue_execution import delivery_source
    state = sessions.load(session_id)
    continuation = (interaction.admitted or {}).get('visualization_continuation')
    source_turn = (interaction if continuation is None else
                   next(i for i in state.interactions if i.turn_id == continuation['source_turn_id']))
    _, origin = delivery_source(state, source_turn)
    drawing = (origin.admitted or {}).get('visualization')
    if drawing is None or drawing.get('kind') != 'coordinate_plot':
        return None
    return state, source_turn, origin, drawing, {} if continuation is None else continuation['choices']


def _ancestral_overlay(sessions, state, coordinate, field, coordinate_data):
    """Read a missing retained field from a verified cell ancestor."""
    from dataclasses import asdict

    store = sessions._application.run_store
    for run_id, step, _ in analysis_lineage(store, coordinate['run_id'], coordinate['step_id'], cell_axis=True)[1:]:
        descriptor = describe(step.tool_name, step.result)
        if descriptor is None:
            continue
        digest = accepted_step_digest(step)
        ancestor = next((dict(asdict(output), revision_id=revision.revision_id)
            for revision in reversed(state.revisions) for output in revision.outputs
            if (output.run_id, output.step_id, output.accepted_step_sha256, output.output_key)
                == (run_id, step.step_id, digest, descriptor['path_field'])), None)
        if ancestor is None:
            ancestor = dict(run_id=run_id, step_id=step.step_id, accepted_step_sha256=digest,
                            output_key=descriptor['path_field'], accepted_dependency=True)
        try:
            return cell_overlay(sessions, coordinate, ancestor, field, coordinate_data=coordinate_data)
        except (KeyError, ValueError):
            continue
    raise ValueError('The selected field is unavailable on the verified cell lineage.')


def coordinate_plot_inputs(sessions, session_id, request):
    """Resolve individual fields using the accepted overlay and observation owners."""
    from agent.tools.analysis.categorical import _labels, is_continuous
    state, source_turn, origin, drawing, choices = request

    def output(operand, purpose):
        if operand == 'new':
            return _selected_output(sessions, state, source_turn, 'visualization_' + purpose)
        if operand.startswith('source.'):
            return _captured_source(sessions, session_id, origin, operand)
        return _captured_output(sessions, state, origin, operand)

    coordinate = output(drawing['coordinates'], 'coordinates')
    coordinate_data = _coordinate_input(sessions, coordinate, include_tsne=True)
    ids, xy, _, source = coordinate_data
    from agent.tools.analysis.embedding_analysis import _cell_order_digest
    plots, outcomes = [], []
    if not drawing['colorings']:
        plots.append(dict(request_index=0, cell_ids=ids, coordinates=xy, labels=None, field=None, sources=[source],
                          correspondence=dict(basis='same_accepted_artifact', n_cells=len(ids),
                                              cell_order_sha256=_cell_order_digest(ids))))
        outcomes.append(dict(index=0, status='ready', fields=[]))
    for index, coloring in enumerate(drawing['colorings']):
        proposed = [choices[str(index)]] if str(index) in choices else list(coloring['fields'])
        if '@reference' in proposed:
            app = sessions._application
            fields = observation_choices(app.run_store, app.registry, coordinate['run_id'], coordinate['step_id'])
            inferred = ['result:' + item['field'] for item in fields if item['role'] in ('reference', 'ground_truth')]
            proposed = list(dict.fromkeys(f for field in proposed
                for f in (inferred if field == '@reference' else [field])))
        candidates = []
        try:
            labels = coordinate if coloring['labels'] == 'coordinates' else output(coloring['labels'], 'labels')
        except (ValueError, OSError, KeyError, RuntimeError, StopIteration):
            outcomes.append(dict(index=index, status='unavailable', fields=proposed))
            continue
        for field in proposed:
            actual = field
            try:
                if field == '@grouping':
                    grouping = handoff(sessions._application.run_store, coordinate['run_id'], coordinate['step_id'])['groups']
                    if grouping is None:
                        continue
                    actual = 'result:' + grouping['field']
                try:
                    plot = cell_overlay(sessions, coordinate, labels, actual, coordinate_data=coordinate_data)
                except (KeyError, ValueError):
                    if coloring['labels'] != 'coordinates' or not actual.startswith('result:'):
                        raise
                    plot = _ancestral_overlay(sessions, state, coordinate, actual, coordinate_data)
                plot['request_index'] = index
            except (ValueError, OSError, KeyError, RuntimeError, StopIteration):
                continue
            candidates.append((field, plot))
        if len(candidates) == 1:
            plots.append(candidates[0][1])
            outcomes.append(dict(index=index, status='ready', fields=[candidates[0][1]['field']]))
        elif len(candidates) > 1:
            options = []
            for field, plot in candidates:
                count = None
                if not is_continuous(plot['labels']):
                    tokens, _, _ = _labels(plot['labels'])
                    count = len(set(tokens) - {None})
                options.append(dict(field=field, label=plot['field'].split(':', 1)[1], count=count))
            outcomes.append(dict(index=index, status='ambiguous', fields=proposed, options=options))
        else:
            outcomes.append(dict(index=index, status='unavailable', fields=proposed))
    return coordinate, tuple(plots), tuple(outcomes)


def qc_plot(sessions, selected):
    """Read pinned native QC ancestry; never compute QC or select cells again."""
    from agent.orchestration.verification_authority import _accepted
    from agent.report.visualization import _qc_input
    store = sessions._application.run_store
    run_id, step_id = selected['run_id'], selected['step_id']
    rows = []
    while True:
        step, _, run = _accepted_step(store, run_id, step_id)
        _accepted(store, run_id, step_id)
        if not rows and accepted_step_digest(step) != selected['accepted_step_sha256']:
            raise ValueError('Changed accepted QC selection.')
        if step.tool_name != 'run_snapatac2' or not step.result.get('matrix_path'):
            break
        rows.append((run_id, step))
        planned = next(s for s in run.plan.steps if s.step_id == step_id)
        if not isinstance(planned.arguments.get('input_path'), (StepOutputRef, PriorOutputRef)):
            break
        run_id, step_id = dependency(store, run_id, step_id, 'input_path')
    value = _qc_input(rows)
    pin = next(s for _, s in rows if s.step_id == selected['step_id']).result
    value['sources'].append(dict(producing_step_id=selected['step_id'], tool_name=rows[0][1].tool_name,
        artifact_kind='native_matrix_h5ad', artifact_path=pin['matrix_path'],
        integrity=dict(sha256=pin['matrix_sha256']), role='qc', accepted_output=dict(selected)))
    return value


def export_inputs(sessions, session_id, interaction):
    """Bind one captured export selection; W4 owns composition eligibility."""
    from .dialogue_execution import _received_origin
    from .turn_decisions import _validate_export
    state = sessions.load(session_id)
    origin = _received_origin(interaction, state.interactions)
    request = (origin.admitted or {}).get('export')
    if request is None:
        return None
    _validate_export(request)
    measurement = request['measurement']
    source = (_captured_source(sessions, session_id, origin, measurement)
              if measurement.startswith('source.') else
              dict(accepted_output=_captured_output(sessions, state, origin, measurement)))
    return dict(measurement=source, **{slot: [dict(
        accepted_output=_captured_output(sessions, state, origin, row['output']),
        field=row['field'], destination=row['destination']) for row in request[slot]]
        for slot in ('observations', 'representations')})


def read(sessions, state, run, step, request, *, output_key=None):
    from .dialogue_evidence import EvidenceFact, _accepted, _one, _bytes, MAX_FACT_BYTES, _Unavailable
    from agent.tools.analysis import categorical as owner
    if request.section == 'categorical_fields':
        value = inventory(sessions, run, step, offset=request.offset, limit=request.limit, field=request.field, output_key=output_key)
        return (EvidenceFact('categorical_fields', 'available', value,
                            reason='on_demand_accepted_result_metadata'),)
    left_ids, left, left_source = _column(sessions, run, step, request.field,
                                       associate=request.section == 'category_association', output_key=output_key)
    sources = [left_source]
    if request.section == 'category_counts':
        value = owner.counts(left, offset=request.offset, limit=request.limit)
    else:
        other_run, other_step, other_key = run, step, output_key
        if request.comparison is not None:
            other = request.comparison
            other_revision = _one([r for r in state.revisions if r.revision_id == other['revision_id']])
            other_output = _one([o for o in other_revision.outputs if o.name == other['output_name']
                and o.accepted_step_sha256 == other['accepted_step_sha256']])
            other_run, other_step, _, _, _ = _accepted(sessions, state, other_revision, other_output)
            other_key = other_output.output_key
        right_ids, right, right_source = _column(sessions, other_run, other_step, request.other_field, associate=True, output_key=other_key)
        try:
            qualified_sources(left_source, right_source)
        except ValueError as exc:
            raise _Unavailable('categorical_source_mismatch') from exc
        try:
            value = owner.association(left_ids, left, right_ids, right, offset=request.offset, limit=request.limit,
                left_source=left_source['artifact_sha256'], right_source=right_source['artifact_sha256'])
        except ValueError as exc:
            raise _Unavailable('categorical_axis_mismatch') from exc
        sources.append(right_source)
    value['fields'] = [dict(field=s['field'], location=s['location'], role=s['role']) for s in sources]
    from agent.tools.analysis.embedding_analysis import _cell_order_digest
    derivation = dict(read_version=owner.READ_VERSION, sources=sources,
                      request=dict(section=request.section, field=request.field, other_field=request.other_field,
                                   offset=request.offset, limit=request.limit),
                      cell_order_sha256=_cell_order_digest(left_ids),
                      comparison=None if request.comparison is None else dict(request.comparison))
    # Whole values retain the existing budget. A too-large record is explicit;
    # callers can select a smaller page without pretending it was complete.
    omitted = len(_bytes(value)) > MAX_FACT_BYTES
    return (EvidenceFact(request.section, 'omitted' if omitted else 'available', None if omitted else value,
        source_pointer='/obs', reason='field_size_limit' if omitted else 'on_demand_accepted_result_read',
        artifact_name='accepted_categorical_observations', artifact_sha256=left_source['artifact_sha256'],
        derivation=derivation),)


def _annotation_source_sha(step):
    from agent.tools.analysis.hierarchical_annotation import read_evidence as read
    return read(step.result['hierarchy_path'], step.result['hierarchy_sha256'])['source']['sha256']
