"""Exact existing source/artifact views; future outputs remain symbolic.

This adapter preserves identity and delegates bounded metadata reads to the
existing field/assembly owners. It never registers accepted results as uploads.
"""
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from agent.schemas import StepOutputRef, PriorOutputRef
from agent.schemas.verification_authority import digest
from agent.tools._file_identity import pins, checked_file, snapshots, unchanged, snapshot


def checksum_field(port):
    """The registered digest field or an exact atomic manifest-port member."""
    field=port.observation_sha256_field or port.accepted_file_sha256_field
    if field is not None:return field
    members=[m.field_name for m in port.members if m.name in ('sha256','manifest_sha256')]
    return members[0] if len(members)==1 else None


def observation_source(value, selected, registry, *, store=None):
    """Project only resolved subset predicates, without granting future file identity."""
    from dataclasses import replace
    from agent.tools.analysis.cell_subsetting import TOOL, combine_filters
    if isinstance(value, StepOutputRef) and value.output_key == 'matrix_path':
        tool, args = selected.get(value.step_id, (None, {}))
        if tool == TOOL and args.get('filters'):
            source = existing_object(args['input_path'], selected, registry, store=store)
            if source and source.sha256 == args.get('input_sha256'):
                return replace(source, filters=tuple(combine_filters(args['filters'])))
    return existing_object(value, selected, registry, store=store)


def observation_frame(observed, fields, *, axis='obs'):
    """Use the same bounded columns and row indices as AnnData subsetting."""
    import h5py
    from agent.tools.analysis.categorical import selected_observations
    from agent.tools.analysis.cell_subsetting import positions
    filters = observed.filters if axis == 'obs' else ()
    before = observed.checked_snapshot()
    with h5py.File(observed.path, 'r') as handle:
        frame = selected_observations(handle, (*fields, *(f['field'] for f in filters)), axis=axis)
    unchanged(before)
    if filters:
        frame = frame.iloc[positions(frame, filters)]
    return frame


def category_choices(observed, axis, field, types):
    """Read only the bound field, retaining observed JSON scalar types and order."""
    from agent.tools.analysis.cell_subsetting import observed_values
    from .dialogue_evidence import _unsafe_fact_value

    series = observation_frame(observed, (field,), axis=axis)[field]
    return [value for value, _ in observed_values(series)
            if type(value) in types and not _unsafe_fact_value(value)]


def observed_category_counts(path, sha, fields):
    """Read bounded, pinned category counts for display, without exposing labels."""
    import h5py
    from agent.tools.analysis.categorical import selected_observations

    before = snapshots([path])
    pinned = checked_file(path, sha)
    try:
        with h5py.File(pinned, 'r') as handle:
            frame = selected_observations(handle, fields)
    except (ValueError, KeyError, TypeError, OSError):
        frame = None
    unchanged(before)
    return {} if frame is None else {name: int(frame[name].nunique()) for name in fields}


@dataclass(frozen=True)
class ExistingObject:
    path: str
    sha256: str
    accepted_binding: object = None
    table_format: str | None = None
    object_type: str | None = None
    graph_inputs: tuple = ()
    publication_parameters: Mapping = field(default_factory=dict)
    filters: tuple = ()
    verified_snapshot: tuple | None = field(default=None, repr=False, compare=False)

    def checked_snapshot(self):
        before = snapshots([self.path])
        if self.verified_snapshot != before[self.path]:
            checked_file(self.path, self.sha256)
        return before

    def matches_sha256(self, value, registry):
        """Compare a literal digest or its exact accepted atomic-port member."""
        if isinstance(value,str):return value==self.sha256
        if not isinstance(value,PriorOutputRef) or self.accepted_binding is None or value.binding!=self.accepted_binding:
            return False
        from agent.orchestration.prior_outputs import source_port
        port=source_port(registry,value.binding.tool_name,value.binding.source_port)
        field=checksum_field(port)
        return field is not None and value.output_key==field

    def fields(self, axis, *, include_numeric=False):
        from agent.tools.analysis.categorical import fields
        from .dialogue_evidence import _unsafe_fact_field, _unsafe_fact_value
        before = self.checked_snapshot()
        names = fields(self.path, axis=axis, include_numeric=include_numeric)
        unchanged(before)
        return tuple(name for name in names if len(name) <= 80 and name.strip()
                     and not _unsafe_fact_field(name) and not _unsafe_fact_value(name))

    def read_bytes(self, *, max_bytes=4*1024**2):
        """Bounded exact manifest bytes, retaining the selected file identity."""
        import hashlib
        before = snapshots([self.path])
        with open(self.path,'rb') as stream:raw=stream.read(max_bytes+1)
        if len(raw)>max_bytes:raise ValueError('Selected manifest exceeds the preparation metadata bound.')
        unchanged(before)
        if before[self.path] != self.verified_snapshot and hashlib.sha256(raw).hexdigest() != self.sha256:
            raise ValueError('Selected manifest identity changed.')
        return raw

    def slots(self, section):
        """Shallow physical slot names; no array values or scientific eligibility."""
        if section not in ('layers','obsm','obsp'):raise ValueError('Unknown slot section.')
        import h5py
        from agent.tools.analysis.peak_h5ad import metadata_item
        before = self.checked_snapshot()
        with h5py.File(self.path,'r') as handle:
            group=metadata_item(handle,section)
            from itertools import islice
            names = group if isinstance(group, h5py.Group) else ()
            names = tuple(islice((name for name in names if len(name) <= 80
                                  and metadata_item(handle, section+'/'+name) is not None), 64))
        unchanged(before)
        return names

    def identity(self):
        if self.filters:
            return dict(source_sha256=self.sha256, subset_sha256=digest(self.filters),
                        **({'accepted_binding': self.accepted_binding.to_dict()} if self.accepted_binding else {}))
        if self.accepted_binding is not None:
            return dict(accepted_binding=self.accepted_binding.to_dict(), source_sha256=self.sha256)
        return dict(source_path=self.path, source_sha256=self.sha256)


def _lineage_input(semantic, producer, coordinate_lineage):
    parent = producer.lineage_from_port if coordinate_lineage else producer.identity_from_port
    if parent is None:
        return None
    consumer = next(port for port in semantic.consumer_ports if port.name == parent)
    return consumer.members[0].field_name


def identity_parent(value, selected, registry, *, coordinate_lineage=False):
    if value.step_id not in selected:return None
    tool_name,arguments=selected[value.step_id]
    semantic=registry.get(tool_name).semantic_planning
    if semantic is None:return None
    ports=[port for port in semantic.producer_ports if any(member.field_name==value.output_key for member in port.members)]
    if len(ports)!=1:return None
    return arguments.get(_lineage_input(semantic, ports[0], coordinate_lineage))


def accepted_scientific_context(reference, registry, *, store=None, reference_roles=(), representation_slots=False):
    """Read coordinate facts and requested reference pins on the exact accepted source lineage."""
    from agent.orchestration.prior_outputs import required_store, source_port, validate_binding
    from agent.orchestration.verification_authority import _accepted, _accepted_step
    from agent.schemas.verification_authority import AuthorityError
    from agent.tools.data.scatac_reference import canonical_species, species_match
    from .result_reading import _input_step, dependency

    if not isinstance(reference, PriorOutputRef):
        return {}
    binding = reference.binding
    if binding.verification_mode != 'scientific-authority.v2':
        return {}
    store = required_store() if store is None else store
    validate_binding(binding, store=store, registry=registry)
    port = source_port(registry, binding.tool_name, binding.source_port)
    if reference.output_key not in {member.field_name for member in port.members}:
        raise AuthorityError('Scientific context member is outside the accepted source port.')

    run_id, step_id = binding.run_id, binding.step_id
    coordinates, references, seen, conflicts = {}, {}, set(), set()
    origin = None
    slot_roles = {}
    while (run_id, step_id) not in seen:
        seen.add((run_id, step_id))
        stored, planned, state = _accepted_step(store, run_id, step_id)
        if stored.verification.artifact_authority is None:
            break
        _, authority, _, _ = _accepted(store, run_id, step_id, state=state, registry=registry)
        if authority.record['schema_version'] != 2:
            break
        result = authority.record['resources']['result_metadata']
        if representation_slots:
            from agent.tools.analysis.cell_result import representation_key
            for operation in reversed(result.get('scientific_operations') or (result,)):
                package, _, function = operation.get('function_name', '').partition('.')
                key = representation_key(package, function, operation.get('parameters', {}).get('kwargs', {}))
                if key and 'obsm.' + key in operation.get('result_slots', ()):
                    slot_roles.setdefault(key, 'visualization' if function in ('tl.umap', 'tl.tsne') else 'analytical')
            for graph in result.get('parameters', {}).get('graph_inputs', ()):
                slot = graph.get('representation_slot', '')
                if slot.startswith('obsm.') and graph.get('representation_qualified', True):
                    slot_roles.setdefault(slot[5:], 'visualization' if graph.get('visualization') else 'analytical')
        source = result.get('source_identity') or {}
        declared = {**source.get('supplied_declarations', {}), **source.get('declarations', {})}
        for key in ('species', 'assembly', 'tissue_context'):
            value = declared.get(key)
            if key in conflicts or not value or not (isinstance(value, str) or key == 'species' and type(value) is int):
                continue
            previous = coordinates.get(key)
            if previous is not None and not (species_match(previous, value) if key == 'species' else previous == value):
                conflicts.add(key)
                coordinates.pop(key)
            else:
                coordinates.setdefault(key, value)
        for pin in source.get('references', ()) or ():
            if pin['role'] in reference_roles:
                origins = references.setdefault(pin['role'], {})
                origins.setdefault(pin['sha256'], dict(run_id=run_id, step_id=step_id, sha256=pin['sha256']))
        name = _lineage_input(registry.get(stored.tool_name).semantic_planning, port, True)
        parent = _input_step(state, stored, planned, name).arguments.get(name)
        if not isinstance(parent, (StepOutputRef, PriorOutputRef)) or not source.get('sha256'):
            if (stored.tool_name == 'run_snapatac2' and planned.arguments.get('function_name') == 'pp.import_fragments'
                    and isinstance(parent, (str, Path)) and source.get('sha256')):
                origin = dict(run_id=run_id, source_sha256=source['sha256'])
            break
        parent_run, parent_step = dependency(store, run_id, step_id, name)
        parent_result, _, _ = _accepted_step(store, parent_run, parent_step)
        if isinstance(parent, PriorOutputRef):
            parent_port = source_port(registry, parent.binding.tool_name, parent.binding.source_port)
        else:
            semantic = registry.get(parent_result.tool_name).semantic_planning
            ports = [] if semantic is None else [p for p in semantic.producer_ports
                     if any(member.field_name == parent.output_key for member in p.members)]
            if len(ports) != 1:
                break
            parent_port = ports[0]
        parent_sha = parent_result.result.get(checksum_field(parent_port))
        if parent_sha is None:
            break
        if parent_sha != source['sha256']:
            raise AuthorityError('Accepted scientific context source digest changed.')
        run_id, step_id, port = parent_run, parent_step, parent_port
    resolved = canonical_species(coordinates.get('species'))
    if resolved is not None:
        coordinates['species_id'] = resolved
    return dict(binding=binding.to_dict(), coordinates=coordinates,
                references={role: list(origins.values()) for role, origins in references.items()},
                **({'representation_slots': slot_roles} if representation_slots else {}),
                **({'fragment_origin': origin} if origin else {}),
                **({'conflicts': sorted(conflicts)} if conflicts else {}))


def identity_source(value, selected, registry):
    """Follow only an explicit byte-transparent producer contract."""
    seen = set()
    while isinstance(value, StepOutputRef):
        if value.step_id in seen:return None
        seen.add(value.step_id)
        value=identity_parent(value,selected,registry)
    return value


def count_preserving_sources(value, selected, registry, *, group_column=None):
    """Follow matrix handoffs known to keep X, both axes and the selected obs column."""
    from agent.tools.analysis.cell_result import grouping_key, planned_count_preservation
    seen = set()
    while value is not None and value not in seen:
        yield value
        seen.add(value)
        if not isinstance(value, StepOutputRef) or value.step_id not in selected:
            break
        parent = identity_parent(value, selected, registry)
        if parent is None:
            tool, args = selected[value.step_id]
            if (value.output_key != 'matrix_path' or not planned_count_preservation(tool, args)
                    or args.get('cell_subset') is not None
                    or args.get('input_orientation', 'cells_by_features') != 'cells_by_features'
                    or group_column is not None and grouping_key(tool.removeprefix('run_'),
                        args['function_name'], args.get('kwargs', {})) == group_column):
                break
            parent = args.get('input_path')
        value = parent


def existing_object(value, selected, registry, *, store=None):
    value = identity_source(value, selected, registry)
    if isinstance(value, PriorOutputRef):
        from agent.orchestration.prior_outputs import validate_binding, source_port
        from agent.schemas.verification_authority import AuthorityError
        stored = validate_binding(value.binding, store=store, registry=registry)
        port = source_port(registry, value.binding.tool_name, value.binding.source_port)
        if value.output_key not in {m.field_name for m in port.members}:
            raise AuthorityError('Observation member is outside the accepted source port.')
        path = stored.result[value.output_key]
        sha_field = checksum_field(port)
        if sha_field is None:
            raise AuthorityError('Accepted source port has no exact observable file identity.')
        sha = stored.result[sha_field]
        if not isinstance(path,(str,Path)) or not isinstance(sha,str):
            raise AuthorityError('Selected operation did not publish this observable file and digest.')
        before = snapshot(path)
        if value.binding.verification_mode != 'accepted-file.v1':
            checked_file(path, sha)
        table_format=stored.result.get('result_format') if port.semantic_type=='native_genomic_table.v1' else None
        graph_inputs=stored.result.get('parameters', {}).get('graph_inputs', ()) if port.semantic_type=='native_matrix_h5ad.v1' else ()
        parameters=stored.result.get('parameters',{}) if port.semantic_type=='native_matrix_h5ad.v1' else {}
        return ExistingObject(str(path), sha, value.binding, table_format, stored.result.get('object_type'), tuple(graph_inputs), parameters, verified_snapshot=before)
    if isinstance(value, (str, Path)):
        before = snapshot(value)
        return ExistingObject(str(value), pins([value])[0]['sha256'], verified_snapshot=before)
    return None


def inherited_population_slots(binding, slots, registry, *, store=None):
    """Find requested slots carried across a cell-axis change on the accepted dataset lineage."""
    from agent.orchestration.prior_outputs import required_store
    from agent.orchestration.verification_authority import _accepted_step
    from .result_reading import dependency, _input_step

    store = required_store() if store is None else store
    remaining = set(slots)
    run_id, step_id = binding.run_id, binding.step_id
    seen = set()
    while remaining and (run_id, step_id) not in seen:
        seen.add((run_id, step_id))
        stored, planned, state = _accepted_step(store, run_id, step_id)
        spec = registry.get(stored.tool_name)
        effects = spec.selected_scientific_contract(stored.resolved_arguments).effects
        if effects.get('dataset_focus') != 'preserve':
            remaining.difference_update(stored.result.get('result_slots', ()))
        if not remaining:
            break
        if effects.get('axes') == 'transpose' or (effects.get('cell_axis') == 'subset'
                and ('n_original_cells' not in stored.result
                     or stored.result['n_original_cells'] != stored.result.get('n_cells'))):
            return remaining
        if spec.semantic_planning is None:
            break
        port = next((p for p in spec.semantic_planning.producer_ports if p.name == 'dataset'), None)
        parent = None if port is None else port.lineage_from_port or port.identity_from_port
        if parent is None:
            break
        consumer = next(p for p in spec.semantic_planning.consumer_ports if p.name == parent)
        argument = consumer.members[0].field_name
        entry = _input_step(state, stored, planned, argument)
        if not isinstance(entry.arguments.get(argument), (StepOutputRef, PriorOutputRef)):
            break
        run_id, step_id = dependency(store, run_id, step_id, argument)
    return set()


def source_offers(interaction, preceding, tool, port_name):
    """Captured, registered file choices for one exact source-consuming port."""
    from agent.schemas.orchestration import _serialize
    from .dialogue_execution import captured_input_group
    binding = captured_input_group(interaction, preceding)
    types = tool.source_input_types.get(port_name, ())
    if not types or binding is None:
        return ()
    return tuple(dict(handle='source.'+str(index), label=member['label'], source_input=True,
        component=dict(path=member['source_path'],sha256=member['source_sha256'],member=_serialize(member)))
        for index, member in enumerate(binding.members)
        if member['input_type'] in types or binding.attachment_candidates and member['input_type']=='attachment')


def apply_source_choices(admitted, answers, requirements, registry, *, captured_group=None):
    """Add explicit missing source roles through the existing registration binder.

    The reducer has already checked the exact captured offer; this pure replay
    never re-pins source bytes or replaces an already supplied source.
    """
    from agent.schemas.orchestration import _serialize
    from .local_resources import LocalResourceAdmission, RegisteredInputGroup, _group_port, group_role_inputs
    source_answers = [a for a in answers if a['kind'] == 'resource'
        and isinstance(a['value'], Mapping) and a['value'].get('source_input')]
    if not source_answers:
        return admitted
    if registry is None:
        from agent.orchestration.registry import build_default_tool_registry
        registry = build_default_tool_registry()
    values = dict(admitted['inputs'])
    metadata = admitted.get('registered_input')
    if metadata is None and captured_group is not None:
        # A captured offer catalog is not execution attribution until a selected
        # source Answer below binds its exact member to a registered consumer.
        captured = LocalResourceAdmission._submission_binding(dict(
            registered_input=captured_group, execution_inputs=values))
        if type(captured) is not RegisteredInputGroup:
            raise ValueError('Source answers require a captured registered group.')
        metadata = captured.attribution()
    grouped = metadata is not None and 'members' in metadata
    members = [] if not grouped else _serialize(metadata['members'])
    roles = [] if not grouped else _serialize(metadata['roles'])
    for answer in source_answers:
        option = answer['value']
        req = requirements[answer['requirement_id']]
        tool = registry.get(req['tool_name'])
        port, source, _ = _group_port(registry, tool.name, req['port'])
        member = option['component']['member']
        for field in source.members:
            value = member['source_sha256'] if field.name=='sha256' else member['source_path']
            if field.input_name in values and values[field.input_name] != value:
                raise ValueError('A source answer cannot replace a captured source.')
            values[field.input_name] = value
        if grouped:
            indices = [i for i,m in enumerate(members) if m['resource_id']==member['resource_id']]
            if not indices:
                members.append(member); indices=[len(members)-1]
            elif members[indices[0]] != member:
                raise ValueError('A selected source registration changed.')
            role = dict(tool=tool.name,port=port.name,source='source.'+str(indices[0]))
            if role not in roles: roles.append(role)
    admitted = dict(admitted, inputs=values)
    if grouped:
        binding = RegisteredInputGroup(members, values, roles=roles, attachment_candidates=True,
            resource_choice=metadata.get('resource_choice'))
        values=group_role_inputs(binding, roles, registry)
        admitted.update(inputs=values, registered_input=RegisteredInputGroup(members, values,
            roles=roles,attachment_candidates=True,resource_choice=binding.resource_choice).attribution(), roles=roles)
    return admitted
