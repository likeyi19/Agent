"""Session-scoped discovery and resolution over existing scientific identities."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from agent.schemas import PriorOutputRef, StepOutputRef
from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import AuthorityError
from .session_state import digest

SOURCE_FIELDS = ('species', 'assembly', 'tissue_context', 'matrix_semantics')


def registration(member):
    return dict(resource_id=member['resource_id'], record_sha256=member['record_sha256'])


def accepted(binding):
    return dict(accepted=binding.to_dict())


def key(reference):
    return digest(_serialize(reference))


def registered_members(value):
    if not isinstance(value, Mapping):
        return ()
    if 'members' in value:
        return tuple(row for row in value['members'] if 'source_path' in row)
    return (value,) if 'resource_id' in value and 'source_path' in value else ()


def capture_sources(state, received, resource_owner=None):
    """Keep current offer positions; add each Session registration at most once."""
    current = received.get('registered_input') or {}
    offers = {r['resource_id']: registration(r) for r in
              (*registered_members(current), *received.get('attachments', ()))}
    group_types = {'h5ad','groups','attachment'}
    for turn in state.interactions:
        for item in (turn.submission or {}).get('attachments', ()):
            if item['input_type'] not in group_types:
                continue
            identity = registration(item)
            if offers.setdefault(item['resource_id'], identity) != identity:
                from .session_state import SessionConflictError
                raise SessionConflictError('Session source registration changed.')
        for item in registered_members((turn.admitted or {}).get('registered_input')):
            if item.get('input_type') not in group_types:
                continue
            identity = registration(item)
            if offers.setdefault(item['resource_id'], identity) != identity:
                from .session_state import SessionConflictError
                raise SessionConflictError('Session source registration changed.')
    if resource_owner is not None:
        for record in resource_owner.session_records(state.session_id):
            if record.input_type not in group_types:
                continue
            offers.setdefault(record.resource_id, dict(resource_id=record.resource_id,
                                                       record_sha256=record.record_sha256))
    return tuple(offers.values())


def accepted_objects(sessions, revisions, run=None, *, selected=None):
    """Inventory of each Registry-qualified port, retaining its display aliases."""
    from agent.orchestration.prior_outputs import qualified_dependencies_for_locator, companion_output_bindings
    app = sessions._application
    from agent.orchestration.registry import UnknownToolError
    by_locator, known = {}, {}
    for revision in revisions:
        for output in revision.outputs:
            if selected is not None and output not in selected:
                continue
            if run is not None and output.run_id != run.run_id:
                continue
            identity = (output.run_id, output.step_id, output.output_key, output.accepted_step_sha256)
            if identity not in known:
                try:
                    dependencies = qualified_dependencies_for_locator(
                        output, app.run_store, app.registry, through_reusable=True, run=run)
                    binding = next((item for item in dependencies if
                        (item.run_id, item.step_id) == (output.run_id, output.step_id)), None)
                    companions = tuple(view for item in dependencies for view in
                        companion_output_bindings(item, app.run_store, app.registry))
                except (AuthorityError, OSError, UnknownToolError):
                    if selected is not None:
                        raise
                    # Unavailable history is still visible to the read route.
                    # It cannot become an offer for scientific consumption.
                    binding, dependencies, companions = None, (), ()
                known[identity] = binding, tuple(dict.fromkeys((*dependencies, *companions)))
            by_locator[output] = known[identity]
    return by_locator


def model_choices(sessions, state):
    """Project accepted model selections for the existing result control."""
    from .turn_context import result_reference
    app = sessions._application
    publications = accepted_objects(sessions, state.revisions)
    choices = {}
    for revision in reversed(state.revisions):
        for locator in sorted(revision.outputs, key=lambda o: (o.name, o.output_key)):
            if locator.run_id != revision.run_id:
                continue
            _, bindings = publications[locator]
            binding = next((item for item in bindings if (item.run_id, item.step_id) ==
                            (locator.run_id, locator.step_id) and role_for(item, app.registry) == 'model'), None)
            if binding is None:
                continue
            handle = 'session-model-' + key(accepted(binding))[:40]
            canonical = min((o for o in revision.outputs if o.run_id == locator.run_id
                and o.step_id == locator.step_id and o.accepted_step_sha256 == locator.accepted_step_sha256),
                key=lambda o: (o.name, o.output_key))
            identity = dict(revision_id=revision.revision_id, output_name=canonical.name,
                            accepted_step_sha256=canonical.accepted_step_sha256)
            if handle not in choices:
                choices[handle] = (dict(input_set_id=handle, identity=identity,
                    reference=result_reference(sessions, state, identity)), identity)
    return choices


def verify_registered_selection(owner, session_id, selected, checked_sources):
    """Recheck late-selected file identities at the existing reservation boundary."""
    from agent.tools._file_identity import checked_file
    from .local_resources import ResourceAdmissionError
    seen = set()
    for roles in selected.values():
        for reference in roles:
            resource_id = reference.get('resource_id')
            if resource_id is None or resource_id in seen:
                continue
            try:
                record = owner.load(resource_id)
                if (record.record_sha256 != reference['record_sha256']
                        or record.session_id not in (None, session_id)):
                    raise ValueError('Registration differs from the selected source.')
                if checked_sources.get(record.source_path) != record.source_sha256:
                    checked_file(record.source_path, record.source_sha256)
            except (OSError, ValueError) as exc:
                raise ResourceAdmissionError('LOCAL_RESOURCE_INTEGRITY_INVALID') from exc
            seen.add(resource_id)


def role_for(port, registry, store=None, result=None):
    from agent.orchestration.prior_outputs import source_port
    spec = source_port(registry, port.tool_name, port.source_port)
    if registry.get(port.tool_name).collection_member(port.source_port) is not None:
        return 'dataset'
    if spec.semantic_type == 'cell_embedding_h5ad.v1':
        return 'representation'
    if 'cluster' in spec.semantic_type or spec.name in ('groups', 'grouping'):
        return 'grouping'
    if spec.name == 'model' or 'model' in spec.semantic_type and any(m.name == 'manifest_path' for m in spec.members):
        return 'model'
    if spec.name == 'dataset' and store is not None:
        from agent.tools.analysis.cell_result import describe
        if result is None:
            state = store.load(port.run_id)
            result = next(step.result for step in state.steps if step.step_id == port.step_id)
        cell_result = describe(port.tool_name, result)
        if cell_result and cell_result.get('grouping'):
            return 'grouping'
        if cell_result:
            from agent.tools.analysis.cell_result import representation_key
            package, _, function = result.get('function_name', '').partition('.')
            representation = representation_key(package, function,
                result.get('parameters', {}).get('kwargs', {}))
            if cell_result.get('coordinates') or (representation and 'obsm.' + representation in result.get('result_slots', ())):
                return 'representation'
    return spec.name


def source_matches(tool, port, member, *, required_format=None):
    """A neutral upload can qualify as a matrix by its observed storage."""
    types = tool.source_input_types.get(port.name, ())
    kind = member['input_type']
    if kind not in types and not (kind == 'attachment' and 'h5ad' in types):
        return False
    if required_format != 'h5ad' and kind in types:
        return True
    import h5py
    try:
        if not h5py.is_hdf5(member['source_path']):
            return False
        with h5py.File(member['source_path'],'r') as handle:
            return all(key in handle for key in ('obs','var'))
    except (OSError, ValueError):
        return False


def combine_focus(previous, changes):
    """Replace only related roles. Historical products remain in the inventory."""
    focus = _serialize(previous)
    for role in ('dataset', 'model', 'representation', 'grouping'):
        if role in changes and focus.get(role) != changes[role]:
            for dependent in {
                'dataset': ('representation','grouping','reference_labels'),
                'model': ('representation','grouping'),
                'representation': ('grouping',),
                'grouping': (),
            }[role]:
                focus.pop(dependent, None)
            if role == 'dataset':
                # Field references remain usable in history, but a new dataset
                # only retains field focus qualified on one of its exact sources.
                for field_role in tuple(name for name in focus if name.startswith('field.')):
                    retained = [row for row in focus[field_role]
                                if {k:v for k,v in row.items() if k not in ('field','axis')} in changes[role]]
                    if retained:
                        focus[field_role] = retained
                    else:
                        del focus[field_role]
    focus.update(changes)
    return focus


def revision_focus(sessions, state, revision, run=None):
    """Use actual accepted inputs/outputs to record relevant working references."""
    app = sessions._application
    if run is None:
        run = app.run_store.load(revision.run_id)
    turn = next((i for i in state.interactions if i.turn_id == revision.turn_id), None)
    changes = _serialize((None if turn is None else (turn.admitted or {}).get('scientific_selection')) or {})
    steps = {step.step_id: step for step in run.steps}
    by_step = {step.step_id: step for step in run.plan.steps}
    derivatives = {}
    from agent.orchestration.prior_outputs import source_port
    from agent.tools.analysis.cell_result import describe
    preserve_dataset_focus = False

    for output, (primary, bindings) in accepted_objects(sessions, [revision], run).items():
        if primary is None:
            continue
        # A model and its data companion have distinct working roles.
        # A manifest alone is another view of the data, not a new object.
        companion = next((binding for binding in bindings if
            (binding.run_id, binding.step_id) == (primary.run_id, primary.step_id)
            and binding.source_port == 'dataset'), None)
        if companion and primary.source_port == 'model':
            models = changes.setdefault('model', [])
            if accepted(primary) not in models:
                models.append(accepted(primary))
        binding = companion or primary
        step = steps[binding.step_id]
        role = role_for(binding, app.registry, app.run_store, step.result)
        spec = app.registry.get(step.tool_name)
        contract = spec.selected_scientific_contract(step.resolved_arguments)
        descriptor = describe(step.tool_name, step.result)
        existing_focus = contract.effects.get('dataset_focus') == 'preserve'
        preserve_dataset_focus |= existing_focus
        if spec.collection_member(binding.source_port) is not None:
            derivatives[(binding.step_id, binding.source_port)] = accepted(binding)
        if companion is not None:
            port = source_port(app.registry, binding.tool_name, binding.source_port)
            substantive = any(slot != 'uns.agent_native_return' for slot in step.result.get('result_slots', ()))
            changes_axis = contract.effects.get('cell_axis') == 'subset'
            packaging_science = any(ref.run_id == binding.run_id and ref.step_id != binding.step_id
                and ref.source_port == 'dataset' and steps[ref.step_id].attempt_count
                and app.registry.get(ref.tool_name).selected_scientific_contract(
                    steps[ref.step_id].resolved_arguments).effects.get('dataset_focus') != 'preserve'
                for ref in bindings) if existing_focus else False
            if changes_axis or (port.lineage_from_port is not None and descriptor is not None
                    and descriptor['preserves_cell_identity'] and substantive
                    and (not existing_focus or packaging_science)):
                derivatives[(binding.step_id, binding.source_port)] = accepted(binding)
        if role in ('dataset','model','representation','grouping'):
            refs = changes.setdefault(role, [])
            item = accepted(binding)
            if item not in refs:
                refs.append(item)
    if derivatives:
        # Prefer the maximal derivatives within the accepted operation DAG.
        # Multiple unrelated outputs remain available for source selection.
        ancestors = set()
        pending = [parent for step_id, _ in derivatives for parent in by_step[step_id].depends_on]
        while pending:
            key = pending.pop()
            if key not in ancestors:
                ancestors.add(key)
                pending.extend(by_step[key].depends_on)
        current_data = [value for (step_id, _), value in derivatives.items() if step_id not in ancestors]
        changes['dataset'] = current_data
        for role in ('representation', 'grouping'):
            retained = [ref for ref in changes.get(role, ()) if ref in current_data]
            if retained:
                changes[role] = retained
            else:
                changes.pop(role, None)
    elif preserve_dataset_focus and state.scientific_focus.get('dataset'):
        # The selected operand scopes this presentation, not the working data.
        for role in ('dataset', 'representation', 'grouping'):
            changes.pop(role, None)
    # Matrix producers and evaluation steps often retain their source bindings
    # in planned arguments even when those objects have no display locator.
    for step in run.plan.steps:
        if not app.registry.contains(step.tool_name):
            continue
        tool = app.registry.get(step.tool_name)
        for port in tool.semantic_planning.consumer_ports if tool.semantic_planning else ():
            if port.name in changes or (port.name == 'dataset' and preserve_dataset_focus):
                continue
            sources = [step.arguments.get(member.field_name) for member in port.members]
            if port.minimum_items:
                sources = sources[0] or ()
            refs = list(dict.fromkeys(source.binding for source in sources if isinstance(source, PriorOutputRef)))
            if refs:
                role = role_for(refs[0], app.registry, app.run_store) if port.name == 'dataset' else port.name
                changes.setdefault(role, [accepted(ref) for ref in refs])
    return combine_focus(state.scientific_focus, changes)


@dataclass(frozen=True)
class ScientificContext:
    """A task query over captured registrations, publications and focus references."""
    sessions: object
    interaction: object
    items: tuple
    admitted: Mapping
    members: tuple
    focus: Mapping
    declarations: Mapping

    @classmethod
    def for_task(cls, sessions, state, interaction, context, admitted, group):
        task = interaction.preparation
        capture = interaction
        if task is not None and task['task_origin'] != interaction.turn_id:
            capture = next(i for i in state.interactions if i.turn_id == task['task_origin'])
        focus = capture.snapshot.get('scientific_focus', state.scientific_focus)
        members = tuple(group.members) if group is not None else ()
        if not members:
            members = registered_members(admitted.get('registered_input'))
        if admitted and (inventory := (capture.submission or {}).get('scientific_source_inventory')):
            from .local_resources import LocalResourceAdmission
            owner = LocalResourceAdmission(sessions._application._workspace)
            by_id = {member['resource_id']: member for member in members}
            for ref in inventory:
                if ref['resource_id'] in by_id:
                    continue
                record = owner.load(ref['resource_id'])
                if (record.record_sha256 != ref['record_sha256']
                        or record.session_id not in (None, state.session_id)):
                    raise AuthorityError('Scientific source registration changed.')
                by_id[record.resource_id] = dict(ref, source_path=record.source_path,
                    source_sha256=record.source_sha256, input_type=record.input_type, label=record.label)
            members = tuple(by_id.values())
        facts = defaultdict(dict)
        for entry in state.interactions:
            if entry.turn_id == interaction.turn_id:
                break
            admission = entry.admitted or {}
            # A rejected candidate cannot attest which object a declaration
            # described. READY remains authoritative even if execution failed.
            status = admission.get('preparation_result', {}).get('status')
            if status == 'INVALID' or (status == 'NEEDS_INPUT' and
                    (not task or (entry.preparation or {}).get('task_id') != task['task_id'])):
                continue
            for row in admission.get('scientific_declarations', ()):
                facts[key(row['source'])].update(row['facts'])
        return cls(sessions, capture, () if context is None else context.items, admitted, members, focus, facts)

    def source_reference(self, source, selected=(), *, port=None, tool_name=None):
        from .source_observations import identity_source
        if isinstance(source, StepOutputRef):
            source = identity_source(source, selected, self.sessions._application.registry)
        if isinstance(source, PriorOutputRef):
            return accepted(source.binding)
        if not isinstance(source, (str, Path)):
            return None
        group = self.admitted.get('registered_input') or {}
        members = registered_members(group)
        if port is not None and group.get('roles'):
            handles = {row['source'] for row in group['roles'] if row['port'] == port.name and row['tool'] == tool_name}
            picked = [row for i,row in enumerate(members) if f'source.{i}' in handles
                      and row['source_path'] == str(source)]
            if len(picked) == 1:
                return registration(picked[0])
        matches = {key(registration(item)): registration(item) for item in (*members, *self.members)
                   if item['source_path'] == str(source)}
        if len(matches) == 1:
            return next(iter(matches.values()))
        return None

    def source_facts(self, source, selected=(), *, port=None, tool_name=None):
        if not self.declarations or source is None:
            return {}
        ref = self.source_reference(source, selected, port=port, tool_name=tool_name)
        if ref is None:
            return {}
        facts = self.declarations.get(key(ref), {})
        if not isinstance(source, PriorOutputRef):
            return facts
        app = self.sessions._application
        from agent.orchestration.prior_outputs import source_port
        binding = source.binding
        tool = app.registry.get(binding.tool_name)
        port = source_port(app.registry, binding.tool_name, binding.source_port)
        if port.lineage_from_port is None:
            return facts
        consumer = next(p for p in tool.semantic_planning.consumer_ports if p.name == port.lineage_from_port)
        if not consumer.members:
            return facts
        run = app.run_store.load(binding.run_id)
        step = next(op for op in run.plan.steps if op.step_id == binding.step_id)
        parent = step.arguments.get(consumer.members[0].field_name)
        if parent is not None:
            from .result_reading import original_source
            origin = original_source(app.run_store, source.binding.run_id, source.binding.step_id,
                                     cell_axis=True, state=run)
            if origin is not None:
                candidate = self.source_reference(origin['path'])
                if candidate is not None and any(registration(member) == candidate and
                        member['source_sha256'] == origin['sha256'] for member in self.members):
                    inherited = self.declarations.get(key(candidate), {})
                    return {name: inherited[name] for name in ('species','assembly','tissue_context')
                            if name in inherited} | facts
        return facts

    def preparation_receipts(self, operations, explicit, scalars, resource_answers):
        """Retain exact selected references and researcher-authored source facts."""
        registry = self.sessions._application.registry
        selected = {op.step_id: (op.tool_name, op.arguments) for op in operations}
        declarations, selection, explicit_focus = {}, {}, {}
        new_ids = {row['resource_id'] for row in ((self.interaction.submission or {}).get('attachments', ()))}
        exact_results = {key(accepted(item.binding)) for item in self.items if item.selected}
        role_selection = (self.admitted.get('registered_input') or {}).get('roles', ())
        current_explicit = {member['resource_id'] for member in registered_members(
            (self.interaction.submission or {}).get('registered_input'))}
        new_ids.update(current_explicit)
        for op in operations:
            spec = registry.get(op.tool_name)
            effects = spec.selected_scientific_contract(op.arguments).effects
            for port in spec.semantic_planning.consumer_ports if spec.semantic_planning else ():
                for member in port.members:
                    if member.name == 'sha256' or member.field_name not in op.arguments:
                        continue
                    value = op.arguments[member.field_name]
                    for source in (value if port.minimum_items else (value,)):
                        if isinstance(source, PriorOutputRef):
                            ref = accepted(source.binding)
                        elif port.name in spec.source_input_types:
                            ref = self.source_reference(source, selected, port=port, tool_name=op.tool_name)
                        else:
                            continue
                        if ref is None:
                            continue
                        refs = selection.setdefault(port.name, [])
                        if ref not in refs:
                            refs.append(ref)
                        answer = resource_answers.get(op.step_id, {}).get(member.field_name, {})
                        chosen = answer.get('component', {}).get('member') if answer.get('source_input') else None
                        exact_selection = (key(ref) in exact_results or (chosen is not None and ref == registration(chosen))
                            or ('accepted_binding' in answer and ref.get('accepted') == answer['accepted_binding'])
                            or (ref.get('resource_id') in new_ids and any(role['tool'] == op.tool_name
                                and role['port'] == port.name for role in role_selection)))
                        if exact_selection and (port.name != 'dataset' or effects.get('dataset_focus') != 'preserve'):
                            refs = explicit_focus.setdefault(port.name, [])
                            if ref not in refs:
                                refs.append(ref)
                        if member.name not in ('dataset', 'path'):
                            continue
                        fields = {m.name: m.field_name for m in port.members if m.name in SOURCE_FIELDS}
                        if port.name in ('dataset', 'input_path'):
                            fields = {name: name for name in SOURCE_FIELDS} | fields
                        values = {name:op.arguments[argument] for name, argument in fields.items()
                            if argument in op.arguments and (argument in scalars.get(op.step_id, {})
                                or any(row['tool'] == op.tool_name and row['argument'] == argument
                                       and row.get('step_id') in (None, op.step_id) for row in explicit)
                                or self.admitted['inputs'].get(argument) == op.arguments[argument])}
                        if values:
                            row = declarations.setdefault(key(ref), dict(source=ref, facts={}))
                            row['facts'].update(values)
            for name, field in (*spec.required_arguments.items(), *spec.optional_arguments.items()):
                plan = field.planning
                if plan is None or plan.observation_source is None or plan.provenance_role is None:
                    continue
                col = op.arguments.get(name)
                if not isinstance(col, str):
                    continue
                port = next(p for p in spec.semantic_planning.consumer_ports if p.name == plan.observation_source)
                source = op.arguments.get(port.members[0].field_name)
                ref = self.source_reference(source, selected, port=port, tool_name=op.tool_name)
                if ref is not None:
                    role = 'field.' + plan.provenance_role.value
                    qualified = dict(ref, field=col, axis=plan.observation_axis)
                    refs = selection.setdefault(role, [])
                    if qualified not in refs:
                        refs.append(qualified)
        return dict(scientific_selection=selection, scientific_declarations=list(declarations.values()),
                    scientific_explicit_focus=explicit_focus)

    def retained_field(self, source, port, tool, plan, selected):
        if plan.provenance_role is None or self.admitted.get('context') != 'current':
            return None
        ref = self.source_reference(source, selected, port=port, tool_name=tool.name)
        if ref is None:
            return None
        names = {row['field'] for row in self.focus.get('field.' + plan.provenance_role.value, ())
                 if row.get('axis') == plan.observation_axis
                 and {k:v for k,v in row.items() if k not in ('field','axis')} == ref}
        return next(iter(names)) if len(names) == 1 else None

    def public_sources(self):
        """Project facts together with the opaque source handle offered to the LLM."""
        from .dialogue_evidence import _unsafe_fact_value
        return tuple(dict(source=f'source.{index}', focused=any(registration(member) in refs
                               for refs in self.focus.values()),
                          facts={name:value for name,value in self.declarations.get(key(registration(member)), {}).items()
                                 if not _unsafe_fact_value(value)})
                     for index, member in enumerate(self.members))

    def choices(self, tool, port, arguments, *, needs=False):
        """Resolve only real Registry roles, preserving origin and scientific kind."""
        from agent.orchestration.prior_outputs import channel_for, historical_ports
        registry = self.sessions._application.registry
        continued = self.admitted.get('context') == 'current' or bool(self.admitted.get('input_results'))
        received = self.interaction.submission or {}
        new_ids = {r['resource_id'] for r in (*received.get('attachments', ()),
                   *registered_members(received.get('registered_input')))}
        contract = tool.selected_scientific_contract(arguments)
        pairs = contract.parameters.get('reference_lineage', {})
        reference_from = pairs.get(port.name)
        distinct = [arguments[member.field_name] for reference, primary in pairs.items()
                    if primary == port.name for member in tool.input_ports[reference].members
                    if member.field_name in arguments]
        reference_format = contract.inputs.get(port.name, {}).get('format') if reference_from else None
        candidates = []
        explicit_bindings = set()
        for item in self.items:
            if port.name not in historical_ports(tool, item.binding, contract, registry):
                continue
            try:
                channel = channel_for(item.binding, tool.name, port.name, registry)
            except AuthorityError:
                continue
            reference = accepted(item.binding)
            if item.selected:
                explicit_bindings.add(key(reference))
            values = {m.argument_name: PriorOutputRef(item.binding, m.output_key) for m in channel.members}
            offer = dict(handle='accepted.' + key(reference), label=getattr(item,'label', None)
                         or item.binding.tool_name + ' · ' + item.binding.step_id,
                         accepted_binding=item.binding.to_dict())
            candidates.append((reference, values, offer, False))
        if port.name in tool.source_input_types and port.request_sources:
            for index, member in enumerate(self.members):
                if not source_matches(tool, port, member, required_format=reference_format):
                    continue
                reference = registration(member)
                request = port.request_sources[0]
                names = {m.name:m.field_name for m in port.members}
                fields = {'sha256':member['source_sha256']}
                values = {names[m.name]: fields.get(m.name, member['source_path']) for m in request.members}
                if set(values) != set(names.values()):
                    continue
                offer = dict(handle=f'source.{index}', label=member['label'], source_input=True,
                    component=dict(path=member['source_path'], sha256=member['source_sha256'], member=_serialize(member)))
                candidates.append((reference, values, offer, False))
        compatible = [(ref,values,offer,verified_reference) for ref,values,offer,verified_reference in candidates
                      if all(arguments.get(k,v) == v and v not in distinct for k,v in values.items())]
        if port.name == 'model':
            from agent.orchestration.active_context import current_context
            active = current_context()
            for row in active.task.get('retained_parameters', ()) if active else ():
                if row['tool'] != tool.name or 'collection' not in row:
                    continue
                handles = row.get('candidates', (row['result'],))
                allowed = {h for group in active.results if group['handle'] in handles
                           for h in group.get('reusable_inputs', ())}
                keys = {key(accepted(item.binding)) for item in active.items if item.handle in allowed}
                if explicit_bindings and not keys.intersection(explicit_bindings):
                    raise AuthorityError('The selected model does not supply the requested collection.')
                compatible = [option for option in compatible if key(option[0]) in keys]
                if 'candidates' in row and not explicit_bindings:
                    return tuple(compatible)
        # Declared upload roles already supply request inputs. Merely adding
        # a file does not identify it as the measured parent of a publication.
        explicit = [row for row in compatible if key(row[0]) in explicit_bindings
                    or not reference_from and row[0].get('resource_id') in new_ids]
        if reference_from:
            primary = next(p for p in tool.semantic_planning.consumer_ports if p.name == reference_from)
            consumed = arguments.get(primary.members[0].field_name)
            if consumed is None:
                return ()  # The parent may supply the reference once its identity is known.
            compatible = [row for row in compatible if consumed not in row[1].values()]
            explicit = [row for row in explicit if consumed not in row[1].values()]
            if explicit:
                return tuple((ref, values, offer, True) for ref, values, offer, _ in explicit)
            if isinstance(consumed, PriorOutputRef):
                from .result_reading import accepted_parent_source
                from .source_observations import existing_object
                app = self.sessions._application
                origin = accepted_parent_source(app.run_store, registry, consumed)
                if origin is not None:
                    matches = []
                    for row in compatible:
                        component = row[2].get('component')
                        if component is None:
                            artifact = existing_object(row[1][port.members[0].field_name], {}, registry, store=app.run_store)
                            component = dict(path=artifact.path, sha256=artifact.sha256) if artifact is not None else {}
                        if (component.get('path'), component.get('sha256')) == (origin['path'], origin['sha256']):
                            matches.append(row)
                    if matches:
                        return tuple((ref, values, offer, True) for ref, values, offer, _ in matches)
                    if len(port.members) == 1 and port.name in tool.source_input_types:
                        from agent.tools._file_identity import checked_file
                        member = dict(input_type='attachment', source_path=origin['path'])
                        if source_matches(tool, port, member, required_format=reference_format):
                            checked_file(origin['path'], origin['sha256'])
                            ref = dict(source_path=origin['path'], source_sha256=origin['sha256'])
                            return ((ref, {port.members[0].field_name: origin['path']},
                                     {}, 1),)
            # Other Session matrices are choices. A selected prediction or
            # previously focused reference never establishes their biological role.
            return tuple(compatible)
        roles = ('dataset','representation','grouping') if port.name == 'dataset' else (port.name,)
        focused = [row for row in compatible if any(row[0] == ref
            for role in roles
            for ref in self.focus.get(role, ()))]
        if explicit:
            return tuple(explicit)
        if (new_ids or self.admitted.get('context') == 'new') and port.name in tool.source_input_types:
            return ()
        if continued and focused:
            return tuple(focused)
        if continued or needs:
            return tuple(compatible)
        return ()

    def bind(self, tool, port, arguments, answer=None, *, needs=False, choices=None):
        if choices is None:
            choices = self.choices(tool, port, arguments, needs=needs)
        if answer is not None:
            matches = [row for row in choices if row[2] == answer]
            if len(matches) != 1:
                raise AuthorityError('Scientific choice differs from its captured operand.')
            chosen = matches[0]
        elif len(choices) == 1:
            chosen = choices[0]
            if (not chosen[3] and port.name in tool.selected_scientific_contract(arguments).parameters.get('reference_lineage', {})):
                return {}, (chosen[2],)
            competing_ports = {member.field_name for other in tool.semantic_planning.consumer_ports
                               if other.name != port.name and (other.name in tool.source_input_types
                               or other.accepted_upstream_types) for member in other.members}
            consumed = [arguments[field] for field in competing_ports if field in arguments]
            if any(value in consumed for value in chosen[1].values()):
                return {}, (chosen[2],)
        else:
            return {}, tuple(row[2] for row in choices)
        ref, values, offer, _ = chosen
        if offer.get('source_input'):
            from .local_resources import LocalResourceAdmission
            owner = LocalResourceAdmission(self.sessions._application._workspace)
            resource = owner.load(ref['resource_id'])
            member = offer['component']['member']
            if (resource.record_sha256 != ref['record_sha256'] or
                    resource.session_id not in (None, self.sessions._interaction_session_id) or
                    resource.source_sha256 != member['source_sha256'] or resource.source_path != member['source_path']):
                raise AuthorityError('Scientific source registration changed.')
        return values, ()
