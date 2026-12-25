"""Session-scoped discovery and resolution over existing scientific identities."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from agent.schemas import PriorOutputRef, StepOutputRef
from agent.schemas.orchestration import _serialize
from agent.schemas.verification_authority import AuthorityError
from .session_state import digest

SOURCE_FIELDS = ('species', 'assembly', 'tissue_context', 'matrix_semantics')


def registration(member):
    return dict(resource_id=member['resource_id'], record_sha256=member['record_sha256'],
                object_id=member.get('object_id') or 'source.' + member['resource_id'])


def accepted(binding):
    return dict(accepted=binding.to_dict())


def key(reference):
    if 'object_id' in reference:
        return reference['object_id']
    if 'resource_id' in reference:
        return 'source.' + reference['resource_id']
    return digest(_serialize(reference))


def registered_members(value):
    if not isinstance(value, Mapping):
        return ()
    if 'members' in value:
        return tuple(row for row in value['members'] if 'source_path' in row)
    return (value,) if 'resource_id' in value and 'source_path' in value else ()


def file_component(tool, port, member):
    if member['input_type'] == 'fasta' and 'source_index' in member and 'fai' in tool.source_encodings.get(port.name, ()):
        index = member['source_index']
        return dict(member, source_path=index['path'], source_sha256=index['sha256'])
    return member


def source_matches(tool, port, member, *, required_format=None):
    """Use the declared encoding and available file facts for this exact port."""
    types = tool.source_input_types.get(port.name, ())
    kind = member['input_type']
    if kind == 'fasta' and 'source_index' in member and 'fai' in tool.source_encodings.get(port.name, ()):
        return True
    if kind == 'model' and member.get('shared'):
        model = tool.input_ports.get('model')
        return bool(port.name == 'weights' and model and
                    member.get('semantic_type') in model.accepted_upstream_types)
    encodings = tool.source_encodings.get(port.name, ())
    if kind == 'attachment' and encodings == ('fasta',):
        # A FASTA record must begin with a header. This excludes incompatible
        # text without giving the attachment a scientific type or role.
        import gzip
        try:
            with Path(member['source_path']).open('rb') as stream:
                source = gzip.GzipFile(fileobj=stream) if stream.peek(2)[:2] == b'\x1f\x8b' else stream
                return source.read(1) == b'>'
        except (OSError, EOFError):
            return False
    if kind != 'attachment' and required_format in encodings:
        return kind in types and {'external_fragments':'fragments'}.get(kind, kind) == required_format
    if kind == 'attachment' and set(tool.source_encodings.get(port.name, ())) - {'h5ad'} and required_format != 'h5ad':
        return True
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


@dataclass(frozen=True)
class ScientificContext:
    """A task query over captured registrations, results and prior declarations."""
    sessions: object
    interaction: object
    items: tuple
    admitted: Mapping
    members: tuple
    declarations: Mapping
    sources: Mapping = None
    step_id: str = None
    files: Mapping = None
    state: object = None

    @classmethod
    def for_task(cls, sessions, state, interaction, context, admitted):
        members = tuple(context.files.values())
        facts = {identity: row['facts'] for identity, row in state.objects.items() if 'facts' in row}
        return cls(sessions, interaction, context.items, admitted, members, facts, files=context.files, state=state)

    def source_reference(self, source, selected=(), *, port=None, step_id=None, index=0):
        """Follow only the consumer's selected operand and transparent handoffs."""
        from .source_observations import identity_source
        step_id = step_id or self.step_id
        if isinstance(source, StepOutputRef):
            step_id = source.step_id
            port = None
            source = identity_source(source, selected, self.sessions._application.registry)
        if isinstance(source, PriorOutputRef):
            ref = accepted(source.binding)
            for item in self.items:
                if item.binding == source.binding:
                    ref['object_id'] = item.handle
                    break
            return ref
        rows = [s for s in (self.sources or {}).get(step_id, ())
                if port is None or s['target_port'] == port.name]
        if port is None:
            rows = [s for s in rows if s.get('input_name') in self.files]
            if len(rows) != 1:
                return None
        if index < len(rows):
            member = self.files.get(rows[index].get('input_name'))
            if member is not None:
                return registration(member)
        return None

    def source_facts(self, source, selected=(), *, port=None, index=0):
        if not self.declarations or source is None:
            return {}
        ref = self.source_reference(source, selected, port=port, index=index)
        if ref is None:
            return {}
        facts = self.declarations.get(key(ref), {})
        if not isinstance(source, PriorOutputRef):
            return facts
        # A projection can inherit source declarations only over recorded port lineage.
        from agent.orchestration.prior_outputs import source_port
        app = self.sessions._application
        binding = source.binding
        run_id, step_id, role = binding.run_id, binding.step_id, binding.source_port
        seen = set()
        run = None
        while (run_id, step_id) not in seen:
            seen.add((run_id, step_id))
            turn = next((t for t in self.state.results if t.run_id == run_id), None)
            if turn is None:
                break
            origin = next((i for i in self.state.interactions if i.turn_id == turn.turn_id), None)
            if run is None or run.run_id != run_id:
                run = app.run_store.load(run_id)
            step = next(s for s in run.plan.steps if s.step_id == step_id)
            tool = app.registry.get(step.tool_name)
            port = source_port(app.registry, step.tool_name, role)
            consumer = tool.input_ports.get(port.lineage_from_port)
            if consumer is None or not consumer.members or consumer.minimum_items:
                break
            field = consumer.members[0].field_name
            parent = step.arguments.get(field)
            if isinstance(parent, PriorOutputRef):
                run_id, step_id, role = parent.binding.run_id, parent.binding.step_id, parent.binding.source_port
            elif isinstance(parent, StepOutputRef):
                step_id = parent.step_id
                producer = next(s for s in run.plan.steps if s.step_id == step_id)
                roles = [p.name for p in app.registry.get(producer.tool_name).semantic_planning.producer_ports
                         if any(m.field_name == parent.output_key for m in p.members)]
                if len(roles) != 1:
                    break
                role = roles[0]
            else:
                pins = (origin.admitted or {}).get('file_inputs', {}) if origin else {}
                selected = pins.get(step_id, {}).get(field, ())
                if len(selected) == 1:
                    inherited = self.declarations.get(key(registration(selected[0])), {})
                    return {name: inherited[name] for name in ('species','assembly','tissue_context')
                            if name in inherited} | facts
                break
        return facts

    def declarations_for(self, operations, explicit):
        """Retain exact selected references and researcher-authored source facts."""
        registry = self.sessions._application.registry
        selected = {op.step_id: (op.tool_name, op.arguments) for op in operations}
        declarations = {}
        supplied = {(row['step_id'], row['argument']) for row in explicit}
        for op in operations:
            spec = registry.get(op.tool_name)
            for port in spec.semantic_planning.consumer_ports if spec.semantic_planning else ():
                for member in port.members:
                    if member.name == 'sha256' or member.field_name not in op.arguments:
                        continue
                    value = op.arguments[member.field_name]
                    for index, source in enumerate(value if port.minimum_items else (value,)):
                        if isinstance(source, PriorOutputRef) or port.name in spec.source_input_types:
                            ref = self.source_reference(source, selected, port=port, step_id=op.step_id, index=index)
                        else:
                            continue
                        if ref is None:
                            continue
                        if member.name not in ('dataset', 'path'):
                            continue
                        fields = {m.name: m.field_name for m in port.members if m.name in SOURCE_FIELDS}
                        if port.name in ('dataset', 'input_path'):
                            fields = {name: name for name in SOURCE_FIELDS} | fields
                        values = {name:op.arguments[argument] for name, argument in fields.items()
                            if argument in op.arguments and ((op.step_id, argument) in supplied
                                or self.admitted['inputs'].get(argument) == op.arguments[argument])}
                        if values:
                            row = declarations.setdefault(key(ref), dict(source=ref, facts={}))
                            row['facts'].update(values)
        return declarations.values()

    def available_results(self, port):
        """A form may offer compatible publications beyond the model's initial selection."""
        from agent.orchestration.active_context import ActiveContextItem
        from agent.orchestration.prior_outputs import bindings_for_outputs, source_port
        from .turn_context import offered_groups, result_steps
        yield from self.items
        if not port.accepted_upstream_types or self.state is None:
            return
        selected = {item.handle for item in self.items}
        app = self.sessions._application
        for group in offered_groups(self.sessions, self.state, self.interaction):
            locator = group['locator']
            if group['handle'] in selected or not locator.object_id:
                continue
            try:
                steps = result_steps(self.sessions, [locator])
                producer = steps[locator.run_id, locator.step_id][0]
                output = source_port(app.registry, producer.tool_name, locator.source_port, result=producer.result)
                if not port.accepts_output(output):
                    continue
                (_, bindings), = bindings_for_outputs([locator], app.run_store, app.registry, accepted=steps)
            except (ValueError, RuntimeError, OSError, LookupError):
                continue
            for binding in bindings:
                yield ActiveContextItem(group['handle'], binding, locator.name, True)

    def choices(self, tool, port, arguments):
        """Offer the available operands for this missing function input."""
        from agent.orchestration.prior_outputs import channel_for, historical_ports
        registry = self.sessions._application.registry
        contract = tool.selected_scientific_contract(arguments)
        pairs = contract.parameters.get('reference_lineage', {})
        distinct = [arguments[member.field_name] for reference, primary in pairs.items()
                    if primary == port.name for member in tool.input_ports[reference].members
                    if member.field_name in arguments]
        reference_format = contract.inputs.get(port.name, {}).get('format')
        candidates = []
        for item in self.available_results(port):
            if port.name not in historical_ports(tool, item.binding, contract, registry):
                continue
            try:
                channel = channel_for(item.binding, tool.name, port.name, registry)
            except AuthorityError:
                continue
            values = {m.argument_name: PriorOutputRef(item.binding, m.output_key) for m in channel.members}
            offer = dict(handle=item.handle, label=getattr(item,'label', None)
                         or item.binding.tool_name + ' · ' + item.binding.step_id,
                         accepted_binding=item.binding.to_dict())
            candidates.append((values, offer))
        if port.name in tool.source_input_types:
            for member in self.members:
                if not source_matches(tool, port, member, required_format=reference_format):
                    continue
                member = file_component(tool, port, member)
                values = {m.field_name: member['source_sha256' if m.name == 'sha256' else 'source_path']
                          for m in port.members}
                offer = dict(handle=member['object_id'] if member.get('shared') else 'source.' + member['resource_id'], label=member['label'], input_type=member['input_type'], source_input=True,
                    component=dict(path=member['source_path'], sha256=member['source_sha256'], member=_serialize(member)))
                candidates.append((values, offer))
        return tuple(offer for values, offer in candidates if all(
            arguments.get(name, value) == value and value not in distinct for name, value in values.items()))


def bind_call(tool, arguments, selected, *, op, view, receipts, questions, references=None):
    """Ask the selected registration about this call and its exact data lineage."""
    from agent.orchestration.scientific_inputs import (
        OperationPreparationContext, ScientificDiagnostic, ScientificInputRequired,
        ScientificInputRequirement, validate_input_properties,
    )
    from .operation_questions import _owner_requirements, _category_source, _field_object, source_field_path
    from .native_raw_handoff import coordinates

    sessions, current, admitted = view.sessions, view.interaction, view.admitted
    app = sessions._application
    step_id = op['step_id']
    selected_resources = {**op.get('resources', {}), **(references or {})}
    coordinate_fields = ('species', 'assembly', 'tissue_context')
    scoped = dict(admitted)
    selected_coordinates = coordinates([answer['coordinates'] for answer in selected_resources.values()
                                        if answer.get('coordinates')])
    primary = arguments.get('input_path')
    dataset = next((port for port in tool.semantic_planning.consumer_ports
                    if any(m.field_name == 'input_path' for m in port.members)), None)
    established = view.source_facts(primary, selected, port=dataset)
    scoped['primary_source'] = primary
    scoped['primary_facts'] = established
    scoped['source_coordinates'] = {k: established[k] for k in coordinate_fields if k in established} | selected_coordinates
    scoped['coordinate_answers'] = tuple(op.get('coordinate_answers', ()))
    try:
        from pathlib import Path
        from agent.tools.analysis.categorical import has_field
        for name, spec in (*tool.required_arguments.items(), *tool.optional_arguments.items()):
            plan = spec.planning
            if name not in arguments or spec.planning is None or spec.planning.observation_source is None:
                continue
            # The metadata owner validates lists and fields on a different requested axis.
            if (not isinstance(arguments[name], str)
                    or arguments.get('axis', plan.observation_axis) != plan.observation_axis):
                continue
            if 'source_field' in selected_resources.get(name, {}):
                continue
            source = source_field_path(tool, name, arguments, selected, app.registry)
            if isinstance(source, (str, Path)) and not has_field(source, arguments[name], axis=spec.planning.observation_axis):
                raise ScientificInputRequired(ScientificInputRequirement(
                    next(p.name for p in tool.semantic_planning.consumer_ports if any(m.field_name == name for m in p.members)),
                    name, dependencies=('source:bytes',), messages=('The selected field is absent from the required source axis. Select an actual field for this consumer.',)))
        for name, answer in selected_resources.items():
            if 'coordinates' in answer and 'component' in answer:
                pin = answer['component']
                from agent.tools._file_identity import checked_file
                try:
                    checked_file(pin['path'], pin['sha256'])
                except (KeyError, OSError, ValueError) as exc:
                    raise ScientificDiagnostic('PREPARATION_RESOURCE_CHANGED',
                        'The selected reference file changed.') from exc
            if 'source_field' not in answer:
                continue
            spec = tool.required_arguments.get(name) or tool.optional_arguments[name]
            axis = spec.planning.observation_axis
            port = next(p for p in tool.semantic_planning.consumer_ports if p.name == spec.planning.observation_source)
            observed, overwritten = _field_object(tool, port, arguments, selected, app.registry,
                                                  app.run_store, retained_obs=axis == 'obs')
            identity = answer['source_field']
            if (not observed or answer['value'] in overwritten or arguments.get(name) != answer['value']
                    or (identity['tool'], identity['argument'], identity['axis'], identity['port']) !=
                       (tool.name, name, axis, port.name)
                    or answer['component'] != dict(path=observed.path, sha256=observed.sha256)
                    or identity.get('subset_sha256') != observed.identity().get('subset_sha256')
                    or identity.get('accepted_binding') != observed.identity().get('accepted_binding')
                    or not has_field(observed.path, answer['value'], axis=axis)):
                raise ScientificDiagnostic('PREPARATION_CONTEXT_CHANGED',
                    'The selected field or its source has changed.')
        for category in op.get('categories', {}).values():
            _, actual, _ = _category_source(tool, category['parent'], arguments, selected,
                                          app.registry, app.run_store)
            if category != actual:
                raise ScientificDiagnostic('PREPARATION_CONTEXT_CHANGED',
                    'The source or field of a selected category changed.')
        scoped['operation_settings'] = op.get('settings', {})
        scoped['collections'] = {s['target_port']: s for s in op['sources'] if s.get('property') == 'collection'}
        scoped['scientific_context'] = view
        owner_context = OperationPreparationContext(tool, step_id, app.registry, selected, scoped,
            selected_resources, receipts, sessions, current)
        if tool.preparation_owner is not None:
            arguments = tool.preparation_owner(dict(arguments), owner_context)
        validate_input_properties(arguments, owner_context)
    except ScientificInputRequired as exc:
        questions.extend(_owner_requirements(admitted['request_id'], step_id, tool, arguments, exc))
        arguments = arguments if exc.bindings is None else exc.bindings
    return arguments
