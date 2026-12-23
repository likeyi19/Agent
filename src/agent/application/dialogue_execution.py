"""Route explicit new-science commands to the existing Planner/Application.

There is no scientific implementation or implicit workflow/output completion
here. Structured inputs come from the caller; output selection is explicit and
validated against the actual plan before any execution is allowed.
"""
from contextlib import nullcontext
from collections.abc import Mapping
from dataclasses import asdict, replace
import json
import inspect
import re

from agent.schemas import AgentRequest, StepOutputRef
from agent.schemas.orchestration import _serialize, freeze_json_mapping
from .session_state import OutputSelection, SessionTurn, SessionConflictError, digest, selection_uses
from .turn_decisions import (IntentError, ExplicitArgument, ScalarChoiceArgument, SourceFieldArgument, SourceScopedArgument, SourceScopedChoiceArgument, InputRole,
    _input_roles, _scientific_arguments, is_exact_string_argument, is_json_object_argument, _object, _shape,
    visualization_operands,
)




def _parameter_input(registry, tool_name, argument_name):
    """Resolve a canonical scalar identity using its registered request port."""
    if tool_name not in registry.names():
        raise IntentError('unsupported_intent')
    tool = registry.get(tool_name)
    from agent.orchestration.native_parameters import function_choices, input_name
    native_functions = function_choices(tool)
    argument = tool.required_arguments.get(argument_name, tool.optional_arguments.get(argument_name))
    choice = (argument is not None and argument.planning is not None
        and argument.planning.conversational_choice and str in argument.accepted_types
        and bool(argument.choices) and all(v is None or type(v) is str and v.strip() for v in argument.choices)
        and not argument.planning.accepted_artifact_kinds)
    exact_string = argument is not None and is_exact_string_argument(argument)
    json_object = argument is not None and is_json_object_argument(argument)
    if (argument is None or argument.planning is None or not argument.planning.scientific_parameter
            or not (choice or exact_string or json_object or any(t in argument.accepted_types for t in (bool, int, float)))
            or tool.semantic_planning is None):
        raise IntentError('unsupported_intent')
    if exact_string or json_object:
        ports = [port for port in tool.semantic_planning.consumer_ports
                 if any(member.field_name == argument_name for member in port.members)]
        if (len(ports) != 1 or len(ports[0].members) != 1
                or ports[0].accepted_upstream_types or not ports[0].request_sources):
            raise IntentError('ambiguous_parameter')
        if len(ports[0].request_sources) > 1 and not {s.selector for s in ports[0].request_sources[1:]} <= {input_name(tool_name, f, argument_name) for f in native_functions}:
            raise IntentError('ambiguous_parameter')
        source = ports[0].request_sources[0]
        if len(source.members) != 1 or source.members[0].name != ports[0].members[0].name:
            raise IntentError('ambiguous_parameter')
        return source.members[0].input_name, argument
    inputs = {member.input_name for port in tool.semantic_planning.consumer_ports
              for source in (port.request_sources[:1] if native_functions else port.request_sources) for member in source.members
              if len(source.members) == 1 and any(field.name == member.name
                  and field.field_name == argument_name for field in port.members)}
    if len(inputs) != 1:
        raise IntentError('ambiguous_parameter')
    return inputs.pop(), argument


def captured_input_group(interaction, preceding=()):
    """One exact offered file view, without inheriting a pending task's inputs.

    Pending attachment candidates retain their captured order and may append new
    files. Only current received companion values belong to a fresh task; typed
    continuation separately retains its original declarations and associations.
    """
    from .local_resources import LocalResourceAdmission, available_input_view
    view = interaction.snapshot.get('dialogue', {}).get('source_view')
    if view is not None:
        return LocalResourceAdmission._submission_binding(view)
    current = available_input_view(interaction, allow_empty=True)
    if (current.submission or {}).get('candidate_input') is not None:
        from .raw_handoff import _candidate_view
        current = _candidate_view(current)
    pending = interaction.snapshot.get('prerequisite') or {}
    binding = None
    if 'preparation' in interaction.snapshot:
        if not preceding:
            # Capture already projected any offered source fields above. A
            # task with no source view cannot synthesize an input-role group.
            return None
        from .preparation_state import intake_context
        preceding = tuple(i for i in preceding if i.turn_id != interaction.turn_id)
        origin, source = intake_context(interaction, preceding)
        from .preparation_state import intake_task
        intake_owner = intake_task(preceding, source.preparation)
        if intake_owner in ('resources', None) and source.preparation['candidate_origin'] is None:
            return None
        received = current if (interaction.submission or {}).get('candidate_input') is not None else interaction
        try:
            if intake_owner in ('resources', None):
                # A Candidate's external-input Requirements use the same exact
                # registered-member append contract, without legacy role intake.
                offered = source.snapshot.get('dialogue', {}).get('source_view')
                if offered is None and (source.admitted.get('registered_input') or {}).get('composition') != 'scientific-role-selection.v1':
                    # A direct-source scalar question has no attachment catalog
                    # to merge. New captured files are offers, never replacements.
                    metadata = (current.submission or {}).get('registered_input', {})
                    return (LocalResourceAdmission._submission_binding(current.submission)
                            if metadata.get('composition') == 'scientific-role-selection.v1' else None)
                captured = (replace(source, admitted={**source.admitted,
                    'registered_input': offered['registered_input']}) if offered is not None else source)
                binding = _role_binding(origin, captured if captured.admitted.get('registered_input') else None, received)
            elif intake_owner != 'roles':
                from .raw_handoff import source_binding
                binding = source_binding(origin, source, interaction, intake_owner)
            else:
                binding = _role_binding(origin, source, received)
        except IntentError as exc:
            raise SessionConflictError('Captured role selection changed.') from exc
    elif pending.get('field') == 'roles':
        origin, source = _role_source(pending, preceding)
        received = current if (interaction.submission or {}).get('candidate_input') is not None else interaction
        binding = _role_binding(origin, source, received)
    elif pending.get('field') in {'fastq', 'bam', 'fragments', 'annotation'}:
        from .raw_handoff import source_binding
        origin, source = _role_source(pending, preceding)
        binding = source_binding(origin, source, interaction, pending['field'])
    elif pending.get('field') == 'parameters':
        origin, source, values = _parameter_source(pending, preceding)
        metadata = (source.admitted or {}).get('registered_input') or (execution_submission(origin) or {}).get('registered_input', {})
        if metadata.get('composition') == 'scientific-role-selection.v1':
            binding = LocalResourceAdmission._submission_binding(dict(
                registered_input=_serialize(metadata), execution_inputs=values))
    metadata = (current.submission or {}).get('registered_input', {})
    if metadata.get('composition') == 'scientific-role-selection.v1':
        received = LocalResourceAdmission._submission_binding(current.submission)
        if binding is None:
            return received
        return replace(binding, execution_inputs=received.execution_inputs,
                       roles=(), resource_choice=binding.resource_choice,
                       attachment_candidates=received.attachment_candidates)
    return (None if binding is None else replace(binding,
        execution_inputs=(current.submission or {}).get('execution_inputs', {}),
        roles=(), resource_choice=binding.resource_choice, attachment_candidates=True))


def validate_source_fields(interaction, preceding=()):
    """Replay exact offered membership and shallow fields without file I/O."""
    from agent.orchestration.registry import build_default_tool_registry
    from .local_resources import source_field_inputs
    from .session_state import SessionError
    dialogue = interaction.snapshot.get('dialogue', {})
    choices, view = dialogue.get('source_fields'), dialogue.get('source_view')
    if choices is None and view is None:
        return
    try:
        if view is not None:
            snapshot = _serialize(interaction.snapshot)
            for key in ('source_view', 'source_fields'):
                snapshot['dialogue'].pop(key, None)
            expected = captured_input_group(replace(interaction, snapshot=snapshot), preceding)
            if (expected is None or _serialize(view) != dict(
                    execution_inputs=_serialize(expected.execution_inputs),
                    registered_input=expected.attribution())):
                raise ValueError('Captured source view changed.')
        binding = captured_input_group(interaction, preceding)
        if binding is None:
            raise ValueError('Observation fields have no captured file selection.')
        if choices is not None:
            source_field_inputs(build_default_tool_registry(), binding, (), choices)
    except (ValueError, TypeError, KeyError, StopIteration) as exc:
        raise SessionError('Invalid captured observation fields.') from exc


def _argument_fields(registry, interaction, binding=None, roles=None, *, declarations=()):
    from .local_resources import LocalResourceAdmission, source_field_inputs
    if not any(isinstance(d, ScalarChoiceArgument) and
               _parameter_input(registry, d.tool, d.argument)[1].planning.observation_source is not None
               for d in declarations):
        return {}
    if 'source_fields' not in interaction.snapshot.get('dialogue', {}):
        return {}
    admitted = interaction.admitted or {}
    if binding is None:
        metadata = admitted.get('registered_input')
        if metadata is not None and metadata.get('composition') == 'scientific-role-selection.v1':
            binding = LocalResourceAdmission._submission_binding(dict(
                execution_inputs=_serialize(admitted['inputs']), registered_input=_serialize(metadata)))
    if binding is None:
        return {}
    selected = admitted.get('roles', ()) if roles is None else roles
    selected = [asdict(role) if isinstance(role, InputRole) else _serialize(role) for role in selected]
    expected = _source_field_roles(registry, _input_roles(selected), declarations)
    if [asdict(role) for role in expected] != selected:
        raise IntentError('invalid_reference', diagnostic_reason='source_field_role_conflict',
                          operand='parameter.field')
    for declaration in declarations:
        if isinstance(declaration, SourceFieldArgument):
            index = int(declaration.source.split('.')[1])
            if index >= len(binding.members) or binding.members[index]['input_type'] not in ('h5ad','attachment'):
                raise IntentError('invalid_reference', diagnostic_reason='unoffered_source_field',
                                  operand='parameter.field')
    return source_field_inputs(registry, binding, selected,
        interaction.snapshot.get('dialogue', {}).get('source_fields', ()))


def _source_field_roles(registry, roles, declarations):
    """A source-qualified field explicitly selects its one registered input port."""
    from .local_resources import _group_port
    merged = list(roles)
    for declaration in declarations:
        if isinstance(declaration, (SourceScopedArgument, SourceScopedChoiceArgument)) or isinstance(declaration, ExplicitArgument) and declaration.port is not None:
            port = declaration.port
        elif isinstance(declaration, SourceFieldArgument):
            _, argument = _parameter_input(registry, declaration.tool, declaration.argument)
            port = argument.planning.observation_source
            if port is None:
                raise IntentError('invalid_reference')
            # A field selects one dataset, not arbitrary repeated column offers.
            if any(r.tool == declaration.tool and r.port == port and r.source != declaration.source
                   for r in merged):
                raise IntentError('invalid_reference', diagnostic_reason='source_field_role_conflict',
                                  operand='parameter.field')
        else:
            continue
        _group_port(registry, declaration.tool, port)
        role = InputRole(declaration.tool, port, declaration.source)
        if role not in merged:
            merged.append(role)
    return tuple(merged)


def scientific_parameters(registry):
    """Offer registered scientific choices and native defaults, never input values."""
    offered = []
    for tool_name in registry.names():
        tool = registry.get(tool_name)
        for name, spec in {**tool.required_arguments, **tool.optional_arguments}.items():
            try:
                _parameter_input(registry, tool_name, name)
            except IntentError:
                continue
            item = dict(tool=tool_name, argument=name, required=name in tool.required_arguments,
                        description=spec.planning.description)
            if spec.planning.default_when_omitted is not inspect.Parameter.empty:
                from agent.orchestration.semantic_prompt import _safe_registered_value
                item['default_when_omitted'] = _safe_registered_value(spec.planning.default_when_omitted)
            if name == 'function_name' and spec.planning.planner_choice:
                item['native_scope'] = True
            if spec.accepted_types == (bool,):
                item['boolean'] = True
            if spec.planning.conversational_count:
                item['count'] = True
            if spec.planning.conversational_percentage:
                item['accepts_percentage'] = True
            if spec.planning.conversational_choice:
                item['choices'] = [value for value in spec.choices if value is not None]
            elif is_json_object_argument(spec):
                item['json_object'] = True
                if spec.planning.conversational_members:
                    item['members'] = dict(spec.planning.conversational_members)
                if spec.planning.conversational_member_pattern is not None:
                    item['member_pattern'] = spec.planning.conversational_member_pattern
            elif is_exact_string_argument(spec):
                if list in spec.accepted_types:
                    item['ordered_list'] = True
                if spec.planning.selection_options:
                    item['selection_options'] = list(spec.planning.selection_options)
                item.update(exact_string=True, provenance_role=(spec.planning.provenance_role.value if spec.planning.provenance_role is not None else None))
                if spec.planning.observation_source is not None:
                    from .local_resources import source_ports
                    if (tool_name, spec.planning.observation_source) in source_ports(registry):
                        item['observation_source'] = spec.planning.observation_source
                        item['observation_axis'] = spec.planning.observation_axis
            offered.append(item)
    return offered


def scientific_capabilities(registry):
    """Registry descriptions and native signatures for one transient projection."""
    result = {}
    for name in registry.names():
        tool = registry.get(name)
        item = dict(description=tool.planning.description if tool.planning else name)
        if tool.planning and tool.planning.conditional_notes:
            item['notes'] = list(tool.planning.conditional_notes)
        if tool.native_functions is not None:
            item['package'] = tool.native_functions.package
            item['functions'] = dict(tool.native_functions.functions)
        result[name] = item
    return result



def _research_intent(interaction, decision):
    """Bind selected metadata to its captured result group, never to a filename."""
    from .turn_decisions import _validate_comparison, _validate_visualization, _validate_export
    get = decision.get if isinstance(decision, Mapping) else lambda key, default=None: getattr(decision, key, default)
    rows = interaction.snapshot.get('dialogue', {}).get('results', ())
    by_handle = {row['handle']: row for row in rows}
    references = list(get('references', ()))
    input_results = list(get('input_results', ()))
    from .turn_decisions import _validate_input_results
    _validate_input_results(tuple(input_results))
    if any(handle not in by_handle for handle in input_results):
        raise IntentError('invalid_reference')
    drawing, comparison = get('visualization'), get('comparison')
    # ScientificQuestion.comparison is an accepted answer target, not a request
    # to bind one of the outputs of a newly planned calculation.
    if not isinstance(comparison, Mapping) or 'left' not in comparison:
        comparison = None
    delivery = list(get('delivery', ()))
    if drawing is not None:
        _validate_visualization(drawing, planned=get('intent') != 'scientific')
        if 'visualization' not in delivery:
            delivery.append('visualization')
        for operand, key, role in visualization_operands(drawing):
            handle = operand[key]
            if role == 'evaluation_plot' and not handle.startswith('source.'):
                if not set(drawing['views']) <= set(by_handle.get(handle, {}).get('evaluation_views', ())):
                    raise IntentError('invalid_reference')
            if role == 'qc' and handle not in by_handle:
                raise IntentError('invalid_reference')
            if role == 'coordinates' and handle != 'new':
                if handle.startswith('source.'):
                    handle, _, slot = handle.partition(':')
                    if not any(row['source'] == handle and slot in row.get('axes', {}).get('obsm', {}).get('fields', ())
                               for row in interaction.snapshot['dialogue'].get('source_fields', ())):
                        raise IntentError('invalid_reference')
                elif ':' in handle:
                    handle, _, slot = handle.partition(':')
                    if slot not in by_handle.get(handle, {}).get('cell_capabilities', {}).get('coordinate_slots', ()):
                        raise IntentError('invalid_reference')
                elif not by_handle.get(handle, {}).get('cell_capabilities', {}).get('coordinates'):
                    raise IntentError('invalid_reference')
            if handle.startswith('source.'):
                from .result_reading import _captured_source_binding
                binding = _captured_source_binding(interaction)
                member_count = len(binding.members) if hasattr(binding, 'members') else 1
                if int(handle.split('.')[1]) >= member_count:
                    raise IntentError('invalid_reference')
            if handle.startswith('g') and handle not in references:
                references.append(handle)
    if comparison is not None:
        _validate_comparison(comparison)
        if 'comparison' not in delivery:
            delivery.append('comparison')
        references.extend(h for h in (comparison['left'], comparison['right'])
                          if h != 'new' and h not in references)
    export = get('export')
    if export is not None:
        _validate_export(export)
        if get('intent', 'scientific') != 'scientific':
            raise IntentError('unsupported_intent')
        if 'export' not in delivery:
            delivery.append('export')
        measurement = export['measurement']
        if measurement.startswith('source.'):
            from .result_reading import _captured_source_binding
            from .local_resources import ResourceAdmissionError
            try:
                binding = _captured_source_binding(interaction)
            except ResourceAdmissionError as exc:
                raise IntentError('invalid_reference') from exc
            member_count = len(binding.members) if hasattr(binding, 'members') else 1
            if int(measurement.split('.')[1]) >= member_count:
                raise IntentError('invalid_reference')
        operands = [measurement, *(r['output'] for slot in ('observations', 'representations') for r in export[slot])]
        references.extend(h for h in operands if h.startswith('g') and h not in references)
    if any(handle not in by_handle for handle in references):
        raise IntentError('invalid_reference')
    if len(references) > (33 if export is not None else 32) or len(set(references)) != len(references):
        raise IntentError('invalid_reference')
    unfulfilled = get('unfulfilled', ())
    if any(text not in interaction.utterance for text in unfulfilled):
        raise IntentError('ungrounded_operand')
    retained = []
    observation_consumers = set()
    explicit = {(d.tool, d.argument, getattr(d, 'native_function', None)) for d in get('arguments', ())} if not isinstance(decision, Mapping) else set()
    for reference in get('retain_parameters', ()):
        row = by_handle.get(reference.result)
        if reference.collection:
            deferred = reference.result == '@model'
            offered = [group['handle'] for group in (rows if deferred else [row]) if group
                for c in group.get('collections', ()) if (c['argument'], c['consumer_tool'], c['consumer_argument']) ==
                (reference.argument, reference.consumer_tool, reference.consumer_argument)]
            consumer = reference.consumer_tool, reference.consumer_argument
            if (not offered or len(offered) != len(set(offered)) or deferred and len(offered) < 2
                    or reference.consumer_tool != get('target')):
                raise IntentError('invalid_reference', diagnostic_reason='unoffered_collection')
            if consumer in observation_consumers or any(pair[:2] == consumer for pair in explicit):
                raise IntentError('conflicting_scientific_parameter')
            observation_consumers.add(consumer)
            retained.append(dict(result=reference.result, collection=reference.argument,
                **({'candidates':offered} if deferred else {}),
                requested_count=reference.requested_count, tool=consumer[0], argument=consumer[1]))
            continue
        if reference.consumer_tool is not None:
            observed = [] if row is None else [p for p in row.get('observation_choices', ())
                                               if p['argument'] == reference.argument]
            if row is not None and reference.argument.startswith('obs.'):
                field = reference.argument.removeprefix('obs.')
                if field in row.get('cell_capabilities', {}).get('obs_fields', ()):
                    offered = next(item for item in interaction.snapshot['dialogue']['outputs']
                                   if item['handle'] == row['canonical_output'])
                    observed = [dict(field=field, role=None, **{key: offered[key] for key in
                        ('revision_id', 'output_name', 'accepted_step_sha256')})]
            if len(observed) != 1:
                error = IntentError('unavailable_context', diagnostic_reason='retained_field_unavailable',
                                    operand='parameter.field')
                error.retained_field = reference.argument
                error.match_count = len(observed)
                raise error
            if any((tool, argument) == (reference.consumer_tool, reference.consumer_argument)
                   for tool, argument, _ in explicit):
                continue
            consumer = reference.consumer_tool, reference.consumer_argument
            if consumer in observation_consumers:
                raise IntentError('ambiguous_parameter')
            observation_consumers.add(consumer)
            retained.append(dict(result=reference.result, argument=reference.argument,
                tool=reference.consumer_tool, observation_argument=reference.consumer_argument,
                observation=_serialize(observed[0])))
            continue
        candidates = [] if row is None else [p for p in row['parameters'] if p['argument'] == reference.argument]
        if len(candidates) != 1:
            raise IntentError('unavailable_context')
        if (row['tool'], reference.argument, candidates[0].get('native_function')) in explicit:
            continue
        retained.append(dict(result=reference.result, tool=row['tool'], **_serialize(candidates[0])))
    return {k:v for k,v in dict(input_results=input_results, references=references, delivery=delivery,
                               unfulfilled=list(unfulfilled), retained_parameters=retained,
                               visualization=_serialize(drawing), comparison=comparison, export=export).items() if v}


def _with_retained(registry, values, retained):
    values = dict(values)
    names = set()
    for row in retained:
        if 'collection' in row:
            continue  # Resolve from the verified model during preparation.
        if 'observation' in row:
            _, spec = _parameter_input(registry, row['tool'], row['observation_argument'])
            observation = row['observation']
            roles = {spec.planning.provenance_role, observation['role']}
            if spec.planning.observation_source is None or spec.planning.observation_axis != 'obs':
                raise IntentError('invalid_reference', diagnostic_reason='retained_field_consumer')
            # Fields explicitly offered on an accepted matrix have an exact
            # source identity and no previously assigned scientific role.
            exact_field = 'revision_id' in observation and observation['role'] is None
            if not exact_field and len(roles) > 1 and not roles <= {'reference', 'ground_truth'}:
                raise IntentError('invalid_reference', diagnostic_reason='retained_field_role')
            spec.validate(row['observation_argument'], observation['field'])
            continue  # Preparation binds it to the selected observation source.
        name, spec = _parameter_input(registry, row['tool'], row['argument'])
        if row.get('native_function') is not None:
            from agent.orchestration.native_parameters import declaration_input
            name = declaration_input(registry, ExplicitArgument(row['tool'], row['argument'], row['value'],
                native_function=row['native_function']), name)
        spec.validate(row['argument'], row['value'])
        if name in names or name in values and values[name] != row['value']:
            raise IntentError('conflicting_scientific_parameter')
        names.add(name)
        values[name] = _serialize(row['value'])
    return values


def _retained_field_roles(sessions, interaction, retained, roles):
    """Keep an accepted observation field's recorded operand when reusing it.

    Accepted result selection identifies the old operation, not a new dataset.
    Restore only missing registered source roles, by exact record identity in the
    captured offer. Explicit current bindings and native artifact reuse keep their
    existing owners. No file discovery or scientific qualification happens here.
    """
    from .turn_context import stored_step
    from .local_resources import source_ports, _group_port
    state = sessions.load(sessions._interaction_session_id)
    registry = sessions._application.registry
    offered = captured_input_group(interaction, state.interactions[:-1])
    if offered is None:
        return roles
    groups = {g['handle']: g for g in interaction.snapshot['dialogue']['results']}
    outputs = {o['handle']: o for o in interaction.snapshot['dialogue']['outputs']}
    interactions = {i.turn_id: i for i in state.interactions}
    origins = {t.run_id: interactions.get(t.turn_id) for t in state.turns if t.run_id is not None}
    accepted = {}
    selected = list(roles)
    explicit = {(r.tool, r.port) for r in roles}
    received = (interaction.submission or {}).get('execution_inputs', {})
    for row in retained:
        if 'observation' in row or 'collection' in row:
            continue
        _, argument = _parameter_input(registry, row['tool'], row['argument'])
        port_name = argument.planning.observation_source
        key = row['tool'], port_name
        if key not in source_ports(registry) or key in explicit:
            continue
        port, _, _ = _group_port(registry, row['tool'], port_name)
        if any(m.field_name in received for m in port.members):
            continue  # A supplied input is never replaced by accepted context.
        if row['result'] not in accepted:
            output = outputs[groups[row['result']]['canonical_output']]
            revision = next(r for r in state.revisions if r.revision_id == output['revision_id'])
            locator = next(o for o in revision.outputs if o.name == output['output_name'])
            step = stored_step(sessions, locator)
            origin = origins.get(locator.run_id)
            metadata = {} if origin is None else (execution_submission(origin) or {}).get('registered_input', {})
            accepted[row['result']] = step, metadata
        step, metadata = accepted[row['result']]
        if metadata.get('composition') != 'scientific-role-selection.v1':
            continue
        matches = [r for r in metadata['roles'] if r['tool'] == row['tool'] and r['port'] == port_name]
        if not matches:
            continue  # A qualified accepted artifact is not a registered upload.
        if len(matches) != 1 or step.tool_name != row['tool']:
            raise IntentError('ambiguous_parameter')
        source = metadata['members'][int(matches[0]['source'].split('.')[1])]
        if any(step.resolved_arguments.get(m.field_name) != source[
                'source_path' if n == 0 else 'source_sha256'] for n, m in enumerate(port.members)):
            continue  # A composed operation did not consume this original file.
        candidates = [n for n, member in enumerate(offered.members) if all(
            member.get(key) == source.get(key) for key in
            ('resource_id', 'record_sha256', 'source_path', 'source_sha256'))]
        if len(candidates) != 1:
            raise IntentError('unavailable_context')
        role = InputRole(row['tool'], port_name, f'source.{candidates[0]}')
        if any((r.tool, r.port) == key and r != role for r in selected):
            raise IntentError('ambiguous_parameter')
        if role not in selected:
            selected.append(role)
    return tuple(selected)


def _validate_research_intent(interaction):
    from .turn_decisions import Execute, RetainedParameter
    admitted = interaction.admitted or {}
    keys = ('input_results', 'references', 'delivery', 'retained_parameters', 'unfulfilled', 'visualization', 'export')
    if not any(k in admitted for k in keys) and not ('left' in (admitted.get('comparison') or {})):
        return
    if admitted.get('intent') == 'scientific':
        expected = _research_intent(interaction, admitted)
        if any(_serialize(admitted.get(k, ())) != _serialize(expected.get(k, [])) for k in keys):
            raise ValueError('Captured research intention changed.')
        return
    retained = admitted.get('retained_parameters', ())
    decision = Execute(admitted['tool'],
        arguments=_scientific_arguments(_serialize(admitted.get('arguments', ()))),
        references=tuple(admitted.get('references', ())), delivery=tuple(admitted.get('delivery', ())),
        input_results=tuple(admitted.get('input_results', ())),
        retain_parameters=tuple(RetainedParameter(row['result'], row['collection'], row['tool'],
            row['argument'], True, row['requested_count']) if 'collection' in row else
            RetainedParameter(row['result'], row['argument'],
            row['tool'] if 'observation' in row else None, row.get('observation_argument')) for row in retained),
        unfulfilled=tuple(admitted.get('unfulfilled', ())), visualization=admitted.get('visualization'),
        comparison=admitted.get('comparison'))
    expected = _research_intent(interaction, decision)
    if any(_serialize(admitted.get(k, ())) != expected.get(k, [])
           for k in (*keys, 'comparison')):
        raise ValueError('Captured research intention changed.')


def _bind_arguments(registry, utterance, inputs, declarations, *, replace_existing=False,
                    field_choices=None, recorded_inputs=None):
    from .turn_decisions import admit_scientific_argument
    values = dict(inputs)
    names = {}
    scopes = {}
    from .structured_parameters import shadowed_arguments
    explicit = tuple(d for d in declarations if isinstance(d, ExplicitArgument))
    declarations = _scientific_arguments(shadowed_arguments(
        [asdict(d) for d in declarations if not isinstance(d, ExplicitArgument)],
        [asdict(d) for d in explicit])) + explicit
    from agent.orchestration.native_parameters import declaration_input, kwarg_functions
    resolved = []
    for declaration in declarations:
        parameter = declaration.tool + '.' + declaration.argument
        try:
            name, specification = _parameter_input(registry, declaration.tool, declaration.argument)
        except IntentError as exc:
            if exc.reason != 'unsupported_intent' or declaration.tool not in registry.names():
                raise
            raise IntentError('invalid_parameter_value', diagnostic_reason='unregistered_parameter',
                              parameters=(parameter,)) from exc
        try:
            name = declaration_input(registry, declaration, name)
        except ValueError as exc:
            raise IntentError('invalid_parameter_value', parameters=(parameter,)) from exc
        resolved.append((declaration, name, specification, parameter))
    explicit_names = {name for declaration, name, _, _ in resolved
                      if isinstance(declaration, ExplicitArgument)}
    for declaration, name, specification, parameter in resolved:
        column = specification.planning.observation_source is not None
        if (not isinstance(declaration, ExplicitArgument) and not column and not specification.planning.conversational_count
                and not specification.planning.selection_options
                and specification.planning.conversational_choice != isinstance(declaration, ScalarChoiceArgument)):
            raise IntentError('unsupported_intent', diagnostic_reason='parameter_form_mismatch',
                              operand='parameter.form')
        try:
            if isinstance(declaration, ExplicitArgument):
                value = _serialize(declaration.value)
                specification.validate(declaration.argument, value)
                if declaration.argument == 'kwargs':
                    value = {**values.get(name, {}), **value}
            else:
                value = admit_scientific_argument(declaration, utterance, specification,
                    observation_fields=(field_choices or {}).get((declaration.tool, declaration.argument)),
                    recorded_value=None if recorded_inputs is None else recorded_inputs.get(name))
        except IntentError as exc:
            raise IntentError(exc.reason, diagnostic_reason=exc.diagnostic_reason,
                operand=exc.operand, parameters=(parameter,)) from exc
        if declaration.argument == 'kwargs' and replace_existing:
            value = {**values.get(name, {}), **value}
        tool = registry.get(declaration.tool)
        function = getattr(declaration, 'native_function', None)
        if tool.native_functions is not None and declaration.argument == 'kwargs' and value:
            supported = (function in kwarg_functions(tool, set(value)) if function is not None
                         else all(kwarg_functions(tool, {member}) for member in value))
            if not supported:
                raise IntentError('invalid_parameter_value', diagnostic_reason='unsupported_native_member',
                                  parameters=(parameter,))
        if declaration.argument == 'function_name' and getattr(declaration, 'native_function', None) not in (None, value):
            raise IntentError('conflicting_scientific_parameter')
        # The flat request input supplies the planning port. The scoped
        # declaration records retain the individual values for materialization.
        scope = tuple(getattr(declaration, k, None) for k in ('tool', 'port', 'source', 'step_id'))
        key = (name, scope)
        if key in names and names[key] != value and not isinstance(declaration, ExplicitArgument):
            raise IntentError('conflicting_scientific_parameter')
        previous = scopes.get(name)
        separate_source = (previous is not None and previous != scope and
                           (previous[0] != scope[0] or any(previous[1:]) and any(scope[1:])))
        if name in inputs and inputs[name] != value and separate_source and not replace_existing and name not in explicit_names:
            raise IntentError('conflicting_scientific_parameter')
        names[key] = value
        scopes[name] = scope
        if name in values:
            try:
                specification.validate(declaration.argument, values[name])
            except (ValueError, TypeError) as exc:
                raise IntentError('invalid_parameter_value') from exc
            if values[name] != value and not replace_existing and name not in explicit_names and not separate_source:
                raise IntentError('conflicting_scientific_parameter')
        values[name] = value
    return values


def _replay_initial_inputs(registry, interaction, declarations):
    """Replay captured application policy; it grants no scientific authority."""
    from .local_resources import (LocalResourceAdmission, RegisteredInput,
        RegisteredInputGroup, group_role_inputs)
    if (interaction.admitted or {}).get('roles'):
        from .local_resources import available_input_view
        interaction = available_input_view(interaction)
    admitted = _serialize(interaction.admitted)
    received = _serialize(interaction.submission)['execution_inputs']
    original = interaction.submission.get('registered_input', {})
    if original.get('composition') == 'scientific-role-selection.v1':
        binding = LocalResourceAdmission._submission_binding(interaction.submission)
        roles = [asdict(item) for item in _input_roles(admitted.get('roles', []))]
        values = _bind_arguments(registry, interaction.utterance,
            _with_retained(registry, group_role_inputs(binding, roles, registry), admitted.get('retained_parameters', ())), declarations,
            field_choices=_argument_fields(registry, interaction, binding, roles, declarations=declarations),
            recorded_inputs=admitted['inputs'])
        completed = RegisteredInputGroup(binding.members, values, roles=roles,
            resource_choice=binding.resource_choice, attachment_candidates=binding.attachment_candidates)
        expected = (completed.execution_attribution() if admitted.get('registered_input') is None
                    else completed.attribution())
        if _serialize(admitted.get('registered_input')) != expected:
            raise ValueError('Scientific input role attribution changed.')
        return values
    values = _bind_arguments(registry, interaction.utterance,
        _with_retained(registry, received, admitted.get('retained_parameters', ())), declarations,
        recorded_inputs=admitted['inputs'])
    return values


def _validate_argument_record(interaction):
    """Recheck current-turn typed declarations without providers or science."""
    from .session_state import SessionError
    admitted = interaction.admitted or {}
    if interaction.preparation is not None and interaction.preparation['previous'] is not None:
        # The origin retains initial argument grounding; answer deltas have
        # exact submission provenance in the versioned preparation decoder.
        return
    if 'result_edit' in admitted:
        from .structured_parameters import validate_result_edit
        validate_result_edit(interaction)
        return
    if 'scope_selection' in admitted:
        return
    from .structured_parameters import validate_capture
    validate_capture(interaction)
    if 'parameter_continuation' in admitted:
        # Partial and complete replies share the dedicated parameter owner,
        # which validates scope, declarations, source identity and exact inputs.
        return
    if admitted.get('roles') and 'continuation' not in admitted and 'parameter_continuation' not in admitted:
        from .local_resources import available_input_view
        interaction = available_input_view(interaction)
    if not any(k in admitted for k in ('argument', 'arguments', 'retained_parameters')):
        if any(k in admitted for k in ('argument_received_inputs_sha256', 'arguments_received_inputs_sha256')):
            raise SessionError('Missing persisted scientific arguments.')
        if (interaction.submission is not None and 'execution_inputs' in interaction.submission and admitted.get('kind') == 'execute'
                and admitted.get('operation') == 'plan' and 'continuation' not in admitted
                and 'argument' not in admitted and 'selected_candidate' not in admitted
                and _serialize(admitted.get('inputs')) != _serialize(interaction.submission['execution_inputs'])):
            if 'roles' not in admitted:
                raise SessionError('Missing persisted scientific argument declaration.')
            try:
                from agent.orchestration.historical_evaluation import declaration_registry
                if _replay_initial_inputs(declaration_registry(), interaction, ()) != _serialize(admitted['inputs']):
                    raise ValueError('Role binding changed inputs.')
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise SessionError('Invalid persisted scientific input roles.') from exc
        return
    try:
        from agent.orchestration.historical_evaluation import declaration_registry
        registry = declaration_registry()
        if admitted.get('kind') != 'execute' or admitted.get('operation') != 'plan':
            raise ValueError('Scientific declarations require an admitted execution.')
        declarations = _scientific_arguments(_serialize(admitted.get('arguments', ())))
        from .turn_decisions import _validate_arguments
        _validate_arguments(declarations)
        values = _serialize(admitted['inputs'])
        # A completed flat binding can hold only the final value of a repeated
        # source-scoped parameter. Replay ordinary submissions from their original
        # captured inputs below, before applying either declaration.
        if interaction.submission is None or 'continuation' in admitted or 'parameter_continuation' in admitted:
            expected = _bind_arguments(registry, interaction.utterance,
                _with_retained(registry, values, admitted.get('retained_parameters', ())), declarations,
                field_choices=_argument_fields(registry, interaction, declarations=declarations), recorded_inputs=values)
            if expected != values:
                raise ValueError('Arguments differ from admitted values.')
        if 'continuation' not in admitted and 'parameter_continuation' not in admitted:
            if interaction.submission is not None:
                received = _serialize(interaction.submission)['execution_inputs']
                if _replay_initial_inputs(registry, interaction, declarations) != values:
                    raise ValueError('Arguments changed unrelated received inputs.')
                if (admitted.get('registered_input') is not None and admitted['registered_input'] != interaction.submission.get('registered_input')):
                    # H5AD composition changes its binding digest, never source identities.
                    before = interaction.submission.get('registered_input', {})
                    after = admitted['registered_input']
                    if any(before.get(k) != after.get(k)
                           for k in ('resource_id', 'record_sha256', 'tool_name', 'resource_choice')):
                        raise ValueError('Argument changed registered source.')
            else:
                from agent.orchestration.native_parameters import declaration_input
                names = {declaration_input(registry, d, _parameter_input(registry, d.tool, d.argument)[0]) for d in declarations}
                names.update(_parameter_input(registry, row['tool'], row['argument'])[0]
                             for row in admitted.get('retained_parameters', ()) if 'observation' not in row and 'collection' not in row)
                without = {k: v for k, v in values.items() if k not in names}
                if 'arguments_added_inputs' in admitted:
                    added = admitted['arguments_added_inputs']
                    if len(set(added)) != len(added) or not set(added) <= names:
                        raise ValueError('Invalid added argument identities.')
                    without = {k: v for k, v in values.items() if k not in added}
                if admitted.get('arguments_received_inputs_sha256', admitted.get('argument_received_inputs_sha256')) not in (digest(values), digest(without)):
                    raise ValueError('Arguments changed received direct inputs.')
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise SessionError('Invalid persisted scientific arguments.') from exc


def _validate_input_role_record(interaction):
    """Replay captured associations without current sources or scientific reads."""
    from .session_state import SessionError
    if (interaction.admitted or {}).get('roles'):
        from .local_resources import available_input_view
        interaction = available_input_view(interaction)
    admitted = interaction.admitted or {}
    received = (interaction.submission or {}).get('registered_input', {})
    grouped = received.get('composition') == 'scientific-role-selection.v1'
    if not grouped and 'roles' not in admitted:
        return
    if 'continuation' in admitted or 'parameter_continuation' in admitted:
        # Exact origin/last-binding checks are owned by parameter continuation.
        return
    if admitted.get('operation') != 'plan':
        if 'roles' in admitted:
            raise SessionError('Scientific input roles require admitted planning.')
        return
    try:
        from agent.orchestration.historical_evaluation import declaration_registry
        roles = _input_roles(_serialize(admitted.get('roles', [])))
        if not grouped or not roles and not received.get('attachment_candidates'):
            raise ValueError('Missing captured scientific input roles.')
        declarations = _scientific_arguments(_serialize(admitted.get('arguments', [])))
        expected = _replay_initial_inputs(declaration_registry(), interaction, declarations)
        if expected != _serialize(admitted['inputs']):
            raise ValueError('Scientific role inputs differ from captured source identities.')
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise SessionError('Invalid persisted scientific input roles.') from exc


def _parameter_source(reference, preceding):
    """Resolve the exact last accepted pending binding, never scan for a value."""
    origin = next(i for i in preceding if i.turn_id == reference['origin_turn_id'])
    source = next(i for i in preceding if i.turn_id == reference['binding_turn_id'])
    return origin, source, _serialize(source.admitted['inputs'])


def admit_parameter_correction(sessions, interaction, raw, inputs):
    """Retain grounded members and describe missing values for preparation."""
    if interaction.submission is None:
        raise IntentError('invalid_prerequisite')
    import json
    from .resource_continuation import source_kind
    from .scientific_guidance import references_candidate
    from .guidance_selection import candidates
    state = sessions.load(sessions._interaction_session_id)
    refs = candidates(state.interactions, interaction.snapshot)
    predecessor = refs[0]['origin_turn_id'] if refs else interaction.snapshot['dialogue']['predecessor']
    prior = next((i for i in state.interactions if i.turn_id == predecessor), None)
    if references_candidate(interaction, prior):
        raise IntentError('unsupported_intent')
    if (json.loads(raw)['decision']['kind'] == 'request_resources'
            and source_kind(interaction.submission) is None):
        raise IntentError('invalid_prerequisite')
    registry = sessions._application.registry
    from .turn_decisions import (parse_decision, DeclarationGroundingError,
                                 ground_registered_argument, normalize_native_declarations, Execute)
    from .structured_parameters import shadowed_arguments, resolve_sources
    try:
        parse_decision(raw, utterance=interaction.utterance)
    except DeclarationGroundingError:
        pass  # Complete shape has been checked, including every rejected member.
    value = json.loads(raw)['decision']
    if value['kind'] not in {'execute_plan', 'request_resources'}:
        raise IntentError('invalid_prerequisite')
    explicit = resolve_sources((interaction.submission or {}).get('parameter_overrides', ()),
                               captured_input_group(interaction))
    good, missing = [], []
    arguments = normalize_native_declarations(value.get('arguments', []), registry)
    for item in shadowed_arguments(arguments, explicit,
            utterance=interaction.utterance if value['kind'] == 'execute_plan' else None):
        scope = {k: item[k] for k in ('tool', 'argument', 'native_function', 'source', 'port') if item.get(k) is not None}
        _parameter_input(registry, item['tool'], item['argument'])
        pieces = [dict(item, members=[member]) for member in item['members']] if item.get('members') else [item]
        kept = []
        for piece in pieces:
            # A persisted span must cover only the retained members.
            if piece.get('members') and 'evidence' in piece['members'][0]:
                piece = {k:v for k,v in piece.items() if k not in ('literal','start','end')}
            try:
                grounded = ground_registered_argument(piece, interaction.utterance, registry)
                _bind_arguments(registry, interaction.utterance, {}, _scientific_arguments([grounded]))
                kept.append(grounded)
            except IntentError as exc:
                if exc.reason not in {'ungrounded_operand', 'ambiguous_parameter', 'invalid_parameter_value'}:
                    raise
                missing.append(scope | ({'member': piece['members'][0]['name']} if piece.get('members') else {}))
        if kept and item.get('members'):
            members = [m for part in kept for m in part['members']]
            start, end = min(m['start'] for m in members), max(m['end'] for m in members)
            good.append(scope | dict(members=members, start=start, end=end, literal=interaction.utterance[start:end]))
        else:
            good.extend(kept)
    if not missing:
        raise IntentError('invalid_prerequisite')
    clean = dict(value, kind='execute_plan', arguments=good)
    clean.pop('argument', None)
    safe = parse_decision(json.dumps(dict(turn_schema_version=1, decision=clean)))
    from .structured_parameters import merge_decision
    safe = merge_decision(safe, interaction, registry)
    if not isinstance(safe, Execute):
        raise IntentError('invalid_prerequisite')
    safe = replace(safe, missing_parameters=tuple([*safe.missing_parameters, *missing]))
    return admit(sessions, interaction, safe, inputs)


def _missing_parameter_inputs(registry, tool_name, names, values):
    from agent.orchestration.native_parameters import prerequisite_inputs
    projected = prerequisite_inputs(registry.get(tool_name), values)
    effective = values if projected is None else projected
    return [name for name in names if _parameter_input(registry, tool_name, name)[0] not in effective]


def _read_requested_parameters(registry, admitted, names):
    """Read the original unqualified parameter-question contract."""
    if (not isinstance(names, (list, tuple)) or not 1 <= len(names) <= 8
            or any(not isinstance(name, str) for name in names)
            or len(set(names)) != len(names)):
        raise IntentError('invalid_prerequisite')
    missing = [name for name in names if _parameter_input(registry, admitted['tool'], name)[0] not in admitted['inputs']]
    if len(missing) != len(names):
        raise IntentError('conflicting_scientific_parameter')
    return sorted(names)


def _native_count_step(run):
    """Recognize only the worker's typed, nonretryable ASW count requirement."""
    from agent.schemas import StepStatus
    from agent.schemas.run_state import RunLifecycleStatus
    failed = [s for s in run.steps if s.status is StepStatus.FAILED]
    if run.lifecycle_status is not RunLifecycleStatus.FAILED or run.plan is None or len(failed) != 1:
        return None
    step = failed[0]
    args = step.resolved_arguments
    if (step.error is None or step.error.code != 'NATIVE_CLUSTER_COUNT_REQUIRED'
            or step.tool_name != 'run_episcanpy' or args.get('function_name') not in ('tl.kmeans', 'tl.hc')
            or args.get('parameter_selection') != 'asw' or 'num_clusters' in args.get('kwargs', {})
            or step.result is not None):
        return None
    return step


def _native_count_record(run, step):
    from pathlib import Path
    diagnostic = json.loads((Path(step.resolved_arguments['output_dir']) / 'native-error.json').read_text())
    return dict(run_id=run.run_id, step_id=step.step_id,
        function_name=step.resolved_arguments['function_name'], plan_sha256=digest(run.plan.to_dict()),
        diagnostic_sha256=digest(diagnostic)), diagnostic


def _continue_native_count(sessions, interaction, origin, admitted):
    """Rebind the exact attempted plan using the ordinary prepared-plan path.

    PriorOutputRefs retain accepted upstream authority. Outputs from the failed
    run are not promoted to accepted inputs; its unaccepted steps remain in the
    original task. Only a new explicit answer authorizes this new execution.
    """
    from pathlib import Path
    from agent.schemas import StepOutputRef, PriorOutputRef
    app = sessions._application
    failure = origin.prerequisite['native_failure']
    run = app.run_store.load(failure['run_id'])
    step = _native_count_step(run)
    if step is None:
        raise IntentError('invalid_prerequisite')
    record, diagnostic = _native_count_record(run, step)
    if record != failure:
        raise IntentError('invalid_prerequisite')
    state = sessions.load(sessions._interaction_session_id)
    attempted = state.turn(origin.turn_id)
    if (attempted.status != 'failed' or attempted.run_id != run.run_id
            or run.request.request_id != origin.admitted['request_id']):
        raise IntentError('invalid_prerequisite')
    request_id = admitted['request_id']
    effective, _ = app._prepare_request(AgentRequest(request_id, run.request.prompt, admitted['inputs']))
    old_root, new_root = Path(run.request.inputs['output_dir']), Path(effective.inputs['output_dir'])
    steps = []
    for planned in run.plan.steps:
        # Keep typed references, including exact accepted upstream bindings.
        args = dict(planned.arguments)
        if isinstance(args.get('output_dir'), str):
            args['output_dir'] = str(new_root / Path(args['output_dir']).relative_to(old_root))
        if planned.step_id == step.step_id and not isinstance(args['input_path'], (StepOutputRef, PriorOutputRef)):
            args['input_sha256'] = diagnostic['source_sha256']
        steps.append(replace(planned, arguments=args))
    plan = replace(run.plan, plan_id=request_id + ':parameter-answer', request_id=request_id, steps=tuple(steps))
    from .structured_parameters import bound_records, bind_plan
    continued = dict(admitted, native_failure=_serialize(failure))
    rows = bound_records(continued, state.interactions, app.registry,
                         current_utterance=interaction.utterance, interaction=interaction)
    plan = bind_plan(plan, rows, admitted['inputs'], app.registry, continued)
    return dict(continued, native_plan=plan.to_dict())


def request_parameters(sessions, interaction, admitted, names):
    """Capture the existing scoped parameter question and continuation identities."""
    from .structured_parameters import parameter_slots, missing_slots
    registry = sessions._application.registry
    for name in names:
        if isinstance(name, dict) and name.get('evidence') is not None:
            evidence = name['evidence']
            if not isinstance(evidence, str) or not evidence or interaction.utterance.count(evidence) != 1:
                raise IntentError('ungrounded_operand')
    slots = parameter_slots(registry, admitted['tool'], names)
    missing = missing_slots(registry, slots, admitted['inputs'])
    if len(missing) != len(slots):
        raise IntentError('conflicting_scientific_parameter')
    admitted = dict(admitted, parameter_slots=slots)
    pending = dict(origin_turn_id=interaction.turn_id, binding_turn_id=interaction.turn_id,
        field='parameters', tool=admitted['tool'], missing=missing,
        resource_context_sha256=digest(missing))
    return admitted, pending


def _validate_parameter_prerequisite(interaction, preceding):
    from .session_state import SessionError
    from agent.orchestration.historical_evaluation import declaration_registry
    registry = declaration_registry()
    reference = interaction.snapshot.get('prerequisite')
    pending = interaction.prerequisite
    admitted = interaction.admitted or {}
    try:
        if reference is None or pending is not None and pending['origin_turn_id'] == interaction.turn_id:
            if (pending is None or pending['origin_turn_id'] != interaction.turn_id
                    or pending['binding_turn_id'] != interaction.turn_id
                    or admitted.get('kind') != 'execute' or admitted.get('operation') != 'plan'):
                raise ValueError('No originating execution.')
            values = admitted['inputs']
            tool = registry.get(pending['tool'])
            if 'native_failure' in pending:
                from .structured_parameters import pending_slots, missing_slots
                failure = pending['native_failure']
                if (failure['run_id'] != admitted['request_id'] + ':run'
                        or pending['tool'] != admitted['tool']
                        or missing_slots(registry, pending_slots(interaction, registry), values) != list(pending['missing'])):
                    raise ValueError('Native parameter requirement changed.')
                if 'preparation_question' in pending:
                    from .preparation_state import observation
                    q=observation(interaction)
                    reqs=q['requirements']
                    if (interaction.preparation is None or len(reqs)!=1 or reqs[0]['step_id']!=failure['step_id']
                            or reqs[0]['argument']!='kwargs' or reqs[0].get('member')!='num_clusters'
                            or reqs[0].get('applicability',{}).get('native_failure')!=failure):
                        raise ValueError('Native canonical question changed its failed-Run scope.')
                return
            if 'parameter_slots' in admitted:
                from .structured_parameters import parameter_slots, missing_slots
                slots = _serialize(admitted['parameter_slots'])
                if (parameter_slots(registry, admitted['tool'], slots.values()) != slots
                        or missing_slots(registry, slots, values) != list(pending['missing'])
                        or _replay_initial_inputs(registry, interaction,
                            _scientific_arguments(_serialize(admitted.get('arguments', [])))) != _serialize(values)):
                    raise ValueError('Captured parameter scope changed.')
                return
            if 'parameter_request' in admitted:
                if (admitted['tool'] != tool.name
                        or _read_requested_parameters(registry, admitted, admitted['parameter_request']) != list(pending['missing'])
                        or _replay_initial_inputs(registry, interaction,
                            _scientific_arguments(_serialize(admitted.get('arguments', [])))) != _serialize(values)):
                    raise ValueError('Requested parameter scope changed.')
                return
            required = {item['argument'] for item in scientific_parameters(registry)
                        if item['tool'] == tool.name and item['required'] and 'choices' not in item}
            if tool.name == 'select_scATAC_cells':
                from agent.tools.data.scatac_selection_profile import DEFAULTS
                required.update(DEFAULTS)
            missing = sorted(name for name in required if _parameter_input(registry, tool.name, name)[0] not in values)
            if list(pending['missing']) != missing:
                raise ValueError('Missing requirements changed.')
            return
        origin, source, original = _parameter_source(reference, preceding)
        continuation = admitted.get('parameter_continuation', admitted.get('continuation'))
        if continuation is None:
            if pending is None:
                return
            if (pending is None or _serialize(pending) != {k: _serialize(v) for k, v in reference.items()
                    if k != 'predecessor_turn_id'} or admitted.get('kind') != 'clarify'):
                raise ValueError('Pending binding lost.')
            return
        if (set(continuation) != {'origin_turn_id', 'binding_turn_id', 'field'}
                or continuation['field'] != 'parameters'
                or any(continuation[k] != reference[k] for k in ('origin_turn_id', 'binding_turn_id'))
                or admitted.get('tool', reference['tool']) != origin.admitted['tool']
                or admitted.get('revision_id', interaction.base_revision_id) != interaction.base_revision_id):
            raise ValueError('Parameter continuation changed scope.')
        failure = origin.prerequisite.get('native_failure')
        if failure is not None and admitted.get('kind') == 'execute' and admitted.get('native_failure') != failure:
            raise ValueError('Native parameter continuation changed its failed execution.')
        declarations = _scientific_arguments(_serialize(admitted.get('arguments', ())))
        from .structured_parameters import pending_slots
        slots = pending_slots(origin, registry)
        if slots:
            from .structured_parameters import validate_slot_answers
            validate_slot_answers(slots, declarations)
        elif any(d.tool != reference['tool'] for d in declarations):
            raise ValueError('Parameter changed operation.')
        expected = _bind_arguments(registry, interaction.utterance, original, declarations, replace_existing=True,
            field_choices=_argument_fields(registry, replace(interaction, admitted=origin.admitted), declarations=declarations),
            recorded_inputs=admitted['inputs'])
        if expected != _serialize(admitted['inputs']):
            raise ValueError('Parameter continuation changed inputs.')
        expected_metadata = (execution_submission(origin) or {}).get('registered_input')
        require_metadata = (admitted.get('kind') == 'execute' or 'registered_input' in admitted
            or (_received_origin(origin, preceding).admitted or {}).get('kind') == 'request_roles')
        if require_metadata and _serialize(admitted.get('registered_input')) != _serialize(expected_metadata):
            raise ValueError('Parameter continuation changed registered source.')
        if admitted.get('roles', ()) != (origin.admitted or {}).get('roles', ()):
            raise ValueError('Parameter continuation changed scientific input roles.')
        from .structured_parameters import missing_slots
        missing = (missing_slots(registry, slots, expected) if slots else
                   _missing_parameter_inputs(registry, reference['tool'], origin.prerequisite['missing'], expected))
        if admitted.get('kind') == 'clarify':
            wanted = {k: _serialize(v) for k, v in reference.items() if k != 'predecessor_turn_id'}
            wanted.update(binding_turn_id=interaction.turn_id, missing=missing)
            if not missing or _serialize(pending) != wanted or list(admitted['choices']) != missing:
                raise ValueError('Partial clarification changed requirements.')
        elif admitted.get('kind') != 'execute' or missing or pending is not None:
            raise ValueError('Incomplete execution continuation.')
    except (ValueError, TypeError, KeyError, AttributeError, StopIteration) as exc:
        raise SessionError('Invalid pending scientific parameter binding.') from exc


def admit_parameters(sessions, interaction, decision, *, execution_inputs=None):
    """Bind an answer atomically to the exact pending operation and inputs."""
    state = sessions.load(sessions._interaction_session_id)
    reference = interaction.snapshot.get('prerequisite')
    if (decision.pending != '@parameters' or reference is None or reference['field'] != 'parameters'
            or state.generation != interaction.base_generation or state.active_revision_id != interaction.base_revision_id
            or state.interactions[-1].turn_id != interaction.turn_id):
        raise IntentError('invalid_prerequisite')
    validate_prerequisite(interaction, state.interactions[:-1])
    origin, source, values = _parameter_source(reference, state.interactions[:-1])
    if origin.admitted['request_id'] != 'turn-' + digest(dict(session=state.session_id, turn=origin.turn_id)):
        raise IntentError('invalid_prerequisite')
    from .structured_parameters import pending_slots
    slots = pending_slots(origin, sessions._application.registry)
    if slots:
        from .structured_parameters import validate_slot_answers
        validate_slot_answers(slots, decision.arguments)
    elif any(d.tool != reference['tool'] for d in decision.arguments):
        raise IntentError('ambiguous_parameter')
    current = (_serialize(interaction.submission)['execution_inputs'] if interaction.submission is not None
               else _serialize(execution_inputs or {}))
    declared_inputs = {_parameter_input(sessions._application.registry, d.tool, d.argument)[0]
                       for d in decision.arguments}
    for parameter in scientific_parameters(sessions._application.registry):
        if parameter['tool'] != reference['tool']:
            continue
        name, spec = _parameter_input(sessions._application.registry, reference['tool'], parameter['argument'])
        if name in current:
            try:
                spec.validate(parameter['argument'], current[name])
            except (ValueError, TypeError) as exc:
                raise IntentError('invalid_parameter_value') from exc
            if name not in declared_inputs and (name not in values or values[name] != current[name]):
                raise IntentError('conflicting_scientific_parameter')
    # Current received values must agree with the answer; prior accepted values
    # may be corrected only by an exact scoped declaration in this utterance.
    field_choices = _argument_fields(sessions._application.registry, replace(interaction, admitted=origin.admitted),
                                    declarations=decision.arguments)
    _bind_arguments(sessions._application.registry, interaction.utterance, current, decision.arguments,
                    field_choices=field_choices)
    values = _bind_arguments(sessions._application.registry, interaction.utterance, values,
                            decision.arguments, replace_existing=True, field_choices=field_choices)
    original_submission = execution_submission(origin) or {}
    if 'registered_input' in original_submission:
        from .local_resources import LocalResourceAdmission
        original_metadata = (origin.submission or {}).get('registered_input')
        if original_metadata is None:
            original_metadata = (_received_origin(origin, state.interactions).submission or {}).get(
                'registered_input', original_submission['registered_input'])
        current_metadata = (interaction.submission or {}).get('registered_input')
        if (current_metadata is not None
                and (original_metadata.get('composition') == 'scientific-role-selection.v1'
                     or 'resource_choice' in original_metadata or 'resource_choice' in current_metadata)
                and _serialize(current_metadata) != _serialize(original_metadata)):
            raise IntentError('invalid_prerequisite')
        LocalResourceAdmission(sessions._application._workspace, registry=sessions._application.registry).validate_submission(
            execution_submission(origin))
    from .structured_parameters import missing_slots
    missing = (missing_slots(sessions._application.registry, slots, values) if slots else
        _missing_parameter_inputs(sessions._application.registry, reference['tool'], origin.prerequisite['missing'], values))
    continuation = dict(origin_turn_id=origin.turn_id, binding_turn_id=source.turn_id, field='parameters')
    admitted = dict(kind='execute', operation='plan', tool=origin.admitted['tool'],
        revision_id=interaction.base_revision_id,
        request_id='turn-' + digest(dict(session=state.session_id, turn=interaction.turn_id)),
        inputs=values, arguments=[asdict(d) for d in decision.arguments], continuation=continuation,
        registered_input=_serialize(original_submission.get('registered_input')))
    if origin.admitted.get('context') == 'current':
        admitted['context'] = 'current'
    if origin.admitted.get('roles'):
        admitted['roles'] = _serialize(origin.admitted['roles'])
    if missing:
        admitted = dict(kind='clarify', reason='missing_parameter_value', choices=missing, value_required=True,
            inputs=values, arguments=admitted['arguments'], parameter_continuation=continuation,
            registered_input=admitted['registered_input'])
        if origin.admitted.get('context') == 'current':
            admitted['context'] = 'current'
        if origin.admitted.get('roles'):
            admitted['roles'] = _serialize(origin.admitted['roles'])
    if interaction.submission is None:
        admitted['parameter_received_inputs_sha256'] = digest(current)
    if not missing and 'native_failure' in origin.prerequisite:
        admitted = _continue_native_count(sessions, interaction, origin, admitted)
    return admitted


def parameter_record_owners(admitted, interactions, *, interaction=None):
    """Follow only the existing prerequisite links, never conversation order."""
    records = []
    queue = [(admitted,interaction)]
    by_id = {i.turn_id: i for i in interactions}
    visited, selected_scopes = set(), {}
    while queue:
        record,linked = queue.pop()
        if record is None:
            from .scientific_preparation import saved_admission
            record = saved_admission(linked, interactions[:interactions.index(linked)]) or {}
        if linked is not None and linked.preparation is not None:
            for answer in linked.preparation['answers']:
                if answer['kind'] != 'scope' or answer['member'] is not None or answer['step_id'].startswith('@request:'):
                    continue
                previous = by_id[answer['question_turn_id']]
                from .preparation_state import observation
                requirement = next(r for r in observation(previous)['requirements']
                    if r['requirement_id'] == answer['requirement_id'])
                for row in record.get('arguments', ()):
                    if (row.get('step_id') == answer['value'] and row['tool'] == requirement['tool_name']
                            and row['argument'] == requirement['argument']
                            and row.get('native_function') == requirement['native_function']):
                        key = digest({k: _serialize(v) for k, v in row.items() if k != 'step_id'})
                        selected_scopes.setdefault(key, answer['value'])
        projected = []
        for row in record.get('arguments', ()):
            key = digest({k: _serialize(v) for k, v in row.items() if k != 'step_id'})
            projected.append(dict(row, step_id=selected_scopes[key])
                if row.get('step_id') is None and key in selected_scopes else row)
        records.append((dict(record, arguments=projected)
            if _serialize(projected) != _serialize(record.get('arguments', ())) else record,linked))
        if linked is not None and linked.preparation is not None:
            pointer = linked.preparation['previous']
            if pointer is not None and pointer not in visited:
                visited.add(pointer)
                queue.append((by_id[pointer].admitted,by_id[pointer]))
            continue
        continuation = record.get('parameter_continuation', record.get('continuation'))
        if continuation is None:
            continue
        for pointer in dict.fromkeys(continuation.get(k) for k in ('origin_turn_id', 'binding_turn_id')):
            if pointer is not None and pointer not in visited:
                visited.add(pointer)
                queue.append((by_id[pointer].admitted,by_id[pointer]))
    return records


def _parameter_records(admitted, interactions, *, interaction=None):
    return [record for record,_ in parameter_record_owners(admitted,interactions,interaction=interaction)]


def _parameter_identities(admitted, interactions, *, interaction=None):
    """Read only explicitly linked declarations and originally missing identities."""
    identities = set()
    by_id = {i.turn_id: i for i in interactions}
    records = _parameter_records(admitted, interactions,interaction=interaction)
    for record in records:
        continuation = record.get('parameter_continuation', record.get('continuation'))
        if continuation is not None and continuation.get('field') == 'parameters':
            origin = by_id[continuation['origin_turn_id']]
            from .structured_parameters import pending_slots
            slots = pending_slots(origin)
            if slots:
                identities.update((row['tool'], row['argument']) for row in slots.values())
            else:
                identities.update((origin.prerequisite['tool'], name) for name in origin.prerequisite['missing'])
        declarations = list(record.get('arguments', ()))
        if 'argument' in record:
            declarations.append(record['argument'])
        identities.update((d['tool'], d['argument']) for d in declarations)
        identities.update((p['tool'], p['argument']) for p in record.get('retained_parameters', ()))
    return identities


def parameter_scope_choices(admitted, interactions, *, interaction=None):
    return tuple(sorted(tool + '.' + name for tool, name in _parameter_identities(admitted, interactions,interaction=interaction)))


def _requested_implementation(registry, admitted, utterance):
    evidence = admitted.get('implementation_evidence')
    if evidence is None:
        return None
    tool = registry.get(admitted['tool'])
    names = {tool.name.casefold()}
    if tool.native_functions is not None:
        names.add(tool.native_functions.package.casefold())
    if (evidence.casefold() not in names
            or not re.search(r'(?<![A-Za-z0-9_])' + re.escape(evidence) + r'(?![A-Za-z0-9_])', utterance)):
        raise IntentError('ungrounded_operand')
    return tool.name


def _check_parameter_plan(registry, plan, admitted, interactions, *, interaction=None, rows=None):
    """Assert shared exact parameter projection at final scientific admission."""
    from agent.orchestration.native_parameters import parameter_matches, declaration_input, function_choices
    from .structured_parameters import (parameter_projection,preparation_parameter_values,
        assert_parameter_projection,prepared_resource_values)
    if 'result_edit' in admitted:
        from .structured_parameters import check_plan
        check_plan(plan,admitted['arguments'],admitted['inputs'],registry,admitted)
        return {(r['step_id'],r['argument']) for r in admitted['arguments']}
    implementation = None
    if interaction is not None:
        origin = _received_origin(interaction, interactions)
        implementation = _requested_implementation(registry,
            admitted if origin.turn_id == interaction.turn_id else origin.admitted or {}, origin.utterance)
    if implementation is not None and all(step.tool_name != implementation for step in plan.steps):
        raise IntentError('planning_failed')
    if rows is None:
        rows=parameter_projection(admitted,interactions,registry,interaction=interaction)
    prepared=preparation_parameter_values(interaction,interactions,registry)
    authorized=assert_parameter_projection(plan,rows,registry,admitted,prepared_values=prepared)
    prepared_resource_values(plan,admitted,interactions,registry,interaction=interaction)
    # Method declarations select registered operations, possibly several calls
    # of the same function. They are not scalar overrides of prerequisites.
    for record in _parameter_records(admitted,interactions,interaction=interaction):
        for declaration in _scientific_arguments(_serialize(record.get('arguments',()))):
            if declaration.argument!='function_name':continue
            row=_serialize(vars(declaration))
            name,_=_parameter_input(registry,declaration.tool,declaration.argument)
            key=declaration_input(registry,declaration,name)
            expected=admitted['inputs'][key]
            # A bare method name can bind a registered function of that name
            # in another package. Exact API names and scoped requests keep
            # their original consumer, even with other prerequisite tools.
            method = expected.rsplit('.', 1)[-1]
            if (implementation is None and isinstance(declaration, ScalarChoiceArgument)
                    and declaration.literal.casefold() == method.casefold()
                    and not any(row.get(field) for field in ('step_id', 'port', 'source'))):
                selected = [step for step in plan.steps
                            if (function := step.arguments.get('function_name')) in function_choices(registry.get(step.tool_name))
                            and function.rsplit('.', 1)[-1] == method]
            else:
                selected = [step for step in parameter_matches(plan.steps, row, registry, admitted)
                            if step.arguments.get('function_name') == expected]
            if not selected:raise IntentError('planning_failed')
            authorized.update((step.step_id,'function_name') for step in selected)
    for step in plan.steps:
        tool=registry.get(step.tool_name)
        if tool.native_functions is not None:
            functions=dict(tool.native_functions.functions);function=step.arguments.get('function_name');kwargs=step.arguments.get('kwargs',{})
            if function not in functions or not isinstance(kwargs,Mapping) or set(kwargs)-set(functions[function]):
                raise IntentError('invalid_parameter_value')
    return authorized


def _role_source(reference, preceding):
    origin = next(i for i in preceding if i.turn_id == reference['origin_turn_id'])
    source = next(i for i in preceding if i.turn_id == reference['binding_turn_id'])
    # A failed preparation can have valid newly captured declarations even
    # though it cannot authorize execution. Keep those exact accepted inputs
    # when the next explicit answer addresses the same captured question.
    prior = next((i for i in preceding if i.turn_id == reference.get('predecessor_turn_id')), None)
    if (prior is not None and prior.status == 'failed' and prior.admitted is not None
            and prior.admitted.get('kind') == 'execute'
            and 'native_planning_trace' in prior.admitted and 'native_plan' not in prior.admitted
            and prior.admitted.get('continuation') == {k: reference[k]
                for k in ('origin_turn_id', 'binding_turn_id', 'field')}):
        source = prior
    return origin, source


def _role_binding(origin, source, interaction):
    """Only explicit append of registered files may fill captured missing roles."""
    from .local_resources import LocalResourceAdmission, available_input_view
    origin = available_input_view(origin, allow_empty=True)
    received_selection = (interaction.submission or {}).get('registered_input')
    interaction = available_input_view(interaction)
    captured = origin.submission if source is None else dict(
        execution_inputs=_serialize(source.admitted['inputs']),
        registered_input=_serialize(source.admitted['registered_input']))
    original = replace(LocalResourceAdmission._submission_binding(captured), roles=())
    selected = (interaction.submission or {}).get('registered_input')
    if selected is None:
        return original
    current = LocalResourceAdmission._submission_binding(interaction.submission)
    if (received_selection is None and
            getattr(interaction, 'snapshot', {}).get('dialogue', {}).get('source_view') is not None):
        # A fresh-task offer carries no previous resource choice. Continuing a
        # captured task with no new explicit selection retains its old choice.
        current = replace(current, resource_choice=original.resource_choice,
                          attachment_candidates=original.attachment_candidates)
    if original.attachment_candidates and getattr(current, 'attachment_candidates', False):
        captured_ids = {m['resource_id']: m for m in original.members}
        for member in current.members:
            if member['resource_id'] in captured_ids and member != captured_ids[member['resource_id']]:
                raise IntentError('invalid_prerequisite')
        additions = tuple(m for m in current.members if m['resource_id'] not in captured_ids)
        # Repeated references must retain their captured relative order.
        repeated = tuple(m for m in current.members if m['resource_id'] in captured_ids)
        if repeated != tuple(m for m in original.members if m['resource_id'] in {r['resource_id'] for r in repeated}):
            raise IntentError('invalid_prerequisite')
        current = replace(current, members=original.members + additions)
    required = (origin.admitted or {}).get('required_roles', ())
    if (type(current) is not type(original) or current.composition != original.composition
            or current.attachment_candidates != original.attachment_candidates
            or not len(original.members) <= len(current.members) <= (16 if original.attachment_candidates else len(required))
            or current.members[:len(original.members)] != original.members
            or current.resource_choice != original.resource_choice
            or current.roles):
        raise IntentError('invalid_prerequisite')
    if any(key not in original.execution_inputs or original.execution_inputs[key] != value
           for key, value in current.execution_inputs.items()):
        raise IntentError('invalid_prerequisite')
    return replace(original, members=current.members)


def _role_completion(registry, origin, source, interaction, roles, declarations):
    """Replay explicit associations and declarations against one captured group."""
    from .local_resources import (LocalResourceAdmission, RegisteredInputGroup,
        validate_group_roles, group_role_inputs)
    binding = _role_binding(origin, source, interaction)
    required = _serialize(origin.admitted['required_roles'])
    roles = _source_field_roles(registry, roles, declarations)
    previous = () if source is None else _input_roles(_serialize(source.admitted['roles']))
    merged = list(previous)
    for role in roles:
        if any((r.tool, r.port) == (role.tool, role.port) for r in previous) and role not in previous:
            raise IntentError('invalid_prerequisite')
        if role not in merged:
            merged.append(role)
    captured_roles = validate_group_roles(binding, tuple(merged), registry, required)
    base = (_with_retained(registry, _serialize(binding.execution_inputs),
                          (origin.admitted or {}).get('retained_parameters', ()))
            if source is None else _serialize(source.admitted['inputs']))
    values = _bind_arguments(registry, interaction.utterance, base, declarations,
        field_choices=_argument_fields(registry, interaction, binding, captured_roles, declarations=declarations))
    missing = [r for r in required if (r['tool'], r['port']) not in {(v.tool, v.port) for v in merged}]
    metadata = binding.attribution()
    metadata['roles'] = [asdict(r) for r in captured_roles]
    if not missing:
        validate_group_roles(binding, captured_roles, registry, required, complete=True)
        values = dict(group_role_inputs(binding, [asdict(r) for r in captured_roles], registry), **values)
        metadata = RegisteredInputGroup(binding.members, values, roles=[asdict(r) for r in captured_roles],
            resource_choice=binding.resource_choice, attachment_candidates=binding.attachment_candidates).attribution()
    return values, [asdict(r) for r in captured_roles], missing, metadata


def _validate_role_prerequisite(interaction, preceding):
    """Check durable pending role bindings using captured bytes only."""
    from .session_state import SessionError
    from agent.orchestration.historical_evaluation import declaration_registry
    registry = declaration_registry()
    admitted = interaction.admitted or {}
    pending = interaction.prerequisite if (interaction.prerequisite or {}).get('field') == 'roles' else None
    reference = interaction.snapshot.get('prerequisite')
    try:
        initial = admitted.get('kind') == 'request_roles'
        if initial:
            if (reference is not None and pending is None or pending is None
                    or pending['field'] != 'roles' or pending['origin_turn_id'] != interaction.turn_id
                    or pending['binding_turn_id'] != interaction.turn_id
                    or admitted['tool'] not in registry.names()
                    or pending['tool'] != admitted['tool']
                    or _serialize(pending['required_roles']) != _serialize(admitted['required_roles'])
                    or admitted['revision_id'] != interaction.base_revision_id):
                raise ValueError('No captured role request.')
            required = admitted['required_roles']
            if admitted['tool'] not in {r['tool'] for r in required}:
                raise ValueError('Role request has no registered target.')
            origin, source = interaction, None
            additions = _input_roles(_serialize(admitted['roles']))
        else:
            if reference is None or reference['field'] != 'roles':
                raise ValueError('No captured pending role request.')
            origin, source = _role_source(reference, preceding)
            continuation = admitted.get('continuation')
            if continuation is None:
                wanted = {k: _serialize(v) for k, v in reference.items() if k != 'predecessor_turn_id'}
                if pending is not None and (admitted.get('kind') != 'clarify' or _serialize(pending) != wanted):
                    raise ValueError('Role question lost its captured task.')
                return
            if (set(continuation) != {'origin_turn_id', 'binding_turn_id', 'field'}
                    or any(continuation[k] != reference[k] for k in continuation)
                    or admitted.get('tool') != origin.admitted['tool']
                    or admitted.get('revision_id') != interaction.base_revision_id
                    or admitted.get('context') != origin.admitted.get('context')
                    or _serialize(admitted['required_roles']) != _serialize(origin.admitted['required_roles'])):
                raise ValueError('Role continuation changed scope.')
            additions = _input_roles(_serialize(admitted['roles']))
        declarations = _scientific_arguments(_serialize(admitted.get('arguments', [])))
        from .turn_decisions import _validate_arguments
        _validate_arguments(declarations)
        values, roles, missing, metadata = _role_completion(registry, origin, source,
            interaction, additions, declarations)
        if (values != _serialize(admitted['inputs']) or roles != _serialize(admitted['roles'])
                or metadata != _serialize(admitted['registered_input'])):
            raise ValueError('Captured scientific role binding changed.')
        if admitted.get('context') == 'current' and (interaction.base_revision_id is None
                or interaction.snapshot['relations'].get('current') != interaction.base_revision_id):
            raise ValueError('Captured current context changed.')
        if missing:
            wanted = (dict(origin_turn_id=interaction.turn_id, binding_turn_id=interaction.turn_id,
                field='roles', tool=admitted['tool'], required_roles=_serialize(admitted['required_roles']),
                resource_context_sha256=pending['resource_context_sha256']) if initial else
                {k: _serialize(v) for k, v in reference.items() if k != 'predecessor_turn_id'})
            wanted['binding_turn_id'] = interaction.turn_id
            choices = [r['tool'] + '.' + r['port'] for r in missing]
            if (_serialize(pending) != wanted or (not initial and
                    (admitted.get('kind') != 'clarify' or admitted.get('reason') != 'missing_input_roles'
                     or list(admitted.get('choices', ())) != choices or admitted.get('value_required') is not True))):
                raise ValueError('Partial role answer changed requirements.')
        elif initial or admitted.get('kind') != 'execute' or admitted.get('operation') != 'plan' or pending is not None:
            raise ValueError('Invalid completed scientific role request.')
    except (ValueError, TypeError, KeyError, AttributeError, StopIteration) as exc:
        raise SessionError('Invalid pending scientific role binding.') from exc


def admit_role_request(sessions, interaction, decision):
    """Capture a known registered objective without creating a Run or Plan."""
    from .local_resources import available_input_view
    interaction = available_input_view(interaction, allow_empty=True)
    from .local_resources import LocalResourceAdmission
    registry = sessions._application.registry
    if decision.target not in registry.names() or interaction.submission is None:
        raise IntentError('unsupported_intent')
    owner = LocalResourceAdmission(sessions._application._workspace, registry=registry)
    binding = owner._submission_binding(interaction.submission)
    owner.validate_binding(binding)
    admitted = dict(kind='request_roles', tool=decision.target, revision_id=interaction.base_revision_id,
        required_roles=[asdict(r) for r in decision.required_roles], roles=[asdict(r) for r in decision.roles])
    admitted.update(_research_intent(interaction, decision))
    prototype = replace(interaction, admitted=admitted)
    values, roles, missing, metadata = _role_completion(registry, prototype, None, interaction,
        decision.roles, decision.arguments)
    if not missing:
        raise IntentError('invalid_prerequisite')
    admitted.update(inputs=values, roles=roles, registered_input=metadata)
    if decision.arguments:
        admitted['arguments'] = [asdict(d) for d in decision.arguments]
    if decision.context != 'none':
        admitted['context'] = decision.context
    return admitted


def capture_prerequisite(preceding, revision_id, generation, submission, predecessor=None, *,
                         execution_inputs=None, canonical_sources=False, utterance=None, live=False):
    """Offer only the immediately pending request in the same captured scope."""
    if not preceding or predecessor is not None:
        return None
    selection = (submission or {}).get('clarification_choice') or {}
    prior = (next((i for i in preceding if i.turn_id == selection.get('question_turn_id')), None)
             if selection.get('handle', '').startswith('spp.') else preceding[-1])
    if prior is None:
        return None
    if live and not (prior.prerequisite is not None and prior.prerequisite.get('native_failure')):
        # Canonical preparation owns every pre-execution question. Only an
        # actual native scientific failure retains the separate Run-scoped path.
        return None
    if prior.preparation is not None:
        from .preparation_state import head, choices
        if (head(preceding, prior.preparation['task_id']) != prior
                or prior.base_revision_id != revision_id or prior.base_generation != generation
                or prior.status != 'clarification'):
            return None
        if selection and selection.get('handle') not in {c['handle'] for c in choices(prior)}:
            return None
        # Capture only the immutable owner projection. Later exact reduction
        # and the scientific input owner validate submitted identities.
        return (None if prior.prerequisite is None else
                dict(_serialize(prior.prerequisite), predecessor_turn_id=prior.turn_id))
    if (prior.prerequisite is None or prior.base_revision_id != revision_id
            or prior.base_generation != generation):
        return None
    pending = _serialize(prior.prerequisite)
    origins = [i for i in preceding if i.turn_id == pending['origin_turn_id']]
    if len(origins) != 1:
        raise IntentError('invalid_prerequisite')
    origin = origins[0]
    current = dict(execution_inputs=_serialize(execution_inputs or {})) if submission is None else _serialize(submission)
    selected = current.get('registered_input')
    if pending['field'] == 'resources':
        from .resource_continuation import capture
        return capture(prior, origin, current)
    if pending['field'] in {'roles', 'fastq', 'bam', 'fragments', 'annotation'}:
        _, source = _role_source(pending, preceding)
        try:
            if canonical_sources:
                from .session_state import Interaction
                received = Interaction(prior.turn_id, prior.utterance if utterance is None else utterance, revision_id,
                                       generation, {}, submission=current)
                if pending['field'] == 'roles' and current.get('candidate_input') is not None:
                    from .raw_handoff import _candidate_view
                    received = _candidate_view(received)
            else:
                # Historical captures used a submission-only projection. Keep
                # their recorded prerequisite availability unchanged on replay.
                from types import SimpleNamespace
                received = SimpleNamespace(submission=current)
            if pending['field'] in {'fastq', 'bam', 'fragments', 'annotation'}:
                from .raw_handoff import source_binding
                source_binding(origin, source, received)
            else:
                _role_binding(origin, source, received)
        except (ValueError, TypeError, KeyError, AttributeError):
            return None
        return dict(**pending, predecessor_turn_id=prior.turn_id)
    if pending['field'] == 'parameters':
        from agent.orchestration.registry import build_default_tool_registry
        registry = build_default_tool_registry()
        original = dict(execution_inputs=_serialize(origin.admitted['inputs']))
        metadata = (origin.submission or {}).get('registered_input')
        if metadata is None:
            metadata = (_received_origin(origin, preceding).submission or {}).get('registered_input')
        if metadata is not None:
            original['registered_input'] = _serialize(metadata)
        if selected is not None and selected != original.get('registered_input'):
            return None
        permitted = {_parameter_input(registry, pending['tool'], item['argument'])[0]
                     for item in scientific_parameters(registry) if item['tool'] == pending['tool']}
        for key, value in current.get('execution_inputs', {}).items():
            if key not in permitted and original['execution_inputs'].get(key) != value:
                return None
        return dict(**pending, predecessor_turn_id=prior.turn_id)
    return None


def validate_prerequisite(interaction, preceding):
    """Validate optional Session references without reading providers or science."""
    from .session_state import SessionError
    admitted = interaction.admitted or {}
    record = interaction.preparation
    if record is not None and admitted.get('native_failure'):
        # Canonical controls retain the existing failed-Run continuation owner.
        _validate_parameter_prerequisite(interaction, preceding)
        return
    if record is not None:
        from .preparation_state import intake_task
        if (intake_task((*preceding, interaction), record) == 'resources'
                and (record['previous'] is None or any(a['kind']=='input_resource' for a in record['answers']))):
            from .resource_continuation import validate
            validate(interaction, preceding)
            return
    if record is not None:
        from .preparation_state import intake_task
        if (intake_task((*preceding, interaction), record) in {'fastq','bam','fragments','annotation'}
                and (record['previous'] is None or 'declarations' in record
                     or any(a['kind']=='declaration' for a in record['answers']))):
            if admitted:
                from .scientific_preparation import validate_source_admission
                validate_source_admission(interaction, preceding)
            return
    if record is not None and 'resume' in record:
        from .scientific_preparation import resume_admission
        from .preparation_state import PREPARATION_OUTPUT_FIELDS
        expected = resume_admission(interaction, preceding, record)
        actual = {k: _serialize(v) for k, v in admitted.items()
                  if k not in PREPARATION_OUTPUT_FIELDS}
        if admitted and actual != expected:
            raise SessionError('Resumed preparation changed its original admission.')
        return
    if record is not None and record['version'] >= 2:
        from .preparation_state import intake_task
        if intake_task((*preceding, interaction), record) == 'roles':
            from .scientific_preparation import validate_role_admission
            validate_role_admission(interaction, preceding)
            return
    if (record is not None and record['previous'] and (record['answers'] or record.get('authorization'))
            and all(a['kind'] in (('scalar', 'scope', 'resource') if record['version'] >= 2 else ('scalar', 'scope')) and a['provenance'] in ('exact_submission','interpreted_resource','interpreted_parameter')
                    for a in record['answers'])):
        if admitted:
            from .preparation_state import PREPARATION_OUTPUT_FIELDS, continued_admission
            expected = continued_admission(preceding, record, admitted.get('request_id'))
            if record['version'] == 1:
                previous = next(i for i in preceding if i.turn_id == record['previous'])
                expected.update({k: _serialize(v) for k, v in previous.admitted.items() if k in {'choices', 'resource_options'}})
            actual = {k: _serialize(v) for k, v in admitted.items()
                      if k not in (PREPARATION_OUTPUT_FIELDS
                                  if record['version'] >= 2 else {'preparation_result', 'native_resource_bindings'})}
            if actual != expected:
                raise SessionError('Exact preparation answer changed its admitted task.')
        return
    if 'result_edit' in admitted:
        from .structured_parameters import validate_result_edit
        validate_result_edit(interaction)
        return
    if 'scope_selection' in admitted:
        from .structured_parameters import validate_scope
        validate_scope(interaction, preceding)
        return
    if (interaction.prerequisite is not None and
            (admitted.get('kind') == 'answer' and admitted.get('intent') == 'guidance'
             or interaction.status == 'failed' and interaction.admitted is None)):
        expected = capture_prerequisite(preceding, interaction.base_revision_id,
            interaction.base_generation, interaction.submission,
            interaction.snapshot.get('dialogue', {}).get('requested_predecessor'),
            canonical_sources='source_view' in interaction.snapshot.get('dialogue', {}),
            utterance=interaction.utterance if interaction.snapshot.get('dialogue', {}).get('prerequisite_capture_version') == 2 else None)
        if (expected is None or _serialize(interaction.snapshot.get('prerequisite')) != expected
                or _serialize(interaction.prerequisite) != {
                    k: v for k, v in expected.items() if k != 'predecessor_turn_id'}):
            raise SessionError('Pending context changed its captured scientific prerequisite.')
        return
    _validate_research_intent(interaction)
    reference = interaction.snapshot.get('prerequisite') or {}
    raw_fields = {'fastq', 'bam', 'fragments', 'annotation'}
    fresh_task = ('source_view' in interaction.snapshot.get('dialogue', {})
        and admitted.get('kind') in {'execute', 'request_roles', 'request_resources'}
        and admitted.get('continuation', {}).get('field') not in raw_fields)
    if (raw_fields.intersection(admitted)
            or reference.get('field') in raw_fields and not fresh_task):
        from .raw_handoff import validate
        validate(interaction, preceding)
        if (interaction.prerequisite or {}).get('field') == 'parameters':
            _validate_parameter_prerequisite(interaction, preceding)
        return
    resource_continuation = admitted.get('continuation', {}).get('field') == 'resources'
    if (admitted.get('kind') == 'request_resources' or resource_continuation
            or (interaction.prerequisite or {}).get('field') == 'resources'):
        from .resource_continuation import validate
        validate(interaction, preceding)
        if (interaction.prerequisite or {}).get('field') == 'parameters':
            _validate_parameter_prerequisite(interaction, preceding)
        return
    role_continuation = admitted.get('continuation', {}).get('field') == 'roles'
    if (admitted.get('kind') == 'request_roles' or role_continuation
            or (interaction.prerequisite or {}).get('field') == 'roles'
            or (interaction.snapshot.get('prerequisite') or {}).get('field') == 'roles'):
        captured = _serialize(interaction.snapshot)
        expected = capture_prerequisite(preceding, interaction.base_revision_id,
            interaction.base_generation, interaction.submission,
            captured.get('dialogue', {}).get('requested_predecessor'),
            canonical_sources='source_view' in captured.get('dialogue', {}),
            utterance=interaction.utterance if captured.get('dialogue', {}).get('prerequisite_capture_version') == 2 else None)
        if captured.get('prerequisite') != expected:
            raise SessionError('Pending declaration capture changed.')
        _validate_role_prerequisite(interaction, preceding)
        if (interaction.prerequisite or {}).get('field') == 'parameters':
            _validate_parameter_prerequisite(interaction, preceding)
        elif not role_continuation and admitted.get('kind') != 'request_roles':
            _validate_input_role_record(interaction)
            _validate_argument_record(interaction)
        return
    if 'context' in admitted:
        captured = interaction.snapshot
        if (admitted['context'] not in ('current', 'new')
                or captured['relations'].get('current') != interaction.base_revision_id
                or not (admitted.get('operation') == 'plan' or 'parameter_continuation' in admitted)):
            raise SessionError('Invalid captured execution context.')
        continuation = admitted.get('parameter_continuation', admitted.get('continuation'))
        if continuation is not None:
            origin = next((i for i in preceding if i.turn_id == continuation['origin_turn_id']), None)
            if origin is None or (origin.admitted or {}).get('context') != admitted['context']:
                raise SessionError('Pending execution context changed.')
    continuation = admitted.get('parameter_continuation', admitted.get('continuation'))
    if continuation is not None:
        origin = next((i for i in preceding if i.turn_id == continuation['origin_turn_id']), None)
        if origin is not None and (origin.admitted or {}).get('context') != admitted.get('context'):
            raise SessionError('Pending execution context changed.')
    _validate_input_role_record(interaction)
    _validate_argument_record(interaction)
    captured = _serialize(interaction.snapshot)
    expected = capture_prerequisite(preceding, interaction.base_revision_id,
        interaction.base_generation, interaction.submission,
        captured.get('dialogue', {}).get('requested_predecessor'),
        canonical_sources='source_view' in captured.get('dialogue', {}),
            utterance=interaction.utterance if captured.get('dialogue', {}).get('prerequisite_capture_version') == 2 else None)
    reference = captured.get('prerequisite')
    if reference is not None and reference != expected:
        raise SessionError('Pending declaration capture changed.')
    pending = interaction.prerequisite
    if ((reference or {}).get('field') == 'parameters' or (pending or {}).get('field') == 'parameters'
            or 'parameter_continuation' in (interaction.admitted or {})
            or (interaction.admitted or {}).get('continuation', {}).get('field') == 'parameters'):
        _validate_parameter_prerequisite(interaction, preceding)
        return
    if pending is not None or (interaction.admitted or {}).get('continuation') is not None:
        raise SessionError('Unknown scientific prerequisite continuation.')


def prerequisite_public(interaction, preceding):
    if 'preparation' in interaction.snapshot:
        from .preparation_state import public_question
        return public_question(interaction, preceding)
    reference = interaction.snapshot.get('prerequisite')
    if reference is None:
        return None
    origin = next(i for i in preceding if i.turn_id == reference['origin_turn_id'])
    if reference['field'] == 'resources':
        from .resource_continuation import public
        return public(interaction, preceding)
    if reference['field'] in {'fastq', 'bam', 'fragments', 'annotation'}:
        from .raw_handoff import public
        return public(interaction, preceding)
    if reference['field'] == 'roles':
        _, source = _role_source(reference, preceding)
        roles = _serialize(source.admitted['roles'])
        assigned = {(r['tool'], r['port']) for r in roles}
        required = _serialize(reference['required_roles'])
        return dict(handle='@roles', field='roles', tool=reference['tool'],
            required_roles=required, roles=roles,
            missing_roles=[r for r in required if (r['tool'], r['port']) not in assigned],
            objective=origin.utterance)
    if reference['field'] == 'parameters':
        return dict(handle='@parameters', field='parameters', tool=reference['tool'],
                    missing=list(reference['missing']), objective=_execution_objective(origin, preceding))
    return None


def execution_submission(interaction):
    """Use the admitted binding for continuation, preserving the received turn."""
    admitted = interaction.admitted or {}
    if not any(key in admitted for key in ('continuation', 'argument', 'arguments', 'roles', 'retained_parameters')):
        return interaction.submission
    submission = dict(_serialize(interaction.submission) or {}, execution_inputs=_serialize(admitted['inputs']))
    if 'registered_input' in admitted:
        if admitted['registered_input'] is None:
            submission.pop('registered_input', None)
        else:
            submission['registered_input'] = _serialize(admitted['registered_input'])
            for binding in admitted.get('native_resource_bindings', ()):
                if 'pt_reference_roles' in binding:
                    submission['registered_input']['roles'] = _serialize(binding['pt_reference_roles'])
                    submission['execution_inputs'] = _serialize(binding['execution_inputs'])
    return submission


def is_execution_command(utterance):
    # Retained only for M17.2 candidate command evidence. Generic admission
    # follows the typed interpreter decision without classifying language again.
    command = re.sub(r'^(?:please\s+|(?:can|could|would) you\s+)', '', utterance.strip(), flags=re.I)
    return bool(re.match(r'^(?:run|compute|perform|test|reannotate|annotate|inspect|build|prepare|evaluate|adapt|transfer|select)\b', command, re.I))


def _received_origin(interaction, interactions):
    """Follow exact persisted links to the original received request."""
    by_id = interactions if isinstance(interactions, Mapping) else {i.turn_id: i for i in interactions}
    visited = set()
    while True:
        if interaction.preparation is not None:
            return by_id[interaction.preparation['task_origin']]
        if interaction.turn_id in visited:
            raise IntentError('invalid_prerequisite')
        visited.add(interaction.turn_id)
        admitted = interaction.admitted or {}
        drawing = admitted.get('visualization_continuation')
        if drawing is not None:
            interaction = by_id[drawing['source_turn_id']]
            continue
        continuation = admitted.get('parameter_continuation', admitted.get('continuation'))
        if 'scope_selection' in admitted:
            interaction = by_id[admitted['scope_selection']]
            continue
        if continuation is None:
            return interaction
        interaction = by_id[continuation['origin_turn_id']]


def _execution_objective(interaction, interactions):
    if interaction.preparation is not None:
        from .preparation_state import origin_record
        return origin_record(interactions, interaction.preparation)['task']['objective']
    origin = _received_origin(interaction, interactions)
    # Result edits retain the original scientific task even when their UI
    # submission has no utterance; a later count answer keeps that same task.
    return origin.admitted['objective'] if 'result_edit' in (origin.admitted or {}) else origin.utterance


def delivery_source(state, interaction):
    """Return the execution and received request that own the delivery intent."""
    by_id = {row.turn_id: row for row in state.interactions}
    revisions = {row.revision_id: row for row in state.revisions}
    origin = _received_origin(interaction, by_id)
    while (edit := (origin.admitted or {}).get('result_edit')) is not None:
        interaction = by_id[revisions[edit['revision_id']].turn_id]
        origin = _received_origin(interaction, by_id)
    return interaction, origin


def planning_task(interaction, state, registry=None):
    """Keep the original task through prerequisites; rebind only exact groups."""
    origin = _received_origin(interaction, state.interactions)
    admitted = origin.admitted or {}
    task = {k:_serialize(admitted[k]) for k in ('input_results', 'references', 'delivery', 'retained_parameters', 'unfulfilled', 'visualization', 'comparison') if k in admitted}
    from .turn_context import ordinary_clarification
    ordinary = ordinary_clarification(origin.snapshot, state)
    if ordinary:
        task['ordinary_clarification'] = ordinary
    current = interaction.admitted or {}
    if current.get('requested_parameters'):
        task['requested_parameters'] = [
            {k:row[k] for k in ('tool','argument','native_function','member','port','source') if row.get(k)}
            if isinstance(row, Mapping) else {'tool':current['tool'], 'argument':row}
            for row in current['requested_parameters']]
    for field in ('fastq', 'fragments', 'bam'):
        receipt = current.get(field + '_context', {})
        if receipt.get('adapter') == 'native-inputs.v1':
            from .native_raw_handoff import public_inputs
            task['native_inputs'] = public_inputs(receipt)
    if current.get('annotation_source_evidence'):
        evidence = current['annotation_source_evidence']
        task['source_observation'] = dict(declarations=_serialize(evidence['declarations']),
            annotation_declarations={k:v for k,v in _serialize(current['annotation']).items()
                if k in ('species','assembly','measurement','context','grouping_provenance')},
            selected_group_column=current.get('annotation_arguments', {}).get('group_column'),
            grouping_columns=_serialize(evidence['grouping_columns']))
        if current['annotation'].get('generate_umap') is not None:
            task['annotation_umap'] = dict(generate=current['annotation']['generate_umap'],
                instruction=('Compute optional UMAP using registered native scATAC methods in this same plan, '
                    'with its necessary representation prerequisites. Do not run Leiden to obtain UMAP. '
                    'Native prerequisites can consume the registered inspect_scATAC dataset handoff of the selected accessibility input. '
                    'Native tools expose multiple output ports: explicitly select source_port=dataset for the processed AnnData '
                    'when chaining default inplace representation and UMAP operations; a bare step source is ambiguous. '
                    'Use the UMAP dataset as the annotation source when the chain retains the selected accessibility counts, ordered axes and original grouping. Bind the supplied group_column on the retained obs. '
                    'Inspection and optional UMAP do not require annotation groups, activity or activity_source inputs. '
                    'The annotation coordinator prepares missing SnapATAC2 Gene Activity once. Retain explicit native kwargs. '
                    'Include UMAP and annotation in the accepted outputs.'
                    if current['annotation']['generate_umap'] else
                    'Skip optional UMAP computation. Continue annotation and its other available figures and downloads.'))
    from .structured_parameters import parameter_projection,preparation_parameter_values
    if registry is None:
        from agent.orchestration.registry import build_default_tool_registry
        registry = build_default_tool_registry()
    group = current.get('registered_input') or {}
    if group.get('roles'):
        from .local_resources import role_sources
        task['input_roles'] = [dict(role, input=source.selector)
                               for role, source in role_sources(group['roles'], group['members'], registry)]
    settings = parameter_projection(interaction.admitted or {},state.interactions,registry,interaction=interaction)
    prepared=preparation_parameter_values(interaction,state.interactions,registry)
    if prepared:task['prepared_parameter_values']=list(prepared)
    if settings:
        task['parameter_sources'] = {k:_serialize(current[k]) for k in
            ('registered_input','roles','bam','bam_sources','bam_context','fragments','fragments_sources','fragments_context','native_failure')
            if k in current}
        task['parameter_overrides'] = list(settings)
        task['parameter_binding'] = 'Exact researcher settings. Application binds these to matching operations; do not change values or introduce extra operations solely for settings.'
    if origin.turn_id == interaction.turn_id or not task:
        return task
    from .turn_context import result_groups
    old = {g['handle']: g for g in result_groups(origin.snapshot, state)}
    current = result_groups(interaction.snapshot, state)
    def identity(group):
        return tuple(group['canonical'][key] for key in ('revision_id', 'output_name', 'accepted_step_sha256'))
    def rebind(handle):
        if handle not in old:
            raise IntentError('unavailable_context')
        matches = [g['handle'] for g in current if identity(g) == identity(old[handle])]
        if len(matches) != 1:
            raise IntentError('unavailable_context')
        return matches[0]
    if 'references' in task:
        task['references'] = [rebind(h) for h in task['references']]
    if 'input_results' in task:
        task['input_results'] = [rebind(h) for h in task['input_results']]
    if 'visualization' in task:
        for operand, key, _ in visualization_operands(task['visualization']):
            if operand[key].startswith('g'):
                operand[key] = rebind(operand[key])
    if 'comparison' in task:
        for side in ('left', 'right'):
            if task['comparison'][side] != 'new':
                task['comparison'][side] = rebind(task['comparison'][side])
    if 'retained_parameters' in task:
        changed = {(d['tool'], d['argument'], d.get('native_function')) for record,record_owner in parameter_record_owners(interaction.admitted, state.interactions,interaction=interaction)
                   if record_owner is not None and record_owner.turn_id!=origin.turn_id for d in record.get('arguments', ())}
        task['retained_parameters'] = [dict(row, candidates=[rebind(h) for h in row['candidates']])
            if 'candidates' in row else dict(row, result=rebind(row['result']))
            for row in task['retained_parameters'] if (row['tool'], row['argument'], row.get('native_function')) not in changed]
    return task


def admit(sessions, interaction, decision, inputs):
    intent = _research_intent(interaction, decision)
    roles = _source_field_roles(sessions._application.registry, decision.roles, decision.arguments)
    if decision.context == 'current' and intent.get('retained_parameters'):
        roles = _retained_field_roles(sessions, interaction, intent['retained_parameters'], roles)
    if roles:
        from .local_resources import available_input_view
        interaction = available_input_view(interaction)
        inputs = (interaction.submission or {}).get('execution_inputs', inputs)
    if decision.target not in sessions._application.registry.names():
        raise IntentError('unsupported_intent')
    values = {} if inputs is None else _serialize(freeze_json_mapping(inputs, 'execution_inputs'))
    admitted = dict(kind='execute', operation='plan', tool=decision.target, revision_id=interaction.base_revision_id,
                request_id='turn-' + digest(dict(session=sessions._interaction_session_id, turn=interaction.turn_id)),
                inputs=values)
    admitted.update(intent)
    if decision.implementation_evidence is not None:
        admitted['implementation_evidence'] = decision.implementation_evidence
        _requested_implementation(sessions._application.registry, admitted, interaction.utterance)
    if decision.embedding_evidence is not None:
        if decision.embedding_evidence not in interaction.utterance:
            raise IntentError('ungrounded_operand')
        admitted['embedding_evidence'] = decision.embedding_evidence
    if decision.missing_parameters:
        admitted['requested_parameters'] = _serialize(decision.missing_parameters)
    grouped = (interaction.submission is not None
        and interaction.submission.get('registered_input', {}).get('composition') == 'scientific-role-selection.v1')
    if grouped:
        from .local_resources import LocalResourceAdmission, ResourceAdmissionError
        owner = LocalResourceAdmission(sessions._application._workspace, registry=sessions._application.registry)
        original = owner._submission_binding(interaction.submission)
        if not roles and not original.attachment_candidates:
            raise IntentError('ambiguous_subject')
        if _serialize(original.execution_inputs) != values:
            raise ResourceAdmissionError('LOCAL_RESOURCE_BINDING_INVALID')
        roles = [asdict(item) for item in roles]
        completed = owner.bind_group(original, roles)
        values = _serialize(completed.execution_inputs)
        admitted.update(inputs=values, roles=roles, registered_input=completed.execution_attribution())
    elif roles:
        raise IntentError('unsupported_intent')
    values = _with_retained(sessions._application.registry, values, admitted.get('retained_parameters', ()))
    admitted['inputs'] = values
    if decision.context != 'none':
        admitted['context'] = decision.context
    if decision.arguments or admitted.get('retained_parameters'):
        values = _bind_arguments(sessions._application.registry, interaction.utterance, values, decision.arguments,
            field_choices=_argument_fields(sessions._application.registry, replace(interaction, admitted=admitted),
                                          declarations=decision.arguments))
        admitted.update(inputs=values)
        if decision.arguments:
            admitted['arguments'] = [asdict(d) for d in decision.arguments]
        if interaction.submission is None:
            from agent.orchestration.native_parameters import declaration_input
            names = {declaration_input(sessions._application.registry, d, _parameter_input(sessions._application.registry, d.tool, d.argument)[0])
                     for d in decision.arguments}
            names.update(_parameter_input(sessions._application.registry, row['tool'], row['argument'])[0]
                         for row in admitted.get('retained_parameters', ()) if 'observation' not in row and 'collection' not in row)
            if decision.arguments or admitted.get('retained_parameters'):
                admitted['arguments_added_inputs'] = sorted(names - set(inputs or {}))
            admitted['arguments_received_inputs_sha256'] = digest({} if inputs is None else _serialize(inputs))
        elif 'registered_input' in interaction.submission:
            from .local_resources import LocalResourceAdmission, ResourceAdmissionError
            owner = LocalResourceAdmission(sessions._application._workspace, registry=sessions._application.registry)
            original = owner._submission_binding(interaction.submission)
            owner.validate_binding(original)
            if not grouped and original.tool_name == 'inspect_scATAC' and original.composition in (None, 'h5ad-science.v1'):
                completed = owner.compose_h5ad(original.resource_id,
                    {k: v for k, v in values.items() if k != 'input_path'},
                    resource_choice=original.resource_choice)
                admitted.update(inputs=_serialize(completed.execution_inputs), registered_input=completed.attribution())
            elif not grouped:
                # Other registered-input categories keep their exact resource
                # attribution; scientific scalar declarations change no identity.
                admitted['registered_input'] = _serialize(interaction.submission['registered_input'])
    return admitted


def automatic_coordinate_figures(admitted):
    """Keep the legacy automatic plot for generic visualization requests."""
    return 'visualization' in admitted.get('delivery', ()) and admitted.get('visualization') is None


def execute(sessions, interaction, admitted, model, *, prepared_plan=None):
    from agent.orchestration.planner import PlannerError
    from agent.orchestration.planning_diagnostics import PlanningDiagnosticStage
    from agent.orchestration.error_policy import safe_message_for
    from agent.orchestration.planning_model import PlanningModelError
    from agent.schemas import ErrorCategory
    from .turns import _AdmittedPlanner, _update, TurnOutcome
    from .service import ResearchAgentApplication
    from .scientific_dialogue import _json
    from .local_resources import LocalResourceAdmission, ResourceAdmissionError
    app = sessions._application
    sid = sessions._interaction_session_id
    selected = 'selected_candidate' in admitted
    state = sessions.load(sid)
    interaction = next(i for i in state.interactions if i.turn_id == interaction.turn_id)
    intent = _execution_objective(replace(interaction, admitted=admitted), state.interactions)
    context = None
    interaction = replace(interaction, admitted=admitted, submission=execution_submission(
        replace(interaction, admitted=admitted)))
    if 'result_edit' in admitted or 'cluster_confirmation' in admitted:
        intent = admitted['objective']
    elif selected:
        from .guidance_selection import execution_context, planning_intent
        context = execution_context(sessions, interaction, admitted)
        intent = planning_intent(sessions, interaction, admitted, context)
        context = replace(context, task=planning_task(interaction, sessions.load(sid), app.registry))
    else:
        context, context_locators = sessions.execution_context_for_interaction(sid, interaction.turn_id,
            admitted=admitted)
    inputs = (interaction.submission['execution_inputs'] if interaction.submission and any(
        'pt_reference_roles' in r for r in admitted.get('native_resource_bindings', ())) else admitted['inputs'])
    request = AgentRequest(admitted['request_id'], intent, inputs)
    registered = interaction.submission is not None and 'registered_input' in interaction.submission
    resources = LocalResourceAdmission(app._workspace, registry=app.registry) if registered else None
    resource_failure = None
    group_submission = None
    def select_outputs(plan):
        if 'cluster_confirmation' in admitted:
            from agent.tools.analysis import ccre_evolution as evo
            names = {evo.MERGE: 'refined cCRE landscape', evo.MACRO: 'Candidate macro-cCRE pairs'}
            return tuple(OutputSelection(names[step.tool_name], step.step_id, 'manifest_path')
                         for step in plan.steps), ()
        if 'cluster_followup' in admitted:
            step = next(step for step in plan.steps if step.tool_name == 'analyze_ccre_evolution')
            return (OutputSelection('Cross-species regulatory landscape artifact', step.step_id, 'manifest_path'),), ()
        if 'native_failure' in admitted:
            origin = next(i for i in sessions.load(sid).interactions
                          if i.turn_id == admitted['continuation']['origin_turn_id'])
            attempted = sessions.load(sid).turn(origin.turn_id)
            return attempted.selections, attempted.retained_outputs
        if 'result_edit' in admitted:
            from .session_state import OutputLocator
            return (tuple(OutputSelection(**row) for row in admitted['outputs']),
                    tuple(OutputLocator(**row) for row in admitted['retained_outputs']))
        if len(plan.steps) == 1 and not any(admitted.get(key) for key in ('visualization', 'comparison')):
            step, = plan.steps
            spec = app.registry.get(step.tool_name)
            delivery = spec.scientific_delivery
            if delivery is not None and delivery.complete_output is not None:
                field, label = delivery.complete_output
                if field not in spec.result_contract.required_fields:
                    raise ValueError('Complete delivery refers to an undeclared scientific result.')
                return (OutputSelection(label, step.step_id, field),), ()
        offered = [dict(step_id=s.step_id, tool=s.tool_name,
                        outputs=list(app.registry.get(s.tool_name).result_contract.required_fields),
                        scientific_outputs=[dict(port=p.name, semantic_type=p.semantic_type,
                            fields=[m.field_name for m in p.members])
                            for p in (app.registry.get(s.tool_name).semantic_planning.producer_ports
                                      if app.registry.get(s.tool_name).semantic_planning else ())]) for s in plan.steps]
        schema = _object(dict(outputs={'type':'array','minItems':1,'maxItems':32,
            'items':_object(dict(name={'type':'string'}, step_id={'type':'string'}, output_key={'type':'string'}))}))
        origin = _received_origin(interaction, sessions.load(sid).interactions)
        drawing = (origin.admitted or {}).get('visualization')
        comparison = (origin.admitted or {}).get('comparison')
        purposes = []
        if drawing is not None:
            purposes.extend(dict.fromkeys('visualization_' + role
                for operand, key, role in visualization_operands(drawing) if operand[key] == 'new'))
        if comparison is not None and 'new' in (comparison['left'], comparison['right']):
            purposes.append('comparison_result')
        annotation_umap = (admitted.get('annotation') or {}).get('generate_umap') is True
        if annotation_umap:
            purposes.extend(p for p in ('visualization_coordinates', 'visualization_labels') if p not in purposes)
        coordinate_plot = bool(drawing and drawing.get('kind') == 'coordinate_plot')
        if 'visualization_coordinates' in purposes:
            from agent.tools.analysis.cell_result import planned_coordinates
            coordinate_steps = {step.step_id for step in plan.steps if planned_coordinates(
                step.tool_name, step.arguments, include_tsne=coordinate_plot)}
            if not coordinate_steps:
                from agent.orchestration.error_policy import safe_message_for
                raise PlannerError('PLANNED_FIGURE_UNAVAILABLE', safe_message_for('PLANNED_FIGURE_UNAVAILABLE'),
                    category=ErrorCategory.INTERNAL_AGENT_ERROR, diagnostic_stage=PlanningDiagnosticStage.OUTPUT_SELECTION,
                    diagnostic_reason_code='invalid_model_response')
        if purposes:
            item = schema['properties']['outputs']['items']
            item['properties']['use'] = {'type':'array', 'maxItems':len(purposes),
                                         'items':{'type':'string', 'enum':purposes}}
            item['required'].append('use')
        retention = {}
        retained_offer = []
        if not selected and context is not None:
            for item in context.items:
                for locator in context_locators[item.handle]:
                    handle = 'retain.' + str(len(retention))
                    retention[handle] = locator
                    retained_offer.append(dict(handle=handle, context_handle=item.handle,
                        semantic_type=item.binding.semantic_type, producer_tool=item.binding.tool_name,
                        source_port=item.binding.source_port))
            if retained_offer:
                schema = _object(dict(**schema['properties'], retain={'type':'array','maxItems':32,
                    'items':{'type':'string','enum':list(retention)}}))
        selection_prompt = dict(output_selection_schema_version=2 if retained_offer else 1,
            question=intent, current_utterance=('' if (interaction.submission or {}).get('clarification_choice')
                                               else interaction.utterance), steps=offered,
            instructions=(
                'Select a relevant subset of 1 to 32 outputs of this actual plan to retain in the new revision. '
                'Choose results that satisfy the user request; do not automatically enumerate every field from every step. '
                'The current_utterance may add output-retention preferences while answering an earlier input prerequisite. Honor those preferences among the actual offered outputs; it never authorizes additional scientific steps. '
                'A deterministic clarification-button label is not a new output-retention request and is omitted from current_utterance; preserve the original question and its requested scientific products. '
                'Preserve multiple legitimate outputs when the user explicitly requests them. '
                'For consecutive matrix operations on the same data, select the final matrix unless the user requests an intermediate matrix as a separate result. '
                'The scientific_outputs metadata names reusable artifacts produced by this exact plan. Prefer retaining the relevant scientific artifact member (path or manifest) to scalar summaries alone; summaries remain readable through that artifact. Retain distinct requested artifacts separately, including DNA sequences when the requested result includes them. '
                'For each selection, copy step_id exactly from an offered step and output_key exactly from that same step\'s outputs. '
                'Never invent or repair step identities, output keys, scientific products or output relationships. '
                'Each name is a nonblank string label and must be unique across all selections for the new revision, '
                'including when different steps expose the same output_key. Names need not equal output keys; '
                'write concise, natural scientific result titles in the language of the researcher’s request. '
                'Name the analysis, measurement, or biological result and retain distinctions such as population, '
                'grouping, initialization, or coloring when they help identify it. Leave internal manifests, matrices, '
                'file formats, and delivery mechanisms out of the title unless the researcher requested that form. '
                'Do not infer or append scientific steps.'))
        if purposes:
            selection_prompt['visualization'] = _serialize(drawing)
            selection_prompt['comparison'] = _serialize(comparison)
            selection_prompt['requested_output_uses'] = purposes
            selection_prompt['instructions'] += (
                ' Each output use is a list of explicitly requested purposes. Assign every offered purpose '
                'to one selected output. A coordinate plot can select multiple requested layouts in order, '
                'one per branch, each with visualization_coordinates and the same requested colorings. '
                'visualization_coordinates identifies the requested newly computed coordinate result; visualization_labels '
                'identifies the new result supplying the exact categorical field; comparison_result identifies '
                'the explicitly requested new side of the comparison. Other outputs use=[]. '
                'These are result selections, never new scientific steps or inferred workflow completion. '
                'Never select by last-step or alias order.')
            if annotation_umap:
                selection_prompt['instructions'] += (
                    ' Generate UMAP is additive to the annotation objective. Retain both the annotated original '
                    'H5AD as visualization_labels and the native UMAP H5AD as visualization_coordinates, '
                    'so each accepted scientific result remains available for exact continuation and parameter edits. '
                    'Do not substitute scalar summaries for these two scientific artifacts.')
        if retained_offer:
            selection_prompt['retained_outputs'] = retained_offer
            selection_prompt['instructions'] += (
                ' Select retain handles explicitly for applicable captured upstream results needed in the continued analysis. '
                'Do not retain everything, stale descendants or unrelated results. Return [] when no historical result should be kept. '
                'Multiple handles for one context artifact are distinct named selections; do not choose an alias by first match. '
                'Retention does not grant scientific authority to a new result. New and retained selections total at most 32.')
        try:
            raw_choice = model.complete(prompt=json.dumps(selection_prompt), response_schema=schema)
        except PlanningModelError as exc:
            retry_hint = ({} if exc.retry_after_seconds is None
                          else {'retry_after_seconds': exc.retry_after_seconds})
            raise PlannerError(exc.classified_code, safe_message_for(exc.classified_code),
                category=ErrorCategory.ENVIRONMENT_ERROR,
                diagnostic_stage=PlanningDiagnosticStage.OUTPUT_SELECTION,
                diagnostic_reason_code='provider_call_failed', diagnostic_fields=retry_hint) from exc
        try:
            choice = _json(raw_choice)
            _shape(choice, ('outputs', 'retain') if retained_offer else ('outputs',))
            if type(choice['outputs']) is not list or not 1 <= len(choice['outputs']) <= 32:
                raise IntentError('planning_failed')
            selections = []
            for item in choice['outputs']:
                _shape(item, ('name','step_id','output_key') + (('use',) if purposes else ()))
                options = [o for o in offered if o['step_id'] == item['step_id']]
                if len(options) != 1 or item['output_key'] not in options[0]['outputs']:
                    raise IntentError('planning_failed')
                selections.append(OutputSelection(**item))
            if len({o.name for o in selections}) != len(selections): raise IntentError('planning_failed')
            if any(use not in purposes for s in selections for use in selection_uses(s)):
                raise IntentError('planning_failed')
            for purpose in purposes:
                members = [s.step_id for s in selections if purpose in selection_uses(s)]
                multiple = coordinate_plot and purpose == 'visualization_coordinates'
                if not members or len(members) != (len(set(members)) if multiple else 1):
                    raise IntentError('planning_failed')
            if any('visualization_coordinates' in selection_uses(s) and s.step_id not in coordinate_steps
                   for s in selections):
                raise IntentError('planning_failed')
            if annotation_umap and any(
                    ('visualization_coordinates' in selection_uses(s) and s.output_key != 'matrix_path')
                    or ('visualization_labels' in selection_uses(s) and
                        (s.output_key != 'annotated_h5ad_path' or not any(
                            p.step_id == s.step_id and p.tool_name == 'annotate_scATAC_cell_types' for p in plan.steps)))
                    for s in selections):
                raise IntentError('planning_failed')
            retained = ()
            if retained_offer:
                handles = choice['retain']
                if (type(handles) is not list
                        or any(type(h) is not str or h not in retention for h in handles)
                        or len(set(handles)) != len(handles)
                        or len(handles) + len(selections) > 32):
                    raise IntentError('planning_failed')
                retained = tuple(retention[h] for h in handles)
                if ({o.name for o in selections}.intersection(o.name for o in retained)
                        or len({o.name for o in retained}) != len(retained)):
                    raise IntentError('planning_failed')
        except ValueError as exc:
            raise PlannerError('PLANNER_OUTPUT_INVALID', 'The model returned an invalid output selection.',
                category=ErrorCategory.INTERNAL_AGENT_ERROR,
                diagnostic_stage=PlanningDiagnosticStage.OUTPUT_SELECTION,
                diagnostic_reason_code='invalid_model_response') from exc
        return tuple(selections), retained

    def accept(effective, plan, *, reserve=True):
        """Validate the prepared plan; reservation also selects scientific outputs."""
        nonlocal resource_failure, group_submission
        if type(reserve) is not bool:
            raise TypeError("Plan reservation policy must be boolean.")
        if prepared_plan is None:
            try:
                _check_parameter_plan(app.registry, plan, admitted, sessions.load(sid).interactions, interaction=interaction)
            except IntentError as exc:
                if exc.reason == 'ambiguous_parameter':
                    from agent.orchestration.planner import PlannerError
                    from agent.schemas import ErrorCategory
                    raise PlannerError('AMBIGUOUS_PARAMETER_SCOPE',
                        'Please identify one unambiguous operation for the scoped scientific parameters.',
                        category=ErrorCategory.USER_INPUT_ERROR) from exc
                raise
        if reserve:
            selections, retained = select_outputs(plan)
        if selected:
            execution_context(sessions, interaction, admitted)
        elif context is not None:
            checked_context, checked_locators = sessions.execution_context_for_interaction(sid, interaction.turn_id,
                admitted=admitted)
            if checked_context != context or checked_locators != context_locators:
                raise IntentError('unavailable_context')
        if registered or interaction.preparation is not None:
            # The last provider call has completed. Check application byte identity
            # before execution; scientific compatibility still belongs to the tools.
            try:
                from .scientific_preparation import validate_direct_source
                checked_sources = validate_direct_source(sessions.load(sid).interactions, interaction.preparation)
                from .scientific_context import verify_registered_selection
                verify_registered_selection(resources or LocalResourceAdmission(app._workspace),
                                            sid, admitted.get('scientific_selection', {}), checked_sources)
                if registered:
                    binding = resources.validate_plan(interaction.submission, plan, verify_source=not grouped)
                    if binding is not None:
                        group_submission = dict(registered_input=binding.attribution(),
                                                execution_inputs=binding.execution_inputs)
                if registered and any(effective.inputs.get(key) != value
                       for key, value in interaction.submission['execution_inputs'].items()):
                    raise ResourceAdmissionError('LOCAL_RESOURCE_BINDING_INVALID')
            except ResourceAdmissionError as exc:
                from agent.orchestration.planner import PlannerError
                from agent.schemas import ErrorCategory
                resource_failure = exc.error
                raise PlannerError(exc.code, exc.message, category=ErrorCategory.RESOURCE_ERROR) from exc
        if not reserve:
            return
        def link(state):
            captured = next(i for i in state.interactions if i.turn_id == interaction.turn_id)
            if captured.preparation is not None:
                from .preparation_state import head, observation
                from .scientific_context import combine_focus
                expected_focus = captured.snapshot.get('scientific_focus', state.scientific_focus)
                expected_focus = combine_focus(expected_focus, admitted.get('scientific_explicit_focus', {}))
                if (state.active_revision_id != captured.base_revision_id
                        or state.generation != captured.base_generation
                        or expected_focus != _serialize(state.scientific_focus)
                        or head(state.interactions, captured.preparation['task_id']) != captured
                        or captured.status != 'admitted'
                        or (observation(captured) or {}).get('status') != 'READY'):
                    raise SessionConflictError('Scientific preparation changed before reservation.')
            if any(key in admitted for key in ('continuation', 'result_edit', 'cluster_confirmation')) and (
                    state.active_revision_id != interaction.base_revision_id
                    or state.generation != interaction.base_generation
                    or state.interactions[-1].turn_id != interaction.turn_id):
                raise SessionConflictError('Pending request changed before submission.')
            if selected and (state.active_revision_id != interaction.base_revision_id
                             or state.generation != interaction.base_generation):
                raise SessionConflictError('Selected candidate state changed before submission.')
            if context is not None and context.items and not selected and (
                    state.active_revision_id != interaction.base_revision_id
                    or state.generation != interaction.base_generation):
                raise SessionConflictError('Captured planning state changed before submission.')
            if any(t.turn_id == interaction.turn_id for t in state.turns):
                raise SessionConflictError('Turn already submitted.')
            turn = SessionTurn(interaction.turn_id, interaction.base_revision_id, interaction.base_generation,
                request.request_id, digest(effective.to_dict()), request.request_id + ':run', 'linked', tuple(selections),
                retained_outputs=retained)
            return replace(state, turns=state.turns+(turn,), interactions=tuple(
                replace(i, status='submitted') if i.turn_id == interaction.turn_id else i
                for i in state.interactions))
        sessions._store._update(sid, link)
        from agent.orchestration.executor import retain_plan_outputs
        return retain_plan_outputs(plan, selections)

    delegate = app.runtime.planner
    if prepared_plan is not None:
        class PreparedPlanner:
            def plan(self, request, registry):
                return prepared_plan
        delegate = PreparedPlanner()
    elif 'native_plan' in admitted:
        from agent.schemas.run_state import _decode_plan
        class PreparedPlanner:
            def plan(self, request, registry):
                return _decode_plan(admitted['native_plan'])
        delegate = PreparedPlanner()
    from agent.orchestration.active_context import planning_context, input_preparation
    from agent.orchestration.executor import execution_input_guard
    grouped = (registered and interaction.submission['registered_input'].get('composition')
        == 'scientific-role-selection.v1')
    guard = (lambda step, arguments: resources.validate_group_consumer(
        group_submission, step, arguments)) if grouped else None
    from .shared_resources import scientific_resource_scope
    reference_owner = getattr(sessions, '_reference_resources', None)
    from .annotation_preparation import preparer
    delivery = delivery_source(state, interaction)[1].admitted or {}
    from agent.orchestration.prior_outputs import session_runs
    with (session_runs(t.run_id for t in state.turns if t.run_id),
          scientific_resource_scope(None if reference_owner is None else reference_owner.library),
          execution_input_guard(guard), input_preparation(preparer(sessions, interaction, admitted)),
          planning_context(context) if context is not None else nullcontext()):
        execution_app = ResearchAgentApplication(app.workspace_root,
            planner=_AdmittedPlanner(delegate, accept), registry=app.registry, executor=app.runtime.executor,
            automatic_coordinates=automatic_coordinate_figures(delivery))
        result = execution_app.run(request)
    state = sessions.load(sid)
    if any(t.turn_id == interaction.turn_id for t in state.turns):
        try:
            sessions._record_result(sid, interaction.turn_id, result)
        except ResourceAdmissionError as exc:
            return TurnOutcome('execute', 'failed', text=exc.message, error=exc.error)
        state = sessions.recover(sid, interaction.turn_id)
        if state.turn(interaction.turn_id).status == 'failed':
            run = app.run_store.load(state.turn(interaction.turn_id).run_id)
            step = _native_count_step(run)
            if step is not None:
                # Intent and the failed scientific turn are immutable. The
                # Interaction owns the newly discovered missing prerequisite.
                failure, _ = _native_count_record(run, step)
                _, pending = request_parameters(sessions, interaction, admitted, [dict(tool='run_episcanpy',
                    native_function=failure['function_name'], argument='kwargs', member='num_clusters')])
                pending['native_failure'] = failure
                from .turn_decisions import Clarify
                from . import preparation_state as preparations
                from agent.orchestration.semantic_compiler import ScientificRequirement
                current=next(i for i in state.interactions if i.turn_id==interaction.turn_id)
                record=current.preparation
                if record is None:
                    # Result edits have their own execution entry; the question
                    # explicitly belongs to the already failed native Run.
                    record=preparations.start(state.session_id,current,run.request.prompt,
                        sources=dict(failed_run_id=run.run_id),context=dict(native_failure=failure))
                requirement=ScientificRequirement(record['candidate_id'],failure['step_id'],'run_episcanpy',
                    failure['function_name'],'kwargs','kwargs','scalar',member='num_clusters',
                    dependencies=('failed_run:'+failure['run_id'],)).to_dict()
                requirement['applicability']=dict(native_failure=failure)
                result=preparations.question(record,current,[requirement],diagnostics=(dict(
                    code='NATIVE_CLUSTER_COUNT_REQUIRED',run_id=run.run_id),))
                pending['preparation_question']=result
                _update(sessions, interaction.turn_id, status='clarification', prerequisite=pending,preparation=record)
                return TurnOutcome('clarify', 'clarification',
                    Clarify('missing_parameter_value', tuple(pending['missing']), True), error=step.error)
        return completion_outcome(state, interaction.turn_id, error=result.error)
    error = resource_failure or result.error or next(iter(result.run_result.errors), None)
    _update(sessions, interaction.turn_id, status='failed')
    return TurnOutcome('execute', 'failed', error=error,
        text=error.message if error is not None else
        'The scientific execution request could not form a valid plan from the supplied inputs.')


def completion_outcome(state, turn_id, *, error=None):
    """Render the persisted completion, including explicit post-crash recovery."""
    from .turns import TurnOutcome
    turn = state.turn(turn_id)
    status = turn.status
    interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
    origin = None if interaction is None else delivery_source(state, interaction)[1]
    delivery = () if origin is None else (origin.admitted or {}).get('delivery', ())
    limitation = ((' Requested post-run ' + ', '.join(delivery)
        + ' is recorded but is not fulfilled by this execution response.') if delivery else '')
    unfulfilled = () if origin is None else (origin.admitted or {}).get('unfulfilled', ())
    if unfulfilled:
        limitation += ' Requirements not fulfilled by this execution: ' + '; '.join(unfulfilled) + '.'
    return TurnOutcome('execute', status,
        text=('Accepted scientific results are available.' if status in {'activated', 'stale'}
              else 'Scientific execution status: ' + status + '.') + limitation, error=error)
