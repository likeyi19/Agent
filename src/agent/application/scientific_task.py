"""The current scientific task in a Session. Submitted and successful operations are immutable."""

from dataclasses import asdict, replace

from agent.orchestration.semantic_compiler import (
    SemanticPlanCandidate,
    operation_row,
    SemanticPlanCompileError,
)
from agent.schemas.orchestration import _serialize
from .session_state import SessionConflictError, digest


def new_task(state, interaction):
    return dict(
        task_id=digest(dict(session=state.session_id, origin=interaction.turn_id)),
        version=0,
        objective=interaction.utterance,
        operations=[],
        products=[],
    )


def public_source(source):
    """Only public operand identities and declared settings cross the provider boundary."""
    from .dialogue_evidence import _unsafe_fact_value
    row = {k: _serialize(source[k]) for k in (
        'kind', 'target_port', 'handle', 'input_name', 'step_id', 'source_port',
        'output_key', 'member', 'choice', 'property', 'argument', 'requested_count') if k in source}
    if 'binding' in source:
        binding = source['binding']
        if binding.get('object_id'):
            row['handle'] = binding['object_id']
        row.update(producer=binding['step_id'], source_port=binding['source_port'])
    elif 'value' in source and 'input_name' not in row:
        if source['kind'] == 'BoundArgument' and not source.get('parameter'):
            return None
        if _unsafe_fact_value(source['value']):
            return None
        row['value'] = _serialize(source['value'])
    return row


def selected_function(op):
    setting = op.get('settings', {}).get('function_name')
    if setting:
        return setting['value']
    return next((s.get('choice', s.get('value')) for s in op['sources']
                 if s['target_port'] == 'function_name'), None)


def public_task(task, *, detailed=False, run_id=None):
    from .dialogue_evidence import _unsafe_fact_value

    result = {k: _serialize(task[k]) for k in ('task_id', 'objective', 'products')}
    states = {op['status'] for op in task['operations']}
    result['status'] = ('running' if 'submitted' in states else
                        'waiting' if 'pending' in states else
                        'failed' if 'failed' in states else
                        'cancelled' if 'cancelled' in states or not states else 'succeeded')
    result['operations'] = []
    if run_id:
        # Keep the current submission, unresolved work and actual dependencies.
        ops = {o['step_id']:o for o in task['operations']}
        visible = {k for k,o in ops.items() if o.get('run_id') == run_id or o['status'] != 'succeeded'}
        queue = list(visible)
        while queue:
            parents = (dependencies(ops[queue.pop()]) & ops.keys()) - visible
            queue.extend(parents)
            visible.update(parents)
        result['products'] = [p for p in result['products'] if p['step_id'] in visible]
    for op in task['operations']:
        if run_id and op['step_id'] not in visible:
            continue
        row = {
            k: _serialize(op[k]) for k in ('step_id', 'tool_name', 'status', 'results', 'failure', 'waiting_for', 'missing') if k in op
        }
        row['dependencies'] = sorted(dependencies(op))
        if op['status'] == 'pending':
            row['state'] = ('waiting_for_information' if op.get('missing') else
                            'waiting_for_dependencies' if op.get('waiting_for') else 'executable')
        function = selected_function(op)
        if function is not None:
            row['function_name'] = function
        if detailed or op.get('origin'):
            row.update(
                sources=[ref for s in op['sources'] if (ref := public_source(s)) is not None],
                control_dependencies=list(op['control_dependencies']),
            )
            row['settings'] = {
                k: _serialize(v['value'])
                for k, v in op.get('settings', {}).items()
                if not _unsafe_fact_value(v['value'])
            }
            row['defaults'] = {k: _serialize(v['value']) for k,v in op.get('defaults', {}).items()
                               if not _unsafe_fact_value(v['value'])}
            row['choices'] = {k: v['handle'] for k, v in op.get('resources', {}).items()}
        result['operations'].append(row)
    return result


def dependencies(op):
    return set(op['control_dependencies']) | {s['step_id'] for s in op['sources'] if 'step_id' in s}


def pending(task):
    return {op['step_id']: op for op in task['operations'] if op['status'] == 'pending'}


def invalidate_references(op, changed):
    """Release the affected reference when its source coordinates are edited."""
    if not changed.intersection(('species', 'assembly')):
        return
    for name, answer in list(op.get('resources', {}).items()):
        if 'coordinates' in answer:
            del op['resources'][name]
            op.get('settings', {}).pop(name, None)


def set_value(op, name, value, turn_id, *, member=None, port=None, origin='structured'):
    """Replace exactly one argument, or one member of the native keyword map."""
    op.get('defaults', {}).pop(name, None)
    settings = op.setdefault('settings', {})
    if settings.get(name, {}).get('value') != value:
        invalidate_references(op, {name})
    keys = {}
    if member or name == 'kwargs':
        earlier = next((s['value'] for s in op['sources'] if s['target_port'] == name and 'value' in s), {})
        supplied = {member: value} if member else value
        previous = settings.get(name, {})
        keys['explicit_keys'] = sorted(set(previous.get('explicit_keys', previous.get('value', {}))) | set(supplied))
        value = {**earlier, **settings.get(name, {}).get('value', {}), **supplied}
    settings[name] = dict(value=_serialize(value), turn_id=turn_id, origin=origin, **keys)
    op['sources'] = [s for s in op['sources'] if s['target_port'] != (port or name) or (
        s['kind'] == 'SemanticReview' and s.get('member') and s['member'] not in value)]


def set_source(op, port, sources):
    op['sources'] = [s for s in op['sources'] if s['target_port'] != port] + sources
    op.get('settings', {}).pop(port, None)
    op.get('resources', {}).pop(port, None)


def _request_members(operations, registry):
    for op in operations:
        for source in op['sources']:
            name = source.get('input_name')
            if not name:
                continue
            port = registry.get(op['tool_name']).input_ports.get(source['target_port'])
            if port is None:
                continue
            if port.minimum_items:
                yield port.members[0].field_name, name
            else:
                for offer in port.request_sources:
                    if offer.selector == name:
                        yield from ((m.input_name, None) for m in offer.members)


def revised_task(sessions, state, interaction, task, proposal):
    """A change to accepted work creates a fresh task. Keep the original immutable."""
    from .structured_parameters import revised_operations
    from agent.orchestration.semantic_compiler import SemanticValue
    ops = {o['step_id']:o for o in task['operations']}
    completed = [change for change in proposal['changes'] if ops[change['step_id']]['status'] == 'succeeded']
    if not completed:
        return task, {}
    registry = sessions._application.registry
    revised = new_task(state, interaction)
    run_id = ops[completed[0]['step_id']]['run_id']
    revision = next(r for r in state.results if r.run_id == run_id)
    run = sessions._validate_revision(revision)[run_id]
    rows, changed = [], []
    for change in completed:
        key = change['step_id']
        spec = registry.get(ops[key]['tool_name'])
        remaining = []
        for source in change['sources']:
            port = spec.input_ports[source.target_port]
            field = port.members[0].field_name
            if (len(port.members) != 1 or not spec.accepts_value(field) or field == 'function_name'
                    or not isinstance(source, SemanticValue)
                    or field == 'kwargs'):
                remaining.append(source)
                continue
            rows.append(dict(step_id=key, tool=spec.name, argument=field, value=source.value))
        change['sources'] = remaining
        if change['clear'] or remaining or change['control_dependencies'] is not None:
            changed.append(key)
    details = revised_operations(sessions, interaction, revised, state, revision, run, rows, {},
                                 changed_steps=changed)
    for operation in revised['operations']:
        for parameter in operation.get('settings', {}).values():
            parameter['origin'] = 'model'
    revised['objective'] = task['objective']
    revised['context'] = dict(task['context'])
    return revised, details


def apply_proposal(task, proposal, registry, *, turn_id=None):
    """A plan creates operations. An edit names only its changes and any new operations."""
    if isinstance(proposal, SemanticPlanCandidate):
        task['operations'] = [dict(operation_row(step), status='pending') for step in proposal.steps]
        task['products'] = [asdict(p) for p in proposal.products]
        return
    ops = {op['step_id']: op for op in task['operations']}
    context = task.get('context', {})
    old_inputs = set(_request_members(ops.values(), registry)) if context.get('inputs') else set()
    removed = set(proposal['remove'])
    editable = {k for k, op in ops.items() if op['status'] in ('pending', 'failed', 'cancelled')}
    if not removed <= editable:
        raise SessionConflictError('Only unfinished operations can be withdrawn.')
    for key in removed:
        del ops[key]
    for step in proposal['steps']:
        if step.step_id in ops or step.step_id in removed:
            raise SessionConflictError('New calculations need new operation IDs.')
        ops[step.step_id] = dict(operation_row(step), status='pending')
    for edit in proposal['changes']:
        key = edit['step_id']
        if key not in ops or key not in editable:
            raise SessionConflictError('Submitted calculations cannot be edited.')
        op = ops[key]
        if op['status'] != 'pending':
            for prop in ('run_id', 'failure', 'results', 'waiting_for'):
                op.pop(prop, None)
            op['status'] = 'pending'
        tool = registry.get(op['tool_name'])
        changed = dict.fromkeys([*edit['clear'], *(s.target_port for s in edit['sources'])])
        for port in changed:
            if port not in tool.input_ports:
                raise ValueError('Unknown operation argument.')
            fields = [m.field_name for m in tool.input_ports[port].members]
            if 'function_name' in fields:
                raise SessionConflictError('A different function needs a new operation.')
            rows = [dict(kind=type(s).__name__, **asdict(s)) for s in edit['sources'] if s.target_port == port]
            if any(row['kind'] == 'KeywordEdit' for row in rows):
                if len(rows) != 1 or port in edit['clear']:
                    raise ValueError('Choose either a keyword change or a replacement.')
                set_value(op, 'kwargs', rows[0]['value'], turn_id, port=port, origin='model')
                continue
            for row in rows:
                if row.get('binding') is None:
                    row.pop('binding', None)
            op['sources'] = [s for s in op['sources'] if not (
                s['kind'] == 'BoundArgument' and s['target_port'] in fields)]
            set_source(op, port, rows)
            for name in fields:
                op.get('settings', {}).pop(name, None)
                op.get('resources', {}).pop(name, None)
        if changed:
            invalidate_references(op, set(changed))
            for field in changed:
                op.get('defaults', {}).pop(field, None)
            input_changed = changed.keys() & tool.source_input_types.keys()
            for name, category in list(op.get('categories', {}).items()):
                if input_changed or category['parent'] in changed:
                    del op['categories'][name]
                    op.get('settings', {}).pop(name, None)
            if input_changed:
                op.pop('coordinate_answers', None)
                for name, answer in list(op.get('resources', {}).items()):
                    if 'source_field' in answer or 'coordinates' in answer:
                        del op['resources'][name]
                        op.get('settings', {}).pop(name, None)
        if edit['control_dependencies'] is not None:
            op['control_dependencies'] = edit['control_dependencies']
        data = {s['step_id'] for s in op['sources'] if 'step_id' in s}
        op['control_dependencies'] = [k for k in op['control_dependencies'] if k not in data]
    order = proposal['order'] or list(ops)
    if len(order) != len(ops) or set(order) != ops.keys():
        raise ValueError('Order must preserve each operation exactly once.')
    task['operations'] = [ops[key] for key in order]
    # Direct request inputs are private. Release only selectors losing their last consumer.
    if old_inputs:
        inputs = context['inputs']
        for field, member in old_inputs.difference(_request_members(ops.values(), registry)):
            if member is None:
                inputs.pop(field, None)
            elif isinstance(inputs.get(field), dict):
                inputs[field].pop(member, None)
        from agent.schemas.orchestration import argument_items
        paths = {v for _, _, v in argument_items(inputs) if isinstance(v, str)}
        paths.update(path for value in inputs.values() if isinstance(value, dict)
                     for path in value.values() if isinstance(path, str))
        if 'source_pins' in context:
            context['source_pins'] = [pin for pin in context['source_pins'] if pin['source_path'] in paths]
    products = {
        (p['step_id'], p.get('product', p.get('output_key'))): p
        for p in task['products']
        if p['step_id'] not in removed
        and (ops[p['step_id']]['status'] != 'pending' or p['name'] not in proposal['omit'])
    }
    for product in proposal['products']:
        if product['step_id'] not in pending(task):
            raise ValueError('Select an existing result directly.')
        products[product['step_id'], product['product']] = product
    task['products'] = list(products.values())
    if proposal['objective']:
        task['objective'] = proposal['objective']


def bound_operation(key, tool, arguments, registry, dependencies=(), *, original=None, files=None):
    """Capture trusted arguments from a structured call or an accepted Run before submission."""
    from agent.schemas import PriorOutputRef, StepOutputRef
    spec = registry.get(tool)
    ordered = spec.ordered_arguments
    sources = []
    # Keep registered operands as direct selections across repeated edits.
    # The Run supplies accepted parameters and resolved dependency channels.
    restored = set()
    for source in (original or {}).get('sources', ()):
        port = spec.input_ports.get(source['target_port'])
        if (port and not port.minimum_items and port.name in spec.source_input_types and source.get('registration')
                and 'input_name' in source):
            sources.append(_serialize(source))
            restored.update(m.field_name for m in port.members)
            restored.add(port.name + '_sha256')
    for name, value in arguments.items():
        if name in restored:
            continue
        items = value if name in ordered and isinstance(value, (tuple,list)) else (value,)
        pins = {p['index']: p for p in (files or {}).get(name, ()) if 'index' in p}
        for index, item in enumerate(items):
            if name in ordered and index in pins:
                pin = pins[index]
                if item != pin['source_path']:
                    raise SessionConflictError('Recorded collection member changed.')
                sources.append(dict(kind='SemanticRequestInputSource', target_port=ordered[name].name,
                    input_name=pin.get('object_id') or 'source.' + pin['resource_id'],
                    registration=pin['record_sha256']))
                continue
            operand = dict(kind='BoundArgument', target_port=name)
            if name in ordered:
                operand.update(target_port=ordered[name].name, argument=name)
            if isinstance(item, StepOutputRef):
                operand.update(step_id=item.step_id, output_key=item.output_key)
            elif isinstance(item, PriorOutputRef):
                operand.update(binding=item.binding.to_dict(), output_key=item.output_key)
            else:
                operand['value'] = _serialize(item)
                field = spec.required_arguments.get(name) or spec.optional_arguments.get(name)
                if field and field.planning and field.planning.scientific_parameter:
                    operand['parameter'] = True
            sources.append(operand)
    parents = {s['step_id'] for s in sources if 'step_id' in s}
    return dict(step_id=key, tool_name=tool, sources=sources, status='pending',
                control_dependencies=[k for k in dependencies if k not in parents])


def historical_source(source, step, executed, context, registry):
    """Bind a previous publication, following a byte-transparent output to its operand."""
    from agent.orchestration.prior_outputs import channel_for
    if source.get('step_id') not in executed:
        return source
    parent = executed[source['step_id']]
    ports = registry.get(parent['tool_name']).semantic_planning.producer_ports
    matched = [p for p in ports if source.get('source_port') in (None, p.name)]
    if len(matched) == 1 and matched[0].identity_from_port:
        original = [s for s in parent['sources'] if s['target_port'] == matched[0].identity_from_port]
        if len(original) == 1:
            return historical_source(dict(original[0], target_port=source['target_port']),
                                     step, executed, context, registry)
    matches = []
    for item in context.items:
        ref = item.binding
        if (ref.run_id, ref.step_id) != (parent['run_id'], source['step_id']):
            continue
        if source.get('source_port') and ref.source_port != source.get('source_port'):
            continue
        try:
            channel_for(ref, step['tool_name'], source['target_port'], registry)
        except ValueError:
            continue
        matches.append(ref)
    if len(matches) != 1:
        raise SemanticPlanCompileError('PRIOR_OUTPUT_INVALID', 'Choose an available upstream product.')
    return dict(kind='SemanticContextSource', target_port=source['target_port'], binding=matches[0])

def publish(sessions, state, interaction, task, *, declarations=(), **changes):
    """Compare against the version used for this decision inside the Session lock."""
    key = task['task_id']
    task.update(version=task['version'] + 1, turn_id=interaction.turn_id)

    def update(live):
        if (
            live.generation != interaction.base_generation
            or live.active_task_id != state.active_task_id
            or live.tasks.get(key, {}).get('version', 0) != task['version'] - 1
        ):
            raise SessionConflictError('The scientific task changed during this request.')
        from .scientific_context import key as object_key
        objects = dict(live.objects)
        for handle, sha in sessions._shared.items():
            objects[handle] = dict(objects.get(handle, {}), registration=sha)
        for row in declarations:
            identity = object_key(row['source'])
            current = objects.get(identity, {})
            objects[identity] = dict(current, facts={**current.get('facts', {}), **row['facts']})
        return replace(
            live, objects=objects,
            tasks={**live.tasks, key: task},
            active_task_id=key,
            interactions=tuple(
                replace(i, **changes) if i.turn_id == interaction.turn_id else i for i in live.interactions
            ),
        )

    return sessions._store._update(state.session_id, update)


def reject_call(task, calls, key, code):
    """Exclude a rejected invocation and its downstream calls before any reservation."""
    ops = pending(task)
    ops[key].update(status='failed', failure=code)
    blocked = {key}
    for call in calls:
        if waiting := blocked.intersection(call.depends_on):
            ops[call.step_id]['waiting_for'] = sorted(waiting)
            blocked.add(call.step_id)
    return tuple(call for call in calls if call.step_id not in blocked)


def can_recheck(op):
    return op.get('failure') in ('LOCAL_RESOURCE_INTEGRITY_INVALID', 'PREPARATION_SOURCE_CHANGED') and not op.get('run_id')


def reserve(state, interaction, plan, run_id):
    if not (interaction.preparation or {}).get('task_version'):
        return state
    task = _serialize(state.current_task)
    if (
        not task
        or task['turn_id'] != interaction.turn_id
        or task['version'] != interaction.preparation['task_version']
    ):
        raise SessionConflictError('Scientific task changed before reservation.')
    return submit(state, task, plan, run_id)


def submit(state, task, plan, run_id):
    outstanding = pending(task)
    for step in plan.steps:
        op = outstanding[step.step_id]
        op.pop('failure', None)
        op.pop('waiting_for', None)
        op.update(status='submitted', run_id=run_id)
    return replace(state, tasks={**state.tasks, task['task_id']: task})


def complete(state, turn, run, *, rejection=None):
    """Reconciliation uses the immutable reservation, even after a change of focus."""
    item = next((i for i in state.interactions if i.turn_id == turn.turn_id), None)
    key = (item.preparation or {}).get('task_id') if item else digest(dict(session=state.session_id, origin=turn.turn_id))
    if key not in state.tasks:
        return state
    task = _serialize(state.tasks[key])
    steps = {s.step_id: s for s in run.steps}
    changed = False
    for op in task['operations']:
        if op.get('run_id') != run.run_id or op['status'] != 'submitted':
            continue
        step = steps.get(op['step_id'])
        op.update(
            status=step.status.value.lower() if step else turn.status,
            results=list(dict.fromkeys(o.identity for o in turn.outputs
                                       if o.run_id == run.run_id and o.step_id == op['step_id'])),
        )
        if rejection and op['step_id'] in rejection[0]:
            op.update(status='failed', failure=rejection[1], results=[])
        if step is None and run.errors:
            op['failure'] = run.errors[0].code
        if step and step.error:
            op['failure'] = step.error.code
        changed = True
        if op['status'] == 'skipped':
            op['status'] = 'cancelled' if turn.status == 'cancelled' else 'pending'
    if not changed:
        return state
    unavailable = {op['step_id'] for op in task['operations'] if op['status'] != 'succeeded'}
    for op in pending(task).values():
        if waiting := unavailable.intersection(dependencies(op)):
            op['waiting_for'] = sorted(waiting)
        else:
            op.pop('waiting_for', None)
    task['version'] += 1
    return replace(state, tasks={**state.tasks, key: task})


def _apply_settings(interaction, admitted, registry, operations):
    """A declaration addresses exactly one operation and its chosen function."""
    from .dialogue_execution import _argument_fields, argument_value
    from .turn_decisions import _scientific_arguments
    from agent.orchestration.semantic_compiler import SemanticPlanCompileError

    for item in _scientific_arguments(_serialize(admitted.get('arguments', []))):
        key = admitted.get('argument_step') or getattr(item, 'step_id', None)
        op = operations.get(key)
        if not op or op['tool_name'] != item.tool or getattr(item, 'step_id', key) not in (None, key):
            raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Specify the operation for this parameter.')
        tool = registry.get(op['tool_name'])
        name = item.argument
        spec = tool.required_arguments.get(name) or tool.optional_arguments.get(name)
        if not spec or not spec.planning or not spec.planning.scientific_parameter:
            raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Unknown scientific argument.')
        source = getattr(item, 'source', None)
        port = getattr(item, 'port', None) or spec.planning.observation_source
        if source and not any(s.get('input_name') == source and s['target_port'] == port for s in op['sources']):
            raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'The selected operation input changed.')
        function = selected_function(op)
        if getattr(item, 'native_function', None) not in (None, function):
            raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'The selected function changed.')
        value = argument_value(item, spec, interaction.utterance,
            field_choices=_argument_fields(registry, interaction, declarations=(item,)))
        if (name == 'kwargs' and tool.native_functions and function
                and not set(value) <= set(tool.native_functions.functions[function])):
            raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Unknown native parameter for this function.')
        set_value(op, name, value, interaction.turn_id, origin=getattr(item, 'origin', 'utterance'))
        if source:
            op['settings'][name]['source'] = source


def _settings(ops):
    rows = []
    for key, op in ops.items():
        for name, setting in op.get('settings', {}).items():
            if setting.get('origin') == 'model':
                continue
            row = dict(step_id=key, tool=op['tool_name'], argument=name, input_name=name, **setting)
            if 'explicit_keys' in row:
                row['value'] = {k: row['value'][k] for k in row.pop('explicit_keys')}
            rows.append(row)
    return rows


def _file_inputs(operations, sources, files, registry):
    """Retain the selected registration even if several registrations share a path."""
    pins = {}
    for step in operations:
        ports = registry.get(step.tool_name).input_ports
        indices = {}
        for source in sources[step.step_id]:
            port = ports.get(source['target_port'])
            if port is None:
                continue
            index = indices.get(port.name, 0)
            indices[port.name] = index + 1
            m = files.get(source.get('input_name'))
            if m is None:
                continue
            from .scientific_context import file_component
            m = file_component(registry.get(step.tool_name), port, m)
            pin = {k:m[k] for k in ('source_path','source_sha256','resource_id','record_sha256','label')}
            if m.get('shared'):
                pin['shared'] = True
                pin['object_id'] = m['object_id']
            if port.minimum_items:
                pin['index'] = index
            for field in port.members:
                if field.name != 'sha256':
                    pins.setdefault(step.step_id, {}).setdefault(field.field_name, []).append(pin)
            for role, companion in m.get('companions', {}).items():
                if role in ports:
                    path = next(v.field_name for v in ports[role].members if v.name == 'path')
                    pins[step.step_id][path] = [dict(pin, source_path=companion['path'],
                                                       source_sha256=companion['sha256'])]
    return pins



def check_files(sources, files, arguments, pins, *, recheck, tool=None):
    """Check only objects consumed by this call, including portable model companions."""
    from agent.schemas.orchestration import argument_items
    from agent.tools._file_identity import checked_file
    from agent.orchestration.scientific_inputs import ScientificDiagnostic
    try:
        for source in sources:
            handle = source.get('input_name')
            if handle not in files:
                if handle and handle.startswith('source.'):
                    raise ValueError
                continue
            member = files[handle]
            if source.setdefault('registration', member['record_sha256']) != member['record_sha256']:
                raise ValueError
            from .scientific_context import file_component
            member = file_component(tool, tool.input_ports[source['target_port']], member)
            checked_file(member['source_path'], member['source_sha256'])
            for pin in member.get('companions', {}).values():
                checked_file(pin['path'], pin['sha256'])
        for path in {v for _, _, v in argument_items(arguments) if isinstance(v, str) and v in pins}:
            checked_file(path, pins[path]['source_sha256'])
        if isinstance(arguments.get('source_path'), str) and arguments.get('source_sha256'):
            checked_file(arguments['source_path'], arguments['source_sha256'])
    except (KeyError, ValueError, OSError) as exc:
        code = 'PREPARATION_SOURCE_CHANGED' if recheck else 'LOCAL_RESOURCE_INTEGRITY_INVALID'
        raise ScientificDiagnostic(code, 'The selected input is missing or has changed.') from exc


def runnable(sessions, state, current, task, request, context, admitted, record):
    """Visit operations once in dependency order. An unavailable operand stops only this branch."""
    from agent.orchestration.active_context import planning_context
    from agent.orchestration.semantic_compiler import ground_quotes, ordered_operations, resolve_call
    from agent.orchestration.registry import UnknownToolError
    from agent.orchestration.scientific_inputs import ScientificDiagnostic
    from .scientific_context import ScientificContext, bind_call
    from .operation_questions import questions_for
    from .local_resources import ResourceAdmissionError
    from .interactive_schemas import ClientError
    from .turn_decisions import IntentError
    from agent.schemas.orchestration import argument_items

    registry = sessions._application.registry
    ops = {op['step_id']: op for op in task['operations']}
    executed = {k: op for k, op in ops.items() if op['status'] == 'succeeded'}
    files = context.files
    pins = {p['source_path']: p for p in admitted.get('source_pins', ())}
    view = ScientificContext.for_task(sessions, state, current, context, admitted)
    ready, lineages, sources = {}, {}, {}
    questions, errors, receipts = [], [], []
    resolved = {}
    recheck = bool((current.submission or {}).get('resume_task_id'))
    items = {i.handle: i for i in context.items}
    edits = {}
    if admitted.get('arguments') and not admitted.get('result_edit') and not admitted.get('cluster_confirmation'):
        fields = list(sessions._observed_fields.values())
        received = replace(current, snapshot=dict(current.snapshot, dialogue=dict(
            current.snapshot['dialogue'], source_fields=fields))) if fields else current
        for item in _serialize(admitted['arguments']):
            key = admitted.get('argument_step') or item.get('step_id')
            if key not in ops or ops[key]['status'] != 'pending':
                raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Specify the pending operation for this parameter.')
            edits.setdefault(key, []).append(item)
    dependency_errors = {}
    for op, parents in ordered_operations(ops, executed, errors=dependency_errors):
        if op['status'] != 'pending' and not (recheck and can_recheck(op)):
            continue
        key = op['step_id']
        op.pop('missing', None)
        waiting = [p for p in parents if p not in ready]
        if waiting:
            op['waiting_for'] = waiting
        else:
            op.pop('waiting_for', None)
        try:
            if key in edits:
                _apply_settings(received, dict(argument_step=key, arguments=edits[key]), registry, ops)
            if key in dependency_errors:
                raise dependency_errors[key]
            tool = registry.get(op['tool_name'])
            ground_quotes(request, op, registry, context, current.turn_id)
            if any(p not in resolved for p in waiting):
                continue
            # Resolve historical results only after changes and only for their consumers.
            handles = {s['handle'] for s in op['sources'] if s.get('handle') and s['kind'] == 'SemanticContextSource'}
            metadata = {s['handle'] for s in op['sources'] if s.get('handle') and s['kind'] == 'SemanticResultValue'}
            for s in op['sources']:
                handles.update(executed.get(s.get('step_id'), {}).get('results', ()))
            unavailable = {r['handle'] for r in context.results if r.get('outcome') == 'unavailable'}
            if (handles | metadata).intersection(unavailable):
                raise IntentError('unavailable_context')
            extra = handles - items.keys()
            details = metadata - {r['handle'] for r in context.results} - extra
            if extra or details:
                prior, _ = sessions._planning_context(state, current, {}, sorted(extra), sorted(details))
                items.update((i.handle, i) for i in prior.items)
                context = replace(context, items=tuple(items.values()), results=(*context.results, *prior.results))
                view = replace(view, items=context.items)
            operands = [historical_source(s, op, executed, context, registry) for s in op['sources']]
            sources[key] = operands
            reference_inputs = {}
            for source in operands:
                identity = source.get('input_name')
                if identity not in sessions._resources:
                    continue
                port = source['target_port']
                row = sessions._resources[identity]
                component = tool.reference_component(port)
                if not row or component not in row['components']:
                    raise ScientificDiagnostic('NATIVE_REFERENCE_UNAVAILABLE',
                        'The selected object does not supply the required component.')
                pin = row['components'][component]
                if source.setdefault('registration', pin['sha256']) != pin['sha256']:
                    raise ScientificDiagnostic('NATIVE_REFERENCE_CHANGED', 'The selected resource has changed.')
                field = tool.input_ports[port].members[0].field_name
                from .native_raw_handoff import coordinates
                reference_inputs[field] = dict(handle=identity, port=port, component=pin,
                    coordinates=coordinates([row]), reference_component=True)
            view = replace(view, step_id=key, sources=sources)
            check_files((s for s in operands if s.get('input_name') not in sessions._resources),
                        files, {}, {}, recheck=recheck, tool=tool)
            owner_questions, bindings = [], []

            def bind(tool, arguments, selected, *, step_id):
                check_files((), {}, arguments, pins, recheck=recheck)
                return bind_call(tool, arguments, selected, op=op, view=view,
                                 references=reference_inputs,
                                 receipts=bindings, questions=owner_questions)

            # A transparent inspection may expose a different direct request role.
            borrowed = {}
            for original, operand in zip(op['sources'], operands):
                if original is not operand and 'input_name' in operand:
                    name = operand['input_name']
                    path = request.inputs.get(name)
                    if isinstance(path, str) and path in pins:
                        borrowed[name] = dict(pins[path], input_type='attachment')
            local = replace(context, files={**files, **borrowed}) if borrowed else context
            with planning_context(replace(local, resources=sessions._resources)):
                call, missing = resolve_call(request, dict(op, sources=operands), registry, resolved,
                                             lineages, parents, bind_inputs=bind)
            offered, needs = questions_for(call, op, missing, owner_questions, sessions=sessions,
                                          current=current, state=state, context=context,
                                          view=view, calls=(*resolved.values(), call))
            for field, ref in reference_inputs.items():
                if not any(b.get('port') == ref['port'] for b in bindings):
                    pin = ref['component']
                    bindings.append(dict(step_id=key, tool=tool.name, port=ref['port'],
                        resource=ref['handle'], reason='explicit', path=pin['path'], sha256=pin['sha256']))
            receipts.extend(bindings)
            if recheck and op.get('status') == 'failed':
                op['status'] = 'pending'
            resolved[key] = call
            op.pop('missing', None)
            op.pop('failure', None)
            if needs:
                op['missing'] = needs
                questions.extend(offered)
            elif not waiting:
                ready[key] = call
        except (ScientificDiagnostic, SemanticPlanCompileError, ResourceAdmissionError, IntentError,
                ValueError, OSError, RuntimeError, UnknownToolError, ImportError) as exc:
            if isinstance(exc, UnknownToolError):
                error = ClientError('UNKNOWN_TOOL', 'The selected function is unavailable.')
            elif isinstance(exc, (RuntimeError, ImportError)):
                error = ClientError('SCIENTIFIC_OPERATION_UNAVAILABLE', 'The selected operation could not load its requirements.')
            elif isinstance(exc, ResourceAdmissionError):
                error = exc.error
            elif isinstance(exc, (ScientificDiagnostic, SemanticPlanCompileError)):
                error = ClientError(exc.code, str(exc))
            elif isinstance(exc, IntentError):
                error = ClientError('INTERACTIVE_REFERENCE_INVALID', 'The selected result is unavailable.')
            else:
                error = ClientError('INVALID_REQUEST_BINDING', 'The selected inputs could not be resolved.')
            op.pop('missing', None)
            op.update(failure=error.code, status='failed')
            errors.append((key, error))
    explicit = _settings({key: ops[key] for key in resolved})
    declarations = view.declarations_for(resolved.values(), explicit)
    admitted['native_resource_bindings'] = receipts
    admitted['explicit_settings'] = [row for row in explicit if row['step_id'] in ready]
    for row in admitted['explicit_settings']:
        name = row['argument']
        args = ready[row['step_id']].arguments
        if name in args and _serialize(args[name]) != row['value']:
            row['effective_value'] = _serialize(args[name])
    admitted['file_inputs'] = _file_inputs(ready.values(), sources, files, registry)
    if pins:
        used = {v for call in ready.values() for _, _, v in argument_items(call.arguments) if isinstance(v, str)}
        admitted['source_pins'] = [pin for path, pin in pins.items() if path in used]
    if questions:
        record['requirements'] = _serialize(questions)
        record['question_version'] = digest([task['task_id'], current.turn_id, task['version'], questions])
    return tuple(ready.values()), questions, errors, declarations
