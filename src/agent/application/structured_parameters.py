"""Structured researcher settings on the existing declaration and plan owners.

Registry ports identify arguments. Native catalogs identify kwargs. Recorded execution values may be displayed; native defaults and scientific
validity remain with the tools. There is no separate settings history.
"""
from dataclasses import replace

from agent.schemas.orchestration import _serialize
from .turn_decisions import ExplicitArgument, IntentError


def declarations(rows, registry):
    from .dialogue_execution import argument_value, _parameter_input
    result = tuple(ExplicitArgument(**_serialize(row)) for row in rows)
    from .turn_decisions import _validate_arguments
    _validate_arguments(result)
    for d in result:
        _, spec = _parameter_input(registry, d.tool, d.argument)
        argument_value(d, spec, '')
        native = registry.get(d.tool).native_functions
        if native and (d.native_function not in native.functions or
                       d.argument == 'kwargs' and not set(d.value) <= set(native.functions[d.native_function])):
            raise ValueError('Select the native function for this parameter.')
    return result


def resolve_sources(rows, binding):
    """Validate the browser selection against actual registrations."""
    resolved = []
    for row in rows:
        row = _serialize(row)
        if row.get('resource_id') is not None:
            matches = [] if binding is None else [i for i, member in enumerate(binding.members)
                                                  if member['resource_id'] == row['resource_id']]
            if len(matches) != 1:
                raise IntentError('invalid_reference')
            source = 'source.' + row['resource_id']
            if row.get('source') is not None and row['source'] != source:
                raise IntentError('invalid_reference')
            row['source'] = source
        resolved.append(row)
    return resolved


def merge_decision(decision, interaction, registry):
    """Bind researcher settings before building Planner request inputs."""
    rows = (interaction.submission or {}).get('parameter_overrides', ())
    if not rows:
        return decision
    from .dialogue_execution import captured_input_group
    binding = captured_input_group(interaction)
    rows = resolve_sources(rows, binding)
    explicit = declarations(rows, registry)
    if not hasattr(decision, 'arguments'):
        raise IntentError('unsupported_intent')
    previous = tuple(d for d in decision.arguments if not isinstance(d, ExplicitArgument))
    return replace(decision, arguments=previous + explicit)


def requirement_scope(row):
    return {k:row[k] for k in ('tool', 'argument', 'native_function', 'step_id', 'port', 'source', 'member')
            if row.get(k) is not None}


def catalog(registry, tool_name=None, function=None):
    """Transient view of Registry descriptions and installed native signatures."""
    from .dialogue_execution import scientific_parameters
    names = [tool_name] if tool_name else registry.names()
    tools = []
    for name in names:
        tool = registry.get(name)
        specs = {**tool.required_arguments, **tool.optional_arguments}
        rows = []
        for parameter in scientific_parameters(registry, (name,)):
            if parameter['argument'] in ('kwargs', 'function_name'):
                continue
            spec = specs[parameter['argument']]
            row = parameter
            if spec.minimum is not None:
                row['minimum'] = spec.minimum
            rows.append(row)
        functions = [] if tool.native_functions is None else list(tool.native_functions.functions)
        item = dict(tool=name, functions=functions, parameters=rows)
        if function is not None:
            kwargs = []
            for key, metadata in tool.native_parameters(function).items():
                row = {'argument': key, 'types': [], **metadata}
                if 'editor_types' in row:
                    row['types'] = row.pop('editor_types')
                kwargs.append(row)
            item['kwargs'] = kwargs
        if rows or functions:
            tools.append(item)
    return tools


def interaction_options(sessions, state):
    """Offer exact existing result/source identities for an ordinary request."""
    from .turn_context import result_groups, result_reference
    results = []
    turns = {t.revision_id: t for t in state.results}
    runs = {}
    for group in result_groups({'dialogue':{'direct':True}}, state):
        item = group['canonical']
        identity = {k: item[k] for k in ('revision_id', 'output_name', 'accepted_step_sha256')}
        turn = turns[item['revision_id']]
        locator = group['locator']
        if turn.run_id not in runs:
            runs.update(sessions._validate_revision(turn))
        step = next(s for s in runs[turn.run_id].steps if s.step_id == locator.step_id)
        spec = sessions._application.registry.get(step.tool_name)
        ports = spec.semantic_planning.producer_ports if spec.semantic_planning else ()
        model = any((port.name == 'model' or 'model' in port.semantic_type
                     and any(m.name == 'manifest_path' for m in port.members))
                    and all(step.result.get(m.field_name) is not None for m in port.members)
                    for port in ports if not locator.object_id or port.name == locator.source_port)
        results.append(dict(object_id=locator.identity, identity=dict(object_id=locator.identity),
            reference=result_reference(sessions, state, identity, step=step),
            tool=step.tool_name, current=item['revision_id'] == state.active_revision_id, model=model))
    return dict(generation=state.generation, results=results)


def selected_groups(groups, selections):
    result = []
    for selection in selections:
        matches = [g for g in groups if g['handle'] == selection['object_id']] if 'object_id' in selection else [
            g for g in groups if all(g['canonical'][k] == value for k, value in selection.items())]
        if len(matches) != 1 or matches[0] in result:
            raise IntentError('invalid_reference')
        result.extend(matches)
    return result


def accepted_analysis(sessions, session_id, revision_id):
    """Read the selected Revision's actual accepted plan, never Registry inventory."""
    state = sessions.load(session_id)
    revision = next((r for r in state.results if r.revision_id == revision_id), None)
    if revision is None:
        raise ValueError('Unknown accepted analysis.')
    run = sessions._validate_revision(revision)[revision.run_id]
    return state, revision, run


def operation_arguments(step):
    """Return the accepted arguments for this step, including a fused terminal."""
    arguments = step.resolved_arguments or {}
    if 'continuous_operations' not in arguments:
        return arguments
    # The outer arguments belong to the unit entry. Only the member with this
    # checkpoint's identity supplies the terminal operation's own arguments.
    return next((row for row in arguments['continuous_operations']
                 if row.get('step_id') == step.step_id), {})


def recorded_native_kwargs(step, *, recorded=None):
    """Actual accepted kwargs, including defaults recorded by the native worker."""
    if recorded is None:
        recorded = _serialize(step.result.get('parameters', {}))
    effective = recorded.get('effective_native_parameters', {}) if isinstance(recorded, dict) else {}
    return {**_serialize(operation_arguments(step).get('kwargs', {})), **effective}



def child_operations(run, store, registry, hierarchies):
    children = {}
    for parent in run.steps:
        if not (parent.result and parent.verification and parent.verification.passed):
            continue
        read = registry.get(parent.tool_name).child_operations
        if read:
            operations, hierarchies[parent.step_id] = read(parent, store, registry)
            children.update(operations)
    return children


def result_parameters(sessions, session_id, revision_id, *, accepted=None, children=None, hierarchies=None):
    state, revision, run = accepted or accepted_analysis(sessions, session_id, revision_id)
    registry = sessions._application.registry
    steps = []
    if children is None:
        hierarchies = {}
        children = child_operations(run, sessions._application.run_store, registry, hierarchies)
    executed = list(run.steps) + [replace(row['step'],step_id=handle) for handle,row in children.items()]
    for step in executed:
        if step.result is None or step.verification is None or not step.verification.passed:
            continue
        arguments = _serialize(operation_arguments(step))
        function = arguments.get('function_name')
        spec = catalog(registry, step.tool_name, function)
        spec = spec[0] if spec else dict(parameters=[])
        recorded = _serialize(step.result.get('parameters', {}))
        native_kwargs = {**arguments.get('kwargs', {}), **recorded.get('effective_native_parameters', {})}
        fields = []
        for kwarg, rows in ((False, spec['parameters']), (True, spec.get('kwargs', ()))):
            for field in rows:
                name = field['argument']
                values = (native_kwargs if kwarg
                          else {**arguments,
                                **{k:v for k,v in recorded.items() if k == name and not isinstance(v, dict)},
                                **{k:_serialize(v) for k,v in step.result.items() if k == name}})
                # Current installed defaults are not evidence of a past execution.
                field = {k:v for k,v in field.items() if k != 'default_when_omitted'}
                value = values.get(name)
                editable = value is None or isinstance(value, (str, int, float, bool)) or (
                    kwarg and isinstance(value, (list, dict))) or (
                    isinstance(value, list) and (all(isinstance(v, str) for v in value) or
                    all(type(v) in (int, float) for v in value)))
                if step.step_id in children:
                    editable = editable and (kwarg or name in children[step.step_id]['editable_fields'])
                supplied = (name in arguments.get('kwargs', {})
                            if kwarg else name in arguments)
                fields.append(dict(field, kwarg=kwarg, recorded=name in values, value=value, editable=editable,
                    supplied=supplied))
        item = dict(step_id=step.step_id, tool=step.tool_name, native_function=function,
                    parameters=fields, recorded=recorded)
        project = registry.get(step.tool_name).result_parameters
        if project:
            project(item, arguments, hierarchies.get(step.step_id))
        if step.step_id in children:
            child = children[step.step_id]
            item.update({k: v for k, v in child.items() if k not in ('step', 'editable_fields')})
        steps.append(item)
    return dict(revision_id=revision_id, generation=state.generation, steps=steps)


class ParameterEditUnavailable(ValueError):
    """A recorded operation cannot accept this structured edit."""


def revise_task(sessions, interaction, task):
    """Seed new operations from recorded calls, retaining unmodified products as prior outputs."""
    sid = sessions._interaction_session_id
    rid = interaction.submission['rerun_revision_id']
    state, revision, run = accepted_analysis(sessions, sid, rid)
    rows = _serialize(interaction.submission.get('parameter_overrides', ()))
    if not rows or any(not row.get('step_id') or row.get('source') or row.get('resource_id') for row in rows):
        raise ParameterEditUnavailable('Select parameters on exact recorded steps.')
    registry = sessions._application.registry
    hierarchies = {}
    children = child_operations(run, sessions._application.run_store, registry, hierarchies)
    offered = result_parameters(sessions, sid, rid, accepted=(state, revision, run),
                                children=children, hierarchies=hierarchies)
    for row in rows:
        step = next((s for s in offered['steps'] if s['step_id'] == row['step_id']
                     and s['tool'] == row['tool'] and s['native_function'] == row.get('native_function')), None)
        if step is None:
            raise ParameterEditUnavailable('The selected operation is not an accepted step of this analysis.')
        names = set(row['value']) if row['argument'] == 'kwargs' else {row['argument']}
        if names - {p['argument'] for p in step['parameters'] if p['editable'] and p['kwarg'] == (row['argument'] == 'kwargs')}:
            raise ParameterEditUnavailable('The selected value is not an adjustable scientific parameter.')
    return revised_operations(sessions, interaction, task, state, revision, run, rows, children)


def revised_operations(sessions, interaction, task, state, revision, run, rows, children, *, changed_steps=()):
    # Use the same accepted calls and dependency edges for UI and conversational changes.
    from agent.schemas import StepOutputRef, PriorOutputRef
    from agent.schemas.orchestration import argument_items
    from agent.orchestration.prior_outputs import bind_output, channel_for
    from .scientific_task import bound_operation, dependencies, set_value
    from .session_state import selection_uses
    registry = sessions._application.registry
    rid = revision.revision_id
    owner = next((i for i in state.interactions if i.turn_id == revision.turn_id), None)
    record = (owner.admitted or {}) if owner else {}
    task_id = (owner.preparation or {}).get('task_id') if owner else None
    source_task = state.tasks.get(task_id, {})
    original = {op['step_id']: op for op in source_task.get('operations', ()) if op['status'] == 'succeeded'}
    revisions = {r.run_id:r for r in state.results}
    owners = {i.turn_id:i for i in state.interactions}
    runs = {run.run_id:run}
    changes = {}
    for row in rows:
        target = children.get(row['step_id'], {}).get('parent_step_id', row['step_id'])
        changes.setdefault(target, []).append(row)
    affected = set(changes) | set(changed_steps)
    # Task edges survive separate submissions. Expand a fused unit together because
    # its in-memory intermediate has no independently reusable publication.
    while True:
        expanded = affected | {key for key,op in original.items() if dependencies(op) & affected}
        for key in expanded:
            source_id = original.get(key, {}).get('run_id', run.run_id)
            if source_id not in runs:
                runs[source_id] = sessions._validate_revision(revisions[source_id])[source_id]
        for saved in runs.values():
            if not original:
                # Older accepted records have only an execution graph.
                expanded.update(s.step_id for s in saved.plan.steps if affected.intersection(s.depends_on)
                    or any(isinstance(v, StepOutputRef) and v.step_id in affected for _, _, v in argument_items(s.arguments)))
            units = {row.result.get('execution_unit') for row in saved.steps if row.step_id in expanded and row.result}
            expanded.update(row.step_id for row in saved.steps if row.result
                            and row.result.get('execution_unit') in (units | expanded) - {None})
        if expanded == affected:
            break
        affected = expanded
    planned = {s.step_id:s for saved in runs.values() for s in saved.plan.steps
               if original.get(s.step_id, {}).get('run_id',saved.run_id) == saved.run_id}
    stored = {s.step_id:s for saved in runs.values() for s in saved.steps
              if original.get(s.step_id, {}).get('run_id',saved.run_id) == saved.run_id}
    task['objective'] = source_task.get('objective') or record.get('objective') or run.request.prompt
    changed = False
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def previous(key, port):
        source_id = original.get(key, {}).get('run_id',run.run_id)
        binding = bind_output(sessions._application.run_store, registry, source_id, key, port)
        published = next((o for o in revisions[source_id].outputs if o.run_id == source_id and
                          o.step_id == key and o.source_port == port), None)
        return replace(binding, object_id=published.object_id) if published else binding

    for key in dict.fromkeys([*original, *planned]):
        if key not in affected:
            continue
        step = planned[key]
        source_id = original.get(key, {}).get('run_id',run.run_id)
        owner = owners.get(revisions[source_id].turn_id)
        admission = (owner.admitted or {}) if owner else {}
        spec = registry.get(step.tool_name)
        options = changes.get(step.step_id, ())
        step_edits = {row['argument']: row['value'] for row in options if row['step_id'] == step.step_id}
        parents = set(step.depends_on) | {v.step_id for _, _, v in argument_items(step.arguments) if isinstance(v, StepOutputRef)}
        if key in original:
            parents.update(dependencies(original[key]))
        recorded = (stored[step.step_id].result or {}).get('parameters', {})
        args = {k: v for k, v in step.arguments.items() if k in spec.required_arguments or k in spec.optional_arguments}
        before = _serialize(args)
        for row in options:
            target = args
            if child := children.get(row['step_id']):
                target = spec.child_arguments(args, child, row)
            name, value = row['argument'], row['value']
            target[name] = {**target.get(name, {}), **value} if name == 'kwargs' else value
        changed |= before != _serialize(args)
        if spec.edit_arguments:
            try:
                spec.edit_arguments(args, step_edits, recorded, lambda port: previous(step.step_id, port),
                                    bool(parents.intersection(affected)))
            except ValueError as exc:
                raise ParameterEditUnavailable(str(exc)) from exc
        if spec.plot_parameters:
            if step_edits and step_edits.keys() <= spec.plot_parameters and not parents.intersection(affected):
                port = next(p.name for p in spec.semantic_planning.producer_ports
                            if any(m.field_name == 'manifest_path' for m in p.members))
                prior = previous(step.step_id, port)
                args.update(plot_source_path=PriorOutputRef(prior, 'manifest_path'),
                            plot_source_sha256=PriorOutputRef(prior, 'manifest_sha256'))
            else:
                for member in spec.input_ports['plot_source'].members:
                    args.pop(member.field_name, None)
        # A new output directory is allocated by the common invocation path.
        args.pop('output_dir', None)
        semantic = spec.semantic_planning
        for name, index, value in argument_items(args):
            if (isinstance(value, PriorOutputRef) and value.binding.step_id in parents & affected
                    and original[value.binding.step_id]['run_id'] == value.binding.run_id):
                reference = StepOutputRef(value.binding.step_id, value.output_key)
            elif isinstance(value, StepOutputRef) and value.step_id not in affected:
                producer = registry.get(planned[value.step_id].tool_name).semantic_planning
                consumers = [p for p in semantic.consumer_ports if any(m.field_name == name for m in p.members)]
                ports = [p for p in producer.producer_ports if any(m.field_name == value.output_key for m in p.members)]
                # Prefer the saved port to guessing from compatible producer fields.
                if len(consumers) == 1 and step.step_id in original:
                    refs = [s for s in original[step.step_id]['sources']
                            if s['target_port'] == consumers[0].name]
                    position = index or 0
                    if position < len(refs) and refs[position].get('source_port'):
                        ports = [p for p in ports if p.name == refs[position]['source_port']]
                compatible = []
                for port in ports:
                    try:
                        binding = previous(value.step_id, port.name)
                        if len(consumers) != 1:
                            continue
                        channel_for(binding, step.tool_name, consumers[0].name, registry)
                        compatible.append(binding)
                    except (ValueError, RuntimeError):
                        continue
                if len(compatible) != 1:
                    raise ParameterEditUnavailable('This recorded dependency has no unambiguous supported accepted-output binding.')
                reference = PriorOutputRef(compatible[0], value.output_key)
            else:
                continue
            if index is None:
                args[name] = reference
            else:
                if not isinstance(args[name], list):
                    args[name] = list(args[name])
                args[name][index] = reference
        source = (stored[step.step_id].result or {}).get('source_identity', {})
        if hasattr(source, 'get') and source.get('sha256') and 'input_sha256' in spec.optional_arguments:
            if not isinstance(args.get('input_path'), (StepOutputRef, PriorOutputRef)):
                args['input_sha256'] = source['sha256']
        op = bound_operation(step.step_id, step.tool_name, args, registry,
                             sorted(parents & affected), original=original.get(key),
                             files=admission.get('file_inputs', {}).get(key))
        op['origin'] = dict(run_id=source_id, step_id=key)
        for name, value in step_edits.items():
            if name in args and spec.accepts_value(name):
                set_value(op, name, value if name == 'kwargs' else args[name], interaction.turn_id)
        task['operations'].append(op)
    if not changed and not changed_steps:
        raise ParameterEditUnavailable('Change at least one recorded parameter before running.')
    from agent.orchestration.clustering_dependencies import deferred_source
    outputs = []
    for source_id in runs:
        accepted = revisions[source_id]
        roles = {selection.name:selection_uses(selection) for selection in accepted.selections}
        outputs.extend(dict(name=o.name, step_id=o.step_id, output_key=o.output_key, use=roles.get(o.name, ()))
                       for o in accepted.outputs if o.run_id == source_id and o.step_id in affected)
        outputs.extend(dict(name=selection.name, step_id=selection.step_id, output_key=selection.output_key)
                       for selection in accepted.selections
                       if selection.step_id in affected and deferred_source(stored[selection.step_id]))
    if not outputs:
        raise ParameterEditUnavailable('The edited steps do not supply a selected output of this result.')
    task['products'] = outputs
    delivery = {name:_serialize(record[name]) for name in ('delivery','comparison','visualization','unfulfilled','source_pins')
                if name in record}
    return dict(tool=task['operations'][0]['tool_name'], revision_id=rid, **delivery,
                result_edit=dict(revision_id=rid, run_id=run.run_id, run_result_sha256=revision.run_result_sha256),
                inputs={}, arguments=rows)
