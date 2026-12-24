"""Function-qualified scalar sources for existing package-level Registry tools.

Function names are reviewed choices, not arbitrary callables or step identifiers.
The ordinary compiler binds these request sources; admission checks their consumers.
"""
from dataclasses import replace
from itertools import chain


def is_exact_string_argument(argument_spec):
    """Reviewed column declarations identified by existing Registry semantics.

    Port uniqueness is checked separately by the shared request-input resolver.
    Scientific parameter status alone never authorizes a free-text operand.
    """
    from agent.orchestration.registry import PlanningProvenanceRole, PlanningSourceEligibility
    planning = argument_spec.planning
    return (str in argument_spec.accepted_types
        and (set(argument_spec.accepted_types) <= {str, type(None)}
             or planning and planning.conversational_exact_string and set(argument_spec.accepted_types) == {str, list, tuple})
        and not argument_spec.choices
        and planning is not None and planning.scientific_parameter
        and not planning.conversational_choice and not planning.accepted_artifact_kinds
        and planning.source_eligibility == PlanningSourceEligibility.REQUEST_INPUT_ONLY
        and (planning.conversational_exact_string or planning.provenance_role in
            (PlanningProvenanceRole.REFERENCE, PlanningProvenanceRole.GROUND_TRUTH)
             or planning.observation_source is not None))


def is_json_object_argument(argument_spec):
    planning = argument_spec.planning
    return (dict in argument_spec.accepted_types and not argument_spec.choices
        and planning is not None and planning.conversational_json_object)


def parameter_bindings(tool):
    """Canonical request identities for AI declarations and the editor.

    A missing key is unsupported. An eligible parameter without a unique
    reviewed binding is kept ambiguous for admission, never offered for editing.
    """
    if tool.semantic_planning is None:
        return {}
    ports = {m.field_name: p for p in tool.input_ports.values() for m in p.members}
    bindings = {}
    for name, argument in (*tool.required_arguments.items(), *tool.optional_arguments.items()):
        planning = argument.planning
        if not planning or not planning.scientific_parameter:
            continue
        choice = (planning.conversational_choice and str in argument.accepted_types
                  and argument.choices and not planning.accepted_artifact_kinds
                  and all(v is None or type(v) is str and v.strip() for v in argument.choices))
        structured = is_exact_string_argument(argument) or is_json_object_argument(argument)
        if not (choice or structured or set(argument.accepted_types).intersection((bool, int, float))):
            continue
        bindings[name] = None
        port = ports.get(name)
        if port is None or not port.request_sources:
            continue
        sources = [s for s in port.request_sources if s.selector not in tool.function_inputs]
        if structured and (len(port.members) != 1 or port.accepted_upstream_types or len(sources) != 1):
            continue
        inputs = {s.members[0].input_name for s in sources if len(s.members) == 1
                  and any(m.field_name == name and m.name == s.members[0].name for m in port.members)}
        if len(inputs) == 1:
            bindings[name] = inputs.pop()
    return bindings


def input_name(tool, function, argument):
    return tool + '__' + function.replace('.', '_') + '__' + argument


def function_choices(tool):
    spec = tool.required_arguments.get('function_name')
    return tuple(spec.choices) if spec and spec.planning and spec.planning.planner_choice else ()


def kwarg_functions(tool, members):
    """Return the registered native consumers of this member set."""
    if tool.native_functions is None:
        return ()
    return tuple(function for function, allowed in tool.native_functions.functions.items()
                 if members <= set(allowed))


def kwarg_scope_id(row):
    """Identify one unqualified member across exact Preparation answers."""
    from agent.schemas.verification_authority import digest
    return '@scope:' + digest(row)


def request_source_applies(tool, selector, function):
    """A registered function-qualified scalar belongs only to that function.

    An unresolved function does not authorize guessing: keep the ordinary
    compiler ambiguity checks until a function has actually been selected.
    Unqualified historical/request sources retain their existing scope.
    """
    if function is None:
        return True
    scope = tool.function_inputs.get(selector)
    return scope is None or scope[0] == function


def prerequisite_inputs(tool, inputs):
    """Project one unambiguous native call for pre-plan prerequisite advice.

    These local aliases never enter the request or grant execution authority.
    Multiple function scopes must wait for planning and native input validation;
    a tool-level prerequisite callback cannot assign them to individual steps.
    """
    qualified = {}
    for name, value in inputs.items():
        if name in tool.function_inputs:
            function, field = tool.function_inputs[name]
            qualified.setdefault(function, {})[field] = value
    if not qualified:
        return inputs
    if len(qualified) != 1:
        return None
    function, values = next(iter(qualified.items()))
    if ('function_name' in inputs and inputs['function_name'] != function
            or any(name in inputs and inputs[name] != value for name, value in values.items())):
        return None
    return {**inputs, **values}


def scalar_port(tool, functions, argument, *, required):
    from .registry import _semantic_argument_port, _semantic_request, _semantic_request_member
    port = _semantic_argument_port(argument, required=required)
    return replace(port, request_sources=port.request_sources + tuple(
        _semantic_request(input_name(tool, fn, argument),
            _semantic_request_member('value', input_name(tool, fn, argument))) for fn in functions))


def declaration_input(registry, declaration, ordinary):
    function = getattr(declaration, 'native_function', None)
    if function is None:
        return ordinary
    tool = registry.get(declaration.tool)
    if function not in function_choices(tool):
        raise ValueError('Unreviewed native function scope')
    name = input_name(tool.name, function, declaration.argument)
    if not any(source.selector == name for port in tool.semantic_planning.consumer_ports
               for source in port.request_sources):
        raise ValueError('Native function scope requires a registered scalar port')
    return name


def parameter_matches(steps, row, registry, admitted):
    from agent.application.turn_decisions import IntentError
    tool = registry.get(row['tool'])
    supported = None
    if row.get('native_function') is not None:
        supported = (row['native_function'],)
    elif tool.native_functions:
        if row['argument'] == 'kwargs' and row.get('value'):
            supported = kwarg_functions(tool, set(row['value']))
        else:
            supported = tuple(fn for fn, field in tool.function_inputs.values()
                              if field == row['argument']) or None
    selected = [s for s in steps if s.tool_name == row['tool']
                and (supported is None or s.arguments.get('function_name') in supported)]
    if row.get('port') is not None:
        from agent.application.local_resources import _group_port, plan_source_path
        members = (admitted.get('registered_input') or {}).get('members', ())
        index = int(row['source'].split('.')[1])
        role = {k: row[k] for k in ('tool', 'port', 'source')}
        roles = admitted.get('roles', ())
        # Raw declarations retain their original attachment identities outside
        # the derived native-science registration. They select the native input
        # port without creating H5AD group roles or granting derived-file scope.
        if (admitted.get('registered_input') or {}).get('composition') == 'native-science.v1':
            raw = [field for field in ('bam', 'fragments')
                if admitted.get(field + '_context', {}).get('adapter') == 'native-inputs.v1'
                and admitted.get(field, {}).get('source') == row['source']]
            if len(raw) == 1 and row['tool'] == 'run_snapatac2' and row['port'] == 'dataset':
                members = admitted.get(raw[0] + '_sources', {}).get('members', ())
                roles = (role,)
        if index >= len(members) or role not in roles:
            raise IntentError('invalid_reference')
        port, _, _ = _group_port(registry, row['tool'], row['port'])
        annotation_source = row['tool'] == 'annotate_scATAC_cell_types' and port.name == 'source'
        selected = [s for s in selected if plan_source_path(s.arguments.get(port.members[0].field_name), steps, registry,
                    retain_counts=annotation_source, group_column=(row['value'] if row['argument'] == 'group_column'
                        else s.arguments.get('group_column')))
                    == members[index]['source_path']]
    if row.get('step_id') is not None:
        selected = [s for s in selected if s.step_id == row['step_id']]
    failure = admitted.get('native_failure')
    if (failure is not None and row['tool'] == 'run_episcanpy' and row['argument'] == 'kwargs'
            and row.get('native_function') == failure['function_name'] and 'num_clusters' in row['value']):
        selected = [s for s in selected if s.step_id == failure['step_id']]
    return selected


def resolved_parameter(steps, row, registry, admitted, value, *, prepared_values=()):
    """One exact consumer/effective-value projection shared by bind and assert."""
    from agent.application.turn_decisions import IntentError
    selected=parameter_matches(steps,row,registry,admitted)
    if len(selected)!=1:
        raise IntentError('ambiguous_parameter' if selected else 'invalid_reference')
    return selected[0], _effective_value(selected[0], row, value, prepared_values)


def _effective_value(step, row, value, prepared_values):
    from agent.application.turn_decisions import IntentError
    from agent.schemas.orchestration import _serialize
    overrides=[r for r in prepared_values if r['step_id']==step.step_id and r['tool']==step.tool_name
        and r.get('native_function')==step.arguments.get('function_name') and r['argument']==row['argument']]
    if len(overrides)>1:raise IntentError('invalid_reference')
    if overrides:
        value=({**value,**overrides[0]['value']} if row['argument']=='kwargs' else overrides[0]['value'])
    return _serialize(value)


def assert_native_parameter_scopes(steps, owned, registry, admitted):
    """Protect explicitly scoped kwarg members from unrelated native calls.

    Omission preserves native defaults. A separately owned consumer retains its
    own assertion; a supplied unowned member needs the actual installed default.
    Same names in different registered tools confer no shared scope.
    """
    from agent.application.turn_decisions import IntentError
    from agent.schemas.orchestration import _serialize
    if not owned:
        return
    protected = {}
    for step in steps:
        if step.step_id in owned:
            protected.setdefault(step.tool_name, set()).update(owned[step.step_id])
    for step in steps:
        keys = protected.get(step.tool_name, set()).intersection(step.arguments.get('kwargs', {}))
        missing = keys.difference(owned.get(step.step_id, ()))
        if not missing:continue
        native=registry.get(step.tool_name).native_functions
        metadata=native.parameters(step.arguments.get('function_name'))
        from .scientific_inputs import OperationPreparationContext
        context=OperationPreparationContext(registry.get(step.tool_name),step.step_id,registry,
            {s.step_id:(s.tool_name,s.arguments) for s in steps},admitted,{},[],None,None,{},observe_existing=False)
        for key in missing:
            item=metadata.get(key,{})
            actual=_serialize(step.arguments['kwargs'][key])
            if 'default_when_omitted' in item and actual==_serialize(item['default_when_omitted']):continue
            promised=context.planned_parameter_value(step.arguments,item)
            if promised is not None and actual==_serialize(promised):continue
            raise IntentError('ambiguous_parameter')


def accepts_parameter_quote(tool, port):
    if len(port.members) != 1 or not port.request_sources:
        return False
    name = port.members[0].field_name
    spec = tool.required_arguments.get(name, tool.optional_arguments.get(name))
    return bool(spec and spec.planning and spec.planning.is_direct_scientific_parameter
                and set(spec.accepted_types) & {int, float} and not port.accepted_upstream_types)


def quoted_parameters(candidate, selected, registry, context):
    """Validate the Planner's declared operand and reuse the literal admission owner."""
    from agent.application.turn_decisions import (IntentError, _scientific_arguments,
        admit_scientific_argument, ground_registered_argument)
    from .semantic_compiler import SemanticQuotedParameter
    rows = []
    for step in candidate.steps:
        tool = registry.get(step.tool_name)
        for source in step.sources:
            if not isinstance(source, SemanticQuotedParameter):
                continue
            port = next(p for p in tool.semantic_planning.consumer_ports if p.name == source.target_port)
            if context is None or context.parameter_utterance is None or not accepts_parameter_quote(tool, port):
                raise ValueError('Parameter quote has no authorized research text or scalar port.')
            name = port.members[0].field_name
            spec = tool.required_arguments.get(name, tool.optional_arguments.get(name))
            function = selected[step.step_id][1].get('function_name')
            row = dict(tool=tool.name, argument=name, native_function=function)
            try:
                grounded = ground_registered_argument(dict(row, literal=source.literal, evidence=source.evidence),
                                                     context.parameter_utterance, registry)
                declaration, = _scientific_arguments([grounded])
                value = admit_scientific_argument(declaration, context.parameter_utterance, spec)
            except IntentError:
                value = None
            rows.append(dict(row, step_id=step.step_id, value=value))
    return tuple(rows)


def bind_structured_parameters(selected, settings, registry, request_inputs, *, quotes=(), questions=None):
    """Bind captured scalar values before selected-method input preparation.

    This edits arguments of already selected operations, never selects operations.
    Repeated unresolved consumers defer materialization to the application's
    existing captured-plan scope choice; they grant no execution authority.
    """
    bound = {step: (tool, dict(arguments)) for step, (tool, arguments) in selected.items()}
    applied, ambiguous = {}, False
    questions = {} if questions is None else questions
    from .semantic_compiler import AnalyzedOperation
    from .active_context import current_context
    context=current_context()
    scope={} if context is None else context.task.get('parameter_sources',{})
    prepared=() if context is None else context.task.get('prepared_parameter_values',())
    supplied = {}
    absent = object()
    for row, quoted in chain(((row, False) for row in settings), ((row, True) for row in quotes)):
        operations = tuple(AnalyzedOperation(step, tool, args, ()) for step, (tool, args) in bound.items())
        candidates = parameter_matches(operations, row, registry, scope)
        if len(candidates) != 1:
            if not candidates:
                from .semantic_compiler import SemanticPlanCompileError
                raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Explicit parameter has no selected consumer.')
            ambiguous = True
            continue
        operation, = candidates
        effective = _effective_value(operation, row, row['value'], prepared)
        step = operation.step_id
        tool_name, arguments = bound[step]
        tool = registry.get(tool_name)
        name = row['argument']
        spec = {**tool.required_arguments, **tool.optional_arguments}[name]
        if not spec.planning.scientific_parameter or not any(
                len(port.members) == 1 and port.members[0].field_name == name
                for port in tool.semantic_planning.consumer_ports):
            raise ValueError('Structured values require a registered scalar port.')
        from agent.schemas.orchestration import _serialize
        value = effective
        if quoted and value is None:
            if name not in arguments:
                questions.setdefault((step, name, None), ())
            continue
        proposed = dict(value) if name == 'kwargs' else {None: value}
        for member, item in tuple(proposed.items()):
            key = (step, name, member)
            previous = supplied.get(key, absent)
            if quoted and key not in supplied and name in arguments:
                previous = arguments[name]
            if previous is not absent and previous != item:
                choices = list(questions.get(key, ()))
                for option in (previous, item):
                    if option not in choices:
                        choices.append(option)
                questions[key] = tuple(choices)
                proposed.pop(member)
            else:
                supplied[key] = item
                if key in questions and not questions[key]:
                    questions.pop(key)
        if name != 'kwargs' and not proposed:
            continue
        if name == 'kwargs':
            value = {**_serialize(arguments.get(name, {})), **proposed}
            for key in value:
                scalar = tool.optional_arguments.get(key)
                explicit = key in request_inputs or input_name(tool_name, row.get('native_function') or '', key) in request_inputs
                if (scalar and scalar.planning and scalar.planning.planner_choice and not explicit
                        and key in arguments and arguments[key] != value[key]):
                    arguments.pop(key)
        if value is None and any(r['step_id'] == step and r['argument'] == name and r['value'] is None for r in prepared):
            arguments.pop(name, None)
        else:
            spec.validate(name, value)
            arguments[name] = value
        applied.setdefault(step, set()).add(name)
    return bound, applied, ambiguous


def required_thresholds(tool, arguments):
    """Require exactly one threshold from the selected function's registered alternatives."""
    from collections.abc import Mapping
    from .scientific_inputs import ScientificDiagnostic
    if tool.native_functions is None:
        return ()
    missing = []
    for name, spec in tool.selected_scientific_contract(arguments).parameters.items():
        if not isinstance(spec, Mapping) or not (alternatives := spec.get('required_threshold')):
            continue
        value = arguments.get(name)
        native = arguments.get('kwargs', {})
        supplied = int(value is not None) + sum(native.get(key) is not None for key in alternatives)
        lower, upper = spec['bounds']
        if supplied > 1 or value is not None and not lower <= value <= upper:
            raise ScientificDiagnostic('INVALID_COMPILED_ARGUMENTS',
                'Choose one threshold and supply the bound within its registered range.')
        if not supplied:
            missing.append(name)
    return missing


def select_native_parameters(tool, arguments):
    from agent.tools.analysis.target_cluster_count import requested_policy
    selection = tool.selected_scientific_contract(arguments).selection
    if 'target_count' in selection and requested_policy(arguments) == 'target_count':
        return dict(arguments, parameter_selection='target_count')
    strategy=tool.selected_scientific_contract({'function_name':arguments.get('function_name')}).selection.get('asw')
    if strategy is None:
        return arguments
    if arguments.get('parameter_selection')=='asw':
        return dict(arguments, require_asw=arguments.get('require_asw',True))
    return arguments


def coordinate_native_parameters(selected, registry, *, only=None,sessions=None,observe_existing=False):
    from .scientific_inputs import OperationPreparationContext
    proposals={}
    for step_id,(name,arguments) in selected.items():
        if only is not None and step_id not in only:continue
        tool=registry.get(name)
        owner=tool.selected_scientific_contract({'function_name':arguments.get('function_name')}).resolve_selection
        if owner is None:continue
        context=OperationPreparationContext(tool,step_id,registry,selected,{}, {},[],sessions,None,{},observe_existing=observe_existing)
        for target,value in owner(arguments,context).items():
            existing=proposals.get(target)
            if existing is not None and existing!=value:
                from .scientific_inputs import ScientificDiagnostic
                raise ScientificDiagnostic('NATIVE_SELECTION_CONFLICT','The selected consumers request incompatible policies for one shared population.')
            proposals[target]=value
    return {step:(name, {**arguments,**proposals.get(step,{})}) for step,(name,arguments) in selected.items()}


def parameter_edit_descendants(steps, roots):
    from agent.schemas import StepOutputRef
    affected=set(roots)
    while True:
        expanded=affected|{step.step_id for step in steps if any(
            isinstance(source,StepOutputRef) and source.step_id in affected for source in step.arguments.values())}
        if expanded==affected:return affected
        affected=expanded


def missing_clustering_parameters(tool, inputs):
    """The two count-based APIs have no default when ASW is explicitly disabled."""
    if tool.native_functions is None:
        return ()
    missing = []
    for function in tool.native_functions.functions:
        policy=tool.selected_scientific_contract({'function_name':function}).selection.get('asw',{})
        if policy.get('parameter')!='num_clusters':continue
        selection = inputs.get(input_name(tool.name, function, 'parameter_selection'))
        if inputs.get('function_name') == function:
            selection = selection or inputs.get('parameter_selection')
        kwargs = inputs.get(input_name(tool.name, function, 'kwargs'),
                            inputs.get('kwargs', {}) if inputs.get('function_name') == function else {})
        if selection == 'native_defaults' and 'num_clusters' not in kwargs:
            missing.append(dict(tool=tool.name, native_function=function, argument='kwargs', member='num_clusters'))
    return tuple(missing)
