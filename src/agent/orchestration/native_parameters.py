"""Function-qualified scalar sources for existing package-level Registry tools.

Function names are reviewed choices, not arbitrary callables or step identifiers.
The ordinary compiler binds these request sources; admission checks their consumers.
"""
from dataclasses import replace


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


def accepts_parameter_quote(tool, port):
    if len(port.members) != 1 or not port.request_sources:
        return False
    name = port.members[0].field_name
    spec = tool.required_arguments.get(name, tool.optional_arguments.get(name))
    return bool(spec and spec.planning and spec.planning.is_direct_scientific_parameter
                and (set(spec.accepted_types) & {int, float} or
                     str in spec.accepted_types and not spec.planning.conversational_choice and tool.accepts_value(name))
                and not port.accepted_upstream_types)


def quoted_parameter(tool, port, source, registry, context):
    from agent.application.turn_decisions import (IntentError, _scientific_arguments,
        admit_scientific_argument, ground_registered_argument)
    if context is None or context.parameter_utterance is None or not accepts_parameter_quote(tool, port):
        raise ValueError('Parameter quote has no authorized research text or scalar port.')
    name = port.members[0].field_name
    spec = tool.required_arguments.get(name, tool.optional_arguments.get(name))
    try:
        grounded = ground_registered_argument(dict(tool=tool.name, argument=name,
            literal=source['literal'], evidence=source['evidence']), context.parameter_utterance, registry)
        declaration, = _scientific_arguments([grounded])
        return admit_scientific_argument(declaration, context.parameter_utterance, spec)
    except IntentError:
        return None
