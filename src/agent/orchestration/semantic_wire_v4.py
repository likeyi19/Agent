"""Strict wire-v4 schema and parser for semantic plan candidates.

The default LLM wire-v4 boundary projects registered static target-port constraints.
The registry-driven semantic compiler remains authoritative for source legality.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from typing import Mapping

from agent.schemas import AgentRequest, ErrorCategory, JsonValue

from .llm_planner import (
    _MAX_REASON_LENGTH,
    _MAX_STEPS,
    _bounded_string,
    _invalid_output,
    _parse_json_response,
    _require_fields,
)
from .planner import PlannerError
from .planning_diagnostics import PlanningDiagnosticStage
from .registry import ToolRegistry
from .semantic_compiler import (
    PlanningCompilerContract,
    SemanticContextSource,
    SemanticRegisteredChoiceSource,
    SemanticPlanCandidate,
    PlannedProduct,
    SemanticPlanStep,
    SemanticQuotedParameter,
    SemanticRequestInputSource,
    SemanticStepOutputSource,
)


SEMANTIC_WIRE_SCHEMA_VERSION = 4
SEMANTIC_WIRE_MAX_SOURCES_PER_STEP = 32
SEMANTIC_WIRE_MAX_CONTROL_DEPENDENCIES_PER_STEP = _MAX_STEPS


def _closed_object_schema(
    properties: Mapping[str, JsonValue],
) -> Mapping[str, JsonValue]:
    return {
        "type": "object",
        "properties": properties,
        "required": tuple(properties),
        "additionalProperties": False,
    }


def _share_closed_objects(schema):
    """Factor exact closed objects, retaining complete port/source correlations.

    Standard local refs are already part of wire v4. Only repeated complete
    objects are shared; no enum domains or union branches are merged. Count
    references after parent sharing so nested duplicates do not create unused
    or single-use definitions. The input is not mutated, and existing
    definition names are reserved.
    """
    counts = Counter()

    def identity(value):
        if isinstance(value, dict) and value.get("additionalProperties") is False:
            return json.dumps(value, sort_keys=True, separators=(",", ":"))

    def children(value):
        return (value.values() if isinstance(value, dict)
                else value if isinstance(value, (tuple, list)) else ())

    def count(value):
        key = identity(value)
        if key is not None:
            counts[key] += 1
        for child in children(value):
            count(child)

    count(schema)
    names, shared = {}, {}
    occupied = set(schema.get("$defs", {}))

    def encode(value):
        key = identity(value)
        if key is not None and counts[key] > 1:
            if key not in names:
                name = f"s{len(names)}"
                while name in occupied:
                    name += "_"
                occupied.add(name)
                names[key] = name
                shared[name] = {k: encode(v) for k, v in value.items()}
            return {"$ref": "#/$defs/" + names[key]}
        if isinstance(value, dict):
            return {k: encode(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return tuple(encode(v) for v in value)
        return value

    result = encode(schema)
    while shared:
        references = Counter()

        def count_refs(value):
            if isinstance(value, dict) and set(value) == {"$ref"}:
                references[value["$ref"]] += 1
            for child in children(value):
                count_refs(child)

        count_refs(result)
        count_refs(shared)
        single = {"#/$defs/" + name: value for name, value in shared.items()
                  if references["#/$defs/" + name] <= 1}
        if not single:
            break

        def inline(value):
            if isinstance(value, dict):
                if set(value) == {"$ref"} and value["$ref"] in single:
                    return inline(single[value["$ref"]])
                return {k: inline(v) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return tuple(inline(v) for v in value)
            return value

        result = inline(result)
        shared = {name: inline(value) for name, value in shared.items()
                  if "#/$defs/" + name not in single}
    result["$defs"].update(shared)
    return result


def _planner_visible_tool_names(registry: ToolRegistry) -> tuple[str, ...]:
    if not isinstance(registry, ToolRegistry):
        raise TypeError("`registry` must be a ToolRegistry.")
    tool_names = tuple(
        sorted(
            name
            for name in registry.names()
            if registry.get(name).planning is not None
        )
    )
    if not tool_names:
        raise PlannerError(
            "PLANNER_CATALOG_INVALID",
            "Semantic wire planning requires a planner-visible registered tool.",
            category=ErrorCategory.INTERNAL_AGENT_ERROR,
        )
    missing_metadata = tuple(
        name
        for name in tool_names
        if registry.get(name).semantic_planning is None
    )
    if missing_metadata:
        raise PlannerError(
            "PLANNER_CATALOG_INVALID",
            "Planner-visible tools lack authoritative semantic metadata.",
            category=ErrorCategory.INTERNAL_AGENT_ERROR,
        )
    return tool_names


def _visible_tool_names(registry: ToolRegistry, names: tuple[str, ...] | None) -> tuple[str, ...]:
    offered = _planner_visible_tool_names(registry)
    if names is None:
        return offered
    if (not isinstance(names, tuple) or not names
            or any(not isinstance(name, str) or name not in offered for name in names)
            or len(set(names)) != len(names)):
        raise PlannerError("INVALID_PLANNING_SCOPE", "Invalid offered tool visibility.")
    return tuple(sorted(names))


def build_semantic_wire_v4_schema(
    registry: ToolRegistry,
    request: AgentRequest,
    *, visible_tool_names: tuple[str, ...] | None = None,
    compiler_contract: PlanningCompilerContract | None = None,
) -> Mapping[str, JsonValue]:
    """Build one deterministic provider-compatible schema without input values."""

    if not isinstance(request, AgentRequest):
        raise TypeError("`request` must be an AgentRequest.")
    tool_names = _visible_tool_names(registry, visible_tool_names)
    from .semantic_compiler import build_semantic_compiler_contract
    contract = compiler_contract if compiler_contract is not None else build_semantic_compiler_contract(registry)
    channels = defaultdict(lambda: defaultdict(set))
    for channel in contract.step_output_channels:
        if channel.producer_tool_name in tool_names and channel.consumer_tool_name in tool_names:
            channels[channel.consumer_tool_name, channel.target_port][channel.producer_tool_name].add(channel.source_port)

    definitions: dict[str, JsonValue] = {
        "step_source": _closed_object_schema(
            {
                "kind": {"type": "string", "enum": ("step",)},
                "step": {"type": "string"},
            }
        ),
    }
    from .active_context import current_context
    from .native_parameters import accepts_parameter_quote
    active = current_context()
    if active is not None and active.parameter_utterance is not None:
        definitions['parameter_quote'] = _closed_object_schema({
            'kind': {'type': 'string', 'enum': ('parameter_quote',)},
            'literal': {'type': 'string'}, 'evidence': {'type': 'string'}})
    step_variants: list[JsonValue] = []
    for tool_name in tool_names:
        tool = registry.get(tool_name)
        semantic = tool.semantic_planning
        assert semantic is not None
        arguments = dict(tool.required_arguments) | dict(tool.optional_arguments)
        selectors = []
        for port in sorted(semantic.consumer_ports, key=lambda p: p.name):
            variants = []
            inputs = tuple(sorted(source.selector for source in port.request_sources
                if all(m.input_name in request.inputs for m in source.members)))
            if inputs:
                variants.append(_closed_object_schema({
                    'kind': {'type':'string','enum':('input',)},
                    'input': {'type':'string','enum':inputs}}))
            producers = channels.get((tool_name, port.name), {})
            if producers:
                # Step identities are not yet known. A multi-port producer
                # requires explicit ports for this consumer, including mixed scopes.
                if all(len(ports) == 1 for ports in producers.values()):
                    variants.append({'$ref':'#/$defs/step_source'})
                producer_ports = tuple(sorted(set().union(*producers.values())))
                variants.append(_closed_object_schema({
                    'kind': {'type':'string','enum':('step_port',)},
                    'step': {'type':'string'},
                    'source_port': {'type':'string','enum':producer_ports}}))
            if active is not None:
                handles = tuple(item.handle for item in active.items
                    if port.accepts(item.binding.tool_name, item.binding.semantic_type))
                if handles:
                    variants.append(_closed_object_schema({
                        'kind': {'type':'string','enum':('context',)},
                        'handle': {'type':'string','enum':handles}}))
            argument = arguments[port.members[0].field_name] if len(port.members) == 1 else None
            if (not inputs and argument is not None and argument.planning is not None
                    and argument.planning.planner_choice):
                variants.append(_closed_object_schema({
                    'kind': {'type':'string','enum':('registered_choice',)},
                    'choice': {'type':'string','enum':argument.choices}}))
            if 'parameter_quote' in definitions and accepts_parameter_quote(tool, port):
                variants.append({'$ref': '#/$defs/parameter_quote'})
            if variants:
                selectors.append(_closed_object_schema({
                    'target': {'type':'string','enum':(port.name,)},
                    'source': {'anyOf':tuple(variants)}}))
        sources_schema = {'type':'array', 'items': {'anyOf':tuple(selectors)}} if selectors else {
            'type':'array', 'items':_closed_object_schema({}), 'maxItems':0}
        step_variants.append(
            _closed_object_schema(
                {
                    "step_id": {"type": "string"},
                    "tool": {"type": "string", "enum": (tool_name,)},
                    "sources": sources_schema,
                    "control_dependencies": {"$ref": "#/$defs/d"},
                }
            )
        )
    definitions["d"] = {"type":"array","items":{"type":"string"}}
    definitions["step"] = {"anyOf": tuple(step_variants)}
    definitions["plan_decision"] = _closed_object_schema(
        {
            "kind": {"type": "string", "enum": ("plan",)},
            "steps": {
                "type": "array",
                "items": {"$ref": "#/$defs/step"},
            },
        }
    )
    if active and 'product_uses' in active.task:
        uses = active.task['product_uses']
        text = {'type': 'string'}
        product = _closed_object_schema(dict(step_id=text, product=text, name=text,
            use=dict(type='array', items={'enum': uses} if uses else text, maxItems=len(uses))))
        names = tuple(row['name'] for row in active.task['retainable'])
        definitions['plan_decision'] = _closed_object_schema(dict(
            definitions['plan_decision']['properties'],
            products=dict(type='array', minItems=1, maxItems=32, items=product),
            retain=dict(type='array', maxItems=len(names), items={'enum': names} if names else text)))
    definitions["unsupported_decision"] = _closed_object_schema(
        {
            "kind": {"type": "string", "enum": ("unsupported",)},
            "reason": {"type": "string"},
        }
    )
    root = dict(
        _closed_object_schema(
            {
                "schema_version": {
                    "type": "integer",
                    "enum": (SEMANTIC_WIRE_SCHEMA_VERSION,),
                },
                "decision": {
                    "anyOf": (
                        {"$ref": "#/$defs/plan_decision"},
                        {"$ref": "#/$defs/unsupported_decision"},
                    )
                },
            }
        )
    )
    root["$defs"] = definitions
    # Enumerated values already constrain their types. Keep the same accepted
    # payloads while avoiding repeated type spellings in the complete catalog.
    def prune_enum_types(value):
        if isinstance(value, dict):
            if "enum" in value:
                value.pop("type", None)
            for child in value.values(): prune_enum_types(child)
        elif isinstance(value, (tuple, list)):
            for child in value: prune_enum_types(child)
    prune_enum_types(root)
    return _share_closed_objects(root)


def _parse_source(
    raw_source: object,
    *,
    request: AgentRequest,
    context: str,
    step_index: int,
    step_id: str,
) -> SemanticRequestInputSource | SemanticStepOutputSource | SemanticContextSource | SemanticQuotedParameter:
    if not isinstance(raw_source, dict):
        raise _invalid_output(f"{context} must be an object.")
    if "source" in raw_source:
        _require_fields(
            raw_source,
            required=frozenset({"target", "source"}),
            context=context,
        )
        source_value = raw_source["source"]
        if not isinstance(source_value, dict) or "target" in source_value:
            raise _invalid_output(f"{context}.source must be a source-value object.")
        # Preserve the existing internal source contract and accept historical
        # flat v4 payloads. Both representations pass the same strict validation.
        raw_source = {"target": raw_source["target"], **source_value}
    kind = raw_source.get("kind")
    if kind == 'parameter_quote':
        _require_fields(raw_source, required=frozenset({'kind', 'target', 'literal', 'evidence'}), context=context)
        return SemanticQuotedParameter(
            _bounded_string(raw_source['target'], field_name=f'{context}.target'),
            _bounded_string(raw_source['literal'], field_name=f'{context}.literal', maximum=4096),
            _bounded_string(raw_source['evidence'], field_name=f'{context}.evidence', maximum=4096))
    if kind == 'registered_choice':
        _require_fields(raw_source, required=frozenset({'kind','target','choice'}), context=context)
        return SemanticRegisteredChoiceSource(
            _bounded_string(raw_source['target'], field_name=f'{context}.target'),
            _bounded_string(raw_source['choice'], field_name=f'{context}.choice'))
    if kind == 'context':
        _require_fields(raw_source, required=frozenset({'kind', 'target', 'handle'}), context=context)
        from .active_context import current_context
        active = current_context()
        handle = _bounded_string(raw_source['handle'], field_name=f'{context}.handle')
        if active is None or handle not in {i.handle for i in active.items}:
            raise _invalid_output('Unknown or unoffered historical context handle.')
        return SemanticContextSource(_bounded_string(raw_source['target'], field_name=f'{context}.target'), handle)
    if kind == "input":
        _require_fields(
            raw_source,
            required=frozenset({"kind", "target", "input"}),
            context=context,
        )
        input_name = _bounded_string(
            raw_source["input"], field_name=f"{context}.input"
        )
        if input_name not in request.inputs:
            raise _invalid_output(
                f"{context}.input is not available in the current request.",
                code="UNKNOWN_REQUEST_INPUT",
                stage=PlanningDiagnosticStage.ARGUMENT_BINDING,
                reason_code="unknown_request_source",
                diagnostic_fields={
                    "step_index": step_index,
                    "step_id": step_id,
                    "target_port": raw_source.get("target"),
                    "input_name": input_name,
                },
            )
        return SemanticRequestInputSource(
            _bounded_string(
                raw_source["target"], field_name=f"{context}.target"
            ),
            input_name,
        )
    if kind == "step":
        _require_fields(
            raw_source,
            required=frozenset({"kind", "target", "step"}),
            context=context,
        )
        return SemanticStepOutputSource(
            _bounded_string(
                raw_source["target"], field_name=f"{context}.target"
            ),
            _bounded_string(
                raw_source["step"], field_name=f"{context}.step"
            ),
        )
    if kind == "step_port":
        _require_fields(
            raw_source,
            required=frozenset({"kind", "target", "step", "source_port"}),
            context=context,
        )
        return SemanticStepOutputSource(
            _bounded_string(
                raw_source["target"], field_name=f"{context}.target"
            ),
            _bounded_string(
                raw_source["step"], field_name=f"{context}.step"
            ),
            _bounded_string(
                raw_source["source_port"],
                field_name=f"{context}.source_port",
            ),
        )
    raise _invalid_output(
        f"{context}.kind must be 'input', 'step', or 'step_port'."
    )


def _parse_steps(
    raw_steps: object,
    *,
    request: AgentRequest,
    registry: ToolRegistry,
    visible_tool_names: tuple[str, ...] | None = None,
) -> SemanticPlanCandidate:
    if not isinstance(raw_steps, list):
        raise _invalid_output("Wire-v4 plan `steps` must be an array.")
    if not raw_steps:
        raise _invalid_output("Wire-v4 plan must contain at least one step.")
    if len(raw_steps) > _MAX_STEPS:
        raise _invalid_output(
            f"Wire-v4 plan exceeds the {_MAX_STEPS}-step limit."
        )

    offered_tools = frozenset(_visible_tool_names(registry, visible_tool_names))
    steps: list[SemanticPlanStep] = []
    for step_index, raw_step in enumerate(raw_steps):
        context = f"Wire-v4 step {step_index}"
        if not isinstance(raw_step, dict):
            raise _invalid_output(f"{context} must be an object.")
        _require_fields(
            raw_step,
            required=frozenset(
                {"step_id", "tool", "sources", "control_dependencies"}
            ),
            context=context,
        )
        step_id = _bounded_string(
            raw_step["step_id"], field_name=f"{context}.step_id"
        )
        tool_name = _bounded_string(
            raw_step["tool"], field_name=f"{context}.tool"
        )
        if tool_name not in offered_tools:
            raise PlannerError(
                "UNKNOWN_TOOL",
                "Wire-v4 step selected a tool outside the planner-visible registry.",
                category=ErrorCategory.INTERNAL_AGENT_ERROR,
                diagnostic_stage=PlanningDiagnosticStage.TOOL_SELECTION,
                diagnostic_reason_code="unknown_tool",
                diagnostic_fields={
                    "step_index": step_index,
                    "step_id": step_id,
                    "tool_name": tool_name,
                },
            )

        raw_sources = raw_step["sources"]
        if not isinstance(raw_sources, list):
            raise _invalid_output(f"{context}.sources must be an array.")
        if len(raw_sources) > SEMANTIC_WIRE_MAX_SOURCES_PER_STEP:
            raise _invalid_output(
                f"{context}.sources exceeds the "
                f"{SEMANTIC_WIRE_MAX_SOURCES_PER_STEP}-source limit."
            )
        sources = tuple(
            _parse_source(
                source,
                request=request,
                context=f"{context}.sources[{source_index}]",
                step_index=step_index,
                step_id=step_id,
            )
            for source_index, source in enumerate(raw_sources)
        )

        tool = registry.get(tool_name)
        semantic = tool.semantic_planning
        assert semantic is not None  # Validated by _planner_visible_tool_names.
        target_names = frozenset(port.name for port in semantic.consumer_ports)
        for source in sources:
            if source.target_port not in target_names:
                raise _invalid_output(
                    f"{context}.sources names an unregistered target port.",
                    code="UNKNOWN_TARGET_PORT",
                    stage=PlanningDiagnosticStage.ARGUMENT_BINDING,
                    reason_code="unknown_target_port",
                    diagnostic_fields={
                        "step_index": step_index,
                        "step_id": step_id,
                        "tool_name": tool_name,
                        "target_port": source.target_port,
                    },
                )
            if isinstance(source, SemanticQuotedParameter):
                from .active_context import current_context
                from .native_parameters import accepts_parameter_quote
                active = current_context()
                port = next(port for port in semantic.consumer_ports if port.name == source.target_port)
                if active is None or active.parameter_utterance is None or not accepts_parameter_quote(tool, port):
                    raise _invalid_output('Parameter quote is outside the offered scalar port and research text.')

        raw_control = raw_step["control_dependencies"]
        if not isinstance(raw_control, list):
            raise _invalid_output(
                f"{context}.control_dependencies must be an array."
            )
        if (
            len(raw_control)
            > SEMANTIC_WIRE_MAX_CONTROL_DEPENDENCIES_PER_STEP
        ):
            raise _invalid_output(
                f"{context}.control_dependencies exceeds the "
                f"{SEMANTIC_WIRE_MAX_CONTROL_DEPENDENCIES_PER_STEP}-edge limit."
            )
        control_dependencies = tuple(
            _bounded_string(
                dependency,
                field_name=(
                    f"{context}.control_dependencies[{dependency_index}]"
                ),
            )
            for dependency_index, dependency in enumerate(raw_control)
        )
        value_dependencies = {
            source.step_id
            for source in sources
            if isinstance(source, SemanticStepOutputSource)
        }
        # A value source already creates the same DAG edge during compilation.
        # Retain only genuinely control-only edges in the semantic candidate.
        control_dependencies = tuple(
            dependency
            for dependency in control_dependencies
            if dependency not in value_dependencies
        )
        try:
            steps.append(
                SemanticPlanStep(
                    step_id=step_id,
                    tool_name=tool_name,
                    sources=sources,
                    control_dependencies=control_dependencies,
                )
            )
        except (TypeError, ValueError) as exc:
            raise _invalid_output(
                f"{context} violates the semantic candidate structure.",
                stage=PlanningDiagnosticStage.CANDIDATE,
                reason_code="semantic_candidate_invalid",
                diagnostic_fields={
                    "step_index": step_index,
                    "step_id": step_id,
                    "tool_name": tool_name,
                },
            ) from exc

    try:
        return SemanticPlanCandidate(tuple(steps))
    except (TypeError, ValueError) as exc:
        raise _invalid_output(
            "Wire-v4 steps violate the semantic candidate structure.",
            stage=PlanningDiagnosticStage.CANDIDATE,
            reason_code="semantic_candidate_invalid",
        ) from exc


def parse_semantic_wire_v4(
    response: object,
    request: AgentRequest,
    registry: ToolRegistry,
    visible_tool_names: tuple[str, ...] | None = None,
) -> SemanticPlanCandidate:
    """Parse strict wire-v4 JSON into the accepted semantic candidate model."""

    if not isinstance(request, AgentRequest):
        raise TypeError("`request` must be an AgentRequest.")
    if not isinstance(registry, ToolRegistry):
        raise TypeError("`registry` must be a ToolRegistry.")
    payload = _parse_json_response(
        response, tree_limit_stage=PlanningDiagnosticStage.PARSE
    )
    _require_fields(
        payload,
        required=frozenset({"schema_version", "decision"}),
        context="Wire-v4 response",
    )
    version = payload["schema_version"]
    if type(version) is not int or version != SEMANTIC_WIRE_SCHEMA_VERSION:
        raise _invalid_output(
            f"Wire-v4 response uses unsupported schema version {version!r}."
        )
    decision = payload["decision"]
    if not isinstance(decision, dict):
        raise _invalid_output("Wire-v4 response `decision` must be an object.")
    kind = decision.get("kind")
    if kind == "unsupported":
        _require_fields(
            decision,
            required=frozenset({"kind", "reason"}),
            context="Wire-v4 unsupported decision",
        )
        reason = _bounded_string(
            decision["reason"],
            field_name="Wire-v4 unsupported reason",
            maximum=_MAX_REASON_LENGTH,
        )
        raise PlannerError(
            "UNSUPPORTED_REQUEST",
            reason,
            category=ErrorCategory.USER_INPUT_ERROR,
        )
    if kind != "plan":
        raise _invalid_output(
            "Wire-v4 decision kind must be 'plan' or 'unsupported'."
        )
    from .active_context import current_context
    active = current_context()
    products = active and 'product_uses' in active.task
    _require_fields(
        decision,
        required=frozenset({'kind', 'steps', 'products', 'retain'} if products else {'kind', 'steps'}),
        context="Wire-v4 plan decision",
    )
    candidate = _parse_steps(
        decision["steps"], request=request, registry=registry, visible_tool_names=visible_tool_names
    )
    if not products:
        return candidate
    from .registry import scientific_products
    try:
        if not isinstance(decision['products'], list) or not decision['products'] or not isinstance(decision['retain'], list):
            raise ValueError
        planned = []
        tools = {s.step_id: registry.get(s.tool_name) for s in candidate.steps}
        for row in decision['products']:
            if not isinstance(row, dict) or not isinstance(row.get('use'), list):
                raise ValueError
            product = PlannedProduct(**dict(row, use=tuple(row['use'])))
            if product.product not in scientific_products(tools[product.step_id]):
                raise ValueError
            planned.append(product)
        if not set(decision['retain']) <= {r['name'] for r in active.task['retainable']}:
            raise ValueError
        if {use for p in planned for use in p.use} != set(active.task['product_uses']):
            raise ValueError
        return SemanticPlanCandidate(candidate.steps, tuple(planned), tuple(decision['retain']))
    except (KeyError, ValueError, TypeError) as exc:
        raise _invalid_output('Invalid planned scientific products or retained results.') from exc


__all__ = [
    "SEMANTIC_WIRE_MAX_CONTROL_DEPENDENCIES_PER_STEP",
    "SEMANTIC_WIRE_MAX_SOURCES_PER_STEP",
    "SEMANTIC_WIRE_SCHEMA_VERSION",
    "build_semantic_wire_v4_schema",
    "parse_semantic_wire_v4",
]
