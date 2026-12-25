"""Transport for named operations. Resolve references at binding time."""

from __future__ import annotations

from typing import Mapping
from dataclasses import dataclass

from agent.schemas import AgentRequest, ErrorCategory, JsonValue

from .llm_planner import (
    _nonempty_string,
    _invalid_output,
    _parse_json_response,
    _require_fields,
)
from .planner import PlannerError
from .planning_diagnostics import PlanningDiagnosticStage
from .registry import ToolRegistry
from .semantic_compiler import (
    SemanticContextSource, SemanticResultValue,
    SemanticRegisteredChoiceSource,
    SemanticPlanCandidate,
    PlannedProduct,
    SemanticPlanStep,
    SemanticQuotedParameter, SemanticValue, SemanticSourceSelection,
    SemanticRequestInputSource,
    SemanticStepOutputSource,
)


SEMANTIC_WIRE_SCHEMA_VERSION = 4


def _closed_object_schema(
    properties: Mapping[str, JsonValue],
) -> Mapping[str, JsonValue]:
    return {
        "type": "object",
        "properties": properties,
        "required": tuple(properties),
        "additionalProperties": False,
    }


def _planner_visible_tool_names(registry: ToolRegistry) -> tuple[str, ...]:
    if not isinstance(registry, ToolRegistry):
        raise TypeError("`registry` must be a ToolRegistry.")
    tool_names = registry.planning_names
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
) -> Mapping[str, JsonValue]:
    """Build one deterministic provider-compatible schema without input values."""

    if not isinstance(request, AgentRequest):
        raise TypeError("`request` must be an AgentRequest.")
    _visible_tool_names(registry, visible_tool_names)
    from .active_context import current_context
    active = current_context()
    text = {"type": "string"}
    def source(kind, *keys):
        return _closed_object_schema(dict(kind={"type": "string", "enum": [kind]}, **{key: text for key in keys}))

    sources = [source("step", "step"),
               source("step_port", "step", "source_port"), source("registered_choice", "choice")]
    sources.append(_closed_object_schema(dict(kind={'type':'string', 'enum': ['value']}, value={
        'anyOf': [dict(type=t) for t in ('number', 'boolean', 'string', 'null')]})))
    sources.append(source('json', 'json'))
    sources.append(_closed_object_schema(dict(kind={'type':'string','enum':['review']},
        member={'anyOf':[text, {'type':'null'}]})))
    if request.inputs or active and (active.files or active.resources):
        sources.append(source("input", "input"))
    if active and active.items:
        sources.append(source("context", "handle"))
    if active and active.results:
        sources.extend(source(kind, 'handle', 'argument') for kind in ('parameter', 'observation'))
        if any(r.get('collections') for r in active.results):
            sources.append(_closed_object_schema(dict(kind={'enum': ['collection'], 'type':'string'},
                handle={'anyOf': [text, {'type':'null'}]}, argument=text,
                requested_count={'anyOf':[{'type':'integer','minimum':1}, {'type':'null'}]})))
    if active and active.parameter_utterance:
        sources.append(source("parameter_quote", "literal", "evidence"))
    operand = _closed_object_schema(dict(target=text, source={"anyOf": sources}))
    definitions = {"step": _closed_object_schema(dict(
        step_id=text, tool=text, sources=dict(type="array", items=operand),
        control_dependencies={"$ref": "#/$defs/d"}))}
    definitions["d"] = {"type":"array","items":{"type":"string"}}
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
        definitions['plan_decision'] = _closed_object_schema(dict(
            definitions['plan_decision']['properties'],
            products=dict(type='array', minItems=1, items=product)))
        if active.task.get('current_task'):
            names = dict(type='array', items=text)
            edit_operand = _closed_object_schema(dict(target=text,
                source={'anyOf': [*sources, source('keywords', 'json')]}))
            edit = _closed_object_schema(dict(step_id=text, sources=dict(type='array', items=edit_operand),
                clear=names, control_dependencies={'anyOf':[names, {'type':'null'}]}))
            definitions['plan_decision'] = _closed_object_schema(dict(
                kind={'type':'string','enum':['edit']}, objective={'anyOf':[text, {'type':'null'}]},
                steps=dict(type='array',items={'$ref':'#/$defs/step'}), changes=dict(type='array',items=edit),
                remove=names, order=names, products=dict(type='array',items=product), omit=names))
    definitions["unsupported_decision"] = _closed_object_schema(
        {
            "kind": {"type": "string", "enum": ("unsupported",)},
            "reason": {"type": "string"},
        }
    )
    from .semantic_prompt import inspection_schema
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
                        inspection_schema(text),
                    )
                },
            }
        )
    )
    root["$defs"] = definitions
    return root


@dataclass(frozen=True)
class KeywordEdit:
    target_port: str
    value: dict


def _parse_source(
    raw_source: object,
    *,
    tool,
    request: AgentRequest,
    context: str,
    step_index: int,
    step_id: str,
    editing=False,
) -> SemanticSourceSelection | KeywordEdit:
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
    target = _nonempty_string(raw_source.get('target'), field_name=f'{context}.target')
    if target not in tool.input_ports:
        raise _invalid_output('Unknown argument for selected tool.', code='UNKNOWN_TARGET_PORT',
            stage=PlanningDiagnosticStage.ARGUMENT_BINDING, reason_code='unknown_target_port',
            diagnostic_fields=dict(step_index=step_index, step_id=step_id, tool_name=tool.name, target_port=target))
    if raw_source.get('kind') == 'input':
        port = tool.input_ports[target]
        label = _nonempty_string(raw_source.get('input'), field_name=f'{context}.input')
        from .active_context import current_context
        active = current_context()
        if (port.minimum_items and port.ordered_value(request.inputs, label) is not None
                or active and ((label in active.files or label.startswith('source.')) and target in tool.source_input_types
                or label in active.resources)):
            _require_fields(raw_source, required=frozenset({'kind','target','input'}), context=context)
            return SemanticRequestInputSource(target, label)
        offer = tool.source_offers[target].get(label)
        if offer is not None:
            raw_source = dict(raw_source, input=offer.selector)
        elif label in tool.function_inputs:
            raise _invalid_output('Unknown function input.')
    kind = raw_source.get("kind")
    if kind in ('parameter', 'observation', 'collection'):
        from .active_context import current_context
        active = current_context()
        fields = {'kind', 'target', 'handle', 'argument'}
        if kind == 'collection':
            fields.add('requested_count')
        _require_fields(raw_source, required=frozenset(fields), context=context)
        handle, count = raw_source['handle'], raw_source.get('requested_count')
        if not active or not (kind == 'collection' and handle is None or
                              any(row['handle'] == handle for row in active.results)):
            raise _invalid_output('Unoffered historical result.')
        if count is not None and (type(count) is not int or count < 1):
            raise _invalid_output('Invalid collection count.')
        return SemanticResultValue(target, kind, handle,
            _nonempty_string(raw_source['argument'], field_name='argument'), count)
    if kind == 'review':
        from .semantic_compiler import SemanticReview
        _require_fields(raw_source, required=frozenset({'kind','target','member'}), context=context)
        return SemanticReview(target, raw_source['member'])
    if kind == 'json' or editing and kind == 'keywords':
        _require_fields(raw_source, required=frozenset({'kind','target','json'}), context=context)
        import json
        value = json.loads(raw_source['json'])
        if kind == 'keywords':
            if target != 'kwargs' or not isinstance(value, dict):
                raise _invalid_output('Keyword changes require a map on kwargs.')
            return KeywordEdit(target, value)
        return SemanticValue(target, value)
    if kind == 'value':
        _require_fields(raw_source, required=frozenset({'kind','target','value'}), context=context)
        return SemanticValue(target, raw_source['value'])
    if kind == 'parameter_quote':
        _require_fields(raw_source, required=frozenset({'kind', 'target', 'literal', 'evidence'}), context=context)
        return SemanticQuotedParameter(
            _nonempty_string(raw_source['target'], field_name=f'{context}.target'),
            _nonempty_string(raw_source['literal'], field_name=f'{context}.literal'),
            _nonempty_string(raw_source['evidence'], field_name=f'{context}.evidence'))
    if kind == 'registered_choice':
        _require_fields(raw_source, required=frozenset({'kind','target','choice'}), context=context)
        return SemanticRegisteredChoiceSource(
            _nonempty_string(raw_source['target'], field_name=f'{context}.target'),
            _nonempty_string(raw_source['choice'], field_name=f'{context}.choice'))
    if kind == 'context':
        _require_fields(raw_source, required=frozenset({'kind', 'target', 'handle'}), context=context)
        from .active_context import current_context
        active = current_context()
        handle = _nonempty_string(raw_source['handle'], field_name=f'{context}.handle')
        if active is None or handle not in {i.handle for i in active.items} | set(active.task.get('input_results', ())):
            raise _invalid_output('Unknown or unoffered historical context handle.')
        return SemanticContextSource(_nonempty_string(raw_source['target'], field_name=f'{context}.target'), handle)
    if kind == "input":
        _require_fields(
            raw_source,
            required=frozenset({"kind", "target", "input"}),
            context=context,
        )
        input_name = _nonempty_string(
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
            _nonempty_string(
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
            _nonempty_string(
                raw_source["target"], field_name=f"{context}.target"
            ),
            _nonempty_string(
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
            _nonempty_string(
                raw_source["target"], field_name=f"{context}.target"
            ),
            _nonempty_string(
                raw_source["step"], field_name=f"{context}.step"
            ),
            _nonempty_string(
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
        step_id = _nonempty_string(
            raw_step["step_id"], field_name=f"{context}.step_id"
        )
        tool_name = _nonempty_string(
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
        tool = registry.get(tool_name)
        sources = tuple(
            _parse_source(
                source,
                tool=tool,
                request=request,
                context=f"{context}.sources[{source_index}]",
                step_index=step_index,
                step_id=step_id,
            )
            for source_index, source in enumerate(raw_sources)
        )

        raw_control = raw_step["control_dependencies"]
        if not isinstance(raw_control, list):
            raise _invalid_output(
                f"{context}.control_dependencies must be an array."
            )
        control_dependencies = tuple(
            _nonempty_string(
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
    payload = _parse_json_response(response)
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
        reason = _nonempty_string(
            decision["reason"],
            field_name="Wire-v4 unsupported reason",
        )
        raise PlannerError(
            "UNSUPPORTED_REQUEST",
            reason,
            category=ErrorCategory.USER_INPUT_ERROR,
        )
    from .active_context import current_context
    active = current_context()
    if active and active.task.get('current_task'):
        if kind != 'edit':
            raise _invalid_output('Modify the current task with an edit.')
        _require_fields(decision, required=frozenset(('kind','objective','steps','changes','remove','order','products','omit')),
                        context='Task edit')
        try:
            additions = _parse_steps(decision['steps'], request=request, registry=registry,
                visible_tool_names=visible_tool_names).steps if decision['steps'] else ()
            current = {op['step_id']: op['tool_name'] for op in active.task['current_task']['operations']}
            changes = []
            for index, row in enumerate(decision['changes']):
                _require_fields(row, required=frozenset(('step_id','sources','clear','control_dependencies')), context='Operation edit')
                step_id = row['step_id']
                tool = registry.get(current[step_id])
                changes.append(dict(row, sources=tuple(_parse_source(source, tool=tool, request=request,
                    context='Operation argument', step_index=index, step_id=step_id, editing=True) for source in row['sources'])))
            return dict(decision, steps=additions, changes=changes)
        except (KeyError, ValueError, TypeError) as exc:
            raise _invalid_output('Invalid operation edit.') from exc
    if kind != "plan":
        raise _invalid_output(
            "Wire-v4 decision kind must be 'plan' or 'unsupported'."
        )
    from .active_context import current_context
    active = current_context()
    products = active and 'product_uses' in active.task
    _require_fields(
        decision,
        required=frozenset({'kind', 'steps', 'products'} if products else {'kind', 'steps'}),
        context="Wire-v4 plan decision",
    )
    candidate = _parse_steps(
        decision["steps"], request=request, registry=registry, visible_tool_names=visible_tool_names
    )
    if not products:
        return candidate
    try:
        if not isinstance(decision['products'], list) or not decision['products']:
            raise ValueError
        planned = []
        for row in decision['products']:
            if not isinstance(row, dict) or not isinstance(row.get('use'), list):
                raise ValueError
            product = PlannedProduct(**dict(row, use=tuple(row['use'])))
            planned.append(product)
        if {use for p in planned for use in p.use} != set(active.task['product_uses']):
            raise ValueError
        return SemanticPlanCandidate(candidate.steps, tuple(planned))
    except (KeyError, ValueError, TypeError) as exc:
        raise _invalid_output('Invalid planned scientific products.') from exc


__all__ = [
    "SEMANTIC_WIRE_SCHEMA_VERSION",
    "build_semantic_wire_v4_schema",
    "parse_semantic_wire_v4",
]
