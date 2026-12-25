"""Registry-driven semantic planning catalog and prompt."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

from agent.schemas import AgentRequest, ErrorCategory, JsonValue

from .planner import PlannerError
from agent.schemas.orchestration import _serialize, freeze_json_mapping
from .registry import ToolRegistry, ToolSpec
from .semantic_wire_v4 import (
    SEMANTIC_WIRE_SCHEMA_VERSION,
    _visible_tool_names,
)

if TYPE_CHECKING:
    from .planning_recovery import PlanningRepairContext


SEMANTIC_PLANNING_CATALOG_VERSION = 2
SEMANTIC_PLANNING_PROMPT_VERSION = 2
_SEMANTIC_REPAIR_CORRECTIONS = {
    "malformed_json": "regenerate_strict_wire_v4_json",
    "response_not_text": "regenerate_strict_wire_v4_json",
    "wire_schema_invalid": "regenerate_valid_wire_v4_structure",
    "unknown_tool": "select_offered_tool",
    "unknown_target_port": "select_authorized_target_port",
    "duplicate_target_source": "select_one_source_for_target_port",
    "unknown_request_source": "select_available_request_source",
    "unauthorized_request_source": "select_authorized_request_source",
    "unused_request_source": "bind_the_named_supplied_input_to_its_authorized_consumer_instead_of_an_alternative_source",
    "ambiguous_request_source": "select_request_source_explicitly",
    "ambiguous_target_source": "select_one_semantic_source_explicitly",
    "ambiguous_optional_input_scope": "select_optional_source_scope_explicitly",
    "incomplete_request_bundle": "select_complete_request_source_bundle",
    "missing_semantic_source": "select_required_semantic_source",
    "producer_channel_incompatible": "select_compatible_producer_channel",
    "ambiguous_source_port": "select_source_port_explicitly",
    "unknown_producer_step": "select_existing_producer_step",
    "branch_lineage_mismatch": "select_producer_with_required_lineage",
    "branch_lineage_conflict": "select_consistent_branch_lineage",
    "invalid_semantic_graph": "produce_acyclic_semantic_dag",
}


def _catalog_error(message: str) -> PlannerError:
    return PlannerError(
        "PLANNER_CATALOG_INVALID",
        message,
        category=ErrorCategory.INTERNAL_AGENT_ERROR,
    )


def _safe_registered_value(value: object) -> JsonValue:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, Path):
        return "registered_tool_default"
    if isinstance(value, (list, tuple)):
        return tuple(_safe_registered_value(item) for item in value)
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise _catalog_error(
                "Registered planning metadata contains a non-string mapping key."
            )
        return {
            key: _safe_registered_value(value[key])
            for key in sorted(value)
        }
    raise _catalog_error(
        "Registered planning metadata cannot be represented safely."
    )


def parameter_description(tool, name, spec):
    """Shared scientific description. Absence of a default differs from a null default."""
    planning = spec.planning
    row = dict(description=planning.description, types=[t.__name__ for t in spec.accepted_types],
               required=name in tool.required_arguments)
    if type(None) in spec.accepted_types:
        row['nullable'] = True
    if planning.default_when_omitted is not inspect.Parameter.empty:
        if planning.default_when_omitted == 'registered_tool_default':
            row['native_default'] = 'Managed path'
        else:
            row['default_when_omitted'] = _safe_registered_value(planning.default_when_omitted)
    if planning.conditional_note:
        row['condition'] = planning.conditional_note
    from .native_parameters import is_exact_string_argument, is_json_object_argument
    if planning.planner_choice:
        row.update(planner_choice=True, choices=list(spec.choices))
    if name == 'function_name' and planning.planner_choice:
        row['native_scope'] = True
    if tool.accepts_value(name):
        row['model_value'] = True
    if spec.accepted_types == (bool,):
        row['boolean'] = True
    if planning.conversational_count:
        row['count'] = True
    if planning.conversational_percentage:
        row['accepts_percentage'] = True
    if planning.conversational_choice:
        row['choices'] = [value for value in spec.choices if value is not None]
    elif is_json_object_argument(spec):
        row['json_object'] = True
        if planning.conversational_members and not tool.native_functions:
            row['members'] = dict(planning.conversational_members)
        if planning.conversational_member_pattern is not None:
            row['member_pattern'] = planning.conversational_member_pattern
    elif is_exact_string_argument(spec):
        if list in spec.accepted_types:
            row['ordered_list'] = True
        if planning.selection_options:
            row['selection_options'] = list(planning.selection_options)
        row.update(exact_string=True, provenance_role=(planning.provenance_role.value if planning.provenance_role is not None else None))
        if planning.observation_source in tool.source_input_types:
            row['observation_source'] = planning.observation_source
            row['observation_axis'] = planning.observation_axis
    return row


def capability_overview(tool):
    return {"description": tool.planning.description}


INSPECT_INSTRUCTION = (
    'Select the candidate tools needed for the task. If additional information is needed, '
    'inspect_capabilities retrieves the requested definitions. Use function=null for a whole tool '
    'or name a specific native function. Request together what you need for the next decision.')


def inspection_schema(tool, objects=(), *, operations=()):
    def record(**properties):
        return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)
    item = record(tool=tool, function={'anyOf': [{'type':'string'}, {'type':'null'}]})
    if objects or operations:
        variants = [item]
        if objects:
            variants.append(record(object=dict(type='string', enum=list(objects))))
        if operations:
            variants.append(record(operation=dict(type='string', enum=list(operations))))
        item = dict(anyOf=variants)
    return record(kind=dict(type='string', enum=['inspect_capabilities']),
                  requests=dict(type='array', minItems=1, items=item))


def inspection_request(response, registry, offered, selections, *, version, objects=None):
    """An information request grants no execution or input authority."""
    if not isinstance(response, str) or 'inspect_capabilities' not in response:
        return False
    from .llm_planner import _parse_json_response
    try:
        envelope = _parse_json_response(response)
    except PlannerError as exc:
        raise ValueError('Invalid capability request.') from exc
    decision = envelope.get('decision')
    if not isinstance(decision, dict) or decision.get('kind') != 'inspect_capabilities':
        return False
    rows = decision.get('requests')
    if (set(envelope) - {version, 'decision', 'language'} or type(envelope.get(version)) is not int
            or envelope[version] != (4 if version == 'schema_version' else 1)
            or set(decision) != {'kind', 'requests'} or not isinstance(rows, list)):
        raise ValueError('Invalid capability request.')
    if not rows:
        raise ValueError('Select at least one tool.')
    selections.clear()
    for row in rows:
        if objects is not None and isinstance(row, dict) and set(row) == {'operation'}:
            if not isinstance(row['operation'], str):
                raise ValueError('Invalid operation ID.')
            objects.append(row)
            continue
        if objects is not None and isinstance(row, dict) and set(row) == {'object'}:
            if not isinstance(row['object'], str):
                raise ValueError('Invalid object handle.')
            objects.append(row['object'])
            continue
        if not isinstance(row, dict) or set(row) != {'tool', 'function'}:
            raise ValueError('Invalid capability selection.')
        name, fn = row['tool'], row['function']
        if not isinstance(name, str) or name not in offered:
            raise ValueError('Unoffered capability.')
        if fn is None:
            selections[name] = None
        elif not isinstance(fn, str) or not registry.get(name).native_functions or fn not in registry.get(name).native_functions.functions:
            raise ValueError('Unknown native function.')
        elif selections.setdefault(name, set()) is not None:
            selections[name].add(fn)
    return True


def _planning_detail(tool: ToolSpec):
    """Immutable scientific facts only. The request supplies eligible bindings later."""
    inputs, parameters, outputs = {}, {}, {}
    for name, port in tool.input_ports.items():
        field = port.members[0].field_name
        argument = tool.required_arguments.get(field) or tool.optional_arguments[field]
        planning = argument.planning
        row = {}
        if port.required:
            row['required'] = True
        if len(port.members) == 1 and tool.accepts_value(field):
            row.update(parameter_description(tool, field, argument))
            parameters[name] = row
        elif name in tool.source_input_types or port.accepted_upstream_types or len(port.members) > 1:
            if name in tool.source_encodings:
                row['formats'] = tool.source_encodings[name]
            if port.required_lineage:
                row['lineage'] = port.required_lineage.value
            if port.minimum_items:
                row.update(ordered=True, minimum=port.minimum_items)
            if planning and not row.get('formats'):
                row['description'] = planning.description
            inputs[name] = row
        elif planning and (planning.scientific_parameter or planning.planner_choice or argument.choices):
            row.update(parameter_description(tool, field, argument))
            if argument.choices and 'choices' not in row:
                row['choices'] = argument.choices
            parameters[name] = row
        elif port.required and field in tool.application_inputs:
            inputs[name] = row
        else:
            continue
        if field in tool.application_inputs:
            row['prepared'] = True
    for port in tool.semantic_planning.producer_ports:
        if not port.selectable:
            continue
        row = dict(type=port.semantic_type)
        metadata = tool.result_contract.planning_fields.get(port.product_field)
        if metadata:
            row['description'] = metadata.description
        if port.lineage_from_port:
            row['inherits'] = port.lineage_from_port
        if port.multiple_sources:
            row['combined'] = True
        if port.companion:
            row['companion'] = port.companion
        outputs[port.name] = row
    detail = dict(purpose=tool.planning.description, inputs=inputs, outputs=outputs, parameters=parameters)
    detail['products'] = tuple(tool.products)
    if tool.collection_port:
        detail['collection_members'] = dict(name=tool.collection_port.name, type=tool.collection_port.semantic_type,
                                            available_after_execution=True)
    if tool.planning.conditional_notes:
        detail['conditions'] = tool.planning.conditional_notes
    if not tool.native_functions:
        # Merge owner facts into their named operands and results. Private
        # adapter fields and producer routing are not part of discovery.
        facts = tool.selected_scientific_contract({}).projection()
        for section in ('inputs', 'outputs'):
            for name, properties in facts.pop(section, {}).items():
                if name in detail[section]:
                    detail[section][name].update(properties)
                elif section == 'outputs' and tool.collection_port and name == tool.collection_port.name:
                    detail['collection_members'].update(properties)
                elif section == 'outputs':
                    detail.setdefault('observations', {})[name] = properties
        if facts.get('parameters'):
            detail['requirements'] = facts.pop('parameters')
        detail.update(facts)
    return freeze_json_mapping(detail, 'capability')


def build_semantic_planning_catalog(
    request: AgentRequest, registry: ToolRegistry, *, visible_tool_names: tuple[str, ...] | None = None,
) -> Mapping[str, JsonValue]:
    """Project fresh offered selectors over shared, immutable definitions."""
    if not isinstance(request, AgentRequest):
        raise TypeError("request must be an AgentRequest.")
    return _catalog(registry, _visible_tool_names(registry, visible_tool_names), request.inputs)


def _catalog(registry, names, inputs, *, functions=None):
    tools = {}
    for name in names:
        tool = registry.get(name)
        detail = tools[name] = _serialize(tool.planning_detail)
        native = tool.native_functions
        if native:
            selected = (functions or {}).get(name) or native.functions
            detail['keyword_semantics'] = (
                'Omission leaves the native default or conditional behavior in effect. '
                'Explicit null is a supplied value. Unknown types or defaults do not imply optionality.')
            detail['functions'] = {}
            for function in sorted(selected):
                arguments = {'function_name': function}
                row = detail['functions'][function] = dict(
                    available_ports=[p.name for p in tool.available_ports(arguments)],
                    **_serialize(tool.selected_scientific_contract(arguments).projection()))
                parameters = tool.native_parameters(function)
                for parameter in parameters.values():
                    parameter.pop('editor_types', None)
                row['parameters_by_name'] = _serialize(parameters)
        if inputs:
            for port in tool.input_ports.values():
                for key, source in port.offers(inputs).items():
                    section = detail['parameters'] if port.name in detail['parameters'] else detail['inputs']
                    row = section.setdefault(port.name, {})
                    offer = dict(input=tool.source_label(port.name, key))
                    if not port.minimum_items and source.lineage:
                        offer['lineage'] = source.lineage.value
                    row.setdefault('supplied', []).append(offer)
    return dict(semantic_catalog_version=SEMANTIC_PLANNING_CATALOG_VERSION,
                tools=tools)


def capability_details(registry, selections, inputs=None):
    """Retrieve only the selected tools and optional named function subsets."""
    for name, functions in selections.items():
        if name not in registry.planning_names:
            raise ValueError('Unoffered tool.')
        native = registry.get(name).native_functions
        if functions is not None and (not functions or not native or not set(functions) <= native.functions.keys()):
            raise ValueError('Unoffered function.')
    return _catalog(registry, selections, inputs or {}, functions=selections)


def build_semantic_planning_prompt(
    request: AgentRequest,
    registry: ToolRegistry,
    *,
    visible_tool_names: tuple[str, ...] | None = None,
    selections=None,
    repair_context: PlanningRepairContext | None = None,
    failover_context: PlanningRepairContext | None = None,
) -> str:
    """Build deterministic semantic planning context without executable values."""

    if repair_context is not None and failover_context is not None:
        raise ValueError("Semantic prompt cannot contain repair and failover together.")

    names = _visible_tool_names(registry, visible_tool_names)
    from .active_context import current_context
    active = current_context()
    task = active.task if active else {}
    selected = selections or {name: None for name in task.get('candidates', ())}
    if not selected and task.get('tool') in names:
        selected = {task['tool']: None}
    if not selected and len(names) == 1:
        selected = {names[0]: None}
    if not set(selected) <= set(names):
        raise ValueError('Unavailable capability.')
    catalog = capability_details(registry, selected, request.inputs)
    if not selected:
        catalog['overview'] = {name: capability_overview(registry.get(name)) for name in names}
    payload = {
        "semantic_prompt_version": SEMANTIC_PLANNING_PROMPT_VERSION,
        "instructions": (
            INSPECT_INSTRUCTION,
            'Plan the complete scientific objective using the offered tools. Respect explicit methods, '
            'function scopes and exclusions. Include necessary prerequisites and reuse compatible results. '
            'Do not execute future objectives. Separate deferred presentation from scientific work.',
            'Read input and output properties on the selected tool or function. False means absent. Missing facts are unknown. '
            'An H5AD alone does not establish a feature matrix. Native function outputs describe omitted kwargs. '
            'Check conditional changes before connecting products.',
            'Connect compatible outputs to input roles, preserving branch lineage and an acyclic graph. '
            'Specify source_port for ambiguous producers. Control dependencies express ordering only. '
            'Repeat an ordered target in scientific order, once per member. Use each exact supplied source handle in its intended position among previous results and step outputs.',
            'Use each applicable supplied input at its offered target. A function-named input belongs to that function. Current offers override earlier absence. '
            'Preserve explicitly scoped values. Bind registered_choice only on planner_choice parameters from their '
            'choices without a supplied value. Supply a scalar value only for model_value parameters. '
            'Separate model choices from researcher declarations. Never invent source identities or '
            'change supplied settings. Omit optional parameters for requested defaults. '
            'default_when_omitted describes the registered call, including null delegation to native software.',
            'Select shared objects by id at input_port using input. Their listed companions travel together. '
            'Use an installed resource id as a value at its declared argument. Respect required model dependencies. '
            'Omit unresolved inputs so Agent can ask for them. '
            'Never invent a selection. A missing declaration alone does not make science unsupported. '
            'Return unsupported for absent capabilities, incompatible science or no legitimate plan. '
            'Respect task.unfulfilled and never silently drop other requested work.',
        ),
        "user_request": request.prompt,
        "catalog": catalog,
        "wire_v4": {
            "schema_version": SEMANTIC_WIRE_SCHEMA_VERSION,
            "decisions": ("plan", "unsupported", "inspect_capabilities"),
            "step_fields": (
                "step_id",
                "tool",
                "sources",
                "control_dependencies",
            ),
            "source_fields": ("target", "source"),
            "source_kinds": {
                "input": ("kind", "input"),
                "registered_choice": ("kind", "choice"),
                "value": ("kind", "value"),
                "json": ("kind", "json"),
                "review": ("kind", "member"),
                "step": ("kind", "step"),
                "step_port": ("kind", "step", "source_port"),
            },
        },
    }
    if active is not None:
        payload['research_context'] = active.public_research_context()
        visible_task = payload['research_context']['task']
        visible_task.pop('candidates', None)
        if 'product_uses' in active.task:
            payload['products'] = {}
            for name, definition in catalog['tools'].items():
                choices = definition.pop('products')
                entry = payload['products'][name] = dict(choices=choices)
                tool = registry.get(name)
                if tool.scientific_delivery and tool.scientific_delivery.complete_output:
                    field, label = tool.scientific_delivery.complete_output
                    entry.update(complete=next(k for k,v in tool.products.items() if v == field), description=label)
            payload['instructions'] += (
                'Plan products alongside steps. Select the ordinary complete scientific product where offered, '
                'each independently valuable product even when consumed later, and explicit intermediate requests. '
                'Omit internal working data. Use products[tool].choices for the exact producer '
                'step_id and function. Give each a unique nonblank scientific name in the researcher’s language, '
                'distinguishing inputs and settings. Use the dataset for new coordinate layouts and annotated labels. '
                'Assign each task.product_uses role to the requested product once '
                '(visualization_coordinates can cover multiple requested layouts), use=[] otherwise. '
                'Select at least one product for a new plan. Edits keep existing products unless changed.',)
        if active.parameter_utterance is not None:
            payload['wire_v4']['source_kinds']['parameter_quote'] = ('kind', 'literal', 'evidence')
            payload['instructions'] += (
                'Assign every argument directly to its operation. For lists and keyword maps use kind=json '
                'with a JSON encoded string in json. Use kind=review with member=null for a parameter the user '
                'wants to enter, or with member naming the individual native keyword. Do not choose a file or '
                'resource just because one is offered. For PT holdouts keep the measured cells and set held_out_genes. '
                'Only explicit population filtering uses a subset operation. Ask about ambiguous scientific intent. '
                'Respect task.requested_implementation when present. The tool hint alone does not require a package. '
                'For an explicit number or exact string without a supplied input, '
                'use the offered parameter_quote on the operation and target port it describes. Copy the exact text or numeric token including '
                'any percentage sign as literal and a verbatim clause containing it as evidence. Use separate quotes for '
                'independently scoped parameters. Technique, comparison and scope must follow the request. Omit unresolved '
                'values and native defaults. Never supply a number inferred from a step label, metadata, prior result or example. '
                'If a separately stated current value genuinely contradicts an already supplied value for the same operation, '
                'quote the conflicting value for confirmation.',)
        if active.task.get('structured_parameters'):
            payload['instructions'] += ('Use the operation IDs and functions in task.structured_parameters. '
                'The researcher supplied these arguments directly. Leave their values to the application.',)
        if active.task.get('current_task'):
            payload['wire_v4']['decisions'] = ('edit', 'unsupported', 'inspect_capabilities')
            payload['instructions'] += (
                'Return kind=edit. steps adds only new operations with fresh IDs. changes sets only named '
                'argument sources. On kwargs use kind=keywords with a JSON map in json to change only the named keys. '
                'Use kind=json to replace the whole map, including when withdrawing a key. '
                'A change to a failed or cancelled operation explicitly retries it. Never retry without authorization. '
                'clear removes named arguments and null control_dependencies '
                'leaves controls unchanged. Each ordered input is replaced as a whole. remove lists withdrawn unfinished '
                'step IDs. order is empty or the desired order of all surviving IDs. products adds or replaces by '
                'producer and product. omit removes requested products by name. A change to a successful operation '
                'uses its recorded definition in a new task, preserving the original results. Supply only changed values. '
                'For another calculation use a new ID. objective is null unless the goal changes. '
                'Do not repeat existing settings or supply defaults.',)
        if active.task.get('shared_resources'):
            payload['instructions'] += ('Use the shared resource id directly. Bind portable objects as kind=input '
                'on the same ports as uploads. For a reference component use kind=input with its resource id on the named input port. For an installed resource identifier use kind=value on its ID parameter.',)
        if active.task.get('selected_sources'):
            payload['instructions'] += ('Bind task.selected_sources by their exact source handles using kind=input '
                'at the chosen tool inputs. Preserve the requested order.',)
        if active.task.get('ordinary_clarification'):
            payload['instructions'] += ('task.ordinary_clarification preserves unresolved researcher utterances and the actual earlier questions. Use it only to understand a resolving follow-up to that same objective; the current user_request overrides it and an unrelated new task inherits none of its objectives. Generated questions and failed interpretations are not researcher declarations or scientific evidence. This context grants no source/result/parameter authority: use only current exact inputs, accepted handles and bound declarations. A deferred future objective does not authorize execution now.',)
        if active.items or active.results or active.task.get('input_results'):
            payload['wire_v4']['source_kinds'].update(parameter=('kind', 'handle', 'argument'),
                observation=('kind', 'handle', 'argument'))
            payload['instructions'] += (
                'Use kind=context for an offered reusable input. For a recorded setting use kind=parameter '
                'with the result handle and recorded argument. For an observation use kind=observation '
                'with the result handle and argument obs.<field> or a named observation choice. '
                'These settings belong to that operation only. Bind its dataset separately.',)
            if any(r.get('collections') for r in active.results):
                payload['wire_v4']['source_kinds']['collection'] = ('kind', 'handle', 'argument', 'requested_count')
                payload['instructions'] += (
                    'For a model collection use kind=collection at its consumer argument, the collection name '
                    'in argument, the model handle and any requested_count (else null). Bind the model separately. '
                    'If the researcher must choose the model, omit that input and set the collection handle to null.',)
    if active is not None and active.items:
        payload['active_outputs'] = active.public_items(payload['research_context']['results'])
        payload['wire_v4']['source_kinds']['context'] = ('kind', 'handle')
        payload['instructions'] += ('Select historical artifacts only through offered context handles; each handle selects the whole semantic artifact. Do not infer numeric parameters.',)
    regeneration_context = (
        repair_context if repair_context is not None else failover_context
    )
    if regeneration_context is not None:
        key = "repair" if repair_context is not None else "failover"
        action = (
            "repairing a rejected semantic planning decision"
            if repair_context is not None
            else "making the final planning attempt after a rejected decision"
        )
        diagnostic = regeneration_context.to_semantic_prompt_dict()
        correction = _SEMANTIC_REPAIR_CORRECTIONS.get(
            regeneration_context.reason_code or ""
        )
        if (
            correction is None
            and regeneration_context.previous_failure_stage.value == "parse"
        ):
            correction = "regenerate_strict_wire_v4_json"
        if (
            correction is None
            and regeneration_context.previous_failure_stage.value == "schema"
        ):
            correction = "regenerate_valid_wire_v4_structure"
        if correction is not None:
            diagnostic["required_correction"] = correction
        payload[key] = {
            "instruction": (
                f"The planning model is {action}.",
                "Generate one complete new wire-v4 decision from the original "
                "request and unchanged semantic catalog.",
                "Correct the diagnosed semantic constraint; do not patch, quote, "
                "or reproduce the previous response.",
                "Use only semantic ports and source selectors exposed by the "
                "catalog; never emit executor bindings or literal values.",
            ),
            "diagnostic": diagnostic,
        }
    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


__all__ = [
    "SEMANTIC_PLANNING_CATALOG_VERSION",
    "SEMANTIC_PLANNING_PROMPT_VERSION",
    "build_semantic_planning_catalog",
    "build_semantic_planning_prompt",
]
