"""Registry-driven semantic planning catalog and prompt."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

from agent.schemas import AgentRequest, ErrorCategory, JsonValue

from .planner import PlannerError
from .registry import (
    ArgumentSpec,
    SemanticConsumerPortSpec,
    SemanticProducerPortSpec,
    ToolRegistry,
    ToolSpec,
)
from .semantic_wire_v4 import (
    SEMANTIC_WIRE_SCHEMA_VERSION,
    _planner_visible_tool_names,
    _visible_tool_names,
)

if TYPE_CHECKING:
    from .planning_recovery import PlanningRepairContext


SEMANTIC_PLANNING_CATALOG_VERSION = 1
SEMANTIC_PLANNING_PROMPT_VERSION = 1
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


def _json_type(value: JsonValue) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, Mapping):
        return "object"
    if isinstance(value, (list, tuple)):
        return "array"
    raise _catalog_error("A request input has no safe JSON type description.")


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


def _argument_for_port(
    tool: ToolSpec,
    port: SemanticConsumerPortSpec,
) -> ArgumentSpec | None:
    if len(port.members) != 1:
        return None
    field_name = port.members[0].field_name
    argument = tool.required_arguments.get(
        field_name, tool.optional_arguments.get(field_name)
    )
    if argument is None:
        raise _catalog_error(
            "Semantic planning metadata names an unknown tool argument."
        )
    return argument


def _port_guidance(
    tool: ToolSpec,
    port: SemanticConsumerPortSpec,
) -> tuple[JsonValue, ...] | None:
    argument = _argument_for_port(tool, port)
    if argument is None:
        return None
    planning = argument.planning
    return (
        planning.description if planning is not None else None,
        planning.scientific_parameter if planning is not None else False,
        tuple(
            _safe_registered_value(choice) for choice in argument.choices
        ),
        (
            _safe_registered_value(planning.default_when_omitted)
            if planning is not None
            and planning.default_when_omitted is not inspect.Parameter.empty
            else None
        ),
        planning.conditional_note if planning is not None else None,
    )


def _consumer_port_catalog(
    tool: ToolSpec,
    port: SemanticConsumerPortSpec,
    request: AgentRequest,
    deterministic_scoped_selectors: frozenset[str],
) -> tuple[JsonValue, ...]:
    available_sources: list[JsonValue] = []
    for source in sorted(port.request_sources, key=lambda item: item.selector):
        if not all(member.input_name in request.inputs for member in source.members):
            continue
        available_sources.append(
            (
                source.selector,
                source.lineage.value if source.lineage is not None else None,
            )
        )

    if not port.request_sources:
        request_source_mode = "not_allowed"
    elif not available_sources:
        request_source_mode = "none_available"
    elif (
        not port.required
        and len(available_sources) == 1
        and available_sources[0][0] in deterministic_scoped_selectors
        and not available_sources[0][0].startswith(tool.name + '__')
        and not port.accepted_upstream_types
    ):
        request_source_mode = "deterministic_scoped"
    elif not port.required:
        request_source_mode = "optional_explicit"
    elif len(available_sources) == 1:
        request_source_mode = "unique_available"
    else:
        request_source_mode = "explicit_choice_required"
    return (
        port.required,
        request_source_mode,
        tuple(available_sources),
        tuple(sorted(port.accepted_upstream_types)),
        (
            port.required_lineage.value
            if port.required_lineage is not None
            else None
        ),
        _port_guidance(tool, port),
    )


def _producer_port_catalog(
    port: SemanticProducerPortSpec,
) -> tuple[JsonValue, ...]:
    return (port.semantic_type, port.lineage_from_port)


def _tool_catalog(
    tool: ToolSpec,
    request: AgentRequest,
    deterministic_scoped_selectors: frozenset[str],
) -> tuple[JsonValue, ...]:
    semantic = tool.semantic_planning
    planning = tool.planning
    if semantic is None or planning is None:
        raise _catalog_error(
            "A planner-visible tool lacks semantic planning metadata."
        )
    return (
        planning.description,
        {
            port.name: _consumer_port_catalog(
                tool, port, request, deterministic_scoped_selectors
            )
            for port in sorted(semantic.consumer_ports, key=lambda item: item.name)
        },
        {
            port.name: _producer_port_catalog(port)
            for port in sorted(semantic.producer_ports, key=lambda item: item.name)
        },
        tuple(planning.conditional_notes),
    )


def build_semantic_planning_catalog(
    request: AgentRequest,
    registry: ToolRegistry,
    *, visible_tool_names: tuple[str, ...] | None = None,
) -> Mapping[str, JsonValue]:
    """Project registry semantic authority into request-specific LLM context."""

    if not isinstance(request, AgentRequest):
        raise TypeError("`request` must be an AgentRequest.")
    if not isinstance(registry, ToolRegistry):
        raise TypeError("`registry` must be a ToolRegistry.")
    tool_names = _planner_visible_tool_names(registry)
    visible_names = _visible_tool_names(registry, visible_tool_names)
    scoped_selector_destinations: dict[str, set[tuple[str, str]]] = {}
    for name in tool_names:
        semantic = registry.get(name).semantic_planning
        if semantic is None:
            continue
        for port in semantic.consumer_ports:
            execution_fields = {
                member.name: member.field_name for member in port.members
            }
            for source in port.request_sources:
                if any(
                    member.input_name != execution_fields[member.name]
                    for member in source.members
                ):
                    scoped_selector_destinations.setdefault(
                        source.selector, set()
                    ).add((name, port.name))
    deterministic_scoped_selectors = frozenset(
        selector
        for selector, destinations in scoped_selector_destinations.items()
        if len(destinations) == 1
    )
    return {
        "semantic_catalog_version": SEMANTIC_PLANNING_CATALOG_VERSION,
        "request_inputs": {
            name: _json_type(request.inputs[name])
            for name in sorted(request.inputs)
        },
        "catalog_format": {
            "tool": ("purpose", "input_ports", "output_ports", "constraints"),
            "input_port": (
                "required",
                "request_source_mode",
                "available_request_sources",
                "accepted_upstream_types",
                "required_lineage",
                "guidance",
            ),
            "request_source": ("input", "lineage"),
            "guidance": (
                "meaning",
                "scientific_parameter",
                "choices",
                "default_when_omitted",
                "constraint",
            ),
            "output_port": ("semantic_type", "lineage_from"),
            "function_io": "Inputs and outputs describe omitted kwargs; parameters describe conditional branches. An omitted property is unknown, not absent.",
        },
        "tools": {
            name: _tool_catalog(
                registry.get(name), request, deterministic_scoped_selectors
            )
            for name in visible_names
        },
        "scientific_contracts": {
            name: {
                'functions': {function: {
                    'available_ports':tuple(p.name for p in registry.get(name).semantic_planning.producer_ports
                        if not native.output_available or all(native.output_available({'function_name':function},m.field_name) for m in p.members)),
                    **registry.get(name).selected_scientific_contract({'function_name':function}).projection(),
                } for function,members in native.functions} if (native:=registry.get(name).native_functions) else {},
                **(registry.get(name).selected_scientific_contract({}).projection() if native is None else {}),
            } for name in visible_names
        },
    }


def build_semantic_planning_prompt(
    request: AgentRequest,
    registry: ToolRegistry,
    *,
    visible_tool_names: tuple[str, ...] | None = None,
    repair_context: PlanningRepairContext | None = None,
    failover_context: PlanningRepairContext | None = None,
) -> str:
    """Build deterministic semantic planning context without executable values."""

    if repair_context is not None and failover_context is not None:
        raise ValueError("Semantic prompt cannot contain repair and failover together.")

    catalog = build_semantic_planning_catalog(request, registry, visible_tool_names=visible_tool_names)
    # Lossless prompt-only labels; the public semantic catalog and compiler
    # retain their full mode names. No scientific guidance is omitted.
    mode_names = {
        'n': 'none_available', 'u': 'unique_available', 'x': 'not_allowed',
        'd': 'deterministic_scoped', 'o': 'optional_explicit',
        'c': 'explicit_choice_required',
    }
    mode_codes = {name: code for code, name in mode_names.items()}
    catalog['catalog_format']['request_source_mode'] = mode_names
    for tool in catalog['tools'].values():
        for name, port in tuple(tool[1].items()):
            guidance = port[5]
            if guidance is not None:
                guidance = list(guidance)
                while guidance and guidance[-1] is None: guidance.pop()
            compact = (port[0], mode_codes[port[1]], *port[2:5], guidance)
            tool[1][name] = (*compact[:4], guidance) if port[4] is None else compact
    catalog['catalog_format']['guidance_tail'] = 'Pad to 5 with null.'
    catalog['catalog_format']['input_lineage'] = 'Five-item input ports omit null required_lineage; guidance is last.'
    prepared_ports = {name: [port.name
        for port in registry.get(name).semantic_planning.consumer_ports
        if port.required and all(member.field_name in registry.get(name).application_inputs for member in port.members)]
        for name in catalog['tools'] if registry.get(name).application_inputs}
    catalog['application_prepared_ports'] = {name: ports for name, ports in prepared_ports.items() if ports}
    from ._catalog_compaction import share_catalog_values
    catalog['tools'], shared, names, marker = share_catalog_values(catalog['tools'])
    catalog['catalog_format']['catalog_reference'] = '{<catalog_ref_key>:i}=catalog_values[i]; catalog_keys maps keys to original names.'
    catalog['catalog_values'] = shared
    catalog['catalog_keys'] = names
    catalog['catalog_ref_key'] = marker
    registered_choices = {name: [p.name for p in registry.get(name).semantic_planning.consumer_ports
        if (a := _argument_for_port(registry.get(name), p)) is not None
        and a.planning is not None and a.planning.planner_choice]
        for name in catalog['tools']}
    payload = {
        'registered_choices': {k:v for k,v in registered_choices.items() if v},
        "semantic_prompt_version": SEMANTIC_PLANNING_PROMPT_VERSION,
        "instructions": (
            'Use catalog.scientific_contracts to compose actual requirements and outputs. False means known absent; omitted facts are not proof. An H5AD is not by itself a feature matrix. Never invent source facts.',
            'Plan the complete objective from Registry tools. Function-qualified sources fix each named native call and its kwargs. Add legitimate prerequisites unless excluded by the researcher. Chain dataset outputs to preserve dependencies and slots.',
            'Consider stated downstream research goals when selecting compatible methods and registered representation choices for the current task. A future goal does not authorize executing it now. Preserve explicit scientific preferences and omitted defaults of explicit native-function calls; never fabricate user parameters. Reuse compatible accepted upstream data for a later representation, with a distinct recorded native operation rather than relabelling measurements. Genuine unresolved scientific alternatives require clarification, not a fixed workflow or preference by integration order.',
            'Compose missing scientifically legitimate prerequisites for the goal. Reuse compatible existing results and qualified supplied groups. Do not ask the researcher to compute available prerequisites manually. registered_choices lists eligible tool/port names; their exact domains are in catalog input-port guidance.choices. Bind source={kind:registered_choice,choice:<offered value>} only there and only without a supplied user value. Select using the scientific source declarations and Registry method requirements; this is a recorded Planner choice, never a user instruction. Other absent optional values keep native defaults.',
            'The user_request retains the whole research objective. research_context.task separates requested non-computational delivery from science. Explanation, descriptive comparison and presentation are post-run responsibilities, not invented Registry tools. Delivery intentions marked deferred are not fulfilled by this plan. Do not classify supported science as unsupported solely because subsequent delivery is requested.',
            'catalog.request_inputs and each port\'s available_request_sources describe the inputs supplied for this current planning attempt. On prerequisite continuation, user_request preserves the original objective and may still say that a file has not been attached. That earlier absence does not override a currently offered input. Bind the current authorized source through its offered port; input presence does not establish scientific compatibility or allow an unoffered source.',
            'Missing essential scientific capabilities or incompatible inputs remain unsupported; never silently omit science or change the objective. Missing resolvable declarations use the existing prerequisite path. task.unfulfilled records the exact independently separable requirements excluded during interpretation and disclosed to the user; do not invent replacements or claim them fulfilled. Compose the entire remaining scientific objective. Other omissions require clarification or unsupported, never a hidden partial plan.',
            'Scientific parameters with default_when_omitted use that native default when omitted. When the researcher requests native defaults, omit optional registered choices and kwargs for that method, except for explicit settings. Use parameter_selection only on its registered clustering adaptations. Explicit declarations stay with their function/source scope; Planner choices do not become researcher declarations. Ask only for genuinely unresolved required scientific decisions, never internal paths, digests, output directories or run identities; Agent binds engineering values from exact sources.',
            'application_prepared_ports are materialized by Agent after selecting the scientific operation and exact sources. Omit those ports when no explicit source is offered; do not invent request inputs or ask the researcher for internal specifications. Annotation uses captured biological declarations and compatible installed reference components. Source and clustering remain explicit semantic selections.',
            'For joint EpiZoo-Evo select initialize_epizoo_joint_model with the partner feature dataset or BED. Bind a posttrained single-species model as anchor or specify its official reference_species. For joint posttrain_epizoo_model bind dataset to anchor cells and partner_dataset to partner cells. Extract each species separately using the same trained model. Bind both embeddings to compare_cross_species_cells and transfer_cross_species_cell_labels.',
            'For EpiZoo-Evo regulatory elements, bind an accepted post-trained joint model to extract_ccre_embeddings, then its output to analyze_ccre_evolution. Reuse accepted cCRE results. No cell embeddings, training or new mapping are needed. Macro-cCRE pairing consumes the regulatory landscape. When the pairing request leaves cluster choice open and there is no accepted landscape, first deliver that landscape so the researcher can select from its real clusters on continuation. If all clusters or actual IDs are explicitly requested, compose the pairing in the same plan. Never silently choose clusters or request optional annotation or homology without the corresponding scientific purpose. When cluster_refinement is requested for the new landscape, let the application review the accepted landscape before changing groups. If the researcher also explicitly requests pairing in all resulting groups, prepare the direct landscape-to-macro operation with clusters=all for deferred execution after their choice. Otherwise leave pairing that depends on the confirmation for later. The model never supplies arguments to merge_clusters.',
            'For initialize_epizoo_species_model select either the dataset or vocabulary source. Its target genome, pretrained EpiZoo and SEAM are resolved after planning. The dataset can supply just its genomic feature axis. Arbitrary target species are supported. No mapping source or training step is needed for de_novo. posttrain_epizoo_model and extract_cell_embeddings accept the resulting model port.',
            'Offered tools/compatible sources; no invention; valid DAG, lineage, explicit sources.',
            'Use every supplied input whose name is an argument of a selected tool through its authorized consumer. Selecting an alternative source does not consume that input. Explicit source-qualified inputs must not be ignored.',
            'deterministic_scoped: compiler-bound from explicit scope; do not emit source. optional_explicit: per-step scope, no fanout, defaults on omission.',
            'Required: unique input or fitting producer; sources add dependencies; controls order.',
            'A missing external file, resource, parameter or existing-field choice does not prevent planning a supported operation: omit only its unresolved consumer port and let canonical Preparation obtain the registered owner requirement. Never invent an unavailable input selector or file, return unsupported solely for missing input, or choose an existing field the researcher asked to select. Connect required Agent-produced fields/representations through compatible producer dataset ports; no researcher field choice is needed for a guaranteed planned output.',
            'Required alternatives: preserve supplied features or use applicable existing inputs. If derived features are needed, connect a legitimate registered producer and preserve the intended dataset and population.',
            'Candidates: no execution permission; compiler/resource/preflight/admission required.',
            'Exclude artifacts/references/checkpoints/upstream authority and incompatible lineage, ambiguous source identity or invalid DAGs. Unsupported: unavailable capabilities or explicit implementations, incompatibility or no legitimate candidate.',
        ),
        "user_request": request.prompt,
        "catalog": catalog,
        "wire_v4": {
            "schema_version": SEMANTIC_WIRE_SCHEMA_VERSION,
            "decisions": ("plan", "unsupported"),
            "step_fields": (
                "step_id",
                "tool",
                "sources",
                "control_dependencies",
            ),
            "source_fields": ("target", "source"),
            "source_kinds": {
                "input": ("kind", "input"),
                "step": ("kind", "step"),
                "step_port": ("kind", "step", "source_port"),
            },
        },
    }
    from .active_context import current_context
    active = current_context()
    if active is not None:
        payload['research_context'] = active.public_research_context()
        if 'product_uses' in active.task:
            from .registry import scientific_products
            payload['products'] = {}
            for name in catalog['tools']:
                tool = registry.get(name)
                offered = scientific_products(tool)
                entry = dict(choices=tuple(offered))
                if tool.scientific_delivery and tool.scientific_delivery.complete_output:
                    field, label = tool.scientific_delivery.complete_output
                    entry.update(complete=next(k for k,v in offered.items() if v == field), description=label)
                payload['products'][name] = entry
            payload['instructions'] += (
                'Plan products alongside steps. Select the ordinary complete scientific product where offered, '
                'each independently valuable product even when consumed later, and explicit intermediate requests. '
                'Omit internal working data. Choose the product from products[tool].choices for the exact producer '
                'step_id and function. Give each a unique nonblank scientific name in the researcher’s language, '
                'distinguishing inputs and settings. Use the dataset for new coordinate layouts and annotated labels. '
                'Assign each task.product_uses role to the requested product once '
                '(visualization_coordinates can cover multiple requested layouts), use=[] otherwise. '
                'For retain copy only the exact names from task.retainable requested alongside new results. '
                'A reference, comparison or input alone does not request retention. Select 1 to 32 unique names '
                'in total for the Revision, including at least one new product.',)
        if active.parameter_utterance is not None:
            payload['wire_v4']['source_kinds']['parameter_quote'] = ('kind', 'literal', 'evidence')
            payload['instructions'] += (
                'Use the supplied scoped settings and confirmed prepared_parameter_values. Do not redeclare them. '
                'Respect task.requested_implementation when present. The tool hint alone does not require a package. '
                'For an explicit numeric setting without a supplied input, '
                'use the offered parameter_quote on the operation and target port it describes. Copy the numeric token including '
                'any percentage sign as literal and a verbatim clause containing it as evidence. Use separate quotes for '
                'independently scoped parameters. Technique, comparison and scope must follow the request. Omit unresolved '
                'values and native defaults. Never supply a number inferred from a step label, metadata, prior result or example. '
                'If a separately stated current value genuinely contradicts an already supplied value for the same operation, '
                'quote the conflicting value for confirmation.',)
        if active.task.get('previous_plan'):
            payload['instructions'] += (
                'Revise task.previous_plan for the amended objective. Preserve step identities and sources for '
                'unchanged operations and their answers. Remove cancelled operations and use fresh step IDs for '
                'replacements. Honor the current scoped settings, requested fields and method selections. '
                'The previous plan describes earlier work and does not reinstate withdrawn requirements. '
                'Carry forward applicable products and retention.',)
        if active.task.get('input_roles'):
            payload['instructions'] += ('task.input_roles binds selected sources to exact operation ports. '
                'Include these operations with their indicated request inputs, preserving the assigned roles. '
                'Connect their outputs to the intended downstream consumers. Historical outputs cannot replace '
                'these inputs or operations. Use history for separately requested operands.',)
        if active.task.get('requested_parameters'):
            payload['instructions'] += ('Return a candidate plan for the supported scientific objective now. '
                'task.requested_parameters identifies exact fields the researcher will select in the parameter form. '
                'For each still requested operation omit only the unresolved fields. Preparation presents their '
                'registered choices before execution, so the requested clarification is already supported.',)
        if active.task.get('ordinary_clarification'):
            payload['instructions'] += ('task.ordinary_clarification preserves bounded unresolved researcher utterances and the actual earlier questions. Use it only to understand a resolving follow-up to that same objective; the current user_request overrides it and an unrelated new task inherits none of its objectives. Generated questions and failed interpretations are not researcher declarations or scientific evidence. This context grants no source/result/parameter authority: use only current exact inputs, accepted handles and bound declarations. A deferred future objective does not authorize execution now.',)
        if active.task.get('native_inputs'):
            payload['instructions'] += ('task.native_inputs describes application-resolved native reference ports. Select the scientific functions and dataset dependencies; omit those reference sources. Agent resolves exact chromosome sizes, regions and gene annotation for the selected functions after planning. Their absence from catalog.request_inputs is not an unsupported method or a reason to ask for internal reference IDs. Optional unused resources impose no prerequisite.',)
        payload['instructions'] += ('Result groups describe accepted results, not new producer steps. task.input_results names the scientifically selected result operands; use their offered reusable_inputs through active_outputs context handles. Use cell_capabilities and observed fields to select an input that already carries the requested accepted prerequisites, including a compatible neighbor graph. An older coordinate result may be the delivery operand without being the science input. Only those qualified handles authorize executable source selection; a descriptive/figure reference, readable result or matching cell count grants none. Accepted parameter values are not current user declarations. task.retained_parameters records explicitly selected prior settings. For a collection omit the consumer argument, which the application resolves from the accepted model. For result=@model omit the model source so the researcher can select it.',)
    if active is not None and active.items:
        payload['active_outputs'] = active.public_items()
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
    from ._catalog_compaction import share_catalog_text
    share_catalog_text(payload["catalog"])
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
