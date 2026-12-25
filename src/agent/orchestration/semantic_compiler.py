"""Resolve one operation against Registry ports and its selected producers.

The Session supplies current operations. A one-shot CLI caller can also
require a complete invocation before submitting work to the Executor.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
from typing import Mapping, TypeAlias
from enum import Enum
from agent.schemas.orchestration import _serialize

from agent.schemas import AgentPlan, AgentRequest, PlanStep, StepOutputRef
from agent.schemas.prior_output import PriorOutputBinding

from .registry import (
    SemanticLineage,
    UnknownToolError,
)


class SemanticPlanCompileError(ValueError):
    """Fail-closed semantic compilation error with a stable reason code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        diagnostic_fields: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        if not isinstance(code, str) or not code.strip():
            raise ValueError("Compiler error `code` must be a non-empty string.")
        self.code = code
        self.diagnostic_fields = dict(diagnostic_fields or {})


def _nonempty(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"`{name}` must be a non-empty string.")
    return value


def _unique_strings(values: object, name: str) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise TypeError(f"`{name}` must be a tuple.")
    result = tuple(_nonempty(value, name) for value in values)
    if len(set(result)) != len(result):
        raise ValueError(f"`{name}` must not contain duplicates.")
    return result


@dataclass(frozen=True)
class SemanticRequestInputSource:
    """Explicitly select one structured request input for a semantic port."""

    target_port: str
    input_name: str

    def __post_init__(self) -> None:
        _nonempty(self.target_port, "target_port")
        _nonempty(self.input_name, "input_name")


@dataclass(frozen=True)
class SemanticStepOutputSource:
    """Explicitly select a producer step and, when needed, its semantic port."""

    target_port: str
    step_id: str
    source_port: str | None = None

    def __post_init__(self) -> None:
        _nonempty(self.target_port, "target_port")
        _nonempty(self.step_id, "step_id")
        if self.source_port is not None:
            _nonempty(self.source_port, "source_port")


@dataclass(frozen=True)
class SemanticRegisteredChoiceSource:
    """Planner selection from an explicitly enabled Registry scalar vocabulary."""
    target_port: str
    choice: str

    def __post_init__(self):
        _nonempty(self.target_port, 'target_port')
        _nonempty(self.choice, 'choice')


@dataclass(frozen=True)
class SemanticResultValue:
    target_port: str
    property: str
    handle: str | None
    argument: str
    requested_count: int | None = None


@dataclass(frozen=True)
class SemanticReview:
    target_port: str
    member: str | None = None


@dataclass(frozen=True)
class SemanticValue:
    """An ordinary data value, restricted to arguments registered for this purpose."""
    target_port: str
    value: str | float | int | bool | None


@dataclass(frozen=True)
class SemanticQuotedParameter:
    """A Planner-scoped declaration grounded in the researcher's own text."""

    target_port: str
    literal: str
    evidence: str

    def __post_init__(self):
        _nonempty(self.target_port, 'target_port')
        for name in ('literal', 'evidence'):
            _nonempty(getattr(self, name), name)


@dataclass(frozen=True)
class SemanticContextSource:
    target_port: str
    handle: str | None = None
    binding: PriorOutputBinding | None = None

    def __post_init__(self):
        _nonempty(self.target_port, 'target_port')
        if self.binding is None:
            _nonempty(self.handle, 'handle')
        elif not isinstance(self.binding, PriorOutputBinding) or self.handle is not None:
            raise ValueError('An accepted source requires one exact binding.')


SemanticSourceSelection: TypeAlias = (
    SemanticRequestInputSource | SemanticStepOutputSource | SemanticContextSource | SemanticRegisteredChoiceSource
    | SemanticQuotedParameter | SemanticValue | SemanticReview | SemanticResultValue
)


@dataclass(frozen=True)
class SemanticPlanStep:
    """One selected tool with explicit semantic value sources."""

    step_id: str
    tool_name: str
    sources: tuple[SemanticSourceSelection, ...] = ()
    control_dependencies: tuple[str, ...] = ()
    settings: Mapping = field(default_factory=dict)

    def __post_init__(self) -> None:
        _nonempty(self.step_id, "step_id")
        _nonempty(self.tool_name, "tool_name")
        if not isinstance(self.sources, tuple) or not all(
            isinstance(
                source,
                (SemanticRequestInputSource, SemanticStepOutputSource, SemanticContextSource,
                 SemanticRegisteredChoiceSource, SemanticQuotedParameter, SemanticValue, SemanticReview, SemanticResultValue),
            )
            for source in self.sources
        ):
            raise TypeError("`sources` must contain semantic source selections.")
        control = _unique_strings(
            self.control_dependencies, "control_dependencies"
        )
        if self.step_id in control:
            raise ValueError("A semantic step cannot depend on itself.")
        producer_ids = {
            source.step_id
            for source in self.sources
            if isinstance(source, SemanticStepOutputSource)
        }
        if self.step_id in producer_ids:
            raise ValueError("A semantic step cannot consume its own output.")
        if producer_ids.intersection(control):
            raise ValueError(
                "Value-producing and control-only dependencies must be distinct."
            )


@dataclass(frozen=True)
class PlannedProduct:
    """Scientific result of a named operation, independent of its storage."""
    step_id: str
    product: str
    name: str
    use: tuple[str, ...] = ()

    def __post_init__(self):
        _nonempty(self.step_id, 'step_id')
        _nonempty(self.product, 'product')
        _nonempty(self.name, 'name')
        _unique_strings(self.use, 'use')


@dataclass(frozen=True)
class SemanticPlanCandidate:
    """Provider-independent semantic DAG selected by a planner."""

    steps: tuple[SemanticPlanStep, ...]
    products: tuple[PlannedProduct, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.steps, tuple):
            raise TypeError("`steps` must be a tuple.")
        if not self.steps or not all(
            isinstance(step, SemanticPlanStep) for step in self.steps
        ):
            raise ValueError("A semantic plan must contain typed steps.")
        step_ids = tuple(step.step_id for step in self.steps)
        if len(set(step_ids)) != len(step_ids):
            raise ValueError("Semantic plan step IDs must be unique.")
        if any(p.step_id not in step_ids for p in self.products):
            raise ValueError('Product has no producer in this plan.')
        titles = tuple(p.name for p in self.products)
        _unique_strings(titles, 'result names')


class AnalysisDisposition(str, Enum):
    COMPLETE = 'COMPLETE'  # Compiler completeness, never application READY.
    NEEDS_INPUT = 'NEEDS_INPUT'
    INVALID = 'INVALID'


from .scientific_inputs import ScientificInputRequirement as ScientificInputRequirement, ScientificInputRequired as ScientificInputRequired


@dataclass(frozen=True)
class ScientificRequirement:
    candidate_id: str
    step_id: str
    tool_name: str
    native_function: str | None
    port: str
    argument: str
    kind: str
    member: str | None = None
    dependencies: tuple[str, ...] = ()
    choices: tuple = ()
    source_dependencies: tuple[str, ...] = ()
    source_steps: tuple[str, ...] = ()

    @property
    def requirement_id(self):
        identity = [self.candidate_id, self.step_id, self.tool_name,
                    self.native_function, self.port, self.argument, self.member, self.kind]
        return hashlib.sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()

    def to_dict(self):
        from dataclasses import asdict
        return dict(asdict(self), requirement_id=self.requirement_id)


@dataclass(frozen=True)
class CandidateAnalysis:
    candidate_id: str
    disposition: AnalysisDisposition
    operations: tuple[PlanStep, ...] = ()
    requirements: tuple[ScientificRequirement, ...] = ()
    error: SemanticPlanCompileError | None = None


def operation_row(step):
    """Take ownership of a model decision once at the protocol boundary."""
    from dataclasses import asdict
    sources = []
    for source in step.sources:
        row = dict(kind=type(source).__name__, **asdict(source))
        if isinstance(source, SemanticContextSource):
            row.pop('binding' if source.binding is None else 'handle')
        sources.append(row)
    return dict(step_id=step.step_id, tool_name=step.tool_name, sources=sources,
                control_dependencies=list(step.control_dependencies),
                **({'settings': _serialize(step.settings)} if step.settings else {}))


@dataclass(frozen=True)
class ChannelMember:
    output_key: str
    argument_name: str


@dataclass(frozen=True)
class OutputBinding:
    source_port: str
    target_port: str
    members: tuple[ChannelMember, ...]
    producer_lineage_port: str | None
    required_lineage: SemanticLineage | None

    @classmethod
    def resolve(cls, output, operand):
        fields = operand.output_fields(output)
        return cls(output.name, operand.name,
                   tuple(ChannelMember(key, arg) for arg, key in fields.items()),
                   output.lineage_from_port, operand.required_lineage)


def _plan_id(
    request: AgentRequest, planner_name: str, steps: tuple[PlanStep, ...]
) -> str:
    payload = {
        "request_id": request.request_id,
        "planner_name": planner_name,
        "steps": [step.to_dict() for step in steps],
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"{request.request_id}:semantic:{hashlib.sha256(encoded).hexdigest()[:16]}"


def _raise_compile(
    code: str,
    message: str,
    *,
    diagnostic_fields: Mapping[str, object] | None = None,
) -> None:
    raise SemanticPlanCompileError(
        code, message, diagnostic_fields=diagnostic_fields
    )


def ordered_operations(operations, completed=(), *, errors=None):
    """Report invalid dependencies to their operations. Strict callers require a whole DAG."""
    from graphlib import CycleError, TopologicalSorter

    graph = TopologicalSorter()
    positions = {key: i for i, key in enumerate(operations)}
    edges = {}
    for key, op in operations.items():
        parents = [s['step_id'] for s in op['sources'] if 'step_id' in s]
        edges[key] = tuple(dict.fromkeys(k for k in (*parents, *op['control_dependencies']) if k not in completed))
        if not operations.keys() >= set(edges[key]):
            error = SemanticPlanCompileError('UNKNOWN_DEPENDENCY', 'An operation references an unknown dependency.',
                diagnostic_fields=dict(step_id=key, tool_name=op['tool_name']))
            if errors is None:
                raise error
            errors[key] = error
        graph.add(key, *(parent for parent in edges[key] if parent in operations))
    try:
        graph.prepare()
    except CycleError:
        if errors is None:
            _raise_compile('INVALID_SEMANTIC_GRAPH', 'The operation dependencies contain a cycle.')
        # TopologicalSorter still exposes every operation independent of the cycle.
    while graph.is_active():
        ready = sorted(graph.get_ready(), key=positions.__getitem__)
        for key in ready:
            yield operations[key], edges.pop(key)
        graph.done(*ready)
    for key, parents in edges.items():
        errors[key] = SemanticPlanCompileError('INVALID_SEMANTIC_GRAPH', 'A dependency cycle blocks this operation.')
        yield operations[key], parents


def result_value(row, source, tool, field, op):
    """Read the named fact on one result. A field name grants no data access."""
    if row is None or row.get('outcome') == 'unavailable':
        raise SemanticPlanCompileError('PRIOR_OUTPUT_INVALID', 'The selected result is unavailable.')
    argument = source['argument']
    if source['property'] == 'observation':
        spec = tool.required_arguments.get(field) or tool.optional_arguments[field]
        if not spec.planning.observation_source or spec.planning.observation_axis != 'obs':
            raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'This argument does not select observations.')
        if argument.startswith('obs.'):
            name = argument[4:]
            if name in row.get('cell_capabilities', {}).get('obs_fields', ()):
                return name
        else:
            choices = [p['field'] for p in row.get('observation_choices', ()) if p['argument'] == argument]
            if len(choices) == 1:
                return choices[0]
    else:
        from agent.application.scientific_task import selected_function
        choices = [p for p in row.get('parameters', ()) if p['argument'] == argument]
        if len(choices) == 1:
            prior = choices[0]
            if argument == 'kwargs' and (field != argument or tool.name != row['tool']
                    or selected_function(op) != prior.get('native_function')):
                raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Native settings belong to another function.')
            return _serialize(prior['value'])
    raise SemanticPlanCompileError('PRIOR_OUTPUT_INVALID', 'The selected result property is unavailable or ambiguous.')


def ground_quotes(request, op, registry, context, turn_id):
    """Bind quotes on their originating turn even when a producer is still blocked."""
    from .native_parameters import quoted_parameter, request_source_applies
    from agent.application.scientific_task import selected_function, set_value
    for source in tuple(op['sources']):
        if source['kind'] != 'SemanticQuotedParameter':
            continue
        tool = registry.get(op['tool_name'])
        port = tool.input_ports.get(source['target_port'])
        if not port or sum(s['target_port'] == port.name for s in op['sources']) != 1:
            raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Select one argument for this quote.')
        value = quoted_parameter(tool, port, source, registry, context)
        if value is None:
            source.clear()
            source.update(kind='SemanticReview', target_port=port.name)
            continue
        if any(m.input_name in request.inputs for r in port.request_sources
               if request_source_applies(tool, r.selector, selected_function(op)) for m in r.members):
            raise SemanticPlanCompileError('EXPLICIT_PARAMETER_CONFLICT', 'Use the supplied parameter.')
        set_value(op, port.members[0].field_name, value, turn_id, port=port.name, origin='utterance')


def resolve_call(request, op, registry, steps, lineages, dependencies, *, bind_inputs=None, consumed=None):
    """Resolve one invocation. Only its own arguments and already available producers are in scope."""
    from .active_context import current_context
    from .native_parameters import request_source_applies
    from .prior_outputs import channel_for, historical_ports
    from agent.schemas import PriorOutputRef
    from agent.application.scientific_context import file_component, source_matches

    context = current_context()
    questions = []
    key = op['step_id']
    try:
        tool = registry.get(op['tool_name'])
    except UnknownToolError as exc:
        raise SemanticPlanCompileError('UNKNOWN_TOOL', 'Unknown tool.') from exc
    args, ports, inputs, historical = {}, set(), set(), []
    fields = {**tool.required_arguments, **tool.optional_arguments}
    diagnostic = dict(step_id=key, tool_name=tool.name)

    def fail(code, message, **details):
        _raise_compile(code, message, diagnostic_fields={**diagnostic, **details})

    def put(name, value):
        if name in tool.ordered_arguments:
            args.setdefault(name, []).extend(value if isinstance(value, (list,tuple)) else (value,))
        elif name in args:
            fail('OVERLAPPING_SOURCE_MEMBERS', 'Overlapping operation arguments.')
        else:
            args[name] = value

    def request_input(port, selector):
        if selector not in request.inputs:
            fail('UNKNOWN_REQUEST_INPUT', 'Unknown request input.', input_name=selector)
        offer = next((r for r in port.request_sources if r.selector == selector), None)
        if not offer:
            fail('UNAUTHORIZED_REQUEST_INPUT', 'Unknown input for this operand.', input_name=selector)
        if port.required_lineage and offer.lineage != port.required_lineage:
            fail('BROKEN_BRANCH_LINEAGE', 'Input belongs to a different branch.')
        names = {m.name: m.field_name for m in port.members}
        for member in offer.members:
            if member.input_name not in request.inputs:
                fail('MISSING_REQUEST_SOURCE_MEMBER', 'Missing companion input.', input_name=selector)
            put(names[member.name], request.inputs[member.input_name])
            inputs.add(member.input_name)
        if offer.lineage:
            lineages[key, port.name] = offer.lineage

    for source in op['sources']:
        if source['kind'] == 'BoundArgument':
            # Only a trusted application adapter can supply an already bound argument.
            value = source.get('value')
            if 'binding' in source:
                value = PriorOutputRef(PriorOutputBinding(**source['binding']), source['output_key'])
            elif 'step_id' in source:
                value = StepOutputRef(source['step_id'], source['output_key'])
            put(source.get('argument', source['target_port']), value)
            continue
        name = source['target_port']
        diagnostic['target_port'] = name
        port = tool.input_ports.get(name)
        if not port:
            fail('UNKNOWN_TARGET_PORT', 'Unknown argument for selected operation.')
        if source['kind'] == 'SemanticReview':
            field = port.members[0].field_name
            questions.append(ScientificRequirement(request.request_id, key, tool.name,
                args.get('function_name'), name, field, 'scalar', member=source.get('member'),
                choices=tuple(fields[field].choices)))
            continue
        if name in ports and not port.minimum_items:
            fail('DUPLICATE_TARGET_SOURCE', 'Multiple sources for a single argument.')
        ports.add(name)
        field = port.members[0].field_name
        kind = source['kind']
        if kind == 'SemanticResultValue':
            if len(port.members) != 1 or not tool.accepts_value(field):
                fail('INVALID_REQUEST_BINDING', 'This argument requires an authorized source.')
            if source['property'] == 'collection':
                models = [row for row in context.results if source['handle'] in (None, row['handle'])]
                if not bind_inputs or not any(
                        (c['consumer_tool'], c['consumer_argument'], c['argument']) ==
                        (tool.name, field, source['argument']) for row in models for c in row.get('collections', ())):
                    fail('INVALID_REQUEST_BINDING', 'The selected model does not offer this collection.')
                continue
            row = next((r for r in context.results if r['handle'] == source['handle']), None)
            value = result_value(row, source, tool, field, op)
            put(field, value)
        elif kind in ('SemanticValue', 'SemanticRegisteredChoiceSource'):
            if kind == 'SemanticRegisteredChoiceSource':
                spec = fields[field]
                if (len(port.members) != 1 or not spec.planning or not spec.planning.planner_choice
                        or source['choice'] not in spec.choices):
                    fail('UNAUTHORIZED_REGISTERED_CHOICE', 'Unknown registered choice.')
                value = source['choice']
            else:
                if len(port.members) != 1 or not tool.accepts_value(field):
                    fail('INVALID_REQUEST_BINDING', 'This argument requires an authorized source.')
                value = source['value']
            function = value if field == 'function_name' else args.get('function_name')
            if any(m.input_name in request.inputs for r in port.request_sources
                   if request_source_applies(tool, r.selector, function) for m in r.members):
                fail('EXPLICIT_PARAMETER_CONFLICT', 'Use the supplied parameter.')
            put(field, value)
        elif 'input_name' in source:
            selector = source['input_name']
            member = context and context.files.get(selector)
            if context and selector in context.resources:
                pin = context.resources[selector]['components'][tool.reference_component(name)]
                for m in port.members:
                    put(m.field_name, pin['sha256' if m.name == 'sha256' else 'path'])
                sha = name + '_sha256'
                if sha in fields and sha not in args:
                    put(sha, pin['sha256'])
            elif member:
                if name not in tool.source_input_types:
                    fail('UNAUTHORIZED_REQUEST_INPUT', 'Not a file argument.')
                if not source_matches(tool, port, member):
                    fail('INVALID_REQUEST_BINDING', 'File type does not match the argument.')
                member = file_component(tool, port, member)
                for m in port.members:
                    put(m.field_name, member['source_sha256' if m.name == 'sha256' else 'source_path'])
                for role, pin in member.get('companions', {}).items():
                    if role in tool.source_input_types:
                        for m in tool.input_ports[role].members:
                            put(m.field_name, pin[m.name])
                if port.request_sources:
                    lineages[key, name] = port.request_sources[0].lineage
            elif port.minimum_items:
                value = port.ordered_value(request.inputs, selector)
                if value is None:
                    fail('UNAUTHORIZED_REQUEST_INPUT', 'Unknown ordered source.')
                put(field, value)
                inputs.add(field)
            else:
                request_input(port, selector)
        elif kind == 'SemanticContextSource':
            try:
                if context is None:
                    raise ValueError
                if 'binding' in source:
                    binding = source['binding']
                    if isinstance(binding, Mapping):
                        binding = PriorOutputBinding(**binding)
                    if not any(item.binding == binding for item in context.items):
                        raise ValueError
                else:
                    binding = context.binding(source['handle'])
                channel = channel_for(binding, tool.name, name, registry)
            except ValueError as exc:
                raise SemanticPlanCompileError('PRIOR_OUTPUT_INVALID', 'Unavailable historical source.') from exc
            historical.append((name, binding))
            for m in channel.members:
                put(m.argument_name, PriorOutputRef(binding, m.output_key))
            lineages[key, name] = channel.required_lineage
        else:
            parent = steps[source['step_id']]
            producer = registry.get(parent.tool_name)
            label = source.get('source_port')
            outputs = [p for p in producer.semantic_planning.producer_ports
                       if port.accepts_output(p) and label in (None, p.name)]
            if not outputs:
                fail('WRONG_SOURCE_PORT' if label else 'ZERO_VALID_CHANNELS',
                     'The selected output does not supply this operand.',
                     producer_step_id=parent.step_id, source_port=label)
            if len(outputs) != 1:
                fail('AMBIGUOUS_SOURCE_PORT', 'Name the output to use.')
            channel = OutputBinding.resolve(outputs[0], port)
            if parent.arguments.get('function_name') and not producer.publishes(
                    parent.arguments, (m.output_key for m in channel.members)):
                fail('WRONG_SOURCE_PORT', 'This function cannot publish the selected output.')
            lineage = lineages.get((parent.step_id, channel.producer_lineage_port))
            if lineage and channel.required_lineage and lineage != channel.required_lineage:
                fail('BROKEN_BRANCH_LINEAGE', 'The selected source belongs to a different branch.')
            if lineage and lineages.get((key, name), lineage) != lineage:
                fail('CONFLICTING_BRANCH_LINEAGE', 'The selected sources have conflicting lineages.')
            if lineage:
                lineages[key, name] = lineage
            for m in channel.members:
                put(m.argument_name, StepOutputRef(parent.step_id, m.output_key))

    if 'output_dir' in request.inputs and 'output_dir' in tool.input_ports and 'output_dir' not in ports and 'output_dir' not in args:
        request_input(tool.input_ports['output_dir'], 'output_dir')
    for name, setting in op.get('settings', {}).items():
        spec = fields.get(name)
        if not spec or not spec.planning or not spec.planning.scientific_parameter or (
                not tool.accepts_value(name) and name not in op.get('resources', {})):
            fail('INVALID_REQUEST_BINDING', 'Unknown scientific argument.')
        put(name, setting['value'])
    function = args.get('function_name')
    for source in op['sources']:
        if source['kind'] == 'SemanticRegisteredChoiceSource':
            field = tool.input_ports[source['target_port']].members[0].field_name
            if field != 'function_name' and field in args.get('kwargs', {}) and args['kwargs'][field] != args[field]:
                fail('EXPLICIT_PARAMETER_CONFLICT', 'Native keyword conflicts with the registered choice.')
    for name in inputs:
        if not request_source_applies(tool, name, function):
            fail('UNAUTHORIZED_REQUEST_INPUT', 'Input belongs to another function.', input_name=name)
    for name, ref in historical:
        if name not in historical_ports(tool, ref, tool.selected_scientific_contract(args), registry):
            fail('EXPLICIT_INPUT_CONFLICT', 'Incompatible historical operand.', target_port=name)
    try:
        registry.validate_arguments(tool.name, args, require_complete=False)
    except ValueError as exc:
        raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Invalid supplied arguments.',
            diagnostic_fields=dict(step_id=key, tool_name=tool.name)) from exc
    if consumed is not None:
        used, declared = consumed
        used.update(inputs)
        declared.update(fields)
        declared.update(request.inputs.keys() & tool.function_inputs.keys())
        for name in tool.source_input_types:
            for offer in tool.input_ports[name].request_sources:
                if offer.selector in request.inputs and request_source_applies(tool, offer.selector, function):
                    declared.update(m.input_name for m in offer.members)
    step = PlanStep(key, tool.name, args, dependencies)
    from .scientific_inputs import missing_contract_ports

    candidate_id = request.request_id
    requirements = questions
    selected = {k: (s.tool_name, s.arguments) for k, s in steps.items()}
    selected[key] = (tool.name, step.arguments)
    application_inputs = tool.application_inputs
    arguments = {k: v if k in tool.ordered_arguments or isinstance(v, (StepOutputRef, PriorOutputRef)) else _serialize(v)
                 for k, v in step.arguments.items()}
    if bind_inputs is not None:
        # An owner may fill absent settings from a selected, verified parent.
        # Existing explicit settings retain the ordinary conflict checks.
        selection = tool.selected_scientific_contract(arguments).selection
        application_inputs = application_inputs.union(
            key for key in selection.get('inherited_parameters', ()) if key not in arguments)
        prepared = bind_inputs(tool, dict(arguments), selected, step_id=step.step_id)
        changed = {key for key in set(arguments) | set(prepared)
                   if (key in arguments) != (key in prepared) or arguments.get(key) != prepared.get(key)}
        observation_inputs = {name for name in changed if name not in arguments
                              and (spec := (tool.required_arguments.get(name)
                                            or tool.optional_arguments.get(name))) is not None
                              and spec.planning is not None and spec.planning.observation_source is not None}
        if not changed <= application_inputs | observation_inputs:
            raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Preparation changed a non-owned scientific operand.')
        for name in changed:
            value = prepared.get(name)
            if not isinstance(value, StepOutputRef):
                continue
            producer = steps.get(value.step_id)
            if producer is None:
                raise SemanticPlanCompileError('UNKNOWN_DEPENDENCY', 'Unknown prepared dependency.')
            owner = registry.get(producer.tool_name)
            producer_args = producer.arguments
            if producer_args.get('function_name') is not None:
                if not owner.publishes(producer_args, (value.output_key,)):
                    raise SemanticPlanCompileError('WRONG_SOURCE_PORT', 'Materialized dependency cannot be published by this function.')
        arguments = prepared
        if any(isinstance(v, StepOutputRef) and v.step_id not in step.depends_on for v in prepared.values()):
            raise SemanticPlanCompileError('UNKNOWN_DEPENDENCY', 'An input requires a planned dependency.')
        step = replace(step, arguments=prepared)
        if changed:
            try:
                registry.validate_arguments(step.tool_name, prepared, require_complete=False)
            except ValueError as exc:
                raise SemanticPlanCompileError('INVALID_COMPILED_ARGUMENTS',
                    f'Compiled arguments are invalid for {step.tool_name!r}.',
                    diagnostic_fields={'step_id': step.step_id, 'tool_name': step.tool_name}) from exc
    missing = sorted(set(tool.required_arguments).difference(arguments)
                     | set(missing_contract_ports(tool, arguments)))
    for name in missing:
        argument = tool.required_arguments.get(name, tool.optional_arguments.get(name))
        port = next((p.name for p in tool.semantic_planning.consumer_ports
                     if any(m.field_name == name for m in p.members)), name) if tool.semantic_planning else name
        kind = ('application' if name in application_inputs or name == 'output_dir' else
                'scalar' if argument and argument.planning and argument.planning.scientific_parameter else 'external_input')
        requirements.append(ScientificRequirement(candidate_id, step.step_id, step.tool_name,
            arguments.get('function_name'), port, name, kind,
            choices=tuple(argument.choices) if argument else ()))
    return step, list({q.requirement_id: q for q in requirements}.values())


def analyze_candidate(request, candidate, registry, *, prepare_inputs=None):
    """Strict one-shot CLI compilation has no interactive task to continue."""
    from .preparation_dependencies import requirement_sources
    from .active_context import current_context
    operations = {s.step_id: operation_row(s) for s in candidate.steps}
    steps, lineages, questions = {}, {}, []
    used, declared = set(), set()
    try:
        for op, deps in ordered_operations(operations):
            ground_quotes(request, op, registry, current_context(), request.request_id)
            step, missing = resolve_call(request, op, registry, steps, lineages, deps,
                                         bind_inputs=prepare_inputs, consumed=(used, declared))
            steps[step.step_id] = step
            questions.extend(missing)
        unused = sorted((request.inputs.keys() & declared) - used)
        if unused:
            _raise_compile('UNUSED_REQUEST_INPUT', 'Supplied inputs have no explicit compiler use.',
                           diagnostic_fields=dict(input_name=unused[0]))
    except SemanticPlanCompileError as exc:
        return CandidateAnalysis(request.request_id, AnalysisDisposition.INVALID, error=exc)
    calls = tuple(steps.values())
    scopes = requirement_sources((r.step_id for r in questions), calls, registry)
    requirements = tuple(replace(r, **scopes[r.step_id]) for r in questions)
    return CandidateAnalysis(request.request_id, AnalysisDisposition.NEEDS_INPUT if requirements else AnalysisDisposition.COMPLETE,
                             calls, requirements)


def compile_semantic_plan(request, candidate, registry, *,
                          planner_name='semantic-compiler-contract', prepare_inputs=None):
    analysis = analyze_candidate(request, candidate, registry,
                                 prepare_inputs=prepare_inputs)
    return compile_analysis(request, analysis, registry, planner_name=planner_name)


def compile_analysis(request, analysis, registry, *, planner_name='semantic-compiler-contract'):
    if analysis.error is not None:
        raise analysis.error
    if analysis.disposition is not AnalysisDisposition.COMPLETE:
        first = analysis.requirements[0]
        missing = [r.argument for r in analysis.requirements if r.step_id == first.step_id]
        raise SemanticPlanCompileError('MISSING_REQUIRED_SOURCE',
            f'Semantic step {first.step_id!r} has unresolved required arguments {missing}.',
            diagnostic_fields=dict(step_id=first.step_id, tool_name=first.tool_name,
                                   target_port=first.port, argument_names=missing))
    return submission(request, analysis.operations, planner_name)


def submission(request, steps, planner_name):
    compiled_steps = isolate_output_directories(tuple(steps))
    try:
        return AgentPlan(
            plan_id=_plan_id(request, planner_name, compiled_steps),
            request_id=request.request_id,
            planner_name=planner_name,
            steps=compiled_steps,
        )
    except ValueError as exc:
        raise SemanticPlanCompileError(
            "INVALID_SEMANTIC_GRAPH",
            "The semantic candidate does not form a valid executable DAG.",
        ) from exc


def isolate_output_directories(steps: tuple[PlanStep, ...]) -> tuple[PlanStep, ...]:
    """Compile shared destination bindings into stable, disjoint step paths.

    Only new plans call this: persisted plans already own their exact paths.
    No directories are created and no publication/recovery policy is changed.
    A sole consumer retains its requested destination.
    """
    destinations: dict[Path, list[str]] = defaultdict(list)
    for step in steps:
        destination = step.arguments.get('output_dir')
        if isinstance(destination, (str, Path)):
            destinations[Path(destination)].append(step.step_id)
    shared = {path for path, members in destinations.items() if len(members) > 1}
    return tuple(replace(step, arguments=dict(step.arguments, output_dir=str(
        Path(step.arguments['output_dir']) / 'steps' /
        hashlib.sha256(step.step_id.encode('utf-8')).hexdigest())))
        if isinstance(step.arguments.get('output_dir'), (str, Path))
        and Path(step.arguments['output_dir']) in shared else step for step in steps)
