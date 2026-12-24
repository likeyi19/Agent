"""Pure compilation from semantic source selections into an AgentPlan.

LLMPlanner uses this compiler for semantic wire v4 before runtime preflight.
Authoritative registry port metadata is separate from descriptive planning
metadata and describes tool interfaces, never workflows.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
from typing import Mapping, TypeAlias
from types import MappingProxyType
from enum import Enum
from agent.schemas.orchestration import _serialize, _freeze_plan_arguments

from agent.schemas import AgentPlan, AgentRequest, PlanStep, StepOutputRef
from agent.schemas.prior_output import PriorOutputBinding

from .registry import (
    SemanticLineage,
    ToolRegistry,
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
    | SemanticQuotedParameter | SemanticValue
)


@dataclass(frozen=True)
class SemanticPlanStep:
    """One selected tool with explicit semantic value sources."""

    step_id: str
    tool_name: str
    sources: tuple[SemanticSourceSelection, ...] = ()
    control_dependencies: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _nonempty(self.step_id, "step_id")
        _nonempty(self.tool_name, "tool_name")
        if not isinstance(self.sources, tuple) or not all(
            isinstance(
                source,
                (SemanticRequestInputSource, SemanticStepOutputSource, SemanticContextSource,
                 SemanticRegisteredChoiceSource, SemanticQuotedParameter, SemanticValue),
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
    retain: tuple[str, ...] = ()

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
        titles = tuple(p.name for p in self.products) + self.retain
        _unique_strings(titles, 'result names')


class AnalysisDisposition(str, Enum):
    RESOLVED = 'RESOLVED'  # Symbolic operands only, pending owner preparation.
    COMPLETE = 'COMPLETE'  # Compiler completeness, never application READY.
    NEEDS_INPUT = 'NEEDS_INPUT'
    INVALID = 'INVALID'


from .scientific_inputs import ScientificInputRequirement, ScientificInputRequired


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
class AnalyzedOperation:
    """Bound symbolic operands, without executable-plan authority."""
    step_id: str
    tool_name: str
    arguments: Mapping
    dependencies: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, 'arguments', _freeze_plan_arguments(self.arguments))


@dataclass(frozen=True)
class CandidateAnalysis:
    candidate: SemanticPlanCandidate
    disposition: AnalysisDisposition
    operations: tuple[AnalyzedOperation, ...] = ()
    requirements: tuple[ScientificRequirement, ...] = ()
    blocked_checks: tuple[tuple[str, tuple[str, ...]], ...] = ()
    error: SemanticPlanCompileError | None = None
    blocked_lineages: tuple = ()

    @property
    def candidate_id(self):
        return candidate_identity(self.candidate)


def candidate_record(candidate):
    """One normalized, provider-independent graph representation."""
    from dataclasses import asdict
    def source_record(source):
        fields = asdict(source)
        if isinstance(source, SemanticContextSource):
            fields.pop('binding' if source.binding is None else 'handle')
        return dict(kind=type(source).__name__, **fields)
    record = dict(version=1, steps=[dict(step_id=step.step_id, tool_name=step.tool_name,
        sources=[source_record(source) for source in step.sources],
        control_dependencies=list(step.control_dependencies)) for step in candidate.steps])
    if candidate.products:
        record.update(products=[asdict(p) for p in candidate.products], retain=list(candidate.retain))
    return record


def candidate_from_record(record):
    if set(record) not in ({'version', 'steps'}, {'version','steps','products','retain'}) or type(record['version']) is not int or record['version'] != 1:
        raise ValueError('Unsupported semantic candidate record.')
    if any(set(row) != {'step_id','tool_name','sources','control_dependencies'} for row in record['steps']):
        raise ValueError('Invalid canonical candidate step.')
    kinds = {kind.__name__: kind for kind in (SemanticRequestInputSource,
        SemanticStepOutputSource, SemanticContextSource, SemanticRegisteredChoiceSource, SemanticQuotedParameter, SemanticValue)}
    def read_source(source):
        fields = {k: v for k, v in source.items() if k != 'kind'}
        if source['kind'] == 'SemanticContextSource' and 'binding' in fields:
            fields['binding'] = PriorOutputBinding(**fields['binding'])
        return kinds[source['kind']](**fields)
    return SemanticPlanCandidate(tuple(SemanticPlanStep(row['step_id'], row['tool_name'],
        tuple(read_source(source) for source in row['sources']),
        tuple(row['control_dependencies'])) for row in record['steps']),
        tuple(PlannedProduct(**dict(p, use=tuple(p['use']))) for p in record.get('products', ())),
        tuple(record.get('retain', ())))


def candidate_identity(candidate):
    return hashlib.sha256(json.dumps(candidate_record(candidate), sort_keys=True,
        separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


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


@dataclass
class _StepCompilation:
    arguments: dict[str, object] = field(default_factory=dict)
    target_ports: set[str] = field(default_factory=set)
    request_inputs: set[str] = field(default_factory=set)
    dependencies: list[str] = field(default_factory=list)
    lineages: dict[str, SemanticLineage] = field(default_factory=dict)
    channel_sources: list[tuple[str, OutputBinding]] = field(
        default_factory=list
    )


def _bind_request_group(inputs, step, state, port, selector):
    source = next((s for s in port.request_sources if s.selector == selector), None)
    diagnostic = dict(step_id=step.step_id, tool_name=step.tool_name,
                      target_port=port.name, input_name=selector)
    if source is None:
        _raise_compile("UNAUTHORIZED_REQUEST_INPUT", "Unknown input for this operand.", diagnostic_fields=diagnostic)
    if port.required_lineage and source.lineage != port.required_lineage:
        _raise_compile("BROKEN_BRANCH_LINEAGE", "Input belongs to a different branch.", diagnostic_fields=diagnostic)
    fields = {m.name: m.field_name for m in port.members}
    for member in source.members:
        if member.input_name not in inputs:
            _raise_compile("MISSING_REQUEST_SOURCE_MEMBER", "Missing companion input.", diagnostic_fields=diagnostic)
        state.arguments[fields[member.name]] = inputs[member.input_name]
        state.request_inputs.add(member.input_name)
    state.target_ports.add(port.name)
    if source.lineage:
        state.lineages[port.name] = source.lineage


def _bind_output(producer, port, source, step):
    diagnostic = dict(step_id=step.step_id, tool_name=step.tool_name,
                      target_port=port.name, producer_step_id=source.step_id, source_port=source.source_port)
    outputs = [out for out in producer.semantic_planning.producer_ports
               if port.accepts_output(out) and source.source_port in (None, out.name)]
    if not outputs:
        _raise_compile("WRONG_SOURCE_PORT" if source.source_port else "ZERO_VALID_CHANNELS",
                       "The selected output does not supply this operand.", diagnostic_fields=diagnostic)
    if len(outputs) > 1:
        _raise_compile("AMBIGUOUS_SOURCE_PORT", "Name the output to use.", diagnostic_fields=diagnostic)
    try:
        return OutputBinding.resolve(outputs[0], port)
    except ValueError as exc:
        raise SemanticPlanCompileError("WRONG_SOURCE_PORT", str(exc), diagnostic_fields=diagnostic) from exc


def _dependency_order(steps, dependencies):
    """Topological order with request order preserved among simultaneously ready calls."""
    from graphlib import CycleError, TopologicalSorter
    graph = TopologicalSorter()
    positions = {key: i for i, key in enumerate(steps)}
    for name in steps:
        graph.add(name, *dependencies(name))
    try:
        graph.prepare()
        while graph.is_active():
            ready = sorted(graph.get_ready(), key=positions.__getitem__)
            for name in ready:
                yield steps[name]
            graph.done(*ready)
    except CycleError:
        _raise_compile('INVALID_SEMANTIC_GRAPH', 'The operation dependencies contain a cycle.')


def _selected_operands(tool, scientific, arguments, context, registry):
    """Only an unambiguous role on this operation can constrain a historical proposal."""
    from .prior_outputs import historical_ports
    if context is None or context.task.get('tool', tool.name) != tool.name:
        return {}
    active = {p.name for p in tool.semantic_planning.consumer_ports
              if p.required or p.name in scientific.parameters.get('required_ports', ())
              or any(m.field_name in arguments for m in p.members)}
    selected = defaultdict(list)
    for item in context.items:
        if item.selected:
            roles = historical_ports(tool, item.binding, scientific, registry) & active
            if len(roles) == 1:
                selected[roles.pop()].append(item.binding)
    return selected


def _analyze_candidate(
    request: AgentRequest,
    candidate: SemanticPlanCandidate,
    registry: ToolRegistry,
    *,
    planner_name: str = "semantic-compiler-contract",
    bindings: Mapping[str, Mapping[str, object]] | None = None,
    resolve_ports=None,
) -> CandidateAnalysis:
    """The shared source, graph, operand and requirement passes."""
    from .native_parameters import parameter_matches, request_source_applies
    from agent.schemas import PriorOutputRef

    if not isinstance(request, AgentRequest):
        raise TypeError("`request` must be an AgentRequest.")
    if not isinstance(candidate, SemanticPlanCandidate):
        raise TypeError("`candidate` must be a SemanticPlanCandidate.")
    if not isinstance(registry, ToolRegistry):
        raise TypeError("`registry` must be a ToolRegistry.")
    from .active_context import current_context
    from .prior_outputs import channel_for, historical_ports, validate_binding
    context = current_context()
    settings = () if context is None else context.task.get('parameter_overrides', ())
    roles = () if context is None else context.task.get('input_roles', ())
    if roles:
        # Normalize proposals before capturing the candidate. Repeated operations
        # and previously captured bindings do not have a unique replacement.
        def current_source(step, source):
            if not isinstance(source, SemanticContextSource) or source.handle is None or not registry.contains(step.tool_name):
                return source
            port = registry.get(step.tool_name).input_ports.get(source.target_port)
            if port and not port.minimum_items:
                assigned = [r['input'] for r in roles if r['tool'] == step.tool_name and r['port'] == source.target_port]
                if len(assigned) == 1 and sum(s.tool_name == step.tool_name for s in candidate.steps) == 1:
                    return SemanticRequestInputSource(source.target_port, assigned[0])
            return source

        candidate = replace(candidate, steps=tuple(replace(step,
            sources=tuple(current_source(step, source) for source in step.sources)) for step in candidate.steps))
    canonical_candidate = candidate
    original_inputs = request.inputs
    owned_inputs = {row['input_name'] for row in settings}
    if settings:
        # Structured values already have researcher authority. The model's
        # source spelling cannot remove, change or duplicate their binding.
        request = replace(request, inputs={k: v for k, v in request.inputs.items() if k not in owned_inputs})
        candidate = replace(candidate, steps=tuple(replace(step, sources=tuple(source for source in step.sources
            if not isinstance(source, SemanticRequestInputSource) or source.input_name not in owned_inputs))
            for step in candidate.steps))
    semantic_steps = {step.step_id: step for step in candidate.steps}
    states = {step.step_id: _StepCompilation() for step in candidate.steps}
    explicit_optional_inputs: set[str] = set()

    for step in candidate.steps:
        try:
            tool = registry.get(step.tool_name)
        except UnknownToolError as exc:
            raise SemanticPlanCompileError(
                "UNKNOWN_TOOL",
                f"Semantic step selects unknown tool {step.tool_name!r}.",
            ) from exc
        state = states[step.step_id]
        known_ports = tool.input_ports
        for source in step.sources:
            if source.target_port not in known_ports:
                _raise_compile(
                    "UNKNOWN_TARGET_PORT",
                    f"Tool {step.tool_name!r} has no authorized target port "
                    f"{source.target_port!r}.",
                    diagnostic_fields={
                        "step_id": step.step_id,
                        "tool_name": step.tool_name,
                        "target_port": source.target_port,
                    },
                )
            port = tool.input_ports[source.target_port]
            ordered_input = port.minimum_items
            if source.target_port in state.target_ports and not ordered_input:
                _raise_compile(
                    "DUPLICATE_TARGET_SOURCE",
                    f"Step {step.step_id!r} selects target port "
                    f"{source.target_port!r} more than once.",
                    diagnostic_fields={
                        "step_id": step.step_id,
                        "tool_name": step.tool_name,
                        "target_port": source.target_port,
                    },
                )
            if isinstance(source, SemanticValue):
                field = port.members[0].field_name
                if len(port.members) != 1 or not tool.accepts_value(field):
                    _raise_compile('INVALID_REQUEST_BINDING', 'This input requires an authorized source.')
                if any(m.input_name in original_inputs for offer in port.request_sources for m in offer.members):
                    _raise_compile('EXPLICIT_PARAMETER_CONFLICT', 'Use the supplied parameter.')
                state.arguments[field] = source.value
                state.target_ports.add(port.name)
                continue
            if isinstance(source, SemanticQuotedParameter):
                continue  # Ground after the selected function and request sources are known.
            if isinstance(source, SemanticRegisteredChoiceSource):
                argument = (dict(tool.required_arguments) | dict(tool.optional_arguments)).get(port.members[0].field_name)
                if (len(port.members) != 1 or argument is None or argument.planning is None
                        or not argument.planning.planner_choice or source.choice not in argument.choices):
                    raise SemanticPlanCompileError('UNAUTHORIZED_REGISTERED_CHOICE', 'Choice is not enabled by the Registry.')
                function = source.choice if port.members[0].field_name == 'function_name' else state.arguments.get('function_name')
                if any(m.input_name in request.inputs for r in port.request_sources
                       if request_source_applies(tool, r.selector, function) for m in r.members):
                    raise SemanticPlanCompileError('EXPLICIT_PARAMETER_CONFLICT', 'Use the supplied parameter source instead of choosing a value.')
                argument.validate(port.members[0].field_name, source.choice)
                state.arguments[port.members[0].field_name] = source.choice
                state.target_ports.add(source.target_port)
                continue
            if isinstance(source, SemanticContextSource):
                try:
                    if context is None:
                        raise ValueError('No active context was offered.')
                    binding = source.binding
                    if binding is None:
                        binding = context.binding(source.handle)
                    elif not any(item.binding == binding for item in context.items):
                        raise ValueError('The captured accepted source is unavailable.')
                    channel = channel_for(binding, step.tool_name, source.target_port, registry)
                except ValueError as exc:
                    raise SemanticPlanCompileError('PRIOR_OUTPUT_INVALID',
                        'Unknown or incompatible historical source.') from exc
                # An explicit checkpoint pair retains authority when the
                # planned accepted reference identifies the same publication.
                from agent.tools.analysis.cell_representation import MODEL_SOURCE
                if (step.tool_name in MODEL_SOURCE and source.target_port == 'model'
                        and 'trained_model_path' in request.inputs):
                    if request.inputs.get('trained_model_sha256') != binding.manifest_sha256:
                        raise SemanticPlanCompileError('PRIOR_OUTPUT_INVALID',
                            'Historical model differs from the explicitly selected checkpoint.')
                    _bind_request_group(request.inputs, step, state, port, 'trained_model_path')
                    continue
                for member in channel.members:
                    if ordered_input:
                        state.arguments.setdefault(member.argument_name, []).append(PriorOutputRef(binding, member.output_key))
                        continue
                    if member.argument_name in state.arguments:
                        raise SemanticPlanCompileError('OVERLAPPING_SOURCE_MEMBERS', 'Overlapping historical source.')
                    state.arguments[member.argument_name] = PriorOutputRef(binding, member.output_key)
                state.target_ports.add(source.target_port)
                if channel.required_lineage is not None:
                    state.lineages[source.target_port] = channel.required_lineage
                continue
            if isinstance(source, SemanticRequestInputSource):
                if ordered_input:
                    field = port.members[0].field_name
                    value = port.ordered_value(request.inputs, source.input_name)
                    if value is None:
                        raise SemanticPlanCompileError('UNAUTHORIZED_REQUEST_INPUT', 'Unknown ordered source.')
                    state.arguments.setdefault(field, []).append(value)
                    state.request_inputs.add(field)
                    state.target_ports.add(port.name)
                    continue
                if source.input_name not in request.inputs:
                    _raise_compile(
                        "UNKNOWN_REQUEST_INPUT",
                        f"Semantic source names unavailable request input "
                        f"{source.input_name!r}.",
                        diagnostic_fields={
                            "step_id": step.step_id,
                            "tool_name": step.tool_name,
                            "target_port": source.target_port,
                            "input_name": source.input_name,
                        },
                    )
                _bind_request_group(request.inputs, step, state, port, source.input_name)
                explicit_optional_inputs.add(source.input_name)
                continue

            producer = semantic_steps.get(source.step_id)
            if producer is None:
                _raise_compile(
                    "UNKNOWN_DEPENDENCY",
                    f"Semantic source names unknown producer step "
                    f"{source.step_id!r}.",
                    diagnostic_fields={
                        "step_id": step.step_id,
                        "tool_name": step.tool_name,
                        "target_port": source.target_port,
                        "producer_step_id": source.step_id,
                        "source_port": source.source_port,
                    },
                )
            if not registry.contains(producer.tool_name) or registry.get(producer.tool_name).semantic_planning is None:
                _raise_compile('UNKNOWN_TOOL', 'Unknown producer.')
            channel = _bind_output(registry.get(producer.tool_name), port, source, step)
            for member in channel.members:
                if ordered_input:
                    state.arguments.setdefault(member.argument_name, []).append(StepOutputRef(source.step_id, member.output_key))
                    continue
                if member.argument_name in state.arguments:
                    _raise_compile(
                        "OVERLAPPING_SOURCE_MEMBERS",
                        f"Multiple semantic sources target {step.tool_name}."
                        f"{member.argument_name}.",
                        diagnostic_fields={
                            "step_id": step.step_id,
                            "tool_name": step.tool_name,
                            "target_port": source.target_port,
                            "producer_step_id": source.step_id,
                            "source_port": source.source_port,
                        },
                    )
                state.arguments[member.argument_name] = StepOutputRef(
                    source.step_id, member.output_key
                )
            state.target_ports.add(source.target_port)
            state.dependencies.append(source.step_id)
            state.channel_sources.append((source.step_id, channel))

        for dependency in step.control_dependencies:
            if dependency not in semantic_steps:
                _raise_compile(
                    "UNKNOWN_DEPENDENCY",
                    f"Semantic step {step.step_id!r} names unknown control "
                    f"dependency {dependency!r}.",
                    diagnostic_fields={
                        "step_id": step.step_id,
                        "tool_name": step.tool_name,
                        "producer_step_id": dependency,
                    },
                )

    ordered = tuple(_dependency_order(semantic_steps,
        lambda name: (*states[name].dependencies, *semantic_steps[name].control_dependencies)))
    # A supplied value with no explicit target can fill one unambiguous slot.
    # Never infer an edge from the other tools that happen to be present.
    available = []
    optional_occurrences = defaultdict(int)
    for step in ordered:
        tool = registry.get(step.tool_name)
        state = states[step.step_id]
        function = state.arguments.get('function_name')
        for port in tool.input_ports.values():
            if port.minimum_items or port.name in state.target_ports:
                continue
            selectors = [s.selector for s in port.request_sources if s.selector in request.inputs
                         and request_source_applies(tool, s.selector, function)]
            if len(selectors) > 1:
                _raise_compile("AMBIGUOUS_REQUEST_INPUT", "Choose one supplied input for this operand.",
                               diagnostic_fields=dict(step_id=step.step_id, tool_name=tool.name, target_port=port.name))
            if selectors:
                available.append((step, port, selectors[0]))
                if not port.required:
                    optional_occurrences[selectors[0]] += 1

    for step, port, selector in available:
        if not port.required:
            if selector in explicit_optional_inputs:
                continue
            if optional_occurrences[selector] > 1:
                _raise_compile("AMBIGUOUS_OPTIONAL_INPUT_SCOPE", "Choose the operation for this setting.",
                               diagnostic_fields=dict(step_id=step.step_id, tool_name=step.tool_name,
                                                      target_port=port.name, input_name=selector))
        _bind_request_group(request.inputs, step, states[step.step_id], port, selector)

    for step in ordered:
        state = states[step.step_id]
        tool = registry.get(step.tool_name)
        for name in state.request_inputs:
            if not request_source_applies(tool, name, state.arguments.get('function_name')):
                _raise_compile('UNAUTHORIZED_REQUEST_INPUT',
                    'Function-qualified request input belongs to another selected function.',
                    diagnostic_fields={'step_id': step.step_id, 'tool_name': step.tool_name,
                                       'input_name': name})

    if bindings:
        prepared_values = {} if context is None else {
            (row['step_id'], row['tool'], row.get('native_function'), row['argument']): row['value']
            for row in context.task.get('prepared_parameter_values', ())
        }
        for step_id, values in bindings.items():
            if step_id not in states:
                raise SemanticPlanCompileError('UNKNOWN_DEPENDENCY', 'Binding names an unknown step.')
            tool = registry.get(semantic_steps[step_id].tool_name)
            state = states[step_id]
            for name, value in values.items():
                argument = tool.required_arguments.get(name, tool.optional_arguments.get(name))
                fields = dict(step_id=step_id, tool_name=tool.name, argument_name=name)
                if (argument is None or argument.planning is None
                        or not argument.planning.is_direct_scientific_parameter
                        or isinstance(value, (StepOutputRef, PriorOutputRef))
                        or name == 'function_name' and name in state.arguments):
                    raise SemanticPlanCompileError('INVALID_REQUEST_BINDING',
                        'Answer overlay cannot replace source identity or a selected method.', diagnostic_fields=fields)
                # Preparation ownership permits normalization. The exact captured
                # question, projected with its value and scope, authorizes the answer.
                key = (step_id, tool.name, state.arguments.get('function_name'), name)
                if name in tool.application_inputs or prepared_values:
                    if key not in prepared_values or _serialize(value) != _serialize(prepared_values[key]):
                        raise SemanticPlanCompileError('INVALID_REQUEST_BINDING',
                            'Answer does not match the captured parameter and operation.', diagnostic_fields=fields)
                if name != 'function_name' and not parameter_matches(
                        (AnalyzedOperation(step_id, tool.name, state.arguments, ()),),
                        dict(tool=tool.name, argument=name), registry, {}):
                    raise SemanticPlanCompileError('INVALID_REQUEST_BINDING',
                        'Answer parameter does not apply to the selected operation.', diagnostic_fields=fields)
                try:
                    argument.validate(name, value)
                except ValueError as exc:
                    raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Invalid typed requirement answer.',
                        diagnostic_fields=fields) from exc
                if name == 'kwargs':
                    value = {**state.arguments.get(name, {}), **value}
                state.arguments[name] = value

    # Structured values override planner values, but the selected scoped request
    # ports still identify the native function on this particular operation.
    for step in canonical_candidate.steps:
        functions = {row['native_function'] for row in settings if row.get('native_function')
            and row['tool'] == step.tool_name and any(isinstance(source, SemanticRequestInputSource)
                and source.input_name == row['input_name'] and source.target_port == row['argument']
                for source in step.sources)}
        if functions:
            arguments = states[step.step_id].arguments
            if len(functions) != 1 or arguments.get('function_name', next(iter(functions))) not in functions:
                raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Selected sources name conflicting native functions.')
            arguments.setdefault('function_name', next(iter(functions)))

    from .native_parameters import bind_structured_parameters, quoted_parameters
    parameter_questions = {}
    try:
        selected = {step.step_id: (step.tool_name, states[step.step_id].arguments) for step in candidate.steps}
        quotes = quoted_parameters(candidate, selected, registry, context)
        selected, explicit_arguments, deferred_preparation = bind_structured_parameters(
            selected, settings, registry, original_inputs, quotes=quotes, questions=parameter_questions)
    except SemanticPlanCompileError:
        raise
    except ValueError as exc:
        raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Invalid explicit parameter binding.') from exc
    for step_id, (_, arguments) in selected.items():
        states[step_id].arguments = arguments
    for step in candidate.steps:
        tool = registry.get(step.tool_name)
        state = states[step.step_id]
        arguments = state.arguments
        historical = {s.target_port: s for s in step.sources if isinstance(s, SemanticContextSource)}
        if tool.semantic_planning is None or not historical and resolve_ports is None:
            continue
        scientific = tool.selected_scientific_contract(arguments)
        exact = _selected_operands(tool, scientific, arguments, context, registry)
        required = scientific.parameters.get('required_ports', ())
        # A supplied reference is an operand in its own right. Only displace
        # a proposal that conflicts with its role or a researcher selection.
        for port in tool.semantic_planning.consumer_ports:
            source = historical.get(port.name)
            current = arguments.get(port.members[0].field_name)
            if source is None or not isinstance(current, PriorOutputRef):
                continue
            options = exact.get(port.name, ())
            proposal = source.handle is not None and resolve_ports is not None
            conflicting = options and (current.binding not in options or proposal and len(options) > 1)
            if not conflicting and port.name in historical_ports(tool, current.binding, scientific, registry):
                continue
            if not proposal:
                _raise_compile('EXPLICIT_INPUT_CONFLICT', 'Historical source conflicts with its scientific role.',
                    diagnostic_fields=dict(step_id=step.step_id, tool_name=tool.name, target_port=port.name))
            for member in port.members:
                arguments.pop(member.field_name)
            state.target_ports.discard(port.name)
            state.lineages.pop(port.name, None)
        if resolve_ports is None:
            continue
        for port in tool.semantic_planning.consumer_ports:
            if any(m.field_name in arguments for m in port.members):
                continue
            if not (port.request_sources and port.name in tool.source_input_types or port.accepted_upstream_types):
                continue
            additions = resolve_ports(tool, port, arguments, step_id=step.step_id,
                required=port.required or port.name in required)
            if not additions:
                continue
            if set(additions) != {member.field_name for member in port.members}:
                raise ValueError('Scientific context did not supply a complete consumer port.')
            references = [value for value in additions.values() if isinstance(value, PriorOutputRef)]
            if references:
                binding = references[0].binding
                channel = channel_for(binding, tool.name, port.name, registry)
                expected = {member.argument_name: PriorOutputRef(binding, member.output_key)
                            for member in channel.members}
                if additions != expected:
                    raise ValueError('Scientific context changed an atomic accepted port.')
                try:
                    validate_binding(binding, registry=registry)
                except (ValueError, OSError) as exc:
                    raise SemanticPlanCompileError('PRIOR_OUTPUT_INVALID',
                        'The accepted scientific input could not be verified.') from exc
                if (port.name not in historical_ports(tool, binding, scientific, registry)
                        or port.name in exact and binding not in exact[port.name]):
                    _raise_compile('EXPLICIT_INPUT_CONFLICT', 'Resolver substituted a selected historical operand.')
                lineage = channel.required_lineage
            else:
                roles = {source.lineage for source in port.request_sources}
                lineage = next(iter(roles)) if len(roles) == 1 else None
            arguments.update(additions)
            state.target_ports.add(port.name)
            if lineage is not None:
                state.lineages[port.name] = lineage
    blocked_lineages = []
    for step in ordered:
        state = states[step.step_id]
        for producer_step_id, channel in state.channel_sources:
            lineage = None
            if channel.producer_lineage_port is not None:
                lineage = states[producer_step_id].lineages.get(
                    channel.producer_lineage_port
                )
            if lineage is None and channel.producer_lineage_port is not None:
                producer_state = states[producer_step_id]
                dependencies = [(origin, port) for consumer, target, origin, port in blocked_lineages
                                if consumer == producer_step_id and target == channel.producer_lineage_port]
                if dependencies or channel.producer_lineage_port not in producer_state.target_ports:
                    blocked_lineages.extend((step.step_id, channel.target_port, origin, port) for origin, port in
                        (dependencies or [(producer_step_id, channel.producer_lineage_port)]))
                    continue
            if (
                channel.required_lineage is not None
                and lineage is not channel.required_lineage
            ):
                _raise_compile(
                    "BROKEN_BRANCH_LINEAGE",
                    f"Source for {step.tool_name}.{channel.target_port} does not "
                    f"carry required {channel.required_lineage.value!r} lineage.",
                    diagnostic_fields={
                        "step_id": step.step_id,
                        "tool_name": step.tool_name,
                        "target_port": channel.target_port,
                        "producer_step_id": producer_step_id,
                        "source_port": channel.source_port,
                    },
                )
            if lineage is not None:
                existing = state.lineages.get(channel.target_port)
                if existing is not None and existing is not lineage:
                    _raise_compile(
                        "CONFLICTING_BRANCH_LINEAGE",
                        f"Target {step.tool_name}.{channel.target_port} receives "
                        "conflicting branch lineage.",
                        diagnostic_fields={
                            "step_id": step.step_id,
                            "tool_name": step.tool_name,
                            "target_port": channel.target_port,
                            "producer_step_id": producer_step_id,
                            "source_port": channel.source_port,
                        },
                    )
                state.lineages[channel.target_port] = lineage

    # This policy belongs to AI semantic planning, after exact researcher binding.
    # Native Functions builds its own explicit plan and never enters this compiler.
    from .native_parameters import coordinate_native_parameters, select_native_parameters
    for step in candidate.steps:
        arguments=states[step.step_id].arguments
        states[step.step_id].arguments=select_native_parameters(registry.get(step.tool_name), arguments)
    from .scientific_inputs import ScientificDiagnostic
    try:
        coordinated=coordinate_native_parameters({
            step.step_id:(step.tool_name,states[step.step_id].arguments) for step in candidate.steps
        },registry)
    except ScientificDiagnostic as exc:
        raise SemanticPlanCompileError(exc.code,str(exc)) from exc
    for step_id,(_,arguments) in coordinated.items():
        states[step_id].arguments=arguments
    selected_argument_names = {
        argument_name
        for step in candidate.steps
        for argument_name in (
            *registry.get(step.tool_name).required_arguments,
            *registry.get(step.tool_name).optional_arguments,
        )
    }
    for step in candidate.steps:
        tool = registry.get(step.tool_name)
        function = states[step.step_id].arguments.get('function_name')
        for name in tool.source_input_types:
            for source in tool.input_ports[name].request_sources:
                if source.selector in request.inputs and request_source_applies(tool, source.selector, function):
                    selected_argument_names.update(m.input_name for m in source.members)
    bound_request_inputs = {
        input_name
        for state in states.values()
        for input_name in state.request_inputs
    }
    unauthorized = sorted(
        input_name
        for input_name in request.inputs
        if input_name in selected_argument_names
        and input_name not in bound_request_inputs
    )
    if unauthorized:
        _raise_compile(
            "UNUSED_REQUEST_INPUT",
            "Selected tools have no explicit compiler use for matching request "
            f"inputs {unauthorized}.",
            diagnostic_fields={"input_name": unauthorized[0]},
        )

    requirements = []
    candidate_id = candidate_identity(canonical_candidate)
    # Supplied values and function output availability are independently checkable
    # even if another operation has absent scalars or owner-managed inputs.
    for step in candidate.steps:
        try:
            registry.validate_arguments(step.tool_name, states[step.step_id].arguments, require_complete=False)
        except ValueError as exc:
            raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Invalid supplied arguments.',
                diagnostic_fields=dict(step_id=step.step_id, tool_name=step.tool_name)) from exc
        for producer_id, channel in states[step.step_id].channel_sources:
            producer = semantic_steps[producer_id]
            owner = registry.get(producer.tool_name)
            arguments = states[producer_id].arguments
            if arguments.get('function_name') is not None:
                if not owner.publishes(arguments, (member.output_key for member in channel.members)):
                    raise SemanticPlanCompileError('WRONG_SOURCE_PORT', 'The selected native function cannot publish this source.',
                        diagnostic_fields=dict(step_id=step.step_id, tool_name=step.tool_name,
                            producer_step_id=producer_id, source_port=channel.source_port, target_port=channel.target_port))
    for step in ordered:
        tool = registry.get(step.tool_name)
        state = states[step.step_id]
        if tool.native_functions is not None:
            # Check conflicts with explicit kwargs after request binding,
            # independent of source order.
            choices = {
                next(port.members[0].field_name for port in tool.semantic_planning.consumer_ports
                     if port.name == source.target_port): source.choice
                for source in step.sources if isinstance(source, SemanticRegisteredChoiceSource)
            }
            for name, value in choices.items():
                if name == 'function_name' or name in explicit_arguments.get(step.step_id, ()) or name not in state.arguments:
                    continue
                kwargs = state.arguments.get('kwargs', {})
                if name in kwargs and kwargs[name] != value:
                    _raise_compile('EXPLICIT_PARAMETER_CONFLICT',
                        'A registered native choice conflicts with supplied native kwargs.')
        for (consumer, name, member), choices in parameter_questions.items():
            if consumer == step.step_id:
                requirement = ScientificRequirement(candidate_id, step.step_id, step.tool_name,
                    state.arguments.get('function_name'), name, name, 'scalar', member=member,
                    choices=tuple(choices))
                if not any(row.requirement_id == requirement.requirement_id for row in requirements):
                    requirements.append(requirement)
    if deferred_preparation:
        from .native_parameters import kwarg_scope_id, parameter_matches
        for index, row in enumerate(settings):
            matches = parameter_matches(tuple(AnalyzedOperation(step.step_id, step.tool_name,
                states[step.step_id].arguments, ()) for step in candidate.steps), row, registry,
                {} if context is None else context.task.get('parameter_sources', {}))
            if len(matches) > 1:
                member = (next(iter(row['value'])) if row['argument'] == 'kwargs'
                          and row.get('native_function') is None and len(row['value']) == 1
                          and registry.get(row['tool']).native_functions is not None else None)
                scope = kwarg_scope_id(row) if member is not None else '@scope:' + str(index)
                requirements.append(ScientificRequirement(candidate_id, scope, row['tool'],
                    row.get('native_function'), row['argument'], row['argument'], 'scope', member=member,
                    choices=tuple(step.step_id for step in matches)))
    operations = tuple(AnalyzedOperation(step.step_id, step.tool_name, states[step.step_id].arguments,
        tuple(dict.fromkeys((*states[step.step_id].dependencies, *step.control_dependencies,
            *(v.step_id for v in states[step.step_id].arguments.values() if isinstance(v, StepOutputRef))))))
        for step in ordered)
    return CandidateAnalysis(canonical_candidate, AnalysisDisposition.RESOLVED,
        operations, tuple(requirements), blocked_lineages=tuple(blocked_lineages))


def prepare_analysis(analysis, registry, prepare_inputs=None):
    """Finish already resolved operations in dependency order, without rebinding the DAG."""
    if analysis.error:
        return analysis
    try:
        return _prepare_operations(analysis, registry, prepare_inputs)
    except SemanticPlanCompileError as exc:
        return CandidateAnalysis(analysis.candidate, AnalysisDisposition.INVALID, error=exc)


def _prepare_operations(analysis, registry, prepare_inputs):
    from .native_parameters import missing_clustering_parameters, required_thresholds
    from .scientific_inputs import ScientificDiagnostic, missing_contract_ports
    from agent.schemas import PriorOutputRef

    candidate_id = analysis.candidate_id
    requirements = [replace(r, candidate_id=candidate_id) for r in analysis.requirements]
    if any(r.kind == 'scope' for r in requirements):
        prepare_inputs = None
    operations = {op.step_id: op for op in analysis.operations}
    new_dependencies = False
    sources = {key: (op.tool_name, op.arguments) for key, op in operations.items()}
    selected = MappingProxyType(sources)
    for step in analysis.operations:
        tool = registry.get(step.tool_name)
        application_inputs = tool.application_inputs
        arguments = {k: v if k in tool.ordered_arguments or isinstance(v, (StepOutputRef, PriorOutputRef)) else _serialize(v)
                     for k, v in step.arguments.items()}
        if prepare_inputs is not None:
            # An owner may fill absent settings from a selected, verified parent.
            # Existing explicit settings retain the ordinary conflict checks.
            selection = tool.selected_scientific_contract(arguments).selection
            application_inputs = application_inputs.union(
                key for key in selection.get('inherited_parameters', ()) if key not in arguments)
            prepared = prepare_inputs(tool, dict(arguments), selected, step_id=step.step_id)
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
                producer = operations.get(value.step_id)
                if producer is None:
                    raise SemanticPlanCompileError('UNKNOWN_DEPENDENCY', 'Unknown prepared dependency.')
                owner = registry.get(producer.tool_name)
                producer_args = operations[producer.step_id].arguments
                if producer_args.get('function_name') is not None:
                    if not owner.publishes(producer_args, (value.output_key,)):
                        raise SemanticPlanCompileError('WRONG_SOURCE_PORT', 'Materialized dependency cannot be published by this function.')
            arguments = prepared
            sources[step.step_id] = (step.tool_name, MappingProxyType(prepared))
            extra = [v.step_id for v in prepared.values()
                     if isinstance(v, StepOutputRef) and v.step_id not in step.dependencies]
            new_dependencies |= bool(extra)
            operations[step.step_id] = replace(step, arguments=prepared,
                dependencies=tuple(dict.fromkeys((*step.dependencies, *extra))))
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
        for condition in missing_clustering_parameters(tool, arguments):
            requirements.append(ScientificRequirement(candidate_id, step.step_id, step.tool_name,
                condition['native_function'], condition['argument'], condition['argument'], 'scalar', member=condition['member']))
        try:
            missing_thresholds = required_thresholds(tool, arguments)
        except ScientificDiagnostic as exc:
            raise SemanticPlanCompileError(exc.code, str(exc),
                diagnostic_fields=dict(step_id=step.step_id, tool_name=step.tool_name)) from exc
        for name in missing_thresholds:
            requirements.append(ScientificRequirement(candidate_id, step.step_id, step.tool_name,
                arguments.get('function_name'), name, name, 'scalar'))
    operations = (tuple(_dependency_order(operations, lambda name: operations[name].dependencies))
                  if new_dependencies else tuple(operations.values()))
    unique = {}
    for requirement in requirements:
        unique.setdefault(requirement.requirement_id, requirement)
    requirements = tuple(unique.values())
    blocked_checks = []
    for step in operations:
        missing = tuple(r.requirement_id for r in requirements if r.step_id == step.step_id)
        if missing:
            blocked_checks.append((step.step_id + ':complete_arguments', missing))
    for consumer, target, producer, port in analysis.blocked_lineages:
        dependencies = tuple(r.requirement_id for r in requirements if r.step_id == producer and r.port == port)
        if not dependencies:
            raise SemanticPlanCompileError('BROKEN_BRANCH_LINEAGE', 'Required source lineage is unavailable.')
        blocked_checks.append((consumer + ':lineage:' + target, dependencies))
    return CandidateAnalysis(analysis.candidate, AnalysisDisposition.NEEDS_INPUT if requirements else AnalysisDisposition.COMPLETE,
        operations, requirements, tuple(blocked_checks))


def resolve_candidate(request, candidate, registry, *, bindings=None, resolve_ports=None):
    """Resolve the proposed graph, leaving owner preparation to the caller."""
    try:
        return _analyze_candidate(request, candidate, registry, bindings=bindings, resolve_ports=resolve_ports)
    except SemanticPlanCompileError as exc:
        return CandidateAnalysis(candidate, AnalysisDisposition.INVALID, error=exc)


def analyze_candidate(request, candidate, registry, *, bindings=None, prepare_inputs=None, resolve_ports=None):
    """Analyze a candidate without ever constructing an executable AgentPlan."""
    analysis = resolve_candidate(request, candidate, registry, bindings=bindings, resolve_ports=resolve_ports)
    result = prepare_analysis(analysis, registry, prepare_inputs)
    if not result.requirements:
        return result
    from .preparation_dependencies import requirement_sources
    scopes = requirement_sources((r.step_id for r in result.requirements), result.operations, registry)
    return replace(result, requirements=tuple(replace(r, **scopes[r.step_id]) for r in result.requirements))


def compile_semantic_plan(request, candidate, registry, *,
                          planner_name='semantic-compiler-contract', bindings=None, prepare_inputs=None):
    """Strict materialization uses exactly the same analysis as preparation."""
    if prepare_inputs is None:
        from .active_context import prepare_selected_inputs
        prepare_inputs = prepare_selected_inputs
    analysis = analyze_candidate(request, candidate, registry,
                                 bindings=bindings, prepare_inputs=prepare_inputs)
    return compile_analysis(request, analysis, registry, planner_name=planner_name)


def compile_analysis(request, analysis, registry, *, planner_name='semantic-compiler-contract'):
    if analysis.error is not None:
        raise analysis.error
    if analysis.disposition is AnalysisDisposition.RESOLVED:
        raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Scientific preparation has not completed.')
    if analysis.disposition is not AnalysisDisposition.COMPLETE:
        first = analysis.requirements[0]
        missing = [r.argument for r in analysis.requirements if r.step_id == first.step_id]
        raise SemanticPlanCompileError('MISSING_REQUIRED_SOURCE',
            f'Semantic step {first.step_id!r} has unresolved required arguments {missing}.',
            diagnostic_fields=dict(step_id=first.step_id, tool_name=first.tool_name,
                                   target_port=first.port, argument_names=missing))
    compiled_steps = isolate_output_directories(tuple(PlanStep(
        step_id=op.step_id, tool_name=op.tool_name, arguments=op.arguments,
        depends_on=op.dependencies) for op in analysis.operations))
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
