"""Dependency-ordered, registry-bound execution of preflighted Agent plans."""

from __future__ import annotations

from dataclasses import dataclass, replace
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import math
from time import perf_counter
from typing import Callable, Mapping, Sequence, cast

from agent.schemas.orchestration import argument_items
from agent.schemas import (
    AgentError,
    AgentPlan,
    ErrorCategory,
    ExecutionTraceEvent,
    JsonValue,
    PlanStep,
    StepExecutionResult,
    StepOutputRef,
    StepStatus,
    TraceEventType,
    VerificationCheck,
    VerificationResult,
)

from .registry import ToolArgumentError, ToolRegistry, UnknownToolError
from .error_policy import (
    build_recovery_policy_snapshot,
    classified_agent_error,
    decide_same_step_recovery,
)
from .verifier import verify_step


def retain_plan_outputs(plan, selections):
    """A captured scientific output ends the current-object handoff."""
    required = {row.step_id for row in selections}
    return replace(plan, steps=tuple(replace(step, materialize=True)
        if step.step_id in required else step for step in plan.steps))


@dataclass(frozen=True)
class RecoveryPolicy:
    """Strict upper bound for explicitly permitted same-argument retries."""

    max_attempts_per_step: int = 2

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_attempts_per_step, bool)
            or not isinstance(self.max_attempts_per_step, int)
            or self.max_attempts_per_step < 1
        ):
            raise ValueError("`max_attempts_per_step` must be a positive integer.")


@dataclass(frozen=True)
class ExecutionOutcome:
    """Executor-owned data used by AgentRuntime to build its final result."""

    step_results: tuple[StepExecutionResult, ...]
    errors: tuple[AgentError, ...]
    trace: tuple[ExecutionTraceEvent, ...]
    cancelled: bool = False


@dataclass(frozen=True)
class ExecutionProgress:
    """Immutable executor transition emitted for optional durable checkpointing."""

    phase: str
    preflight: VerificationResult
    step_results: tuple[StepExecutionResult, ...]
    errors: tuple[AgentError, ...]
    trace: tuple[ExecutionTraceEvent, ...]
    cancelled: bool = False


ExecutionCheckpoint = Callable[[ExecutionProgress], None]
CancellationCheck = Callable[[], str | None]
ExecutionInputGuard = Callable[[PlanStep, Mapping[str, object]], None]
_preflighted = ContextVar('agent_preflighted', default=None)
_execution_input_guard: ContextVar[ExecutionInputGuard | None] = ContextVar(
    'agent_execution_input_guard', default=None)


@contextmanager
def execution_input_guard(guard: ExecutionInputGuard | None):
    """Repository-owned input admission scoped to one application operation.

    The callback is never a plan/provider field or persistent scientific proof.
    Registered scientific owners retain their content and source-snapshot checks.
    """
    if guard is not None and not callable(guard):
        raise TypeError('Execution input guard must be callable or None.')
    token = _execution_input_guard.set(guard)
    try:
        yield
    finally:
        _execution_input_guard.reset(token)


class _TraceRecorder:
    def __init__(self) -> None:
        self._events: list[ExecutionTraceEvent] = []

    @property
    def events(self) -> tuple[ExecutionTraceEvent, ...]:
        return tuple(self._events)

    def add(
        self,
        event_type: TraceEventType,
        message: str,
        *,
        step_id: str | None = None,
        attempt: int | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        self._events.append(
            ExecutionTraceEvent(
                sequence=len(self._events),
                event_type=event_type,
                timestamp=_utc_now(),
                message=message,
                step_id=step_id,
                attempt=attempt,
                details=details or {},
            )
        )

    def extend(self, events: tuple[ExecutionTraceEvent, ...]) -> None:
        for event in events:
            self._events.append(
                ExecutionTraceEvent(
                    sequence=len(self._events),
                    event_type=event.event_type,
                    timestamp=event.timestamp,
                    message=event.message,
                    step_id=event.step_id,
                    attempt=event.attempt,
                    details=event.details,
                )
            )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _copy_json_value(value: object, path: str) -> JsonValue:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite float.")
        return value
    if isinstance(value, Mapping):
        copied: dict[str, JsonValue] = {}
        for key, nested in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} contains a non-string mapping key.")
            copied[key] = _copy_json_value(nested, f"{path}.{key}")
        return copied
    if isinstance(value, (list, tuple)):
        return tuple(
            _copy_json_value(nested, f"{path}[{index}]")
            for index, nested in enumerate(value)
        )
    raise TypeError(f"{path} contains unsupported value {type(value).__name__}.")


def _copy_json_mapping(value: object, path: str) -> dict[str, JsonValue]:
    copied = _copy_json_value(value, path)
    if not isinstance(copied, Mapping):
        raise TypeError(f"{path} must be a mapping.")
    return dict(copied)


def _fingerprint_json_mapping(value: Mapping[str, JsonValue]) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _preflight_failure(
    plan: AgentPlan,
    failures: list[tuple[str, str, str]],
    checks: list[VerificationCheck],
) -> VerificationResult:
    code, step_id, message = failures[0]
    tool_name = next(
        (step.tool_name for step in plan.steps if step.step_id == step_id), None
    )
    return VerificationResult(
        passed=False,
        target_type="plan",
        target_id=plan.plan_id,
        checks=tuple(checks),
        error=classified_agent_error(
            category=ErrorCategory.INTERNAL_AGENT_ERROR,
            code=code,
            step_id=step_id or None,
            tool_name=tool_name,
            details={
                "failed_step_ids": tuple(
                    failure[1] for failure in failures if failure[1]
                ),
                "failure_count": len(failures),
            },
            safe_fallback_message="Plan preflight failed.",
        ),
    )


def _check_execution_inputs(step, arguments):
    guard = _execution_input_guard.get()
    if guard is not None:
        try:
            guard(step, arguments)
        except (ValueError, OSError) as exc:
            raise _ReferenceResolutionError(
                'LOCAL_RESOURCE_INTEGRITY_INVALID', 'A selected scientific input changed during execution.'
            ) from exc


class _ReferenceResolutionError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class _CompletedStepValidationError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        step_id: str | None = None,
        category: ErrorCategory = ErrorCategory.VERIFICATION_ERROR,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.step_id = step_id
        self.category = category


class PlanExecutor:
    """Execute a complete plan sequentially through an immutable ToolRegistry."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        recovery_policy: RecoveryPolicy | None = None,
    ) -> None:
        if not isinstance(registry, ToolRegistry):
            raise TypeError("`registry` must be a ToolRegistry.")
        if recovery_policy is not None and not isinstance(
            recovery_policy, RecoveryPolicy
        ):
            raise TypeError("`recovery_policy` must be a RecoveryPolicy or None.")
        self._registry = registry
        self._recovery_policy = (
            recovery_policy if recovery_policy is not None else RecoveryPolicy()
        )

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @property
    def recovery_policy(self) -> RecoveryPolicy:
        return self._recovery_policy

    def execution_units(self, plan, *, already_published=()):
        """Follow only exclusive current-object edges in the compiled order."""
        from agent.tools.analysis.native_matrix import MatrixPackage, HANDOFF_ARGUMENTS

        steps = plan.stable_topological_steps()
        consumers = {step.step_id: set() for step in steps}
        for step in steps:
            for dependency in step.depends_on:
                consumers[dependency].add(step.step_id)
        units = []
        for step in steps:
            spec = self._registry.get(step.tool_name)
            owner = getattr(getattr(spec.durable_hooks, 'execute', None), '__self__', None)
            previous = units[-1][-1] if units else None
            args = step.arguments
            if (previous is not None and not previous.materialize
                    and previous.step_id not in already_published and step.step_id not in already_published
                    and previous.tool_name == step.tool_name and isinstance(owner, MatrixPackage)
                    and all(owner.can_handoff(item.arguments) and not item.arguments.get('continuous_operations')
                            for item in (previous, step))
                    and consumers[previous.step_id] == {step.step_id}
                    and step.depends_on == (previous.step_id,)
                    and isinstance(args.get('output_dir'), str)
                    and args.get('input_path') == StepOutputRef(previous.step_id, 'matrix_path')
                    and args.get('input_sha256') in (None, StepOutputRef(previous.step_id, 'matrix_sha256'))
                    and not (set(args) - HANDOFF_ARGUMENTS - {'input_path', 'input_sha256', 'output_dir'})):
                units[-1].append(step)
            else:
                units.append([step])
        return tuple(tuple(unit) for unit in units)

    @staticmethod
    def recorded_unit(steps, terminal):
        """Locate the compiled operations described by a durable unit receipt."""
        successors = terminal.resolved_arguments.get('continuous_operations')
        if not successors or 'step_id' not in successors[0]:
            return (steps[terminal.step_id],)
        members = tuple(steps[op['step_id']] for op in successors)
        entry, = members[0].depends_on
        return (steps[entry], *members)

    def resolve_unit(self, unit, verified, trace):
        first, last = unit[0], unit[-1]
        args = self._resolve_arguments(first, verified, trace)
        if len(unit) > 1:
            from agent.tools.analysis.native_matrix import HANDOFF_ARGUMENTS
            args['output_dir'] = last.arguments['output_dir']
            args['continuous_operations'] = [
                dict(step_id=step.step_id, **{k: _copy_json_value(v, k) for k, v in step.arguments.items()
                                             if k in HANDOFF_ARGUMENTS})
                for step in unit[1:]]
        return args

    @staticmethod
    def unit_members(unit, accepted):
        """Project actual operation outcomes from the unit's verified receipt."""
        if len(unit) == 1:
            return ()
        operations = accepted.result['scientific_operations']
        if len(unit) != len(operations):
            raise ValueError('Accepted native unit omitted a scientific operation.')
        members = []
        for step, operation in zip(unit[:-1], operations[:-1], strict=True):
            if operation['function_name'].partition('.')[2] != step.arguments['function_name']:
                raise ValueError('Accepted native operation differs from the plan.')
            from agent.schemas.orchestration import _serialize
            parameters = {k: _serialize(v) for k, v in step.arguments.items()
                          if k not in ('input_path', 'input_sha256', 'output_dir')}
            members.append(StepExecutionResult(step.step_id, step.tool_name, StepStatus.SUCCEEDED,
                attempt_count=accepted.attempt_count, resolved_arguments=parameters,
                result=dict(_serialize(operation), execution_unit=unit[-1].step_id),
                verification=VerificationResult(passed=True, target_type='step', target_id=step.step_id,
                    checks=(VerificationCheck('verified_unit', True, 'Operation recorded in the verified execution unit.'),)),
                started_at=operation['native_started_at'], finished_at=operation['native_finished_at'],
                duration_seconds=operation['native_seconds']))
        return tuple(members)

    @contextmanager
    def preflight_submission(self, plan):
        """Share the verified immutable plan across reservation and immediate execution."""
        result = self.preflight(plan)
        token = _preflighted.set((self,plan,result))
        try:
            yield result
        finally:
            _preflighted.reset(token)

    def preflight(self, plan: AgentPlan) -> VerificationResult:
        """Validate the entire plan against the registry without side effects."""

        if not isinstance(plan, AgentPlan):
            raise TypeError("`plan` must be an AgentPlan.")

        checks: list[VerificationCheck] = []
        failures: list[tuple[str, str, str]] = []
        try:
            plan.stable_topological_steps()
        except ValueError as exc:
            checks.append(
                VerificationCheck("plan_structure", False, f"Invalid plan: {exc}")
            )
            failures.append(("INVALID_PLAN_STRUCTURE", "", str(exc)))
        else:
            checks.append(
                VerificationCheck(
                    "plan_structure", True, "Plan dependency structure is valid."
                )
            )

        steps_by_id = {step.step_id: step for step in plan.steps}
        from .prior_outputs import validate_step_references
        for step in plan.steps:
            try:
                validate_step_references(step, self._registry)
            except (ValueError, OSError, RuntimeError):
                return _preflight_failure(plan, [("PRIOR_OUTPUT_INVALID", step.step_id,
                    "Historical output identity or compatibility validation failed.")], checks)
        for step in plan.steps:
            try:
                self._registry.validate_arguments(step.tool_name, step.arguments)
            except UnknownToolError as exc:
                checks.append(
                    VerificationCheck(
                        f"{step.step_id}_registry_contract", False, str(exc)
                    )
                )
                failures.append(("UNKNOWN_TOOL", step.step_id, str(exc)))
                continue
            except ToolArgumentError as exc:
                checks.append(
                    VerificationCheck(
                        f"{step.step_id}_registry_contract", False, str(exc)
                    )
                )
                failures.append(("INVALID_TOOL_ARGUMENTS", step.step_id, str(exc)))
                continue
            checks.append(
                VerificationCheck(
                    f"{step.step_id}_registry_contract",
                    True,
                    f"Step {step.step_id!r} arguments satisfy the registry contract.",
                )
            )

            for argument_name, index, argument in argument_items(step.arguments):
                if not isinstance(argument, StepOutputRef):
                    continue
                producer = steps_by_id.get(argument.step_id)
                reference_valid = (
                    producer is not None
                    and argument.step_id in step.depends_on
                    and argument.step_id != step.step_id
                )
                if reference_valid and producer is not None:
                    try:
                        producer_spec = self._registry.get(producer.tool_name)
                    except UnknownToolError:
                        reference_valid = False
                    else:
                        reference_valid = (
                            argument.output_key
                            in producer_spec.result_contract.required_fields
                        )
                        if reference_valid and index is not None:
                            port = self._registry.get(step.tool_name).ordered_arguments[argument_name]
                            reference_valid = bool(producer_spec.semantic_planning) and any(
                                port.accepts_output(output)
                                and any(member.name == port.members[0].name and member.field_name == argument.output_key
                                        for member in output.members)
                                for output in producer_spec.available_ports(producer.arguments))
                if reference_valid:
                    checks.append(
                        VerificationCheck(
                            f"{step.step_id}_{argument_name}_reference",
                            True,
                            "Output reference names a declared dependency result key.",
                        )
                    )
                else:
                    message = (
                        f"Step {step.step_id!r} argument {argument_name!r} has an "
                        f"invalid output reference to {argument.step_id!r}."
                    )
                    checks.append(
                        VerificationCheck(
                            f"{step.step_id}_{argument_name}_reference",
                            False,
                            message,
                        )
                    )
                    failures.append(
                        ("INVALID_OUTPUT_REFERENCE", step.step_id, message)
                    )

        if failures:
            return _preflight_failure(plan, failures, checks)
        return VerificationResult(
            passed=True,
            target_type="plan",
            target_id=plan.plan_id,
            checks=tuple(checks),
        )

    def _resolve_arguments(
        self,
        step: PlanStep,
        verified_results: Mapping[str, Mapping[str, JsonValue]],
        trace: _TraceRecorder,
    ) -> dict[str, object]:
        resolved: dict[str, object] = {}
        prior_steps = {}
        def resolve(argument_name, argument):
            from agent.schemas.prior_output import PriorOutputRef
            if isinstance(argument, PriorOutputRef):
                from .prior_outputs import _resolve
                try:
                    value = _copy_json_value(
                        _resolve(argument, self._registry, prior_steps), argument_name)
                except (ValueError, OSError, RuntimeError) as exc:
                    raise _ReferenceResolutionError("PRIOR_OUTPUT_INVALID", "Historical output changed.") from exc
                trace.add(TraceEventType.STEP_EXECUTION, "Resolved exact accepted historical output.",
                          step_id=step.step_id, details={"argument_name": argument_name,
                          "prior_output": argument.to_dict()})
                return value
            if not isinstance(argument, StepOutputRef):
                return argument
            if argument.step_id not in step.depends_on:
                raise _ReferenceResolutionError(
                    "REFERENCE_DEPENDENCY_INVALID",
                    f"Referenced step {argument.step_id!r} is not a declared dependency.",
                )
            producer_result = verified_results.get(argument.step_id)
            if producer_result is None:
                raise _ReferenceResolutionError(
                    "REFERENCE_RESULT_UNAVAILABLE",
                    f"Verified result for step {argument.step_id!r} is unavailable.",
                )
            if argument.output_key not in producer_result:
                raise _ReferenceResolutionError(
                    "REFERENCE_OUTPUT_MISSING",
                    f"Verified step {argument.step_id!r} has no output key "
                    f"{argument.output_key!r}.",
                )
            try:
                resolved_value = _copy_json_value(
                    producer_result[argument.output_key],
                    f"{argument.step_id}.{argument.output_key}",
                )
            except (TypeError, ValueError) as exc:
                raise _ReferenceResolutionError(
                    "REFERENCE_VALUE_INVALID",
                    f"Referenced output is not JSON-safe: {exc}",
                ) from exc
            trace.add(
                TraceEventType.STEP_EXECUTION,
                "Resolved a direct upstream result reference.",
                step_id=step.step_id,
                details={
                    "argument_name": argument_name,
                    "producer_step_id": argument.step_id,
                    "output_key": argument.output_key,
                },
            )
            return resolved_value

        ordered = self._registry.get(step.tool_name).ordered_arguments
        for name, argument in step.arguments.items():
            resolved[name] = ([resolve(name, item) for item in argument] if name in ordered
                              else resolve(name, argument))
        try:
            validated = self._registry.validate_arguments(step.tool_name, resolved)
        except (UnknownToolError, ToolArgumentError) as exc:
            raise _ReferenceResolutionError(
                "RESOLVED_ARGUMENTS_INVALID",
                f"Resolved arguments violate the registry contract: {exc}",
            ) from exc
        return dict(validated)

    def _preflight_failure_outcome(
        self,
        plan: AgentPlan,
        verification: VerificationResult,
        trace: _TraceRecorder,
        preserved_steps: Mapping[str, StepExecutionResult] | None = None,
    ) -> ExecutionOutcome:
        preserved_steps = preserved_steps or {}
        error = verification.error or AgentError(
            ErrorCategory.INTERNAL_AGENT_ERROR,
            "PLAN_PREFLIGHT_FAILED",
            "Plan preflight failed without a structured error.",
        )
        failed_step_id = error.step_id
        now = _utc_now()
        results: list[StepExecutionResult] = []
        for step in plan.steps:
            if step.step_id in preserved_steps:
                results.append(preserved_steps[step.step_id])
                continue
            if step.step_id == failed_step_id:
                step_error = AgentError(
                    category=error.category,
                    code=error.code,
                    message=error.message,
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    exception_type=error.exception_type,
                    recoverable=error.recoverable,
                    attempt=error.attempt,
                    details=error.details,
                    recovery_disposition=error.recovery_disposition,
                )
                status = StepStatus.FAILED
            else:
                step_error = AgentError(
                    ErrorCategory.INTERNAL_AGENT_ERROR,
                    "SKIPPED_AFTER_PREFLIGHT_FAILURE",
                    "Step was not executed because whole-plan preflight failed.",
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    details={"failed_step_id": failed_step_id},
                )
                status = StepStatus.SKIPPED
                trace.add(
                    TraceEventType.STEP_SKIPPED,
                    "Step skipped because whole-plan preflight failed.",
                    step_id=step.step_id,
                    details={"failed_step_id": failed_step_id},
                )
            results.append(
                StepExecutionResult(
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    status=status,
                    error=step_error,
                    started_at=now,
                    finished_at=now,
                    duration_seconds=0.0,
                )
            )
        trace.add(
            TraceEventType.RUN_COMPLETION,
            "Plan execution ended during preflight.",
            details={"status": "FAILED"},
        )
        return ExecutionOutcome(tuple(results), (error,), trace.events)

    from agent.tools.data.authority_context import execution_authorities

    @execution_authorities
    def execute(
        self,
        plan: AgentPlan,
        *,
        completed_steps: Sequence[StepExecutionResult] = (),
        checkpoint: ExecutionCheckpoint | None = None,
        should_cancel: CancellationCheck | None = None,
        durable_run_id: str | None = None,
    ) -> ExecutionOutcome:
        """Preflight and execute a plan, optionally restoring verified steps."""

        if not isinstance(plan, AgentPlan):
            raise TypeError("`plan` must be an AgentPlan.")
        if not isinstance(completed_steps, Sequence) or not all(
            isinstance(result, StepExecutionResult) for result in completed_steps
        ):
            raise TypeError(
                "`completed_steps` must be a sequence of StepExecutionResult values."
            )
        if checkpoint is not None and not callable(checkpoint):
            raise TypeError("`checkpoint` must be callable or None.")
        if durable_run_id is not None and (not isinstance(durable_run_id, str) or not durable_run_id or checkpoint is None):
            raise ValueError('Durable execution identity requires a run ID and checkpoint.')
        if should_cancel is not None and not callable(should_cancel):
            raise TypeError("`should_cancel` must be callable or None.")

        trace = _TraceRecorder()
        completed_by_id = self._validate_completed_step_set(plan, completed_steps)
        trace.add(
            TraceEventType.PLAN_VALIDATION,
            "Whole-plan preflight started.",
            details={"plan_id": plan.plan_id},
        )
        checked = _preflighted.get()
        preflight = (checked[2] if checked and checked[0] is self and checked[1] is plan
                     else self.preflight(plan))
        if not preflight.passed:
            trace.add(
                TraceEventType.PLAN_VALIDATION,
                "Whole-plan preflight failed; no tools were invoked.",
                details={"error_code": preflight.error.code if preflight.error else None},
            )
            outcome = self._preflight_failure_outcome(
                plan,
                preflight,
                trace,
                completed_by_id,
            )
            if checkpoint is not None:
                checkpoint(
                    ExecutionProgress(
                        "PREFLIGHT_FAILED",
                        preflight,
                        outcome.step_results,
                        outcome.errors,
                        outcome.trace,
                    )
                )
            return outcome
        trace.add(
            TraceEventType.PLAN_VALIDATION,
            "Whole-plan preflight succeeded.",
            details={"plan_id": plan.plan_id},
        )
        recovery_policy_snapshot = build_recovery_policy_snapshot(
            plan,
            self._registry,
            max_attempts_per_step=self._recovery_policy.max_attempts_per_step,
        )

        units = self.execution_units(plan, already_published={
            step_id for step_id, saved in completed_by_id.items()
            if saved.result is not None and 'execution_unit' not in saved.result and 'scientific_operations' not in saved.result})
        verified_results: dict[str, Mapping[str, JsonValue]] = {}
        results_by_id: dict[str, StepExecutionResult] = {}
        errors: list[AgentError] = []
        failed = {}
        restore_failed = False
        cancelled = False

        def observe_cancellation(
            boundary: str,
            *,
            step_id: str | None = None,
            attempt: int | None = None,
        ) -> bool:
            nonlocal cancelled
            if cancelled or should_cancel is None:
                return cancelled
            requested_at = should_cancel()
            if requested_at is None:
                return False
            if not isinstance(requested_at, str) or not requested_at:
                raise TypeError(
                    "`should_cancel` must return a non-empty timestamp string or None."
                )
            cancelled = True
            error = AgentError(
                ErrorCategory.CANCELLATION,
                "RUN_CANCELLED",
                "Run cancellation was observed at a cooperative checkpoint.",
                step_id=step_id,
                attempt=attempt,
                details={
                    "requested_at": requested_at,
                    "observed_boundary": boundary,
                },
            )
            errors.append(error)
            details = {
                "requested_at": requested_at,
                "observed_boundary": boundary,
            }
            trace.add(
                TraceEventType.CANCELLATION_REQUESTED,
                "Durable cancellation request was incorporated into execution trace.",
                step_id=step_id,
                attempt=attempt,
                details=details,
            )
            trace.add(
                TraceEventType.CANCELLATION_OBSERVED,
                "Cancellation took effect at a cooperative execution checkpoint.",
                step_id=step_id,
                attempt=attempt,
                details=details,
            )
            return True

        def snapshot() -> tuple[StepExecutionResult, ...]:
            return tuple(
                results_by_id.get(
                    step.step_id,
                    StepExecutionResult(
                        step.step_id,
                        step.tool_name,
                        StepStatus.PENDING,
                    ),
                )
                for step in plan.steps
            )

        def notify(phase: str) -> None:
            if checkpoint is not None:
                checkpoint(
                    ExecutionProgress(
                        phase,
                        preflight,
                        snapshot(),
                        tuple(errors),
                        trace.events,
                        cancelled,
                    )
                )
                if phase == 'STEP_SUCCEEDED':
                    from agent.tools.data.authority_context import current
                    from agent.schemas.verification_authority import VerifiedArtifactAuthority
                    context = current()
                    if context is not None:
                        for saved in results_by_id.values():
                            if saved.verification is not None and saved.verification.artifact_authority is not None:
                                authority = VerifiedArtifactAuthority(saved.verification.artifact_authority)
                                record = authority.record
                                context.accepted[record['publication_path'], record['manifest_sha256']] = {
                                    'record': record, 'identity': authority.identity_sha256}

        def interrupted_operations(arguments, step_id, attempt, outcome):
            if 'continuous_operations' not in arguments:
                return
            from agent.tools.analysis.native_matrix import operation_progress_path
            from agent.tools._file_identity import read_json
            try:
                progress = read_json(operation_progress_path(arguments['output_dir']))
            except FileNotFoundError:
                return
            trace.add(TraceEventType.STEP_EXECUTION, 'Native operation progress at unit interruption.',
                      step_id=step_id, attempt=attempt, details=dict(progress, execution_outcome=outcome))

        try:
            for unit in units:
                step = unit[-1]
                persisted = completed_by_id.get(step.step_id)
                if persisted is None:
                    if any(member.step_id in completed_by_id for member in unit[:-1]):
                        raise _CompletedStepValidationError(
                            'PERSISTED_UNIT_INCOMPLETE', 'A native operation has no accepted execution unit.', step.step_id)
                    continue
                if persisted.status is StepStatus.FAILED:
                    results_by_id[step.step_id] = persisted
                    failed[step.step_id] = step.step_id
                    errors.append(persisted.error)
                    continue
                missing_dependencies = tuple(
                    dependency
                    for dependency in unit[0].depends_on
                    if dependency not in verified_results
                )
                if missing_dependencies:
                    raise _CompletedStepValidationError(
                        "PERSISTED_STEP_DEPENDENCY_MISSING",
                        f"Persisted successful step {step.step_id!r} lacks verified "
                        f"dependencies {missing_dependencies!r}.",
                        step.step_id,
                    )
                try:
                    resolved_arguments = self.resolve_unit(unit, verified_results, trace)
                except _ReferenceResolutionError as exc:
                    raise _CompletedStepValidationError(
                        "PERSISTED_STEP_ARGUMENT_RESOLUTION_FAILED",
                        str(exc),
                        step.step_id,
                    ) from exc
                if _copy_json_mapping(resolved_arguments, 'resolved') != _copy_json_mapping(persisted.resolved_arguments, 'persisted'):
                    raise _CompletedStepValidationError(
                        "PERSISTED_RESOLVED_ARGUMENTS_MISMATCH",
                        f"Persisted resolved arguments for step {step.step_id!r} "
                        "do not match arguments reconstructed from the plan.",
                        step.step_id,
                    )
                if persisted.result is None:
                    raise _CompletedStepValidationError(
                        "PERSISTED_STEP_RESULT_MISSING",
                        f"Persisted successful step {step.step_id!r} has no result.",
                        step.step_id,
                    )
                dependency_results = {
                    dependency: verified_results[dependency]
                    for dependency in unit[0].depends_on
                }
                authority_options = {}
                from .prior_outputs import references
                from agent.tools.scientific_authority import supports_tool, hooks_for_tool
                owned = hooks_for_tool(step.tool_name, self._registry)
                recorded = persisted.verification is not None and persisted.verification.artifact_authority is not None
                if durable_run_id is not None and (
                    step.tool_name in ('annotate_scATAC_cell_types','adopt_scATAC_cell_by_features','build_scATAC_cell_by_features')
                    or (owned is not None and recorded)
                    or (references(plan) and supports_tool(step.tool_name, self._registry) and owned is None)
                ):
                    from .durable_tool_recovery import execution_identity
                    authority_options['authority_execution_identity'] = execution_identity(
                        durable_run_id, plan, step, self._registry.get(step.tool_name))
                verification = verify_step(
                    step,
                    resolved_arguments,
                    persisted.result,
                    self._registry,
                    dependency_results=dependency_results,
                    **authority_options,
                )
                trace.add(
                    TraceEventType.VERIFICATION,
                    "Persisted successful step revalidation succeeded."
                    if verification.passed
                    else "Persisted successful step revalidation failed.",
                    step_id=step.step_id,
                    details={
                        "passed": verification.passed,
                        "resume": True,
                        "error_code": (
                            verification.error.code if verification.error else None
                        ),
                    },
                )
                if not verification.passed:
                    message = (
                        verification.error.message
                        if verification.error is not None
                        else "Persisted step result failed revalidation."
                    )
                    verification_error = verification.error
                    if (
                        verification_error is not None
                        and verification_error.category is ErrorCategory.ENVIRONMENT_ERROR
                    ):
                        raise _CompletedStepValidationError(
                            verification_error.code,
                            message,
                            step.step_id,
                            ErrorCategory.ENVIRONMENT_ERROR,
                        )
                    raise _CompletedStepValidationError(
                        "PERSISTED_STEP_REVALIDATION_FAILED", message, step.step_id
                    )
                recordable = _copy_json_mapping(
                    persisted.result, f"step.{step.step_id}.result"
                )
                verified_results[step.step_id] = recordable
                results_by_id[step.step_id] = StepExecutionResult(
                    step_id=persisted.step_id,
                    tool_name=persisted.tool_name,
                    status=StepStatus.SUCCEEDED,
                    attempt_count=persisted.attempt_count,
                    resolved_arguments=persisted.resolved_arguments,
                    result=recordable,
                    verification=verification,
                    started_at=persisted.started_at,
                    finished_at=persisted.finished_at,
                    duration_seconds=persisted.duration_seconds,
                )
                for member in self.unit_members(unit, results_by_id[step.step_id]):
                    if completed_by_id.get(member.step_id) != member:
                        raise _CompletedStepValidationError(
                            'PERSISTED_UNIT_OPERATION_MISMATCH', 'Operation differs from its accepted unit.', member.step_id)
                    results_by_id[member.step_id] = member
                trace.add(
                    TraceEventType.RECOVERY,
                    "Previously verified step restored without tool execution.",
                    step_id=step.step_id,
                    details={"resume": True},
                )
        except _CompletedStepValidationError as exc:
            tool_name = next(
                (
                    step.tool_name
                    for step in plan.steps
                    if step.step_id == exc.step_id
                ),
                None,
            )
            error = (
                classified_agent_error(
                    category=exc.category,
                    code=exc.code,
                    step_id=exc.step_id,
                    tool_name=tool_name,
                    exception_type=type(exc).__name__,
                    safe_fallback_message=str(exc),
                )
                if exc.category is ErrorCategory.ENVIRONMENT_ERROR
                else AgentError(
                    ErrorCategory.VERIFICATION_ERROR,
                    exc.code,
                    str(exc),
                    step_id=exc.step_id,
                    tool_name=tool_name,
                    exception_type=type(exc).__name__,
                )
            )
            errors.append(error)
            restore_failed = True
            failed[exc.step_id] = exc.step_id
            if exc.step_id is not None:
                persisted = next(
                    (
                        result
                        for result in completed_steps
                        if result.step_id == exc.step_id
                    ),
                    None,
                )
                if persisted is not None:
                    results_by_id[exc.step_id] = persisted
                else:
                    step = next(
                        step for step in plan.steps if step.step_id == exc.step_id
                    )
                    now = _utc_now()
                    results_by_id[exc.step_id] = StepExecutionResult(
                        step_id=step.step_id,
                        tool_name=step.tool_name,
                        status=StepStatus.FAILED,
                        error=error,
                        started_at=now,
                        finished_at=now,
                        duration_seconds=0.0,
                    )
            trace.add(
                TraceEventType.RECOVERY,
                "Persisted successful step could not be restored; no tools invoked.",
                step_id=exc.step_id,
                details={"error_code": exc.code, "resume": True},
            )
        else:
            notify("PREFLIGHT_SUCCEEDED")

        observe_cancellation("after_preflight_and_restoration")

        from .clustering_dependencies import MESSAGE, WAITING, pending_grouping
        planned = {member.step_id: member for member in plan.steps}
        deferred = {}
        deferred_results = {}
        from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
        from contextvars import copy_context

        def execute_unit(unit, parallel):
            # All progress, verification and publication stay on the owning thread.
            step = unit[-1]
            if source := pending_grouping(unit[0], planned, verified_results, deferred):
                for member in unit:
                    # Retain the already resolvable source bindings for ordinary
                    # admission checks, without invoking the scientific consumer.
                    available = {key: value for key, value in member.arguments.items()
                        if not isinstance(value, StepOutputRef) or value.step_id in verified_results}
                    resolved = self._resolve_arguments(
                        replace(member, arguments=available), verified_results, trace)
                    error = AgentError(
                        ErrorCategory.USER_INPUT_ERROR, WAITING, MESSAGE, step_id=member.step_id,
                        tool_name=member.tool_name, details={'search_step_id': source})
                    now = _utc_now()
                    deferred[member.step_id] = source
                    deferred_results[member.step_id] = StepExecutionResult(
                        member.step_id, member.tool_name, StepStatus.SKIPPED,
                        resolved_arguments=resolved, error=error, started_at=now, finished_at=now, duration_seconds=0.0)
                    trace.add(TraceEventType.STEP_SKIPPED, MESSAGE, step_id=member.step_id,
                              details={'reason': WAITING, 'search_step_id': source})
                return
            started_at = _utc_now()
            started_clock = perf_counter()
            trace.add(
                TraceEventType.STEP_EXECUTION,
                "Step dependencies are satisfied.",
                step_id=step.step_id,
                details={"tool_name": step.tool_name},
            )
            try:
                resolved_arguments = self.resolve_unit(unit, verified_results, trace)
            except _ReferenceResolutionError as exc:
                finished_at = _utc_now()
                error = AgentError(
                    ErrorCategory.INTERNAL_AGENT_ERROR,
                    exc.code,
                    str(exc),
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    exception_type=type(exc).__name__,
                )
                results_by_id[step.step_id] = StepExecutionResult(
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    status=StepStatus.FAILED,
                    attempt_count=0,
                    error=error,
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_seconds=max(0.0, perf_counter() - started_clock),
                )
                errors.append(error)
                failed[step.step_id] = step.step_id
                trace.add(
                    TraceEventType.STEP_EXECUTION,
                    "Step failed during output-reference resolution.",
                    step_id=step.step_id,
                    details={"error_code": error.code},
                )
                notify("STEP_FAILED")
                return

            spec = self._registry.get(step.tool_name)
            argument_snapshot = _copy_json_mapping(
                resolved_arguments,
                f"step.{step.step_id}.validated_arguments",
            )
            argument_fingerprint = _fingerprint_json_mapping(argument_snapshot)
            attempt = 0
            returned_result: object | None = None
            tool_error: AgentError | None = None
            while attempt < self._recovery_policy.max_attempts_per_step:
                if observe_cancellation(
                    "before_scientific_attempt",
                    step_id=step.step_id,
                    attempt=attempt + 1,
                ):
                    if tool_error is not None:
                        trace.add(
                            TraceEventType.RECOVERY,
                            "Pending same-step retry was suppressed by cancellation.",
                            step_id=step.step_id,
                            attempt=attempt,
                            details={
                                "classification_code": tool_error.code,
                                "recovery_disposition": (
                                    tool_error.recovery_disposition.value
                                ),
                                "decision": "stop_cancelled",
                                "reason": "cancellation_observed",
                                "attempt": attempt,
                                "max_attempts": (
                                    self._recovery_policy.max_attempts_per_step
                                ),
                                "retry_exhausted": False,
                                "argument_fingerprint": argument_fingerprint,
                                "recovery_policy_fingerprint": (
                                    recovery_policy_snapshot.fingerprint
                                ),
                            },
                        )
                        finished_at = _utc_now()
                        results_by_id[step.step_id] = StepExecutionResult(
                            step_id=step.step_id,
                            tool_name=step.tool_name,
                            status=StepStatus.FAILED,
                            attempt_count=attempt,
                            resolved_arguments=cast(
                                Mapping[str, JsonValue], argument_snapshot
                            ),
                            error=tool_error,
                            started_at=started_at,
                            finished_at=finished_at,
                            duration_seconds=max(
                                0.0, perf_counter() - started_clock
                            ),
                        )
                        errors.insert(len(errors) - 1, tool_error)
                    break
                attempt += 1
                attempt_arguments = _copy_json_mapping(
                    argument_snapshot,
                    f"step.{step.step_id}.attempt_{attempt}_arguments",
                )
                trace.add(
                    TraceEventType.STEP_EXECUTION,
                    "Registered tool attempt started.",
                    step_id=step.step_id,
                    attempt=attempt,
                    details={
                        "tool_name": step.tool_name,
                        "argument_fingerprint": argument_fingerprint,
                        "recovery_policy_fingerprint": (
                            recovery_policy_snapshot.fingerprint
                        ),
                    },
                )
                results_by_id[step.step_id] = StepExecutionResult(
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    status=StepStatus.RUNNING,
                    attempt_count=attempt,
                    resolved_arguments=cast(
                        Mapping[str, JsonValue], argument_snapshot
                    ),
                    started_at=started_at,
                )
                notify("STEP_RUNNING")
                from agent.tools._cancellation import cancellation_scope, ToolWorkCancelled
                from .annotation_runs import child_cancellation_parent
                from .prior_outputs import _STORE
                cancel_path = getattr(_STORE.get(), 'cancellation_path', None)
                cancellation_files = [str(cancel_path(rid)) for rid in (durable_run_id, child_cancellation_parent())
                                      if rid is not None and cancel_path is not None]
                def invoke():
                    with cancellation_scope(should_cancel if parallel else lambda: observe_cancellation(
                            'during_registered_tool',step_id=step.step_id,attempt=attempt),
                            files=cancellation_files):
                        _check_execution_inputs(unit[0], attempt_arguments)
                        from agent.tools.data.authority_context import current
                        from agent.tools.scientific_authority import supports_tool, tool_kind
                        from .durable_tool_recovery import execution_identity
                        if durable_run_id is not None and current() is not None and supports_tool(step.tool_name, self._registry):
                            current().register_execution(tool_kind(step.tool_name, self._registry), attempt_arguments['output_dir'],
                                execution_identity(durable_run_id, plan, step, spec))
                        from .annotation_runs import tool_scope
                        def annotation_checkpoint(details):
                            trace.add(TraceEventType.ANNOTATION_PROGRESS, 'Annotation child progress.',
                                      step_id=step.step_id, details=details)
                            notify('ANNOTATION_PROGRESS')
                        if spec.annotation_children and (durable_run_id is None or checkpoint is None):
                            raise ValueError('Annotation orchestration requires durable Runtime execution.')
                        from agent.tools import training_progress
                        progress_attempt = None
                        if durable_run_id and training_progress.target(step.tool_name, attempt_arguments):
                            progress_attempt = training_progress.identity(durable_run_id,step.step_id,attempt,attempt_arguments['output_dir'])
                        def scientific_evidence(details):
                            trace.add(TraceEventType.STEP_EXECUTION, 'Native scientific stages.',
                                      step_id=step.step_id, attempt=attempt, details=details)
                        with training_progress.scope(progress_attempt, scientific_evidence), tool_scope(plan, step, attempt_arguments, durable_run_id, annotation_checkpoint,
                                        required=bool(spec.annotation_children)):
                            if durable_run_id is not None and spec.durable_hooks is not None:
                                returned_result = spec.durable_hooks.execute(attempt_arguments,
                                    execution_identity(durable_run_id, plan, step, spec))
                            elif len(unit) > 1:
                                returned_result = spec.durable_hooks.execute(attempt_arguments, None)
                            else:
                                returned_result = spec.function(**attempt_arguments)
                        _check_execution_inputs(unit[0], attempt_arguments)
                    return returned_result
                try:
                    if parallel:
                        future = pool.submit(copy_context().run, invoke)
                        yield future
                        returned_result = future.result()
                    else:
                        returned_result = invoke()
                except ToolWorkCancelled:
                    observe_cancellation('during_registered_tool', step_id=step.step_id, attempt=attempt)
                    interrupted_operations(attempt_arguments, step.step_id, attempt, 'cancelled')
                    if not cancelled:
                        raise RuntimeError('Tool cancellation requires observed run cancellation.')
                    finished_at = _utc_now()
                    results_by_id[step.step_id] = StepExecutionResult(
                        step_id=step.step_id,tool_name=step.tool_name,status=StepStatus.FAILED,
                        attempt_count=attempt,resolved_arguments=argument_snapshot,
                        error=errors[-1],started_at=started_at,finished_at=finished_at,
                        duration_seconds=max(0.0,perf_counter()-started_clock))
                    break
                except Exception as exc:
                    interrupted_operations(attempt_arguments, step.step_id, attempt, 'failed')
                    from .annotation_runs import AnnotationCheckpointError
                    from .run_store import CancellationRequestedError
                    if isinstance(exc, (AnnotationCheckpointError, CancellationRequestedError)) and spec.annotation_children:
                        raise
                    if isinstance(exc, _ReferenceResolutionError):
                        tool_error = classified_agent_error(
                            category=ErrorCategory.RESOURCE_ERROR, code=exc.code,
                            tool_name=step.tool_name, step_id=step.step_id, attempt=attempt,
                            safe_fallback_message=str(exc))
                    else:
                        tool_error = self._registry.classify_exception(
                            step.tool_name, exc, step_id=step.step_id, attempt=attempt)

                    trace.add(
                        TraceEventType.STEP_EXECUTION,
                        "Registered tool attempt failed.",
                        step_id=step.step_id,
                        attempt=attempt,
                        details={
                            "error_code": tool_error.code,
                            "recoverable": tool_error.recoverable,
                        },
                    )
                    decision = decide_same_step_recovery(
                        tool_error,
                        attempt=attempt,
                        max_attempts=self._recovery_policy.max_attempts_per_step,
                    )
                    if decision.exhausted:
                        tool_error = replace(
                            tool_error,
                            details={
                                **tool_error.details,
                                "retry_exhausted": True,
                                "attempts": attempt,
                                "max_attempts": (
                                    self._recovery_policy.max_attempts_per_step
                                ),
                                "recovery_policy_fingerprint": (
                                    recovery_policy_snapshot.fingerprint
                                ),
                            },
                        )
                    trace.add(
                        TraceEventType.RECOVERY,
                        "Retry approved with unchanged arguments."
                        if decision.retry
                        else "Same-step recovery stopped.",
                        step_id=step.step_id,
                        attempt=attempt,
                        details={
                            "retry": decision.retry,
                            "decision": decision.decision,
                            "reason": decision.reason,
                            "classification_code": tool_error.code,
                            "recovery_disposition": (
                                tool_error.recovery_disposition.value
                            ),
                            "attempt": attempt,
                            "max_attempts": self._recovery_policy.max_attempts_per_step,
                            "error_code": tool_error.code,
                            "retry_exhausted": decision.exhausted,
                            "argument_fingerprint": argument_fingerprint,
                            "recovery_policy_fingerprint": (
                                recovery_policy_snapshot.fingerprint
                            ),
                        },
                    )
                    if decision.retry:
                        notify("STEP_RUNNING")
                        continue
                    break
                else:
                    tool_error = None
                    trace.add(
                        TraceEventType.STEP_EXECUTION,
                        "Registered tool returned normally.",
                        step_id=step.step_id,
                        attempt=attempt,
                    )
                    break

            if cancelled and returned_result is None and tool_error is None:
                return
            if tool_error is not None:
                finished_at = _utc_now()
                duration = max(0.0, perf_counter() - started_clock)
                results_by_id[step.step_id] = StepExecutionResult(
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    status=StepStatus.FAILED,
                    attempt_count=attempt,
                    resolved_arguments=cast(
                        Mapping[str, JsonValue], argument_snapshot
                    ),
                    error=tool_error,
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_seconds=duration,
                )
                errors.append(tool_error)
                failed[step.step_id] = step.step_id
                trace.add(
                    TraceEventType.STEP_EXECUTION,
                    "Step permanently failed during tool execution.",
                    step_id=step.step_id,
                    attempt=attempt,
                    details={"error_code": tool_error.code},
                )
                notify("STEP_FAILED")
                return

            dependency_results = {
                dependency: verified_results[dependency]
                for dependency in unit[0].depends_on
                if dependency in verified_results
            }
            authority_options = {}
            from agent.tools.scientific_authority import supports_tool
            if durable_run_id is not None and supports_tool(step.tool_name, self._registry):
                from .durable_tool_recovery import execution_identity
                authority_options['authority_execution_identity'] = execution_identity(
                    durable_run_id, plan, step, self._registry.get(step.tool_name))
            from agent.tools.data.authority_context import current
            from .verifier import verification_files
            context = current()
            completed = context.completed_steps if context is not None else None
            files = None
            metadata = {}
            if completed is not None and isinstance(returned_result, Mapping):
                try:
                    files = verification_files(step.tool_name, argument_snapshot, returned_result,
                                               spec.result_contract.required_fields)
                except (OSError, ValueError):
                    pass  # Leave invalid inputs to the owning verifier.
            verification = verify_step(
                step,
                argument_snapshot,
                returned_result,
                self._registry,
                dependency_results=dependency_results,
                verified_metadata=metadata,
                **authority_options,
            )
            trace.add(
                TraceEventType.VERIFICATION,
                "Step result verification succeeded."
                if verification.passed
                else "Step result verification failed.",
                step_id=step.step_id,
                attempt=attempt,
                details={
                    "passed": verification.passed,
                    "error_code": (
                        verification.error.code if verification.error else None
                    ),
                },
            )

            recordable_result: dict[str, JsonValue] | None = None
            try:
                recordable_result = _copy_json_mapping(
                    returned_result, f"step.{step.step_id}.result"
                )
            except (TypeError, ValueError):
                pass

            finished_at = _utc_now()
            duration = max(0.0, perf_counter() - started_clock)

            if not verification.passed:
                error = verification.error or AgentError(
                    ErrorCategory.VERIFICATION_ERROR,
                    "STEP_VERIFICATION_FAILED",
                    "Step result verification failed without a structured error.",
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                )
                results_by_id[step.step_id] = StepExecutionResult(
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    status=StepStatus.FAILED,
                    attempt_count=attempt,
                    resolved_arguments=cast(
                        Mapping[str, JsonValue], argument_snapshot
                    ),
                    result=recordable_result,
                    verification=verification,
                    error=error,
                    started_at=started_at,
                    finished_at=finished_at,
                    duration_seconds=duration,
                )
                errors.append(error)
                failed[step.step_id] = step.step_id
                trace.add(
                    TraceEventType.RECOVERY,
                    "Verification failure is not eligible for automatic rerun.",
                    step_id=step.step_id,
                    attempt=attempt,
                    details={
                        "classification_code": error.code,
                        "recovery_disposition": error.recovery_disposition.value,
                        "decision": "stop_verification_failure",
                        "reason": "verification_failure_after_tool_return",
                        "attempt": attempt,
                        "max_attempts": self._recovery_policy.max_attempts_per_step,
                        "retry_exhausted": False,
                        "argument_fingerprint": argument_fingerprint,
                        "recovery_policy_fingerprint": (
                            recovery_policy_snapshot.fingerprint
                        ),
                    },
                )
                trace.add(
                    TraceEventType.STEP_EXECUTION,
                    "Step failed because its result was not verified.",
                    step_id=step.step_id,
                    attempt=attempt,
                    details={"error_code": error.code},
                )
                notify("STEP_FAILED")
                return

            if recordable_result is None:
                raise RuntimeError(
                    "Verifier passed a result that cannot be recorded as JSON-safe."
                )
            verified_results[step.step_id] = recordable_result
            results_by_id[step.step_id] = StepExecutionResult(
                step_id=step.step_id,
                tool_name=step.tool_name,
                status=StepStatus.SUCCEEDED,
                attempt_count=attempt,
                resolved_arguments=cast(Mapping[str, JsonValue], argument_snapshot),
                result=recordable_result,
                verification=verification,
                started_at=started_at,
                finished_at=finished_at,
                duration_seconds=duration,
            )
            if completed is not None and (files is not None
                    or (verification.artifact_authority or {}).get('schema_version') == 2):
                completed[step.step_id] = (results_by_id[step.step_id], files, metadata)
            for member in self.unit_members(unit, results_by_id[step.step_id]):
                results_by_id[member.step_id] = member
            trace.add(
                TraceEventType.STEP_EXECUTION,
                "Step completed successfully.",
                step_id=step.step_id,
                attempt=attempt,
            )
            notify("STEP_SUCCEEDED")
            observe_cancellation("after_verified_success_checkpoint", step_id=step.step_id, attempt=attempt)

        remaining = [] if restore_failed else [u for u in units if u[-1].step_id not in results_by_id]
        running = {}
        def advance(work):
            future = next(work, None)
            if future is not None:
                running[future] = work

        with ThreadPoolExecutor() as pool:
            while remaining or running:
                for unit in tuple(remaining):
                    if cancelled:
                        remaining.clear()
                        break
                    dependencies = unit[0].depends_on
                    blocked = next((failed[k] for k in dependencies if k in failed), None)
                    if blocked is not None:
                        failed.update((member.step_id, blocked) for member in unit)
                        remaining.remove(unit)
                        continue
                    if any(k not in verified_results and k not in deferred for k in dependencies):
                        continue
                    spec = self._registry.get(unit[-1].tool_name)
                    parallel = len(unit) == 1 and spec.concurrent and not spec.durable_hooks
                    if running and not parallel:
                        continue
                    remaining.remove(unit)
                    advance(execute_unit(unit, parallel and bool(remaining or running)))
                if running:
                    done, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in done:
                        advance(running.pop(future))

        # A deferred prerequisite is derived again from verified outputs on recovery.
        # Publish the ordinary SKIPPED checkpoints only in the terminal result.
        results_by_id.update(deferred_results)
        if cancelled:
            for step in plan.steps:
                if step.step_id in results_by_id:
                    continue
                skipped_error = AgentError(
                    ErrorCategory.CANCELLATION,
                    "EXECUTION_CANCELLED",
                    "Step was not started because run cancellation took effect.",
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                )
                now = _utc_now()
                results_by_id[step.step_id] = StepExecutionResult(
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    status=StepStatus.SKIPPED,
                    error=skipped_error,
                    started_at=now,
                    finished_at=now,
                    duration_seconds=0.0,
                )
                trace.add(
                    TraceEventType.STEP_SKIPPED,
                    "Step was skipped after cooperative cancellation was observed.",
                    step_id=step.step_id,
                    details={"reason": "cancellation"},
                )
            notify("CANCELLATION_OBSERVED")
        elif failed:
            steps_by_id = {step.step_id: step for step in plan.steps}
            for step in plan.steps:
                if step.step_id in results_by_id:
                    continue
                failed_step_id = failed.get(step.step_id, next(iter(failed)))
                dependency_failure = _depends_on(
                    step.step_id, failed_step_id, steps_by_id
                )
                code = (
                    "DEPENDENCY_FAILED" if dependency_failure else "EXECUTION_ABORTED"
                )
                message = (
                    f"Step was skipped because dependency {failed_step_id!r} failed."
                    if dependency_failure
                    else "Step was skipped after an earlier permanent failure."
                )
                skipped_error = AgentError(
                    ErrorCategory.TOOL_EXECUTION_ERROR,
                    code,
                    message,
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    details={"failed_step_id": failed_step_id},
                )
                now = _utc_now()
                results_by_id[step.step_id] = StepExecutionResult(
                    step_id=step.step_id,
                    tool_name=step.tool_name,
                    status=StepStatus.SKIPPED,
                    error=skipped_error,
                    started_at=now,
                    finished_at=now,
                    duration_seconds=0.0,
                )
                trace.add(
                    TraceEventType.STEP_SKIPPED,
                    message,
                    step_id=step.step_id,
                    details={"failed_step_id": failed_step_id},
                )
            notify("STEPS_SKIPPED")

        trace.add(
            TraceEventType.RUN_COMPLETION,
            (
                "Plan execution stopped after cooperative cancellation."
                if cancelled
                else (
                    "Plan execution completed successfully."
                    if not errors
                    else "Plan execution completed with failure."
                )
            ),
            details={
                "status": (
                    "CANCELLED"
                    if cancelled
                    else ("SUCCEEDED" if not errors else "FAILED")
                )
            },
        )
        ordered_results = tuple(results_by_id[step.step_id] for step in plan.steps)
        outcome = ExecutionOutcome(
            ordered_results, tuple(errors), trace.events, cancelled=cancelled
        )
        if checkpoint is not None:
            checkpoint(
                ExecutionProgress(
                    "EXECUTION_COMPLETED",
                    preflight,
                    snapshot() if not deferred else tuple(
                        StepExecutionResult(step.step_id, step.tool_name, StepStatus.PENDING)
                        if step.step_id in deferred else results_by_id[step.step_id] for step in plan.steps),
                    outcome.errors,
                    outcome.trace,
                    outcome.cancelled,
                )
            )
        return outcome

    @staticmethod
    def _validate_completed_step_set(
        plan: AgentPlan,
        completed_steps: Sequence[StepExecutionResult],
    ) -> dict[str, StepExecutionResult]:
        completed_by_id: dict[str, StepExecutionResult] = {}
        plan_by_id = {step.step_id: step for step in plan.steps}
        for result in completed_steps:
            if result.step_id in completed_by_id:
                raise _CompletedStepValidationError(
                    "DUPLICATE_PERSISTED_STEP",
                    f"Persisted step {result.step_id!r} appears more than once.",
                    result.step_id,
                )
            step = plan_by_id.get(result.step_id)
            if step is None or step.tool_name != result.tool_name:
                raise _CompletedStepValidationError(
                    "PERSISTED_STEP_IDENTITY_MISMATCH",
                    f"Persisted step {result.step_id!r} does not match the plan.",
                    result.step_id,
                )
            if result.status is StepStatus.FAILED and result.error is not None:
                completed_by_id[result.step_id] = result
                continue
            if (
                result.status is not StepStatus.SUCCEEDED
                or result.result is None
                or result.verification is None
                or not result.verification.passed
                or result.error is not None
            ):
                raise _CompletedStepValidationError(
                    "PERSISTED_STEP_NOT_VERIFIED",
                    f"Persisted step {result.step_id!r} is not a verified success.",
                    result.step_id,
                )
            completed_by_id[result.step_id] = result
        return completed_by_id


def _depends_on(
    step_id: str,
    target_dependency: str,
    steps_by_id: Mapping[str, PlanStep],
) -> bool:
    pending = list(steps_by_id[step_id].depends_on)
    visited: set[str] = set()
    while pending:
        dependency = pending.pop()
        if dependency == target_dependency:
            return True
        if dependency in visited:
            continue
        visited.add(dependency)
        producer = steps_by_id.get(dependency)
        if producer is not None:
            pending.extend(producer.depends_on)
    return False


__all__ = [
    "CancellationCheck",
    "ExecutionCheckpoint",
    "ExecutionOutcome",
    "ExecutionProgress",
    "PlanExecutor",
    "RecoveryPolicy",
]
