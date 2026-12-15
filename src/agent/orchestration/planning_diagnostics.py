"""Sanitized provider-neutral diagnostics for bounded LLM planning attempts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import math
import os
import re
import threading
from types import MappingProxyType
from typing import Mapping

from agent.schemas import AgentPlan, JsonValue


PLANNING_DIAGNOSTIC_SCHEMA_VERSION = 3
_SEMANTIC_PLANNING_DIAGNOSTIC_SCHEMA_VERSION = 4
_SCOPED_PLANNING_DIAGNOSTIC_SCHEMA_VERSION = 5
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]{0,127}$")
_OUTCOMES = frozenset({"started", "succeeded", "failed", "rejected"})


def log_operation_event(logger, event, *, context=None, error=None, code=None,
                        stage=None, kind=None, reason=None, operand=None, prompt=None, schema=None,
                        requested_model=None, observed_model=None, verified_model=None,
                        transport=None, completion=None, proposal=None, registry=None):
    """Best-effort operator log, never an execution diagnostic or authority.

    Callers supply controlled event/stage/kind/reason values. Untrusted identities
    are hashed, errors expose only allowlisted classes/codes, and logging failures
    cannot change application behavior. PID/thread distinguish synchronous operator
    records; they introduce no global context, model wrapper or persistent state.
    """
    try:
        if not logger.isEnabledFor(30):
            return
        from .error_policy import BUILTIN_ERROR_CODES
        row = dict(event=event, process=os.getpid(), thread=threading.get_ident())
        for key, value in (('stage', stage), ('kind', kind), ('reason', reason)):
            if type(value) is str and _SAFE_IDENTIFIER.fullmatch(value):
                row[key] = value
        if operand in ('target.output', 'target.subject', 'comparison.output', 'comparison.subject',
                       'detail.field', 'detail.other_field', 'parameter.field', 'parameter.form', 'declaration'):
            row['operand'] = operand
        def identity(key, value):
            if type(value) is str and len(value) <= 4096:
                row[key + '_sha256'] = hashlib.sha256(value.encode()).hexdigest()
        if context is not None:
            for key, value in zip(('session_id', 'turn_id'), context):
                if type(value) is str and re.fullmatch(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', value):
                    row[key] = value
                else:
                    identity(key, value)
        if error is not None:
            if reason == 'retained_field_unavailable':
                identity('retained_field', error.retained_field)
                row['match_count'] = error.match_count
            classes = frozenset(('IntentError', 'DeclarationGroundingError', 'ResourceAdmissionError',
                'SessionError', 'SessionConflictError', 'OpenRouterPlanningError', 'PlanningModelError',
                'JSONDecodeError', 'ValueError', 'TypeError', 'AttributeError', 'KeyError', 'NameError',
                'ModuleNotFoundError', 'ImportError', 'OSError', 'RuntimeError', 'StopIteration',
                'TimeoutError', 'ConnectionError', 'APITimeoutError', 'APIConnectionError',
                'AuthenticationError', 'RateLimitError', 'APIStatusError', 'ReadTimeout',
                'ConnectTimeout', 'ConnectError', 'AssertionError', 'RecursionError', 'Exception'))
            def error_class(exc):
                return next((cls.__name__ for cls in type(exc).__mro__ if cls.__name__ in classes), 'Exception')
            row['exception_class'] = error_class(error)
            if error.__cause__ is not None:
                row['cause_class'] = error_class(error.__cause__)
            locations = []
            trace = error.__traceback__
            while trace is not None:
                frame = trace.tb_frame
                module = frame.f_globals.get('__name__', '')
                if (type(module) is str and module.startswith(('agent.application.', 'agent.orchestration.'))
                        and _SAFE_IDENTIFIER.fullmatch(module)
                        and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}', frame.f_code.co_name)):
                    locations.append(dict(module=module, function=frame.f_code.co_name, line=trace.tb_lineno))
                trace = trace.tb_next
            if locations:
                row['rejection_locations'] = locations[-3:]
            if code is None:
                code = getattr(error, 'code', None)
        if proposal is not None and registry is not None:
            row['proposal'] = _proposal_structure(proposal, registry)
        if type(code) is str and code in BUILTIN_ERROR_CODES:
            row['code'] = code
        if any(value is not None for value in (requested_model, observed_model, verified_model)):
            for key, value in (('requested_model', requested_model), ('observed_model', observed_model),
                               ('verified_model', verified_model)):
                row[key + '_sha256'] = None
                identity(key, value)
        if transport is not None:
            if isinstance(transport, Exception):
                from .planning_model import provider_error_fields
                from .error_policy import safe_message_for
                details = provider_error_fields(transport)
                row.update(details)
                if details and row.get('code', '').startswith('PROVIDER_'):
                    # Generate a fixed summary. Provider messages can echo arbitrary inputs.
                    row['provider_summary'] = safe_message_for(row['code'])
            def field(name):
                try:
                    return transport.get(name) if isinstance(transport, Mapping) else getattr(transport, name, None)
                except Exception:
                    return None
            status = field('status_code')
            row['http_status'] = status if type(status) is int and 100 <= status <= 599 else None
            request = field('request_id') or field('_request_id')
            if type(request) is str:
                identity('provider_request_id', request)
                if re.fullmatch(r'(?:req_[A-Za-z0-9]{1,96}|[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})', request):
                    row['provider_request_id'] = request
        if completion is not None:
            def item(obj, key):
                return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)
            def presence(obj, key):
                # SDK models preserve wire presence separately from nullable defaults.
                fields = obj if isinstance(obj, Mapping) else getattr(obj, 'model_fields_set', vars(obj) if hasattr(obj, '__dict__') else ())
                if key not in fields:
                    return 'absent'
                return 'null' if item(obj, key) is None else 'present'
            def count(key, value):
                if type(value) is int and value >= 0:
                    row[key] = value
            status = item(completion, 'status')
            row['completion_status'] = status if status in ('completed', 'incomplete', 'failed', 'cancelled', 'queued', 'in_progress') else None
            reason = item(item(completion, 'incomplete_details'), 'reason')
            row['incomplete_reason'] = reason if reason in ('max_output_tokens', 'content_filter') else None
            output = item(completion, 'output')
            row['output_item_count'] = len(output) if isinstance(output, (list, tuple)) else None
            if isinstance(output, (list, tuple)):
                allowed = ('message', 'reasoning', 'function_call', 'web_search_call', 'file_search_call', 'computer_call', 'code_interpreter_call', 'image_generation_call', 'mcp_call')
                types = {}
                content_types = {}
                for entry in output:
                    kind = item(entry, 'type')
                    kind = kind if kind in allowed else 'other'
                    types[kind] = types.get(kind, 0) + 1
                    content = item(entry, 'content')
                    for part in content if isinstance(content, (list, tuple)) else ():
                        kind = item(part, 'type')
                        kind = kind if kind in ('output_text', 'refusal') else 'other'
                        content_types[kind] = content_types.get(kind, 0) + 1
                row['output_types'] = types
                row['content_types'] = content_types
            row['usage_state'] = presence(completion, 'usage')
            usage = item(completion, 'usage')
            for name in ('input_tokens', 'output_tokens', 'total_tokens'):
                row[name + '_state'] = presence(usage, name)
                count(name, item(usage, name))
            details = item(usage, 'output_tokens_details')
            row['reasoning_tokens_state'] = presence(details, 'reasoning_tokens')
            count('reasoning_tokens', item(details, 'reasoning_tokens'))
            details = item(usage, 'input_tokens_details')
            row['cached_tokens_state'] = presence(details, 'cached_tokens')
            count('cached_tokens', item(details, 'cached_tokens'))
            row['max_output_tokens_state'] = presence(completion, 'max_output_tokens')
            count('max_output_tokens', item(completion, 'max_output_tokens'))
            row['reasoning_state'] = presence(completion, 'reasoning')
            effort = item(item(completion, 'reasoning'), 'effort')
            row['reasoning_effort'] = effort if effort in ('none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max') else None
            identity('response_id', item(completion, 'id'))
            identity('response_model', item(completion, 'model'))
        if type(prompt) is str:
            encoded = prompt.encode()
            row.update(prompt_bytes=len(encoded), prompt_sha256=hashlib.sha256(encoded).hexdigest())
        if schema is not None:
            try:
                encoded = json.dumps(schema, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
                row.update(schema_bytes=len(encoded), schema_sha256=hashlib.sha256(encoded).hexdigest())
            except Exception:
                pass
        # WARNING reaches the existing operator logger's default threshold without
        # changing logging configuration. The event, not severity, states outcome.
        logger.warning('Agent operation diagnostic %s', json.dumps(row, sort_keys=True, separators=(',', ':')))
    except Exception:
        pass


def _proposal_structure(proposal, registry):
    """Catalog identities and associations only; never values, quotes or paths."""
    tools = {name: registry.get(name) for name in registry.names()}
    names = set(tools)
    for tool in tools.values():
        names.update(tool.required_arguments)
        names.update(tool.optional_arguments)
        if tool.native_functions is not None:
            for function, members in tool.native_functions.functions:
                names.add(function)
                names.update(members)
        if tool.semantic_planning is not None:
            names.update(p.name for p in tool.semantic_planning.consumer_ports)

    def identity(value):
        if value is None:
            return None
        if type(value) is str:
            return (dict(catalog_name=value) if value in names else
                    dict(unknown_sha256=hashlib.sha256(value.encode()).hexdigest()))
        return dict(invalid_type=True)

    def role(value):
        source = getattr(value, 'source', None)
        return dict(tool=identity(getattr(value, 'tool', None)),
            port=identity(getattr(value, 'port', None)),
            source=source if type(source) is str and re.fullmatch(r'source\.[0-9]{1,3}', source) else None)

    arguments = []
    for declaration in getattr(proposal, 'arguments', ())[:32]:
        tool = tools.get(declaration.tool)
        argument = declaration.argument
        specification = None if tool is None else {**tool.required_arguments, **tool.optional_arguments}.get(argument)
        function = getattr(declaration, 'native_function', None)
        members = getattr(declaration, 'members', ())
        arguments.append(dict(tool=identity(declaration.tool), argument=identity(argument),
            registered_argument=specification is not None,
            normalized_choice_present=hasattr(declaration, 'value'),
            native_function=identity(function),
            function_choice=identity(getattr(declaration, 'value', None)) if argument == 'function_name' else None,
            members=[identity(member.name) for member in members[:64]],
            association=role(declaration)))
    context = getattr(proposal, 'context', None)
    target = getattr(proposal, 'target', None)
    return dict(target=identity(target),
        registered_target=type(target) is str and target in tools,
        context=context if context in ('none', 'current') else None,
        arguments=arguments, roles=[role(r) for r in getattr(proposal, 'roles', ())[:32]],
        reference_count=len(getattr(proposal, 'references', ())))


class PlanningDiagnosticStage(str, Enum):
    """Logical, non-semantic stages of structured LLM planning."""

    CATALOG = "catalog"
    SCOPE = "scope"
    PROVIDER = "provider"
    PARSE = "parse"
    SCHEMA = "schema"
    TOOL_SELECTION = "tool_selection"
    ARGUMENT_BINDING = "argument_binding"
    DEPENDENCY_REFERENCE = "dependency_reference"
    UNSUPPORTED = "unsupported"
    CANDIDATE = "candidate"
    PREFLIGHT = "preflight"
    ACCEPTED = "accepted"
    OUTPUT_SELECTION = "output_selection"
    RECOVERY = "recovery"


class PlanningAttemptKind(str, Enum):
    """Provider-neutral identity of one logical planning attempt."""

    INITIAL = "initial"
    TRANSPORT_RETRY = "transport_retry"
    REPAIR = "repair"
    FAILOVER = "failover"


def safe_diagnostic_identifier(value: object) -> str | None:
    """Return a bounded identifier only when it is intrinsically safe."""

    if isinstance(value, str) and _SAFE_IDENTIFIER.fullmatch(value):
        return value
    return None


def safe_unsupported_reason(value: str, private_values=()) -> str:
    """Bound private diagnostic prose with best-effort redaction of known values.

    This is not a public-text safety boundary. The reason stays in operator-owned
    diagnostics, never scientific conclusions, execution inputs or Web views.
    """
    for private in sorted(set(private_values), key=len, reverse=True):
        if len(private) >= 4:
            value = value.replace(private, '[redacted]')
    value = re.sub(r'(?i)\b(?:bearer\s+\S+|(?:api[_-]?key|token|password|secret|authorization)\s*[:=]\s*\S+)', '[redacted]', value)
    value = re.sub(r'(?i)\b(?:private|secret|token|api[_-]?key)[_-][\w-]+\b', '[redacted]', value)
    value = re.sub(r'(?i)(?:https?://|file://|[A-Z]:[\\/]|(?<!\w)[/~])[\S]+', '[redacted]', value)
    value = re.sub(r'([\'"`]).*?\1', '[quoted value omitted]', value, flags=re.DOTALL)
    value = re.sub(r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|\b(?:sk-[\w-]+|[A-Za-z0-9_=-]{32,})\b', '[redacted]', value)
    return ' '.join(value.split())[:1024]


@dataclass(frozen=True)
class PlanningDiagnosticContext:
    """Immutable non-secret identity shared by one logical planning attempt."""

    profile_id: str
    provider_id: str
    model_identity_digest: str
    catalog_fingerprint: str
    offered_tool_names: tuple[str, ...]
    planning_wire_schema_version: int
    attempt_kind: PlanningAttemptKind = PlanningAttemptKind.INITIAL
    logical_attempt_index: int = 1
    provider_call_index: int = 1
    phase: str | None = None
    offered_capability_ids: tuple[str, ...] = ()
    scope_fingerprint: str | None = None
    session_call_ceiling: int | None = None
    prompt_fingerprint: str | None = None
    schema_fingerprint: str | None = None

    def __post_init__(self) -> None:
        if self.phase not in {None, "scope_selection", "detailed_planning"}:
            raise ValueError("Invalid planning phase.")
        if not isinstance(self.offered_capability_ids, tuple) or any(
            safe_diagnostic_identifier(c) != c for c in self.offered_capability_ids
        ):
            raise ValueError("Invalid diagnostic capability IDs.")
        for digest in (self.scope_fingerprint, self.prompt_fingerprint, self.schema_fingerprint):
            if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Invalid planning identity digest.")
        if self.session_call_ceiling is not None and (
            type(self.session_call_ceiling) is not int or not 1 <= self.session_call_ceiling <= 4
        ):
            raise ValueError("Invalid planning session ceiling.")
        if safe_diagnostic_identifier(self.profile_id) != self.profile_id:
            raise ValueError("Diagnostic profile identity is not safe.")
        if safe_diagnostic_identifier(self.provider_id) != self.provider_id:
            raise ValueError("Diagnostic provider identity is not safe.")
        if not re.fullmatch(r"[0-9a-f]{64}", self.model_identity_digest):
            raise ValueError("Diagnostic model identity digest must be SHA-256.")
        if not re.fullmatch(r"[0-9a-f]{64}", self.catalog_fingerprint):
            raise ValueError("Diagnostic catalog fingerprint must be SHA-256.")
        if not isinstance(self.offered_tool_names, tuple) or not all(
            safe_diagnostic_identifier(name) == name
            for name in self.offered_tool_names
        ):
            raise ValueError("Diagnostic tool names must be safe identifiers.")
        if (
            isinstance(self.planning_wire_schema_version, bool)
            or not isinstance(self.planning_wire_schema_version, int)
            or self.planning_wire_schema_version < 1
        ):
            raise ValueError("Planning wire schema version must be positive.")
        if not isinstance(self.attempt_kind, PlanningAttemptKind):
            raise TypeError("Diagnostic attempt kind must be PlanningAttemptKind.")
        for field_name in ("logical_attempt_index", "provider_call_index"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"`{field_name}` must be a positive integer.")

    def diagnostic(
        self,
        stage: PlanningDiagnosticStage,
        code: str,
        outcome: str,
        *,
        response_byte_count: int | None = None,
        candidate_constructed: bool = False,
        candidate_preflight_passed: bool | None = None,
        step_index: int | None = None,
        step_id: str | None = None,
        argument_name: str | None = None,
        input_name: str | None = None,
        producer_step_index: int | None = None,
        producer_step_id: str | None = None,
        output_key: str | None = None,
        tool_name: str | None = None,
        target_port: str | None = None,
        source_port: str | None = None,
        reason_code: str | None = None,
        retry_after_seconds: float | None = None,
        previous_failure_stage: PlanningDiagnosticStage | None = None,
        previous_failure_code: str | None = None,
        recovery_action: str | None = None,
        recovery_suppression_reason: str | None = None,
        total_provider_call_count: int | None = None,
        final_recovery_outcome: str | None = None,
        retry_used: bool | None = None,
        repair_used: bool | None = None,
        failover_used: bool | None = None,
        recovery_policy_fingerprint: str | None = None,
        argument_names: tuple[str, ...] = (),
        unsupported_reason: str | None = None,
    ) -> PlanningDiagnostic:
        return PlanningDiagnostic(
            context=self,
            stage=stage,
            code=code,
            outcome=outcome,
            response_byte_count=response_byte_count,
            candidate_constructed=candidate_constructed,
            candidate_preflight_passed=candidate_preflight_passed,
            step_index=step_index,
            step_id=safe_diagnostic_identifier(step_id),
            argument_name=safe_diagnostic_identifier(argument_name),
            input_name=safe_diagnostic_identifier(input_name),
            producer_step_index=producer_step_index,
            producer_step_id=safe_diagnostic_identifier(producer_step_id),
            output_key=safe_diagnostic_identifier(output_key),
            tool_name=safe_diagnostic_identifier(tool_name),
            target_port=safe_diagnostic_identifier(target_port),
            source_port=safe_diagnostic_identifier(source_port),
            reason_code=safe_diagnostic_identifier(reason_code),
            retry_after_seconds=retry_after_seconds,
            previous_failure_stage=previous_failure_stage,
            previous_failure_code=safe_diagnostic_identifier(
                previous_failure_code
            ),
            recovery_action=safe_diagnostic_identifier(recovery_action),
            recovery_suppression_reason=safe_diagnostic_identifier(
                recovery_suppression_reason
            ),
            total_provider_call_count=total_provider_call_count,
            final_recovery_outcome=safe_diagnostic_identifier(
                final_recovery_outcome
            ),
            retry_used=retry_used,
            repair_used=repair_used,
            failover_used=failover_used,
            recovery_policy_fingerprint=recovery_policy_fingerprint,
            argument_names=argument_names,
            unsupported_reason=unsupported_reason,
        )


@dataclass(frozen=True)
class PlanningDiagnostic:
    """One immutable JSON-safe planning-stage observation."""

    context: PlanningDiagnosticContext
    stage: PlanningDiagnosticStage
    code: str
    outcome: str
    response_byte_count: int | None = None
    candidate_constructed: bool = False
    candidate_preflight_passed: bool | None = None
    step_index: int | None = None
    step_id: str | None = None
    argument_name: str | None = None
    input_name: str | None = None
    producer_step_index: int | None = None
    producer_step_id: str | None = None
    output_key: str | None = None
    tool_name: str | None = None
    target_port: str | None = None
    source_port: str | None = None
    reason_code: str | None = None
    retry_after_seconds: float | None = None
    previous_failure_stage: PlanningDiagnosticStage | None = None
    previous_failure_code: str | None = None
    recovery_action: str | None = None
    recovery_suppression_reason: str | None = None
    total_provider_call_count: int | None = None
    final_recovery_outcome: str | None = None
    retry_used: bool | None = None
    repair_used: bool | None = None
    failover_used: bool | None = None
    recovery_policy_fingerprint: str | None = None
    argument_names: tuple[str, ...] = ()
    unsupported_reason: str | None = None

    def __post_init__(self) -> None:
        if self.unsupported_reason is not None and (self.stage is not PlanningDiagnosticStage.UNSUPPORTED
                or type(self.unsupported_reason) is not str or len(self.unsupported_reason) > 1024):
            raise ValueError('Invalid bounded unsupported diagnostic reason.')
        if (type(self.argument_names) is not tuple or len(self.argument_names) > 128
                or len(set(self.argument_names)) != len(self.argument_names)
                or any(safe_diagnostic_identifier(name) != name for name in self.argument_names)):
            raise ValueError('Invalid diagnostic argument identities.')
        if not isinstance(self.context, PlanningDiagnosticContext):
            raise TypeError("`context` must be a PlanningDiagnosticContext.")
        if not isinstance(self.stage, PlanningDiagnosticStage):
            raise TypeError("`stage` must be a PlanningDiagnosticStage.")
        if safe_diagnostic_identifier(self.code) != self.code:
            raise ValueError("Diagnostic code must be a safe stable identifier.")
        if self.outcome not in _OUTCOMES:
            raise ValueError("Diagnostic outcome is invalid.")
        for field_name in (
            "response_byte_count",
            "step_index",
            "producer_step_index",
            "total_provider_call_count",
        ):
            value = getattr(self, field_name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"`{field_name}` must be nonnegative or None.")
        if self.retry_after_seconds is not None and (
            isinstance(self.retry_after_seconds, bool)
            or not isinstance(self.retry_after_seconds, (int, float))
            or not math.isfinite(float(self.retry_after_seconds))
            or self.retry_after_seconds < 0
        ):
            raise ValueError("`retry_after_seconds` must be nonnegative or None.")
        if self.previous_failure_stage is not None and not isinstance(
            self.previous_failure_stage, PlanningDiagnosticStage
        ):
            raise TypeError(
                "`previous_failure_stage` must be PlanningDiagnosticStage or None."
            )
        for field_name in ("retry_used", "repair_used", "failover_used"):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, bool):
                raise TypeError(f"`{field_name}` must be boolean or None.")
        if self.recovery_policy_fingerprint is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.recovery_policy_fingerprint
        ):
            raise ValueError("Recovery policy fingerprint must be SHA-256 or None.")
        if not isinstance(self.candidate_constructed, bool):
            raise TypeError("`candidate_constructed` must be boolean.")
        if self.candidate_preflight_passed is not None and not isinstance(
            self.candidate_preflight_passed, bool
        ):
            raise TypeError("`candidate_preflight_passed` must be boolean or None.")
        for field_name in (
            "step_id",
            "argument_name",
            "input_name",
            "producer_step_id",
            "output_key",
            "tool_name",
            "target_port",
            "source_port",
            "reason_code",
            "previous_failure_code",
            "recovery_action",
            "recovery_suppression_reason",
            "final_recovery_outcome",
        ):
            value = getattr(self, field_name)
            if value is not None and safe_diagnostic_identifier(value) != value:
                raise ValueError(f"`{field_name}` is not a safe identifier.")

    def to_details(self) -> Mapping[str, JsonValue]:
        details: dict[str, JsonValue] = {
            "diagnostic_schema_version": (
                _SCOPED_PLANNING_DIAGNOSTIC_SCHEMA_VERSION if self.context.phase is not None else (
                    PLANNING_DIAGNOSTIC_SCHEMA_VERSION
                    if self.context.planning_wire_schema_version != 4
                    else _SEMANTIC_PLANNING_DIAGNOSTIC_SCHEMA_VERSION
                )
            ),
            "stage": self.stage.value,
            "code": self.code,
            "outcome": self.outcome,
            "attempt_kind": self.context.attempt_kind.value,
            "logical_attempt_index": self.context.logical_attempt_index,
            "provider_call_index": self.context.provider_call_index,
            "profile_id": self.context.profile_id,
            "provider_id": self.context.provider_id,
            "model_identity_digest": self.context.model_identity_digest,
            "planning_wire_schema_version": (
                self.context.planning_wire_schema_version
            ),
            "catalog_fingerprint": self.context.catalog_fingerprint,
            "offered_tool_names": self.context.offered_tool_names,
            "candidate_constructed": self.candidate_constructed,
            "candidate_preflight_passed": self.candidate_preflight_passed,
            "retry_used": (
                self.context.attempt_kind is PlanningAttemptKind.TRANSPORT_RETRY
                if self.retry_used is None
                else self.retry_used
            ),
            "repair_used": (
                self.context.attempt_kind is PlanningAttemptKind.REPAIR
                if self.repair_used is None
                else self.repair_used
            ),
            "failover_used": (
                self.context.attempt_kind is PlanningAttemptKind.FAILOVER
                if self.failover_used is None
                else self.failover_used
            ),
        }
        optional = {
            "phase": self.context.phase,
            "offered_capability_ids": self.context.offered_capability_ids if self.context.phase else None,
            "scope_fingerprint": self.context.scope_fingerprint,
            "session_call_ceiling": self.context.session_call_ceiling,
            "prompt_fingerprint": self.context.prompt_fingerprint,
            "schema_fingerprint": self.context.schema_fingerprint,
            "response_byte_count": self.response_byte_count,
            "step_index": self.step_index,
            "step_id": self.step_id,
            "argument_name": self.argument_name,
            "argument_names": self.argument_names or None,
            "input_name": self.input_name,
            "producer_step_index": self.producer_step_index,
            "producer_step_id": self.producer_step_id,
            "output_key": self.output_key,
            "tool_name": self.tool_name,
            "target_port": self.target_port,
            "source_port": self.source_port,
            "reason_code": self.reason_code,
            "unsupported_reason": self.unsupported_reason,
            "retry_after_seconds": self.retry_after_seconds,
            "previous_failure_stage": (
                None
                if self.previous_failure_stage is None
                else self.previous_failure_stage.value
            ),
            "previous_failure_code": self.previous_failure_code,
            "recovery_action": self.recovery_action,
            "recovery_suppression_reason": self.recovery_suppression_reason,
            "total_provider_call_count": self.total_provider_call_count,
            "final_recovery_outcome": self.final_recovery_outcome,
            "recovery_policy_fingerprint": self.recovery_policy_fingerprint,
        }
        details.update(
            {key: value for key, value in optional.items() if value is not None}
        )
        return MappingProxyType(details)


@dataclass(frozen=True)
class DiagnosedPlanningAttempt:
    """A constructed plan and the diagnostics produced before runtime preflight."""

    plan: AgentPlan
    context: PlanningDiagnosticContext
    diagnostics: tuple[PlanningDiagnostic, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.plan, AgentPlan):
            raise TypeError("`plan` must be an AgentPlan.")
        if not isinstance(self.context, PlanningDiagnosticContext):
            raise TypeError("`context` must be a PlanningDiagnosticContext.")
        if not isinstance(self.diagnostics, tuple) or not all(
            isinstance(item, PlanningDiagnostic) for item in self.diagnostics
        ):
            raise TypeError("`diagnostics` must contain PlanningDiagnostic values.")


@dataclass(frozen=True)
class DiagnosedCandidateAttempt:
    """A parsed scientific candidate; deliberately has no executable plan."""
    analysis: object
    context: PlanningDiagnosticContext
    diagnostics: tuple[PlanningDiagnostic, ...]

    def __post_init__(self):
        from .semantic_compiler import CandidateAnalysis, AnalysisDisposition
        if not isinstance(self.analysis, CandidateAnalysis):
            raise TypeError('Candidate acquisition requires an analyzed candidate.')
        if not isinstance(self.context, PlanningDiagnosticContext):
            raise TypeError('Invalid candidate diagnostic context.')
        if not isinstance(self.diagnostics, tuple) or any(not isinstance(d, PlanningDiagnostic) for d in self.diagnostics):
            raise TypeError('Invalid candidate diagnostics.')


__all__ = [
    "DiagnosedPlanningAttempt",
    "PLANNING_DIAGNOSTIC_SCHEMA_VERSION",
    "PlanningAttemptKind",
    "PlanningDiagnostic",
    "PlanningDiagnosticContext",
    "PlanningDiagnosticStage",
    "safe_diagnostic_identifier",
]
