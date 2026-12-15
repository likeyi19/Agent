"""Provider-neutral text generation boundary for structured planning."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from decimal import Decimal, InvalidOperation
import math
import re
from types import MappingProxyType
from typing import Mapping, Protocol, runtime_checkable

from agent.schemas import JsonValue

from .error_policy import safe_message_for


_PROFILE_IDENTIFIER = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_MODEL_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}$")
_MAX_REQUEST_TIMEOUT_SECONDS = 3600.0
_PROVIDER_ERROR_CODES = frozenset({
    'PLANNING_PROVIDER_ERROR', 'PROVIDER_AUTHENTICATION_FAILED', 'PROVIDER_REQUEST_TOO_LARGE',
    'PROVIDER_RATE_LIMITED', 'PROVIDER_TIMEOUT', 'PROVIDER_CONNECTION_FAILED', 'PROVIDER_UNAVAILABLE',
    'PROVIDER_QUOTA_EXCEEDED', 'PROVIDER_INVALID_REQUEST', 'PROVIDER_SCHEMA_INVALID',
    'PROVIDER_COMPLETION_INCOMPLETE', 'PROVIDER_OUTPUT_MISSING', 'PROVIDER_REFUSED',
    'PLANNING_PROVIDER_DEPENDENCY_MISSING', 'PLANNING_PROVIDER_CONFIGURATION_FAILED',
})
_REASONING_LEVELS = ("low", "medium", "high", "xhigh", "max")
# Exact provider/model pairs. API aliases with the same effect are omitted.
# The default describes the effective legacy request when no override is sent.
_REASONING_CAPABILITIES = {
    ("openai", "gpt-6.2-astra"): (_REASONING_LEVELS, "high"),
    ("openai", "gpt-6.2-sol"): (_REASONING_LEVELS, "medium"),
    ("openai", "gpt-6.1-terra"): (("none", *_REASONING_LEVELS), "medium"),
    ("openai", "gpt-6-luna"): (("none", *_REASONING_LEVELS), "medium"),
    ("openai", "gpt-5.6-sol"): (("none", *_REASONING_LEVELS), "medium"),
    ("groq", "openai/gpt-oss-120b"): (("low", "medium", "high"), "medium"),
    ("alibaba", "qwen3.8-max"): (("none", "low", "medium", "xhigh"), "none"),
}


def _validate_provider_max_price(prices: object) -> Mapping[str, float] | None:
    """Validate the OpenRouter endpoint-rate policy shared by profile and adapter."""
    if prices is None:
        return None
    if not isinstance(prices, Mapping) or set(prices) != {"prompt", "completion", "request"}:
        raise ValueError("Provider price caps require prompt, completion and request limits.")
    normalized = {}
    for name in ("prompt", "completion", "request"):
        value = prices[name]
        if type(value) not in (str, int, float) or len(str(value)) > 32:
            raise ValueError("Provider price caps must be finite nonnegative numbers.")
        try:
            amount = Decimal(str(value))
        except InvalidOperation:
            raise ValueError("Provider price caps must be finite nonnegative numbers.") from None
        if not amount.is_finite() or amount < 0:
            raise ValueError("Provider price caps must be finite nonnegative numbers.")
        number = float(amount)
        if not math.isfinite(number) or amount != 0 and number == 0:
            raise ValueError("Provider price caps must be representable finite numbers.")
        normalized[name] = number
    return MappingProxyType(normalized)


@dataclass(frozen=True)
class PlanningModelProfile:
    """Non-secret deployment configuration for one planning model."""

    profile_id: str
    provider_id: str
    model_id: str
    enabled: bool = True
    supports_structured_output: bool = True
    request_timeout_seconds: float = 60.0
    provider_max_price: Mapping[str, float | int | str] | None = field(default=None, hash=False)
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str) or not _PROFILE_IDENTIFIER.fullmatch(
            self.profile_id
        ):
            raise ValueError("`profile_id` must be a safe lowercase identifier.")
        if not isinstance(self.provider_id, str) or not _PROFILE_IDENTIFIER.fullmatch(
            self.provider_id
        ):
            raise ValueError("`provider_id` must be a safe lowercase identifier.")
        if not isinstance(self.model_id, str) or not _MODEL_IDENTIFIER.fullmatch(
            self.model_id
        ):
            raise ValueError("`model_id` must be a safe provider model identifier.")
        if not isinstance(self.enabled, bool):
            raise TypeError("`enabled` must be boolean.")
        if not isinstance(self.supports_structured_output, bool):
            raise TypeError("`supports_structured_output` must be boolean.")
        timeout = self.request_timeout_seconds
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
            or timeout > _MAX_REQUEST_TIMEOUT_SECONDS
        ):
            raise ValueError(
                "`request_timeout_seconds` must be positive, finite, and at most "
                f"{_MAX_REQUEST_TIMEOUT_SECONDS:g}."
            )
        object.__setattr__(self, "request_timeout_seconds", float(timeout))
        if self.provider_max_price is not None and self.provider_id != "openrouter":
            raise ValueError("`provider_max_price` is supported only for OpenRouter profiles.")
        object.__setattr__(self, "provider_max_price", _validate_provider_max_price(self.provider_max_price))
        if self.reasoning_effort is not None and self.reasoning_effort not in self.reasoning_efforts:
            raise ValueError("`reasoning_effort` must be supported by this provider and model.")

    @property
    def reasoning_efforts(self) -> tuple[str, ...]:
        return _REASONING_CAPABILITIES.get((self.provider_id, self.model_id), ((), None))[0]

    @property
    def default_reasoning_effort(self) -> str | None:
        return self.reasoning_effort or _REASONING_CAPABILITIES.get(
            (self.provider_id, self.model_id), ((), None)
        )[1]

    def to_dict(self) -> dict[str, object]:
        """Serialize approved policy while preserving historical omitted-field bytes."""
        result = {
            f.name: getattr(self, f.name) for f in fields(self)
            if f.name != "provider_max_price"
            and (f.name != "reasoning_effort" or self.reasoning_effort is not None)
        }
        if self.provider_max_price is not None:
            result["provider_max_price"] = dict(self.provider_max_price)
        return result


class PlanningModelError(RuntimeError):
    """Sanitized provider-neutral planning failure with one stable code."""

    def __init__(
        self,
        message: str = "Planning provider request failed.",
        *,
        code: str = "PLANNING_PROVIDER_ERROR",
        retry_after_seconds: float | None = None,
    ) -> None:
        if retry_after_seconds is not None and (
            isinstance(retry_after_seconds, bool)
            or not isinstance(retry_after_seconds, (int, float))
            or not math.isfinite(float(retry_after_seconds))
            or retry_after_seconds < 0
        ):
            raise ValueError("`retry_after_seconds` must be nonnegative or None.")
        self.code = code
        self.retry_after_seconds = (
            None if retry_after_seconds is None else float(retry_after_seconds)
        )
        super().__init__(message)

    @property
    def classified_code(self) -> str:
        return self.code if self.code in _PROVIDER_ERROR_CODES else 'PLANNING_PROVIDER_ERROR'


_QUOTA_ERRORS = {'insufficient_quota', 'quota_exceeded', 'billing_hard_limit_reached',
                 'billing_not_active', 'insufficient_credits'}
_SCHEMA_ERRORS = {'invalid_json_schema', 'invalid_schema', 'invalid_response_format_schema'}
_REQUEST_ERRORS = {'invalid_request_error', 'invalid_parameter', 'unsupported_parameter',
                   'unsupported_value', 'invalid_value', 'missing_required_parameter', 'invalid_type'}
_PROVIDER_TAGS = _QUOTA_ERRORS | _SCHEMA_ERRORS | _REQUEST_ERRORS | {
    'rate_limit_error', 'rate_limit_exceeded', 'authentication_error', 'invalid_api_key',
    'server_error', 'service_unavailable', 'context_length_exceeded', 'permission_error',
    'requests', 'tokens',
}
_SCHEMA_PARAMS = {'text.format.schema', 'response_format.json_schema.schema',
                  'response_format.json_schema', 'response_schema'}
_PROVIDER_PARAMS = _SCHEMA_PARAMS | {
    'text.format', 'response_format', 'model', 'reasoning.effort', 'reasoning_effort',
    'temperature', 'max_tokens', 'max_output_tokens', 'max_completion_tokens',
    'top_p', 'input', 'messages', 'tools', 'stream',
}


def provider_error_fields(exception: Exception) -> dict[str, str]:
    """Read only known SDK fields. Never fetch a body or copy arbitrary strings."""
    fields = vars(exception)
    body = fields.get('body')
    if type(body) is not dict:
        body = {}
    if type(body.get('error')) is dict:
        body = body['error']
    result = {}
    for key, allowed in (('type', _PROVIDER_TAGS), ('code', _PROVIDER_TAGS), ('param', _PROVIDER_PARAMS)):
        value = fields.get(key)
        if value is None:
            value = body.get(key)
        if type(value) is str and len(value) <= 64 and value in allowed:
            result['provider_error_' + key] = value
    return result


def classify_provider_exception(exception: Exception) -> tuple[str, str]:
    """Classify only reliable structured provider exception information."""

    status_code = getattr(exception, "status_code", None)
    names = {base.__name__ for base in type(exception).__mro__}
    fields = provider_error_fields(exception)
    tags = {fields.get('provider_error_type'), fields.get('provider_error_code')}
    if tags & _QUOTA_ERRORS:
        code = "PROVIDER_QUOTA_EXCEEDED"
    elif tags & _SCHEMA_ERRORS or (fields.get('provider_error_param') in _SCHEMA_PARAMS
                                   and (tags & _REQUEST_ERRORS or status_code in (400, 422))):
        code = "PROVIDER_SCHEMA_INVALID"
    elif status_code in (401, 403) or "AuthenticationError" in names or tags & {'authentication_error', 'invalid_api_key'}:
        code = "PROVIDER_AUTHENTICATION_FAILED"
    elif status_code == 413 or 'context_length_exceeded' in tags:
        code = "PROVIDER_REQUEST_TOO_LARGE"
    elif status_code == 429 or "RateLimitError" in names or tags & {'rate_limit_error', 'rate_limit_exceeded'}:
        code = "PROVIDER_RATE_LIMITED"
    elif (
        status_code == 408
        or isinstance(exception, TimeoutError)
        or names.intersection({"APITimeoutError", "ReadTimeout", "ConnectTimeout"})
    ):
        code = "PROVIDER_TIMEOUT"
    elif isinstance(exception, ConnectionError) or names.intersection(
        {"APIConnectionError", "ConnectError", "ConnectionError"}
    ):
        code = "PROVIDER_CONNECTION_FAILED"
    elif (type(status_code) is int and 500 <= status_code <= 599
          or tags & {'server_error', 'service_unavailable'}):
        code = "PROVIDER_UNAVAILABLE"
    elif tags & _REQUEST_ERRORS or (status_code in (400, 422) and 'provider_error_param' in fields):
        code = "PROVIDER_INVALID_REQUEST"
    else:
        code = "PLANNING_PROVIDER_ERROR"
    return code, safe_message_for(code)


def normalized_retry_after_seconds(exception: Exception) -> float | None:
    """Read only a safe numeric Retry-After value from structured headers."""

    response = getattr(exception, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        headers = getattr(exception, "headers", None)
    if not isinstance(headers, Mapping):
        return None
    raw = next(
        (
            value
            for key, value in headers.items()
            if isinstance(key, str) and key.lower() == "retry-after"
        ),
        None,
    )
    if isinstance(raw, bool) or not isinstance(raw, (str, int, float)):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


@runtime_checkable
class PlanningModel(Protocol):
    """Minimal interface implemented by an external planning provider adapter."""

    @property
    def model_id(self) -> str:
        """Return a stable, non-secret model identity for plan provenance."""

    def complete(
        self,
        *,
        prompt: str,
        response_schema: Mapping[str, JsonValue],
    ) -> str:
        """Return exactly one text response containing the planning JSON."""


__all__ = [
    "PlanningModel",
    "PlanningModelError",
    "PlanningModelProfile",
    "classify_provider_exception",
    "normalized_retry_after_seconds",
]
