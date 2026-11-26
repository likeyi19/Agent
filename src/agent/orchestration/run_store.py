"""Process-safe local persistence for durable Agent run state."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import ContextManager, Iterator, Mapping, Protocol, runtime_checkable

from agent.schemas.run_state import (
    CANCELLATION_STATE_SCHEMA_VERSION,
    LEGACY_RUN_STATE_SCHEMA_VERSIONS,
    CancellationDisposition,
    CancellationReceipt,
    CancellationRequest,
    PersistedRunState,
    RUN_STATE_SCHEMA_VERSION,
    RunLifecycleStatus,
)
from agent.schemas import RunMode, StepStatus


RUN_STATE_FORMAT = "agent.run-state"
CANCELLATION_STATE_FORMAT = "agent.run-cancellation"


class RunStoreError(RuntimeError):
    """Base class for durable run-store failures."""


class RunNotFoundError(RunStoreError):
    """Raised when a requested durable run does not exist."""


class RunAlreadyExistsError(RunStoreError):
    """Raised when a durable run ID has already been created."""


class RunAlreadyActiveError(RunStoreError):
    """Raised when another runtime currently owns a durable run."""


class RunStateCorruptionError(RunStoreError):
    """Raised when persisted state is malformed or internally inconsistent."""


class RunStateVersionError(RunStoreError):
    """Raised when persisted state uses an unsupported schema version."""


class RunStateConflictError(RunStoreError):
    """Raised when an optimistic revision check detects a concurrent update."""


class RunStoreIOError(RunStoreError):
    """Sanitized local filesystem I/O failure at the run-store boundary."""


class RecoveryPolicyUnknownError(RunStoreError):
    """Raised when a legacy nonterminal run has no policy provenance."""


class RecoveryPolicyIncompatibleError(RunStoreError):
    """Raised when resume runtime recovery semantics differ from persisted policy."""


class CancellationStateCorruptionError(RunStoreError):
    """Raised when durable cancellation intent is malformed or inconsistent."""


class CancellationStateVersionError(RunStoreError):
    """Raised when durable cancellation intent uses an unsupported schema."""


class CancellationRequestedError(RunStoreError):
    """Raised when cancellation wins arbitration against a terminal update."""

    def __init__(self, request: CancellationRequest) -> None:
        self.request = request
        super().__init__(
            f"Cancellation was requested for durable run {request.run_id!r} "
            f"at {request.requested_at}."
        )


@runtime_checkable
class RunStore(Protocol):
    """Minimal persistence contract used by AgentRuntime."""

    def execution_lease(self, run_id: str) -> ContextManager[None]: ...

    def create(self, state: PersistedRunState) -> PersistedRunState: ...

    def load(self, run_id: str) -> PersistedRunState: ...

    def request_cancellation(self, run_id: str) -> CancellationReceipt: ...

    def load_cancellation(self, run_id: str) -> CancellationRequest | None: ...

    def update(
        self,
        state: PersistedRunState,
        *,
        expected_revision: int,
    ) -> PersistedRunState: ...


class _DuplicateJsonKey(ValueError):
    pass


def _reject_duplicate_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJsonKey(f"Duplicate JSON key {key!r}.")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"Non-finite JSON constant {value!r} is not permitted.")


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _record_digest(record: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(record)).hexdigest()


def _safe_run_name(run_id: str) -> str:
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("`run_id` must be a non-empty string.")
    return hashlib.sha256(run_id.encode("utf-8")).hexdigest()


_RUN_TRANSITIONS = {
    RunLifecycleStatus.PLANNING: frozenset(
        {
            RunLifecycleStatus.PLANNING,
            RunLifecycleStatus.VALIDATED,
            RunLifecycleStatus.PLANNED,
            RunLifecycleStatus.FAILED,
            RunLifecycleStatus.CANCELLED,
        }
    ),
    RunLifecycleStatus.VALIDATED: frozenset(
        {
            RunLifecycleStatus.VALIDATED,
            RunLifecycleStatus.RUNNING,
            RunLifecycleStatus.FAILED,
            RunLifecycleStatus.CANCELLED,
        }
    ),
    RunLifecycleStatus.RUNNING: frozenset(
        {
            RunLifecycleStatus.RUNNING,
            RunLifecycleStatus.SUCCEEDED,
            RunLifecycleStatus.FAILED,
            RunLifecycleStatus.INTERRUPTED,
            RunLifecycleStatus.CANCELLED,
        }
    ),
    RunLifecycleStatus.FAILED: frozenset({RunLifecycleStatus.FAILED}),
    RunLifecycleStatus.PLANNED: frozenset(),
    RunLifecycleStatus.SUCCEEDED: frozenset(),
    RunLifecycleStatus.INTERRUPTED: frozenset(),
    RunLifecycleStatus.CANCELLED: frozenset(),
}


_TERMINAL_LIFECYCLES = frozenset(
    {
        RunLifecycleStatus.PLANNED,
        RunLifecycleStatus.SUCCEEDED,
        RunLifecycleStatus.FAILED,
        RunLifecycleStatus.INTERRUPTED,
        RunLifecycleStatus.CANCELLED,
    }
)

_CANCELLATION_ARBITRATED_LIFECYCLES = frozenset(
    {
        RunLifecycleStatus.PLANNED,
        RunLifecycleStatus.SUCCEEDED,
        RunLifecycleStatus.FAILED,
    }
)


_STEP_TRANSITIONS = {
    StepStatus.PENDING: frozenset(
        {StepStatus.PENDING, StepStatus.RUNNING, StepStatus.FAILED, StepStatus.SKIPPED}
    ),
    StepStatus.RUNNING: frozenset(
        {StepStatus.RUNNING, StepStatus.SUCCEEDED, StepStatus.FAILED}
    ),
    StepStatus.SUCCEEDED: frozenset({StepStatus.SUCCEEDED}),
    StepStatus.FAILED: frozenset({StepStatus.FAILED}),
    StepStatus.SKIPPED: frozenset({StepStatus.SKIPPED}),
}


def _validate_update_transition(
    current: PersistedRunState, next_state: PersistedRunState
) -> None:
    if (
        next_state.request.mode is RunMode.EXECUTE
        and next_state.plan is not None
        and next_state.recovery_policy_snapshot is None
    ):
        raise RunStateConflictError(
            "Cannot rewrite a legacy EXECUTE run without recovery-policy provenance."
        )
    if current.request != next_state.request:
        raise RunStateConflictError("Durable request identity cannot change.")
    if current.plan is not None and current.plan != next_state.plan:
        raise RunStateConflictError("A persisted plan cannot be removed or changed.")
    if (
        current.plan_fingerprint is not None
        and current.plan_fingerprint != next_state.plan_fingerprint
    ):
        raise RunStateConflictError("A persisted plan fingerprint cannot change.")
    if (
        current.recovery_policy_snapshot is not None
        and current.recovery_policy_snapshot
        != next_state.recovery_policy_snapshot
    ):
        raise RunStateConflictError(
            "A persisted recovery-policy snapshot cannot change."
        )
    if next_state.lifecycle_status not in _RUN_TRANSITIONS[current.lifecycle_status]:
        raise RunStateConflictError(
            f"Illegal durable lifecycle transition {current.lifecycle_status.value} "
            f"-> {next_state.lifecycle_status.value}."
        )
    if len(next_state.trace) < len(current.trace) or next_state.trace[
        : len(current.trace)
    ] != current.trace:
        raise RunStateConflictError("Durable trace history cannot be changed or removed.")
    if not current.steps:
        return
    if len(current.steps) != len(next_state.steps):
        raise RunStateConflictError("Persisted step set cannot change after validation.")
    next_by_id = {result.step_id: result for result in next_state.steps}
    def accepted_unit_member(member):
        if member.status is not StepStatus.SUCCEEDED or member.result is None:
            return False
        terminal = next_by_id.get(member.result.get('execution_unit'))
        return (terminal is not None and terminal.status is StepStatus.SUCCEEDED
                and terminal.result is not None and terminal.verification is not None
                and terminal.verification.passed and terminal.verification.artifact_authority is not None
                and terminal.resolved_arguments.get('continuous_operations') and member.verification is not None
                and member.verification.artifact_authority is None
                and any(dict(record, execution_unit=terminal.step_id) == member.result
                        for record in terminal.result.get('scientific_operations', ())))

    for previous in current.steps:
        following = next_by_id.get(previous.step_id)
        if following is None or following.tool_name != previous.tool_name:
            raise RunStateConflictError("Persisted step identity cannot change.")
        if (following.status not in _STEP_TRANSITIONS[previous.status]
                and not (previous.status is StepStatus.PENDING and accepted_unit_member(following))):
            raise RunStateConflictError(
                f"Illegal persisted step transition for {previous.step_id!r}: "
                f"{previous.status.value} -> {following.status.value}."
            )


class FileRunStore:
    """Versioned JSON RunStore with stable locks and atomic replacement."""

    def __init__(self, root: str | Path) -> None:
        if not isinstance(root, (str, Path)):
            raise TypeError("`root` must be a string or pathlib.Path.")
        resolved = Path(root).expanduser().resolve()
        if resolved.exists() and not resolved.is_dir():
            raise ValueError(f"Run-store root is not a directory: {resolved}")
        try:
            resolved.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RunStoreIOError("Unable to initialize durable run storage.") from exc
        self._root = resolved

    @property
    def root(self) -> Path:
        return self._root

    def state_path(self, run_id: str) -> Path:
        """Return the safe JSON location for a run ID."""

        return self._root / f"{_safe_run_name(run_id)}.json"

    def lock_path(self, run_id: str) -> Path:
        """Return the stable lock-file location for a run ID."""

        return self._root / f"{_safe_run_name(run_id)}.lock"

    def lease_path(self, run_id: str) -> Path:
        """Return the stable execution-lease location for a run ID."""

        return self._root / f"{_safe_run_name(run_id)}.lease"

    def cancellation_path(self, run_id: str) -> Path:
        """Return the safe cancellation-sidecar location for a run ID."""

        return self._root / f"{_safe_run_name(run_id)}.cancel.json"

    @contextmanager
    def execution_lease(self, run_id: str) -> Iterator[None]:
        """Fail fast unless this process can exclusively own run execution.

        The lease removes its in-process reference on context exit. Its stable
        file may remain, but the operating system releases the flock on normal
        exit, exception unwinding, or process death.
        """

        path = self.lease_path(run_id)
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        except OSError as exc:
            raise RunStoreIOError("Unable to open the durable execution lease.") from exc
        acquired = False
        try:
            try:
                os.fchmod(descriptor, 0o600)
            except OSError as exc:
                raise RunStoreIOError(
                    "Unable to secure the durable execution lease."
                ) from exc
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN}:
                    raise RunStoreIOError(
                        "Unable to acquire the durable execution lease."
                    ) from exc
                raise RunAlreadyActiveError(
                    f"Durable run {run_id!r} is already active in another runtime."
                ) from exc
            yield
        finally:
            try:
                if acquired:
                    fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

    @contextmanager
    def _lock(self, run_id: str, *, exclusive: bool) -> Iterator[None]:
        path = self.lock_path(run_id)
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        except OSError as exc:
            raise RunStoreIOError("Unable to open the durable state lock.") from exc
        try:
            try:
                os.fchmod(descriptor, 0o600)
                mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
                fcntl.flock(descriptor, mode)
            except OSError as exc:
                raise RunStoreIOError(
                    "Unable to acquire the durable state lock."
                ) from exc
            yield
        finally:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_UN)
            finally:
                os.close(descriptor)

    def create(self, state: PersistedRunState) -> PersistedRunState:
        if not isinstance(state, PersistedRunState):
            raise TypeError("`state` must be a PersistedRunState.")
        if state.source_schema_version != RUN_STATE_SCHEMA_VERSION:
            raise RunStateConflictError(
                "A newly created run must use current-schema provenance."
            )
        if state.revision != 0:
            raise RunStateConflictError("A newly created run must use revision 0.")
        path = self.state_path(state.run_id)
        with self._lock(state.run_id, exclusive=True):
            if path.exists():
                raise RunAlreadyExistsError(
                    f"Durable run {state.run_id!r} already exists."
                )
            self._write_atomic(path, state)
        return state

    def load(self, run_id: str) -> PersistedRunState:
        path = self.state_path(run_id)
        with self._lock(run_id, exclusive=False):
            raw = self._read_path(path, expected_run_id=run_id)
        # Atomic replacement pins these bytes. Decoding this immutable snapshot
        # need not block cancellation or other writers on the state lock.
        from agent.tools.data.authority_context import current
        context = current()
        if context is None:
            return self._decode_state(raw, expected_run_id=run_id)
        key = (path, run_id)
        saved = context._run_states.get(key)
        if saved is not None and saved[0] == raw:
            return saved[1]
        state = self._decode_state(raw, expected_run_id=run_id)
        if len(context._run_states) >= 8 and key not in context._run_states:
            context._run_states.pop(next(iter(context._run_states)))
        context._run_states[key] = (raw, state)
        return state

    def request_cancellation(self, run_id: str) -> CancellationReceipt:
        """Atomically record idempotent cancellation intent without a main update."""

        state_path = self.state_path(run_id)
        cancellation_path = self.cancellation_path(run_id)
        with self._lock(run_id, exclusive=True):
            current = self._load_path(state_path, expected_run_id=run_id)
            if current.lifecycle_status in _TERMINAL_LIFECYCLES:
                return CancellationReceipt(
                    run_id,
                    CancellationDisposition.ALREADY_TERMINAL,
                    terminal_status=current.lifecycle_status,
                )
            try:
                existing = self._load_cancellation_path(
                    cancellation_path, expected_run_id=run_id
                )
            except FileNotFoundError:
                existing = None
            if existing is not None:
                return CancellationReceipt(
                    run_id,
                    CancellationDisposition.ALREADY_REQUESTED,
                    requested_at=existing.requested_at,
                )
            request = CancellationRequest(
                CANCELLATION_STATE_SCHEMA_VERSION,
                run_id,
                datetime.now(timezone.utc).isoformat(),
            )
            self._write_cancellation_atomic(cancellation_path, request)
            return CancellationReceipt(
                run_id,
                CancellationDisposition.REQUESTED,
                requested_at=request.requested_at,
            )

    def load_cancellation(self, run_id: str) -> CancellationRequest | None:
        """Load validated cancellation intent, returning None only when absent."""

        path = self.cancellation_path(run_id)
        with self._lock(run_id, exclusive=False):
            try:
                return self._load_cancellation_path(path, expected_run_id=run_id)
            except FileNotFoundError:
                return None

    def update(
        self,
        state: PersistedRunState,
        *,
        expected_revision: int,
    ) -> PersistedRunState:
        if not isinstance(state, PersistedRunState):
            raise TypeError("`state` must be a PersistedRunState.")
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise ValueError("`expected_revision` must be a nonnegative integer.")
        if state.revision != expected_revision + 1:
            raise RunStateConflictError(
                "Updated state revision must be exactly expected_revision + 1."
            )
        path = self.state_path(state.run_id)
        with self._lock(state.run_id, exclusive=True):
            current = self._load_path(path, expected_run_id=state.run_id)
            if current.revision != expected_revision:
                raise RunStateConflictError(
                    f"Durable run {state.run_id!r} is at revision "
                    f"{current.revision}, not expected revision {expected_revision}."
                )
            if current.created_at != state.created_at:
                raise RunStateConflictError("Durable run creation identity changed.")
            _validate_update_transition(current, state)
            cancellation: CancellationRequest | None = None
            if (
                state.lifecycle_status in _CANCELLATION_ARBITRATED_LIFECYCLES
                or state.lifecycle_status is RunLifecycleStatus.CANCELLED
            ):
                try:
                    cancellation = self._load_cancellation_path(
                        self.cancellation_path(state.run_id),
                        expected_run_id=state.run_id,
                    )
                except FileNotFoundError:
                    cancellation = None
            if (
                state.lifecycle_status in _CANCELLATION_ARBITRATED_LIFECYCLES
                and cancellation is not None
            ):
                raise CancellationRequestedError(cancellation)
            if (
                state.lifecycle_status is RunLifecycleStatus.CANCELLED
                and cancellation is None
            ):
                raise RunStateConflictError(
                    "A durable CANCELLED transition requires cancellation intent."
                )
            self._write_atomic(path, state)
        return state

    def _load_path(self, path: Path, *, expected_run_id: str) -> PersistedRunState:
        return self._decode_state(self._read_path(path, expected_run_id=expected_run_id),
                                  expected_run_id=expected_run_id)

    def _read_path(self, path: Path, *, expected_run_id: str) -> bytes:
        try:
            return path.read_bytes()
        except FileNotFoundError as exc:
            raise RunNotFoundError(
                f"Durable run {expected_run_id!r} was not found."
            ) from exc
        except OSError as exc:
            raise RunStoreIOError("Unable to read durable run state.") from exc

    def _decode_state(self, raw: bytes, *, expected_run_id: str) -> PersistedRunState:
        try:
            decoded = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_constant,
            )
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            _DuplicateJsonKey,
            RecursionError,
            ValueError,
        ) as exc:
            raise RunStateCorruptionError(
                f"Durable run state is malformed JSON: {exc}"
            ) from exc
        if not isinstance(decoded, Mapping):
            raise RunStateCorruptionError("Durable run envelope must be a JSON object.")
        expected_fields = {"format", "schema_version", "integrity", "record"}
        if set(decoded) != expected_fields:
            raise RunStateCorruptionError(
                "Durable run envelope fields do not match schema."
            )
        if decoded["format"] != RUN_STATE_FORMAT:
            raise RunStateCorruptionError("Durable run format identifier is invalid.")
        version = decoded["schema_version"]
        supported_versions = {
            RUN_STATE_SCHEMA_VERSION,
            *LEGACY_RUN_STATE_SCHEMA_VERSIONS,
        }
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version not in supported_versions
        ):
            raise RunStateVersionError(
                f"Unsupported durable run schema version {version!r}."
            )
        integrity = decoded["integrity"]
        if not isinstance(integrity, Mapping) or set(integrity) != {
            "algorithm",
            "digest",
        }:
            raise RunStateCorruptionError("Durable run integrity block is invalid.")
        if integrity["algorithm"] != "sha256" or not isinstance(
            integrity["digest"], str
        ):
            raise RunStateCorruptionError("Durable run integrity metadata is invalid.")
        record = decoded["record"]
        if _record_digest(record) != integrity["digest"]:
            raise RunStateCorruptionError("Durable run integrity digest does not match.")
        if not isinstance(record, Mapping):
            raise RunStateCorruptionError("Durable run record must be a JSON object.")
        record_version = record.get("schema_version")
        if record_version != version or isinstance(record_version, bool):
            raise RunStateVersionError(
                "Envelope and record schema versions do not match."
            )
        try:
            state = PersistedRunState.from_dict(record)
        except (TypeError, ValueError, KeyError) as exc:
            if "schema version" in str(exc).lower():
                raise RunStateVersionError(str(exc)) from exc
            raise RunStateCorruptionError(
                f"Durable run record violates its schema: {exc}"
            ) from exc
        if state.run_id != expected_run_id:
            raise RunStateCorruptionError(
                "Durable run identity does not match its storage location."
            )
        return state

    def _load_cancellation_path(
        self, path: Path, *, expected_run_id: str
    ) -> CancellationRequest:
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise RunStoreIOError(
                "Unable to read durable cancellation state."
            ) from exc
        try:
            decoded = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_constant,
            )
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            _DuplicateJsonKey,
            RecursionError,
            ValueError,
        ) as exc:
            raise CancellationStateCorruptionError(
                f"Durable cancellation state is malformed JSON: {exc}"
            ) from exc
        if not isinstance(decoded, Mapping):
            raise CancellationStateCorruptionError(
                "Durable cancellation envelope must be a JSON object."
            )
        expected_fields = {"format", "schema_version", "integrity", "record"}
        if set(decoded) != expected_fields:
            raise CancellationStateCorruptionError(
                "Durable cancellation envelope fields do not match schema."
            )
        if decoded["format"] != CANCELLATION_STATE_FORMAT:
            raise CancellationStateCorruptionError(
                "Durable cancellation format identifier is invalid."
            )
        version = decoded["schema_version"]
        if (
            isinstance(version, bool)
            or not isinstance(version, int)
            or version != CANCELLATION_STATE_SCHEMA_VERSION
        ):
            raise CancellationStateVersionError(
                f"Unsupported durable cancellation schema version {version!r}."
            )
        integrity = decoded["integrity"]
        if not isinstance(integrity, Mapping) or set(integrity) != {
            "algorithm",
            "digest",
        }:
            raise CancellationStateCorruptionError(
                "Durable cancellation integrity block is invalid."
            )
        if integrity["algorithm"] != "sha256" or not isinstance(
            integrity["digest"], str
        ):
            raise CancellationStateCorruptionError(
                "Durable cancellation integrity metadata is invalid."
            )
        record = decoded["record"]
        if _record_digest(record) != integrity["digest"]:
            raise CancellationStateCorruptionError(
                "Durable cancellation integrity digest does not match."
            )
        try:
            request = CancellationRequest.from_dict(record)
        except (TypeError, ValueError, KeyError) as exc:
            if "schema version" in str(exc).lower():
                raise CancellationStateVersionError(str(exc)) from exc
            raise CancellationStateCorruptionError(
                f"Durable cancellation record violates its schema: {exc}"
            ) from exc
        if request.schema_version != version:
            raise CancellationStateVersionError(
                "Cancellation envelope and record schema versions do not match."
            )
        if request.run_id != expected_run_id:
            raise CancellationStateCorruptionError(
                "Durable cancellation identity does not match its storage location."
            )
        return request

    def _write_atomic(self, path: Path, state: PersistedRunState) -> None:
        self._write_record_atomic(path, state.to_dict(), RUN_STATE_FORMAT, RUN_STATE_SCHEMA_VERSION)

    def _write_record_atomic(self, path, record, format_name, version):
        envelope = {
            "format": format_name,
            "schema_version": version,
            "integrity": {
                "algorithm": "sha256",
                "digest": _record_digest(record),
            },
            "record": record,
        }
        payload = _canonical_json_bytes(envelope)
        temporary: Path | None = None
        try:
            descriptor, name = tempfile.mkstemp(
                dir=self._root,
                prefix=f".{path.stem}.",
                suffix=".tmp",
            )
            temporary = Path(name)
            try:
                os.fchmod(descriptor, 0o600)
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
            except BaseException:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
                raise
            os.replace(temporary, path)
            temporary = None
            os.chmod(path, 0o600)
            directory_descriptor = os.open(self._root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        except OSError as exc:
            raise RunStoreIOError("Unable to write durable run state safely.") from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _load_qualified_authorities(self, run_id):
        """Read additive qualification; never modify terminal execution history."""
        with self._lock(run_id, exclusive=False):
            return self._load_qualification_path(run_id)

    def _load_qualification_path(self, run_id, state=None):
        path = self.state_path(run_id).with_suffix('.authority.json')
        if path.is_symlink():
            raise RunStateCorruptionError('Qualification sidecar must not be a symlink.')
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return {}
        except OSError as exc:
            raise RunStoreIOError('Unable to read scientific qualification.') from exc
        # An absent optional sidecar grants no authority. Decode the Run only
        # when there is qualification content whose state anchor must be checked.
        if state is None:
            state = self._load_path(self.state_path(run_id), expected_run_id=run_id)
        try:
            value = json.loads(raw, object_pairs_hook=_reject_duplicate_keys,
                               parse_constant=_reject_constant)
            if (set(value) != {'format', 'schema_version', 'integrity', 'record'}
                    or value['format'] != 'agent.scientific-authority-qualification'
                    or type(value['schema_version']) is not int or value['schema_version'] != 1):
                raise ValueError('Invalid qualification envelope.')
            record = value['record']
            if (set(record) != {'run_id', 'source_state_sha256', 'authorities'}
                    or record['run_id'] != run_id
                    or record['source_state_sha256'] != _record_digest(state.to_dict())
                    or not isinstance(record['authorities'], dict) or not record['authorities']
                    or value['integrity'] != {'algorithm': 'sha256', 'digest': _record_digest(record)}):
                raise ValueError('Qualification does not match accepted execution.')
            return record['authorities']
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            raise RunStateCorruptionError('Invalid scientific qualification sidecar.') from exc

    def _publish_qualified_authorities(self, run_id, authorities, *, expected_state):
        from agent.tools._cancellation import cancellation_checkpoint
        # A cancellation callback may itself read RunStore. Invoke it before
        # taking the state lock; the small atomic write has no internal callback.
        cancellation_checkpoint()
        with self._lock(run_id, exclusive=True):
            state = self._load_path(self.state_path(run_id), expected_run_id=run_id)
            if (state != expected_state or state.lifecycle_status is not RunLifecycleStatus.SUCCEEDED
                    or state.source_schema_version != RUN_STATE_SCHEMA_VERSION):
                raise RunStateConflictError('Qualification execution anchor changed.')
            existing = self._load_qualification_path(run_id, state)
            if existing:
                if existing != authorities:
                    raise RunStateConflictError('Scientific qualification already exists.')
                return
            record = dict(run_id=run_id, source_state_sha256=_record_digest(state.to_dict()),
                          authorities=authorities)
            path = self.state_path(run_id).with_suffix('.authority.json')
            try:
                self._write_record_atomic(path, record,
                    'agent.scientific-authority-qualification', 1)
            except BaseException:
                # Readers hold the same state lock. A failed publication must
                # not expose new authority after this operation releases it.
                path.unlink(missing_ok=True)
                descriptor = os.open(self._root, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
                raise

    def _write_cancellation_atomic(
        self, path: Path, request: CancellationRequest
    ) -> None:
        record = request.to_dict()
        envelope = {
            "format": CANCELLATION_STATE_FORMAT,
            "schema_version": CANCELLATION_STATE_SCHEMA_VERSION,
            "integrity": {
                "algorithm": "sha256",
                "digest": _record_digest(record),
            },
            "record": record,
        }
        payload = _canonical_json_bytes(envelope)
        temporary: Path | None = None
        try:
            descriptor, name = tempfile.mkstemp(
                dir=self._root,
                prefix=f".{path.stem}.",
                suffix=".tmp",
            )
            temporary = Path(name)
            try:
                os.fchmod(descriptor, 0o600)
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
            except BaseException:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
                raise
            os.replace(temporary, path)
            temporary = None
            os.chmod(path, 0o600)
            directory_descriptor = os.open(self._root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        except OSError as exc:
            raise RunStoreIOError(
                "Unable to write durable cancellation state safely."
            ) from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


__all__ = [
    "CANCELLATION_STATE_FORMAT",
    "CancellationRequestedError",
    "CancellationStateCorruptionError",
    "CancellationStateVersionError",
    "FileRunStore",
    "RUN_STATE_FORMAT",
    "RunAlreadyActiveError",
    "RunAlreadyExistsError",
    "RunNotFoundError",
    "RecoveryPolicyIncompatibleError",
    "RecoveryPolicyUnknownError",
    "RunStateConflictError",
    "RunStateCorruptionError",
    "RunStateVersionError",
    "RunStore",
    "RunStoreError",
    "RunStoreIOError",
]
