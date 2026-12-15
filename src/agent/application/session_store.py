"""Local atomic session snapshots, separate from scientific FileRunStore records."""
from contextlib import contextmanager
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile

from .session_state import AnalysisSession, SessionError, SessionConflictError, canonical, digest, text

MAX_SESSION_BYTES = 16 * 1024 * 1024


TRANSIENT_PROVIDER_ERRORS = frozenset({
    'PROVIDER_CONNECTION_FAILED', 'PROVIDER_TIMEOUT', 'PROVIDER_UNAVAILABLE', 'PROVIDER_RATE_LIMITED',
})
FINALIZATION_ERRORS = frozenset({'APP_REPORT_FAILED', 'APP_EVIDENCE_FAILED', 'APP_VISUALIZATION_FAILED'})


def finalization_failed(presentation):
    return bool(presentation and presentation.get('kind') == 'execute'
        and presentation.get('status') == 'run_succeeded'
        and (presentation.get('error') or {}).get('code') in FINALIZATION_ERRORS
        and not presentation.get('scientific') and not presentation.get('artifacts'))


def provider_retryable(state, item):
    return bool(item and item.status == 'failed' and item.presentation
        and (item.presentation.get('error') or {}).get('code') in TRANSIENT_PROVIDER_ERRORS
        and not item.presentation.get('scientific') and not item.presentation.get('artifacts')
        and not item.cluster_review and (item.submission or {}).get('profile_id')
        and item == state.interactions[-1] and item.base_generation == state.generation
        and item.base_revision_id == state.active_revision_id
        and not any(turn.turn_id == item.turn_id for turn in state.turns))


def completion_explanation_failed(turn, presentation):
    return bool(turn is not None and turn.revision_id and turn.request_id
        and turn.status in {'activated', 'stale'} and presentation
        and presentation.get('kind') == 'execute' and presentation.get('status') == turn.status
        and presentation.get('error') and presentation.get('scientific') is None)


class SessionNotFoundError(SessionError):
    """The addressed Session snapshot does not exist."""


class FileSessionStore:
    """Trusted-local storage; no database, artifact discovery, or scientific verification."""

    def __init__(self, root):
        self.root = Path(root)
        # One bounded immutable snapshot. Reuse requires exact file bytes, never
        # a timestamp, generation or filesystem identity alone.
        self._cached = None
        self._check_root()

    def _check_root(self):
        if self.root.is_symlink() or not self.root.is_dir() or self.root != self.root.resolve():
            raise SessionError('Invalid session directory.')

    def _path(self, session_id, suffix):
        self._check_root()
        text(session_id)
        path = self.root / (hashlib.sha256(session_id.encode()).hexdigest() + suffix)
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise SessionError('Invalid session file type.')
        return path

    @contextmanager
    def _lock(self, session_id):
        path = self._path(session_id, '.lock')
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SessionError('Invalid session lock.')
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)

    def create(self, session_id):
        state = AnalysisSession(session_id)
        with self._lock(session_id):
            if self._path(session_id, '.json').exists():
                raise SessionConflictError('Session already exists.')
            self._write(state)
        return state

    def load(self, session_id):
        with self._lock(session_id):
            return self._load(session_id)

    @contextmanager
    def processing_lease(self, session_id, turn_id):
        """Bound one interactive caller without authorizing scientific recovery."""
        text(turn_id)
        path = self._path(session_id, '.turn-' + digest({'turn_id': turn_id}) + '.lease')
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SessionError('Invalid interactive processing lease.')
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise SessionConflictError('Interaction is already being processed.') from exc
            yield
        finally:
            os.close(fd)

    def is_processing(self, session_id, turn_id):
        """Observe the existing OS lease without creating or changing records."""
        text(turn_id)
        path = self._path(session_id, '.turn-' + digest({'turn_id': turn_id}) + '.lease')
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return False
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise SessionError('Invalid interactive processing lease.')
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False
        finally:
            os.close(fd)

    def _load(self, session_id):
        def pairs(items):
            value = {}
            for key, item in items:
                if key in value:
                    raise SessionError('Duplicate session JSON key.')
                value[key] = item
            return value
        try:
            snapshot = self._path(session_id, '.json')
            try:
                stream = snapshot.open('rb')
            except FileNotFoundError as exc:
                raise SessionNotFoundError('Session snapshot does not exist.') from exc
            with stream:
                raw = stream.read(MAX_SESSION_BYTES + 1)
            if len(raw) > MAX_SESSION_BYTES:
                raise SessionError('Session storage limit exceeded.')
            cached = self._cached
            if cached is not None and cached[0] == session_id and cached[1] == raw:
                return cached[2]
            envelope = json.loads(raw, object_pairs_hook=pairs)
            if (type(envelope) is not dict or set(envelope) != {'format', 'record', 'sha256'}
                    or envelope['format'] != 'agent.analysis-session.v1'
                    or envelope['sha256'] != digest(envelope['record'])):
                raise SessionError('Invalid session checksum/envelope.')
            state = AnalysisSession.from_dict(envelope['record'])
            if state.session_id != session_id:
                raise SessionError('Session identity mismatch.')
            self._cached = (session_id, raw, state)
            return state
        except SessionError:
            raise
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
            raise SessionError('Session unavailable or corrupt.') from exc

    def _update(self, session_id, change, *, explanation_turn_id=None, retry_turn_id=None, recovery_turn_id=None):
        """Serialize metadata changes; caller performs generation CAS inside change."""
        with self._lock(session_id):
            before = self._load(session_id)
            after = change(before)
            if not isinstance(after, AnalysisSession) or after.session_id != before.session_id:
                raise SessionError('Invalid session update.')
            if (after.revisions[:len(before.revisions)] != before.revisions
                    or after.navigation[:len(before.navigation)] != before.navigation
                    or len(after.turns) < len(before.turns)):
                raise SessionConflictError('Historical session records are immutable.')
            if len(after.interactions) < len(before.interactions):
                raise SessionConflictError('Interaction history cannot shrink.')
            for old, new in zip(before.interactions, after.interactions):
                if (old.turn_id, old.utterance, old.base_revision_id, old.base_generation, old.snapshot, old.submission) != (
                    new.turn_id, new.utterance, new.base_revision_id, new.base_generation, new.snapshot, new.submission):
                    raise SessionConflictError('Captured interaction cannot change.')
                if old.turn_id == retry_turn_id:
                    if (not provider_retryable(before, old)
                            or new != old.restart_provider_attempt()
                            or after != replace(before, interactions=(*before.interactions[:-1], new))):
                        raise SessionConflictError('Invalid provider retry.')
                    continue
                if old.turn_id == recovery_turn_id:
                    turn = before.turn(old.turn_id)
                    if (not finalization_failed(old.presentation) or not turn.request_id
                            or turn.status not in {'run_succeeded', 'activated', 'stale'}
                            or new != old.archive_failure(presentation=new.presentation)
                            or not new.presentation or new.presentation['kind'] != 'execute'
                            or new.presentation['status'] != turn.status
                            or (turn.status == 'run_succeeded' and not finalization_failed(new.presentation))
                            or after != replace(before, interactions=tuple(
                                new if i.turn_id == old.turn_id else i for i in before.interactions))):
                        raise SessionConflictError('Invalid finalization response.')
                    continue
                if old.failed_attempts != new.failed_attempts:
                    raise SessionConflictError('Previous attempts cannot change.')
                if old.admitted is not None and old.admitted != new.admitted:
                    raise SessionConflictError('Admitted intent cannot change.')
                resolving = (old.status == 'interpreting' and old.language_source == 'inherited'
                             and new.language_source == 'authored')
                if (old.language, old.language_source) != (new.language, new.language_source) and not resolving:
                    raise SessionConflictError('Resolved interaction language cannot change.')
                if old.preparation is not None and old.preparation != new.preparation:
                    raise SessionConflictError('Canonical preparation history cannot change.')
                if old.prerequisite is not None and old.prerequisite != new.prerequisite:
                    raise SessionConflictError('Pending scientific declaration cannot change.')
                if old.guidance_candidates is not None and old.guidance_candidates != new.guidance_candidates:
                    raise SessionConflictError('Completed candidate references cannot change.')
                if old.cluster_review is not None and old.cluster_review != new.cluster_review:
                    raise SessionConflictError('Recorded cluster review cannot change.')
                if old.presentation is not None and old.presentation != new.presentation:
                    if old.turn_id != explanation_turn_id:
                        raise SessionConflictError('Displayed presentation cannot change.')
                    explanation_turn = before.turn(explanation_turn_id)
                    editable = {'text', 'error', 'scientific', 'language', 'version'}
                    if (not completion_explanation_failed(explanation_turn, old.presentation)
                            or new.presentation is None
                            or new != replace(old, presentation=new.presentation)
                            or {k:v for k,v in old.presentation.items() if k not in editable}
                               != {k:v for k,v in new.presentation.items() if k not in editable}
                            or (after.turns, after.revisions, after.generation)
                               != (before.turns, before.revisions, before.generation)):
                        raise SessionConflictError('Explanation retry must preserve the accepted scientific result.')
                if (old.status in {'clarification', 'navigated', 'answered', 'failed'}
                        and old != replace(new, presentation=old.presentation)):
                    raise SessionConflictError('Terminal interaction cannot change.')
            for old, new in zip(before.turns, after.turns):
                if (old.turn_id, old.base_revision_id, old.base_generation, old.request_id,
                    old.request_sha256, old.selections, old.retained_outputs) != (
                    new.turn_id, new.base_revision_id, new.base_generation, new.request_id,
                    new.request_sha256, new.selections, new.retained_outputs):
                    raise SessionConflictError('Turn identity cannot change.')
                if old.run_id is not None and old.run_id != new.run_id:
                    raise SessionConflictError('Associated run cannot change.')
                if old.status in {'activated', 'stale', 'failed', 'cancelled', 'planned', 'clarification'} and old != new:
                    raise SessionConflictError('Completed turn is immutable.')
                if old.completion_files and old != new and (
                        old.completion_files != new.completion_files
                        or old.run_result_sha256 != new.run_result_sha256):
                    raise SessionConflictError('Application completion cannot change.')
            if after != before:
                self._write(after)
            return after

    def _write(self, state):
        # Frozen constructors validate records and their historical relationships.
        # Serializing them does not require decoding and validating history again.
        record = state.to_dict()
        payload = canonical({'format': 'agent.analysis-session.v1', 'record': record,
                             'sha256': digest(record)})
        if len(payload) > MAX_SESSION_BYTES:
            raise SessionError('Session storage limit exceeded.')
        path = self._path(state.session_id, '.json')
        fd, name = tempfile.mkstemp(dir=self.root, prefix='.' + path.stem, suffix='.tmp')
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, path)
            directory = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
            self._cached = (state.session_id, payload, state)
        finally:
            Path(name).unlink(missing_ok=True)
