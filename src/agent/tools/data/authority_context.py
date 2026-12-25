"""Operation-local scientific proofs and accepted artifact authorities.

Standalone verification uses the scientific owner's contract; accepted recovery
may import persisted proofs. Proofs are created only after that verifier returns
and its complete required closure remains stable.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from pathlib import Path

from agent.schemas.verification_authority import AuthorityError, digest
from agent.schemas.orchestration import freeze_json_mapping, _serialize
from agent.tools._file_identity import snapshot

_CURRENT = ContextVar('scientific_authority_operation', default=None)


def current():
    return _CURRENT.get()


@contextmanager
def authority_operation(context):
    token = _CURRENT.set(context)
    try:
        yield context
    finally:
        _CURRENT.reset(token)


@dataclass(frozen=True)
class ScientificProof:
    identity: str
    kind: str
    description: object
    result_metadata: object


class VerificationContext:
    def __init__(self):
        self.proofs = {}
        self.locations = {}
        self.accepted = {}
        self._hashes = {}
        self._run_states = {}
        self._manifests = {}
        self.source_contexts = {}
        self.validate_anchors = lambda: None
        self.completed_steps = None
        self.verified_feature_space = None
        self.execution = None
        self.defer_hash_cancellation = False

    def register_execution(self, kind, output_dir, identity):
        self.execution = (kind, Path(output_dir), identity)

    def execution_for(self, kind, path):
        # Canonical integrity is implied by a qualified producer, but never
        # identifies that producer or borrows a downstream execution identity.
        if kind == 'generic_fragments':
            return 'canonical_integrity_dependency'
        for (name, _), accepted in self.accepted.items():
            if name == str(path):
                return accepted['record']['execution_identity']
        if self.execution is not None:
            owner_kind, root, identity = self.execution
            if kind == owner_kind and Path(path).is_relative_to(root):
                return identity
        return 'independently_verified_dependency'

    def files(self, paths):
        from agent.tools._file_identity import file_closure
        entries = []
        for name in sorted(set(map(str, paths))):
            key = (name, snapshot(name))
            if key not in self._hashes:
                # Authority bookkeeping must not add cancellation boundaries to
                # the existing producer/publication lifecycle. Owned scientific
                # work retains its original cooperative checkpoints.
                from agent.tools._cancellation import cancellation_scope
                boundary = cancellation_scope(None) if self.defer_hash_cancellation else nullcontext()
                with boundary:
                    entry = file_closure([name])[0]
                if key != (name, snapshot(name)):
                    raise AuthorityError('File changed during authority validation.')
                self._hashes[key] = freeze_json_mapping(entry, 'file_binding')
            entries.append(_serialize(self._hashes[key]))
        return entries

    def read_manifest(self, path, sha, read):
        name = str(path)
        observed = snapshot(name)
        key = (name, sha, observed)
        if key not in self._manifests:
            # A producer may have pinned the exact bytes before parsing the manifest.
            pin = self._hashes.get((name, observed))
            value = read(name, None if pin and pin['sha256'] == sha else sha)
            if snapshot(name) != observed:
                raise AuthorityError('Scientific manifest changed during validation.')
            if sha is not None:
                self._hashes[name, observed] = freeze_json_mapping(
                    dict(path=name, sha256=sha, size_bytes=observed[2]), 'manifest_pin')
            if len(self._manifests) >= 16:
                self._manifests.pop(next(iter(self._manifests)))
            self._manifests[key] = value
        return self._manifests[key]

    def describe(self, kind, path, sha):
        from agent.tools.scientific_authority import describe
        description = describe(kind, path, sha, self)
        accepted = self.accepted.get((str(path), description['manifest_sha256']))
        if accepted is not None:
            expected = _serialize(accepted['record']['files'])
            described = {f['path']: f for f in description['files']}
            # Reuse the owner's checked closure; only the outer receipt is absent.
            described.update({f['path']: f for f in self.files(
                f['path'] for f in expected if f['path'] not in described)})
            if sorted(described.values(), key=lambda f: f['path']) != expected:
                raise AuthorityError('Accepted publication/receipt integrity changed.')
        key = digest(description['proof_identity'])
        location = (kind, str(path))
        if location in self.locations and self.locations[location] != (key, description['manifest_sha256']):
            raise AuthorityError('Previously verified artifact or dependency changed.')
        return description, key

    def verify(self, kind, function, args, kwargs):
        from agent.tools.scientific_authority import (
            reuse_result, runtime_compatibility, needs_source_snapshot, proof_metadata,
        )
        self.validate_anchors()
        path = Path(args[0] if args else kwargs.get('path', kwargs.get('manifest_path')))
        sha = kwargs.get('expected_sha256')
        description, key = self.describe(kind, path, sha)
        runtime_compatibility(kind, description, kwargs)
        custom_limits = False
        if kind == 'matrix':
            from ._matrix_storage import MatrixLimits
            custom_limits = kwargs.get('limits', MatrixLimits()) != MatrixLimits()
        if key in self.proofs and not custom_limits:
            self.locations[kind, str(path)] = (key, description['manifest_sha256'])
            self.validate_anchors()
            return reuse_result(kind, description, self.proofs[key], kwargs)
        # Source freshness is owned here, not by later downstream consumption.
        sources = description['historical_sources'] if needs_source_snapshot(kind, description) else []
        paths = [f['path'] for f in description['files'] + sources]
        before = {p: snapshot(p) for p in paths}
        result = function(*args, **kwargs)
        after, after_key = self.describe(kind, path, sha)
        if key != after_key or before != {p: snapshot(p) for p in paths}:
            raise AuthorityError('Scientific verification inputs changed before completion.')
        self.validate_anchors()
        metadata = proof_metadata(kind, result, self, description=after)
        proof = ScientificProof(key, kind, freeze_json_mapping(after, 'scientific_proof'),
                                freeze_json_mapping(metadata, 'proof_metadata'))
        self.proofs[key] = proof
        self.locations[kind, str(path)] = (key, description['manifest_sha256'])
        return result

    def moved(self, source, destination):
        source, destination = Path(source), Path(destination)
        for (kind, name), (key, _) in tuple(self.locations.items()):
            path = Path(name)
            if path.is_relative_to(source):
                new = destination / path.relative_to(source)
                description, current_key = self.describe(kind, new, None)
                if current_key != key:
                    raise AuthorityError('Publication move changed independently verified content.')
                self.locations[kind, str(new)] = (key, description['manifest_sha256'])
                del self.locations[kind, name]


def owned_verification(kind):
    def decorate(function):
        @wraps(function)
        def verify(*args, **kwargs):
            context = current()
            if context is None:
                return function(*args, **kwargs)
            return context.verify(kind, function, args, kwargs)
        return verify
    return decorate


def publication_moved(source, destination):
    if current() is not None:
        from agent.tools._cancellation import cancellation_scope
        # Publication has committed; preserve terminal-success cancellation ordering.
        with cancellation_scope(None):
            current().moved(source, destination)


def execution_authorities(function):
    @wraps(function)
    def execute(*args, **kwargs):
        from agent.orchestration.prior_outputs import references, required_store
        from agent.orchestration.annotation_runs import child_source_context
        from agent.orchestration.prior_outputs import merge_context
        sources = child_source_context()
        outer = current()
        plan = args[1] if len(args) > 1 else kwargs.get('plan')
        if references(plan):
            from agent.orchestration.verification_authority import _load_context
            run_id = kwargs.get('durable_run_id')
            if run_id is None:
                raise AuthorityError('Historical execution requires durable run persistence.')
            context = _load_context(required_store(), run_id, 'historical_verified_sources.v1', registry=args[0]._registry)
        elif kwargs.get('durable_run_id') is None or kwargs.get('completed_steps'):
            return function(*args, **kwargs)
        else:
            context = VerificationContext()
            if outer is not None:
                context._hashes = outer._hashes
                context._manifests = outer._manifests
        if outer is not None:
            context.completed_steps = outer.completed_steps
        if sources is not None:
            merge_context(context, sources)
        context.defer_hash_cancellation = True
        with authority_operation(context):
            return function(*args, **kwargs)
    return execute


def snapshot_worker_context(context):
    """Private process handoff of existing invocation proofs, never new authority."""
    if context is None:
        return None
    context.validate_anchors()
    return dict(proofs=[dict(identity=p.identity, kind=p.kind,
        description=_serialize(p.description), result_metadata=_serialize(p.result_metadata))
        for p in context.proofs.values()],
        locations=[[list(key), list(value)] for key, value in context.locations.items()],
        accepted=[[list(key), _serialize(value)] for key, value in context.accepted.items()],
        hashes=[[name, list(observed), _serialize(pin)]
                for (name, observed), pin in context._hashes.items()],
        execution=None if context.execution is None else
            [context.execution[0], str(context.execution[1]), context.execution[2]])


def restore_worker_context(value):
    """Only called on the supervisor's private response/request channel."""
    context = VerificationContext()
    if value is None:
        return context
    for row in value['proofs']:
        proof = ScientificProof(row['identity'], row['kind'],
            freeze_json_mapping(row['description'], 'worker_proof'),
            freeze_json_mapping(row['result_metadata'], 'worker_metadata'))
        context.proofs[proof.identity] = proof
    context.locations = {tuple(key): tuple(item) for key, item in value['locations']}
    context.accepted = {tuple(key): dict(record=freeze_json_mapping(item['record'], 'worker_accepted'),
                                      identity=item['identity'])
                        for key, item in value['accepted']}
    context._hashes = {(name, tuple(observed)): freeze_json_mapping(pin, 'worker_file')
                       for name, observed, pin in value.get('hashes', [])}
    if value['execution'] is not None:
        context.register_execution(*value['execution'])
    return context
