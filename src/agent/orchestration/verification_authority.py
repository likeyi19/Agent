"""Load authority only from operator-owned accepted execution persistence.

RunStore is a trusted application dependency, not a user/planner input. Its
existing checksum/revision protections are not authentication against an actor
who can replace the store itself. No manifest/receipt-only adoption API exists.
"""
from agent.schemas import StepStatus
from agent.schemas.verification_authority import (
    AuthorityError, AuthorityValidation, VerifiedArtifactAuthority, digest,
)
from agent.tools.data.fragments_authority_contract import (
    StoredFragmentAuthority, contract_for_tool, validate_publication_integrity,
)
from .durable_tool_recovery import execution_identity
from .registry import build_default_tool_registry

def _qualified_records(store, run_id):
    loader = getattr(store, '_load_qualified_authorities', None)
    return {} if loader is None else loader(run_id)


def _accepted_step(store, run_id, step_id, *, state=None):
    """Read the accepted execution anchor without granting artifact authority."""
    state = store.load(run_id) if state is None else state
    if state.run_id != run_id or state.plan is None:
        raise AuthorityError('Missing accepted execution.')
    steps = [s for s in state.steps if s.step_id == step_id]
    planned = [s for s in state.plan.steps if s.step_id == step_id]
    if len(steps) != 1 or len(planned) != 1:
        raise AuthorityError('Ambiguous accepted step.')
    stored, step = steps[0], planned[0]
    verification = stored.verification
    if (stored.tool_name != step.tool_name
            or stored.status is not StepStatus.SUCCEEDED or stored.result is None or stored.error is not None
            or verification is None or not verification.passed or verification.target_type != 'step'
            or verification.target_id != step_id):
        raise AuthorityError('No recorded scientific authority; legacy qualification is not implicit.')
    return stored, step, state


def _accepted(store, run_id, step_id, *, state=None, registry=None):
    stored, step, state = _accepted_step(store, run_id, step_id, state=state)
    return _step_authority(store, stored, step, state, registry)


def _step_authority(store, stored, step, state, registry, records=None):
    run_id, step_id = state.run_id, stored.step_id
    registry = build_default_tool_registry() if registry is None else registry
    spec = registry.get(step.tool_name)
    if step.tool_name == 'call_scATAC_peaks':
        from agent.tools.analysis import macs3
        if stored.result.get('contract_version') == macs3.LEGACY_CONTRACT:
            # Read-only v1 identity uses its recorded policy. The current v2
            # Registry still rejects legacy arguments and cannot execute v1.
            from types import SimpleNamespace
            policy = state.recovery_policy_snapshot
            if policy is None or not any(t.tool_name == step.tool_name
                    and t.classifier_version == macs3.LEGACY_POLICY for t in policy.tools):
                raise AuthorityError('Historical peaks lack their original recovery policy.')
            spec = SimpleNamespace(name=spec.name, recovery_policy_version=macs3.LEGACY_POLICY)
    identity = execution_identity(run_id, state.plan, step, spec)
    original = stored.verification.artifact_authority
    qualified = (_qualified_records(store, run_id) if records is None else records).get(step_id)
    if original is not None:
        previous = VerifiedArtifactAuthority(original)
        if previous.record['execution_identity'] != identity:
            raise AuthorityError('Historical authority belongs to a different execution.')
        if previous.record['schema_version'] == 1:
            contract_for_tool(step.tool_name).require(previous)
        elif qualified is not None and previous != VerifiedArtifactAuthority(qualified):
            raise AuthorityError('Qualification conflicts with existing current authority.')
    if original is None and qualified is None:
        raise AuthorityError('No recorded scientific authority; legacy qualification is not implicit.')
    authority = previous if qualified is None else VerifiedArtifactAuthority(qualified)
    if qualified is not None and authority.record['schema_version'] != 2:
        raise AuthorityError('Qualification requires current scientific authority.')
    if authority.record['schema_version'] == 1:
        contract_for_tool(step.tool_name).require(authority)
    else:
        from agent.tools.scientific_authority import supports_tool
        if not supports_tool(step.tool_name, registry):
            raise AuthorityError('Unsupported scientific authority contract.')
    if authority.record['execution_identity'] != identity:
        raise AuthorityError('Authority belongs to a different execution.')
    # Bind handle to the entire accepted step, not only its mutable artifact paths.
    # canonical() already serializes these immutable models. Materializing two
    # complete dictionaries first traversed large native parameter arrays twice.
    return stored, authority, identity, digest({'step': stored, 'authority': authority.record})


def load_fragment_authority(store, run_id, step_id, *, source_policy=None):
    """Load newly recorded authority; never create or upgrade legacy provenance."""
    stored, recorded, _, original_anchor = _accepted(store, run_id, step_id)
    if recorded.record['schema_version'] == 2:
        return load_scientific_authority(store, run_id, step_id, source_policy=source_policy or 'historical_verified_sources.v1')
    if source_policy not in (None, 'current_source_freshness.v1'):
        raise AuthorityError('Version 1 authority retains current-source validation semantics.')

    def validate(path, sha, producer_kind):
        stored, authority, identity, anchor = _accepted(store, run_id, step_id)
        if anchor != original_anchor:
            raise AuthorityError('Accepted verification anchor changed.')
        if producer_kind is not None and authority.record['producer_qualification']['kind'] != producer_kind:
            raise AuthorityError('Producer qualification cannot substitute for another producer.')
        if stored.result['manifest_path'] != str(path) or stored.result['manifest_sha256'] != sha:
            raise AuthorityError('Consumer requested a different artifact identity.')
        validate_publication_integrity(authority, stored.resolved_arguments, stored.result, identity)
        if _accepted(store, run_id, step_id)[3] != anchor:
            raise AuthorityError('Accepted verification anchor changed during validation.')
        return AuthorityValidation(authority.identity_sha256)
    handle = StoredFragmentAuthority._from_accepted_store(validate)
    handle.validate(stored.result['manifest_path'], stored.result['manifest_sha256'])
    return handle


from .prior_outputs import source_load_guard

@source_load_guard
def _load_context(store, run_id, source_policy, *, steps=None, context=None):
    from agent.tools.data.authority_context import VerificationContext, ScientificProof, current
    from agent.tools.scientific_authority import tool_kind, _publication_record
    from agent.schemas.orchestration import freeze_json_mapping
    from pathlib import Path
    if source_policy not in ('historical_verified_sources.v1', 'current_source_freshness.v1'):
        raise AuthorityError('Unsupported source freshness policy.')
    registry = build_default_tool_registry()
    state = store.load(run_id)
    from .prior_outputs import import_plan_sources
    if context is None:
        context = VerificationContext()
        if current() is not None:
            context._hashes = current()._hashes
            context._manifests = current()._manifests
    if steps is None:
        import_plan_sources(state.plan, context, store)
    else:
        from agent.schemas import StepOutputRef
        by_id = {step.step_id: step for step in state.plan.steps}
        pending = list(steps)
        steps = set()
        while pending:
            key = pending.pop()
            if key in steps:
                continue
            steps.add(key)
            pending.extend(v.step_id for v in by_id[key].arguments.values() if isinstance(v, StepOutputRef))
        import_plan_sources(state.plan, context, store, steps=steps)
    selected = []
    qualified = _qualified_records(store, run_id)
    if not set(qualified) <= {step.step_id for step in state.steps}:
        raise AuthorityError('Qualification refers to an unknown accepted step.')
    for step in state.steps:
        if steps is not None and step.step_id not in steps:
            continue
        if (step.step_id not in qualified
                and (step.verification is None or step.verification.artifact_authority is None)):
            continue
        stored, authority, identity, anchor = _accepted(store, run_id, step.step_id, state=state, registry=registry)
        if authority.record['schema_version'] != 2:
            continue  # no implicit upgrade of .1 or legacy verification
        record = authority.record
        location = record['publication_path'], record['manifest_sha256']
        accepted = dict(record=record, identity=authority.identity_sha256)
        if location in context.accepted:
            if context.accepted[location] != accepted:
                raise AuthorityError('Conflicting historical scientific authorities.')
            continue
        context.accepted[location] = accepted
        selected.append((stored, authority, identity, anchor))
    for stored, authority, identity, anchor in selected:
        record = authority.record
        if set(record['resources']) != {'scientific_proof_sha256', 'manifest_identity', 'result_metadata'}:
            raise AuthorityError('Missing scientific authority resource bindings.')
        if steps is not None:
            # Reconstruct the recorded native proof from its accepted manifest and file
            # identities. Consumers check selected members, full audits still describe all.
            from agent.tools.analysis.native_publication import NativePublication
            from agent.tools.analysis import sequence_prediction
            from agent.tools.scientific_authority import hooks_for_tool
            from agent.schemas.orchestration import _serialize
            hooks = hooks_for_tool(stored.tool_name, registry)
            owner = getattr(hooks.describe, '__self__', None) if hooks else None
            if hooks and hooks.describe is sequence_prediction.describe:
                owner = sequence_prediction
            if owner is sequence_prediction or isinstance(owner, NativePublication):
                path, sha = record['publication_path'], record['manifest_sha256']
                value = _serialize(record['resources']['manifest_identity'])
                description = owner.description(path, sha, value, _serialize(record['files']), context)
                key = digest(description['proof_identity'])
                if (key != record['resources']['scientific_proof_sha256']
                        or owner.result(value, path, sha) != _serialize(stored.result)
                        or value['arguments'] != owner.arguments(stored.resolved_arguments)):
                    raise AuthorityError('Accepted native publication differs from its producer.')
                kind = description['kind']
                context.proofs[key] = ScientificProof(key, kind, freeze_json_mapping(description, 'proof'),
                                                      record['resources']['result_metadata'])
                context.locations[kind, path] = (key, sha)
                continue
        described = _publication_record(context, stored.tool_name, stored.resolved_arguments,
            stored.result, identity, record['resources']['result_metadata'])
        if described != authority:
            raise AuthorityError('Persisted authority compatibility, lineage or resource mismatch.')
        if source_policy == 'current_source_freshness.v1':
            expected = authority.to_dict()['historical_sources']
            if context.files(f['path'] for f in expected) != expected:
                raise AuthorityError('Current source bytes differ from historical verified identity.')
        kind = tool_kind(stored.tool_name)
        description, key = context.describe(kind, Path(record['publication_path']), record['manifest_sha256'])
        context.proofs[key] = ScientificProof(key, kind, freeze_json_mapping(description, 'proof'),
                                            record['resources']['result_metadata'])
        context.locations[kind, record['publication_path']] = (key, record['manifest_sha256'])
        # Every accepted producer verifier includes canonical v2 integrity. This
        # implication is one-way: a generic proof never grants producer scope.
        from agent.tools.data.fragments_authority_contract import CONTRACTS
        if kind in CONTRACTS:
            generic, generic_key = context.describe('generic_fragments', Path(record['publication_path']), record['manifest_sha256'])
            context.proofs[generic_key] = ScientificProof(generic_key, 'generic_fragments',
                freeze_json_mapping(generic, 'proof'), record['resources']['result_metadata'])
            context.locations['generic_fragments', record['publication_path']] = (generic_key, record['manifest_sha256'])
    anchors = {step.step_id: anchor for step, _, _, anchor in selected}
    previous_anchors = context.validate_anchors
    def validate_anchors():
        previous_anchors()
        # One fresh, fully validated Run snapshot binds every accepted step in
        # this check. Do not decode its entire trace again for each step.
        if anchors:
            observed = store.load(run_id)
            if any(_accepted(store, run_id, step_id, state=observed, registry=registry)[3] != anchor
                   for step_id, anchor in anchors.items()):
                raise AuthorityError('Accepted execution authority changed during consumption.')
        if source_policy == 'current_source_freshness.v1':
            for _, authority, _, _ in selected:
                expected = authority.to_dict()['historical_sources']
                if context.files(f['path'] for f in expected) != expected:
                    raise AuthorityError('Current source changed during freshness audit.')
    context.validate_anchors = validate_anchors
    validate_anchors()
    return context


def load_scientific_authority(store, run_id, step_id, *, source_policy='historical_verified_sources.v1'):
    stored, authority, _, original = _accepted(store, run_id, step_id)
    if authority.record['schema_version'] != 2:
        raise AuthorityError('Scientific DAG reuse requires explicitly recorded v2 authority.')
    def validate(path, sha, producer_kind):
        if str(path) != authority.record['publication_path'] or sha != authority.record['manifest_sha256']:
            raise AuthorityError('Consumer requested a different artifact identity.')
        if producer_kind is not None and authority.record['producer_qualification'].get('kind') != producer_kind:
            raise AuthorityError('Producer qualification cannot substitute for another producer.')
        _load_context(store, run_id, source_policy)
        if _accepted(store, run_id, step_id)[3] != original:
            raise AuthorityError('Accepted verification anchor changed.')
        return AuthorityValidation(authority.identity_sha256, VerificationScope.HISTORICAL_INTEGRITY)
    from agent.schemas.verification_authority import VerificationScope
    handle = StoredFragmentAuthority._from_accepted_store(validate)
    handle.validate(stored.result['manifest_path'], stored.result['manifest_sha256'])
    return handle


from contextlib import contextmanager

@contextmanager
def accepted_authorities(store, run_id, *, source_policy='historical_verified_sources.v1'):
    """Explicit scientific operation, never implicitly applied to presentation."""
    from agent.tools.data.authority_context import authority_operation
    context = _load_context(store, run_id, source_policy)
    from .prior_outputs import prior_output_store
    with prior_output_store(store), authority_operation(context):
        yield context
    context.validate_anchors()


def qualify_legacy_authorities(store, run_id):
    """Explicitly qualify existing raw-processing outputs, without production.

    Requires an operator-owned FileRunStore and a successful schema-3 run with
    current artifact/recovery contracts. Publishes one additive authority sidecar
    only after the whole qualification succeeds; execution history is immutable.
    """
    from types import SimpleNamespace
    from .run_store import FileRunStore
    from .executor import PlanExecutor, _TraceRecorder
    from .error_policy import build_recovery_policy_snapshot
    from .verifier import verify_run, verify_step
    from agent.schemas.run_state import RUN_STATE_SCHEMA_VERSION, RunLifecycleStatus
    from agent.tools._cancellation import cancellation_checkpoint
    from agent.tools.data.authority_context import authority_operation, current
    from agent.tools.data.scientific_authority import TOOLS

    if not isinstance(store, FileRunStore) or current() is not None:
        raise AuthorityError('Qualification requires its own trusted FileRunStore operation.')
    with store.execution_lease(run_id):
        state = store.load(run_id)
        if (state.source_schema_version != RUN_STATE_SCHEMA_VERSION
                or state.lifecycle_status is not RunLifecycleStatus.SUCCEEDED
                or state.plan is None or state.recovery_policy_snapshot is None):
            raise AuthorityError('Qualification requires complete successful execution provenance.')
        plan = state.plan
        if (not any(s.tool_name in TOOLS for s in plan.steps)
                or any(s.tool_name not in TOOLS for s in plan.steps)):
            raise AuthorityError('Qualification is restricted to the existing raw-processing DAG.')
        registry = build_default_tool_registry()
        expected_policy = build_recovery_policy_snapshot(plan, registry,
            max_attempts_per_step=state.recovery_policy_snapshot.max_attempts_per_step)
        if expected_policy != state.recovery_policy_snapshot or not verify_run(plan, state.steps).passed:
            raise AuthorityError('Incompatible accepted execution or recovery provenance.')
        existing = _qualified_records(store, run_id)
        candidates = dict(existing)
        context = _load_context(store, run_id, 'historical_verified_sources.v1')
        stored_by_id = {s.step_id: s for s in state.steps}
        executor = PlanExecutor(registry)
        verified_results = {}
        with authority_operation(context):
            for step in plan.stable_topological_steps():
                cancellation_checkpoint()
                stored = stored_by_id[step.step_id]
                if (stored.verification is None or not stored.verification.passed
                        or stored.verification.target_id != step.step_id
                        or stored.verification.target_type != 'step'):
                    raise AuthorityError('Missing accepted step verification.')
                arguments = executor._resolve_arguments(step, verified_results, _TraceRecorder())
                if digest(arguments) != digest(stored.resolved_arguments):
                    raise AuthorityError('Stored arguments differ from the accepted plan bindings.')
                identity = execution_identity(run_id, plan, step, registry.get(step.tool_name))
                owned = step.tool_name in TOOLS
                previous = stored.verification.artifact_authority
                recorded = candidates.get(step.step_id, previous)
                missing = owned and (recorded is None or recorded['schema_version'] != 2)
                if missing:
                    if previous is not None:
                        # Existing v1 evidence must also remain valid; it is not
                        # rewritten or accepted under a weaker source policy.
                        load_fragment_authority(store, run_id, step.step_id)
                    context.register_execution(TOOLS[step.tool_name], arguments['output_dir'], identity)
                verification = verify_step(step, arguments, stored.result, registry,
                    dependency_results={d: verified_results[d] for d in step.depends_on},
                    authority_execution_identity=identity if missing else None)
                if not verification.passed:
                    raise AuthorityError('Strict qualification verification failed: ' +
                        (verification.error.code if verification.error else 'unknown'))
                if missing:
                    authority = VerifiedArtifactAuthority(verification.artifact_authority)
                    candidates[step.step_id] = authority.to_dict()
                    record = authority.record
                    context.accepted[record['publication_path'], record['manifest_sha256']] = {
                        'record': record, 'identity': authority.identity_sha256}
                verified_results[step.step_id] = stored.result
            context.validate_anchors()
        # Apply the normal accepted loader to the complete, independently issued
        # candidate set before making any of it reusable outside this operation.
        view = SimpleNamespace(load=store.load, _load_qualified_authorities=lambda _: candidates)
        checked = _load_context(view, run_id, 'historical_verified_sources.v1')
        checked.validate_anchors()
        if store.load(run_id) != state or _qualified_records(store, run_id) != existing:
            raise AuthorityError('Accepted qualification anchor changed.')
        result = {s.step_id: _accepted(view, run_id, s.step_id)[1]
                  for s in state.steps if s.tool_name in TOOLS}
        cancellation_checkpoint()
        if candidates:
            store._publish_qualified_authorities(run_id, candidates, expected_state=state)
        return result


def bind_annotation_matrix(specification, path, sha, context):
    """Import one explicit accepted matrix dependency from an operator-owned store.

    The store is runtime configuration, never supplied by a planner. No source
    qualification, directory discovery, or scientific reconstruction occurs here.
    """
    import os
    from pathlib import Path
    from .run_store import FileRunStore
    root = os.environ.get('AGENT_ANNOTATION_SOURCE_STORE')
    if not root or not Path(root).is_absolute() or Path(root) != Path(root).resolve():
        raise AuthorityError('AGENT_ANNOTATION_SOURCE_STORE must identify the trusted source RunStore.')
    store = FileRunStore(root)
    run_id, step_id = specification['source_run_id'], specification['source_step_id']
    from .run_store import RunNotFoundError
    try:
        stored, authority, _, anchor = _accepted(store, run_id, step_id)
    except RunNotFoundError as exc:
        raise AuthorityError('Explicit annotation source run is not available in the trusted store.') from exc
    if (stored.tool_name != 'build_scATAC_cell_by_ccre' or authority.record['schema_version'] != 2
            or authority.record['publication_path'] != str(path)
            or authority.record['manifest_sha256'] != sha):
        raise AuthorityError('Annotation requires the exact accepted canonical matrix owner publication.')
    key = (str(root), run_id, step_id, anchor)
    if key not in context.source_contexts:
        imported = _load_context(store, run_id, 'historical_verified_sources.v1')
        for name in ('accepted', 'proofs', 'locations', '_hashes'):
            target, source = getattr(context, name), getattr(imported, name)
            if any(k in target and target[k] != v for k, v in source.items()):
                raise AuthorityError('Conflicting accepted source authority.')
            target.update(source)
        previous = context.validate_anchors
        def validate():
            previous()
            imported.validate_anchors()
        context.validate_anchors = validate
        context.source_contexts[key] = imported
    context.validate_anchors()
    description, proof = context.describe('matrix', Path(path), sha)
    if proof not in context.proofs:
        raise AuthorityError('Missing accepted matrix scientific proof.')
    return authority.identity_sha256, description['manifest']


def resume_annotation_authorities(function):
    """Restore accepted proofs for existing opt-in and registered owner policies.

    Historical raw-processing recovery policies retain their strict behavior.
    Absent owner authority is never qualified by resume. Terminal Application
    consumption continues through accepted_authorities.
    """
    from functools import wraps
    @wraps(function)
    def resume(runtime, run_id):
        from contextlib import ExitStack
        from .run_store import RunStoreError
        from agent.schemas.run_state import RunLifecycleStatus
        store = runtime._required_run_store()
        state = store.load(run_id)
        from .prior_outputs import references
        if references(state.plan):
            with accepted_authorities(store, run_id):
                return function(runtime, run_id)
        from agent.tools.scientific_authority import hooks_for_tool
        if state.lifecycle_status in {RunLifecycleStatus.PLANNED, RunLifecycleStatus.SUCCEEDED,
                RunLifecycleStatus.FAILED, RunLifecycleStatus.INTERRUPTED, RunLifecycleStatus.CANCELLED}:
            return function(runtime, run_id)
        if any(s.tool_name in ('annotate_scATAC_cell_types','adopt_scATAC_cell_by_features','build_scATAC_cell_by_features')
               for s in state.steps):
            with accepted_authorities(store, run_id):
                return function(runtime, run_id)
        if not any(hooks_for_tool(s.tool_name, runtime._registry) is not None for s in state.steps):
            return function(runtime, run_id)
        # Restore failures belong to completed-step revalidation. Catch only
        # entry failures; execution and final authority checks retain their own
        # error boundaries, and no failed restoration permits fresh science.
        with ExitStack() as restored:
            try:
                restored.enter_context(accepted_authorities(store, run_id))
            except RunStoreError:
                raise
            except (ValueError, OSError, RuntimeError) as exc:
                return runtime._fail_authority_restoration(state, exc)
            return function(runtime, run_id)
    return resume
