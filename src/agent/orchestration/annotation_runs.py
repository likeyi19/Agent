"""Internal annotation child invocation at the durable tool boundary.

No production coordinator is registered here. Runtime owns all Runs; the only
durable orchestration state is the parent's append-only execution trace.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from functools import wraps

from agent.schemas import AgentPlan, AgentRequest, PlanStep, RunLifecycleStatus, StepStatus, TraceEventType, fingerprint_plan
from agent.schemas.orchestration import _serialize
from agent.schemas.prior_output import PriorOutputRef
from agent.schemas.run_state import _decode_plan, _decode_request
from agent.schemas.verification_authority import AuthorityError, digest
from agent.tools._cancellation import cancellation_checkpoint
from agent.tools.data.authority_context import VerificationContext, authority_operation, current

from .durable_tool_recovery import execution_identity
from .prior_outputs import accepted_step_digest, bind_output, validate_binding
from .run_store import RunNotFoundError, RunStoreError

_RUNTIME = ContextVar('annotation_runtime', default=None)
_INVOCATION = ContextVar('annotation_invocation', default=None)
_CHILD = ContextVar('annotation_child', default=None)
_SCHEMA = 'annotation-child.v1'
_TERMINAL = frozenset({RunLifecycleStatus.FAILED, RunLifecycleStatus.INTERRUPTED,
                      RunLifecycleStatus.CANCELLED})


class AnnotationCheckpointError(RunStoreError):
    """A progress write failed; do not classify it as a scientific failure."""


class AnnotationChildError(RuntimeError):
    """Carry the child's already classified public error to its parent."""
    def __init__(self, error):
        self.error = error
        super().__init__(error.message)


@dataclass(frozen=True)
class AnnotationContinuation:
    run_id: str
    step_id: str
    state_sha256: str


def continuation_anchor(store, run_id, step_id):
    """Read-only backend selection. This neither resumes nor creates a Run."""
    state = store.load(run_id)
    if state.lifecycle_status not in _TERMINAL or state.plan is None:
        raise ValueError('Explicit continuation requires a terminal unfinished parent.')
    if not any(s.step_id == step_id for s in state.plan.steps):
        raise ValueError('Unknown continuation step.')
    return AnnotationContinuation(run_id, step_id, digest(state.to_dict()))


def _events(state, step_id, event):
    return [e.details for e in state.trace if e.event_type is TraceEventType.ANNOTATION_PROGRESS
            and e.step_id == step_id and e.details.get('schema') == _SCHEMA
            and e.details.get('event') == event]


def _reservation_history(store, state, step_id):
    """Read exact reservations and continuation ancestors from the existing trace."""
    reservations, older, ancestors, visited = {}, {}, [], set()
    while True:
        if state.run_id in visited:
            raise AuthorityError('Cyclic annotation continuation.')
        visited.add(state.run_id)
        for row in _events(state, step_id, 'reserved'):
            key = (row['branch_id'], row['operation_id'])
            if key in older:
                newer = older[key]
                if newer == row:
                    continue
                original = row['request']['request_id'] + ':run'
                if (newer.get('replaces_run_id') != original
                        or newer['operation_sha256'] != row['operation_sha256']):
                    raise AuthorityError('Conflicting annotation child reservation.')
            else:
                reservations[key] = row
            older[key] = row
        parents = _events(state, step_id, 'continued')
        if not parents:
            return reservations, ancestors
        if len(parents) != 1:
            raise AuthorityError('Ambiguous annotation continuation.')
        parent = parents[0]
        state = store.load(parent['previous_run_id'])
        step_id = parent['previous_step_id']
        if continuation_anchor(store, state.run_id, step_id).state_sha256 != parent['state_sha256']:
            raise AuthorityError('Annotation continuation history changed.')
        ancestors.append(state)


def _reserved_plan(reservation):
    request = _decode_request(_serialize(reservation['request']))
    plan = _decode_plan(_serialize(reservation['plan']))
    if fingerprint_plan(plan) != reservation['plan_fingerprint']:
        raise AuthorityError('Reserved child plan fingerprint changed.')
    return request, plan


def _verified_child_anchor(runtime, state, plan):
    from .verifier import verify_step
    from .verification_authority import accepted_authorities
    if state.lifecycle_status is not RunLifecycleStatus.SUCCEEDED:
        raise AuthorityError('Annotation child is not terminal successful.')
    stored = state.steps[0]
    if stored.status is not StepStatus.SUCCEEDED or stored.verification is None or not stored.verification.passed:
        raise AuthorityError('Child has no accepted step.')
    spec = runtime.registry.get(stored.tool_name)
    with accepted_authorities(runtime._required_run_store(), state.run_id):
        checked = verify_step(plan.steps[0], stored.resolved_arguments, stored.result, runtime.registry,
            authority_execution_identity=execution_identity(state.run_id, plan, plan.steps[0], spec))
    if not checked.passed:
        raise AuthorityError('Child accepted output failed integrity verification.')
    return accepted_step_digest(stored)


def verify_recovered_completion(runtime, state, step):
    """Read-only parent recovery gate; never resume or execute a reserved child."""
    store = runtime._required_run_store()
    reservations, _ = _reservation_history(store, state, step.step_id)
    outcomes = {(row['branch_id'], row['operation_id']): row
                for row in _events(state, step.step_id, 'outcome')}
    if set(outcomes) != set(reservations):
        raise AuthorityError('Annotation recovery has unfinished reserved children.')
    for key, reservation in reservations.items():
        request, plan = _reserved_plan(reservation)
        outcome = outcomes[key]
        run_id = request.request_id + ':run'
        if outcome['child_run_id'] != run_id or outcome['status'] != RunLifecycleStatus.SUCCEEDED.value:
            raise AuthorityError('Annotation recovery lacks an exact successful child outcome.')
        try:
            child = store.load(run_id)
        except RunNotFoundError as exc:
            raise AuthorityError('Annotation recovery is missing its accepted child.') from exc
        if child.request != request or child.plan != plan:
            raise AuthorityError('Reserved child does not match its persisted execution.')
        runtime._validate_resume_policy(child)
        if _verified_child_anchor(runtime, child, plan) != outcome['accepted_step_sha256']:
            raise AuthorityError('Annotation child accepted outcome anchor changed.')


def checked_continuation(runtime, anchor, plan):
    """Pin old progress; exact inputs/parameters only, with a fresh destination."""
    store = runtime._required_run_store()
    if continuation_anchor(store, anchor.run_id, anchor.step_id) != anchor:
        raise AuthorityError('Annotation continuation anchor changed.')
    old = store.load(anchor.run_id)
    old_step = next(s for s in old.plan.steps if s.step_id == anchor.step_id)
    if len(plan.steps) != 1:
        raise ValueError('Annotation continuation requires one coordinator step.')
    step = plan.steps[0]
    spec = runtime.registry.get(step.tool_name)
    if not spec.annotation_children or old_step.tool_name != step.tool_name:
        raise ValueError('Continuation must select the same opted-in annotation owner.')
    runtime._validate_resume_policy(old)
    # Continuation is not branch editing. Existing exact input/parameter owners
    # must bind an edit in a later phase; do not silently change old decisions.
    saved = next((s for s in old.steps if s.step_id == anchor.step_id), None)
    expected = dict(saved.resolved_arguments if saved and saved.resolved_arguments else old_step.arguments)
    from .executor import _TraceRecorder
    actual = runtime.executor._resolve_arguments(step, {}, _TraceRecorder())
    previous_output = expected.pop('output_dir', None)
    output = actual.pop('output_dir', None)
    if expected != actual or output is None or output == previous_output:
        raise AuthorityError('Continuation requires exact captured arguments and a fresh output directory.')
    return dict(schema=_SCHEMA, event='continued', previous_run_id=anchor.run_id,
                previous_step_id=anchor.step_id, state_sha256=anchor.state_sha256)


@contextmanager
def runtime_scope(runtime):
    token = _RUNTIME.set(runtime)
    try:
        yield
    finally:
        _RUNTIME.reset(token)


def child_cancellation_parent():
    child = _CHILD.get()
    return None if child is None else child[0]


def child_source_context():
    child = _CHILD.get()
    return None if child is None else child[1]


def annotation_invocation():
    """Available only while the reviewed coordinator's durable hook executes."""
    invocation = _INVOCATION.get()
    if invocation is None or not invocation._active:
        raise RuntimeError('No active annotation invocation.')
    return invocation


@contextmanager
def tool_scope(plan, step, arguments, run_id, emit, *, required=False):
    runtime = _RUNTIME.get()
    if required and runtime is None:
        raise RuntimeError('Annotation invocation requires its owning Runtime.')
    spec = None if runtime is None else runtime.registry.get(step.tool_name)
    invocation = None
    if spec is not None and spec.annotation_children:
        from agent.tools._native_process import _CONTROLLED
        if run_id is None or _CHILD.get() is not None or _CONTROLLED.get():
            raise RuntimeError('Annotation coordination requires a top-level durable service invocation.')
        invocation = _AnnotationInvocation(runtime, plan, step, arguments, run_id, emit)
    token = _INVOCATION.set(invocation)
    try:
        yield
        if invocation is not None:
            invocation._require_complete()
    finally:
        if invocation is not None:
            invocation._active = False
        _INVOCATION.reset(token)


def _serialized(function):
    @wraps(function)
    def call(self, *args, **kwargs):
        with self._lock:
            return function(self, *args, **kwargs)
    return call


class _AnnotationInvocation:
    def __init__(self, runtime, plan, step, arguments, run_id, emit):
        self._runtime, self._step, self._plan = runtime, step, plan
        self._arguments, self._run_id, self._emit = arguments, run_id, emit
        self._store = runtime._required_run_store()
        self._spec = runtime.registry.get(step.tool_name)
        self._identity = execution_identity(run_id, plan, step, self._spec)
        self._active = True
        self._lock = RLock()
        self._running = set()
        self._completed = {}
        self._reservations, ancestors = _reservation_history(self._store, self._store.load(run_id), step.step_id)
        self._explicit_continuation = bool(ancestors)
        for state in ancestors:
            # A failed parent DAG can contain accepted prerequisite steps. Its
            # exact continuation anchor, not copied path literals, carries those
            # proofs into the new coordinator. Never copy the execution field.
            from .verification_authority import _load_context
            from .prior_outputs import merge_context
            merge_context(current(), _load_context(self._store, state.run_id, 'historical_verified_sources.v1'))

    def progress(self, **details):
        self.check_cancelled()
        self._checkpoint('branch', **details)

    def _editable_reservation(self, key, operation):
        """Reuse only exact accepted native work from the explicitly selected old result."""
        if 'previous_annotation_path' not in self._step.arguments:
            return None
        binding = self.input_binding('previous_annotation_path')
        previous = self._store.load(binding.run_id)
        if previous.lifecycle_status is not RunLifecycleStatus.SUCCEEDED:
            raise AuthorityError('Editing requires a completed accepted annotation')
        reservations, _ = _reservation_history(self._store, previous, binding.step_id)
        reservation = reservations.get(key)
        if reservation is None or reservation['operation_sha256'] != digest(operation):
            return None
        request, plan = _reserved_plan(reservation)
        child = self._store.load(request.request_id + ':run')
        if child.request != request or child.plan != plan:
            raise AuthorityError('Selected old child changed')
        _verified_child_anchor(self._runtime, child, plan)
        return reservation

    @_serialized
    def _checkpoint(self, event, **details):
        try:
            self._emit(dict(schema=_SCHEMA, event=event, **details))
        except Exception as exc:
            from .run_store import CancellationRequestedError
            if isinstance(exc, CancellationRequestedError):
                raise
            raise AnnotationCheckpointError('Annotation progress was not durably saved.') from exc

    def check_cancelled(self):
        if not self._active or _INVOCATION.get() is not self:
            raise RuntimeError('Annotation invocation is outside its execution scope.')
        cancellation_checkpoint()

    def map_branches(self, function, items):
        """One breadth-first wave, ordered aggregation and separate branch proofs.

        Runtime/RunStore still own each child. All submitted siblings settle even
        on failure, preserving their accepted evidence before parent failure.
        """
        from concurrent.futures import ThreadPoolExecutor
        from contextvars import copy_context
        from agent.tools._native_process import resource_capacity
        from agent.tools._cancellation import cancellation_scope, _check
        from agent.tools.data.authority_context import snapshot_worker_context, restore_worker_context
        from .prior_outputs import merge_context
        items = list(items)
        if not items:
            return []
        workers = min(len(items), resource_capacity())
        if workers <= 1:
            return [function(item) for item in items]
        parent_context = current()
        # Clone once before submission; threads never mutate the parent's proofs.
        snapshot = snapshot_worker_context(parent_context)
        parent_anchors = None if parent_context is None else parent_context.validate_anchors
        cancelled = _check.get()
        def check():
            with self._lock:
                return False if cancelled is None else cancelled()
        def work(item):
            context = restore_worker_context(snapshot)
            if parent_anchors is not None:
                context.validate_anchors = parent_anchors
                context.defer_hash_cancellation = parent_context.defer_hash_cancellation
            with authority_operation(context), cancellation_scope(check):
                result = function(item)
                return result, context
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='annotation-branch') as pool:
            futures = [pool.submit(copy_context().run, work, item) for item in items]
            results, contexts, errors = [], [], []
            for future in futures:
                try:
                    result, context = future.result()
                    results.append(result); contexts.append(context)
                except BaseException as exc:
                    errors.append(exc)
            # Wait for every sibling before restoring parent execution/publication.
        for context in contexts:
            if parent_context is not None:
                merge_context(parent_context, context)
        if errors:
            raise errors[0]
        return results

    def _require_complete(self):
        if set(self._completed) != set(self._reservations):
            raise RuntimeError('Annotation has unfinished reserved children.')

    @_serialized
    def output(self, branch_id, operation_id, port_name):
        """An existing PriorOutputBinding, scoped to an observed verified child."""
        self.check_cancelled()
        run_id, _ = self._completed[branch_id, operation_id]
        return bind_output(self._store, self._runtime.registry, run_id, 'operation', port_name)

    def evidence_context(self):
        """Existing accepted-evidence readers use the owning store and Registry."""
        self.check_cancelled()
        return dict(store=self._store, registry=self._runtime.registry)

    @_serialized
    def input_binding(self, name):
        """Return an exact captured historical input, never infer one from a path."""
        self.check_cancelled()
        reference = self._step.arguments.get(name)
        from agent.schemas import StepOutputRef
        if isinstance(reference, StepOutputRef):
            if reference.step_id not in self._step.depends_on:
                raise AuthorityError('Annotation prerequisite dependency is not declared')
            producer = next(s for s in self._plan.steps if s.step_id == reference.step_id)
            semantic = self._runtime.registry.get(producer.tool_name).semantic_planning
            ports = [p for p in semantic.producer_ports if any(m.field_name == reference.output_key for m in p.members)]
            if len(ports) != 1:
                raise AuthorityError('Annotation prerequisite must select an exact published port')
            binding = bind_output(self._store, self._runtime.registry, self._run_id, reference.step_id, ports[0].name)
            reference = PriorOutputRef(binding, reference.output_key)
        if not isinstance(reference, PriorOutputRef):
            raise AuthorityError('Annotation input requires an accepted scientific output: ' + name)
        validate_binding(reference.binding, **self.evidence_context(), integrity=True)
        return reference.binding

    @_serialized
    def _prepare_child(self, *, branch_id, operation_id, tool_name, arguments=None, parent_inputs=None):
        """One finite registered operation; parameters are passed exactly.

        Non-parameter inputs must explicitly name a captured parent argument or
        use an existing PriorOutputRef from that parent or a completed child.
        The caller cannot allocate Run IDs or output paths.
        """
        self.check_cancelled()
        if not all(isinstance(v, str) and v.strip() for v in (branch_id, operation_id)):
            raise ValueError('Child branch and operation identities must be nonempty.')
        if tool_name not in self._spec.annotation_children:
            raise AuthorityError('Child operation is outside the reviewed annotation contract.')
        spec = self._runtime.registry.get(tool_name)
        if spec.annotation_children:
            raise AuthorityError('Annotation-in-annotation recursion is forbidden.')
        args = dict(arguments or {})
        sources = dict(parent_inputs or {})
        if 'output_dir' in args or 'output_dir' in sources or set(args) & set(sources):
            raise ValueError('Child destination is managed; input bindings cannot overlap.')
        from agent.schemas import StepOutputRef
        dependencies = []
        for name, value in args.items():
            if isinstance(value, PriorOutputRef):
                binding = value.binding
                # Captured paths can come through descriptive inspection without
                # granting accepted authority. Resolve only the producer whose
                # scientific binding is actually being used by this child.
                allowed = {self.input_binding(parent_name) for parent_name, ref in self._step.arguments.items()
                    if isinstance(ref, PriorOutputRef) or (isinstance(ref, StepOutputRef)
                        and ref.step_id == binding.step_id and binding.run_id == self._run_id)}
                child = next((key for key, (rid, anchor) in self._completed.items()
                              if rid == binding.run_id and anchor == binding.accepted_step_sha256), None)
                if binding not in allowed and child is None:
                    raise AuthorityError('Child input is not captured by this parent or a verified child.')
                validate_binding(binding, store=self._store, registry=self._runtime.registry, integrity=True)
                if binding.to_dict() not in dependencies:
                    dependencies.append(binding.to_dict())
            else:
                contract = spec.required_arguments.get(name, spec.optional_arguments.get(name))
                if contract is None or contract.planning is None or not contract.planning.scientific_parameter:
                    raise AuthorityError('Child source arguments require exact captured input bindings.')
        for name, source in sources.items():
            if source == 'output_dir' or source not in self._arguments:
                raise AuthorityError('Unknown captured parent input.')
            args[name] = self._arguments[source]
        # Preserve each declared parent input as an atomic identity. In
        # particular, a coordinator must not forward a path while discarding
        # its captured checksum/resource members. Scientific eligibility still
        # belongs to the registered native owner and inherited input guard.
        semantic = self._spec.semantic_planning
        for port in (() if semantic is None else semantic.consumer_ports):
            members = {m.field_name for m in port.members if m.field_name in self._arguments}
            if members.intersection(sources.values()) and not members <= set(sources.values()):
                raise AuthorityError('Captured parent input ports must be passed atomically.')
        operation = dict(tool_name=tool_name, arguments=_serialize(args), parent_inputs=sources)
        key = (branch_id, operation_id)
        if key in self._running:
            raise RuntimeError('The exact annotation operation is already active.')
        reservation = self._reservations.get(key)
        replaces_run_id = None
        if reservation is not None and reservation['operation_sha256'] != digest(operation):
            raise AuthorityError('Reserved child operation or exact inputs changed.')
        if reservation is not None and self._explicit_continuation and args.get('local_peaks'):
            previous_run_id = reservation['request']['request_id'] + ':run'
            try:
                previous = self._store.load(previous_run_id)
            except RunNotFoundError:
                previous = None
            if previous is not None and previous.lifecycle_status in _TERMINAL:
                replaces_run_id = previous_run_id
                reservation = None
        if reservation is None:
            reservation = None if replaces_run_id else self._editable_reservation(key, operation)
            if reservation is not None:
                self._checkpoint('reserved', **{k:v for k,v in reservation.items() if k not in ('schema','event')})
                self._reservations[key] = reservation
                self._checkpoint('reused', branch_id=branch_id, operation_id=operation_id,
                    child_run_id=reservation['request']['request_id']+':run')
        if reservation is None:
            token = digest(dict(parent_execution=self._identity, branch_id=branch_id,
                                operation_id=operation_id, operation=operation))
            output = Path(self._arguments['output_dir'])
            if not output.is_absolute() or output.resolve() != output:
                raise AuthorityError('Annotation requires an exact managed output destination.')
            # Sibling of the final publication, never owned by its staging cleanup.
            destination = output.parent / (output.name + '.children') / token
            if destination.resolve() != destination:
                raise AuthorityError('Child output destination must not traverse symlinks.')
            request = AgentRequest('annotation-child-' + token, None,
                dict(parent_run_id=self._run_id, parent_step_id=self._step.step_id,
                     parent_execution_identity=self._identity, branch_id=branch_id, operation_id=operation_id))
            plan = AgentPlan(request.request_id + ':plan', request.request_id, 'Annotation child operation',
                (PlanStep('operation', tool_name, dict(args, output_dir=str(destination))),))
            reservation = dict(schema=_SCHEMA, event='reserved', branch_id=branch_id, operation_id=operation_id,
                parent_run_id=self._run_id, parent_step_id=self._step.step_id, parent_execution_identity=self._identity,
                operation_sha256=digest(operation), parent_inputs=sources, request=request.to_dict(), plan=plan.to_dict(),
                plan_fingerprint=fingerprint_plan(plan), output_dir=str(destination), dependencies=dependencies)
            if replaces_run_id is not None:
                reservation['replaces_run_id'] = replaces_run_id
            self._checkpoint('reserved', **{k: v for k, v in reservation.items() if k not in ('schema', 'event')})
            self._reservations[key] = reservation
        request, plan = _reserved_plan(reservation)
        run_id = request.request_id + ':run'
        self._running.add(key)
        return key, request, plan

    def invoke(self, **kwargs):
        key, request, plan = self._prepare_child(**kwargs)
        try:
            return self._execute_child(key, request, plan)
        finally:
            with self._lock:
                self._running.remove(key)

    def _execute_child(self, key, request, plan):
        branch_id, operation_id = key
        run_id = request.request_id + ':run'
        child_token = _CHILD.set((self._run_id, current(), self))
        try:
            # Neither child execution nor recovery may borrow the parent's mutable
            # execution field. The normal authority decorators restore child proofs.
            with authority_operation(VerificationContext()):
                try:
                    saved = self._store.load(run_id)
                except RunNotFoundError:
                    result = self._runtime.run_prepared(request, plan)
                else:
                    if saved.request != request or (saved.plan is not None and saved.plan != plan):
                        raise AuthorityError('Reserved child does not match its persisted execution.')
                    if saved.plan is None:
                        result = self._runtime._complete_annotation_child_creation(request, plan)
                    else:
                        self._runtime._validate_resume_policy(saved)
                        result = self._runtime.resume(run_id)
                saved = self._store.load(run_id)
                anchor = None
                if saved.lifecycle_status is RunLifecycleStatus.SUCCEEDED:
                    anchor = _verified_child_anchor(self._runtime, saved, plan)
        finally:
            _CHILD.reset(child_token)
        self._checkpoint('outcome', branch_id=branch_id, operation_id=operation_id, child_run_id=run_id,
                         status=saved.lifecycle_status.value, accepted_step_sha256=anchor)
        if anchor is None:
            self.check_cancelled()
            if saved.steps and saved.steps[0].error is not None:
                raise AnnotationChildError(saved.steps[0].error)
            raise RuntimeError('Annotation child did not succeed: ' + saved.lifecycle_status.value)
        with self._lock:
            self._completed[key] = (run_id, anchor)
        return result


def progress_view(store, state, step_id):
    """Transient Web view of existing child trace and RunStore state; no counter store."""
    events = [e.details for e in state.trace if e.event_type is TraceEventType.ANNOTATION_PROGRESS and e.step_id == step_id]
    if not events:
        return None
    context = {}
    children = {}
    worker_finished = set()
    outcomes = {row['child_run_id']: row for row in events if row.get('event') == 'outcome'}
    for row in events:
        if row.get('event') == 'branch':
            context.update({k:v for k,v in row.items() if k not in ('schema','event')})
        if row.get('event') == 'reserved':
            rid = row['request']['request_id'] + ':run'
            if rid in outcomes:
                status = outcomes[rid]['status']
            else:
                try:
                    child = store.load(rid)
                    status = child.lifecycle_status.value
                except RunNotFoundError:
                    status = 'PENDING'
            function = row['plan']['steps'][0]['arguments'].get('function_name')
            if status == 'RUNNING':
                from agent.tools.analysis.native_matrix import operation_progress_path
                from agent.tools._file_identity import read_json
                try:
                    progress = read_json(operation_progress_path(row['output_dir']))
                    function = progress['function_name']
                    if progress.get('status') == 'completed':
                        worker_finished.add(rid)
                except (OSError, ValueError, KeyError):
                    pass  # The worker may still be loading its exact input.
            children[rid] = dict(branch_id=row['branch_id'],operation_id=row['operation_id'],
                function_name=function, status=status)
    # Exact continuation may reuse ancestor reservations. Its own durable
    # outcomes still identify every completed child, without reopening them.
    for rid, row in outcomes.items():
        if rid not in children:
            children[rid] = dict(branch_id=row['branch_id'], operation_id=row['operation_id'],
                                 function_name=None, status=row['status'])
    rows = list(children.values())
    current_function = next((row['function_name'] for rid, row in children.items()
        if row['status'] == 'RUNNING' and rid not in worker_finished and row['function_name']), None)
    completed_function = next((children[rid]['function_name'] for rid in reversed(outcomes)
        if outcomes[rid]['status'] == 'SUCCEEDED' and children[rid]['function_name']), None)
    parent = next((s for s in state.steps if s.step_id==step_id),None)
    completed = parent is not None and parent.status is StepStatus.SUCCEEDED
    continued = next((row for row in events if row.get('event') == 'continued'), None)
    if parent is not None and parent.status.value in ('FAILED','CANCELLED','INTERRUPTED'):
        context['outcome'] = parent.status.value.lower()
    return dict(context, completed_children=sum(r['status']=='SUCCEEDED' for r in rows),
        known_children=len(rows), running=[r for r in rows if r['status']=='RUNNING'],
        current_function_name=current_function, last_completed_function_name=completed_function,
        children=rows[-50:], children_omitted=max(0,len(rows)-50), future_total_known=completed,
        **({'continued_from_run_id': continued['previous_run_id']} if continued else {}))


def allows_prerequisite(store, run_id, step_id, loading=()):
    """Only annotation-owned accepted prerequisites may cross an unfinished parent boundary.

    Ordinary historical selections still require a successful Run. The exact parent
    plan or persisted child reservation supplies scope; filenames never do.
    """
    from agent.schemas import StepOutputRef
    def declared(parent, coordinator_id):
        if parent.run_id != run_id or parent.plan is None:
            return False
        coordinator = next((s for s in parent.plan.steps if s.step_id==coordinator_id),None)
        if coordinator is None or step_id not in coordinator.depends_on:
            return False
        return any(isinstance(r,StepOutputRef) and r.step_id==step_id for r in coordinator.arguments.values())
    invocation=_INVOCATION.get()
    child=_CHILD.get()
    if invocation is None and child is not None:
        invocation=child[2]
    if invocation is not None and invocation._active and invocation._store is store:
        if declared(store.load(invocation._run_id),invocation._step.step_id):
            return True
    for store_identity, child_id in loading:
        if store_identity != id(store):
            continue
        state=store.load(child_id)
        inputs=state.request.inputs
        if inputs.get('parent_run_id') != run_id or not inputs.get('parent_step_id'):
            continue
        parent=store.load(run_id)
        if not declared(parent,inputs['parent_step_id']):
            continue
        reservations,_=_reservation_history(store,parent,inputs['parent_step_id'])
        for row in reservations.values():
            request,plan=_reserved_plan(row)
            if request==state.request and plan==state.plan:
                return True
    return False
