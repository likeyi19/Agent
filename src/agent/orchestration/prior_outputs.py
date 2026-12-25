"""Exact historical resolution using an operator-owned RunStore; no discovery."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from dataclasses import replace
import hashlib
import json

from agent.schemas.orchestration import argument_items
from agent.schemas.prior_output import PriorOutputBinding, PriorOutputRef
from agent.schemas.verification_authority import AuthorityError
from agent.schemas.run_state import RunLifecycleStatus

_SESSION_RUNS = ContextVar('session_run_ids', default=())
_STORE = ContextVar('prior_output_store', default=None)
_LOADING = ContextVar('prior_output_loading', default=())


def accepted_step_digest(step):
    # Match the existing M15.2 locator encoding, including non-ASCII paths/IDs.
    # The authority's own digest retains its original independent encoding.
    return hashlib.sha256(json.dumps(step.to_dict(), sort_keys=True,
        separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


@contextmanager
def prior_output_store(store):
    token = _STORE.set(store)
    try:
        yield
    finally:
        _STORE.reset(token)


@contextmanager
def session_runs(run_ids):
    token = _SESSION_RUNS.set(tuple(run_ids))
    try:
        yield
    finally:
        _SESSION_RUNS.reset(token)


def training_attempts(tool=None, function=None, *, with_arguments=False):
    """Include interrupted attempts without granting result authority."""
    from .run_store import RunNotFoundError
    from agent.tools.training_progress import identity
    for run_id in reversed(_SESSION_RUNS.get()):
        try:
            run = required_store().load(run_id)
        except RunNotFoundError:
            continue
        for step in reversed(run.steps):
            args = step.resolved_arguments or {}
            if ((tool is None or step.tool_name == tool) and args.get('output_dir') and step.attempt_count
                    and (function is None or args.get('package') == 'epiagent' and args.get('function_name') == function)):
                from agent.tools.training_progress import target
                if target(step.tool_name, args):
                    # Registered trainers have no retryable error codes. Only
                    # the attempt recorded by RunStore grants access.
                    from agent.schemas.orchestration import _serialize
                    attempt = identity(run_id, step.step_id, step.attempt_count, args['output_dir'])
                    yield (attempt, _serialize(args), step.result or {}) if with_arguments else attempt


def prior_stages(tool):
    """Only stages pinned by producing attempts in this Session, newest first."""
    from .run_store import RunNotFoundError
    for run_id in reversed(_SESSION_RUNS.get()):
        try:
            run = required_store().load(run_id)
        except RunNotFoundError:
            continue
        steps = {s.step_id: s for s in run.steps if s.tool_name == tool}
        for event in reversed(run.trace):
            step = steps.get(event.step_id)
            if (not step or not step.resolved_arguments or step.attempt_count != event.attempt
                    or 'output_dir' not in step.resolved_arguments):
                continue
            for stage, pin in event.details.get('stages', {}).items():
                if pin.get('reused') is False:
                    yield dict(stage=stage, run=run_id, step=step.step_id, attempt=event.attempt,
                               root=step.resolved_arguments['output_dir'], sha256=pin['sha256'])


def required_store():
    store = _STORE.get()
    if store is None:
        raise AuthorityError('Historical execution requires a trusted configured RunStore.')
    return store


def runtime_store(function):
    @wraps(function)
    def call(runtime, *args, **kwargs):
        from agent.schemas import RunMode
        request = args[0] if args else kwargs.get('request')
        store = runtime.run_store
        if store is None and function.__name__ == 'run' and getattr(request, 'mode', None) is RunMode.PLAN_ONLY:
            store = _STORE.get()  # Explicit application scope; planning writes no Run.
        with prior_output_store(store):
            return function(runtime, *args, **kwargs)
    return call


def source_load_guard(function):
    @wraps(function)
    def call(store, run_id, *args, **kwargs):
        key = (id(store), run_id)
        stack = _LOADING.get()
        if key in stack:
            raise AuthorityError('Cyclic or excessive historical dependency closure.')
        token = _LOADING.set(stack + (key,))
        try:
            return function(store, run_id, *args, **kwargs)
        finally:
            _LOADING.reset(token)
    return call


def references(plan):
    if plan is None:
        return ()
    return tuple(a for s in plan.steps for _, _, a in argument_items(s.arguments) if isinstance(a, PriorOutputRef))


def source_port(registry, tool_name, name, *, result=None):
    spec = registry.get(tool_name)
    if (member := spec.collection_member(name, result)) is not None:
        return member
    semantic = spec.semantic_planning
    ports = [] if semantic is None else [p for p in semantic.producer_ports if p.name == name]
    if len(ports) != 1:
        raise AuthorityError('Unknown historical semantic output port.')
    return ports[0]


def bind_output(store, registry, run_id, step_id, port_name):
    return _bound_output(store, registry, run_id, step_id, port_name)[0]


def bindings_for_outputs(outputs, store, registry, *, accepted=None):
    """Resolve the exact Session members, sharing their step proof within this query."""
    from .verification_authority import _accepted_step, _step_authority, _qualified_records
    from agent.tools.scientific_authority import qualified_port
    runs, steps = {}, {}
    for output in outputs:
        key = output.run_id, output.step_id
        if key not in steps:
            if accepted is None:
                if output.run_id not in runs:
                    runs[output.run_id] = store.load(output.run_id)
                step, planned, run = _accepted_step(store, *key, state=runs[output.run_id])
            else:
                step, planned, run = accepted[key]
                runs[output.run_id] = run
            qualified = None if step.verification.artifact_authority is not None else _qualified_records(store, output.run_id)
            authority = (_step_authority(store, step, planned, run, registry, qualified)[1]
                         if qualified is None or step.step_id in qualified else None)
            steps[key] = step, authority, accepted_step_digest(step)
        step, authority, anchor = steps[key]
        if anchor != output.accepted_step_sha256 or output.output_key not in step.result:
            raise AuthorityError('Session result anchor changed.')
        spec = registry.get(step.tool_name)
        ports = _publication_ports(spec, step.result, output.output_key)
        if getattr(output, 'object_id', None):
            ports = [p for p in ports if p.name == output.source_port]
        views = {}
        for port in ports:
            candidates = (port, source_port(registry, step.tool_name, port.companion)) if port.companion and not getattr(output, "object_id", None) else (port,)
            for view in candidates:
                if (not _available(runs[output.run_id])
                        or any(step.result.get(m.field_name) is None for m in view.members)
                        or not spec.scalar_calculation and not view.accepted_file_sha256_field and (authority is None
                            or authority.record['schema_version'] != 2
                            or not qualified_port(step.tool_name, view.name, registry))):
                    continue
                views[view.name] = replace(_binding(output.run_id, step, view, registry, authority, anchor),
                                           object_id=getattr(output, 'object_id', None))
        yield output, tuple(views.values())


def _available(state):
    # Executable authority belongs to the verified step. A terminal Run pins
    # that step even when a different operation failed or was cancelled.
    return state.lifecycle_status in {RunLifecycleStatus.SUCCEEDED, RunLifecycleStatus.FAILED,
                                      RunLifecycleStatus.CANCELLED, RunLifecycleStatus.INTERRUPTED}


def _bound_output(store, registry, run_id, step_id, port_name):
    """Resolve the port and retain its already checked immutable step locally."""
    from .verification_authority import _step_authority, _accepted_step
    stored, planned, state = _accepted_step(store, run_id, step_id)
    port = source_port(registry, stored.tool_name, port_name, result=stored.result)
    if not _available(state):
        from .annotation_runs import allows_prerequisite
        if not allows_prerequisite(store, run_id, step_id, _LOADING.get()):
            raise AuthorityError('Historical output is not independently available.')
    authority = None if port.accepted_file_sha256_field or registry.get(stored.tool_name).scalar_calculation else _step_authority(
        store, stored, planned, state, registry)[1]
    binding = _binding(run_id, stored, port, registry, authority, accepted_step_digest(stored))
    return binding, (stored, planned, state), authority


def _binding(run_id, stored, port, registry, authority, anchor, authority_sha=None):
    step_id, port_name = stored.step_id, port.name
    if any(stored.result.get(member.field_name) is None for member in port.members):
        raise AuthorityError('The accepted native function did not produce this output family')
    spec = registry.get(stored.tool_name)
    if spec.scalar_calculation:
        # A scalar is fully contained in the verified step. No file publication
        # or reconstruction of the calculation is necessary.
        from agent.schemas.verification_authority import digest
        from agent.schemas.orchestration import _serialize
        spec.result_contract.validate(_serialize(stored.result))
        return PriorOutputBinding(run_id, step_id, stored.tool_name, port_name, port.semantic_type,
            anchor, digest(_serialize(stored.result)), digest(stored.verification.to_dict()), 'accepted-scalar.v1')
    if port.accepted_file_sha256_field is not None:
        from agent.schemas.verification_authority import digest
        # This is exact accepted-file reuse, not a schema-2 publication upgrade.
        # The consumer retains its native scientific eligibility checks.
        from agent.schemas.orchestration import _serialize
        registry.get(stored.tool_name).result_contract.validate(_serialize(stored.result))
        sha = stored.result[port.accepted_file_sha256_field]
        path = stored.result[port.members[0].field_name]
        from pathlib import Path
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise AuthorityError('Accepted file has no exact absolute identity.')
        return PriorOutputBinding(run_id, step_id, stored.tool_name, port_name, port.semantic_type,
            anchor, sha, digest(stored.verification.to_dict()), 'accepted-file.v1')
    if authority is None or authority.record['schema_version'] != 2:
        raise AuthorityError('Historical execution requires reusable schema-2 authority.')
    from agent.tools.scientific_authority import qualified_port
    if not qualified_port(stored.tool_name, port_name, registry):
        raise AuthorityError('Historical output port lacks owner-qualified scientific authority.')
    return PriorOutputBinding(run_id, step_id, stored.tool_name, port_name, port.semantic_type,
        anchor, authority.record['manifest_sha256'], authority_sha or authority.identity_sha256)


def validate_binding(binding, *, store=None, registry=None, integrity=False):
    accepted, _ = validated_output(binding, store=store, registry=registry, integrity=integrity)
    return accepted[0]


def validated_output(binding, *, store=None, registry=None, integrity=False, output_key=None):
    """Return the accepted execution and authority used to verify this exact binding."""
    from .registry import build_default_tool_registry
    store = required_store() if store is None else store
    registry = build_default_tool_registry() if registry is None else registry
    actual, accepted, authority = _bound_output(store, registry, binding.run_id, binding.step_id, binding.source_port)
    stored, _, state = accepted
    # The Session assigns identity. The Run independently authenticates the publication.
    if actual != replace(binding, object_id=None):
        raise AuthorityError('Historical output anchor, publication, or authority changed.')
    if output_key is not None or binding.verification_mode == 'accepted-file.v1':
        port = source_port(registry, binding.tool_name, binding.source_port, result=stored.result)
        if output_key is not None and not any(output_key == member.field_name for member in port.members):
            raise AuthorityError('Historical member is not part of its atomic semantic output.')
    if binding.verification_mode == 'accepted-file.v1':
        try:
            from agent.tools._file_identity import pins
            if pins([stored.result[port.members[0].field_name]])[0]['sha256'] != binding.manifest_sha256:
                raise AuthorityError('Accepted file bytes changed.')
        except OSError as exc:
            raise AuthorityError('Accepted file is unavailable.') from exc
    elif integrity and binding.verification_mode == 'scientific-authority.v2':
        from .verification_authority import _load_context
        _load_context(store, binding.run_id, 'historical_verified_sources.v1', state=state, registry=registry)
    return accepted, authority


def resolve(reference, *, registry=None, integrity=False):
    return _resolve(reference, registry, {}, integrity)


def _resolve(reference, registry, verified, integrity=False):
    if registry is None:
        from .registry import build_default_tool_registry
        registry = build_default_tool_registry()
    port = source_port(registry, reference.binding.tool_name, reference.binding.source_port)
    if reference.output_key not in {m.field_name for m in port.members}:
        raise AuthorityError('Historical member is not part of its atomic semantic output.')
    if reference.binding not in verified:
        verified[reference.binding] = validate_binding(reference.binding, registry=registry, integrity=integrity)
    stored = verified[reference.binding]
    value = stored.result[reference.output_key]
    if reference.binding.verification_mode == 'scientific-authority.v2' and isinstance(value, str):
        # Some ports expose only the path. Keep the accepted pin for that member,
        # even if the consumer never receives a separate digest argument.
        from agent.tools._file_identity import checked_file
        record = stored.verification.artifact_authority
        if record and value != record.get('publication_path'):
            for pin in record['files']:
                if pin['path'] == value:
                    checked_file(value, pin['sha256'])
                    break
    return value


def historical_ports(tool, binding, contract, registry):
    """A known predicted measurement cannot serve as its measured reference."""
    names = {p.name for p in tool.input_ports.values()
             if binding.semantic_type in p.accepted_upstream_types}
    references = contract.parameters.get('reference_lineage', {})
    if references:
        producer = registry.get(binding.tool_name)
        facts = producer.selected_scientific_contract({}).outputs.get(binding.source_port, {})
        if facts.get('predicted'):
            names.difference_update(references)
    return names


def channel_for(binding, tool_name, target_port, registry):
    from .semantic_compiler import OutputBinding
    producer = source_port(registry, binding.tool_name, binding.source_port)
    semantic = registry.get(tool_name).semantic_planning
    consumer = next((p for p in semantic.consumer_ports if p.name == target_port), None) if semantic else None
    if (producer.semantic_type != binding.semantic_type or consumer is None
            or not consumer.accepts_output(producer)):
        raise AuthorityError('Historical output is incompatible with the consumer port.')
    try:
        channel = OutputBinding.resolve(producer, consumer)
    except (KeyError, ValueError) as exc:
        raise AuthorityError('Historical output lacks a required semantic member or lineage.') from exc
    if channel.required_lineage is not None:
        # A fixed owner-qualified source role survives acceptance. An unresolved
        # branch role still cannot be invented from step order or a path.
        semantic = registry.get(binding.tool_name).semantic_planning
        sources = [p for p in semantic.consumer_ports if p.name == producer.lineage_from_port]
        if len(sources) != 1 or sources[0].required_lineage != channel.required_lineage:
            raise AuthorityError('Historical channel requires an unresolved explicit role lineage.')
    return channel


def validate_step_references(step, registry):
    refs = {}
    for key, index, value in argument_items(step.arguments):
        if not isinstance(value, PriorOutputRef):
            continue
        if index is None:
            refs[key] = value
            continue
        port = registry.get(step.tool_name).ordered_arguments.get(key)
        if port is None:
            raise AuthorityError('Historical reference outside ordered input.')
        channel = channel_for(value.binding, step.tool_name, port.name, registry)
        if value.output_key != channel.members[0].output_key:
            raise AuthorityError('Historical member differs from selected publication.')
        validate_binding(value.binding, registry=registry)
    if not refs:
        return
    semantic = registry.get(step.tool_name).semantic_planning
    covered = set()
    for port in (() if semantic is None else semantic.consumer_ports):
        names = {m.field_name for m in port.members}
        selected = names.intersection(refs)
        if not selected:
            continue
        if selected != names:
            raise AuthorityError('Historical semantic artifact must be selected atomically.')
        bindings = {refs[n].binding for n in names}
        if len(bindings) != 1:
            raise AuthorityError('Mixed historical publication members.')
        binding = next(iter(bindings))
        channel = channel_for(binding, step.tool_name, port.name, registry)
        if any(refs[m.argument_name].output_key != m.output_key for m in channel.members):
            raise AuthorityError('Historical semantic member mapping changed.')
        validate_binding(binding, registry=registry)
        covered.update(names)
    if covered != set(refs):
        raise AuthorityError('Historical reference outside an authorized artifact port.')


def merge_context(target, source):
    for name in ('accepted', 'proofs', 'locations', '_hashes'):
        destination, incoming = getattr(target, name), getattr(source, name)
        if any(k in destination and destination[k] != v for k, v in incoming.items()):
            raise AuthorityError('Conflicting historical scientific authorities.')
        destination.update(incoming)
    previous = target.validate_anchors
    def validate():
        previous()
        source.validate_anchors()
    target.validate_anchors = validate


def import_plan_sources(plan, context, store, registry, *, steps=None):
    from .verification_authority import _load_context
    bindings = dict.fromkeys(ref.binding for step in (() if plan is None else plan.steps)
                             if steps is None or step.step_id in steps
                             for _, _, ref in argument_items(step.arguments) if isinstance(ref, PriorOutputRef))
    grouped = {}
    for binding in bindings:
        accepted, _ = validated_output(binding, store=store, registry=registry)
        if binding.verification_mode == 'scientific-authority.v2':
            _, selected = grouped.setdefault(binding.run_id, (accepted[2], set()))
            selected.add(binding.step_id)
    for run_id, (state, selected) in grouped.items():
        _load_context(store, run_id, 'historical_verified_sources.v1', steps=selected,
                      context=context, state=state, registry=registry)
    if bindings:
        previous = context.validate_anchors
        def validate():
            previous()
            for binding in bindings:
                validate_binding(binding, store=store, registry=registry)
        context.validate_anchors = validate


def _publication_ports(spec, result, output_key):
    semantic = spec.semantic_planning
    ports = () if semantic is None else semantic.producer_ports
    matches = [port for port in ports
               if port.publication_output_field == output_key or any(
                   member.field_name == output_key and (port.name != 'dataset' or member.name != 'sha256')
                   for member in port.members)]
    if spec.collection_port:
        suffix = '_' + spec.collection_port.members[0].field_name
        if output_key.endswith(suffix):
            member = spec.collection_member(output_key[:-len(suffix)], result)
            if member:
                matches.append(member)
    return matches


def binding_for_locator(locator, store, registry):
    from .verification_authority import _accepted_step
    step, _, _ = _accepted_step(store, locator.run_id, locator.step_id)
    if accepted_step_digest(step) != locator.accepted_step_sha256:
        raise AuthorityError('Active locator accepted-step anchor changed.')
    ports = _publication_ports(registry.get(step.tool_name), step.result, locator.output_key)
    if len(ports) != 1:
        raise AuthorityError('Active locator does not identify a unique semantic artifact.')
    return replace(bind_output(store, registry, locator.run_id, locator.step_id, ports[0].name),
                   object_id=getattr(locator, 'object_id', None))


def optional_binding_for_locator(locator, store, registry):
    _, views = next(bindings_for_outputs((locator,), store, registry))
    return next(iter(views), None)


def companion_output_bindings(binding, store, registry):
    """Exact producer projections of the same accepted result."""
    if binding.verification_mode != 'scientific-authority.v2':
        return ()
    name = source_port(registry, binding.tool_name, binding.source_port).companion
    if not name:
        return ()
    accepted, authority = validated_output(binding, store=store, registry=registry)
    stored, _, state = accepted
    port = source_port(registry, binding.tool_name, name)
    # Earlier publications may lack the companion. A failed Run only
    # supplies views independently eligible for recovery.
    if any(stored.result.get(m.field_name) is None for m in port.members):
        return ()
    if not _available(state):
        return ()
    return (_binding(binding.run_id, stored, port, registry, authority, binding.accepted_step_sha256),)
