"""Exact historical resolution using an operator-owned RunStore; no discovery."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import hashlib
import json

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
        if key in stack or len(stack) >= 64:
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
    return tuple(a for s in plan.steps for a in s.arguments.values() if isinstance(a, PriorOutputRef))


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


# Additional views of the same publication, with their own Registry ports.
_COMPANION_PORTS = {
    ('train_rdi_model','model'): 'dataset',
    ('train_rdi_model','dataset'): 'model',
    ('infer_reference_embeddings','model'): 'dataset',
    ('infer_reference_embeddings','dataset'): 'model',
    ('integrate_reference_data', 'model'): 'dataset',
    ('integrate_reference_data', 'dataset'): 'model',
    ('evaluate_reference_integration', 'evaluation'): 'dataset',
}


def _consumed(planned, stored, steps):
    from agent.schemas import StepOutputRef, StepStatus
    from .executor import PlanExecutor
    # Continuous units record the entry operation's inputs on the terminal step.
    entry = PlanExecutor.recorded_unit(planned, stored)[0]
    for key, ref in entry.arguments.items():
        if not isinstance(ref, StepOutputRef) or ref.step_id not in entry.depends_on:
            continue
        source = steps.get(ref.step_id)
        if (source and source.status is StepStatus.SUCCEEDED and source.result
                and source.result.get(ref.output_key) is not None
                and (stored.resolved_arguments or {}).get(key) == source.result[ref.output_key]
                and source.verification and source.verification.passed):
            yield source, ref.output_key


def failed_step_inputs(state, registry):
    """Independent materialized products and verified inputs to failed steps.

    This selects candidate ports, never a successful Run. Binding still verifies
    the recorded execution identity, step anchor and scientific authority.
    """
    from agent.schemas import StepStatus
    from agent.tools.scientific_authority import qualified_port

    if state.lifecycle_status is not RunLifecycleStatus.FAILED or state.plan is None:
        return {}
    steps = {s.step_id: s for s in state.steps}
    planned = {s.step_id: s for s in state.plan.steps}
    inputs = {}
    # Follow only actual verified dependencies, including a trainer behind inference.
    upstream = set()
    for step in reversed(state.plan.stable_topological_steps()):
        stored = steps.get(step.step_id)
        if stored is None or stored.tool_name != step.tool_name:
            continue
        candidates = []
        if (step.materialize and stored.status is StepStatus.SUCCEEDED and stored.result
                and stored.verification and stored.verification.passed):
            spec = registry.get(step.tool_name)
            ports = spec.semantic_planning.producer_ports if spec.semantic_planning else ()
            members = (port for _, port in spec.collection_members(stored.result))
            candidates.extend((stored, p.members[0].field_name, (p,)) for p in (*ports, *members))
        if (stored.status is StepStatus.FAILED or step.step_id in upstream) and stored.resolved_arguments:
            for source, field in _consumed(planned, stored, steps):
                spec = registry.get(source.tool_name)
                candidates.append((source, field, _publication_ports(spec, source.result, field)))
        for source, field, ports in candidates:
            spec = registry.get(source.tool_name)
            if len(ports) == 1 and ports[0].accepted_file_sha256_field:
                port = ports[0]
                if (field == port.members[0].field_name and source.result.get(field)
                        and source.result.get(port.accepted_file_sha256_field)):
                    inputs[source.step_id, port.name] = field
                    upstream.add(source.step_id)
                continue
            if (source.verification.artifact_authority or {}).get('schema_version') != 2:
                continue
            upstream.add(source.step_id)
            hooks = spec.scientific_authority
            if hooks is None or not hooks.independent_active_publications:
                continue
            if len(ports) != 1:
                continue
            port = ports[0]
            if field != port.members[0].field_name:
                continue
            companion = _COMPANION_PORTS.get((source.tool_name, port.name))
            views = (port, source_port(registry, source.tool_name, companion)) if companion else (port,)
            for view in views:
                if (view.accepted_file_sha256_field is not None or not qualified_port(source.tool_name, view.name, registry)
                        or any(source.result.get(m.field_name) is None for m in view.members)):
                    continue
                inputs[source.step_id, view.name] = view.members[0].field_name
    return inputs


def _bound_output(store, registry, run_id, step_id, port_name):
    """Resolve the port and retain its already checked immutable step locally."""
    from .verification_authority import _step_authority, _accepted_step
    state = store.load(run_id)
    if state.lifecycle_status is not RunLifecycleStatus.SUCCEEDED:
        from .annotation_runs import allows_prerequisite
        if ((step_id, port_name) not in failed_step_inputs(state, registry)
                and not allows_prerequisite(store, run_id, step_id, _LOADING.get())):
            raise AuthorityError('Historical source run is not terminal successful.')
    stored, planned, _ = _accepted_step(store, run_id, step_id, state=state)
    port = source_port(registry, stored.tool_name, port_name, result=stored.result)
    authority = None if port.accepted_file_sha256_field else _step_authority(
        store, stored, planned, state, registry)[1]
    binding = _binding(run_id, stored, port, registry, authority, accepted_step_digest(stored))
    return binding, (stored, planned, state), authority


def _binding(run_id, stored, port, registry, authority, anchor, authority_sha=None):
    step_id, port_name = stored.step_id, port.name
    if any(stored.result.get(member.field_name) is None for member in port.members):
        raise AuthorityError('The accepted native function did not produce this output family')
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
    if actual != binding:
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
    elif integrity:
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


def historical_ports(tool, binding, contract):
    """A declared prediction publication cannot supply its measured counterpart.

    Unknown publishers retain ordinary channels. The native owner still checks
    the measurement, provenance and actual contents of the accepted input.
    """
    ports = tool.semantic_planning.consumer_ports
    names = {p.name for p in ports if p.accepts(binding.tool_name, binding.semantic_type)}
    for reference, parent in contract.parameters.get('reference_lineage', {}).items():
        primary = next(p for p in ports if p.name == parent)
        producers = primary.accepted_producers or contract.selection.get('source_producers', {}).get(parent, ())
        if binding.tool_name in producers:
            names.discard(reference)
    return names


def channel_for(binding, tool_name, target_port, registry):
    from .semantic_compiler import StepOutputChannelRule
    producer = source_port(registry, binding.tool_name, binding.source_port)
    semantic = registry.get(tool_name).semantic_planning
    consumer = next((p for p in semantic.consumer_ports if p.name == target_port), None) if semantic else None
    if (producer.semantic_type != binding.semantic_type or consumer is None
            or not consumer.accepts_output(binding.tool_name, producer)):
        raise AuthorityError('Historical output is incompatible with the consumer port.')
    try:
        channel = StepOutputChannelRule.from_ports(binding.tool_name, producer, tool_name, consumer)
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
    refs = {k: a for k, a in step.arguments.items() if isinstance(a, PriorOutputRef)}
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
                             for ref in step.arguments.values() if isinstance(ref, PriorOutputRef))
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
    return bind_output(store, registry, locator.run_id, locator.step_id, ports[0].name)


def _optional_member_binding(accepted, output_key, anchor, store, registry):
    """Classify accepted metadata before using the existing strict binding path.

    Unsupported ports and accepted outputs without current authority remain
    readable history. Recorded authorities are validated even when their output
    member is not executable; a broken record never becomes ordinary absence.
    """
    from .verification_authority import _step_authority, _qualified_records
    stored, planned, state = accepted
    run_id, step_id = state.run_id, stored.step_id
    ports = _publication_ports(registry.get(stored.tool_name), stored.result, output_key)
    if state.lifecycle_status is not RunLifecycleStatus.SUCCEEDED:
        eligible = failed_step_inputs(state, registry)
        if not any((step_id, port.name) in eligible for port in ports):
            raise AuthorityError('Historical source run is not terminal successful.')
    step_sha = accepted_step_digest(stored)
    if (anchor is not None and step_sha != anchor) or output_key not in stored.result:
        raise AuthorityError('Active locator accepted-step anchor changed.')
    qualified = _qualified_records(store, run_id)
    if not set(qualified) <= {source.step_id for source in state.steps}:
        raise AuthorityError('Qualification refers to an unknown accepted step.')
    authority = None
    if stored.verification.artifact_authority is not None or step_id in qualified:
        _, authority, _, _ = _step_authority(store, stored, planned, state, registry, qualified)
    if ports and any(stored.result.get(member.field_name) is None for member in ports[0].members):
        return None
    if len(ports) > 1:
        raise AuthorityError('Active locator does not identify a unique semantic artifact.')
    from agent.tools.scientific_authority import qualified_port
    if not ports or (not ports[0].accepted_file_sha256_field and (
            not qualified_port(stored.tool_name, ports[0].name, registry)
            or authority is None or authority.record['schema_version'] != 2)):
        return None
    return _binding(run_id, stored, ports[0], registry, authority, step_sha)


def optional_binding_for_locator(locator, store, registry):
    """Return absence only for a valid accepted, non-reusable output member."""
    from .verification_authority import _accepted_step
    accepted = _accepted_step(store, locator.run_id, locator.step_id)
    return _optional_member_binding(accepted, locator.output_key, locator.accepted_step_sha256, store, registry)


def _companion_port(tool, port, registry):
    companion = _COMPANION_PORTS.get((tool, port))
    if companion:
        return companion
    if port == 'analysis' and tool in ('analyze_variant_prioritization', 'analyze_driver_gene_enrichment'):
        return 'candidate_genes'
    if port == 'matrix':
        from agent.tools.scientific_authority import tool_kind
        spec = registry.get(tool)
        if tool_kind(tool, registry) == 'matrix' or (
                spec.scientific_authority and spec.scientific_authority.kind.startswith('native_')):
            return next((p.name for p in spec.semantic_planning.producer_ports if p.name == 'dataset'
                and p.semantic_type in ('scatac_matrix_h5ad.v1', 'native_matrix_h5ad.v1')
                and p.members[0].field_name == 'matrix_path'), None)


def companion_output_bindings(binding, store, registry):
    """Exact producer projections of the same accepted result."""
    if binding.verification_mode != 'scientific-authority.v2':
        return ()
    name = _companion_port(binding.tool_name, binding.source_port, registry)
    if not name:
        return ()
    accepted, authority = validated_output(binding, store=store, registry=registry)
    stored, _, state = accepted
    port = source_port(registry, binding.tool_name, name)
    # Earlier publications may lack the companion. A failed Run only
    # supplies views independently eligible for recovery.
    if any(stored.result.get(m.field_name) is None for m in port.members):
        return ()
    if (state.lifecycle_status is not RunLifecycleStatus.SUCCEEDED
            and (binding.step_id, name) not in failed_step_inputs(state, registry)):
        return ()
    return (_binding(binding.run_id, stored, port, registry, authority, binding.accepted_step_sha256),)


def _selected_fields(state, selections):
    """Follow only actual current-Run operands. Visit each producer once."""
    from .clustering_dependencies import deferred_source
    steps = {s.step_id: s for s in state.steps}
    planned = {s.step_id: s for s in state.plan.steps}
    fields = {}
    for selection in selections:
        step = steps.get(selection.step_id)
        if step and (search := deferred_source(step)):
            fields.setdefault(search, {})['matrix_path'] = None
        elif step and step.result and selection.output_key in step.result:
            fields.setdefault(step.step_id, {})[selection.output_key] = None
    pending = list(fields)
    while pending:
        stored = steps[pending.pop()]
        for source, key in _consumed(planned, stored, steps):
            if source.step_id not in fields:
                fields[source.step_id] = {}
                pending.append(source.step_id)
            fields[source.step_id][key] = None
    return fields


def recoverable_publications(state, selections, store, registry):
    """Share one accepted identity across the producer's reusable views and files."""
    from .verification_authority import _accepted_step, _step_authority
    failed = state.lifecycle_status is RunLifecycleStatus.FAILED
    if failed:
        producers = {}
        for step_id, name in failed_step_inputs(state, registry):
            producers.setdefault(step_id, []).append(name)
    else:
        producers = _selected_fields(state, selections)
        selected = {selection.step_id for selection in selections}
    for step_id, members in producers.items():
        try:
            stored, planned, _ = _accepted_step(store, state.run_id, step_id, state=state)
            if failed:
                ports = [source_port(registry, stored.tool_name, name, result=stored.result) for name in members]
            else:
                spec = registry.get(stored.tool_name)
                ports = [matches[0] for field in members
                         if len(matches := _publication_ports(spec, stored.result, field)) == 1]
                if step_id in selected:
                    ports.extend(port for _, port in spec.collection_members(stored.result))
            if not ports:
                continue
            accepted = None
            if any(not port.accepted_file_sha256_field for port in ports):
                accepted = _step_authority(store, stored, planned, state, registry)
            authority = accepted and accepted[1]
            authority_sha = authority and authority.identity_sha256
            anchor = accepted_step_digest(stored)
            views = {}
            for port in ports:
                if port.name in views:
                    continue
                try:
                    views[port.name] = _binding(state.run_id, stored, port, registry, authority, anchor, authority_sha)
                    if failed or not authority:
                        continue
                    extra = _companion_port(stored.tool_name, port.name, registry)
                    if extra and extra not in views:
                        companion = source_port(registry, stored.tool_name, extra)
                        views[extra] = _binding(state.run_id, stored, companion, registry, authority, anchor, authority_sha)
                except (ValueError, LookupError):
                    continue
            if views:
                yield stored, views.values(), accepted
        except (ValueError, LookupError, RuntimeError, OSError):
            continue  # An unavailable producer cannot withdraw a sibling publication.


def qualified_dependencies_for_locator(locator, store, registry, *, through_reusable=False, run=None):
    """Exact accepted argument lineage, independent of display selections.

    Optionally include the scientific input closure of reusable publications. Never discover siblings, control dependencies,
    filesystem paths or absent scientific products. Unqualified results remain
    unqualified; only their explicitly recorded sources can supply authority.
    """
    from agent.schemas import StepOutputRef
    from .verification_authority import _accepted_step
    from .executor import PlanExecutor, _TraceRecorder
    from .historical_evaluation import recorded_registry
    from agent.schemas.verification_authority import digest
    found, visited, walking = {}, set(), set()
    executor = PlanExecutor(registry)

    def walk(accepted, output_key, *, anchor=None, binding=None):
        stored, _, state = accepted
        key = (state.run_id, stored.step_id, output_key)
        if key in walking or len(walking) >= 64:
            raise AuthorityError('Cyclic or excessive accepted argument lineage.')
        if key in visited:
            return
        if binding is None:
            binding = _optional_member_binding(accepted, output_key, anchor, store, registry)
        if binding is not None:
            found[binding] = None
            if not through_reusable:
                visited.add(key)
                return
        walking.add(key)
        unit = executor.recorded_unit({step.step_id: step for step in state.plan.steps}, stored)
        references = tuple(argument for argument in unit[0].arguments.values()
                           if isinstance(argument, (PriorOutputRef, StepOutputRef)))
        if not references:
            walking.remove(key)
            visited.add(key)
            return
        recorded = recorded_registry(registry, unit[0])
        validate_step_references(unit[0], recorded)
        reader = executor if recorded is registry else PlanExecutor(recorded)
        resolved = reader.resolve_unit(unit,
            {s.step_id: s.result for s in state.steps if s.result is not None}, _TraceRecorder())
        if digest(resolved) != digest(stored.resolved_arguments):
            raise AuthorityError('Accepted argument lineage differs from resolved source identity.')
        for argument in references:
            if isinstance(argument, PriorOutputRef):
                parent = argument.binding
                source, _ = validated_output(parent, store=store, registry=registry, output_key=argument.output_key)
                walk(source, argument.output_key, binding=parent)
            else:
                source = _accepted_step(store, state.run_id, argument.step_id, state=state)
                walk(source, argument.output_key)
        walking.remove(key)
        visited.add(key)

    with prior_output_store(store):
        root = _accepted_step(store, locator.run_id, locator.step_id, state=run)
        walk(root, locator.output_key, anchor=locator.accepted_step_sha256)
    return tuple(found)


def validate_active_outputs(locators, store, registry):
    """Check explicit active publications against owner-described dependency closure.

    No workflow completion, graph diff, science, or session-owned compatibility.
    Independent owner publications may coexist without claiming correspondence.
    Coupled publications require distinct scientific roles. The model owner
    explicitly describes an initialized parent separately from its trained child.
    """
    from pathlib import Path
    from agent.tools.data.authority_context import VerificationContext
    from agent.tools.scientific_authority import tool_kind, hooks_for_tool
    from agent.schemas import StepOutputRef
    from agent.schemas.verification_authority import digest
    from .verification_authority import _accepted, _accepted_step, _load_context
    from .executor import PlanExecutor, _TraceRecorder
    from .historical_evaluation import recorded_registry
    context = VerificationContext()
    active = {}
    selected = []
    nonreusable = []
    loaded = set()
    independent = set()
    for locator in locators:
        binding = optional_binding_for_locator(locator, store, registry)
        if binding is None or binding.verification_mode == 'accepted-file.v1':
            if binding is not None:
                validate_binding(binding, store=store, registry=registry)
            nonreusable.append(locator)
            continue
        if (binding.run_id, binding.step_id) not in loaded:
            _load_context(store, binding.run_id, 'historical_verified_sources.v1',
                          steps={binding.step_id}, context=context)
            loaded.add((binding.run_id, binding.step_id))
        _, authority, _, _ = _accepted(store, binding.run_id, binding.step_id)
        kind = tool_kind(binding.tool_name, registry)
        hooks = hooks_for_tool(binding.tool_name, registry)
        if hooks is not None and hooks.independent_active_publications:
            independent.add(kind)
        identity = (authority.record['publication_path'], binding.manifest_sha256)
        active.setdefault(kind, set()).add(identity)
        selected.append((kind, *identity))
    if any(len(values) > 1 and kind not in independent for kind, values in active.items()):
        raise AuthorityError('Multiple active publications require explicit distinct scientific roles.')
    visited = set()
    def check(kind, path, sha):
        key = (kind, path, sha)
        if key in visited:
            return
        visited.add(key)
        allowed = active.get(kind)
        # Independent owner publications do not claim that every displayed result
        # shares the same upstream instance. A scalar cooutput still follows its
        # exact accepted references, including a historical native-object parent.
        # Coupled owners retain the active-source correspondence requirement.
        if allowed is not None and kind not in independent and (path, sha) not in allowed:
            raise AuthorityError('Active downstream output refers to a different active upstream publication.')
        location = context.locations.get((kind, str(path)))
        if location and location[1] == sha:
            description = context.proofs[location[0]].description
        else:
            description, _ = context.describe(kind, Path(path), sha)
        for dep in description['upstream'].values():
            check(dep['kind'], dep['manifest_path'], dep['manifest_sha256'])
    for item in selected:
        check(*item)
    # Reporting results may lack reusable owner authority. Their exact accepted
    # plans still bind consumed qualified sources, including same-plan chains.
    # Follow argument references only; control dependencies imply no lineage.
    walked = set()
    walking = set()
    executor = PlanExecutor(registry)

    def checked_binding(binding):
        accepted, authority = validated_output(binding, store=store, registry=registry)
        if binding.verification_mode == 'accepted-file.v1':
            walk_step(binding.run_id, binding.step_id, accepted)
            return
        if (binding.run_id, binding.step_id) not in loaded:
            _load_context(store, binding.run_id, 'historical_verified_sources.v1',
                          steps={binding.step_id}, context=context, state=accepted[2], registry=registry)
            loaded.add((binding.run_id, binding.step_id))
        check(tool_kind(binding.tool_name, registry), authority.record['publication_path'],
              authority.record['manifest_sha256'])

    def walk_step(run_id, step_id, accepted=None):
        key = (run_id, step_id)
        if key in walking:
            raise AuthorityError('Cyclic accepted output dependency closure.')
        if key in walked:
            return
        walking.add(key)
        if accepted is None:
            accepted = _accepted_step(store, run_id, step_id)
            if accepted[2].lifecycle_status is not RunLifecycleStatus.SUCCEEDED:
                raise AuthorityError('Historical source run is not terminal successful.')
        stored, _, state = accepted
        unit = executor.recorded_unit({step.step_id: step for step in state.plan.steps}, stored)
        step = unit[0]
        recorded = recorded_registry(registry, step)
        validate_step_references(step, recorded)
        for name, argument in step.arguments.items():
            if isinstance(argument, PriorOutputRef):
                if step.tool_name == 'annotate_scATAC_cell_types' and name == 'previous_annotation_path':
                    # Result editing uses the accepted predecessor to qualify reused child work.
                    validate_binding(argument.binding, store=store, registry=registry)
                else:
                    checked_binding(argument.binding)
            elif isinstance(argument, StepOutputRef):
                source = _accepted_step(store, run_id, argument.step_id, state=state)
                binding = _optional_member_binding(source, argument.output_key, None, store, registry)
                if binding is not None:
                    checked_binding(binding)
                walk_step(run_id, argument.step_id, source)
        reader = executor if recorded is registry else PlanExecutor(recorded)
        resolved = reader.resolve_unit(unit,
            {source.step_id: source.result for source in state.steps if source.result is not None},
            _TraceRecorder())
        if digest(resolved) != digest(stored.resolved_arguments):
            raise AuthorityError('Accepted scientific reference differs from its resolved identity.')
        walking.remove(key)
        walked.add(key)

    with prior_output_store(store):
        for locator in nonreusable:
            walk_step(locator.run_id, locator.step_id)
    context.validate_anchors()
