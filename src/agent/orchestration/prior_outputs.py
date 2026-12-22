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


def source_port(registry, tool_name, name):
    spec = registry.get(tool_name)
    if (member := spec.collection_member(name)) is not None:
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
    ('infer_reference_embeddings','model'): 'dataset',
    ('infer_reference_embeddings','dataset'): 'model',
    ('integrate_reference_data', 'model'): 'dataset',
    ('integrate_reference_data', 'dataset'): 'model',
    ('evaluate_reference_integration', 'evaluation'): 'dataset',
}


def failed_step_inputs(state, registry):
    """Independent publications consumed by a failed step, including linked views.

    This selects candidate ports, never a successful Run. Binding still verifies
    the recorded execution identity, step anchor and scientific authority.
    """
    from agent.schemas import StepOutputRef, StepStatus
    from agent.tools.scientific_authority import qualified_port

    if state.lifecycle_status is not RunLifecycleStatus.FAILED or state.plan is None:
        return {}
    steps = {s.step_id: s for s in state.steps}
    inputs = {}
    # Follow only actual verified dependencies, including a trainer behind inference.
    upstream = set()
    for planned in reversed(state.plan.steps):
        failed = steps.get(planned.step_id)
        if (failed is None or (failed.status is not StepStatus.FAILED and planned.step_id not in upstream)
                or failed.tool_name != planned.tool_name or not failed.resolved_arguments):
            continue
        for key, ref in planned.arguments.items():
            if not isinstance(ref, StepOutputRef) or ref.step_id not in planned.depends_on:
                continue
            source = steps.get(ref.step_id)
            if (source is None or source.status is not StepStatus.SUCCEEDED or not source.result
                    or source.result.get(ref.output_key) is None
                    or failed.resolved_arguments.get(key) != source.result[ref.output_key]):
                continue
            verification = source.verification
            if (not verification or not verification.passed
                    or (verification.artifact_authority or {}).get('schema_version') != 2):
                continue
            upstream.add(source.step_id)
            spec = registry.get(source.tool_name)
            hooks = spec.scientific_authority
            if hooks is None or not hooks.independent_active_publications:
                continue
            ports = _publication_ports(spec, source.result, ref.output_key)
            if len(ports) != 1:
                continue
            port = ports[0]
            if ref.output_key != port.members[0].field_name:
                continue
            companion = _COMPANION_PORTS.get((source.tool_name, port.name))
            if companion:
                ports.append(source_port(registry, source.tool_name, companion))
            for view in ports:
                if (view.accepted_file_sha256_field is not None or not qualified_port(source.tool_name, view.name, registry)
                        or any(source.result.get(m.field_name) is None for m in view.members)):
                    break
                inputs[source.step_id, view.name] = view.members[0].field_name
    return inputs


def _bound_output(store, registry, run_id, step_id, port_name):
    """Resolve the port and retain its already checked immutable step locally."""
    from .verification_authority import _accepted, _accepted_step
    state = store.load(run_id)
    if state.lifecycle_status is not RunLifecycleStatus.SUCCEEDED:
        from .annotation_runs import allows_prerequisite
        if ((step_id, port_name) not in failed_step_inputs(state, registry)
                and not allows_prerequisite(store, run_id, step_id, _LOADING.get())):
            raise AuthorityError('Historical source run is not terminal successful.')
    stored, _, _ = _accepted_step(store, run_id, step_id, state=state)
    spec = registry.get(stored.tool_name)
    port = source_port(registry, stored.tool_name, port_name)
    if spec.collection_member(port_name) is not None and all(
            member.name != port_name for _, member in spec.collection_members(stored.result)):
        raise AuthorityError('The accepted publication did not produce this collection member.')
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
            accepted_step_digest(stored), sha, digest(stored.verification.to_dict()), 'accepted-file.v1'), stored
    stored, authority, _, _ = _accepted(store, run_id, step_id, state=state, registry=registry)
    if authority.record['schema_version'] != 2:
        raise AuthorityError('Historical execution requires reusable schema-2 authority.')
    from agent.tools.scientific_authority import qualified_port
    if not qualified_port(stored.tool_name, port_name, registry):
        raise AuthorityError('Historical output port lacks owner-qualified scientific authority.')
    if any(m.field_name not in stored.result for m in port.members):
        raise AuthorityError('Historical output is missing a semantic member.')
    return PriorOutputBinding(run_id, step_id, stored.tool_name, port_name, port.semantic_type,
        accepted_step_digest(stored), authority.record['manifest_sha256'], authority.identity_sha256), stored


def validate_binding(binding, *, store=None, registry=None, integrity=False):
    from .registry import build_default_tool_registry
    store = required_store() if store is None else store
    registry = build_default_tool_registry() if registry is None else registry
    actual, stored = _bound_output(store, registry, binding.run_id, binding.step_id, binding.source_port)
    if actual != binding:
        raise AuthorityError('Historical output anchor, publication, or authority changed.')
    if binding.verification_mode == 'accepted-file.v1':
        port = source_port(registry, binding.tool_name, binding.source_port)
        try:
            from agent.tools._file_identity import pins
            if pins([stored.result[port.members[0].field_name]])[0]['sha256'] != binding.manifest_sha256:
                raise AuthorityError('Accepted file bytes changed.')
        except OSError as exc:
            raise AuthorityError('Accepted file is unavailable.') from exc
    elif integrity:
        from .verification_authority import _load_context
        _load_context(store, binding.run_id, 'historical_verified_sources.v1')
    return stored


def resolve(reference):
    from .registry import build_default_tool_registry
    registry = build_default_tool_registry()
    port = source_port(registry, reference.binding.tool_name, reference.binding.source_port)
    if reference.output_key not in {m.field_name for m in port.members}:
        raise AuthorityError('Historical member is not part of its atomic semantic output.')
    stored = validate_binding(reference.binding, registry=registry)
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


def import_plan_sources(plan, context, store, *, steps=None):
    from .verification_authority import _load_context
    bindings = dict.fromkeys(ref.binding for step in (() if plan is None else plan.steps)
                             if steps is None or step.step_id in steps
                             for ref in step.arguments.values() if isinstance(ref, PriorOutputRef))
    grouped = {}
    for binding in bindings:
        validate_binding(binding, store=store)
        if binding.verification_mode == 'scientific-authority.v2':
            grouped.setdefault(binding.run_id, set()).add(binding.step_id)
    for run_id, selected in grouped.items():
        _load_context(store, run_id, 'historical_verified_sources.v1', steps=selected, context=context)
    if bindings:
        previous = context.validate_anchors
        def validate():
            previous()
            for binding in bindings:
                validate_binding(binding, store=store)
        context.validate_anchors = validate


def _publication_ports(spec, result, output_key):
    semantic = spec.semantic_planning
    ports = () if semantic is None else semantic.producer_ports
    collection = [port for _, port in spec.collection_members(result) if port.members[0].field_name == output_key]
    return collection + [port for port in ports
            if port.publication_output_field == output_key or any(
                member.field_name == output_key and (port.name != 'dataset' or member.name != 'sha256')
                for member in port.members)]


def binding_for_locator(locator, store, registry):
    from .verification_authority import _accepted_step
    step, _, _ = _accepted_step(store, locator.run_id, locator.step_id)
    if accepted_step_digest(step) != locator.accepted_step_sha256:
        raise AuthorityError('Active locator accepted-step anchor changed.')
    ports = _publication_ports(registry.get(step.tool_name), step.result, locator.output_key)
    if len(ports) != 1:
        raise AuthorityError('Active locator does not identify a unique semantic artifact.')
    return bind_output(store, registry, locator.run_id, locator.step_id, ports[0].name)


def _optional_member_binding(run_id, step_id, output_key, anchor, store, registry):
    """Classify accepted metadata before using the existing strict binding path.

    Unsupported ports and accepted outputs without current authority remain
    readable history. Recorded authorities are validated even when their output
    member is not executable; a broken record never becomes ordinary absence.
    """
    from .verification_authority import _accepted, _accepted_step, _qualified_records
    state = store.load(run_id)
    stored, _, _ = _accepted_step(store, run_id, step_id, state=state)
    ports = _publication_ports(registry.get(stored.tool_name), stored.result, output_key)
    if state.lifecycle_status is not RunLifecycleStatus.SUCCEEDED:
        eligible = failed_step_inputs(state, registry)
        if not any((step_id, port.name) in eligible for port in ports):
            raise AuthorityError('Historical source run is not terminal successful.')
    if accepted_step_digest(stored) != anchor or output_key not in stored.result:
        raise AuthorityError('Active locator accepted-step anchor changed.')
    qualified = _qualified_records(store, run_id)
    if not set(qualified) <= {source.step_id for source in state.steps}:
        raise AuthorityError('Qualification refers to an unknown accepted step.')
    authority = None
    if stored.verification.artifact_authority is not None or step_id in qualified:
        _, authority, _, _ = _accepted(store, run_id, step_id, state=state, registry=registry)
    if ports and any(stored.result.get(member.field_name) is None for member in ports[0].members):
        return None
    if len(ports) > 1:
        raise AuthorityError('Active locator does not identify a unique semantic artifact.')
    if ports and ports[0].accepted_file_sha256_field is not None:
        return bind_output(store, registry, run_id, step_id, ports[0].name)
    from agent.tools.scientific_authority import qualified_port
    if (not ports or not qualified_port(stored.tool_name, ports[0].name, registry)
            or authority is None or authority.record['schema_version'] != 2):
        if accepted_step_digest(_accepted_step(store, run_id, step_id)[0]) != anchor:
            raise AuthorityError('Active locator accepted-step anchor changed.')
        return None
    return bind_output(store, registry, run_id, step_id, ports[0].name)


def optional_binding_for_locator(locator, store, registry):
    """Return absence only for a valid accepted, non-reusable output member."""
    return _optional_member_binding(locator.run_id, locator.step_id, locator.output_key,
                                    locator.accepted_step_sha256, store, registry)


def matrix_dataset_binding(binding, store, registry):
    """Offer the H5AD representation of this exact accepted matrix publication.

    This is an additional selectable port, never a selected consumer or input
    fanout. A manifest and its owner-published matrix are one scientific source.
    """
    from agent.tools.scientific_authority import tool_kind
    if binding.verification_mode!='scientific-authority.v2' or binding.source_port!='matrix':return None
    spec=registry.get(binding.tool_name)
    legacy=tool_kind(binding.tool_name,registry)=='matrix'
    native=spec.scientific_authority is not None and spec.scientific_authority.kind.startswith('native_')
    if not legacy and not native:return None
    ports=[port for port in spec.semantic_planning.producer_ports if port.name=='dataset'
        and port.semantic_type in ('scatac_matrix_h5ad.v1','native_matrix_h5ad.v1')
        and port.members[0].field_name=='matrix_path']
    step=validate_binding(binding,store=store,registry=registry)
    return bind_output(store,registry,binding.run_id,binding.step_id,'dataset') if ports and step.result.get('matrix_path') is not None else None


def candidate_genes_binding(binding, store, registry):
    """Offer the candidate table of the exact published variant analysis."""
    if (binding.verification_mode != 'scientific-authority.v2' or binding.source_port != 'analysis'
            or binding.tool_name not in ('analyze_variant_prioritization', 'analyze_driver_gene_enrichment')):
        return None
    stored = validate_binding(binding, store=store, registry=registry)
    if stored.result.get('genes_path') is None or stored.result.get('genes_sha256') is None:
        return None
    return bind_output(store, registry, binding.run_id, binding.step_id, 'candidate_genes')


def companion_output_bindings(binding, store, registry):
    """Exact producer projections of the same accepted result."""
    if binding.verification_mode == 'scientific-authority.v2':
        port = _COMPANION_PORTS.get((binding.tool_name, binding.source_port))
        if port:
            return (bind_output(store, registry, binding.run_id, binding.step_id, port),)
    return tuple(view for project in (matrix_dataset_binding, candidate_genes_binding)
                 if (view := project(binding, store, registry)) is not None)


def qualified_dependencies_for_locator(locator, store, registry, *, through_reusable=False):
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

    def walk(run_id, step_id, output_key, anchor):
        key = (run_id, step_id, output_key)
        if key in walking or len(walking) >= 64:
            raise AuthorityError('Cyclic or excessive accepted argument lineage.')
        if key in visited:
            return
        binding = _optional_member_binding(run_id, step_id, output_key, anchor, store, registry)
        if binding is not None:
            found[binding] = None
            if not through_reusable:
                visited.add(key)
                return
        walking.add(key)
        stored, _, state = _accepted_step(store, run_id, step_id)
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
                validate_binding(argument.binding, store=store, registry=registry)
                found[argument.binding] = None
                if through_reusable:
                    parent = argument.binding
                    walk(parent.run_id, parent.step_id, argument.output_key, parent.accepted_step_sha256)
            elif isinstance(argument, StepOutputRef):
                source, _, _ = _accepted_step(store, run_id, argument.step_id)
                walk(run_id, argument.step_id, argument.output_key, accepted_step_digest(source))
        walking.remove(key)
        visited.add(key)

    with prior_output_store(store):
        walk(locator.run_id, locator.step_id, locator.output_key, locator.accepted_step_sha256)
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
        validate_binding(binding, store=store, registry=registry)
        if binding.verification_mode == 'accepted-file.v1':
            walk_step(binding.run_id, binding.step_id)
            return
        if (binding.run_id, binding.step_id) not in loaded:
            _load_context(store, binding.run_id, 'historical_verified_sources.v1',
                          steps={binding.step_id}, context=context)
            loaded.add((binding.run_id, binding.step_id))
        _, authority, _, _ = _accepted(store, binding.run_id, binding.step_id)
        check(tool_kind(binding.tool_name, registry), authority.record['publication_path'],
              authority.record['manifest_sha256'])

    def walk_step(run_id, step_id):
        key = (run_id, step_id)
        if key in walking:
            raise AuthorityError('Cyclic accepted output dependency closure.')
        if key in walked:
            return
        walking.add(key)
        state = store.load(run_id)
        if state.lifecycle_status is not RunLifecycleStatus.SUCCEEDED:
            raise AuthorityError('Historical source run is not terminal successful.')
        stored, _, _ = _accepted_step(store, run_id, step_id, state=state)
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
                source, _, _ = _accepted_step(store, run_id, argument.step_id)
                binding = _optional_member_binding(run_id, argument.step_id, argument.output_key,
                    accepted_step_digest(source), store, registry)
                if binding is not None:
                    checked_binding(binding)
                walk_step(run_id, argument.step_id)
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
