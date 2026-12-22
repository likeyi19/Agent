"""Transport-independent client of the existing durable Agent application.

Submission/presentation records belong to the Session. This facade owns neither
scientific state nor a job queue; callers may run its synchronous submit method
in a server worker and poll the existing durable checkpoints.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields as dataclass_fields, replace
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from types import MappingProxyType

from agent.locales import INTERACTIVE_ERROR_IDS, message, localized_public_error, resolve_locale
from agent.orchestration import PlanningModelProfile, PlanningRecoveryPolicy, PlanningWireMode
from agent.orchestration.error_policy import public_error_message
from agent.orchestration.registry import UnknownToolError
from agent.orchestration.run_store import RunNotFoundError
from agent.providers import PlanningModelFactoryRegistry, build_default_planning_model_factory_registry
from agent.schemas.orchestration import _serialize, freeze_json_mapping

from .sequence_delivery import SEQUENCE_TOOLS
from .interactive_schemas import (
    ArtifactHandle, ClientError, ModelChoice, PresentedResponse, RevisionView,
    SessionView, StepView, TurnView, EvidenceView, ArtifactContent, ScientificArtifactHandle,
)
from .service import RESERVED_APPLICATION_INPUTS, ResearchAgentApplication
from .session_state import SessionConflictError, SessionError, canonical, digest, submission_payload_size
from .session_store import completion_explanation_failed, finalization_failed, provider_retryable
from .matrix_delivery import MatrixDeliveryError, MATRIX_CONTRACTS as _MATRIX_CONTRACTS, _open_matrix_source
from .dialogue_evidence import _unsafe_fact_field, _unsafe_fact_value, public_citation_source, figure_inventory
from .local_resources import (LocalResourceAdmission, RegisteredInput, RegisteredInputCollection, RegisteredInputGroup, ResourceAdmissionError)


MAX_RESULT_VIEW_BYTES = 262_144



@dataclass(frozen=True)
class _ScientificMatrixArtifact:
    """Server-only pinned source or recipe, never a client path selector."""

    reference: ScientificArtifactHandle
    path: Path
    managed_root: Path
    sha256: str
    size_bytes: int
    contract: str
    manifest: Mapping
    role: str = 'matrix'


def _selected_attachment_sources(admitted, members):
    """Project exact registered role members into a displayed attachment group."""
    # source.N indices alone do not survive derived/repacked bindings.
    role_sources = {role['source'] for role in admitted.get('roles', ())}
    def identity(member):
        return tuple(member.get(key) for key in (
            'resource_id', 'record_sha256', 'source_path', 'source_sha256'))
    selected = {identity(member) for i, member in enumerate(
        (admitted.get('registered_input') or {}).get('members', ())) if f'source.{i}' in role_sources}
    return {f'source.{i}' for i, member in enumerate(members) if identity(member) in selected}


class InteractiveBoundaryError(ValueError):
    """A safe boundary error; the original typed exception remains its cause."""

    def __init__(self, code):
        self.error = ClientError(code, message('en', INTERACTIVE_ERROR_IDS[code]))
        super().__init__(self.error.message)


def _fail(code):
    return InteractiveBoundaryError(code)


def _identifier(value):
    if (type(value) is not str or not value.strip() or len(value) > 256
            or any(not c.isprintable() for c in value)):
        raise _fail('INTERACTIVE_INPUT_INVALID')
    return value


def _inputs(values):
    """Accept ordinary structured science inputs, never client binding objects."""
    try:
        frozen = freeze_json_mapping({} if values is None else values, 'execution_inputs')
        values = _serialize(frozen)
        if RESERVED_APPLICATION_INPUTS.intersection(values) or values.get('overwrite') is True:
            raise ValueError('Reserved application inputs.')
        def check(value):
            if isinstance(value, dict):
                if any(k in value for k in ('$ref', '$prior_output', 'authority_payload')):
                    raise ValueError('Internal binding input.')
                for child in value.values():
                    check(child)
            elif isinstance(value, list):
                for child in value:
                    check(child)
        check(values)
        return values
    except (ValueError, TypeError, RecursionError) as exc:
        raise _fail('INTERACTIVE_INPUT_INVALID') from exc


def _present(outcome, state=None, *, turn_id=None):
    """Store the displayed response, not a second copy of scientific evidence."""
    if outcome.presentation is not None:
        return outcome.presentation
    from .responses import conversation_language
    language = outcome.language
    text = outcome.text
    if state is not None and outcome.error and text == outcome.error.message and not outcome.scientific:
        locale = resolve_locale(conversation_language(state.interactions, through_turn=turn_id))
        description = localized_public_error(locale, outcome.error.code, text)
        if description is not None:
            language, text = locale, description
    clarification = None if outcome.clarification is None else asdict(outcome.clarification)
    scientific = None
    if outcome.scientific is not None:
        value = outcome.scientific
        targets = tuple(dict.fromkeys((c.source['revision_id'], c.source['output_locator']['name'], c.subject)
            for c in value.claims if 'output_locator' in c.source))
        interaction = None if state is None else next((i for i in state.interactions if i.turn_id == turn_id), None)
        admitted = None if interaction is None else interaction.admitted
        if admitted is not None and admitted.get('intent') in ('scientific', 'guidance'):
            # Topic attribution uses the admitted results even when a reply cites only part.
            selected = admitted['targets'] if admitted['intent'] == 'guidance' else (
                admitted[k] for k in ('target', 'comparison') if admitted.get(k) is not None)
            targets = tuple(dict.fromkeys((t['revision_id'], t['output_name'], t['subject']) for t in selected))
        if outcome.kind == 'execute' and state is not None:
            turn = state.turn(turn_id)
            revision = next(r for r in state.revisions if r.revision_id == turn.revision_id)
            grouped = {}
            for output in revision.outputs:
                grouped.setdefault((output.run_id, output.step_id, output.accepted_step_sha256), []).append(output)
            targets = tuple((revision.revision_id, min(outputs, key=lambda o: (o.name, o.output_key)).name, None)
                            for outputs in grouped.values())
        scientific = dict(support=value.support, limitations=value.limitations,
                          evidence_scope=value.evidence_scope,
                          availability=value.availability,
                          citations=[dict(claim_id=c.claim_id, field=c.field, source=public_citation_source(c.source)) for c in value.claims],
                          targets=[dict(revision_id=revision, output_name=output, subject=subject)
                                   for revision, output, subject in targets])
    guidance = None
    if outcome.guidance is not None:
        def ordinal(candidate, fallback):
            origin = None if state is None else next((i for i in state.interactions
                if i.turn_id == candidate.reference['origin_turn_id']), None)
            refs = () if origin is None else origin.guidance_candidates or ()
            return next((n + 1 for n, r in enumerate(refs)
                if r['candidate_id'] == candidate.reference['candidate_id']), fallback)
        guidance = dict(candidates=[dict(candidate_id=c.reference['candidate_id'],
            origin_turn_id=c.reference['origin_turn_id'], option=ordinal(c, n + 1),
            **(dict(base_revision_id=c.reference['base_revision_id'], readiness=_serialize(c.readiness))
               if 'base_revision_id' in c.reference else {}),
            capability=c.reference['capability'], text=c.explanation.explanation,
            support=c.explanation.support, limitations=c.explanation.limitations)
            for n, c in enumerate(outcome.guidance.candidates)],
            limitations=outcome.guidance.limitations)
    artifacts = outcome.artifacts
    status = 'answered' if outcome.kind == 'answer' and artifacts else outcome.status
    labels = None
    if clarification is not None and state is not None:
        from . import preparation_state as preparation
        item = next((i for i in state.interactions if i.turn_id == turn_id), None)
        current = preparation.current_requirement(preparation.observation(item)) if item else None
        if current is not None:
            locale = conversation_language(state.interactions, through_turn=turn_id)
            group = preparation.grouped_requirements(item)
            labels = (dict(items=[preparation.capture_labels(item, row, locale, state.revisions) for row in group])
                      if group else preparation.capture_labels(item, current, locale, state.revisions))
    return PresentedResponse(kind=outcome.kind, status=status, text=text,
                             clarification=clarification, preparation_labels=labels, scientific=scientific, guidance=guidance,
                             error=None if outcome.error is None else ClientError(outcome.error.code, outcome.error.message),
                             version=3 if artifacts else 2, artifacts=artifacts or None, language=language,
                             cluster_refinement=outcome.cluster_refinement,
                             visualization_options=outcome.visualization_options,
                             summary_refs=(outcome.scientific.summary_refs or None)
                             if scientific is not None and outcome.kind == 'execute' else None)


def _step_function(step, run):
    """Project an actual function identity, including not-yet-resolved plan steps."""
    selected = next((s.arguments for s in run.plan.steps if s.step_id == step.step_id), {}) if run.plan else {}
    resolved = step.resolved_arguments or {}
    # A fused unit's resolved arguments describe its entry operation, while
    # this row describes the terminal step in the scientific plan.
    if resolved.get('continuous_operations'):
        resolved = selected
    value = (step.result or {}).get('function_name') or resolved.get('function_name') or selected.get('function_name')
    return value if isinstance(value, str) else None


def _revision_methods(run, revision, annotation_facts):
    """Read methods for this Revision's own plan, including intermediate steps."""
    from agent.orchestration.prior_outputs import accepted_step_digest
    from agent.schemas.prior_output import PriorOutputRef
    from .dialogue_evidence import MAX_FACT_BYTES
    from .structured_parameters import operation_arguments

    def safe_fields(values):
        if not isinstance(values, Mapping):
            return {}
        return {key: _serialize(value) for key, value in values.items()
                if not _unsafe_fact_field(key) and not _unsafe_fact_value(value)
                and len(canonical(_serialize(value))) <= MAX_FACT_BYTES}

    def compact(key, value):
        return (key not in {'function_name', 'omitted_optional_arguments', 'output_storage',
                            'marker_reference_id', 'parameter_origin', 'require_asw',
                            'effective_native_parameters', 'agent_selected_parameters', 'graph_inputs',
                            'result_shapes', 'population', 'qc_population', 'qc_selection',
                            'grouping_summary', 'operation_overrides'}
                and not key.endswith(('_sha256', '_id'))
                and len(canonical(value)) <= 256)

    checkpoints = {step.step_id: step for step in run.steps}
    methods = []
    for planned in run.plan.steps:
        step = checkpoints[planned.step_id]
        result = step.result or {}
        operation = operation_arguments(step)
        arguments = safe_fields(operation)
        recorded = result.get('parameters', {})
        if not isinstance(recorded, Mapping):
            recorded = {}
        accepted = {**arguments, **safe_fields(operation.get('kwargs'))}
        accepted.pop('kwargs', None)
        native = recorded.get('effective_native_parameters', {})
        invocation = safe_fields(recorded.get('kwargs') or {})
        # Native receipts supply effective kwargs. For owners that publish
        # named settings directly, retain those settings beside native kwargs.
        effective = safe_fields(recorded)
        for key in ('kwargs', 'effective_native_parameters', 'parameter_selection'):
            effective.pop(key, None)
        effective.update(safe_fields(native))
        facts = annotation_facts.get(step.step_id, {})
        context = {key: result[key] for key in ('n_cells', 'n_features', 'n_peaks', 'n_branches',
                   'levels_reached', 'terminal_populations') if result.get(key) not in (None, 0)}
        population = recorded.get('population', {})
        context.update({key: population[key] for key in ('input_barcodes', 'output_barcodes') if key in population})
        if step.tool_name == 'annotate_scATAC_cell_types':
            reference = facts.get('identity_reference', {})
            interpretation = facts.get('interpretation_parameters', {})
            effective.update({key: reference[key] for key in ('species', 'tissue', 'tissue_context') if key in reference})
            if 'maximum_levels' in result:
                effective['maximum_levels'] = result['maximum_levels']
            context.update({key: interpretation[key] for key in ('method', 'activity_function') if key in interpretation})
            if 'version' in reference:
                context['marker_reference'] = reference['version']
            measurement = interpretation.get('measurement', {})
            if 'use_x' in measurement.get('effective_parameters', {}):
                context['activity_use_x'] = measurement['effective_parameters']['use_x']

        selection = recorded.get('parameter_selection') or {}
        if selection.get('strategy') == 'target_count':
            context.update({key: selection[key] for key in
                ('search_method', 'target_count', 'actual_count', 'trial_count')
                if selection.get(key) is not None})
            context['target_status'] = selection['status']
        origins = {selection.get('parameter'): selection.get('origin')}
        origins.update({key: 'agent_selected' for key in (recorded.get('agent_selected_parameters') or {})})
        if 'genome_size_origin' in recorded:
            origins['effective_genome_size'] = recorded['genome_size_origin']
            effective.pop('genome_size_origin', None)
        parameters = []
        for key in sorted(accepted.keys() | invocation.keys() | effective.keys()):
            value = effective[key] if key in effective else invocation[key] if key in invocation else accepted[key]
            if compact(key, value):
                row = dict(name=key, value=value, origin=origins.get(key) or (
                    'recorded_effective' if key in effective else 'recorded_invocation' if key in invocation
                    else 'accepted_argument'))
                if key in accepted and (key in effective or key in invocation):
                    if canonical(value) != canonical(accepted[key]):
                        if compact(key, accepted[key]):
                            row['accepted_argument'] = accepted[key]
                    elif key not in origins and key in effective:
                        row['origin'] = 'accepted_effective'
                parameters.append(row)

        provenance = dict(run_id=run.run_id, step_id=step.step_id,
            accepted_step_sha256=accepted_step_digest(step) if step.verification and step.verification.passed else None,
            dependencies=planned.depends_on,
            prior_outputs=[dict(argument=key, run_id=value.binding.run_id, step_id=value.binding.step_id,
                output_key=value.output_key, accepted_step_sha256=value.binding.accepted_step_sha256)
                for key, value in planned.arguments.items() if isinstance(value, PriorOutputRef)],
            outputs=[asdict(o) for o in revision.outputs if (o.run_id, o.step_id) == (run.run_id, step.step_id)],
            arguments=arguments, parameters=safe_fields(recorded),
            **safe_fields({key: result[key] for key in ('manifest_sha256', 'execution_unit', 'source_identity',
                'software_versions', 'result_slots') if key in result}))
        methods.append(dict(step_id=step.step_id, parameters=parameters, context=safe_fields(context),
                            provenance=provenance))
    return tuple(methods)


def _executing_unit_steps(run):
    """Read the native worker's current operation without changing Run checkpoints."""
    from agent.orchestration.executor import PlanExecutor
    from agent.schemas.orchestration import StepStatus, TraceEventType
    from agent.tools._file_identity import read_json, snapshot
    from agent.tools.analysis.native_matrix import operation_progress_path

    planned = {step.step_id: step for step in run.plan.steps} if run.plan else {}
    executing = {}
    for step in run.steps:
        args = step.resolved_arguments or {}
        if step.status is not StepStatus.RUNNING or not args.get('continuous_operations'):
            continue
        try:
            unit = PlanExecutor.recorded_unit(planned, step)
            if len(unit) < 2 or unit[-1].step_id != step.step_id:
                continue
            executing[step.step_id] = False  # The checkpoint belongs to the whole unit.
            path = operation_progress_path(args['output_dir'])
            started = step.started_at
            if step.attempt_count > 1:
                started = next((event.timestamp for event in reversed(run.trace)
                    if event.event_type is TraceEventType.STEP_EXECUTION and event.step_id == step.step_id
                    and event.attempt == step.attempt_count and 'argument_fingerprint' in event.details), None)
            if started is None or snapshot(path)[3] < datetime.fromisoformat(started).timestamp() * 10**9:
                continue
            progress = read_json(path)
            names = [member.arguments.get('function_name') for member in unit]
            index = progress['index']
            if (progress['status'] == 'running' and type(index) is int and 0 <= index < len(names)
                    and isinstance(names[index], str)
                    and progress['function_name'] == names[index]
                    and [row['function_name'] for row in progress['completed']] == names[:index]):
                executing[unit[index].step_id] = True
        except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError):
            # The worker may be loading input, finishing, or between attempts.
            continue
    return executing


def _request_origin(interaction, by_id):
    from .dialogue_execution import _received_origin
    confirmation = (interaction.admitted or {}).get('cluster_confirmation')
    if confirmation is not None:
        interaction = by_id[confirmation['origin_turn_id']]
    return _received_origin(interaction, by_id).turn_id


def _request_contributors(state, interaction, turn, response, status):
    """Read the completed request through existing continuation links."""
    if status not in {'succeeded', 'activated', 'stale', 'answered'} or (
            response is not None and (response.kind == 'clarify' or response.cluster_refinement)):
        return None, ()
    admitted = {} if interaction is None else interaction.admitted or {}
    continuation = admitted.get('visualization_continuation')
    revisions = {r.turn_id: r for r in state.revisions}
    revision = revisions.get(turn.turn_id) if turn is not None else None
    if continuation is not None:
        revision = revisions.get(continuation['source_turn_id'])
    if interaction is None:
        return turn.turn_id, (revision,) if revision else ()
    by_id = {i.turn_id: i for i in state.interactions}

    origin = _request_origin(interaction, by_id)
    before = state.interactions[:state.interactions.index(interaction)]
    after = state.interactions[len(before) + 1:]
    if any(i.status in {'submitted', 'answered', 'clarification', 'admitted'}
           and _request_origin(i, by_id) == origin for i in after):
        return None, ()
    contributions = tuple(revisions[i.turn_id] for i in before
        if i.turn_id in revisions and _request_origin(i, by_id) == origin)
    if revision is not None and revision not in contributions:
        contributions += (revision,)
    return origin, contributions


def _result_actions(sessions, state, contributors, response):
    if not contributors:
        discussed = {t['revision_id'] for t in ((response.scientific or {}).get('targets', ())
                     if response else ())}
        return {'details': next(iter(discussed))} if len(discussed) == 1 else None
    actions = {'details': contributors[-1].revision_id}
    from agent.orchestration.prior_outputs import optional_binding_for_locator, qualified_dependencies_for_locator
    from .structured_parameters import result_parameters
    app = sessions._application
    for candidate in reversed(contributors):
        if 'continue' not in actions:
            try:
                if any(optional_binding_for_locator(o, app.run_store, app.registry)
                       or qualified_dependencies_for_locator(o, app.run_store, app.registry)
                       for o in candidate.outputs if o.run_id == candidate.run_id):
                    actions['continue'] = candidate.revision_id
            except (ValueError, RuntimeError, OSError):
                pass
        if 'adjust' not in actions:
            try:
                editor = result_parameters(sessions, state.session_id, candidate.revision_id)
                if any(p['editable'] and not p.get('presentation_alias')
                       for step in editor['steps'] for p in step['parameters']):
                    actions['adjust'] = candidate.revision_id
            except (ValueError, RuntimeError, OSError):
                pass
    return actions


def _step_implementation(step, registry, run):
    """Optional display identities from the existing native catalog and model binding."""
    fields = {'function_name': _step_function(step, run)}
    try:
        spec = registry.get(step.tool_name)
    except UnknownToolError:
        return fields
    native = spec.native_functions
    if native is not None:
        return dict(fields, package_name=native.package)
    if spec.implementation_package is not None:
        return {'package_name': spec.implementation_package, 'function_name': None}

    from agent.tools.analysis import cell_representation as representation
    from agent.tools.analysis import species_model

    if step.tool_name in species_model.MODELS:
        return dict(fields, model_name='EpiZooX')
    if step.tool_name in representation.KINDS:
        arguments = step.resolved_arguments or {}
        method = (step.result or {}).get('method') or arguments.get('method')
        if arguments.get('model_type') == 'epizoo_cancer':
            return dict(fields, model_name='EpiZooCancer')
        if method == 'epiagent':
            return dict(fields, model_name='EpiAgent')
        if method == 'epizoo':
            return dict(fields, model_name='EpiZoo')
    return fields


def _step_parameters(run, registry, interaction, interactions):
    """Compact, labeled scalar settings with an exact step and value owner."""
    from .structured_parameters import matches, parameter_projection, preparation_parameter_values
    summaries = {}
    if not run.plan:
        return summaries
    steps = {s.step_id: s for s in run.steps}
    for step in run.steps:
        parameters = (step.result or {}).get('parameters')
        selection = parameters.get('parameter_selection') if isinstance(parameters, Mapping) else None
        if isinstance(selection, Mapping) and selection.get('origin') in ('automatic', 'explicit'):
            label = {'resolution': 'clustering.selectedResolution', 'num_clusters': 'clustering.fixedCount'}.get(
                selection.get('parameter'))
            if label and type(selection.get('selected_value')) in (int, float):
                summaries[step.step_id] = {label: selection['selected_value']}
    admitted = interaction and interaction.admitted
    if not admitted or 'inputs' not in admitted:
        return summaries
    try:
        rows = parameter_projection(admitted, interactions, registry, interaction=interaction)
        for row in (*rows, *preparation_parameter_values(interaction, interactions, registry)):
            key, value = row['argument'], row['value']
            if type(value) not in (bool, int, float):
                continue
            tool = registry.get(row['tool'])
            spec = tool.required_arguments.get(key) or tool.optional_arguments.get(key)
            if not spec or not spec.planning or not spec.planning.operand_message:
                continue
            selected = matches(run.plan, row, registry, admitted)
            if len(selected) != 1 or selected[0].step_id not in steps:
                continue
            step = steps[selected[0].step_id]
            actual = step.resolved_arguments.get(key)
            if type(actual) is type(value) and actual == value:
                summaries.setdefault(step.step_id, {})[spec.planning.operand_message] = value
    except (ValueError, KeyError, UnknownToolError):
        # Historical runs may lack current declaration metadata.
        pass
    return summaries


def _step_views(store, registry, run, *, running=False, processing=None, interaction=None, interactions=()):
    from agent.orchestration.annotation_runs import progress_view
    from agent.tools.training_progress import ot_summary, step_fields
    summaries = _step_parameters(run, registry, interaction, interactions)
    executing = _executing_unit_steps(run) if running and processing is not False else {}
    now = datetime.now(timezone.utc)
    return tuple(StepView(s.step_id, s.tool_name, s.status.value, s.attempt_count,
        parameter_summary=summaries.get(s.step_id),
        error_message=public_error_message(s.error) if s.error else None, ot_summary=ot_summary(run, s),
        error_code=s.error.code if s.error else None,
        annotation_progress=progress_view(store, run, s.step_id) if s.tool_name == 'annotate_scATAC_cell_types' else None,
        executing=executing.get(s.step_id),
        elapsed_seconds=max(0, int((now - datetime.fromisoformat(s.started_at)).total_seconds()))
            if running and processing is not False and s.status.value == 'RUNNING' and s.started_at else None,
        **_step_implementation(s, registry, run),
        **(step_fields(run, s) if processing is not False else {})) for s in run.steps)


def _request_steps(store, registry, state, contributors, interaction, response, own_run, own_steps):
    """Order exact run checkpoints and committed presentation receipts."""
    by_turn = {r.turn_id: r for r in contributors}
    final_turn = interaction.turn_id if interaction else None
    rows = []
    for turn_id in dict.fromkeys((*by_turn, final_turn)):
        presenter = interaction if turn_id == final_turn else next(
            (i for i in state.interactions if i.turn_id == turn_id), None)
        revision = by_turn.get(turn_id)
        if revision is not None:
            try:
                steps = own_steps if revision.run_id == own_run else _step_views(
                    store, registry, store.load(revision.run_id), interaction=presenter, interactions=state.interactions)
            except RunNotFoundError:
                steps = ()
            rows.extend(replace(step, run_id=revision.run_id) for step in steps)
        saved = response if turn_id == final_turn else presenter.presentation if presenter else None
        pins = (saved.artifacts if isinstance(saved, PresentedResponse) else (saved or {}).get('artifacts')) or ()
        if pins:
            admitted = (presenter.admitted or {}) if presenter is not None else {}
            independent = revision is None and (admitted.get('visualization') or admitted.get('visualization_continuation'))
            operation = 'visualize_scientific_results' if independent else 'deliver_scientific_figures'
            rows.append(StepView(pins[0]['figure_id'], operation, 'SUCCEEDED', 1,
                                 presentation_turn_id=turn_id))
    return tuple(rows) or None


def _conversation_title(state, turns):
    """Summarize recorded task and source labels for the browser index."""
    from agent.locales import message, task_message
    from .responses import conversation_language
    language = conversation_language(state.interactions)
    first = next((i for i in state.interactions if i.utterance.strip()), None)
    task = next((t for t in turns if t.steps and t.revision_id), None)
    operations = []
    if task is not None:
        tools = {step.tool_name for step in task.steps}
        methods = {(step.function_name or '').rsplit('.', 1)[-1] for step in task.steps}
        if 'annotate_scATAC_cell_types' in tools:
            operations.append(message(language, 'editor.cellTypeAnnotation'))
        if any('differential_accessibility' in tool for tool in tools):
            operations.append(message(language, 'task.differentialAccessibility'))
        clustered = bool(methods & {'leiden', 'louvain', 'kmeans', 'hierarchical', 'dbscan'})
        if 'umap' in methods:
            operations.append(message(language, 'task.clusteringUmap') if clustered else 'UMAP')
        elif clustered:
            operations.append(message(language, 'task.clustering'))
        if not operations:
            operations.extend(dict.fromkeys(task_message(language, step.tool_name) for step in task.steps))
    submission = {} if first is None else first.submission or {}
    used = () if task is None else tuple(a for a in task.attachments if a['use'] == 'consumed')
    sources = used or submission.get('attachments') or (submission.get('registered_input') or {}).get('members', ())
    if operations and len(sources) == 1:
        source = ' '.join(sources[0]['label'].split())
        if source:
            operations.insert(0, source if len(source) <= 32 else source[:31].rstrip() + '…')
    description = ' · '.join(operations[:2])
    if not description and first is not None:
        description = ' '.join(first.utterance.split())
    if not description and state.revisions and state.revisions[0].outputs:
        description = ' '.join(state.revisions[0].outputs[0].name.split())
    return (description if len(description) <= 80 else description[:79].rstrip() + '…') or None


class InteractiveAgentApplication:
    """Plain Python interactive boundary with exact operator-admitted profiles.

    Each new turn constructs its own configured application/client bundle. Reads
    and completed retries require no provider client. Scientific recovery remains
    explicit and uses the existing planner-free application API.
    """

    def __init__(self, workspace_root, *, model_profiles, default_profile_id,
                 planning_model_factory_registry=None, display_labels=None,
                 registry=None, executor=None, planning_wire_mode=None,
                 recovery_planning_profile=None, planning_recovery_policy=None,
                 approved_source_roots=(), scientific_resource_root=None):
        self._factory = (build_default_planning_model_factory_registry()
                         if planning_model_factory_registry is None else planning_model_factory_registry)
        if (not isinstance(self._factory, PlanningModelFactoryRegistry)
                or planning_wire_mode is not None and not isinstance(planning_wire_mode, PlanningWireMode)
                or recovery_planning_profile is not None and not isinstance(recovery_planning_profile, PlanningModelProfile)
                or planning_recovery_policy is not None and not isinstance(planning_recovery_policy, PlanningRecoveryPolicy)):
            raise _fail('INTERACTIVE_MODEL_UNAVAILABLE')
        if not isinstance(model_profiles, tuple) or not all(isinstance(p, PlanningModelProfile) for p in model_profiles):
            raise _fail('INTERACTIVE_MODEL_UNAVAILABLE')
        self._profiles = MappingProxyType({p.profile_id: p for p in model_profiles})
        if len(self._profiles) != len(model_profiles):
            raise _fail('INTERACTIVE_MODEL_UNAVAILABLE')
        self._default = default_profile_id
        self._labels = MappingProxyType(dict(display_labels or {}))
        self._config = dict(registry=registry, executor=executor)
        self._planning = dict(planning_wire_mode=planning_wire_mode,
            recovery_planning_profile=recovery_planning_profile,
            planning_recovery_policy=planning_recovery_policy)
        if model_profiles or default_profile_id is not None:
            self._profile(default_profile_id)
        try:
            self._application = ResearchAgentApplication(workspace_root, **self._config)
        except (ValueError, RuntimeError, OSError) as exc:
            raise _fail('INTERACTIVE_APPLICATION_FAILED') from exc
        self._config = dict(registry=self._application.registry, executor=self._application.runtime.executor)
        self.resources = LocalResourceAdmission(self._application._workspace,
            approved_source_roots=approved_source_roots, registry=self._application.registry,
            scientific_resource_root=scientific_resource_root)
        from .matrix_delivery import MatrixDownloadPreparer
        self._matrix_downloads = MatrixDownloadPreparer(registry=self._application.registry)

    def _profile(self, profile_id):
        profile = self._profiles.get(profile_id) if type(profile_id) is str else None
        if (profile is None or not profile.enabled or not profile.supports_structured_output
                or profile.provider_id not in self._factory.provider_ids):
            raise _fail('INTERACTIVE_MODEL_UNAVAILABLE')
        return profile

    def model_choices(self):
        return tuple(ModelChoice(p.profile_id, self._labels.get(p.profile_id, p.model_id),
                     p.profile_id == self._default, p.provider_id, p.model_id,
                     reasoning_efforts=p.reasoning_efforts or None,
                     default_reasoning_effort=p.default_reasoning_effort)
                     for p in self._profiles.values() if p.enabled and p.supports_structured_output
                     and p.provider_id in self._factory.provider_ids)

    def _load(self, session_id, *, distinguish_missing=False):
        _identifier(session_id)
        from .session_store import SessionNotFoundError
        try:
            return self._application.sessions.load(session_id)
        except SessionNotFoundError as exc:
            raise _fail('INTERACTIVE_SESSION_NOT_FOUND' if distinguish_missing else 'INTERACTIVE_SESSION_INVALID') from exc
        except (SessionError, ValueError, RuntimeError, OSError) as exc:
            raise _fail('INTERACTIVE_SESSION_INVALID') from exc

    def reference_prerequisite(self, session_id):
        from .reference_supplementation import public_pending
        return public_pending(self, session_id)

    def qualify_reference(self, uploads, session_id, **binding):
        from .reference_supplementation import qualify, ReferenceSupplementError
        if uploads.resources is not self.resources:
            raise ValueError("Reference uploads must use this deployment resource owner.")
        try:
            return qualify(self, uploads, session_id, **binding)
        except ReferenceSupplementError:
            raise
        except (ValueError, OSError) as exc:
            raise ReferenceSupplementError("Reference qualification failed. Check the FASTA, optional FAI, and exact feature contigs and coordinates.") from exc

    def private_references(self, session_id):
        self._load(session_id)
        from .reference_supplementation import _records
        return dict(enabled=self.resources.library is not None, choices=[
            dict(resource_id=r.resource_id, label=r.label) for r in _records(self.resources)
            if r.input_type in ('scientific_reference', 'genome_reference', 'regulatory_reference')
            and (r.session_id == session_id or (
                r.reference_qualification.get('scope') == 'session'
                and r.reference_qualification.get('session_id') == session_id))])

    def share_reference(self, session_id, resource_id, *, shared_use):
        self._load(session_id)
        from .shared_resources import install_private
        entry = install_private(self.resources, session_id, resource_id, shared_use=shared_use)
        return dict(resource_id=entry['id'], label=entry['label'], sharing_scope='shared_library')

    def create_session(self, session_id):
        _identifier(session_id)
        try:
            self._application.sessions.create(session_id)
        except SessionConflictError as exc:
            raise _fail('INTERACTIVE_TURN_CONFLICT') from exc
        except (SessionError, ValueError, RuntimeError, OSError) as exc:
            raise _fail('INTERACTIVE_SESSION_INVALID') from exc
        return self.reopen_session(session_id)

    def reopen_session(self, session_id, *, limit=100, before_turn_id=None):
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise _fail('INTERACTIVE_INPUT_INVALID')
        _identifier(session_id)
        if session_id in {'.', '..'} or '/' in session_id or '\\' in session_id:
            raise _fail('INTERACTIVE_SESSION_INVALID')
        state = self._load(session_id, distinguish_missing=True)
        try:
            selected = state.revisions[-limit:]
            if state.active_revision_id is not None and not any(
                    r.revision_id == state.active_revision_id for r in selected):
                active = next(r for r in state.revisions if r.revision_id == state.active_revision_id)
                selected = (active,) + selected[-(limit - 1):] if limit > 1 else (active,)
            positions = {r.revision_id: index for index, r in enumerate(state.revisions, 1)}
            revisions = tuple(RevisionView(r.revision_id, r.parent_revision_id, r.turn_id,
                r.revision_id == state.active_revision_id, tuple(o.name for o in r.outputs),
                number=positions[r.revision_id]) for r in selected)
            interaction_ids = [i.turn_id for i in state.interactions]
            # Legacy metadata has no conversation chronology. Keep it separate
            # at the front so bounded display history retains recent captures.
            ids = [t.turn_id for t in state.turns if t.turn_id not in interaction_ids] + interaction_ids
            if before_turn_id is not None:
                _identifier(before_turn_id)
                if before_turn_id not in ids:
                    raise _fail('INTERACTIVE_REFERENCE_INVALID')
                ids = ids[:ids.index(before_turn_id)]
            turns = tuple(self._view(state, key) for key in ids[-limit:])
            latest = self._load(session_id)
            if (latest.generation, latest.active_revision_id, latest.revisions) != (
                    state.generation, state.active_revision_id, state.revisions):
                # A turn projection may observe acceptance while checking its
                # publisher. Keep the enclosing revision list and generation
                # from that same accepted Session snapshot.
                return self.reopen_session(session_id, limit=limit, before_turn_id=before_turn_id)
            from .preparation_state import capture_intake
            pending = capture_intake(state.interactions, state.generation, state.active_revision_id, {})
            earliest = state.revisions[0].turn_id if state.revisions else None
            title_turns = turns
            if earliest is not None and not any(t.turn_id == earliest for t in turns):
                title_turns = (self._view(state, earliest), *turns)
            from .responses import conversation_language
            return SessionView(state.session_id, state.generation, state.active_revision_id,
                revisions, turns, len(ids) > limit,
                active_preparation_turn_id=None if pending is None else pending['binding_turn_id'],
                conversation_title=_conversation_title(state, title_turns),
                language=conversation_language(latest.interactions))
        except InteractiveBoundaryError:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            raise _fail('INTERACTIVE_SESSION_INVALID') from exc

    def revision(self, session_id, revision_id):
        """Project one exact accepted revision, never reconstruct its science."""
        _identifier(revision_id)
        state = self._load(session_id)
        revision = next((r for r in state.revisions if r.revision_id == revision_id), None)
        if revision is None:
            raise _fail('INTERACTIVE_REFERENCE_INVALID')
        try:
            self._application.sessions._validate_revision(revision)
            turn = state.turn(revision.turn_id)
            view = self._view(state, revision.turn_id)
            try:
                scientific_artifacts = self.scientific_artifact_handles(session_id, revision_id)
            except InteractiveBoundaryError as exc:
                if exc.error.code != 'INTERACTIVE_SCIENTIFIC_ARTIFACT_UNAVAILABLE':
                    raise
                # Download ineligibility never removes the existing scientific
                # result, evidence or presentation details.
                scientific_artifacts = ()
            from .turn_context import revision_results
            from agent.report.analysis_report import _TOOL_TITLES
            from .responses import conversation_language
            language = conversation_language(state.interactions)
            groups, annotation_facts, remaining = [], {}, MAX_RESULT_VIEW_BYTES
            for group in revision_results(self._application.sessions, state, revision):
                source = group['canonical']
                evidence = self.evidence(session_id, revision_id, source['output_name']).to_dict()
                size = len(canonical(evidence))
                included = size <= remaining
                if included:
                    remaining -= size
                groups.append(dict(handle=group['handle'], tool=group['tool'],
                    label=_TOOL_TITLES.get(group['tool'], group['tool']),
                    canonical_output=source['output_name'],
                    outputs=[dict(name=o.name, field=o.output_key) for o in revision.outputs
                             if o.name in {m['output_name'] for m in group['members']}],
                    parameters=group['parameters'], derived_from=group['derived_from'],
                    evidence=evidence if included else None))
                if group['tool'] == 'annotate_scATAC_cell_types':
                    facts = {f['field']: f['value'] for f in evidence['facts'] if f['status'] == 'available'}
                    locator = next(o for o in revision.outputs if o.name == source['output_name'])
                    if locator.run_id == revision.run_id:
                        annotation_facts[locator.step_id] = facts
                    from agent.report.analysis_report import render_annotation_facts
                    if included:
                        from agent.locales import resolve_locale
                        report_language = 'zh' if resolve_locale(language) == 'zh-CN' else 'en'
                        groups[-1]['factual_report'] = render_annotation_facts(facts, language=report_language)
            from .result_summary import contributing_outcomes, revision_summary
            retained = {o.name for o in turn.retained_outputs}
            by_id = {i.turn_id: i for i in state.interactions}
            contributing_runs = {revision.run_id}
            if turn.turn_id in by_id:
                origin = _request_origin(by_id[turn.turn_id], by_id)
                contributing_runs.update(r.run_id for r in state.revisions[:state.revisions.index(revision)]
                    if r.turn_id in by_id and _request_origin(by_id[r.turn_id], by_id) == origin)
            dependencies = contributing_outcomes(self._application.sessions, state, revision,
                [g['canonical_output'] for g in groups if g['canonical_output'] not in retained], contributing_runs)
            summary = revision_summary(groups + dependencies, retained,
                () if view.response is None else view.response.summary_refs or ())
            run = self._application.run_store.load(revision.run_id)
            artifacts = self.artifact_handles(session_id, revision_id)
            if view.response is not None and view.response.artifacts:
                try:
                    # Keep the saved Interaction as the byte owner while making
                    # its verified figures visible on the result it published.
                    artifacts += self.presentation_artifact_handles(session_id, revision.turn_id)
                except InteractiveBoundaryError as exc:
                    if exc.error.code != 'INTERACTIVE_ARTIFACT_UNAVAILABLE':
                        raise
            # The accepted scientific Revision remains successful independently
            # of its originating conversation's response publication status.
            return RevisionView(revision.revision_id, revision.parent_revision_id, revision.turn_id,
                revision.revision_id == state.active_revision_id, tuple(o.name for o in revision.outputs),
                run_id=revision.run_id, base_generation=turn.base_generation, session_generation=state.generation,
                status='succeeded', retained_outputs=tuple(o.name for o in turn.retained_outputs),
                result=view.response, steps=view.steps, artifacts=artifacts,
                evidence_outputs=tuple(o.name for o in revision.outputs),
                scientific_artifacts=scientific_artifacts, result_groups=tuple(groups), language=language,
                summary=tuple(summary),
                methods=_revision_methods(run, revision, annotation_facts))
        except InteractiveBoundaryError:
            raise
        except (SessionError, ValueError, RuntimeError, OSError) as exc:
            raise _fail('INTERACTIVE_REFERENCE_INVALID') from exc

    def activate_revision(self, session_id, turn_id, revision_id, *, expected_generation):
        """Expose existing generation-checked navigation; record no new science."""
        _identifier(turn_id)
        _identifier(revision_id)
        if type(expected_generation) is not int or expected_generation < 0:
            raise _fail('INTERACTIVE_INPUT_INVALID')
        self._load(session_id)
        sessions = self._application.sessions
        try:
            with sessions.processing_lease(session_id, turn_id):
                state = self._load(session_id)
                if any(i.turn_id == turn_id for i in state.interactions):
                    raise _fail('INTERACTIVE_TURN_CONFLICT')
                try:
                    sessions.switch(session_id, turn_id, revision_id, expected_generation=expected_generation)
                except SessionConflictError as exc:
                    latest = self._load(session_id)
                    existing = any(t.turn_id == turn_id for t in latest.turns)
                    code = ('INTERACTIVE_GENERATION_CONFLICT' if not existing
                            and latest.generation != expected_generation else 'INTERACTIVE_TURN_CONFLICT')
                    raise _fail(code) from exc
                return self.reopen_session(session_id)
        except InteractiveBoundaryError:
            raise
        except SessionConflictError as exc:
            raise _fail('INTERACTIVE_OPERATION_ACTIVE') from exc
        except (SessionError, ValueError, RuntimeError, OSError) as exc:
            raise _fail('INTERACTIVE_REFERENCE_INVALID') from exc

    def sequence_image(self, session_id, revision_id, output_name, view_id, alignment):
        from .sequence_result_details import image

        self._load(session_id)
        try:
            return image(self._application.sessions, session_id, revision_id, output_name, view_id, alignment)
        except (ValueError, RuntimeError, KeyError, OSError, TypeError) as exc:
            raise _fail('INTERACTIVE_ARTIFACT_UNAVAILABLE') from exc

    def evidence(self, session_id, revision_id, output_name, *, fields=None,
                 detail_section=None, subject=None, limit=8, candidate=None,
                 field=None, other_field=None, offset=0, comparison=None, comparison_output_name=None):
        """Read the existing accepted evidence/detail owner through a safe view."""
        _identifier(revision_id)
        _identifier(output_name)
        state = self._load(session_id)
        from .dialogue_evidence import DetailRequest, DialogueEvidence
        try:
            if comparison_output_name is not None:
                if comparison is not None:
                    raise ValueError('Select one comparison source.')
                revision = next(r for r in state.revisions if r.revision_id == revision_id)
                output = next(o for o in revision.outputs if o.name == comparison_output_name)
                comparison = dict(revision_id=revision_id, output_name=output.name,
                                  accepted_step_sha256=output.accepted_step_sha256, subject=None)
            if detail_section is None and (subject is not None or candidate is not None or limit != 8
                    or field is not None or other_field is not None or offset or comparison is not None):
                raise ValueError('Detail operands require an explicit section.')
            detail = (None if detail_section is None else DetailRequest(detail_section, subject, limit, candidate,
                field, other_field, offset, comparison))
            original = self._application.sessions.evidence(session_id, revision_id, output_name,
                fields=fields, detail=detail)
            values = {f.name: getattr(original, f.name) for f in dataclass_fields(DialogueEvidence)}
            omitted = False
            for name in ('facts', 'coverage', 'detail'):
                safe = []
                for fact in values[name]:
                    if fact.status == 'available' and (_unsafe_fact_field(fact.field)
                            or _unsafe_fact_value(fact.value)):
                        fact = replace(fact, status='omitted', value=None, reason='client_safe_content_omitted')
                        omitted = True
                    safe.append(fact)
                values[name] = tuple(safe)
            if omitted:
                values['limitations'] += ('Path or private configuration fields are explicitly omitted from this client view.',)
            from .dialogue_evidence import detail_sections
            from .dialogue_evidence import field_semantics
            labels = {}
            if original.source is not None:
                for name in ('facts', 'coverage', 'detail'):
                    for fact in values[name]:
                        semantics = field_semantics(self._application.registry, original.source.tool_name, fact.field)
                        if 'label' in semantics:
                            labels[fact.field] = semantics['label']
            return EvidenceView(**values, supported_details=() if original.source is None
                else detail_sections(original.source.tool_name), field_labels=labels)
        except (ValueError, TypeError, RecursionError, StopIteration) as exc:
            raise _fail('INTERACTIVE_INPUT_INVALID') from exc

    def _attachment_records(self, session_id, attachment_ids, registered_input=None):
        """Resolve source identities only; this grants no scientific role or authority."""
        if (type(attachment_ids) not in (tuple, list) or len(attachment_ids) > 16
                or any(type(value) is not str for value in attachment_ids)
                or len(set(attachment_ids)) != len(attachment_ids)):
            raise _fail('INTERACTIVE_INPUT_INVALID')
        selected = (() if registered_input is None else
                    tuple(m['resource_id'] for m in registered_input.members)
                    if isinstance(registered_input, (RegisteredInputGroup, RegisteredInputCollection))
                    else (registered_input.resource_id,))
        records = []
        for resource_id in dict.fromkeys((*attachment_ids, *selected)):
            record = self.resources.load(resource_id)
            scope = getattr(record, 'session_id', None)
            if scope is not None and scope != session_id:
                raise _fail('INTERACTIVE_REFERENCE_INVALID')
            if resource_id in attachment_ids:
                if scope != session_id:
                    raise _fail('INTERACTIVE_REFERENCE_INVALID')
                records.append(dict(resource_id=record.resource_id, record_sha256=record.record_sha256,
                    label=record.label, input_type=record.input_type,
                    use='offered_for_analysis' if resource_id in selected and not (
                        isinstance(registered_input, RegisteredInputGroup) and registered_input.attachment_candidates) else 'staged'))
        return records

    def _submission(self, profile, generation, inputs, predecessor, registered_input=None):
        submission = dict(profile_id=profile.profile_id,
            configuration_sha256=digest(dict(profile=profile.to_dict(),
                wire_mode=None if self._planning['planning_wire_mode'] is None else self._planning['planning_wire_mode'].value,
                recovery_profile=None if self._planning['recovery_planning_profile'] is None else self._planning['recovery_planning_profile'].to_dict(),
                recovery_policy=None if self._planning['planning_recovery_policy'] is None else self._planning['planning_recovery_policy'].to_dict())),
            expected_generation=generation, execution_inputs=inputs, predecessor_turn_id=predecessor)
        if registered_input is not None:
            submission['registered_input'] = registered_input.attribution()
        if profile.reasoning_effort is not None:
            submission['reasoning_effort'] = profile.reasoning_effort
        return submission

    @staticmethod
    def _duplicate(state, turn_id, utterance, submission):
        existing = next((i for i in state.interactions if i.turn_id == turn_id), None)
        if existing is not None:
            if existing.utterance != utterance or _serialize(existing.submission) != submission:
                raise _fail('INTERACTIVE_TURN_CONFLICT')
            return True
        if any(t.turn_id == turn_id for t in state.turns):
            raise _fail('INTERACTIVE_TURN_CONFLICT')
        return False

    def _checked_submission(self, session_id, turn_id, utterance, *, expected_generation,
                            execution_inputs=None, predecessor_turn_id=None, profile_id=None, reasoning_effort=None,
                            registered_input=None, attachment_ids=(), clarification_choice=None, parameter_overrides=(), candidate_selection=None, selected_results=(), rerun_revision_id=None, resume_task_id=None):
        _identifier(turn_id)
        if (type(expected_generation) is not int or expected_generation < 0
                or type(utterance) is not str or (not utterance.strip() and not resume_task_id and not rerun_revision_id and not parameter_overrides and not clarification_choice) or len(utterance) > 4096):
            raise _fail('INTERACTIVE_INPUT_INVALID')
        if predecessor_turn_id is not None:
            _identifier(predecessor_turn_id)
        state = self._load(session_id)
        existing = next((i for i in state.interactions if i.turn_id == turn_id), None)
        captured = None if existing is None else (existing.submission or {}).get('profile_id')
        profile = self._profile(profile_id if profile_id is not None else captured or self._default)
        if reasoning_effort is not None:
            if reasoning_effort not in profile.reasoning_efforts:
                raise _fail('INTERACTIVE_INPUT_INVALID')
            profile = replace(profile, reasoning_effort=reasoning_effort)
        if registered_input is not None:
            if execution_inputs is not None or type(registered_input) not in (RegisteredInput, RegisteredInputCollection, RegisteredInputGroup):
                raise ResourceAdmissionError('LOCAL_RESOURCE_BINDING_INVALID')
            execution_inputs = registered_input.execution_inputs
        # Attachment capture is a candidate offer, never a format or role inference.
        # Explicit operator/scientific selections retain their existing binding.
        self._attachment_records(session_id, attachment_ids, registered_input)
        if attachment_ids and registered_input is None and not execution_inputs:
            registered_input = self.resources.compose_group(attachment_ids,
                attachment_candidates=True, verify_source=False)
            execution_inputs = registered_input.execution_inputs
        inputs = _inputs(execution_inputs)
        submission = self._submission(profile, expected_generation, inputs, predecessor_turn_id, registered_input)
        if clarification_choice is not None:
            if not isinstance(clarification_choice, Mapping):
                raise _fail('INTERACTIVE_INPUT_INVALID')
            if set(clarification_choice) == {'question_turn_id', 'handles'}:
                handles = clarification_choice['handles']
                if not isinstance(handles, (tuple, list)) or len(handles) < 2 or utterance:
                    raise _fail('INTERACTIVE_INPUT_INVALID')
            elif set(clarification_choice) == {'question_turn_id', 'handle'}:
                handles = (clarification_choice['handle'],)
            else:
                raise _fail('INTERACTIVE_INPUT_INVALID')
            _identifier(clarification_choice['question_turn_id'])
            for value in handles:
                _identifier(value)
            submission['clarification_choice'] = dict(clarification_choice)

        from .structured_parameters import declarations
        try:
            settings = declarations(parameter_overrides, self._application.registry)
        except (ValueError, TypeError, KeyError) as exc:
            raise _fail('INTERACTIVE_INPUT_INVALID') from exc
        if resume_task_id is not None:
            _identifier(resume_task_id)
            if utterance or candidate_selection or clarification_choice or selected_results or rerun_revision_id or inputs:
                raise _fail('INTERACTIVE_INPUT_INVALID')
            submission['resume_task_id'] = resume_task_id
        if rerun_revision_id is not None:
            _identifier(rerun_revision_id)
            if utterance or not settings or candidate_selection or clarification_choice or selected_results or attachment_ids or registered_input or inputs:
                raise _fail('INTERACTIVE_INPUT_INVALID')
            submission['rerun_revision_id'] = rerun_revision_id
        if settings:
            from dataclasses import asdict
            submission['parameter_overrides'] = [asdict(d) for d in settings]
        if candidate_selection is not None:
            if clarification_choice is not None:
                raise _fail('INTERACTIVE_INPUT_INVALID')
            if not isinstance(candidate_selection, Mapping) or set(candidate_selection) != {'origin_turn_id', 'candidate_id'}:
                raise _fail('INTERACTIVE_INPUT_INVALID')
            for value in candidate_selection.values():
                _identifier(value)
            submission['candidate_selection'] = dict(candidate_selection)
        if selected_results:
            if len(selected_results) > 32 or any(not isinstance(row, Mapping) or set(row) != {'revision_id', 'output_name', 'accepted_step_sha256'} for row in selected_results):
                raise _fail('INTERACTIVE_INPUT_INVALID')
            submission['selected_results'] = _serialize(list(selected_results))
        attachments = self._attachment_records(session_id, attachment_ids, registered_input)
        if attachments:
            submission['attachments'] = attachments
        try:
            if submission_payload_size(submission) > 65536:
                raise ValueError('Submission bound exceeded.')
        except (ValueError, TypeError, UnicodeError) as exc:
            raise _fail('INTERACTIVE_INPUT_INVALID') from exc
        if existing is None and not utterance.strip() and not resume_task_id and not rerun_revision_id and not clarification_choice:
            from .dialogue_execution import capture_prerequisite
            pending = capture_prerequisite(state.interactions, state.active_revision_id,
                state.generation, submission, predecessor_turn_id, live=True)
            if pending is None or pending['field'] != 'parameters':
                raise _fail('INTERACTIVE_INPUT_INVALID')
        single_h5ad = (type(registered_input) is RegisteredInput and registered_input.tool_name == 'inspect_scATAC'
            and set(inputs) == {'input_path'} and registered_input.resource_choice is None)
        candidate_group = (type(registered_input) is RegisteredInputGroup
            and registered_input.attachment_candidates and not registered_input.roles and not inputs
            and registered_input.resource_choice is None)
        if single_h5ad:
            if existing is None:
                submission['candidate_input'] = self.resources.compose_group(
                    [registered_input.resource_id], attachment_candidates=True, verify_source=False).attribution()
            elif 'candidate_input' in (existing.submission or {}):
                submission['candidate_input'] = _serialize(existing.submission['candidate_input'])
        if single_h5ad or candidate_group or (not registered_input and not inputs):
            if existing is not None:
                # Retry the original offer, even after later uploads or navigation.
                for key in ('available_input', 'available_input_overflow', 'scientific_source_inventory'):
                    if key in (existing.submission or {}):
                        submission[key] = _serialize(existing.submission[key])
            elif not state.interactions or (state.interactions[-1].prerequisite is None
                    and (state.interactions[-1].admitted or {}).get('preparation_result', {}).get('status') != 'NEEDS_INPUT'):
                # Current offers keep their exact positions; history only adds
                # candidates. A selected H5AD remains the selected primary source.
                current = ([dict(resource_id=registered_input.resource_id,
                    record_sha256=registered_input.record_sha256)] if single_h5ad
                    else list(registered_input.members) if candidate_group else [])
                current += attachments
                captured = {item['resource_id']: (item['resource_id'], item['record_sha256']) for item in current}
                current_ids = set(captured)
                if len(current_ids) > 16:
                    raise _fail('INTERACTIVE_INPUT_INVALID')
                if single_h5ad and len(current_ids) > 1:
                    submission['candidate_input'] = self.resources.compose_group(tuple(captured),
                        attachment_candidates=True, verify_source=False).attribution()
                from .scientific_context import capture_sources
                try:
                    inventory = capture_sources(state, submission, self.resources)
                except SessionConflictError as exc:
                    raise _fail('INTERACTIVE_REFERENCE_INVALID') from exc
                captured.update((row['resource_id'], (row['resource_id'], row['record_sha256']))
                                for row in inventory)
                offered = tuple(captured)
                if len(captured) > 16:
                    # Keep bounded Interpreter offers and let Preparation query
                    # all captured identities when an operation needs a source.
                    submission['available_input_overflow'] = True
                    submission['scientific_source_inventory'] = list(inventory)
                    focused = {ref['resource_id'] for refs in state.scientific_focus.values()
                               for ref in refs if 'resource_id' in ref}
                    offered = tuple(resource_id for resource_id in offered
                                    if resource_id in current_ids or resource_id in focused)[:16]
                if set(offered) - current_ids:
                    for resource_id in offered:
                        _, record_sha = captured[resource_id]
                        record = self.resources.load(resource_id)
                        if ((resource_id not in current_ids and record.session_id not in (None, session_id))
                                or record.record_sha256 != record_sha):
                            raise _fail('INTERACTIVE_REFERENCE_INVALID')
                    candidates = self.resources.compose_group(offered,
                        attachment_candidates=True, verify_source=False)
                    submission['candidate_input' if single_h5ad else 'available_input'] = candidates.attribution()
        if submission_payload_size(submission) > 65536:
            raise _fail('INTERACTIVE_INPUT_INVALID')
        duplicate = self._duplicate(state, turn_id, utterance, submission)
        if not duplicate and state.generation != expected_generation:
            raise _fail('INTERACTIVE_GENERATION_CONFLICT')
        if not duplicate and predecessor_turn_id is not None:
            prior = next((i for i in state.interactions if i.turn_id == predecessor_turn_id), None)
            if (prior is None or prior.status != 'answered' or prior.admitted is None
                    or prior.admitted.get('intent') not in {'scientific', 'guidance'}):
                raise _fail('INTERACTIVE_REFERENCE_INVALID')
        if not duplicate and registered_input is not None:
            self.resources.validate_binding(registered_input, verify_source=False)
        return profile, inputs, submission, state, duplicate

    def validate_submission(self, session_id, turn_id, utterance, *, expected_generation,
                            execution_inputs=None, predecessor_turn_id=None, profile_id=None, reasoning_effort=None,
                            registered_input=None, input_sets=(), attachment_ids=(), clarification_choice=None, parameter_overrides=(), candidate_selection=None, selected_results=(), rerun_revision_id=None, resume_task_id=None):
        """Check a submission without providers, persistence, or execution.

        The normalized fingerprint permits a local transport to coalesce in-flight
        requests. It reserves no identity and grants no execution authority;
        ``submit_turn`` repeats admission under the existing processing lease.
        """
        _, _, submission, _, duplicate = self._checked_submission(session_id, turn_id, utterance,
            expected_generation=expected_generation, execution_inputs=execution_inputs, reasoning_effort=reasoning_effort,
            predecessor_turn_id=predecessor_turn_id, profile_id=profile_id, registered_input=registered_input, attachment_ids=attachment_ids, clarification_choice=clarification_choice, parameter_overrides=parameter_overrides, candidate_selection=candidate_selection, selected_results=selected_results, rerun_revision_id=rerun_revision_id, resume_task_id=resume_task_id)
        if not duplicate and registered_input is not None:
            self.resources.validate_binding(registered_input)
        return digest(dict(session_id=session_id, turn_id=turn_id,
                           utterance=utterance, submission=submission))

    def submit_turn(self, session_id, turn_id, utterance, *, expected_generation,
                    execution_inputs=None, predecessor_turn_id=None, profile_id=None, reasoning_effort=None,
                    registered_input=None, input_sets=(), attachment_ids=(), clarification_choice=None, parameter_overrides=(), candidate_selection=None, selected_results=(), rerun_revision_id=None, resume_task_id=None):
        profile, inputs, submission, state, duplicate = self._checked_submission(
            session_id, turn_id, utterance, expected_generation=expected_generation, reasoning_effort=reasoning_effort,
            execution_inputs=execution_inputs, predecessor_turn_id=predecessor_turn_id,
            profile_id=profile_id, registered_input=registered_input, attachment_ids=attachment_ids, clarification_choice=clarification_choice, parameter_overrides=parameter_overrides, candidate_selection=candidate_selection, selected_results=selected_results, rerun_revision_id=rerun_revision_id, resume_task_id=resume_task_id)
        if duplicate:
            return self.turn(session_id, turn_id)
        return self._process_submission(session_id, turn_id, utterance, profile, inputs, submission,
                                        input_sets, registered_input=registered_input)

    def _saved_profile(self, submission):
        profile = self._profile(submission.get('profile_id'))
        if submission.get('reasoning_effort') is not None:
            profile = replace(profile, reasoning_effort=submission['reasoning_effort'])
        if self._submission(profile, 0, {}, None)['configuration_sha256'] != submission['configuration_sha256']:
            raise _fail('INTERACTIVE_MODEL_UNAVAILABLE')
        return profile

    def _retry_attempt(self, state, item, run):
        if not provider_retryable(state, item) or 'retry_context_sha256' not in item.snapshot:
            return None
        admitted = item.admitted or {}
        if admitted and admitted.get('operation') != 'plan' and admitted.get('intent') not in {'scientific', 'guidance'}:
            return None
        if run is None and not admitted:
            request_id = 'turn-' + digest(dict(session=state.session_id, turn=item.turn_id))
            try:
                self._application.run_store.load(request_id + ':run')
            except RunNotFoundError:
                pass
            except (ValueError, RuntimeError, OSError):
                return None
            else:
                return None  # Unreconciled execution has no retry authority.
        if run is not None:
            if (run.lifecycle_status.value != 'FAILED' or run.steps or run.plan is not None
                    or run.request.request_id != admitted.get('request_id')
                    or not run.errors or run.errors[0].code != item.presentation['error']['code']
                    or not item.preparation or admitted.get('preparation_result', {}).get('status') != 'READY'):
                return None
        elif admitted.get('preparation_result', {}).get('status') == 'READY':
            return None  # A missing planning Run does not prove execution never began.
        return len(item.failed_attempts)

    def retry_turn(self, session_id, turn_id, *, attempt, input_sets=()):
        """Retry only the displayed pre-execution provider failure, once per attempt."""
        _identifier(turn_id)
        if type(attempt) is not int or attempt < 0:
            raise _fail('INTERACTIVE_INPUT_INVALID')
        state = self._load(session_id)
        view = self._view(state, turn_id)
        item = next((i for i in state.interactions if i.turn_id == turn_id), None)
        if item and attempt < len(item.failed_attempts):
            return view
        if view.retry_attempt != attempt:
            raise _fail('INTERACTIVE_TURN_CONFLICT')
        submission = _serialize(item.submission)
        return self._process_submission(session_id, turn_id, item.utterance, self._saved_profile(submission),
            submission['execution_inputs'], submission, input_sets, retry=item)

    def _process_submission(self, session_id, turn_id, utterance, profile, inputs, submission,
                            input_sets, *, registered_input=None, retry=None):
        expected_generation = submission['expected_generation']
        predecessor_turn_id = submission.get('predecessor_turn_id')
        resume_task_id = submission.get('resume_task_id')
        clarification_choice = submission.get('clarification_choice')
        sessions = self._application.sessions
        try:
            from agent.tools.data.authority_context import VerificationContext, authority_operation
            with sessions.processing_lease(session_id, turn_id), authority_operation(VerificationContext()):
                state = self._load(session_id)
                if retry is not None:
                    current = self._view(state, turn_id)
                    if current.retry_attempt != len(retry.failed_attempts) or state.interactions[-1] != retry:
                        return current
                    if 'registered_input' in submission:
                        self.resources.validate_submission(submission)
                    for selection in submission.get('selected_results', ()):
                        revision = next(r for r in state.revisions if r.revision_id == selection['revision_id'])
                        sessions._validate_revision(revision)
                elif self._duplicate(state, turn_id, utterance, submission):
                    return self.turn(session_id, turn_id)
                if state.generation != expected_generation:
                    raise _fail('INTERACTIVE_GENERATION_CONFLICT')
                if registered_input is not None:
                    self.resources.validate_binding(registered_input)
                try:
                    if predecessor_turn_id is not None:
                        prior = next((i for i in state.interactions if i.turn_id == predecessor_turn_id), None)
                        if (prior is None or prior.status != 'answered' or prior.admitted is None
                                or prior.admitted.get('intent') not in {'scientific', 'guidance'}):
                            raise _fail('INTERACTIVE_REFERENCE_INVALID')
                    app = ResearchAgentApplication(self._application.workspace_root,
                        primary_planning_profile=profile, planning_model_factory_registry=self._factory,
                        **self._config, **self._planning)
                except InteractiveBoundaryError:
                    raise
                except (ValueError, RuntimeError, OSError) as exc:
                    raise _fail('INTERACTIVE_MODEL_UNAVAILABLE') from exc
                model = app.runtime.planner.model
                app.sessions._store = sessions._store
                try:
                    outcome = app.sessions.respond(session_id, turn_id, utterance,
                        interpreter=model, answerer=model, expected_generation=expected_generation,
                        execution_inputs=inputs, predecessor_turn_id=predecessor_turn_id,
                        submission=submission, input_sets=input_sets,
                        reference_resources=self.resources, retry=retry)
                    presentation = _present(outcome, self._load(session_id), turn_id=turn_id)
                except SessionConflictError as exc:
                    latest = self._load(session_id)
                    captured = next((i for i in latest.interactions if i.turn_id == turn_id), None)
                    code = ('INTERACTIVE_GENERATION_CONFLICT'
                        if latest.generation != expected_generation
                        else 'INTERACTIVE_TURN_CONFLICT')
                    if retry is not None and captured == retry:
                        raise _fail('PREPARATION_CONTEXT_CHANGED') from exc
                    if (captured is None or any(t.turn_id == turn_id for t in latest.turns)
                            or captured.utterance != utterance or _serialize(captured.submission) != submission):
                        raise _fail(code) from exc
                    # A captured losing answer is a completed rejection, not an
                    # interrupted scientific Run or authority to retry it.
                    sessions._store._update(session_id, lambda state: replace(state, interactions=tuple(
                        replace(i, status='failed') if i.turn_id == turn_id else i for i in state.interactions)))
                    if code == 'INTERACTIVE_TURN_CONFLICT' and (resume_task_id or (clarification_choice or {}).get('handles') or
                            (clarification_choice or {}).get('handle', '').startswith('spp.')):
                        code = 'PREPARATION_QUESTION_STALE'
                    error = _fail(code).error
                    presentation = PresentedResponse.failure(error, captured.language if captured.language_source else None)
                except Exception as exc:
                    # Sanitized completion is stored only for a captured turn.
                    if not any(i.turn_id == turn_id for i in self._load(session_id).interactions):
                        raise _fail('INTERACTIVE_APPLICATION_FAILED') from exc
                    latest = self._load(session_id)
                    completed = next((t for t in latest.turns if t.turn_id == turn_id
                                      and t.status in {'activated', 'stale'}), None)
                    if completed is not None:
                        import logging
                        from agent.orchestration.planning_diagnostics import log_operation_event
                        log_operation_event(logging.getLogger(__name__), 'turn.boundary_failed',
                                            context=(session_id, turn_id), stage='presentation', error=exc)
                        from .scientific_dialogue import status_outcome
                        from .turns import TurnOutcome
                        fallback = status_outcome(TurnOutcome('execute', completed.status),
                            'INTERACTIVE_APPLICATION_FAILED')
                        presentation = _present(fallback, latest, turn_id=turn_id)
                    else:
                        error = _fail('INTERACTIVE_APPLICATION_FAILED').error
                        from .responses import conversation_language
                        presentation = PresentedResponse.failure(error, conversation_language(latest.interactions, through_turn=turn_id))
                try:
                    sessions.store_presentation(session_id, turn_id, presentation.to_dict())
                except (SessionError, ValueError, RuntimeError, OSError) as exc:
                    raise _fail('INTERACTIVE_APPLICATION_FAILED') from exc
            return self.turn(session_id, turn_id)
        except SessionConflictError as exc:
            state = self._load(session_id)
            if self._duplicate(state, turn_id, utterance, submission):
                return self._view(state, turn_id)
            raise _fail('INTERACTIVE_OPERATION_ACTIVE') from exc
        except InteractiveBoundaryError:
            raise
        except ResourceAdmissionError:
            raise
        except (SessionError, ValueError, RuntimeError, OSError) as exc:
            raise _fail('INTERACTIVE_APPLICATION_FAILED') from exc

    def _submitted_references(self, state, submission, attachment_ids):
        """Project explicit bindings as labels for the historical user message."""
        references = []
        registered = submission.get('registered_input') or {}
        if 'collection_sha256' in registered:
            # The submission carries the exact collection identity and member
            # pins. Its original catalog label is not part of the binding.
            references.append(dict(resource_id=registered['collection_sha256'], label='FASTQ'))
        elif not registered.get('attachment_candidates'):
            members = ((registered,) if 'resource_id' in registered else registered.get('members', ()))
            for member in members:
                resource_id = member['resource_id']
                if resource_id in attachment_ids:
                    continue
                label = member.get('label')
                if label is None:
                    try:
                        record = self.resources.load(resource_id)
                        if record.record_sha256 == member['record_sha256']:
                            label = record.label
                    except ResourceAdmissionError:
                        pass
                references.append(dict(resource_id=resource_id, label=label or resource_id))
        from .turn_context import result_reference
        for selection in submission.get('selected_results', ()):
            reference = result_reference(self._application.sessions, state, selection)
            if reference is not None:
                references.append(reference)
        return tuple(references)

    def _view(self, state, turn_id):
        interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
        turn = next((t for t in state.turns if t.turn_id == turn_id), None)
        if interaction is None and turn is None:
            raise _fail('INTERACTIVE_REFERENCE_INVALID')
        processing = None
        unfinished = (interaction is not None and turn is not None
                      and turn.status in {'run_succeeded', 'ready', 'activated', 'stale'}
                      and finalization_failed(interaction.presentation))
        if (interaction is not None and (interaction.presentation is None or unfinished)
                and interaction.submission is not None
                and interaction.submission.get('profile_id') is not None):
            processing = self._application.sessions._store.is_processing(state.session_id, turn_id)
            # Publication can race either lease observation. Recheck the exact
            # selected records before classifying an unsaved response; unrelated
            # Session changes do not restart this projection.
            latest = self._load(state.session_id)
            current_interaction = next((i for i in latest.interactions if i.turn_id == turn_id), None)
            current_turn = next((t for t in latest.turns if t.turn_id == turn_id), None)
            if (current_interaction, current_turn) != (interaction, turn):
                return self._view(latest, turn_id)
        response = (None if interaction is None or interaction.presentation is None or unfinished and processing
                    else PresentedResponse.from_dict(_serialize(interaction.presentation)))
        admitted = {} if interaction is None or interaction.admitted is None else interaction.admitted
        from . import preparation_state as preparation
        interrupted_preparation = interaction is not None and preparation.interrupted_answer(interaction)
        run_id = turn.run_id if turn is not None else (
            admitted['request_id'] + ':run' if admitted.get('kind') == 'execute' and not interrupted_preparation else None)
        status = turn.status if turn is not None else interaction.status
        if response is not None and response.artifacts and response.kind == 'answer':
            status = response.status
        steps, execution_errors, state_revision, error, run = (), (), None, None, None
        if run_id is not None:
            try:
                run = self._application.run_store.load(run_id)
                if turn is not None and turn.request_id is not None:
                    self._application.sessions._check_request(turn, run)
            except RunNotFoundError:
                run = None
                if turn is not None and turn.status in {'activated','stale','ready','run_succeeded'}:
                    error = _fail('INTERACTIVE_REFERENCE_INVALID').error
                    status = 'unavailable'
            except (ValueError, RuntimeError, OSError) as exc:
                raise _fail('INTERACTIVE_APPLICATION_FAILED') from exc
            if run is not None:
                status, state_revision = run.lifecycle_status.value.lower(), run.revision
                steps = _step_views(self._application.run_store, self._application.registry, run, running=status == 'running',
                                    processing=processing, interaction=interaction, interactions=state.interactions)
                if status == 'succeeded' and (unfinished or turn is None or turn.status in {'linked','run_succeeded','ready'}):
                    status = 'finalizing'
                elif status == 'succeeded' and turn.status == 'failed':
                    status = 'failed'
                    error = _fail('INTERACTIVE_APPLICATION_FAILED').error
                if run.errors:
                    execution_errors = tuple(dict.fromkeys(
                        ClientError(e.code, public_error_message(e)) for e in run.errors))
                    error = execution_errors[0]
        if (interaction is None and turn is not None and turn.request_id is None
                and turn.status == 'activated' and turn.revision_id is not None):
            # Metadata-only navigation has no assistant wording to regenerate.
            status, error = 'navigated', None
        if response is not None and response.error is not None and status != 'unavailable':
            error = response.error
        if response is not None and response.kind == 'clarify':
            status = 'clarification'
        if (interaction is not None and interaction.prerequisite is not None
                and interaction.status == 'clarification'):
            status, error = 'clarification', None
        # An explicit backend Session execution can have accepted completion
        # without a conversational Interaction. Display its recorded result;
        # never invent assistant prose or downgrade its accepted Revision.
        if (response is None and status not in {'unavailable', 'cancelled'}
                and not (interaction is None and turn is not None and turn.revision_id is not None)):
            if processing is not None:
                if processing:
                    # Native progress remains visible. Scientific acceptance or
                    # a completed Answer is not final Interaction publication.
                    if status not in {'planning', 'validated', 'running'}:
                        status = 'finalizing'
                else:
                    status = 'interrupted'
                    error = error or _fail('INTERACTIVE_PROCESSING_INTERRUPTED').error
            elif ((interaction is not None and interaction.status in {'answered', 'clarification', 'navigated', 'failed'})
                    or (turn is not None and turn.status in {'activated','stale','failed','cancelled','planned','clarification'})):
                # Unprofiled history has no active interactive publisher to wait
                # for. Metadata-only navigation intentionally has no response.
                if interaction is not None or status != 'navigated':
                    status = 'unavailable'
                    error = _fail('INTERACTIVE_PRESENTATION_UNAVAILABLE').error if error is None else error
        # Terminal scientific acceptance already passed the resource owner's
        # validate_result guard in sessions._complete. Project that recorded use;
        # do not reopen sources or repeat scientific verification on a read.
        accepted_use = (turn is not None and turn.status in {'activated', 'stale'}
                        and run is not None and run.lifecycle_status.value == 'SUCCEEDED')
        attachments = []
        submission = {} if interaction is None else interaction.submission or {}
        captured_attachments = submission.get('attachments', ())
        submitted_attachment_ids = tuple(a['resource_id'] for a in captured_attachments)
        metadata = {} if interaction is None else ((interaction.admitted or {}).get('registered_input') or {})
        raw = {} if interaction is None else (interaction.admitted or {})
        if any(f + '_sources' in raw for f in ('fastq', 'bam', 'fragments', 'annotation')):
            field = 'annotation' if 'annotation_sources' in raw else 'fragments' if 'fragments_sources' in raw else 'bam' if 'bam_sources' in raw else 'fastq'
            metadata = raw[field + '_sources']
            from .raw_handoff import declaration, source_handles
            offered = set(source_handles(declaration(_serialize(raw[field]), field)))
            offered.update(_selected_attachment_sources(raw, metadata['members']))
            captured_attachments = [dict(resource_id=m['resource_id'], label=m['label'],
                input_type=m['input_type'], use='offered_for_analysis' if f'source.{i}' in offered else 'staged')
                for i, m in enumerate(metadata['members'])]
        elif metadata.get('attachment_candidates'):
            offered = {role['source'] for role in metadata['roles']}
            captured_attachments = [dict(resource_id=m['resource_id'], label=m['label'],
                input_type=m['input_type'], use='offered_for_analysis' if f'source.{i}' in offered else 'staged')
                for i, m in enumerate(metadata['members'])]
        for item in captured_attachments:
            attachment = {key: item[key] for key in ('resource_id', 'label', 'input_type', 'use')}
            if accepted_use and attachment['use'] == 'offered_for_analysis':
                attachment['use'] = 'consumed'
            attachments.append(attachment)
        submitted_references = self._submitted_references(state, submission, submitted_attachment_ids)
        projected_ids = {a['resource_id'] for a in attachments}
        submitted_references += tuple(dict(resource_id=a['resource_id'], label=a['label'])
            for a in submission.get('attachments', ()) if a['resource_id'] not in projected_ids)
        from .resource_continuation import pending_choices
        choices = (pending_choices(interaction.prerequisite, state.interactions)
            if interaction is not None and interaction.prerequisite is not None
            and state.interactions[-1].turn_id == turn_id and status == 'clarification' else ())
        if interaction is not None and state.interactions[-1].turn_id == turn_id and status == 'clarification':
            from .structured_parameters import scope_choices
            choices = scope_choices(interaction) or choices
        if response is not None and response.visualization_options and state.interactions[-1].turn_id == turn_id:
            from .visualization_selection import offered_choices
            choices = offered_choices(response, response.language)
            if turn is None:
                status = 'clarification'
        recheck=None
        question, answer_display, action = None, None, None
        from .responses import conversation_language
        preceding = () if interaction is None else state.interactions[:state.interactions.index(interaction) + 1]
        language = conversation_language(preceding, historical_controls=True)
        if interaction is not None and interaction.preparation is not None:
            record = interaction.preparation
            task_id=record['task_id']
            result = preparation.observation(interaction)
            is_head = preparation.head(state.interactions, task_id) == interaction
            recheck = preparation.resumable(state, interaction) and (
                interrupted_preparation and status in {'failed', 'interrupted'} and interaction.base_generation == state.generation
                or (result or {}).get('status') in {'NEEDS_INPUT', 'READY'}
                and status in {'answered', 'clarification'})
            current = preparation.current_requirement(result)
            if current is not None and status == 'clarification' and response and (response.preparation_labels or {}).get('items'):
                items = {row['requirement_id']: row for row in response.preparation_labels['items']}
                parts = []
                for req in result['requirements']:
                    key = req['requirement_id']
                    if key not in items:
                        continue
                    part = dict(requirement_id=key, label=items[key]['operand'], kind=req['kind'],
                                mode=preparation.question_mode(req), step_id=req['step_id'])
                    if is_head and part['mode'] == 'confirm':
                        part['correction_handle'] = 'spp.' + result['question_version'] + '.' + key + '.correct'
                    parts.append(part)
                question = dict(items=parts, text=response.text, mode='group', kind='parameters')
                if is_head:
                    choices = tuple(preparation.displayed_choice(c, items.get(c['requirement_id'], {}))
                                    for c in preparation.choices(interaction))
            elif current is not None and status == 'clarification':
                # A saved single-question response owns its original wording.
                # Older compound responses keep their separate scoped field prompt.
                saved_question = (response.text if response and response.kind == 'clarify'
                    and len((response.clarification or {}).get('choices', ())) == 1 else '')
                labels = (response.preparation_labels or {}) if response else {}
                question = dict(requirement_id=current['requirement_id'],
                    text=saved_question or preparation.legacy_question_text(current, language),
                    label=labels.get('operand') or preparation.operand_label(current, language), kind=current['kind'],
                    mode=preparation.question_mode(current))
                if not saved_question or saved_question == preparation.question_text(current, response.language):
                    question.update(preparation.field_question_presentation(current))
                if question.get('operand_message') and question['mode'] == 'confirm':
                    offered = next((c for c in preparation.choices(interaction)
                                    if c.get('requirement_id') == current['requirement_id']), None)
                    if offered and (field := preparation.field_choice_presentation(current, offered)):
                        question['confirmation_value'] = field['label']
                if is_head and question['mode'] == 'confirm':
                    question['correction_handle'] = 'spp.' + result['question_version'] + '.correct'
                if preparation.is_annotation_tissue(current):
                    question['single_selection'] = True
                elif current.get('applicability', {}).get('category_source') and len(current['choices']) > 8:
                    question.update(single_selection=True, category_selection=True)
                if is_head:
                    choices = preparation.choices(interaction)
                    if labels:
                        choices = tuple(preparation.displayed_choice(c, labels)
                                        if c.get('requirement_id') == labels['requirement_id'] else c for c in choices)
                    elif current.get('choices') and not current.get('offers'):
                        choices = tuple(dict(c, display_label=preparation.legacy_enum_label(current, c['value'], language))
                                        if c.get('requirement_id') == current['requirement_id'] and 'value' in c else c
                                        for c in choices)
                    choices = tuple(dict(c, field_presentation=field)
                                    if c.get('requirement_id') == current['requirement_id']
                                    and (field := preparation.field_choice_presentation(current, c)) else c
                                    for c in choices)
                    origin = next(i for i in state.interactions if i.turn_id == record['task_origin'])
                    upload = current.get('applicability', {}).get('reference_upload')
                    if upload:
                        question.update(reference_upload=interaction.turn_id, reference_kind=upload['kind'],
                                        needs_taxonomy_id=upload.get('needs_taxonomy_id', False))
                    if current['kind'] == 'input_resource' and (origin.admitted or {}).get('reference_requirement'):
                        question['reference_upload'] = origin.turn_id
            if (recheck and status=='answered' and interaction.base_generation==state.generation
                    and (result or {}).get('status')=='READY'):
                choices=preparation.choices(interaction)
            answer_display = preparation.displayed_answers(interaction, preceding, language) or None
            if record.get('resume') is not None:
                action = 'resume' if record['resume'].get('continue_answer') else 'recheck'
            elif record.get('authorization') is not None:
                action = 'execute'
        elif admitted.get('visualization_continuation') and len(preceding) > 1:
            from .visualization_selection import submitted_option
            selected = submitted_option(interaction, preceding[-2])
            if selected is not None:
                answer_display = (dict(text=selected['label']),)
        completed_request, contributors = _request_contributors(state, interaction, turn, response, status)
        actions = _result_actions(self._application.sessions, state, contributors, response) if completed_request else None
        if (accepted_use and submission.get('profile_id') is not None
                and completion_explanation_failed(turn, interaction.presentation)):
            actions = dict(actions or {'details': turn.revision_id}, regenerate_explanation=turn.revision_id)
        return TurnView(session_id=state.session_id, turn_id=turn_id,
            utterance='' if interaction is None else interaction.utterance,
            base_generation=turn.base_generation if interaction is None else interaction.base_generation,
            base_revision_id=turn.base_revision_id if interaction is None else interaction.base_revision_id,
            profile_id=None if interaction is None or interaction.submission is None else interaction.submission.get('profile_id'),
            reasoning_effort=None if interaction is None else (interaction.submission or {}).get('reasoning_effort'),
            run_id=run_id, revision_id=None if turn is None else turn.revision_id,
            status=status, response=response, error=error, steps=steps, state_revision=state_revision,
            attachments=tuple(attachments), submitted_attachment_ids=submitted_attachment_ids,
            submitted_references=submitted_references or None,
            export_requested=True if admitted.get('export') else None,
            rerun_revision_id=None if interaction is None else (interaction.submission or {}).get('rerun_revision_id'),
            preparation_recheck=recheck,
            preparation_task_id=None if interaction is None or interaction.preparation is None else interaction.preparation['task_id'],
            preparation_question=question, preparation_answers=answer_display, preparation_action=action,
            clarification_choices=choices or None, language=language,
            language_source=interaction.language_source if interaction is not None else None,
            result_actions=actions, retry_attempt=self._retry_attempt(state, interaction, run),
            request_steps=_request_steps(self._application.run_store, self._application.registry, state, contributors, interaction,
                response, run_id, steps) if completed_request else None,
            execution_errors=tuple(e for e in execution_errors if e != error) or None)

    def turn(self, session_id, turn_id):
        _identifier(turn_id)
        try:
            return self._view(self._load(session_id), turn_id)
        except InteractiveBoundaryError:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            raise _fail('INTERACTIVE_APPLICATION_FAILED') from exc

    def status(self, session_id, turn_id):
        return self.turn(session_id, turn_id)

    def recover_turn(self, session_id, turn_id, *, complete_presentation=False):
        """Explicit reconciliation; never regenerate a historical model answer."""
        if type(complete_presentation) is not bool:
            raise _fail('INTERACTIVE_INPUT_INVALID')
        state = self._load(session_id)
        self._view(state, turn_id)
        sessions = self._application.sessions
        try:
            with sessions.processing_lease(session_id, turn_id):
                state = self._load(session_id)
                interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
                if (not any(t.turn_id == turn_id and t.request_id is not None for t in state.turns)
                        and interaction is not None
                        and interaction.presentation is None):
                    from .responses import conversation_language
                    locale = resolve_locale(conversation_language(state.interactions, through_turn=turn_id))
                    shown = PresentedResponse(kind='answer', status='unavailable',
                        text=message(locale, 'error.interruptedRecovery'), language=locale)
                    def close_interaction(current):
                        return replace(current, interactions=tuple(
                            replace(i, status='failed' if i.status in {'interpreting', 'admitted'} else i.status,
                                    presentation=shown.to_dict()) if i.turn_id == turn_id else i
                            for i in current.interactions))
                    state = sessions._store._update(session_id, close_interaction)
                if any(t.turn_id == turn_id for t in state.turns):
                    state = sessions.recover(session_id, turn_id)
                    if complete_presentation:
                        try:
                            state = sessions.complete_presentation(session_id, turn_id)
                        except ResourceAdmissionError as exc:
                            failed = self._load(session_id)
                            interaction = next((i for i in failed.interactions if i.turn_id == turn_id), None)
                            from .turns import TurnOutcome
                            outcome = TurnOutcome('execute', 'failed', text=exc.message, error=exc.error)
                            if interaction is None or _serialize(interaction.presentation) not in (
                                    _present(outcome, failed, turn_id=turn_id).to_dict(), _present(outcome).to_dict()):
                                raise  # Preserve a different immutable historical display.
                            return self.turn(session_id, turn_id)
                    interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
                    if (interaction is not None and finalization_failed(interaction.presentation)
                            and state.turn(turn_id).status in {'activated', 'stale'}):
                        # Publication can precede response storage (including in a
                        # previous process). Never regenerate an accepted answer.
                        from .scientific_dialogue import completion, status_outcome
                        from .turns import TurnOutcome
                        turn = state.turn(turn_id)
                        sessions._validate_revision(next(r for r in state.revisions if r.revision_id == turn.revision_id))
                        outcome = TurnOutcome('execute', turn.status)
                        try:
                            model = self._factory.create(self._saved_profile(interaction.submission))
                            outcome = completion(sessions, session_id, turn_id, outcome, model=model, recovering=True)
                        except (ValueError, RuntimeError, OSError, KeyError):
                            outcome = status_outcome(outcome, 'INTERACTIVE_MODEL_UNAVAILABLE')
                        sessions.store_presentation(session_id, turn_id,
                            _present(outcome, state, turn_id=turn_id).to_dict(), recovery=True)
                    elif (interaction is not None and interaction.submission is not None
                            and interaction.presentation is None and state.turn(turn_id).request_id is not None
                            and state.turn(turn_id).status in {'activated','stale','failed','cancelled','planned'}):
                        from .responses import summarize
                        from .turns import TurnOutcome
                        outcome = summarize(sessions, session_id, turn_id,
                            TurnOutcome('execute', state.turn(turn_id).status))
                        sessions.store_presentation(session_id, turn_id, _present(outcome, state, turn_id=turn_id).to_dict())
            return self.turn(session_id, turn_id)
        except SessionConflictError as exc:
            raise _fail('INTERACTIVE_OPERATION_ACTIVE') from exc
        except ResourceAdmissionError:
            raise
        except (SessionError, ValueError, RuntimeError, OSError) as exc:
            raise _fail('INTERACTIVE_APPLICATION_FAILED') from exc

    def regenerate_explanation(self, session_id, turn_id):
        """Regenerate only the explanation of an accepted scientific turn."""
        from .scientific_dialogue import completion
        from .turns import TurnOutcome

        _identifier(turn_id)
        sessions = self._application.sessions
        try:
            with sessions.processing_lease(session_id, turn_id):
                state = self._load(session_id)
                interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
                turn = next((t for t in state.turns if t.turn_id == turn_id), None)
                if interaction is None or not interaction.presentation:
                    raise _fail('INTERACTIVE_REFERENCE_INVALID')
                previous = PresentedResponse.from_dict(_serialize(interaction.presentation))
                if not completion_explanation_failed(turn, interaction.presentation):
                    if turn is not None and turn.revision_id and previous.kind == 'execute' and previous.scientific:
                        return self._view(state, turn_id)
                    raise _fail('INTERACTIVE_REFERENCE_INVALID')
                run = self._application.run_store.load(turn.run_id)
                sessions._check_request(turn, run)
                if run.lifecycle_status.value != 'SUCCEEDED':
                    raise _fail('INTERACTIVE_REFERENCE_INVALID')
                submission = interaction.submission or {}
                profile = self._profile(submission.get('profile_id'))
                if submission.get('reasoning_effort') is not None:
                    profile = replace(profile, reasoning_effort=submission['reasoning_effort'])
                model = self._factory.create(profile)
                outcome = completion(sessions, session_id, turn_id,
                    TurnOutcome('execute', turn.status), model=model, recovering=True)
                refreshed = _present(outcome, state, turn_id=turn_id)
                presentation = replace(previous, text=refreshed.text, language=refreshed.language or previous.language,
                    scientific=refreshed.scientific, error=refreshed.error, version=max(previous.version, 2)).to_dict()

                def change(current):
                    current_interaction = next(i for i in current.interactions if i.turn_id == turn_id)
                    if current_interaction != interaction or current.turn(turn_id) != turn:
                        raise SessionConflictError('The accepted explanation target changed.')
                    return replace(current, interactions=tuple(
                        replace(i, presentation=presentation) if i.turn_id == turn_id else i
                        for i in current.interactions))

                updated = sessions._store._update(session_id, change, explanation_turn_id=turn_id)
                return self._view(updated, turn_id)
        except SessionConflictError as exc:
            raise _fail('INTERACTIVE_OPERATION_ACTIVE') from exc
        except InteractiveBoundaryError:
            raise
        except (SessionError, ValueError, RuntimeError, OSError) as exc:
            raise _fail('INTERACTIVE_APPLICATION_FAILED') from exc

    def cancel_turn(self, session_id, turn_id):
        view = self.turn(session_id, turn_id)
        if view.run_id is None:
            raise _fail('INTERACTIVE_REFERENCE_INVALID')
        try:
            return self._application.cancel(view.run_id)
        except (ValueError, RuntimeError, OSError) as exc:
            raise _fail('INTERACTIVE_APPLICATION_FAILED') from exc

    def scientific_artifact_handles(self, session_id, revision_id, *, turn_id=None):
        """Inventory reviewed accepted scientific identities without payload reads.

        This eligibility projection does not attest current payload integrity or
        privacy. Those checks are performed against a private download snapshot.
        """
        available = {}
        for item in self._scientific_artifacts(session_id, revision_id, turn_id=turn_id):
            source = item.reference.source_step or {}
            # Multiple routes can expose the same publication member. Distinct
            # payloads and delivery roles keep independent download identities.
            identity = (source.get('run_id'), source.get('step_id'), item.path,
                        item.sha256, item.contract, item.role)
            available.setdefault(identity, item.reference)
        return tuple(available.values())

    def scientific_artifacts_for_turn(self, session_id, turn_id):
        """Offer this execution's files or an exact saved Answer export recipe.

        Recipes describe preparation from captured accepted sources; they do
        not assert that new scientific output or derivative bytes already exist.
        """
        _identifier(turn_id)
        state = self._load(session_id)
        interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
        if (interaction is not None and interaction.presentation is not None
                and (interaction.admitted or {}).get('export') is not None):
            try:
                artifact = self._application.sessions.composed_export(session_id, interaction)
                return () if artifact is None else (artifact.reference,)
            except (ValueError, TypeError, KeyError, RuntimeError, OSError):
                return ()  # Optional recipe eligibility never removes the saved answer.
        try:
            turn = state.turn(turn_id)
        except SessionError:
            return ()
        if (turn.request_id is None or turn.status not in {'activated', 'stale'}
                or turn.revision_id is None or turn.run_id is None):
            return ()
        if (interaction is None or interaction.presentation is None or interaction.admitted is None
                or interaction.admitted.get('kind') != 'execute'
                or interaction.admitted.get('request_id') != turn.request_id):
            return ()
        response = PresentedResponse.from_dict(_serialize(interaction.presentation))
        if (response.kind != 'execute' or response.status not in {'activated', 'stale'}):
            return ()
        revisions = [r for r in state.revisions if r.revision_id == turn.revision_id]
        if (len(revisions) != 1 or revisions[0].turn_id != turn_id
                or revisions[0].run_id != turn.run_id):
            raise _fail('INTERACTIVE_SCIENTIFIC_ARTIFACT_UNAVAILABLE')
        return self.scientific_artifact_handles(session_id, turn.revision_id, turn_id=turn_id)

    def prepare_turn_scientific_artifact(self, session_id, turn_id, handle):
        """Prepare the exact saved Interaction recipe through the W4 owner."""
        _identifier(turn_id)
        _identifier(handle)
        state = self._load(session_id)
        interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
        if interaction is None or interaction.presentation is None:
            raise _fail('INTERACTIVE_SCIENTIFIC_ARTIFACT_UNAVAILABLE')
        try:
            artifact = self._application.sessions.composed_export(session_id, interaction)
            if artifact is None or artifact.reference.handle != handle:
                raise ValueError('Unknown composed export recipe.')
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
            raise _fail('INTERACTIVE_SCIENTIFIC_ARTIFACT_UNAVAILABLE') from exc
        return self._prepare_download(session_id, artifact)

    def _scientific_artifacts(self, session_id, revision_id, *, turn_id=None):
        _identifier(revision_id)
        if turn_id is not None:
            _identifier(turn_id)
        state = self._load(session_id)
        revisions = [r for r in state.revisions if r.revision_id == revision_id]
        if len(revisions) != 1:
            raise _fail('INTERACTIVE_REFERENCE_INVALID')
        revision = revisions[0]
        try:
            self._application.sessions._validate_revision(revision)
            origin = state.turn(revision.turn_id)
            if (origin.request_id is None or origin.status not in {'activated', 'stale'}
                    or origin.revision_id != revision_id or origin.run_id != revision.run_id
                    or origin.run_result_sha256 != revision.run_result_sha256
                    or origin.request_id != revision.request_id):
                raise ValueError('Revision is not an accepted scientific result.')
            if turn_id is not None and turn_id != origin.turn_id:
                raise ValueError('Turn does not identify this created result.')
            selections = {(s.name, s.step_id, s.output_key) for s in origin.selections}
            from .statistical_delivery import TOOLS as STATISTICAL_TOOLS, accepted_statistical_result
            items = []
            represented = set()
            revision_numbers = {row.run_id: index for index, row in enumerate(state.revisions, 1)}
            def describe_new(first, run, step):
                plan_steps = {s.step_id: s for s in run.plan.steps} if run.plan else {}
                ancestors = set()
                pending = list(plan_steps[step.step_id].depends_on) if step.step_id in plan_steps else []
                while pending:
                    parent = pending.pop()
                    if parent not in ancestors:
                        ancestors.add(parent)
                        pending.extend(plan_steps[parent].depends_on)
                source = dict(run_id=run.run_id, step_id=step.step_id, tool_name=step.tool_name,
                    function_name=_step_function(step, run),
                    revision_number=revision_numbers.get(run.run_id),
                    ancestors=sorted(ancestors),
                    output_names=[o.name for o in revision.outputs if o.run_id == run.run_id and o.step_id == step.step_id],
                    terminal=not any(step.step_id in s.depends_on for s in run.plan.steps) if run.plan else True)
                for index in range(first, len(items)):
                    item = items[index]
                    metadata = dict(source)
                    spec = self._application.registry.get(step.tool_name).scientific_delivery
                    role = getattr(item, 'role', None)
                    operation = self._application.registry.get(step.tool_name)
                    for _, port in operation.collection_members(step.result):
                        field = port.members[0].field_name
                        if Path(step.result[field]).name == role:
                            metadata['output_names'] = [o.name for o in revision.outputs if
                                (o.run_id, o.step_id) == (run.run_id, step.step_id)
                                and o.output_key in (field, 'manifest_path')]
                    definitions = {} if spec is None else spec.file_definitions(getattr(item, 'manifest', None))
                    if role in definitions:
                        content_type = definitions[role][1]
                        if role in dict(spec.tables):
                            metadata['table_format'] = dict(spec.tables)[role]
                        if role in dict(spec.figures):
                            metadata['figure_kind'] = dict(spec.figures)[role]
                        metadata.update(content_type=content_type, data_output=(spec.is_h5ad(role)
                            or content_type not in ('application/json', 'image/png')))
                    elif item.reference.artifact_type == 'scientific_sequence':
                        from .sequence_delivery import file_definition
                        from agent.tools.analysis.sequence_prediction import sequence_figure_names
                        content_type = file_definition(role)[1]
                        if role in sequence_figure_names(item.manifest['kind'], item.manifest['result']):
                            metadata['figure_kind'] = item.manifest['kind']
                            from .sequence_delivery import figure_view
                            if (figure := figure_view(item.manifest, role)) is not None:
                                metadata['sequence_view'] = figure
                        metadata.update(content_type=content_type, data_output=content_type != 'image/png')
                    items[index] = replace(item, reference=replace(item.reference, source_step=metadata))
            current_run = self._application.run_store.load(revision.run_id)
            # Each reused reference model retains its original download Revision.
            mapped_references = {
                step.resolved_arguments.get('trained_model_sha256') for step in current_run.steps
                if step.tool_name in ('map_query_data', 'predict_osp_response', 'predict_pt_response')
            }
            for output in revision.outputs:
                if (output.run_id, output.step_id) in represented:
                    continue
                if turn_id is not None and (output.run_id != origin.run_id
                        or (output.name, output.step_id, output.output_key) not in selections):
                    continue
                run = self._application.run_store.load(output.run_id)
                step = next(s for s in run.steps if s.step_id == output.step_id)
                if (output.run_id != revision.run_id and step.tool_name in ('integrate_reference_data','train_rdi_model','infer_reference_embeddings', 'train_osp_model', 'train_pt_model')
                        and step.result['manifest_sha256'] in mapped_references):
                    continue
                if (step.result or {}).get('execution_unit'):
                    continue
                first_item = len(items)
                if step.tool_name in _MATRIX_CONTRACTS:
                    from .matrix_delivery import selects_matrix_port
                    if not selects_matrix_port(self._application.registry, step.tool_name, output.output_key):
                        # Summary fields do not select a file. The exact current
                        # plan below still offers its accepted matrix when no
                        # selected file port represents that step.
                        continue
                    items.append(self._accepted_matrix(session_id, revision, origin, output))
                elif step.tool_name in STATISTICAL_TOOLS:
                    if output.run_id != origin.run_id and output.output_key not in STATISTICAL_TOOLS[step.tool_name][:2]:
                        continue
                    items.append(accepted_statistical_result(self, session_id, revision, origin,
                        None if output.run_id == origin.run_id else output, step_id=output.step_id))
                elif self._application.registry.get(step.tool_name).scientific_delivery is not None:
                    from .native_delivery import accepted_artifacts
                    if output.run_id != revision.run_id:
                        workspace = self._application._workspace
                        managed = workspace.runs / workspace.run_digest(run.run_id) / 'scientific'
                        if not Path(step.result['manifest_path']).is_relative_to(managed):
                            # Retained scientific lineage may refer to a publication
                            # outside this workspace's managed delivery roots.
                            continue
                    items.extend(accepted_artifacts(self, session_id, revision, origin,
                        None if output.run_id == origin.run_id else output, step_id=output.step_id))
                elif step.tool_name in SEQUENCE_TOOLS:
                    from .sequence_delivery import accepted_sequences
                    items.extend(accepted_sequences(self, session_id, revision, origin,
                        None if output.run_id == origin.run_id else output, step_id=output.step_id))
                elif step.tool_name == 'annotate_scATAC_cell_types':
                    from .annotation_delivery import accepted_annotations
                    items.extend(accepted_annotations(self, session_id, revision, origin,
                        None if output.run_id == origin.run_id else output, step_id=output.step_id))
                describe_new(first_item, run, step)
                represented.add((output.run_id, output.step_id))
            # The captured run-result digest includes its exact plan and every
            # accepted step. It establishes current-request membership without
            # turning historical input references into new result attachments.
            run = current_run
            if (run.lifecycle_status.value != 'SUCCEEDED' or run.plan is None
                    or run.request.request_id != revision.request_id):
                raise ValueError('Created result does not identify a successful execution.')
            steps = {step.step_id: step for step in run.steps}
            for planned in run.plan.steps:
                step = steps[planned.step_id]
                if (run.run_id, step.step_id) in represented or (step.result or {}).get('execution_unit'):
                    continue
                first_item = len(items)
                if planned.tool_name in _MATRIX_CONTRACTS:
                    items.append(self._accepted_matrix(session_id, revision, origin, None,
                        step_id=planned.step_id))
                elif planned.tool_name in STATISTICAL_TOOLS:
                    items.append(accepted_statistical_result(self, session_id, revision, origin, None,
                        step_id=planned.step_id))
                elif self._application.registry.get(planned.tool_name).scientific_delivery is not None:
                    from .native_delivery import accepted_artifacts
                    items.extend(accepted_artifacts(self, session_id, revision, origin, None, step_id=planned.step_id))
                elif planned.tool_name in SEQUENCE_TOOLS:
                    from .sequence_delivery import accepted_sequences
                    items.extend(accepted_sequences(self, session_id, revision, origin, None, step_id=planned.step_id))
                elif planned.tool_name == 'annotate_scATAC_cell_types':
                    from .annotation_delivery import accepted_annotations
                    items.extend(accepted_annotations(self, session_id, revision, origin, None,
                        step_id=planned.step_id))
                describe_new(first_item, run, step)
            self._application.sessions._validate_revision(revision)
            unique = {}
            for item in items:
                handle = item.reference.handle
                if handle in unique:
                    if unique[handle] != item:
                        raise ValueError('Conflicting accepted scientific artifact identity.')
                else:
                    unique[handle] = item
            from .analysis_delivery import CONTRACT, ROLE, integrated_analysis
            for item in tuple(unique.values()):
                if item.contract == CONTRACT and item.role == ROLE:
                    try:
                        integrated = integrated_analysis(self, item)
                        if integrated is not None:
                            integrated = replace(integrated, reference=replace(integrated.reference,
                                source_step=dict(item.reference.source_step or {},
                                    original_sha256=integrated.manifest['original_source']['sha256'])))
                            unique[integrated.reference.handle] = integrated
                    except (ValueError, RuntimeError, OSError, KeyError, TypeError, StopIteration):
                        # Optional packaging availability never removes accepted
                        # compact results, science, or historical downloads.
                        pass
            return tuple(unique.values())
        except (SessionError, ValueError, RuntimeError, OSError, KeyError, TypeError, StopIteration) as exc:
            raise _fail('INTERACTIVE_SCIENTIFIC_ARTIFACT_UNAVAILABLE') from exc

    def _accepted_matrix(self, session_id, revision, origin, output, *, step_id=None):
        from .matrix_delivery import accepted_matrix
        return accepted_matrix(self, session_id, revision, origin, output, step_id=step_id)


    def _scientific_artifact(self, session_id, revision_id, handle):
        _identifier(handle)
        matches = [item for item in self._scientific_artifacts(session_id, revision_id)
                   if item.reference.handle == handle]
        if len(matches) != 1:
            raise _fail('INTERACTIVE_SCIENTIFIC_ARTIFACT_UNAVAILABLE')
        return matches[0]

    def prepare_scientific_artifact(self, session_id, revision_id, handle):
        """Prepare the reviewed role's verified payload without provider or science."""
        return self._prepare_download(session_id, self._scientific_artifact(session_id, revision_id, handle))

    def scientific_table(self, session_id, revision_id, handle, page, column):
        artifact = self._scientific_artifact(session_id, revision_id, handle)
        encoding = (artifact.reference.source_step or {}).get('table_format')
        if not encoding:
            raise _fail('INTERACTIVE_SCIENTIFIC_ARTIFACT_UNAVAILABLE')
        with self._prepare_download(session_id, artifact) as snapshot:
            return snapshot.table_page(encoding, page, column)

    def _prepare_download(self, session_id, artifact):
        # Both callers have already authorized the exact artifact in this Session.
        try:
            return self._matrix_downloads.prepare(artifact)
        except MatrixDeliveryError as exc:
            from .responses import conversation_language
            try:
                exc.session_language = conversation_language(self._load(session_id).interactions)
            except InteractiveBoundaryError:
                pass  # A concurrent Session loss must preserve the original download failure.
            raise

    def artifact_handles(self, session_id, revision_id):
        """References only to the exact accepted application completion files."""
        return tuple(handle for handle, _ in self._artifacts(session_id, revision_id))

    def presentation_artifact_handles(self, session_id, turn_id):
        """Interaction-owned figures, visible only after immutable response save."""
        try:
            inventory = self._application.sessions.presentation_figure_inventory(session_id, turn_id)
            return tuple(ArtifactHandle(item['artifact_id'], 'analysis_figure', item['sha256'],
                None, turn_id, figure=item['metadata']) for item in inventory)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            raise _fail('INTERACTIVE_ARTIFACT_UNAVAILABLE') from exc

    def presentation_artifact_content(self, session_id, turn_id, handle):
        """Deliver the same pinned PNG contract with an Interaction anchor."""
        _identifier(handle)
        try:
            inventory = self._application.sessions.presentation_figure_inventory(session_id, turn_id)
            matches = [item for item in inventory if item['artifact_id'] == handle]
            if len(matches) != 1:
                raise ValueError('Unknown interaction figure.')
            item = matches[0]
            reference = ArtifactHandle(handle, 'analysis_figure', item['sha256'], None,
                turn_id, figure=item['metadata'])
            original = self._read_presentation_file(Path(item['path']), item['sha256'])
            return self._png_content(reference, original)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            raise _fail('INTERACTIVE_ARTIFACT_UNAVAILABLE') from exc

    def _artifacts(self, session_id, revision_id):
        state = self._load(session_id)
        revision = next((r for r in state.revisions if r.revision_id == revision_id), None)
        if revision is None:
            raise _fail('INTERACTIVE_REFERENCE_INVALID')
        try:
            self._application.sessions._validate_revision(revision)
            turn = state.turn(revision.turn_id)
            workspace = self._application._workspace
            root = workspace.runs / workspace.run_digest(turn.run_id)
            accepted_figures = figure_inventory(self._application.sessions, turn, revision)
            figures = {f['path']:f['metadata'] for f in accepted_figures}
            by_digest = {}
            for figure in accepted_figures:
                by_digest.setdefault(figure['sha256'], []).append(figure['metadata'])
            items = []
            for file in turn.completion_files:
                path = Path(file.path)
                # Evidence and manifests remain application-domain projections;
                # only rendered presentations are offered as downloadable bytes.
                if path.suffix not in {'.md', '.png'}:
                    continue
                relative = path.relative_to(root)
                if relative.parts[0] not in {'evidence','visualizations','report'}:
                    raise ValueError('Unowned completion file.')
                kind = ('analysis_figure' if path.suffix == '.png' else
                        'analysis_report' if path.suffix == '.md' else relative.parts[0])
                handle = digest(dict(session_id=session_id, revision_id=revision_id,
                    turn_id=turn.turn_id, relative=str(relative), sha256=file.sha256))
                items.append((ArtifactHandle(handle, kind, file.sha256, revision_id, turn.turn_id,
                    figure=figures.get(file.path) or (by_digest[file.sha256][0]
                        if len(by_digest.get(file.sha256, ())) == 1 else None)), file))
            return tuple(items)
        except (SessionError, ValueError, RuntimeError, OSError) as exc:
            raise _fail('INTERACTIVE_ARTIFACT_UNAVAILABLE') from exc

    def resolve_artifact(self, session_id, revision_id, handle):
        """Validate an exact handle and pinned bytes; return no path or contents.

        Raw reports can contain internal paths. Supported byte delivery uses
        ``artifact_content`` with its separate safe presentation contract.
        """
        return self._read_artifact(session_id, revision_id, handle)[0]

    def _read_artifact(self, session_id, revision_id, handle):
        _identifier(handle)
        matches = [(h, f) for h, f in self._artifacts(session_id, revision_id) if h.handle == handle]
        if len(matches) != 1:
            raise _fail('INTERACTIVE_ARTIFACT_UNAVAILABLE')
        try:
            reference, file = matches[0]
            path = Path(file.path)
            if reference.artifact_type == 'analysis_report':
                with _open_matrix_source(path, self._application._workspace.root) as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != file.sha256:
                        raise ValueError('Changed report source bytes.')
                return reference, None
            return reference, self._read_presentation_file(path, file.sha256)
        except (ValueError, RuntimeError, OSError) as exc:
            raise _fail('INTERACTIVE_ARTIFACT_UNAVAILABLE') from exc

    def _read_presentation_file(self, path, sha256):
        with _open_matrix_source(path, self._application._workspace.root) as stream:
            data = stream.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError('Changed or unbounded presentation bytes.')
        return data

    @staticmethod
    def _png_content(reference, original):
        from PIL import Image
        if (len(original) < 33 or not original.startswith(b'\x89PNG\r\n\x1a\n')
                or original[12:16] != b'IHDR'):
            raise ValueError('Unsupported figure content.')
        width, height = (int.from_bytes(original[start:start + 4], 'big') for start in (16, 20))
        if not 0 < width * height <= 40_000_000:
            raise ValueError('Unsupported figure bounds.')
        with Image.open(io.BytesIO(original)) as image:
            if image.format != 'PNG' or not 0 < image.width * image.height <= 40_000_000:
                raise ValueError('Unsupported figure bounds.')
            if set(image.info) - {'Software', 'dpi', 'srgb', 'gamma', 'transparency'}:
                raise ValueError('Unsupported figure metadata.')
            if 'Software' in image.info and image.info['Software'] != 'Agent plotting spec v1':
                raise ValueError('Unsupported figure metadata.')
            image.verify()
        return ArtifactContent(reference, 'image/png', reference.download_filename,
            original, reference.sha256, 'accepted_png',
            ('This is the accepted persisted figure, not fresh scientific reconstruction.',))

    def artifact_content(self, session_id, revision_id, handle):
        """Deliver pinned PNG or a labeled safe report projection, never paths.

        Reports retain their original source digest while delivery has its own
        digest. The report projection reads only the existing accepted evidence
        owner and adds no scientific claims, report regeneration or verification.
        """
        reference, original = self._read_artifact(session_id, revision_id, handle)
        try:
            if reference.artifact_type == 'analysis_figure':
                return self._png_content(reference, original)
            if reference.artifact_type != 'analysis_report':
                raise ValueError('Unsupported artifact delivery.')
            revision = self.revision(session_id, revision_id)
            lines = ['Client-safe report projection', '', f'Session: {session_id}', f'Revision: {revision_id}',
                f'Run: {revision.run_id}', f'Turn: {revision.turn_id}',
                f'Original accepted report SHA-256: {reference.sha256}', '',
                'This text projects accepted revision output evidence. It is not the original Markdown report.',
                'No scientific reconstruction or fresh scientific verification was performed.', '']
            size = sum(len(line.encode('utf-8')) + 1 for line in lines)
            for group in revision.result_groups:
                start = len(lines)
                view = group['evidence']
                if view is None:
                    view = self.evidence(session_id, revision_id, group['canonical_output']).to_dict()
                lines.extend([f"Result: {group['label']}",
                    'Accepted output aliases: ' + ', '.join(o['name'] for o in group['outputs']),
                    f"Evidence availability: {view['status']}"])
                if view['reason'] is not None:
                    lines.append(f"Availability reason: {view['reason']}")
                source = view['source']
                if source is not None:
                    lines.extend([f"Tool: {source['tool_name']}", f"Result contract: {source['result_contract']}",
                        f"Evidence SHA-256: {source['evidence_sha256']}",
                        'Accepted verification checks: ' + ', '.join(source['verification_checks'])])
                if source is not None and source['tool_name'] == 'annotate_scATAC_cell_types':
                    from agent.report.analysis_report import render_annotation_facts
                    from .dialogue_evidence import annotation_report_methods
                    facts = {f['field']:f['value'] for f in view['facts'] if f['status'] == 'available'}
                    facts.update(annotation_report_methods(self._application.sessions,
                        session_id, revision_id, group['canonical_output']))
                    lines.extend(['', render_annotation_facts(facts, technical=True), ''])
                for fact in view['facts']:
                    rendered = (json.dumps(_serialize(fact['value']), ensure_ascii=False, allow_nan=False)
                                if fact['status'] == 'available' else fact['reason'] or fact['status'])
                    lines.append(f"{fact['field']} [{fact['status']}]: {rendered}")
                lines.extend(['Limitations:'] + list(view['limitations']) + [''])
                size += sum(len(line.encode('utf-8')) + 1 for line in lines[start:])
                if size > 1_048_576:
                    raise ValueError('Report projection exceeds the byte bound.')
            data = ('\n'.join(lines) + '\n').encode('utf-8')
            if len(data) > 1_048_576:
                raise ValueError('Report projection exceeds the byte bound.')
            return ArtifactContent(reference, 'text/plain; charset=utf-8', reference.download_filename,
                data, hashlib.sha256(data).hexdigest(), 'client_safe_report_projection',
                ('The original accepted report is digest-checked but its raw bytes are not delivered.',
                 'The delivered text is a bounded presentation of existing accepted evidence, not scientific authority.'))
        except (ValueError, TypeError, RuntimeError, OSError, ImportError, SyntaxError) as exc:
            raise _fail('INTERACTIVE_ARTIFACT_UNAVAILABLE') from exc


__all__ = ['InteractiveAgentApplication', 'InteractiveBoundaryError']
