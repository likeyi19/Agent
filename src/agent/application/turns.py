"""Small interaction adapter above the existing Planner, sessions and executor."""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import logging

from agent.schemas import AgentRequest
from agent.schemas.orchestration import _serialize
from agent.orchestration.active_context import ActivePlanningContext, planning_context
from agent.orchestration.planning_model import PlanningModelError
from agent.orchestration.error_policy import safe_message_for
from .session_state import Interaction, SessionConflictError, digest
from .turn_context import snapshot, public_context
from agent.orchestration.planning_diagnostics import log_operation_event
from .turn_decisions import Execute, ExecuteCandidate, Navigate, Clarify, Answer, IntentError, interpret, resolve_relation
from . import scientific_task as tasks

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TurnOutcome:
    kind: str
    status: str
    clarification: Clarify | None = None
    text: str = ""
    scientific: object = None
    guidance: object = None
    error: object = None
    presentation: object = None
    artifacts: tuple = ()
    language: str | None = None
    cluster_refinement: object = None
    visualization_options: object = None


def _update(sessions, turn_id, **changes):
    def change(state):
        updates = dict(interactions=tuple(replace(i, **changes) if i.turn_id == turn_id else i
                                          for i in state.interactions))
        return replace(state, **updates)
    return sessions._store._update(sessions_id(sessions), change)


def sessions_id(sessions):
    return sessions._interaction_session_id


def _failed_admission(sessions, interaction, decision, *, preserve_pending=False):
    _update(sessions, interaction.turn_id, status='failed')


def _terminal(sessions, interaction, clarification):
    captured = _serialize(interaction.snapshot)
    choices = clarification.choices
    if clarification.reason == 'ambiguous_revision':
        choices = tuple(k for k in ('parent', 'previous_active') if k in captured['relations'])
    clarification = replace(clarification, choices=choices,
                            value_required=clarification.reason in {'missing_parameter_value', 'missing_species', 'ambiguous_species',
                                                                   'conflicting_scientific_parameter', 'invalid_parameter_value', 'ungrounded_operand', 'missing_resources', 'missing_fastq_declarations', 'missing_bam_declarations', 'missing_fragments_declarations', 'missing_annotation_declarations'})
    admitted = dict(kind='clarify', **asdict(clarification))
    def change(state):
        # A clarification is an interaction, not an execution checkpoint.
        # Existing navigation-only SessionTurn records remain readable history.
        return replace(state, interactions=tuple(
            replace(i, status='clarification', admitted=admitted) if i.turn_id == interaction.turn_id else i
            for i in state.interactions))
    sessions._store._update(sessions_id(sessions), change)
    return TurnOutcome('clarify', 'clarification', clarification)


def _outcome(sessions, interaction, answerer=None):
    if interaction.presentation is not None:
        from .interactive_schemas import PresentedResponse
        shown = PresentedResponse.from_dict(_serialize(interaction.presentation))
        clarification = None if shown.clarification is None else Clarify(**shown.clarification)
        return TurnOutcome(shown.kind, shown.status, clarification, shown.text,
                           error=shown.error, presentation=shown)
    admitted = {} if interaction.admitted is None else _serialize(interaction.admitted)
    if (interaction.submission is not None and admitted.get('kind') == 'answer'):
        # Interactive retries never regenerate a missing historical response.
        return TurnOutcome('answer', 'unavailable', text='Response unavailable: HISTORICAL_PRESENTATION_MISSING')
    if admitted.get('kind') == 'answer':
        if admitted.get('intent') == 'guidance':
            from .scientific_guidance import answer
            if interaction.status == 'failed':
                return TurnOutcome('answer', 'unavailable', text='Response unavailable: PREVIOUS_RESPONSE_FAILED')
            return answer(sessions, sessions_id(sessions), interaction, answerer)
        if admitted.get('intent') == 'scientific':
            from .scientific_dialogue import answer
            if interaction.status == 'failed':
                return TurnOutcome('answer', 'unavailable', text='Response unavailable: PREVIOUS_RESPONSE_FAILED')
            result = answer(sessions, sessions_id(sessions), interaction, answerer)
            if interaction.status == 'admitted':
                _update(sessions, interaction.turn_id, status='answered' if result.status == 'answered' else 'failed')
            return result
        return TurnOutcome('answer', 'unavailable', text='Response unavailable: HISTORICAL_PRESENTATION_MISSING')
    if interaction.status == 'clarification':

        return TurnOutcome('clarify', 'clarification', Clarify(admitted.get('reason','missing_parameter_value'),
            tuple(admitted.get('choices', ())), admitted.get('value_required', False)))
    state = sessions.load(sessions_id(sessions))
    turn = next((t for t in state.turns if t.turn_id == interaction.turn_id), None)
    if turn is not None and turn.request_id is not None:
        state = sessions.recover(state.session_id, interaction.turn_id)
        return TurnOutcome('execute', state.turn(interaction.turn_id).status)
    if turn is not None and turn.request_id is None and turn.status == 'activated':
        return TurnOutcome('navigate', 'activated')
    return TurnOutcome(admitted.get('kind', 'pending'), interaction.status)


def admit(sessions, interaction, decision):
    return dict(kind='navigate', revision_id=resolve_relation(decision.relation, interaction.snapshot))


def _direct_source_capture(path):
    """Capture bytes without allowing disappearing files to escape the turn."""
    from agent.tools._file_identity import pins as file_entries
    source = dict(source_path=path)
    try:
        source['source_sha256'] = file_entries([path])[0]['sha256']
    except OSError:
        pass
    return source


def _context(sessions, state, interaction, admitted):
    from .dialogue_execution import planning_task
    current = replace(interaction, admitted=admitted)
    if 'selected_candidate' in admitted:
        # Qualify guidance against the captured Session before treating it as admitted.
        from .guidance_selection import execution_context, planning_intent
        context, subjects = execution_context(sessions, state, current, admitted)
    state = replace(state, interactions=tuple(current if i.turn_id == current.turn_id else i
                                               for i in state.interactions))
    objective = current.utterance or admitted['objective']
    if 'selected_candidate' in admitted:
        if not current.preparation:
            objective = planning_intent(state, current, admitted, subjects)
        context = replace(context, task=planning_task(current, state, sessions._application.registry))
    else:
        context, _ = sessions.execution_context_for_interaction(state.session_id, current.turn_id, state=state, allow_unavailable=True)
        context = context or ActivePlanningContext(state.session_id,
            interaction.base_revision_id, interaction.base_generation, ())
    from .dialogue_execution import product_context
    return state, current, replace(context, task=product_context(current, context), parameter_utterance=objective)


def _setting_targets(settings):
    return [{k: _serialize(row[k]) for k in ('step_id', 'tool', 'argument', 'native_function', 'port', 'source')
             if row.get(k) is not None} for row in settings]


def _research(sessions, state, interaction, admitted, task, *, planning, answers=None):
    from .dialogue_execution import execute
    from .structured_parameters import ParameterEditUnavailable
    if task['version']:
        if not planning and (interaction.submission or {}).get('resume_task_id'):
            prior = next(i for i in state.interactions if i.turn_id == task['turn_id'])
            if prior.status == 'admitted' and prior.base_generation != state.generation:
                from .interactive_schemas import ClientError
                error = ClientError('PREPARATION_CONTEXT_CHANGED', 'The interrupted request changed context.')
                _update(sessions, interaction.turn_id, status='failed')
                return TurnOutcome('execute', 'failed', error=error)
        admitted = {**task.get('context', {}), **admitted}
    else:
        task['context'] = {k:_serialize(v) for k,v in admitted.items() if k in (
            'tool','inputs','source_pins','cluster_confirmation','revision_id','registered_input','context','delivery','comparison','visualization','unfulfilled')}
    admitted.update(kind='execute', operation='plan')
    from .interactive_schemas import ClientError
    from .shared_resources import scientific_resource_scope
    from agent.orchestration.prior_outputs import prior_output_store, session_runs
    from agent.orchestration.planner import PlannerError
    from agent.orchestration.semantic_compiler import SemanticPlanCompileError
    from .local_resources import file_handle, source_field_choices
    from .dialogue_execution import captured_input_group
    app = sessions._application
    reference_owner = getattr(sessions, '_reference_resources', None)
    if not task['version']:
        pins = getattr(sessions, '_direct_files', None)
        if pins is None and not (interaction.submission or {}).get('registered_input'):
            pins = _capture_files(admitted['inputs'])
        if pins:
            task['context']['source_pins'] = admitted['source_pins'] = pins
    record = dict(version=4, task_id=task['task_id'], task_version=task['version'] + 1)
    admitted['objective'] = task['objective']
    admitted['request_id'] = 'turn-' + digest(dict(session=state.session_id, turn=interaction.turn_id))
    admitted.setdefault('input_results', [])
    state, current, context = _context(sessions, state, interaction, admitted)
    if 'selected_candidate' in admitted:
        task['objective'] = admitted['objective'] = context.parameter_utterance
    files = dict(sessions._files)
    library = reference_owner and reference_owner.library
    if library:
        from .shared_resources import object_member
        for entry in sessions._library_entries:
            if entry['kind'] == 'object':
                files.setdefault(entry['resource']['object_id'], object_member(entry))
    request, workspace = app._prepare_request(AgentRequest(admitted['request_id'], context.parameter_utterance, admitted['inputs']))
    with (scientific_resource_scope(library), prior_output_store(app.run_store),
          session_runs(t.run_id for t in state.turns if t.run_id)):
        try:
            if planning:
                source_group = captured_input_group(current)
                handles = admitted.get('input_files', [file_handle(m) for m in source_group.members] if source_group else [])
                visible = dict(context.task)
                if admitted.get('arguments'):
                    visible['structured_parameters'] = _setting_targets(admitted['arguments'])
                resources = getattr(sessions, '_resource_summaries', ())
                if resources:
                    visible['shared_resources'] = resources
                if task['version']:
                    visible['current_task'] = tasks.public_task(task, detailed=True)
                members = [files[h] for h in handles if h in files and not files[h].get('shared')]
                if members:
                    visible['selected_sources'] = [
                        dict({k:v for k,v in row.items() if k not in ('resource_id','source_sha256')}, position=i)
                        for i, row in enumerate(source_field_choices(members, observed=sessions._observed_fields), 1)]
                offered = {h:m for h,m in files.items() if h in handles or m.get('shared')}
                with planning_context(replace(context, task=visible, files=offered, resources=sessions._resources)):
                    decision = app.runtime.planner.acquire_candidate(request, app.registry).attempt.decision
                if task['version']:
                    task, revisions = tasks.revised_task(sessions, state, interaction, task, decision)
                    if revisions:
                        admitted.update(revisions)
                        record.update(task_id=task['task_id'], task_version=1)
                tasks.apply_proposal(task, decision, app.registry, turn_id=interaction.turn_id)
                if 'source_pins' in task['context']:
                    admitted['source_pins'] = task['context']['source_pins']
                if admitted.get('implementation_evidence') and not any(
                        op['tool_name'] == admitted['tool'] for op in task['operations']):
                    raise SemanticPlanCompileError('INVALID_REQUEST_BINDING', 'Plan omitted the requested implementation.')
            for field in ('delivery', 'comparison', 'visualization', 'unfulfilled'):
                if field in admitted:
                    task['context'][field] = _serialize(admitted[field])
            admitted['objective'] = task['objective']
            if not task['operations']:
                task['context'] = dict(tool=admitted['tool'], inputs={})
                admitted.pop('source_pins', None)
            ready, requirements, errors, declarations = tasks.runnable(sessions, state, current, task,
                request, replace(context, files=files), admitted, record)
        except ParameterEditUnavailable as exc:
            _update(sessions, interaction.turn_id, status='failed')
            return TurnOutcome('execute', 'failed', error=ClientError('INVALID_REQUEST_BINDING', str(exc)))
        except (PlannerError, SemanticPlanCompileError) as exc:
            _update(sessions, interaction.turn_id, status='failed', admitted=admitted)
            return TurnOutcome('execute', 'failed', text=str(exc), error=ClientError(exc.code, str(exc)))
    if answers:
        record['answers'] = answers
    status = 'admitted' if ready else 'failed' if errors else 'clarification' if requirements else 'answered'
    current = tasks.publish(sessions, state, interaction, task, declarations=declarations, status=status, preparation=record, admitted=admitted)
    while ready:
        try:
            outcome = execute(sessions, interaction, admitted, calls=ready, work=task, delivery=context.task,
                              state=current, effective=request, workspace=workspace)
        except PlannerError as exc:
            # A named preflight failure happens before reservation. Never retry a submitted call.
            key = exc.diagnostic_fields.get('step_id')
            if key not in {s.step_id for s in ready}:
                raise
            ready = tasks.reject_call(task, ready, key, exc.code)
            errors.append((key, ClientError(exc.code, str(exc))))
            def record_rejection(live):
                if live.current_task != current.current_task or live.generation != current.generation:
                    raise SessionConflictError('Task changed during preflight.')
                return replace(live, tasks={**live.tasks, task['task_id']:task},
                    interactions=tuple(replace(i, status='failed') if i.turn_id == interaction.turn_id and not ready
                                       else i for i in live.interactions))
            current = sessions._store._update(state.session_id, record_rejection)
            continue
        if errors and not outcome.error:
            return replace(outcome, status='failed', error=errors[0][1])
        return outcome
    if errors:
        key, error = errors[0]
        return TurnOutcome('execute', 'failed', text=key + ' · ' + error.message, error=error)
    if requirements:
        names = tuple(r['step_id'] + '.' + r['argument'] for r in requirements)
        return TurnOutcome('clarify','clarification',Clarify('missing_parameter_value', names, True))
    if (interaction.submission or {}).get('resume_task_id'):
        return TurnOutcome('answer', 'answered')
    if tasks.pending(task):
        return TurnOutcome('answer', 'answered', text='Pending operations are waiting for their upstream results.')
    return TurnOutcome('answer','answered',text='The pending operations have been withdrawn.')


def _capture_files(values):
    from agent.schemas.orchestration import argument_items
    paths = {v for name, _, v in argument_items(values)
             if name.endswith(('_path', '_paths')) and isinstance(v, str)}
    return [_direct_source_capture(p) for p in sorted(paths)]


def retry_context(sessions, values, input_sets):
    """Pin direct file inputs before interpretation. Registrations already pin bytes."""
    sessions._direct_files = _capture_files(values)
    return digest(dict(inputs=[item.definition() for item in input_sets],files=sessions._direct_files))


def respond(sessions, session_id, turn_id, utterance, *, interpreter, expected_generation=None,
            answerer=None, predecessor_turn_id=None, execution_inputs=None, submission=None,
            input_sets=(), reference_resources=None, retry=None):
    # AnalysisSessions.respond supplies a per-call facade over the shared store.
    sessions._interaction_session_id = session_id
    answerer = interpreter if answerer is None else answerer
    if type(utterance) is not str or (not utterance.strip() and not (submission or {}).get('resume_task_id') and not (submission or {}).get('rerun_revision_id') and not (submission or {}).get('parameter_overrides') and not (submission or {}).get('clarification_choice')):
        raise ValueError('A bounded nonempty utterance is required.')
    try:
        state = sessions.load(session_id)
    except (ValueError, RuntimeError, OSError):
        return TurnOutcome('answer', 'unavailable', text='Response unavailable: EVIDENCE_UNAVAILABLE')
    existing = next((i for i in state.interactions if i.turn_id == turn_id), None)
    if retry is not None:
        # Only the leased client can open a new attempt. Reuse the original
        # capture and the preceding conversation, including the question head.
        if existing != retry or existing is not state.interactions[-1]:
            raise SessionConflictError('Retry target changed.')
    if existing is None or retry is not None:
        from .local_resources import LocalResourceAdmission
        from .shared_resources import resource_evidence
        owner = reference_resources or LocalResourceAdmission(sessions._application._workspace)
        sessions._registrations = owner.session_records(session_id)
        sessions._library_entries = owner.library.entries() if owner.library else ()
        sessions._resources = resource_evidence(input_sets, sessions._library_entries, sessions._registrations)
    registered = (submission or {}).get('registered_input')
    direct = {} if registered else (submission or {}).get('execution_inputs', {})
    if (existing is None or retry is not None) and registered and registered.get('attachment_candidates'):
        # A configured request can supply inputs alongside any registered files.
        # Keep its original identity. Component choices are resolved at the consuming port.
        choice = registered.get('resource_choice')
        if choice:
            selected = next((item for item in input_sets if item.input_set_id == choice['input_set_id']), None)
            if selected is None or selected.resource_choice() != choice:
                raise SessionConflictError('Selected operator inputs changed.')
            if selected.input_set_id not in sessions._resources:
                direct = execution_inputs = selected.inputs()
    if retry is not None:
        if retry_context(sessions, direct, input_sets) != existing.snapshot.get('retry_context_sha256'):
            raise SessionConflictError('Captured retry inputs changed.')
        interaction = existing.restart_provider_attempt()

        def restart(current):
            if current != state:
                raise SessionConflictError('Retry context changed.')
            return replace(current, interactions=(*current.interactions[:-1], interaction))
        captured_state = sessions._store._update(session_id, restart, retry_turn_id=turn_id)
        state = replace(state, interactions=state.interactions[:-1])
        if existing.admitted:
            if existing.admitted.get('kind') == 'answer':
                _update(sessions, turn_id, admitted=existing.admitted, status='admitted')
                return _answer_admitted(sessions,interaction,existing.admitted,answerer)
        from .responses import conversation_language
        return _respond_captured(sessions, state, captured_state, interaction, _serialize(existing.snapshot),
            submission, execution_inputs, reference_resources, interpreter, answerer,
            conversation_language(state.interactions))
    if existing is not None:
        if existing.utterance != utterance: raise SessionConflictError('Interaction identity changed.')
        if _serialize(existing.submission) != _serialize(submission):
            raise SessionConflictError('Interaction submission changed.')
        if predecessor_turn_id is not None and existing.snapshot.get('dialogue', {}).get('predecessor') != predecessor_turn_id:
            raise SessionConflictError('Interaction predecessor changed.')
        if (execution_inputs is not None and existing.admitted is not None
                and (existing.admitted.get('operation') == 'plan' or 'parameter_continuation' in existing.admitted)):
            fingerprint = existing.admitted.get('parameter_received_inputs_sha256',
                existing.admitted.get('arguments_received_inputs_sha256', existing.admitted.get('argument_received_inputs_sha256')))
            if existing.submission is None and fingerprint is not None:
                matches = digest(_serialize(execution_inputs)) == fingerprint
            else:
                expected_inputs = ((existing.submission or {}).get('execution_inputs', {})
                    if existing.submission is not None
                    else existing.admitted['inputs'])
                matches = _serialize(execution_inputs) == _serialize(expected_inputs)
            if not matches:
                raise SessionConflictError('Execution inputs changed on retry.')
        return _outcome(sessions, existing, answerer)
    if any(t.turn_id == turn_id for t in state.turns): raise SessionConflictError('Turn identity already used.')
    generation = state.generation if expected_generation is None else expected_generation
    if generation != state.generation: raise SessionConflictError('Session generation changed.')
    try:
        captured = snapshot(sessions, state)
        if (submission or {}).get('profile_id'):
            captured['retry_context_sha256'] = retry_context(sessions, direct, input_sets)
        from .scientific_dialogue import capture as dialogue_capture
        captured['dialogue'] = dialogue_capture(sessions, state, captured, predecessor_turn_id)
        captured['dialogue']['direct'] = True
    except SessionConflictError:
        raise
    except (ValueError, RuntimeError, OSError, KeyError):
        return TurnOutcome('answer', 'unavailable', text='Response unavailable: EVIDENCE_UNAVAILABLE')
    from .responses import conversation_language
    inherited_language = conversation_language(state.interactions)
    interaction = Interaction(turn_id, utterance, state.active_revision_id, generation, captured,
                              submission=submission, language=inherited_language or 'en', language_source='inherited')
    def capture(current):
        if (current.generation != generation or current.interactions != state.interactions
                or current.turns != state.turns):
            raise SessionConflictError('Interaction capture raced with another turn.')
        return replace(current, interactions=current.interactions+(interaction,))
    captured_state = sessions._store._update(session_id, capture)
    return _respond_captured(sessions, state, captured_state, interaction, captured, submission, execution_inputs,
        reference_resources, interpreter, answerer, inherited_language)


def _answer_admitted(sessions, interaction, admitted, model):
    current = replace(interaction, admitted=admitted)
    if admitted.get('intent') == 'guidance':
        from .scientific_guidance import answer
        return answer(sessions, sessions_id(sessions), current, model)
    from .scientific_dialogue import answer
    result = answer(sessions, sessions_id(sessions), current, model)
    _update(sessions, interaction.turn_id, status=('clarification' if result.clarification else
            'answered' if result.status in {'answered', 'unsupported'} else 'failed'))
    return result


def _respond_captured(sessions, state, captured_state, interaction, captured, submission, execution_inputs,
                      reference_resources, interpreter, answerer, inherited_language):
    session_id, generation = state.session_id, state.generation
    turn_id, utterance = interaction.turn_id, interaction.utterance
    from . import cluster_refinement
    from .local_resources import LocalResourceAdmission, ResourceAdmissionError, group_member, file_handle, group_sources, FILE_TYPES, file_description
    from .dialogue_execution import captured_input_group
    from .operation_questions import typed_answer
    from .turn_context import result_groups, result_descriptions
    from .visualization_selection import typed_answer as select_coloring
    selected_plot = select_coloring(sessions, interaction, state, answerer)
    if selected_plot is not None:
        return selected_plot
    registrations = sessions._registrations
    binding = captured_input_group(interaction)
    members = binding.members if binding else ()
    sessions._files = {file_handle(m):m for m in (group_member(r) for r in registrations)
                       if m['input_type'] in FILE_TYPES}
    private = set(sessions._files)
    sessions._files.update({file_handle(m):m for m in members})
    for handle, item in state.objects.items():
        if handle not in sessions._files and 'registration' in item:
            owner = reference_resources or LocalResourceAdmission(sessions._application._workspace)
            try:
                record = owner.load(handle.removeprefix('source.'))
            except ResourceAdmissionError:
                continue
            if record.session_id is None and record.record_sha256 == item['registration']:
                sessions._files[handle] = group_member(record)
    sessions._shared = {file_handle(m):m['record_sha256'] for m in members if file_handle(m) not in private}
    library = reference_resources and reference_resources.library
    sessions._observed_fields = {}
    if cluster_refinement.is_confirmation(submission):
        return cluster_refinement.confirm(sessions, interaction, state)
    task_id = (submission or {}).get('resume_task_id') or state.active_task_id
    choice = (submission or {}).get('clarification_choice') or {}
    if 'handles' in choice or choice.get('handle', '').startswith('spp.'):
        task_id = next(((i.preparation or {}).get('task_id') for i in state.interactions
                        if i.turn_id == choice.get('question_turn_id')), None)
    task = _serialize(state.tasks.get(task_id))
    answers = typed_answer(sessions, interaction, state, task)
    if interaction.failed_attempts:
        admitted = _serialize(interaction.failed_attempts[-1].get('admitted') or {})
        if admitted.get('operation') == 'plan':
            if not admitted.get('editing_task'):
                task = tasks.new_task(state,interaction)
            elif task is None or admitted['editing_task'] != task['task_id']:
                raise SessionConflictError('The selected task changed before retry.')
            return _research(sessions,captured_state,interaction,admitted,task,planning=True,answers=answers)
    if not utterance.strip() and not (submission or {}).get('rerun_revision_id'):
        rechecking_files = task and submission.get('resume_task_id') and any(
            tasks.can_recheck(op) for op in task['operations'])
        if not task or not (tasks.pending(task) or rechecking_files):
            if (submission or {}).get('resume_task_id'):
                from .interactive_schemas import ClientError
                error = ClientError('PREPARATION_RESUME_UNAVAILABLE', 'No pending operation to resume.')
                _update(sessions, turn_id, status='failed')
                return TurnOutcome('answer', 'failed', error=error)
            raise SessionConflictError('No pending task.')
        if submission.get('resume_task_id') and submission.get('parameter_overrides'):
            from .operation_questions import apply_reference
            previous = next(i for i in state.interactions if i.turn_id == task['turn_id'])
            if len(submission['parameter_overrides']) != 1:
                raise SessionConflictError('Select one reference for the current question.')
            apply_reference(task, previous, submission['parameter_overrides'][0], turn_id)
        elif answers is None and not submission.get('resume_task_id'):
            if not (submission or {}).get('parameter_overrides'):
                raise SessionConflictError('No operation changes were supplied.')
            for row in submission['parameter_overrides']:
                op = tasks.pending(task).get(row.get('step_id'))
                if not op or row['tool'] != op['tool_name']:
                    raise SessionConflictError('The selected pending operation changed.')
                if row.get('native_function') and row['native_function'] != tasks.selected_function(op):
                    raise SessionConflictError('The selected function changed.')
                tasks.set_value(op,row['argument'],row['value'],turn_id)
        return _research(sessions,captured_state,interaction,{},task,planning=False,answers=answers)
    if (submission or {}).get('rerun_revision_id'):
        from .structured_parameters import revise_task, ParameterEditUnavailable
        try:
            task = tasks.new_task(state, interaction)
            admitted = revise_task(sessions, interaction, task)
            return _research(sessions, captured_state, interaction, admitted, task, planning=False)
        except ParameterEditUnavailable as exc:
            _update(sessions, turn_id, status='failed')
            return TurnOutcome('execute', 'failed', text=str(exc))
    decision = None
    diagnostic_context = (session_id, turn_id)
    diagnostic_stage = 'preparation'
    try:
        visible = public_context(captured)

        from .scientific_dialogue import public as dialogue_public
        files = {m['resource_id']:dict(source=h, label=m['label']) for h,m in sessions._files.items()}
        groups = result_groups(captured, state)
        sessions._offered_turn = turn_id
        sessions._offered_groups = groups
        visible['dialogue'] = dialogue_public(captured, state, sessions._application.registry,
                                              sessions=sessions, groups=groups, files=files,
                                              execution_inputs=execution_inputs)
        from .responses import discussion_history
        visible['dialogue']['discussion_history'] = discussion_history(state, turn_id, captured['dialogue']['predecessor'])
        from .turn_context import ordinary_clarification
        ordinary = ordinary_clarification(captured, state)
        if ordinary:
            visible['dialogue']['ordinary_clarification'] = ordinary

        if task:
            visible['dialogue']['current_task'] = tasks.public_task(task)
        other_tasks = [dict(task_id=t['task_id'], objective=t['objective'])
                       for t in state.tasks.values() if t['task_id'] != task_id and t.get('objective')
                       and tasks.pending(t)]
        if other_tasks:
            visible['dialogue']['pending_tasks'] = other_tasks
        if task and tasks.pending(task):
            from .preparation_state import choices
            from .dialogue_evidence import _unsafe_fact_value
            head = next(i for i in state.interactions if i.turn_id == task['turn_id'])
            offered = [{k:row[k] for k in ('handle','tool','step_id','argument','label')}
                       for row in choices(head) if 'choice_identity' in row
                       and not _unsafe_fact_value(row['label'])]
            if offered:
                visible['dialogue']['current_task']['choices'] = offered
        from .dialogue_execution import scientific_capabilities
        sessions._observed_fields = {r['resource_id']:r for r in captured['dialogue'].get('source_fields', ())}
        visible['dialogue']['capabilities'] = scientific_capabilities(sessions._application.registry)
        if reference_resources is not None and reference_resources.library is not None:
            visible['dialogue']['shared_resources'] = library.overview(sessions._library_entries, components=sessions._resources)

        if members:
            visible['dialogue']['selected_sources'] = group_sources(binding)
            visible['dialogue']['current_turn_sources'] = [file_handle(m) for m in members]
        if sessions._resources:
            resources = visible['dialogue'].setdefault('shared_resources', [])
            known = {row['id'] for row in resources}
            for identity, row in sessions._resources.items():
                if row and identity not in known:
                    resources.append(dict(id=identity, label=row['label'], species=row['species'],
                                          assembly=row['assembly'], components=sorted(row['components'])))
            chosen = ((submission or {}).get('registered_input') or {}).get('resource_choice', {}).get('input_set_id')
            for row in resources:
                if chosen == row['id']:
                    row['selected'] = True
        sessions._resource_summaries = visible['dialogue'].get('shared_resources', ())
        earlier = [file_description(m)
                   for h,m in sessions._files.items() if m not in members]
        if earlier:
            visible['dialogue']['session_files'] = earlier
        settings = () if answers is not None else (submission or {}).get('parameter_overrides', ())
        if settings:
            visible['dialogue']['structured_parameters'] = _setting_targets(settings)
            visible['dialogue']['structured_parameter_instruction'] = (
                'These are explicit researcher settings already captured by the application. '
                'Use the selected tool/function scope to understand the task. Do not reconstruct '
                'these settings as text declarations or ask for their values; application binding owns them.')
        from .structured_parameters import selected_groups
        chosen_groups = selected_groups(groups, (submission or {}).get('selected_results', ()))
        if chosen_groups:
            visible['dialogue']['selected_input_results'] = [row['handle'] for row in chosen_groups]
            visible['dialogue']['selected_input_instruction'] = (
                'selected_input_results records the interface selection in order. '
                'Use the request to identify the relevant operands and question targets.')
        diagnostic_stage = 'interpretation'

        from .guidance_selection import selected_candidate
        decision = selected_candidate(interaction)
        if decision is None:
            from .structured_parameters import resolve_sources
            authoritative = resolve_sources(settings, binding)
            from .shared_resources import scientific_resource_scope
            resources = getattr(sessions, '_reference_resources', None)
            def object_details(handles):
                from .local_resources import source_field_choices
                requested = [g for g in groups if g['handle'] in handles]
                details = result_descriptions(sessions, state, captured, groups=requested) if requested else []
                by_handle = {row['handle']: row for row in details}

                if task:
                    requested_ops = [h['operation'] for h in handles if isinstance(h, dict)]
                    if requested_ops:
                        for op in tasks.public_task(task, detailed=True)['operations']:
                            if op['step_id'] in requested_ops:
                                by_handle[('operation', op['step_id'])] = op
                current = [sessions._files[h] for h in handles if isinstance(h,str) and h in sessions._files]
                if current:
                    for row in source_field_choices(current, observed=sessions._observed_fields):
                        by_handle[row['source']] = row
                return [{k: v for k, v in by_handle[('operation', h['operation']) if isinstance(h,dict) else h].items()
                         if k not in ('resource_id', 'source_sha256')}
                        for h in handles]

            with scientific_resource_scope(resources.library if resources else None):
                decision, language = interpret(interpreter, utterance, visible, registry=sessions._application.registry,
                    diagnostic_context=diagnostic_context, authoritative=authoritative, include_language=True,
                    inherited_language=inherited_language, object_details=object_details)
            if language is not None:
                _update(sessions, turn_id, language=language, language_source='authored')
                interaction = replace(interaction, language=language, language_source='authored')

        from .structured_parameters import merge_decision
        if answers is None:
            decision = merge_decision(decision,interaction,sessions._application.registry)
        subject = decision.scientific if isinstance(decision, Answer) and decision.intent == 'scientific' else decision
        offered_fields = list(sessions._observed_fields.values())
        projection = dict(captured['dialogue'])
        if offered_fields:
            projection['source_fields'] = offered_fields
        if groups:
            drawing = getattr(subject, 'visualization', None)
            if drawing:
                from .dialogue_execution import visualization_operands
                requested = {obj[field].partition(':')[0] for obj, field, _ in visualization_operands(drawing)}
                picked = [g for g in groups if g['handle'] in requested]
                descriptions = result_descriptions(sessions, state, captured, groups=picked)
            else:
                descriptions = ()
            results = {g['handle']: dict(handle=g['handle']) for g in groups}
            results.update((row['handle'], row) for row in descriptions)
            projection.update(results=list(results.values()), outputs=[m for g in groups for m in g['members']])
        if groups or offered_fields:
            interaction = replace(interaction, snapshot=dict(captured, dialogue=projection))
        diagnostic_stage = 'admission'

        if isinstance(decision, Execute):
            from .scientific_guidance import references_candidate
            from .guidance_selection import candidates
            refs = candidates(state.interactions, captured)
            origin = refs[0]['origin_turn_id'] if refs else captured['dialogue']['predecessor']
            prior = next((i for i in state.interactions if i.turn_id == origin), None)
            if references_candidate(interaction, prior):
                raise IntentError('unsupported_intent')
        if isinstance(decision, Clarify):
            from .turn_decisions import PARAMETER_CLARIFICATION_REASONS
            if decision.reason in PARAMETER_CLARIFICATION_REASONS:
                from .turn_decisions import parameter_choice_offers
                offered_parameters = parameter_choice_offers(visible)
                if not decision.choices or any(name not in offered_parameters for name in decision.choices):
                    raise IntentError('invalid_decision')
            if decision.reason == 'unavailable_model_condition':
                conditions = tuple(model['family'] + ': ' + ', '.join(model['conditions'])
                                   for model in visible['dialogue'].get('shared_resources', ()) if 'conditions' in model)
                decision = Clarify(decision.reason, conditions)
            return _terminal(sessions, interaction, decision)
        elif isinstance(decision, Answer):
            if decision.intent == 'guidance':
                from .scientific_guidance import admit as admit_guidance
                admitted = admit_guidance(sessions, interaction, decision.guidance)
            elif decision.intent == 'scientific':
                from .scientific_dialogue import admit as admit_scientific
                admitted = admit_scientific(sessions, interaction, decision.scientific)
        elif isinstance(decision, ExecuteCandidate):
            from .guidance_selection import admit as admit_candidate
            admitted = admit_candidate(sessions, interaction, decision, execution_inputs)
        elif isinstance(decision, Execute):
            from .dialogue_execution import admit as admit_execution

            admitted = admit_execution(sessions,interaction,decision,execution_inputs)
            if decision.task_id:
                if decision.task_id != task_id:
                    if answers is not None:
                        raise IntentError('invalid_prerequisite')
                    task = _serialize(state.tasks.get(decision.task_id))
                if not task or not task.get('objective'):
                    raise SessionConflictError('Task selection changed.')
                admitted.pop('inputs',None)
                admitted['editing_task'] = decision.task_id
                if decision.step_id:
                    op = tasks.pending(task).get(decision.step_id)
                    if not op or any(d.tool != op['tool_name'] for d in decision.arguments):
                        raise IntentError('invalid_prerequisite')
                    if decision.choice:
                        if (answers is not None or decision.target != op['tool_name'] or
                                not any(c['handle'] == decision.choice and c['step_id'] == decision.step_id
                                        for c in offered)):
                            raise IntentError('invalid_prerequisite')
                        answers = typed_answer(sessions, interaction, state, task, choice=decision.choice)
                    admitted['argument_step'] = decision.step_id
                    return _research(sessions,captured_state,replace(interaction, snapshot=captured),admitted,task,planning=False,answers=answers)
            else:
                task = tasks.new_task(state, interaction)
        else:
            admitted = admit(sessions,interaction,decision)
        interaction = replace(interaction,snapshot=captured)
        if admitted.get('tool') == 'merge_clusters':
            current = _update(sessions,turn_id,admitted=admitted,status='admitted')
            return cluster_refinement.review(sessions,current,replace(interaction,admitted=admitted),None,answerer)
        if admitted.get('operation') == 'plan':
            if isinstance(decision,ExecuteCandidate):
                task = tasks.new_task(state, interaction)
            return _research(sessions,captured_state,interaction,admitted,task,planning=True,answers=answers)
    except Exception as exc:
        log_operation_event(logger, 'turn.boundary_failed', context=diagnostic_context,
            stage=diagnostic_stage, error=exc, kind=None if decision is None else type(decision).__name__,
            reason=getattr(exc, 'diagnostic_reason', None) or getattr(exc, 'reason', None),
            operand=getattr(exc, 'operand', None), proposal=decision,
            registry=sessions._application.registry)
        from .local_resources import ResourceAdmissionError
        if isinstance(exc, ResourceAdmissionError):
            _failed_admission(sessions, interaction, decision)
            return TurnOutcome('execute', 'failed', text=exc.message, error=exc.error)
        if isinstance(exc, PlanningModelError):
            from .interactive_schemas import ClientError
            code = exc.classified_code
            error = ClientError(code, safe_message_for(code))
            _failed_admission(sessions, interaction, decision,
                preserve_pending=diagnostic_stage == 'interpretation')
            return TurnOutcome('execute', 'failed', text=error.message, error=error)
        if not isinstance(exc, IntentError):
            # Preparation and application failures are not model decisions.
            # The interactive boundary owns their sanitized presentation.
            _failed_admission(sessions, interaction, decision)
            raise
        reason = exc.reason
        if (reason in {'invalid_decision', 'invalid_reference', 'invalid_prerequisite',
                       'unsupported_intent', 'unavailable_context'}
                and getattr(exc, 'diagnostic_reason', None) != 'incompatible_scientific_reference'):
            from agent.locales import message
            from .interactive_schemas import ClientError
            _failed_admission(sessions, interaction, decision,
                preserve_pending=diagnostic_stage == 'interpretation')
            if reason == 'unavailable_context' and (isinstance(decision, Answer) or diagnostic_stage == 'preparation'):
                error = ClientError('INTERACTIVE_REFERENCE_INVALID',
                    message('en', 'error.savedEvidence'))
                return TurnOutcome('answer', 'unavailable', text=error.message, error=error)
            error = ClientError('INTERACTIVE_INTENT_BINDING_INVALID',
                message('en', 'error.intentBinding'))
            return TurnOutcome('answer' if isinstance(decision, Answer) else 'execute',
                               'failed', text=error.message, error=error)
        return _terminal(sessions, interaction, Clarify(reason, exc.parameters))
    changes = dict(admitted=admitted, status='admitted')
    state = _update(sessions, turn_id, **changes)
    try:
        if isinstance(decision, Answer):
            return _answer_admitted(sessions, interaction, admitted, answerer)
        if isinstance(decision, Navigate):
            sessions.switch(session_id, turn_id, admitted['revision_id'], expected_generation=generation)
            _update(sessions, turn_id, status='navigated')
            return TurnOutcome('navigate', 'activated')
        raise IntentError('unsupported_intent')
    except Exception:
        _update(sessions, turn_id, status='failed')
        raise
