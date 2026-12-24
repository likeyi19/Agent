"""Small interaction adapter above the existing Planner, sessions and executor."""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import logging

from agent.schemas.orchestration import _serialize
from agent.orchestration.planning_model import PlanningModelError
from agent.orchestration.error_policy import safe_message_for
from .session_state import Interaction, SessionConflictError, digest
from .turn_context import snapshot, public_context
from .preparation_state import captured_owner as captured_source_owner
from agent.orchestration.planning_diagnostics import log_operation_event
from .turn_decisions import (Execute, ExecuteCandidate, ContinueTask, Navigate, Clarify, Answer, ParameterAnswer, RequestRoles, RoleAnswer, RequestResources, ResourceAnswer, IntentError, DeclarationGroundingError, interpret,
                             resolve_relation)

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
        record = changes.get('preparation')
        if record is not None and record['previous'] is not None:
            from .preparation_state import head
            previous = head(tuple(i for i in state.interactions if i.turn_id != turn_id), record['task_id'])
            if previous is None or previous.turn_id != record['previous']:
                raise SessionConflictError('Preparation answer raced with another continuation.')
        updates = dict(interactions=tuple(replace(i, **changes) if i.turn_id == turn_id else i
                                          for i in state.interactions))
        return replace(state, **updates)
    return sessions._store._update(sessions_id(sessions), change)


def sessions_id(sessions):
    return sessions._interaction_session_id


def _failed_admission(sessions, interaction, decision, *, preserve_pending=False):
    changes = dict(status='failed')
    reference = interaction.snapshot.get('prerequisite')
    if reference and (preserve_pending or isinstance(decision, (Clarify, ParameterAnswer, RoleAnswer, ResourceAnswer))):
        # Failed binding is not authority to retry. A later explicit reply can
        # still address the same pending objective and last valid association.
        changes['prerequisite'] = {k: _serialize(v) for k, v in reference.items()
                                   if k != 'predecessor_turn_id'}
    _update(sessions, interaction.turn_id, **changes)


def _terminal(sessions, interaction, clarification):
    captured = _serialize(interaction.snapshot)
    choices = clarification.choices
    prerequisite = None
    species_reason = clarification.reason in {'missing_species', 'ambiguous_species', 'unsupported_species', 'conflicting_species'}
    parameter_reason = clarification.reason in {'conflicting_scientific_parameter', 'invalid_parameter_value', 'ungrounded_operand'}
    reference = captured.get('prerequisite')
    if reference is not None and reference['field'] == 'parameters' and reference.get('native_failure'):
        prerequisite = {k: _serialize(v) for k, v in reference.items() if k != 'predecessor_turn_id'}
        choices = tuple(reference['missing'])
    elif species_reason:
        if clarification.reason == 'missing_species':
            # Only compiler diagnosis creates a new durable missing declaration.
            clarification = Clarify('invalid_prerequisite')
        else:
            # A fresh semantic refusal owns no pending request or execution.
            choices = ('human', 'mouse')
    if clarification.reason == 'ambiguous_revision':
        choices = tuple(k for k in ('parent', 'previous_active') if k in captured['relations'])
    clarification = replace(clarification, choices=choices,
                            value_required=clarification.reason in {'missing_parameter_value', 'missing_species', 'ambiguous_species',
                                                                   'conflicting_scientific_parameter', 'invalid_parameter_value', 'ungrounded_operand', 'missing_input_roles', 'missing_resources', 'missing_fastq_declarations', 'missing_bam_declarations', 'missing_fragments_declarations', 'missing_annotation_declarations'})
    admitted = dict(kind='clarify', **asdict(clarification))
    def change(state):
        # A clarification is an interaction, not an execution checkpoint.
        # Existing navigation-only SessionTurn records remain readable history.
        return replace(state, interactions=tuple(
            replace(i, status='clarification', admitted=admitted, prerequisite=prerequisite) if i.turn_id == interaction.turn_id else i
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
        if admitted.get('kind') == 'request_resources':
            from .resource_continuation import offers
            from .input_sets import ScientificInputSet
            choices = tuple(c['label'] for c in offers(interaction.submission,
                tuple(ScientificInputSet(**_serialize(r)) for r in admitted['resource_catalog'])))
            return TurnOutcome('clarify', 'clarification', Clarify('missing_resources', choices, True))
        if admitted.get('kind') == 'request_roles':
            assigned = {(r['tool'], r['port']) for r in admitted['roles']}
            choices = tuple(r['tool'] + '.' + r['port'] for r in admitted['required_roles']
                            if (r['tool'], r['port']) not in assigned)
            return TurnOutcome('clarify', 'clarification', Clarify('missing_input_roles', choices, True))
        if admitted.get('kind') == 'execute' and interaction.prerequisite is None:
            if 'parameter_scope' in admitted:
                return TurnOutcome('clarify', 'clarification', Clarify('ambiguous_parameter'))
            from .dialogue_execution import parameter_scope_choices
            state = sessions.load(sessions_id(sessions))
            run = sessions._application.run_store.load(admitted['request_id'] + ':run')
            if not any(error.code == 'AMBIGUOUS_PARAMETER_SCOPE' for error in run.errors):
                raise IntentError('invalid_prerequisite')
            return TurnOutcome('clarify', 'clarification', Clarify('ambiguous_parameter',
                parameter_scope_choices(admitted, state.interactions,interaction=interaction)))
        if interaction.prerequisite is not None and admitted.get('kind') == 'execute':
            if interaction.prerequisite['field'] == 'resources':
                from .resource_continuation import offers
                from .input_sets import ScientificInputSet
                choices = tuple(c['label'] for c in offers(interaction.submission,
                    tuple(ScientificInputSet(**_serialize(r)) for r in admitted['resource_catalog'])))
                return TurnOutcome('clarify', 'clarification', Clarify('missing_resources', choices, True))
            if interaction.prerequisite['field'] == 'parameters':
                return TurnOutcome('clarify', 'clarification', Clarify('missing_parameter_value',
                    tuple(interaction.prerequisite['missing']), True))
            return TurnOutcome('clarify', 'clarification', Clarify('missing_species', ('human', 'mouse'), True))
        return TurnOutcome('clarify', 'clarification', Clarify(admitted['reason'],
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


def _execute_prepared(sessions, interaction, admitted, prepared):
    from .dialogue_execution import execute
    state = _update(sessions, interaction.turn_id, admitted=admitted, status='admitted')
    return execute(sessions, interaction, admitted, prepared=prepared, state=state)


def _prepare_research(sessions, interaction, admitted, *, record=None, intake_needs=None, intake_owner=None):
    from .scientific_preparation import prepare
    from .local_resources import ResourceAdmissionError
    from .interactive_schemas import ClientError
    # Keep only the observation used by an offered-field declaration for replay.
    requested = {a['source'] for a in admitted.get('arguments', ()) if a.get('mode') == 'offered'}
    if requested:
        binding = admitted.get('annotation_sources') or admitted.get('registered_input') or {}
        observed = getattr(sessions, '_observed_fields', {})
        fields = [dict(observed[m['resource_id']], source=f'source.{i}')
                  for i, m in enumerate(binding.get('members', ()))
                  if f'source.{i}' in requested and m['resource_id'] in observed]
        if fields:
            admitted['source_fields'] = fields
    recoverable = record is not None and record['candidate_id'] is not None and (
        record['answers'] or record.get('authorization') or record.get('resume'))
    # Corrections can supersede a declaration without adding a scalar answer.
    # Publish the continuation once, including the head check, before compilation.
    if (record is not None and record['candidate_origin'] is not None
            and not record.get('amendment', {}).get('replan')):
        # A changed objective must acquire its new candidate before publication.
        state = _update(sessions, interaction.turn_id, preparation=record)
    else:
        state = sessions.load(sessions_id(sessions))
    try:
        admitted, pending, error, prepared = prepare(sessions, state, interaction, admitted,
            record=record, intake_needs=intake_needs, intake_owner=intake_owner)
    except SessionConflictError:
        raise
    except Exception as exc:
        if not recoverable:
            raise
        log_operation_event(logger, 'turn.boundary_failed',
            context=(sessions_id(sessions), interaction.turn_id), stage='continued_preparation', error=exc)
        if isinstance(exc, (IntentError, ResourceAdmissionError)):
            from .preparation_state import question
            error = (exc.error if isinstance(exc, ResourceAdmissionError) else ClientError(
                'PREPARATION_CONTEXT_CHANGED', 'The captured scientific context is unavailable or changed.'))
            admitted = dict(admitted, preparation_result=question(record, interaction, (), status='INVALID',
                                                                 diagnostics=({'code': error.code},)))
        else:
            error = ClientError('PREPARATION_INTERRUPTED', 'Preparation stopped before analysis started. Your answer was saved.')
        _update(sessions, interaction.turn_id, admitted=admitted, status='failed')
        return admitted, None, TurnOutcome('execute', 'failed', text=error.message, error=error)
    result = admitted.get('preparation_result', {})
    if prepared is not None:
        from .cluster_refinement import defer_bound_pairing
        plan, context, candidate = prepared
        followup, plan = defer_bound_pairing(context.task, plan)
        if followup:
            admitted = dict(admitted, cluster_followup=followup)
        return admitted, (plan, context, candidate), None
    if result.get('status') == 'NEEDS_INPUT':
        _update(sessions, interaction.turn_id, admitted=admitted, prerequisite=pending, status='clarification')
        names = tuple(r['step_id'] + '.' + r['argument'] for r in result['requirements'])
        return admitted, None, TurnOutcome('clarify', 'clarification',
            Clarify('missing_parameter_value', names, True))
    _update(sessions, interaction.turn_id, admitted=admitted, status='failed')
    return admitted, None, TurnOutcome('execute', 'failed', error=error,
        text='Scientific preparation failed; execution has not started.' if error is None else error.message)


def retry_context(submission, input_sets):
    """Pin direct file inputs before interpretation. Registrations already pin bytes."""
    from .scientific_preparation import _direct_source_capture
    paths = []
    if submission and not submission.get('registered_input'):
        for key, value in submission.get('execution_inputs', {}).items():
            if key.endswith('_path') and isinstance(value, str):
                paths.append(value)
            elif key.endswith('_paths') and isinstance(value, (list, tuple)):
                paths.extend(item for item in value if isinstance(item, str))
    return digest(dict(inputs=[item.definition() for item in input_sets],
                       files=[_direct_source_capture(p) for p in sorted(set(paths))]))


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
    if (existing is None or retry is not None) and reference_resources is not None:
        from .shared_resources import discover
        sessions._registrations = reference_resources.session_records(session_id)
        input_sets = tuple(input_sets) + discover(reference_resources, session_id, records=sessions._registrations)
    if retry is not None:
        if retry_context(submission, input_sets) != existing.snapshot.get('retry_context_sha256'):
            raise SessionConflictError('Captured retry inputs changed.')
        sessions._input_sets = input_sets
        interaction = existing.restart_provider_attempt()

        def restart(current):
            if current != state:
                raise SessionConflictError('Retry context changed.')
            return replace(current, interactions=(*current.interactions[:-1], interaction))
        captured_state = sessions._store._update(session_id, restart, retry_turn_id=turn_id)
        state = replace(state, interactions=state.interactions[:-1])
        if existing.admitted:
            return _retry_admitted(sessions, interaction, existing, answerer)
        from .responses import conversation_language
        return _respond_captured(sessions, state, captured_state, interaction, _serialize(existing.snapshot),
            submission, execution_inputs, input_sets, reference_resources, interpreter, answerer,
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
                    if any(k in existing.admitted for k in ('continuation', 'argument', 'arguments', 'roles'))
                    else existing.admitted['inputs'])
                matches = _serialize(execution_inputs) == _serialize(expected_inputs)
            if not matches:
                raise SessionConflictError('Execution inputs changed on retry.')
        return _outcome(sessions, existing, answerer)
    if any(t.turn_id == turn_id for t in state.turns): raise SessionConflictError('Turn identity already used.')
    generation = state.generation if expected_generation is None else expected_generation
    if generation != state.generation: raise SessionConflictError('Session generation changed.')
    sessions._input_sets = input_sets
    try:
        captured = snapshot(sessions, state)
        if (submission or {}).get('profile_id'):
            captured['retry_context_sha256'] = retry_context(submission, input_sets)
        from .scientific_dialogue import capture as dialogue_capture
        captured['dialogue'] = dialogue_capture(sessions, state, captured, predecessor_turn_id)
        captured['dialogue']['prerequisite_capture_version'] = 2
        if (submission or {}).get('resume_task_id'):
            from .resource_continuation import catalog
            from .preparation_state import head, intake_task
            previous = head(state.interactions, submission['resume_task_id'])
            resources = dict(catalog=catalog(input_sets))
            if previous is not None and 'raw_resource_evidence' in (previous.admitted or {}):
                field = intake_task(state.interactions, previous.preparation)
                if field in {'fastq', 'bam', 'fragments'}:
                    from .native_raw_handoff import resource_evidence
                    resources['evidence'] = resource_evidence(input_sets, field=field)
            captured['preparation_resources'] = resources
        if not (submission or {}).get('resume_task_id'):
            from .dialogue_execution import capture_prerequisite
            pending = capture_prerequisite(state.interactions, state.active_revision_id, generation,
                                          submission, predecessor_turn_id, execution_inputs=execution_inputs,
                                          canonical_sources=True, utterance=utterance, live=True)
            if pending is not None:
                captured['prerequisite'] = pending
                if pending.get('native_failure'):
                    from .preparation_state import capture_intake
                    intake=capture_intake(state.interactions,generation,state.active_revision_id,submission,predecessor_turn_id)
                    if intake is not None:captured['preparation']=intake
            else:
                from .preparation_state import capture_intake
                intake = capture_intake(state.interactions, generation, state.active_revision_id, submission, predecessor_turn_id)
                if intake is not None:
                    captured['preparation'] = intake
        from .dialogue_execution import captured_input_group
        selected = captured_input_group(Interaction(turn_id, utterance, state.active_revision_id,
            generation, captured, submission=submission), state.interactions)
        if selected is not None:
            view = dict(execution_inputs=_serialize(selected.execution_inputs),
                        registered_input=selected.attribution())
            submitted = all(value == (submission or {}).get(k) for k, value in view.items())
            captured['dialogue']['source_view'] = 'submission' if submitted else view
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
        input_sets, reference_resources, interpreter, answerer, inherited_language)


def _retry_admitted(sessions, interaction, previous, model):
    """Reuse the exact admitted task and, when present, its candidate and answers."""
    admitted = _serialize(previous.admitted)
    if admitted.get('operation') == 'plan':
        admitted, plan, outcome = _prepare_research(sessions, interaction, admitted,
                                                   record=previous.preparation)
        if outcome is not None:
            return outcome
        return _execute_prepared(sessions, interaction, admitted, plan)
    _update(sessions, interaction.turn_id, admitted=admitted, status='admitted',
            prerequisite=previous.prerequisite)
    return _answer_admitted(sessions, interaction, admitted, model)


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
                      input_sets, reference_resources, interpreter, answerer, inherited_language):
    session_id, generation = state.session_id, state.generation
    turn_id, utterance = interaction.turn_id, interaction.utterance
    from . import cluster_refinement
    if cluster_refinement.is_confirmation(submission):
        return cluster_refinement.confirm(sessions, interaction, state)
    if (submission or {}).get('resume_task_id'):
        from .scientific_preparation import resume
        return resume(sessions, interaction, submission['resume_task_id'])
    try:
        from .visualization_selection import typed_answer as select_coloring
        selected_plot = select_coloring(sessions, interaction, state, answerer)
        if selected_plot is not None:
            return selected_plot
        from .scientific_preparation import typed_answer
        scalar_admitted = typed_answer(sessions, interaction, captured_state)
        if scalar_admitted is not None and not utterance.strip():
            admitted, answer_record, needs, owner = scalar_admitted
            if admitted.get('native_failure'):
                from .dialogue_execution import execute as execute_request
                from .preparation_state import question
                admitted=dict(admitted,preparation_result=question(answer_record,interaction,(),status='READY'))
                _update(sessions,turn_id,preparation=answer_record,admitted=admitted,status='admitted')
                return execute_request(sessions,interaction,admitted)
            admitted, prepared, outcome = _prepare_research(sessions, interaction, admitted, record=answer_record, intake_needs=needs, intake_owner=owner)
            if outcome is not None:
                return outcome
            return _execute_prepared(sessions, interaction, admitted, prepared)
    except Exception as exc:
        log_operation_event(logger, 'turn.boundary_failed', context=(session_id, turn_id),
                            stage='exact_preparation', error=exc)
        _failed_admission(sessions, interaction, None)
        raise
    if (submission or {}).get('rerun_revision_id'):
        from .structured_parameters import prepare_result_edit, ParameterEditUnavailable
        from .dialogue_execution import execute as execute_request
        try:
            admitted = prepare_result_edit(sessions, interaction)
            _update(sessions, turn_id, admitted=admitted, status='admitted')
            return execute_request(sessions, interaction, admitted)
        except ParameterEditUnavailable as exc:
            _update(sessions, turn_id, status='failed')
            return TurnOutcome('execute', 'failed', text=str(exc))
    prepared = None
    decision = None
    diagnostic_context = (session_id, turn_id)
    diagnostic_stage = 'preparation'
    try:
        visible = public_context(captured)
        context = None
        from .scientific_dialogue import public as dialogue_public
        from .local_resources import LocalResourceAdmission, available_input_view
        from .turn_context import result_groups, result_descriptions
        role_submission = available_input_view(interaction, allow_empty=True).submission
        members = (role_submission or {}).get('registered_input', {}).get('members', ())
        files = {m['resource_id']:dict(source=f'source.{i}', label=m['label']) for i, m in enumerate(members)}
        records = (sessions._registrations if reference_resources else
                   LocalResourceAdmission(sessions._application._workspace).session_records(session_id))
        earlier_files = {f'file.{i}': r for i, r in enumerate(records) if r.resource_id not in files}
        files.update({r.resource_id:dict(source=h, label=r.label) for h,r in earlier_files.items()})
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
        from .dialogue_execution import prerequisite_public
        pending_public = prerequisite_public(interaction, state.interactions)
        if pending_public is not None and reference_resources is not None:
            from .reference_supplementation import pending_choices
            pending_choices(pending_public, interaction, state, reference_resources)
        if pending_public is not None:
            visible['dialogue']['pending_prerequisite'] = pending_public
        from .resource_continuation import offers, source_kind, catalog
        catalog(input_sets)
        visible['dialogue']['resource_choices'] = offers(submission, input_sets)
        visible['dialogue']['resource_source'] = source_kind(submission)
        visible['dialogue']['reference_supplementation'] = (reference_resources is not None
            and source_kind(submission) == 'h5ad')
        from .dialogue_execution import scientific_capabilities
        sessions._observed_fields = {r['resource_id']:r for r in captured['dialogue'].get('source_fields', ())}
        visible['dialogue']['capabilities'] = scientific_capabilities(sessions._application.registry)
        if reference_resources is not None and reference_resources.library is not None:
            visible['dialogue']['sequence_models'] = reference_resources.library.sequence_models()
        binding = None
        if (role_submission is not None
                and role_submission.get('registered_input', {}).get('composition') == 'scientific-role-selection.v1'):
            from .local_resources import LocalResourceAdmission, group_choices
            binding = LocalResourceAdmission._submission_binding(role_submission)
            choices = group_choices(binding, sessions._application.registry)
            from .scientific_context import ScientificContext
            projected = ScientificContext.for_task(sessions, state, interaction, context, {}, binding)
            scientific = {row['source']:row for row in projected.public_sources()}
            visible['dialogue']['selected_sources'] = [dict(row, **scientific[row['source']])
                                                       for row in choices['sources']]
            visible['dialogue']['input_roles'] = choices['roles']
            current = (submission or {}).get('registered_input', {})
            current_ids = {member['resource_id'] for member in current.get('members', ())}
            current_ids.update(item['resource_id'] for item in (submission or {}).get('attachments', ()))
            primary_id = current.get('resource_id') if current.get('tool_name') == 'inspect_scATAC' else None
            if primary_id is not None:
                current_ids.add(primary_id)
            visible['dialogue']['current_turn_sources'] = [f'source.{i}' for i, member in enumerate(binding.members)
                if member['resource_id'] in current_ids]
            if any(member['resource_id'] not in current_ids for member in binding.members):
                visible['dialogue']['session_source_candidates'] = True
            if primary_id is not None:
                primary = [f'source.{i}' for i, member in enumerate(binding.members) if member['resource_id'] == primary_id]
                if len(primary) != 1:
                    raise IntentError('invalid_reference')
                visible['dialogue']['selected_primary_source'] = primary[0]
            if binding.attachment_candidates:
                visible['dialogue']['attachment_candidates'] = True
                from .raw_handoff import offers as raw_offers
                visible['dialogue']['fastq_resources'] = raw_offers(input_sets)
                visible['dialogue']['bam_resources'] = raw_offers(input_sets, 'bam')
                visible['dialogue']['fragments_resources'] = raw_offers(input_sets, 'fragments')
                visible['dialogue']['annotation_resources'] = raw_offers(input_sets, 'annotation')
        if earlier_files:
            visible['dialogue']['session_files'] = [dict(source=h, label=r.label, input_type=r.input_type)
                                                     for h, r in earlier_files.items()]
        if 'preparation' in captured:
            from .preparation_state import intake_context
            _, pending_task = intake_context(interaction, state.interactions)
            from .scientific_preparation import pending_plan
            from .dialogue_execution import effective_origin
            origin = effective_origin(pending_task, state.interactions)
            from .structured_parameters import pending_requirements
            pending_public.update(objective=origin.utterance,
                requirements=pending_requirements(pending_task, state.interactions),
                **{k:_serialize(origin.admitted[k]) for k in ('delivery','comparison','visualization')
                   if k in origin.admitted},
                **pending_plan(pending_task, state.interactions, sessions._application.registry, context))
            if scalar_admitted is not None:
                pending_public['selected'] = _serialize(submission['clarification_choice'])
        settings = (submission or {}).get('parameter_overrides', ())
        if settings:
            visible['dialogue']['structured_parameters'] = [
                {k: _serialize(row[k]) for k in ('tool', 'argument', 'native_function', 'port', 'source') if row.get(k) is not None}
                for row in settings]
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
        from .resource_continuation import selected_answer
        from .guidance_selection import selected_candidate
        correction = pending_public and pending_public.get('correction')
        if scalar_admitted is None and not correction:
            decision = selected_candidate(interaction) or selected_answer(interaction, state.interactions)
        if decision is None:
            from .structured_parameters import resolve_sources
            from .dialogue_execution import captured_input_group
            authoritative = resolve_sources(settings, captured_input_group(interaction))
            from .shared_resources import scientific_resource_scope
            resources = getattr(sessions, '_reference_resources', None)
            def object_details(handles):
                from .local_resources import RegisteredInputGroup, group_member, source_field_choices
                requested = [g for g in groups if g['handle'] in handles]
                details = result_descriptions(sessions, state, captured, groups=requested) if requested else []
                by_handle = {row['handle']: row for row in details}
                current = {h for h in handles if h.startswith('source.')}
                if current and binding is not None:
                    for row in source_field_choices(binding, sources=current, observed=sessions._observed_fields):
                        by_handle[row['source']] = row
                for handle in handles:
                    if handle in earlier_files:
                        group = RegisteredInputGroup([group_member(earlier_files[handle])], {}, attachment_candidates=True)
                        row, = source_field_choices(group, observed=sessions._observed_fields)
                        by_handle[handle] = dict(row, source=handle)
                return [{k: v for k, v in by_handle[h].items() if k not in ('resource_id', 'source_sha256')}
                        for h in handles]

            with scientific_resource_scope(resources.library if resources else None):
                decision, language = interpret(interpreter, utterance, visible, registry=sessions._application.registry,
                    diagnostic_context=diagnostic_context, authoritative=authoritative, include_language=True,
                    inherited_language=inherited_language, object_details=object_details)
            if language is not None:
                _update(sessions, turn_id, language=language, language_source='authored')
                interaction = replace(interaction, language=language, language_source='authored')
        if correction:
            answer_kind = {'@parameters': ParameterAnswer, '@roles': RoleAnswer, '@resources': ResourceAnswer}
            if not isinstance(decision, (answer_kind[pending_public['handle']], Clarify)):
                raise IntentError('invalid_prerequisite')
        from .structured_parameters import merge_decision
        if scalar_admitted is not None:
            if not isinstance(decision, ContinueTask):
                raise IntentError('invalid_prerequisite')
        else:
            decision = merge_decision(decision, interaction, sessions._application.registry)
        subject = decision.scientific if isinstance(decision, Answer) and decision.intent == 'scientific' else decision
        offered_fields = [dict(sessions._observed_fields[m['resource_id']], source=f'source.{i}')
                          for i,m in enumerate(members) if m['resource_id'] in sessions._observed_fields]
        projection = dict(captured['dialogue'])
        if offered_fields:
            projection['source_fields'] = offered_fields
        if groups:
            details = getattr(subject, 'retain_parameters', ()) or getattr(subject, 'visualization', None)
            amendment = getattr(decision, 'amendment', None)
            if details or amendment:
                from .dialogue_execution import visualization_operands
                drawing = (amendment or {}).get('visualization') or getattr(subject, 'visualization', None)
                requested = {p.result for p in getattr(subject, 'retain_parameters', ())}
                if drawing:
                    requested.update(obj[field].partition(':')[0] for obj, field, _ in visualization_operands(drawing))
                if '@model' in requested:
                    requested.update(g['handle'] for g in visible['dialogue']['result_groups'] if g.get('collections'))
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
        if isinstance(decision, RequestResources) or isinstance(decision, RequestRoles) and decision.required_roles:
            raise IntentError('invalid_decision')
        if not state.results:
            if not (isinstance(decision, (ExecuteCandidate, ContinueTask, Clarify, ParameterAnswer, RequestRoles, RoleAnswer, RequestResources, ResourceAnswer))
                    or isinstance(decision, Execute)
                    or isinstance(decision, Answer) and (decision.intent == 'guidance'
                        or decision.scientific.target.output.startswith('source.'))):
                raise IntentError('unavailable_context')
        if isinstance(decision, (Execute, RequestRoles, RequestResources)):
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
                                   for model in visible['dialogue'].get('sequence_models', ()))
                decision = Clarify(decision.reason, conditions)
            return _terminal(sessions, interaction, decision)
        if isinstance(decision, ContinueTask) or (
                isinstance(decision, (RoleAnswer, ResourceAnswer, ParameterAnswer)) and 'preparation' in captured):
            from . import scientific_preparation as science
            needs, owner = (), None
            if isinstance(decision, ContinueTask):
                if scalar_admitted is not None:
                    admitted, record, needs, owner = scalar_admitted
                elif decision.amendment and pending_public and pending_public.get('operations'):
                    from . import preparation_state as records
                    records.validate_exact_submission(state.interactions, interaction, pending_task)
                    record = records.record_answers(pending_task, interaction, {}, provenance='interpreted_parameter')
                    admitted = records.continued_admission(state.interactions, record,
                        'turn-' + digest(dict(session=session_id, turn=turn_id)))
                else:
                    raise IntentError('invalid_prerequisite')
            elif isinstance(decision, RoleAnswer):
                if captured_source_owner(interaction, state.interactions) in {'fastq','bam','fragments','annotation'}:
                    admitted, record, needs, owner = science.interpreted_source(sessions, interaction, decision)
                else:
                    admitted, record = science.interpreted_roles(sessions, interaction, decision)
            elif isinstance(decision, ResourceAnswer):
                admitted, record = science.interpreted_resource(sessions, interaction, decision)
            else:
                admitted, record = science.interpreted_parameters(sessions, interaction, decision)
            if decision.amendment is not None:
                record = science.amend_task(state, interaction, record, decision.amendment, pending_public)
                if decision.amendment['withdraw']:
                    from .structured_parameters import withdraw_requirements
                    withdraw_requirements(admitted, pending_task, state.interactions, decision.amendment['withdraw'])
            admitted, prepared, outcome = _prepare_research(sessions, interaction, admitted,
                record=record, intake_needs=needs, intake_owner=owner)
            if outcome is not None:
                return outcome
            return _execute_prepared(sessions, interaction, admitted, prepared)
        elif isinstance(decision, RequestRoles):
            if any((decision.fastq, decision.bam, decision.fragments, decision.annotation)):
                from .scientific_preparation import source_admission
                admitted, needs = source_admission(sessions, interaction, decision)
                owner = next(field for field in ('fastq','bam','fragments','annotation') if field in admitted)
                admitted, prepared, outcome = _prepare_research(sessions, interaction, admitted,
                    intake_needs=needs, intake_owner=owner)
                if outcome is not None:
                    return outcome
                return _execute_prepared(sessions, interaction, admitted, prepared)
            from .dialogue_execution import admit_role_request
            admitted = admit_role_request(sessions, interaction, decision)
            return _prepare_research(sessions, interaction, admitted)[2]
        elif isinstance(decision, (RoleAnswer, ResourceAnswer)):
            raise IntentError('invalid_prerequisite')
        elif isinstance(decision, ParameterAnswer):
            from .dialogue_execution import admit_parameters
            admitted = admit_parameters(sessions, interaction, decision, execution_inputs=execution_inputs)
            if admitted['kind'] == 'clarify':
                reference = captured['prerequisite']
                prerequisite = {k: _serialize(v) for k, v in reference.items() if k != 'predecessor_turn_id'}
                prerequisite.update(binding_turn_id=interaction.turn_id, missing=admitted['choices'])
                _update(sessions, turn_id, status='clarification', admitted=admitted, prerequisite=prerequisite)
                return TurnOutcome('clarify', 'clarification', Clarify('missing_parameter_value', tuple(admitted['choices']), True))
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
            if decision.target == 'annotate_scATAC_cell_types':
                from .annotation_preparation import admit as admit_annotation
                admitted, needs = admit_annotation(sessions, interaction, decision, input_sets)
                admitted, prepared, outcome = _prepare_research(sessions, interaction, admitted,
                    intake_needs=needs, intake_owner='annotation')
                if outcome is not None:
                    return outcome
            else:
                admitted = admit_execution(sessions, interaction, decision, execution_inputs)
                if decision.input_files is not None and (decision.input_files or members) and not admitted.get('roles'):
                    selected = {m['source'] for m in visible['dialogue'].get('selected_sources', ())}
                    if (not set(decision.input_files) <= selected | earlier_files.keys()
                            or len(set(decision.input_files)) != len(decision.input_files)):
                        raise IntentError('invalid_reference')
                    members = list((role_submission or {}).get('registered_input', {}).get('members', ()))
                    from .local_resources import group_member
                    handles = []
                    for handle in decision.input_files:
                        if handle in earlier_files:
                            record = earlier_files[handle]
                            handles.append(f'source.{len(members)}')
                            members.append(group_member(record))
                        else:
                            handles.append(handle)
                    from .local_resources import RegisteredInputGroup
                    group = RegisteredInputGroup(members, {}, attachment_candidates=True)
                    admitted.update(roles=[], registered_input=group.attribution(), input_files=handles)
                    if (submission or {}).get('candidate_input'):
                        admitted['inputs'].pop('input_path', None)
            if visible['dialogue'].get('resource_source'):
                from .resource_continuation import catalog
                admitted['resource_catalog'] = catalog(input_sets)
        else:
            admitted = admit(sessions, interaction, decision)
        interaction = replace(interaction, snapshot=captured)
        if admitted.get('tool') == 'merge_clusters':
            state = _update(sessions, turn_id, admitted=admitted, status='admitted')
            return cluster_refinement.review(sessions, state, replace(interaction, admitted=admitted), None, answerer)
        if admitted.get('kind') == 'execute' and admitted.get('operation') == 'plan' and 'native_failure' not in admitted and prepared is None:
            try:
                admitted, prepared, preparation_outcome = _prepare_research(sessions, interaction, admitted)
            except Exception:
                # A guidance selection is admitted only after its subjects qualify.
                if not isinstance(decision, ExecuteCandidate):
                    _update(sessions, turn_id, admitted=admitted)
                raise
            if preparation_outcome is not None:
                return preparation_outcome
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
        raw_rejection = exc.raw if isinstance(exc, DeclarationGroundingError) else None
        candidate = decision
        if (reason in {'invalid_parameter_value', 'ungrounded_operand', 'ambiguous_parameter'}
                and isinstance(candidate, Execute)):
            import json
            value = dict(kind='execute_plan', **_serialize(asdict(candidate)))
            raw_rejection = json.dumps(dict(turn_schema_version=1, decision=value))
        if raw_rejection is not None and captured.get('prerequisite') is None:
            from .dialogue_execution import admit_parameter_correction
            try:
                admitted = admit_parameter_correction(sessions, interaction,
                    raw_rejection, execution_inputs)
            except (ValueError, TypeError, KeyError):
                pass  # An unsafe or unsupported objective stays an ordinary clarification.
            else:
                admitted, prepared, outcome = _prepare_research(sessions, interaction, admitted)
                if outcome is not None:
                    return outcome
                return _execute_prepared(sessions, interaction, admitted, prepared)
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
    if isinstance(decision, Answer) and decision.intent == 'guidance' and captured.get('prerequisite'):
        changes['prerequisite'] = {k: _serialize(v) for k, v in captured['prerequisite'].items()
                                   if k != 'predecessor_turn_id'}
    state = _update(sessions, turn_id, **changes)
    try:
        if isinstance(decision, Answer):
            return _answer_admitted(sessions, interaction, admitted, answerer)
        if isinstance(decision, Navigate):
            sessions.switch(session_id, turn_id, admitted['revision_id'], expected_generation=generation)
            _update(sessions, turn_id, status='navigated')
            return TurnOutcome('navigate', 'activated')
        if admitted.get('operation') == 'plan':
            from .dialogue_execution import execute as execute_request
            return execute_request(sessions, interaction, admitted, prepared=prepared, state=state)
        raise IntentError('unsupported_intent')
    except Exception:
        _update(sessions, turn_id, status='failed')
        raise
