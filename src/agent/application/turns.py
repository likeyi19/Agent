"""Small interaction adapter above the existing Planner, sessions and executor."""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import re
import logging

from agent.schemas.orchestration import _serialize
from agent.orchestration.planning_model import PlanningModelError
from agent.orchestration.error_policy import safe_message_for
from .session_state import Interaction, SessionConflictError, digest
from .turn_context import snapshot, public_context
from .preparation_state import captured_owner as captured_source_owner
from agent.orchestration.planning_diagnostics import log_operation_event
from .turn_decisions import (Execute, ExecuteCandidate, Navigate, Clarify, Answer, ParameterAnswer, RequestRoles, RoleAnswer, RequestResources, ResourceAnswer, IntentError, DeclarationGroundingError, interpret, clauses,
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
        admitted = changes.get('admitted') or {}
        focus = admitted.get('scientific_explicit_focus')
        if focus:
            from .scientific_context import combine_focus
            interaction = next(i for i in state.interactions if i.turn_id == turn_id)
            if (interaction.base_generation == state.generation
                    and interaction.snapshot.get('scientific_focus') == state.scientific_focus):
                updates['scientific_focus'] = combine_focus(state.scientific_focus, focus)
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


NAVIGATION = re.compile(r'(?:use|go back to|switch back to|switch to) (?:the )?(?:parent|previous|earlier|previously active) version|go back one version|(?:use|switch back to) the version i was using before', re.I)


def admit(sessions, interaction, decision):
    captured = _serialize(interaction.snapshot)
    parts = clauses(interaction.utterance)
    rid = resolve_relation(decision.relation, captured, interaction.utterance)
    if not parts or not all(NAVIGATION.fullmatch(p) for p in parts):
        raise IntentError('unsupported_intent')
    return dict(kind='navigate', revision_id=rid)


class _AdmittedPlanner:
    """Delegate unchanged planning/recovery, then check effects before execution."""
    def __init__(self, delegate, accept, prepare=lambda plan: plan):
        self.delegate, self.accept, self.prepare = delegate, accept, prepare

    def plan(self, request, registry):
        plan = self.prepare(self.delegate.plan(request, registry))
        return self.accept(request, plan) or plan

    def __getattr__(self, name):
        if name not in ('plan_with_recovery', 'plan_with_diagnostics'): raise AttributeError(name)
        method = getattr(self.delegate, name)  # Preserve absence for legacy planners.
        def delegated(request, registry, **kwargs):
            result = method(request, registry, **kwargs)
            plan = self.prepare(result.attempt.plan if name == 'plan_with_recovery' else result.plan)
            plan = self.accept(request, plan) or plan
            if name == 'plan_with_recovery':
                return replace(result, attempt=replace(result.attempt, plan=plan))
            return replace(result, plan=plan)
        return delegated


def _prepare_research(sessions, interaction, admitted, *, record=None, intake_needs=None, intake_owner=None):
    from .scientific_preparation import prepare
    from .local_resources import ResourceAdmissionError
    from .interactive_schemas import ClientError
    recoverable = record is not None and record['candidate_id'] is not None and (
        record['answers'] or record.get('authorization') or record.get('resume'))
    if recoverable:
        # The answer ledger precedes compilation. Admission stays immutable
        # once published with its preparation outcome.
        _update(sessions, interaction.turn_id, preparation=record)
    try:
        admitted, pending, error, plan = prepare(sessions, interaction, admitted, record=record, intake_needs=intake_needs, intake_owner=intake_owner)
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
    if plan is not None:
        from .cluster_refinement import defer_bound_pairing
        admitted, plan = defer_bound_pairing(admitted, plan)
        return admitted, plan, None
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
    if type(utterance) is not str or (not utterance.strip() and not (submission or {}).get('resume_task_id') and not (submission or {}).get('rerun_revision_id') and not (submission or {}).get('parameter_overrides') and not (submission or {}).get('clarification_choice')) or len(utterance) > 4096:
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
        if reference_resources is not None:
            from .shared_resources import discover
            input_sets = tuple(input_sets) + discover(reference_resources, session_id)
        if retry_context(submission, input_sets) != existing.snapshot.get('retry_context_sha256'):
            raise SessionConflictError('Captured retry inputs changed.')
        sessions._input_sets = input_sets
        interaction = existing.restart_provider_attempt()

        def restart(current):
            if current != state:
                raise SessionConflictError('Retry context changed.')
            return replace(current, interactions=(*current.interactions[:-1], interaction))
        sessions._store._update(session_id, restart, retry_turn_id=turn_id)
        state = replace(state, interactions=state.interactions[:-1])
        if existing.admitted:
            return _retry_admitted(sessions, interaction, existing, answerer)
        from .responses import conversation_language
        return _respond_captured(sessions, state, interaction, _serialize(existing.snapshot),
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
    input_sets = tuple(input_sets)
    if reference_resources is not None:
        from .shared_resources import discover
        input_sets = tuple(input_sets) + discover(reference_resources, session_id)
    sessions._input_sets = input_sets
    try:
        tool_names = {}
        captured = snapshot(sessions, state, tool_names=tool_names)
        captured['scientific_focus'] = _serialize(state.scientific_focus)
        if (submission or {}).get('profile_id'):
            captured['retry_context_sha256'] = retry_context(submission, input_sets)
        from .scientific_dialogue import capture as dialogue_capture
        captured['dialogue'] = dialogue_capture(sessions, state, captured, predecessor_turn_id, tool_names=tool_names,
            selected_results=(submission or {}).get('selected_results', ()))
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
        from .local_resources import source_field_choices
        selected = captured_input_group(Interaction(turn_id, utterance, state.active_revision_id,
            generation, captured, submission=submission), state.interactions)
        if selected is not None:
            captured['dialogue']['source_view'] = dict(
                execution_inputs=_serialize(selected.execution_inputs), registered_input=selected.attribution())
            if selected.members:
                # A click on the same captured sources reuses their bounded menu.
                # Preparation still checks the selected field on the current bytes.
                choice = (submission or {}).get('clarification_choice')
                previous = {}
                if choice:
                    previous = next((i.snapshot.get('dialogue', {}) for i in reversed(state.interactions)
                                     if i.turn_id == choice['question_turn_id']), {})
                if ('source_fields' in previous and
                        _serialize(previous.get('source_view')) == _serialize(captured['dialogue']['source_view'])):
                    captured['dialogue']['source_fields'] = _serialize(previous['source_fields'])
                else:
                    captured['dialogue']['source_fields'] = source_field_choices(selected)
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
                or current.revisions != state.revisions or current.turns != state.turns
                or current.scientific_focus != state.scientific_focus):
            raise SessionConflictError('Interaction capture raced with another turn.')
        return replace(current, interactions=current.interactions+(interaction,))
    sessions._store._update(session_id, capture)
    return _respond_captured(sessions, state, interaction, captured, submission, execution_inputs,
        input_sets, reference_resources, interpreter, answerer, inherited_language)


def _retry_admitted(sessions, interaction, previous, model):
    """Reuse the exact admitted task and, when present, its candidate and answers."""
    admitted = _serialize(previous.admitted)
    sid = sessions_id(sessions)
    if admitted.get('operation') == 'plan':
        from .dialogue_execution import execute
        if interaction.preparation and admitted.get('preparation_result', {}).get('status') == 'READY':
            # Output selection can fail in durable planning before reservation.
            # Keep that failed Run intact and recompile the same candidate.
            admitted['request_id'] = 'turn-' + digest(dict(session=sid, turn=interaction.turn_id,
                                                        attempt=len(interaction.failed_attempts)))
            admitted.pop('preparation_result')
        admitted, plan, outcome = _prepare_research(sessions, interaction, admitted,
                                                   record=previous.preparation)
        if outcome is not None:
            return outcome
        _update(sessions, interaction.turn_id, admitted=admitted, status='admitted')
        return execute(sessions, interaction, admitted, model, prepared_plan=plan)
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


def _respond_captured(sessions, state, interaction, captured, submission, execution_inputs,
                      input_sets, reference_resources, interpreter, answerer, inherited_language):
    session_id, generation = state.session_id, state.generation
    turn_id, utterance = interaction.turn_id, interaction.utterance
    from . import cluster_refinement
    if cluster_refinement.is_confirmation(submission):
        return cluster_refinement.confirm(sessions, interaction, state)
    if (submission or {}).get('resume_task_id'):
        from .scientific_preparation import resume
        return resume(sessions, interaction, submission['resume_task_id'], interpreter)
    try:
        from .visualization_selection import typed_answer as select_coloring
        selected_plot = select_coloring(sessions, interaction, state, answerer)
        if selected_plot is not None:
            return selected_plot
        from .scientific_preparation import typed_answer
        scalar_admitted = typed_answer(sessions, interaction)
        interaction = next(i for i in sessions.load(session_id).interactions if i.turn_id == turn_id)
        if scalar_admitted is not None:
            admitted, answer_record, needs, owner = scalar_admitted
            if admitted.get('native_failure'):
                from .dialogue_execution import execute as execute_request
                from .preparation_state import question
                admitted=dict(admitted,preparation_result=question(answer_record,interaction,(),status='READY'))
                _update(sessions,turn_id,preparation=answer_record,admitted=admitted,status='admitted')
                return execute_request(sessions,interaction,admitted,interpreter)
            admitted, prepared_plan, outcome = _prepare_research(sessions, interaction, admitted, record=answer_record, intake_needs=needs, intake_owner=owner)
            if outcome is not None:
                return outcome
            _update(sessions, turn_id, admitted=admitted, status='admitted')
            from .dialogue_execution import execute as execute_request
            return execute_request(sessions, interaction, admitted, interpreter, prepared_plan=prepared_plan)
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
            return execute_request(sessions, interaction, admitted, interpreter)
        except ParameterEditUnavailable as exc:
            _update(sessions, turn_id, status='failed')
            return TurnOutcome('execute', 'failed', text=str(exc))
    prepared_plan = None
    decision = None
    diagnostic_context = (session_id, turn_id)
    diagnostic_stage = 'preparation'
    try:
        visible = public_context(captured)
        context, _ = sessions.planning_context_for_interaction(session_id, turn_id, integrity=False)
        from .scientific_dialogue import public as dialogue_public
        visible['dialogue'] = dialogue_public(captured, state, sessions._application.registry,
                                              sessions=sessions, utterance=utterance,
                                              execution_inputs=execution_inputs, context=context)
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
        from .dialogue_execution import scientific_parameters, scientific_capabilities
        source_fields = captured['dialogue'].get('source_fields', ())
        visible['dialogue']['source_fields'] = [dict(source=row['source'], fields=list(row['fields']),
                                                   complete=row['complete']) for row in source_fields]
        visible['dialogue']['coordinate_slots'] = [
            row['source'] + ':' + slot for row in source_fields
            for slot in row.get('axes', {}).get('obsm', {}).get('fields', ())]
        visible['dialogue']['scientific_parameters'] = scientific_parameters(sessions._application.registry)
        visible['dialogue']['capabilities'] = scientific_capabilities(sessions._application.registry)
        if reference_resources is not None and reference_resources.library is not None:
            visible['dialogue']['sequence_models'] = reference_resources.library.sequence_models()
        from .local_resources import available_input_view
        role_submission = available_input_view(interaction, allow_empty=True).submission
        if (submission or {}).get('available_input_overflow'):
            visible['dialogue']['session_source_candidates_overflow'] = True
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
        from .annotation_groups import public_choices
        visible['dialogue']['annotation_group_results'] = public_choices(sessions, interaction)
        if 'preparation' in captured:
            from .preparation_state import intake_context, choices as preparation_choices
            _, pending_task = intake_context(interaction, state.interactions)
            visible['dialogue']['pending_preparation'] = dict(task_id=pending_task.preparation['task_id'],
                choices=[_serialize(c) for c in preparation_choices(pending_task)])
        if context is not None and context.items:
            visible['dialogue']['planning_context'] = list(context.public_items())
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
        chosen_groups = selected_groups(captured, state, (submission or {}).get('selected_results', ()))
        if chosen_groups:
            visible['dialogue']['selected_input_results'] = [row['handle'] for row in chosen_groups]
            visible['dialogue']['selected_input_instruction'] = (
                'The researcher selected these exact accepted results through the interface. '
                'Their identities are already resolved. Use them for the current task; do not guess another result.')
        diagnostic_stage = 'interpretation'
        scoped_admitted = None
        from .resource_continuation import selected_answer
        from .guidance_selection import selected_candidate
        correction = pending_public and pending_public.get('correction')
        if scoped_admitted is not None:
            decision = Execute(scoped_admitted['tool'])
        elif not correction:
            decision = selected_candidate(interaction) or selected_answer(interaction, state.interactions)
        if decision is None:
            from .structured_parameters import resolve_sources
            from .dialogue_execution import captured_input_group
            authoritative = resolve_sources(settings, captured_input_group(interaction))
            decision, language = interpret(interpreter, utterance, visible, diagnostic_context=diagnostic_context,
                authoritative=authoritative, include_language=True, inherited_language=inherited_language)
            if language is not None:
                _update(sessions, turn_id, language=language, language_source='authored')
                interaction = replace(interaction, language=language, language_source='authored')
        if correction:
            answer_kind = {'@parameters': ParameterAnswer, '@roles': RoleAnswer, '@resources': ResourceAnswer}
            if not isinstance(decision, (answer_kind[pending_public['handle']], Clarify)):
                raise IntentError('invalid_prerequisite')
        from .structured_parameters import merge_decision
        if scoped_admitted is None:
            decision = merge_decision(decision, interaction, sessions._application.registry)
        if chosen_groups:
            if isinstance(decision, (Execute, RequestRoles, RequestResources)):
                decision = replace(decision, input_results=tuple(g['handle'] for g in chosen_groups),
                                   context='new' if decision.context == 'new' else 'current')
            elif isinstance(decision, Answer) and decision.intent == 'scientific' and len(chosen_groups) == 1:
                from .turn_decisions import ScientificTarget
                decision = replace(decision, scientific=replace(decision.scientific,
                    target=ScientificTarget(chosen_groups[0]['canonical']['handle'], decision.scientific.target.subject)))
            elif isinstance(decision, Answer) and decision.intent == 'guidance':
                from .turn_decisions import ScientificTarget
                decision = replace(decision, guidance=replace(decision.guidance,
                    targets=tuple(ScientificTarget(g['canonical']['handle']) for g in chosen_groups)))
            else:
                raise IntentError('unsupported_intent')
        diagnostic_stage = 'admission'
        if isinstance(decision, RequestResources) or isinstance(decision, RequestRoles) and decision.required_roles:
            raise IntentError('invalid_decision')
        if interaction.base_revision_id is None:
            if not (isinstance(decision, (ExecuteCandidate, Clarify, ParameterAnswer, RequestRoles, RoleAnswer, RequestResources, ResourceAnswer))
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
        if scoped_admitted is not None:
            admitted = scoped_admitted
        elif isinstance(decision, RequestResources):
            from .resource_continuation import request
            admitted = request(sessions, interaction, decision, input_sets)
            return _prepare_research(sessions, interaction, admitted)[2]
        elif isinstance(decision, ResourceAnswer):
            from .scientific_preparation import interpreted_resource
            admitted, answer_record = interpreted_resource(sessions, interaction, decision)
            admitted, prepared_plan, outcome = _prepare_research(sessions, interaction, admitted, record=answer_record)
            if outcome is not None:
                return outcome
            _update(sessions, turn_id, admitted=admitted, status='admitted')
            from .dialogue_execution import execute as execute_request
            return execute_request(sessions, interaction, admitted, interpreter, prepared_plan=prepared_plan)
        elif isinstance(decision, (RequestRoles, RoleAnswer)) and (
                decision.fastq is not None or decision.bam is not None or decision.fragments is not None or decision.annotation is not None or isinstance(decision, RoleAnswer) and captured_source_owner(interaction, state.interactions) in {'fastq', 'bam', 'fragments', 'annotation'}):
            from .scientific_preparation import source_admission, interpreted_source
            if isinstance(decision, RoleAnswer):
                admitted, answer_record, needs, owner = interpreted_source(sessions, interaction, decision)
            else:
                admitted, needs = source_admission(sessions, interaction, decision)
                owner = next(field for field in ('fastq','bam','fragments','annotation') if field in admitted)
                answer_record = None
            admitted, prepared_plan, outcome = _prepare_research(sessions, interaction, admitted,
                record=answer_record, intake_needs=needs, intake_owner=owner)
            if outcome is not None:
                return outcome
            _update(sessions, turn_id, admitted=admitted, status='admitted')
            from .dialogue_execution import execute as execute_request
            return execute_request(sessions, interaction, admitted, interpreter, prepared_plan=prepared_plan)
        elif isinstance(decision, RequestRoles):
            from .dialogue_execution import admit_role_request
            admitted = admit_role_request(sessions, interaction, decision)
            return _prepare_research(sessions, interaction, admitted)[2]
        elif isinstance(decision, RoleAnswer):
            if 'preparation' in captured:
                from .scientific_preparation import interpreted_roles
                admitted, answer_record = interpreted_roles(sessions, interaction, decision)
                admitted, prepared_plan, outcome = _prepare_research(sessions, interaction, admitted, record=answer_record)
                if outcome is not None:
                    return outcome
                _update(sessions, turn_id, admitted=admitted, status='admitted')
                from .dialogue_execution import execute as execute_request
                return execute_request(sessions, interaction, admitted, interpreter, prepared_plan=prepared_plan)
            raise IntentError('invalid_prerequisite')
        elif isinstance(decision, ParameterAnswer) and 'preparation' in captured:
            from .scientific_preparation import interpreted_parameters
            admitted, answer_record = interpreted_parameters(sessions, interaction, decision)
            admitted, prepared_plan, outcome = _prepare_research(sessions, interaction, admitted, record=answer_record)
            if outcome is not None:
                return outcome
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
                admitted, prepared_plan, outcome = _prepare_research(sessions, interaction, admitted,
                    intake_needs=needs, intake_owner='annotation')
                if outcome is not None:
                    return outcome
            else:
                admitted = admit_execution(sessions, interaction, decision, execution_inputs)
            if visible['dialogue'].get('resource_source'):
                from .resource_continuation import catalog
                admitted['resource_catalog'] = catalog(input_sets)
        else:
            admitted = admit(sessions, interaction, decision)
        if admitted.get('tool') == 'merge_clusters':
            _update(sessions, turn_id, admitted=admitted, status='admitted')
            return cluster_refinement.review(sessions, session_id, turn_id, None, answerer)
        if admitted.get('kind') == 'execute' and admitted.get('operation') == 'plan' and 'native_failure' not in admitted and prepared_plan is None:
            try:
                admitted, prepared_plan, preparation_outcome = _prepare_research(sessions, interaction, admitted)
            except Exception:
                # Retain exact admitted intent when context validation or
                # candidate acquisition fails before a preparation observation.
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
                admitted, prepared_plan, outcome = _prepare_research(sessions, interaction, admitted)
                if outcome is not None:
                    return outcome
                _update(sessions, turn_id, admitted=admitted, status='admitted')
                from .dialogue_execution import execute as execute_request
                return execute_request(sessions, interaction, admitted, interpreter, prepared_plan=prepared_plan)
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
    _update(sessions, turn_id, **changes)
    try:
        if isinstance(decision, Answer):
            return _answer_admitted(sessions, interaction, admitted, answerer)
        if isinstance(decision, Navigate):
            sessions.switch(session_id, turn_id, admitted['revision_id'], expected_generation=generation)
            _update(sessions, turn_id, status='navigated')
            return TurnOutcome('navigate', 'activated')
        if admitted.get('operation') == 'plan':
            from .dialogue_execution import execute as execute_request
            return execute_request(sessions, interaction, admitted, interpreter, prepared_plan=prepared_plan)
        raise IntentError('unsupported_intent')
    except Exception:
        _update(sessions, turn_id, status='failed')
        raise
