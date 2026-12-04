"""Presentation dispatch; natural-language ownership is scientific_dialogue."""
from dataclasses import replace

CONVERSATION_LANGUAGE = ('Respond in the conversational language of the researcher question and existing conversation; a short value-only reply keeps that language. '
    'Respect an explicit request for another response language. Keep scientific identifiers, '
    'resource labels, function names, parameter names and citation identifiers exact; '
    'Scientific identifiers are not a conversational language preference. A numeric or value-only '
    'clarification reply inherits the pending objective and conversation language. This applies '
    'to every language supported by the selected model; do not default to English because a reply is short. '
    'When the response schema includes language, report the language you selected for the reply as zh for Chinese, '
    'en for English, or other. The application uses it for deterministic presentation. '
    'Use the supplied conversation_language for unresolved or value-only replies.')

LANGUAGES = ('en', 'zh', 'other')
LANGUAGE_SCHEMA = {'type': 'string', 'enum': list(LANGUAGES)}


def conversation_utterances(state, turn_id):
    """Bound language context to captured user utterances through this turn."""
    rows = []
    for interaction in state.interactions:
        rows.append(interaction.utterance)
        if interaction.turn_id == turn_id:
            break
    return rows[-4:]


def discussion_history(state, turn_id, predecessor_id):
    """Bound saved dialogue, with an explicit predecessor outside the recent window."""
    preceding = []
    for interaction in state.interactions:
        if interaction.turn_id == turn_id:
            break
        preceding.append(interaction)
    recent = preceding[-3:]
    predecessor = next((row for row in preceding if row.turn_id == predecessor_id), None)
    if predecessor is not None and predecessor not in recent:
        recent = [predecessor, *recent]
    rows = []
    for interaction in recent:
        selected = interaction is predecessor
        row = dict(researcher=interaction.utterance[:4096])
        presentation = interaction.presentation or {}
        limit = 12000 if selected else 2000
        if presentation.get('text'):
            row['assistant'] = presentation['text'][:limit]
        candidates = (presentation.get('guidance') or {}).get('candidates', ())
        if candidates:
            row['assistant_candidates'] = [dict(option=c.get('option', index),
                capability=c['capability'], explanation=c['text'][:limit // len(candidates)])
                for index, c in enumerate(candidates, 1)]
        if selected:
            row['selected_predecessor'] = True
        rows.append(row)
    return rows


def conversation_language(interactions, *, through_turn=None):
    """Return the last resolved language in the supplied conversation prefix."""
    if through_turn is not None:
        end = next((i for i, item in enumerate(interactions) if item.turn_id == through_turn), None)
        if end is None:
            return None
        interactions = interactions[:end + 1]
    for item in reversed(interactions):
        language = item.language or (item.presentation or {}).get('language')
        if language is not None:
            return language
    return None


def summarize(sessions, session_id, turn_id, outcome, *, model=None):
    """Reuse generated answers, saved presentation and deterministic actions."""
    if outcome.presentation is not None or outcome.scientific is not None or outcome.guidance is not None:
        return outcome
    from . import scientific_dialogue as dialogue
    state = sessions.load(session_id)
    interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
    if interaction is not None and interaction.presentation is not None:
        from .turns import _outcome
        return _outcome(sessions, interaction)
    if outcome.cluster_refinement is not None or interaction is not None and (
            interaction.admitted or {}).get('cluster_confirmation'):
        return outcome
    if (outcome.kind == 'execute' and outcome.status == 'activated' and interaction is not None
            and 'cluster_refinement' in (interaction.admitted or {}).get('delivery', ())):
        from .cluster_refinement import review
        return review(sessions, session_id, turn_id, outcome, model, fresh=True)
    if outcome.kind == 'answer':
        # The common owner has already attempted generation; never recurse.
        return dialogue.status_outcome(outcome, outcome.error.code) if outcome.error is not None else outcome
    if outcome.kind == 'navigate':
        return replace(outcome, text='')
    if outcome.kind == 'execute' and outcome.status in {'activated', 'stale'}:
        if interaction is not None and (interaction.admitted or {}).get('result_edit'):
            return replace(outcome, text='')
        return dialogue.completion(sessions, session_id, turn_id, outcome, model=model)
    if outcome.kind == 'execute' and outcome.status == 'failed' and outcome.error is None:
        turn = next((t for t in state.turns if t.turn_id == turn_id), None)
        if turn is not None and turn.run_id is not None:
            run = sessions._application.run_store.load(turn.run_id)
            if run.errors:
                from .interactive_schemas import ClientError
                from agent.orchestration.error_policy import public_error_message
                outcome = replace(outcome, error=ClientError(run.errors[0].code, public_error_message(run.errors[0])))
    if interaction is not None and (interaction.submission or {}).get('resume_task_id'):
        return replace(outcome, text='')
    if interaction is not None and any((interaction.submission or {}).get(k) for k in (
            'clarification_choice', 'parameter_overrides', 'candidate_selection', 'rerun_revision_id', 'resume_task_id')):
        # Exact buttons/forms are deterministic transport. Their structured
        # outcome remains visible without a new conversational completion.
        from .preparation_state import current_requirement, observation
        if (outcome.kind != 'clarify'
                or interaction.preparation is not None and current_requirement(observation(interaction)) is not None):
            return replace(outcome, text='')
    if outcome.error is not None and dialogue.language_failure(outcome.error.code) and outcome.error.code != 'INTERACTIVE_REFERENCE_INVALID':
        return dialogue.status_outcome(outcome, outcome.error.code)
    if interaction is not None and (outcome.kind == 'clarify' or outcome.status == 'failed'):
        if outcome.clarification is not None and interaction.preparation is not None:
            from .preparation_state import current_requirement, is_annotation_tissue, observation, question_text
            current = current_requirement(observation(interaction))
            if current is not None:
                outcome = replace(outcome, clarification=replace(outcome.clarification, choices=(current['argument'],)))
                if (is_annotation_tissue(current) or any(current.get('applicability', {}).get(key)
                        for key in ('multiple_selection', 'selection_mapping', 'observed_selection',
                                    'selection_builder', 'indexed_selection'))):
                    return replace(outcome, text=question_text(current, conversation_language(state.interactions, through_turn=turn_id)))
        return dialogue.explain_outcome(sessions, session_id, interaction, outcome, model)
    return replace(outcome, text='')
