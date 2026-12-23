"""Presentation dispatch; natural-language ownership is scientific_dialogue."""
from dataclasses import replace
import re

CONVERSATION_LANGUAGE = (
    'Use conversation_language for ordinary explanations. Honor an explicit output language for the '
    'requested content (such as an abstract or translation). Keep the surrounding conversation in the '
    'researcher’s language unless they explicitly request the whole response in another language. '
    'Keep scientific identifiers, quotations, filenames and citations exact. Report the primary language '
    'of the actual generated prose in any response language field, using the offered schema.')

INTERACTION_LANGUAGE = (
    'In language report the primary language of the researcher’s own authored instruction as a BCP 47 tag '
    '(for example en, zh-CN for Simplified Chinese, zh-TW, ja-JP or fr-FR). Follow the current framing '
    'even if the previous conversation was in another language. Ignore the language requested for an '
    'abstract, translation or other output, quoted passages, attachments, code, filenames and gene symbols. '
    'For code alone, numbers, short value-only or ambiguous replies, return und. '
    'A Chinese instruction asking for an English abstract is zh-CN. An English instruction requesting '
    'a Chinese summary is en.')

LEGACY_LANGUAGES = ('en', 'zh', 'other')
RESPONSE_LANGUAGE_SCHEMA = {'type': 'string', 'description': 'BCP 47 language of the primary saved prose, or und.'}
# RFC 5646 langtags with assigned-length primary language subtags. Private-use-only and undetermined tags do not
# identify the author's language. Canonical casing needs no registry lookup.
_TAG = re.compile(
    r'(?P<primary>[a-z]{2,3}(?:-[a-z]{3}){0,3})'
    r'(?:-(?P<script>[a-z]{4}))?(?:-(?P<region>[a-z]{2}|[0-9]{3}))?'
    r'(?P<variants>(?:-(?:[a-z0-9]{5,8}|[0-9][a-z0-9]{3}))*)'
    r'(?P<extensions>(?:-[0-9a-wy-z](?:-[a-z0-9]{2,8})+)*)'
    r'(?P<private>(?:-x(?:-[a-z0-9]{1,8})+)?)', re.ASCII)


def language_tag(value):
    if not isinstance(value, str) or not value.isascii() or len(value) > 255:
        return None
    match = _TAG.fullmatch(value.lower())
    if not match or match['primary'].split('-')[0] in ('und', 'zxx', 'mul'):
        return None
    variants = match['variants'].split('-')[1:]
    extensions = [s for s in match['extensions'].split('-') if len(s) == 1]
    if len(set(variants)) != len(variants) or len(set(extensions)) != len(extensions):
        return None
    return (match['primary'] + ('-' + match['script'].title() if match['script'] else '')
            + ('-' + match['region'].upper() if match['region'] else '')
            + match['variants'] + match['extensions'] + match['private'])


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


def conversation_language(interactions, *, through_turn=None, historical_controls=False):
    """Return the last resolved language in the supplied conversation prefix."""
    if through_turn is not None:
        end = next((i for i, item in enumerate(interactions) if item.turn_id == through_turn), None)
        if end is None:
            return None
        interactions = interactions[:end + 1]
    for item in reversed(interactions):
        if getattr(item, 'language_source', None) is not None:
            return item.language
        if historical_controls:
            language = item.language or (item.presentation or {}).get('language')
            if language is not None:
                return language
    return None


def summarize(sessions, session_id, turn_id, outcome, *, model=None):
    """Reuse generated answers, saved presentation and deterministic actions."""
    if (outcome.presentation is not None or outcome.scientific is not None or outcome.guidance is not None
            or outcome.visualization_options):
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
        return dialogue.completion(sessions, session_id, turn_id, outcome, model=model)
    if outcome.kind == 'execute' and outcome.status == 'failed' and outcome.error is None:
        turn = next((t for t in state.turns if t.turn_id == turn_id), None)
        if turn is not None and turn.run_id is not None:
            run = sessions._application.run_store.load(turn.run_id)
            if run.errors:
                from .interactive_schemas import ClientError
                from agent.orchestration.error_policy import public_error_message
                outcome = replace(outcome, error=ClientError(run.errors[0].code, public_error_message(run.errors[0])))
    if interaction is not None and outcome.kind == 'clarify' and outcome.clarification is not None:
        from agent.locales import resolve_locale
        from .preparation_state import current_requirement, observation, question_text
        current = current_requirement(observation(interaction))
        if current is not None:
            locale = resolve_locale(conversation_language(state.interactions, through_turn=turn_id))
            from .preparation_state import grouped_requirements
            if group := grouped_requirements(interaction):
                from agent.locales import message
                starts = {r['step_id']: r['applicability']['training_start'] for r in group
                          if r.get('applicability', {}).get('training_start')}
                lines = []
                for start in starts.values():
                    model = ' · '.join(filter(None, (start['model'], start.get('identity'))))
                    if start['resume']:
                        lines.append(message(locale, 'preparation.trainingResume', model=model, step=start['step']))
                    else:
                        lines.append(message(locale, 'preparation.trainingNew', model=model))
                lines.append(message(locale, 'preparation.trainingReview' if starts else 'preparation.groupPrompt'))
                return replace(outcome, text='\n'.join(lines), language=locale)
            question = replace(outcome, text=question_text(current, locale), language=locale,
                               clarification=replace(outcome.clarification, choices=(current['argument'],)))
            applicability = current.get('applicability', {})
            if applicability.get('starting_population') and any(applicability['cell_names'].values()) and model is not None:
                explanation = dialogue.explain_outcome(sessions, session_id, interaction, question, model)
                if explanation.error is None and explanation.text:
                    return explanation
            return question
    if interaction is not None and outcome.error is not None:
        result = (interaction.admitted or {}).get('preparation_result', {})
        if result.get('status') == 'INVALID' and not result.get('requirements'):
            from agent.locales import message, resolve_locale
            locale = resolve_locale(conversation_language(state.interactions, through_turn=turn_id))
            code = outcome.error.code
            key = {'EXPLICIT_INPUT_CONFLICT': 'error.multiInputSourceMismatch',
                   'ACCEPTED_SOURCE_REQUIRED': 'error.noAcceptedSource',
                   'PRIOR_OUTPUT_INVALID': 'error.savedEvidence'}.get(code)
            if key is None and any('fields' in row and 'message' not in row for row in result['diagnostics']):
                key = 'error.planFailed'
            if key:
                return replace(outcome, text=message(locale, key), language=locale)
    if interaction is not None and (interaction.submission or {}).get('resume_task_id'):
        return replace(outcome, text='')
    if interaction is not None and any((interaction.submission or {}).get(k) for k in (
            'clarification_choice', 'parameter_overrides', 'candidate_selection', 'rerun_revision_id', 'resume_task_id')):
        # Exact buttons/forms are deterministic transport. Their structured
        # outcome remains visible without a new conversational completion.
        if outcome.kind != 'clarify':
            return replace(outcome, text='')
    if outcome.error is not None and dialogue.language_failure(outcome.error.code) and outcome.error.code != 'INTERACTIVE_REFERENCE_INVALID':
        return dialogue.status_outcome(outcome, outcome.error.code)
    if interaction is not None and (outcome.kind == 'clarify' or outcome.status == 'failed'):
        return dialogue.explain_outcome(sessions, session_id, interaction, outcome, model)
    return replace(outcome, text='')
