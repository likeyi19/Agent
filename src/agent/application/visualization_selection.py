"""Select among qualified coloring fields through exact interaction choices."""

from agent.schemas.orchestration import _serialize

from .session_state import SessionConflictError, digest


def plot_delivery(interaction, coordinates, outcomes, layout):
    plots, options = [], []
    for row in outcomes:
        index = row['index']
        plots.append(dict(index=index, fields=row['fields'],
                          status='unavailable' if row['status'] == 'unavailable' else 'pending'))
        if not options and row.get('options'):
            for choice in row['options']:
                handle = 'viz.' + digest(dict(turn_id=interaction.turn_id, coordinates=coordinates,
                                             index=index, field=choice['field']))
                options.append(dict(handle=handle, index=index, **choice))
    return dict(visualization='pending' if options else 'unavailable', plots=plots, layout=layout,
                coordinates={k: coordinates[k] for k in ('revision_id', 'name', 'names', 'slot') if k in coordinates},
                **({'options': options} if options else {}))


def unavailable_plots(drawing):
    requests = drawing['colorings'] or ({'fields': ()},)
    return dict(visualization='unavailable', layout=drawing['layout'],
        plots=[dict(index=index, fields=list(row['fields']), status='unavailable')
               for index, row in enumerate(requests)])


def native_coordinate_plots(figures, drawing, coordinate):
    """Match a separate plot for every requested field on the selected output."""
    if drawing['layout'] != 'separate' or not drawing['colorings']:
        return (), {}
    available = {}
    for figure in figures:
        metadata = figure['metadata']
        if not metadata.get('coordinates') or 'coloring' not in metadata:
            continue
        if any(all(source.get('output', {}).get(k) == coordinate[k]
                   for k in ('run_id', 'step_id', 'accepted_step_sha256')) for source in metadata['sources']):
            available[metadata['coloring']] = figure
    matched, plots = [], []
    for index, row in enumerate(drawing['colorings']):
        fields = row['fields']
        if row['labels'] != 'coordinates' or len(fields) != 1 or fields[0] not in available:
            return (), {}
        figure = available[fields[0]]
        matched.append(figure)
        plots.append(dict(index=index, fields=list(fields), status='delivered', figure_id=figure['metadata']['figure_id']))
    return tuple(matched), dict(visualization='delivered', plots=plots, layout=drawing['layout'],
                                coordinates={k: coordinate[k] for k in ('revision_id', 'name')})


def match_published_plots(delivery, figures):
    for plot in delivery['plots']:
        if plot['status'] != 'pending':
            continue
        for figure in figures:
            metadata = figure['metadata']
            if plot['index'] in metadata.get('requested_plot_indices', ()):
                plot.update(status='delivered', figure_id=metadata['figure_id'])
                break
        else:
            plot['status'] = 'unavailable'
    count = sum(plot['status'] == 'delivered' for plot in delivery['plots'])
    delivery['visualization'] = ('delivered' if count == len(delivery['plots']) else
                                 'partial' if count else 'unavailable')
    return delivery


def question_outcome(sessions, interaction, delivery):
    from agent.locales import message, resolve_locale
    from .responses import conversation_language
    from .turn_decisions import Clarify
    from .turns import TurnOutcome

    state = sessions.load(sessions._interaction_session_id)
    locale = resolve_locale(conversation_language(state.interactions, through_turn=interaction.turn_id))
    options = delivery['options']
    return TurnOutcome('clarify', 'clarification', Clarify('ambiguous_plot_field',
        tuple(choice['label'] for choice in options), True),
        text=message(locale, 'clarification.plotField'), language=locale,
        visualization_options=options)


def offered_choices(response, language):
    from agent.locales import resolve_locale
    from .preparation_state import field_choice_label

    locale = resolve_locale(language)
    return tuple(dict(handle=c['handle'], action='visualization_field',
        label=c['label'], display_label=field_choice_label(locale, c['label'], c['count']),
        field_presentation=dict(label=c['label'], count=c['count']))
        for c in (response.visualization_options or ()))


def submitted_option(interaction, question):
    choice = (interaction.submission or {}).get('clarification_choice') or {}
    if question.turn_id != choice.get('question_turn_id'):
        return None
    return next((c for c in (question.presentation or {}).get('visualization_options', ())
                 if c['handle'] == choice.get('handle')), None)


def typed_answer(sessions, interaction, preceding, model):
    choice = (interaction.submission or {}).get('clarification_choice') or {}
    if not choice.get('handle', '').startswith('viz.'):
        return None

    from dataclasses import replace
    from .result_reading import coordinate_plot_request
    from .scientific_dialogue import answer, completion
    from .turns import _update, TurnOutcome

    if not preceding.interactions:
        raise SessionConflictError('The current coloring question is unavailable.')
    question = preceding.interactions[-1]
    selected = submitted_option(interaction, question)
    if selected is None:
        raise SessionConflictError('Coloring field choice was not offered by the current question.')
    turn = next((t for t in preceding.turns if t.turn_id == question.turn_id), None)
    scope = (question.base_revision_id, question.base_generation) if turn is None else (
        turn.revision_id, question.base_generation + 1)
    if scope != (interaction.base_revision_id, interaction.base_generation):
        raise SessionConflictError('Coloring field choice belongs to a different result scope.')

    prior = question.admitted or {}
    continuation = prior.get('visualization_continuation') or dict(source_turn_id=question.turn_id, choices={})
    continuation = dict(_serialize(continuation))
    continuation['choices'][str(selected['index'])] = selected['field']
    admitted = dict(kind='answer', intent='scientific', dialogue_version=1,
                    visualization_continuation=continuation, comparison=None, previous_subject=None,
                    predecessor=None)
    candidate = replace(interaction, admitted=admitted)
    request = coordinate_plot_request(sessions, preceding.session_id, candidate)
    state, source_turn, origin, drawing, _ = request
    from .result_reading import _captured_output, _selected_outputs
    target = None
    if not drawing['coordinates'].startswith('source.'):
        coordinate = (_selected_outputs(sessions, state, source_turn, 'visualization_coordinates')[
                          selected['index'] // len(drawing['colorings'])]
                      if drawing['coordinates'] == 'new' else _captured_output(
                          sessions, state, origin, drawing['coordinates']))
        target = dict(revision_id=coordinate['revision_id'], output_name=coordinate['name'],
                      accepted_step_sha256=coordinate['accepted_step_sha256'], subject=None)
    admitted.update(target=target, focus=origin.utterance)
    _update(sessions, interaction.turn_id, admitted=admitted, status='admitted')
    presenter = replace(interaction, admitted=admitted)
    if any(r.turn_id == source_turn.turn_id for r in state.revisions):
        result = completion(sessions, preceding.session_id, source_turn.turn_id, TurnOutcome('answer', 'answered'),
                            model=model, presentation=presenter)
    else:
        result = answer(sessions, preceding.session_id, presenter, model, question=origin.utterance)
    _update(sessions, interaction.turn_id,
            status='clarification' if result.visualization_options else 'answered')
    return result
