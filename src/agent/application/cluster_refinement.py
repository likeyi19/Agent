"""Scientific review and exact continuation for an accepted categorical grouping."""
import json

from agent.orchestration.prior_outputs import bind_output, validate_binding
from dataclasses import replace
from pathlib import Path

from agent.schemas import AgentPlan, AgentRequest, PlanStep, PriorOutputRef, StepOutputRef
from agent.schemas.orchestration import _serialize
from agent.tools.analysis import ccre_evolution as evo, ccre_refinement as measurements
from agent.tools.analysis.cluster_mapping import identity, validate
from .session_state import SessionConflictError, digest
from .turns import TurnOutcome, _update

DELIVERY = 'cluster_refinement'
STEP = 'refine_clusters'
PREFIX = 'cluster-refinement.'
CONFIRMATION_MESSAGES = ('published', 'retained', 'paired', 'retained_and_paired')


def defer_bound_pairing(admitted, plan):
    """Keep an already prepared all-groups pairing behind the review decision."""
    if DELIVERY not in admitted.get('delivery', ()) or admitted.get('tool') != evo.LANDSCAPE:
        return admitted, plan
    landscape = [step for step in plan.steps if step.tool_name == evo.LANDSCAPE]
    macros = [step for step in plan.steps if step.tool_name == evo.MACRO]
    if len(landscape) != 1 or len(macros) != 1:
        return admitted, plan
    source, pairing = landscape[0], macros[0]
    target = dict(pairing.arguments)
    path, sha = (target.pop(key, None) for key in ('landscape_path', 'landscape_sha256'))
    target.pop('output_dir', None)
    if (path != StepOutputRef(source.step_id, 'manifest_path')
            or sha != StepOutputRef(source.step_id, 'manifest_sha256')
            or pairing.depends_on != (source.step_id,)
            or any(pairing.step_id in step.depends_on for step in plan.steps)
            or target.get('clusters') != 'all'
            or any(isinstance(value, (PriorOutputRef, StepOutputRef)) for value in target.values())):
        return admitted, plan
    return (dict(admitted, cluster_followup=dict(step_id=pairing.step_id,
                 options=_serialize(target), original_plan=plan.to_dict())),
            replace(plan, steps=tuple(step for step in plan.steps if step != pairing)))


def _binding(sessions, outputs):
    app = sessions._application
    candidates = set()
    for output in outputs:
        run = app.run_store.load(output.run_id)
        step = next(step for step in run.steps if step.step_id == output.step_id)
        if step.tool_name in (evo.LANDSCAPE, evo.MERGE):
            sessions._validate_locator(output)
            candidates.add(bind_output(app.run_store, app.registry, output.run_id, output.step_id, 'landscape'))
    if len(candidates) != 1:
        raise ValueError('Select one accepted cCRE landscape to review.')
    binding, = candidates
    stored = validate_binding(binding, store=app.run_store, registry=app.registry, integrity=True)
    return binding, stored.result


def _generate(model, objective, evidence, language):
    from .responses import CONVERSATION_LANGUAGE, LANGUAGE_SCHEMA
    from .scientific_dialogue import _json, _language_complete
    from .turn_decisions import _object

    offered = measurements.model_evidence(evidence)
    labels = [row['cluster'] for row in evidence['groups']]
    pair_ids = {row['id']: row for row in offered['pairs']}
    pair_schema = {'type': 'string', **({'enum': list(pair_ids)} if pair_ids else {})}
    schema = _object(dict(language=LANGUAGE_SCHEMA, overview={'type': 'string'},
        confirmation_messages=_object({key: {'type': 'string'} for key in CONFIRMATION_MESSAGES}),
        merges={'type': 'array', 'items': _object(dict(
            groups={'type': 'array', 'items': {'type': 'string', 'enum': labels}},
            name={'type': 'string'}, reason={'type': 'string'},
            evidence={'type': 'array', 'items': pair_schema}))}))
    instructions = (
        'Review the accepted cCRE groups for the research objective. Base decisions primarily on high-dimensional '
        'identity centroid relationships and observed weighted neighborhood-graph connectivity. Normalized graph '
        'weight is inter-group weight divided by the geometric mean of total weighted group degrees. Within-group '
        'embedding RMS radius describes dispersion around its centroid. Use UMAP centroid separation, radius and '
        'category or optional promoter evidence only as supporting context. Use original IDs exactly. Suggest zero '
        'or more disjoint merges of at least two groups. There is no target group count or merging threshold. '
        'Retain groups with insufficient evidence. Use a short distinct proposed name for each merge, which must '
        'differ from all original labels. Cite actual pair IDs whose endpoints belong to the merge. Every member '
        'must participate in the cited graph of pair IDs and the cited graph must connect the proposed group. '
        'Give one concise qualitative reason per merge and a short overall judgment. Describe the measured '
        'embedding or graph structure. Only discuss measured biological categories or promoter associations. '
        'Embedding proximity alone cannot establish a shared biological state, regulatory function or cell identity. '
        'The interface displays exact numerical observations alongside citations, so avoid quoting approximate numbers. '
        'In confirmation_messages, provide one short standalone status sentence in the same conversational language '
        'for each outcome. Published means the confirmed grouping was published. Retained means the selected grouping '
        'was kept. Paired means macro-cCRE pairs were published. Retained_and_paired means both retention and pairing. '
        'Use no counts, placeholders or scientific interpretations in these sentences. '
        + CONVERSATION_LANGUAGE)
    reply = _language_complete(model, json.dumps(dict(instructions=instructions, objective=objective,
        conversation_language=language, evidence=offered), ensure_ascii=False), schema)
    reply = _json(reply)
    overview = reply['overview'].strip()
    if not overview or len(overview) > 1000 or reply['language'] not in ('en', 'zh', 'other'):
        raise ValueError('Invalid cluster review overview.')
    mapping = dict(zip(labels, labels, strict=True))
    used = set()
    names = set(labels)
    reasons = []
    for merge in reply['merges']:
        members = merge['groups']
        member_set = set(members)
        cited = merge['evidence']
        name, reason = merge['name'].strip(), merge['reason'].strip()
        if (len(member_set) < 2 or len(member_set) != len(members) or not member_set <= set(labels)
                or member_set & used or name in names or not reason or len(reason) > 800
                or not cited or len(cited) != len(set(cited))):
            raise ValueError('Invalid proposed cluster membership or rationale.')
        pairs = [pair_ids[key] for key in cited]
        if any(not set(pair['groups']) <= member_set for pair in pairs):
            raise ValueError('A citation refers to a group outside the proposed merge.')
        linked = {members[0]}
        for _ in members:
            for pair in pairs:
                if linked.intersection(pair['groups']):
                    linked.update(pair['groups'])
        if linked != member_set:
            raise ValueError('The cited evidence does not connect all proposed members.')
        mapping.update(dict.fromkeys(members, name))
        used.update(members)
        names.add(name)
        reasons.append(dict(groups=members, name=name, reason=reason, evidence=pairs))
    validate(labels, mapping)
    messages = reply.get('confirmation_messages')
    if not isinstance(messages, dict):
        messages = {}
    confirmation_messages = {key: text.strip() for key in CONFIRMATION_MESSAGES
        if isinstance(text := messages.get(key), str) and 0 < len(text.strip()) <= 240}
    return dict(mapping=mapping, reasons=reasons, overview=overview, language=reply['language'],
                evidence=evidence, reviewed_pair_ids=list(pair_ids),
                confirmation_messages=confirmation_messages)


def _confirmation_text(proposal, *, applied, paired, before, after):
    language = proposal['language']
    if language == 'other':
        messages = proposal.get('confirmation_messages', {})
        if not applied:
            key = 'retained_and_paired' if paired else 'retained'
            return messages.get(key, '')
        published = messages.get('published')
        result = f'{published} ({before} → {after})' if published else f'{before} → {after}'
        return ' '.join(filter(None, (result, messages.get('paired') if paired else None)))
    if not applied:
        if paired:
            return ('已保留原分组并发布 macro-cCRE 配对。' if language == 'zh'
                    else 'Retained the selected grouping and published macro-cCRE pairs.')
        return (f'已保留原分组（{before} 组）。' if language == 'zh'
                else f'Retained the selected grouping ({before} groups).')
    text = (f'已发布确认的分组（{before} → {after} 组）。' if language == 'zh'
            else f'Published the confirmed grouping ({before} → {after} groups).')
    if paired:
        text += ' 已发布 macro-cCRE 配对。' if language == 'zh' else ' Macro-cCRE pairs were published.'
    return text


def review(sessions, session_id, turn_id, outcome, model, *, fresh=False):
    from .responses import conversation_language

    state = sessions.load(session_id)
    interaction = next(item for item in state.interactions if item.turn_id == turn_id)
    admitted = _serialize(interaction.admitted)
    rid = state.turn(turn_id).revision_id if fresh else interaction.base_revision_id
    stage = 'cluster_source'
    try:
        revision = next((item for item in state.revisions if item.revision_id == rid), None)
        if revision is None or rid != state.active_revision_id:
            raise ValueError('Select an active accepted cCRE landscape first.')
        if fresh:
            outputs = tuple(row for row in revision.outputs if row.run_id == revision.run_id)
        else:
            from .turn_context import result_groups
            groups = {row['handle']: row for row in result_groups(interaction.snapshot, state)}
            selected = admitted.get('input_results', ())
            if selected:
                selected_groups = [groups[handle] for handle in selected]
                sources = {row['canonical']['revision_id'] for row in selected_groups}
                if len(sources) != 1:
                    raise ValueError('Select one accepted cCRE landscape to review.')
                rid, = sources
                revision = next(row for row in state.revisions if row.revision_id == rid)
                names = {member['output_name'] for row in selected_groups for member in row['members']}
                outputs = tuple(row for row in revision.outputs if row.name in names)
            else:
                outputs = revision.outputs
        binding, result = _binding(sessions, outputs)
        evidence = evo.isolated(evo.REVIEW, dict(
            landscape_path=result['manifest_path'], landscape_sha256=result['manifest_sha256']))
        stage = 'cluster_proposal'
        proposal = _generate(model, interaction.utterance, evidence,
                             conversation_language(state.interactions, through_turn=turn_id))
    except (ValueError, RuntimeError, KeyError, TypeError, OSError) as exc:
        import logging
        from agent.orchestration.planning_diagnostics import log_operation_event
        log_operation_event(logging.getLogger(__name__), 'cluster_refinement.review_failed',
                            context=(session_id, turn_id), stage=stage, error=exc)
        text = ('Cluster review could not be completed for the selected cCRE landscape.'
                if stage == 'cluster_source' else 'Cluster review could not be completed. The proposal did not pass evidence review.')
        if fresh:
            return TurnOutcome('execute', outcome.status, text=text)
        _update(sessions, turn_id, status='failed')
        return TurnOutcome('answer', 'unavailable', text=text)
    record = dict(proposal=proposal, binding=binding.to_dict(), revision_id=rid,
                  base_revision_id=state.active_revision_id, generation=state.generation)
    if fresh and 'cluster_followup' in admitted:
        record['pairing'] = admitted['cluster_followup']['options']
    _update(sessions, turn_id, cluster_review=record, **({} if fresh else {'status': 'answered'}))
    view = {key: proposal[key] for key in ('mapping', 'reasons')}
    view.update(handle=PREFIX + digest(record), generation=state.generation,
                grouping_field=evidence['grouping_field'], revision_id=rid,
                base_revision_id=state.active_revision_id,
                evidence=dict(measurements.model_evidence(evidence), manifest_sha256=result['manifest_sha256']))
    return TurnOutcome('execute' if fresh else 'answer', outcome.status if fresh else 'answered',
                       text=proposal['overview'], language=proposal['language'], cluster_refinement=view)


def is_confirmation(submission):
    return (submission or {}).get('clarification_choice', {}).get('handle', '').startswith(PREFIX)


def confirm(sessions, interaction, state):
    from agent.schemas.prior_output import PriorOutputBinding
    from .dialogue_execution import _bind_arguments, execute
    from .turn_decisions import ExplicitArgument

    submission = interaction.submission
    choice = submission['clarification_choice']
    origin_id = choice['question_turn_id']
    origin = state.interactions[-1] if state.interactions else None
    record = None if origin is None or origin.turn_id != origin_id else origin.cluster_review
    if (record is None or origin.presentation is None or record['generation'] != state.generation
            or record['base_revision_id'] != state.active_revision_id or interaction.utterance
            or submission.get('selected_results') or submission.get('execution_inputs')
            or submission.get('registered_input') or submission.get('candidate_selection')):
        raise SessionConflictError('The displayed cluster review has changed.')
    view = origin.presentation.get('cluster_refinement') or {}
    handle = PREFIX + digest(_serialize(record))
    action = choice['handle'].removeprefix(handle + '.')
    if view.get('handle') != handle or action not in ('accept', 'skip'):
        raise SessionConflictError('The displayed cluster review has changed.')
    app = sessions._application
    binding = PriorOutputBinding(**_serialize(record['binding']))
    stored = validate_binding(binding, store=app.run_store, registry=app.registry, integrity=True)
    proposal = _serialize(record['proposal'])
    if (stored.result['manifest_sha256'] != proposal['evidence']['source']['sha256']
            or stored.result['manifest_path'] != proposal['evidence']['source']['path']):
        raise SessionConflictError('The accepted cluster evidence has changed.')
    rows = _serialize(submission.get('parameter_overrides', ()))
    if rows and (action == 'skip' or len(rows) != 1 or rows[0]['tool'] != evo.MERGE
                 or rows[0]['argument'] != 'mapping' or rows[0]['step_id'] != STEP):
        raise SessionConflictError('The submitted parameters do not belong to this cluster review.')
    mapping = rows[0]['value'] if rows else proposal['mapping']
    try:
        validate(proposal['mapping'], mapping)
    except ValueError as exc:
        raise SessionConflictError(str(exc)) from exc
    confirmation = dict(origin_turn_id=origin_id, action=action, edited=mapping != proposal['mapping'],
                        mapping=mapping, revision_id=record['revision_id'])
    language = proposal['language']
    inputs = _bind_arguments(app.registry, '', {}, tuple(ExplicitArgument(**row) for row in rows))
    declared = dict(arguments=rows) if rows else {}
    if action == 'skip':
        confirmation.update(mapping=dict(zip(mapping, mapping, strict=True)), edited=False)
    apply = action == 'accept' and not identity(mapping)
    pairing = _serialize(record.get('pairing'))
    if not apply and pairing is None:
        recorded = dict(kind='answer')
        if rows:
            recorded = dict(kind='execute', operation='plan', tool=evo.MERGE, inputs=inputs, **declared)
        _update(sessions, interaction.turn_id, status='answered',
                admitted=dict(recorded, cluster_confirmation=confirmation))
        size = len(mapping)
        text = _confirmation_text(proposal, applied=False, paired=False, before=size, after=size)
        return TurnOutcome('answer', 'answered', text=text, language=language)
    request_id = 'turn-' + digest(dict(session=state.session_id, turn=interaction.turn_id))
    objective = 'Apply the researcher-confirmed grouping to the accepted cCRE landscape.'
    effective, _ = app._prepare_request(AgentRequest(request_id, objective, {}))
    root = effective.inputs['output_dir']
    source = dict(landscape_path=PriorOutputRef(binding, 'manifest_path'),
                  landscape_sha256=PriorOutputRef(binding, 'manifest_sha256'))
    steps = []
    if apply:
        steps.append(PlanStep(STEP, evo.MERGE, dict(source, mapping=mapping, proposal=proposal,
            output_dir=str(Path(root) / 'refined') if pairing is not None else root)))
        source = dict(landscape_path=StepOutputRef(STEP, 'manifest_path'),
                      landscape_sha256=StepOutputRef(STEP, 'manifest_sha256'))
    if pairing is not None:
        steps.append(PlanStep('macro_ccre_pairs', evo.MACRO, dict(source, **pairing,
            output_dir=str(Path(root) / 'pairs') if apply else root), (STEP,) if apply else ()))
    plan = AgentPlan(request_id + ':confirmed', request_id, 'structured scientific continuation', tuple(steps))
    admitted = dict(kind='execute', operation='plan', tool=steps[0].tool_name, request_id=request_id,
                    revision_id=record['base_revision_id'], inputs=inputs, cluster_confirmation=confirmation,
                    objective=objective, **declared)
    _update(sessions, interaction.turn_id, status='admitted', admitted=admitted)
    outcome = execute(sessions, interaction, admitted, None, prepared_plan=plan)
    before, after = len(mapping), len(set(mapping.values()))
    if outcome.status == 'activated':
        text = _confirmation_text(proposal, applied=apply, paired=pairing is not None, before=before, after=after)
        return replace(outcome, text=text, language=language)
    return outcome
