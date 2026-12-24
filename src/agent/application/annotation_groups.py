"""Offer accepted clustering through the shared transient result handoff.

No grouping algorithm, source alignment or adapter publication lives here.
"""
from agent.orchestration.prior_outputs import bind_output, validate_binding
from agent.orchestration.verification_authority import _accepted_step
from agent.schemas import PriorOutputRef
from agent.schemas.verification_authority import AuthorityError
from .session_state import digest
from .result_reading import handoff


def accepted_producer(sessions, reference):
    """Resolve a planned accepted dataset to its recorded grouping producer."""
    if not isinstance(reference, PriorOutputRef) or reference.output_key != 'matrix_path':
        return None
    app = sessions._application
    binding = reference.binding
    validate_binding(binding, store=app.run_store, registry=app.registry)
    view = handoff(app.run_store, binding.run_id, binding.step_id)
    return None if view is None else view['groups']


def same_producer(grouping, selected):
    return grouping is not None and all(grouping[key] == selected[key]
        for key in ('run_id', 'step_id', 'accepted_step_sha256'))


def producer_reference(sessions, producer):
    app = sessions._application
    binding = bind_output(app.run_store, app.registry, producer['run_id'], producer['step_id'], 'dataset')
    if binding.accepted_step_sha256 != producer['accepted_step_sha256']:
        raise AuthorityError('Accepted grouping producer anchor changed.')
    return PriorOutputRef(binding, 'matrix_path')


def grouping(step, run_id, anchor):
    from agent.tools.analysis.cell_result import describe
    meta = describe(step.tool_name, step.result)
    if not meta or not meta.get('grouping'):
        return None
    identity = dict(run_id=run_id, step_id=step.step_id, accepted_step_sha256=anchor)
    return dict(handle='groups.' + digest(identity), **identity, n_cells=step.result['n_cells'],
                n_groups=step.result.get('n_clusters'), resolution=step.result.get('resolution',
                    step.result.get('parameters', {}).get('kwargs', {}).get('resolution')))


def choices(sessions, interaction, *, state=None):
    """Use actual grouping products across the Session, independent of navigation."""
    from .turn_context import result_groups
    state = state if state is not None else sessions.load(sessions._interaction_session_id)
    found = []
    for group in result_groups(interaction.snapshot, state):
        member = group['canonical']
        turn = next(t for t in state.results if t.revision_id == member['revision_id'])
        output = next(o for o in turn.outputs if o.name == member['output_name'])
        stored, _, _ = _accepted_step(sessions._application.run_store, output.run_id, output.step_id)
        row = grouping(stored, output.run_id, output.accepted_step_sha256)
        if row:
            found.append(dict(row, result=group['handle']))
    return found


def selected_results(sessions, interaction, handle, *, state=None):
    """Lower a typed grouping selection to its captured accepted result operands.

    Only actual accepted grouping ancestry can make an operand a scientific
    input. Presentation references and similarly named observation fields cannot.
    """
    from .turn_decisions import IntentError
    state = state if state is not None else sessions.load(sessions._interaction_session_id)
    offered = [row for row in choices(sessions, interaction, state=state) if row['handle'] == handle]
    if len(offered) != 1:
        raise IntentError('unavailable_context')
    return (offered[0]['result'],)
