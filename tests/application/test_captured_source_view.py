"""Pure captured-source identity contracts; no files, providers or science."""
from dataclasses import replace

import pytest

pytestmark = pytest.mark.usefixtures('isolated_binding_catalog')


from agent.application.dialogue_execution import (
    captured_input_group,
)
from agent.application.local_resources import (
    LocalResourceAdmission, RegisteredInput, RegisteredInputGroup, file_handle,
)
from agent.application.session_state import Interaction, SessionError
from agent.orchestration import build_default_tool_registry
from agent.schemas.orchestration import _serialize


def member(n):
    return dict(resource_id='local-' + f'{n:064x}', record_sha256=f'{n:064x}',
                source_sha256=f'{n+10:064x}', source_path=f'/simulated/source-{n}.h5ad',
                input_type='h5ad', label=f'Simulated source {n}')


def submission(binding, **extra):
    return dict(execution_inputs=_serialize(binding.execution_inputs),
                registered_input=binding.attribution(), **extra)


def single_candidate(*, extra=False, pending=None):
    selected = member(2)
    registered = RegisteredInput(selected['resource_id'], selected['record_sha256'], 'inspect_scATAC',
        dict(input_path=selected['source_path']), composition='h5ad-science.v1')
    candidates = RegisteredInputGroup([selected, member(1)] if extra else [selected], {},
                                      attachment_candidates=True)
    return Interaction('single', 'Use this supplied matrix and its annotations.', None, 0,
        dict(dialogue={}, **({} if pending is None else dict(prerequisite=pending))),
        submission=submission(registered, candidate_input=candidates.attribution()))


@pytest.mark.parametrize('extra', [False, True])
def test_ordinary_single_h5ad_candidate_uses_the_same_group_field_and_role_owner(extra):
    current = single_candidate(extra=extra)
    original = _serialize(current.submission)
    view = captured_input_group(current)
    assert view.members[0] == member(2)
    assert len(view.members) == (2 if extra else 1)
    assert not view.execution_inputs and view.attachment_candidates
    assert view.member(file_handle(member(2))) == member(2)
    assert _serialize(current.submission) == original


@pytest.mark.parametrize('change', ['primary_identity', 'primary_path', 'extra_scalar'])
def test_single_candidate_projection_rejects_substituted_primary_identity_or_inputs(change):
    current = single_candidate(extra=True)
    values = _serialize(current.submission)
    if change == 'primary_identity':
        values['registered_input']['resource_id'] = member(1)['resource_id']
    elif change == 'primary_path':
        values['execution_inputs']['input_path'] = member(1)['source_path']
    else:
        values['execution_inputs']['n_components'] = 3
    with pytest.raises(ValueError):
        captured_input_group(replace(current, submission=values))
