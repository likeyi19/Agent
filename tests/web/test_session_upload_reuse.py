"""Previous uploads remain candidates; the operation chooses its files."""
import json
from pathlib import Path

import anndata as ad
import pytest

from helpers import ScriptedModel, submission, wait_turn
from test_chat_attachments import chat, upload


def send(client, turn, text, generation, **extra):
    body = submission(turn, generation, text, input_set_id=None, **extra)
    response = client.post('/api/v1/sessions/session/turns', json=body)
    assert response.status_code == 202, response.text
    return wait_turn(client, turn), body


@pytest.fixture
def reuse_model(monkeypatch):
    original = ScriptedModel.complete
    seen = []

    def complete(self, *, prompt, response_schema):
        p = json.loads(prompt)
        if 'turn_schema_version' in p:
            seen.append(p)
            if p['utterance'].startswith(('Reuse', 'Use the earlier matrix.', 'Inspect my matrix again.')):
                sources = p['dialogue']['session_files']
                matrices = [row for row in sources if row['input_type'] == 'h5ad']
                if len(matrices) > 1 and 'second' in p['utterance']:
                    matrices = [row for row in matrices if row['label'] == 'second.h5ad']
                return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan',
                    target='inspect_scATAC', candidates=['inspect_scATAC'], input_results=[],
                    input_files=[row['source'] for row in matrices])))
        if 'semantic_prompt_version' in p:
            files = p.get('research_context', {}).get('task', {}).get('selected_sources', [])
            if len(files) == 1:
                return json.dumps(dict(schema_version=4, decision=dict(kind='plan',
                    products=[dict(name='inspection',step_id='inspect',product='n_cells',use=[])],steps=[
                    dict(step_id='inspect', tool='inspect_scATAC', control_dependencies=[], sources=[
                        dict(target='dataset',source=dict(kind='input',input=files[0]['source']))])])))
        return original(self, prompt=prompt, response_schema=response_schema)

    monkeypatch.setattr(ScriptedModel, 'complete', complete)
    return seen


def test_inspection_then_explicit_reuse_without_reupload_and_exact_retry(chat, reuse_model):
    client, backend, uploads = chat
    rid = upload(client, 'original.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
    first, _ = send(client, 'first', 'Inspect this file.', 0, resource_id=rid, attachment_ids=[rid])
    assert first['status'] == 'succeeded'
    second, body = send(client, 'second', 'Reuse the file and inspect it again.', 1)
    assert second['status'] == 'succeeded', second
    state = backend.service._application.sessions.load('session')
    current = state.interactions[-1]
    assert current.submission['execution_inputs'] == {}
    assert 'registered_input' not in current.submission and 'attachments' not in current.submission
    assert current.admitted['file_inputs']['inspect']['path'][0]['resource_id'] == rid
    assert state.current_task['operations'][0]['sources'][0]['input_name'] == 'source.' + rid
    run = backend.service._application.run_store.load(second['run_id'])
    assert run.steps[0].resolved_arguments['path'] == uploads.resources.load(rid).source_path
    assert backend.science_calls == ['inspect_scATAC', 'inspect_scATAC']
    calls = len(backend.models)
    # Later upload availability and missing bytes cannot change completed retries.
    upload(client, 'later.txt', b'not a scientific input', token='later')
    Path(uploads.resources.load(rid).source_path).unlink()
    assert client.post('/api/v1/sessions/session/turns', json=body).status_code == 202
    assert client.get('/api/v1/sessions/session/turns/second').json() == second
    assert len(backend.models) == calls and len(backend.science_calls) == 2
    assert backend.service.reopen_session('session').active_revision_id == second['revision_id']


def test_candidates_do_not_bind_answers_or_unselected_execution(chat, reuse_model):
    client, backend, _ = chat
    rid = upload(client, 'original.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
    send(client, 'first', 'Inspect this file.', 0, resource_id=rid, attachment_ids=[rid])
    answer, _ = send(client, 'answer', 'How many cells?', 1)
    assert answer['status'] == 'answered'
    assert backend.science_calls == ['inspect_scATAC']
    result, _ = send(client, 'no-role', 'Inspect again.', 1)
    assert result['status'] != 'succeeded'
    state = backend.service._application.sessions.load('session')
    assert state.interactions[-1].admitted['inputs'] == {}
    assert 'registered_input' not in state.interactions[-1].admitted
    assert backend.science_calls == ['inspect_scATAC']


def test_multiple_sources_require_exact_model_selection_and_explicit_inputs_win(chat, reuse_model):
    client, backend, uploads = chat
    ids = [upload(client, name, backend.source.read_bytes(), token=str(i), kind='h5ad').json()['resource_id']
           for i, name in enumerate(('first.h5ad', 'second.h5ad'))]
    for i, rid in enumerate(ids):
        result, _ = send(client, f'inspect-{i}', 'Inspect this file.', i,
                         resource_id=rid, attachment_ids=[rid])
        assert result['status'] == 'succeeded'
    # Current input remains primary while earlier uploads are offered as candidates.
    assert reuse_model[-1]['dialogue']['selected_sources'][0]['label'] == 'second.h5ad'
    result, _ = send(client, 'reuse', 'Reuse the second file and inspect it.', 2)
    assert result['status'] == 'succeeded', result
    state = backend.service._application.sessions.load('session')
    assert {s['label'] for s in reuse_model[-1]['dialogue']['session_files']} == {'first.h5ad', 'second.h5ad'}
    assert [m['resource_id'] for m in state.interactions[-1].admitted['file_inputs']['inspect']['path']] == ids[1:]
    run = backend.service._application.run_store.load(result['run_id'])
    assert run.steps[0].resolved_arguments['path'] == uploads.resources.load(ids[1]).source_path
    # Another Session receives none of these private candidates.
    profile, inputs, offered, state, duplicate = backend.service._checked_submission(
        'other', 'check', 'Inspect my file.', expected_generation=0)
    assert not uploads.resources.session_records('other')


def test_selected_prior_source_mutation_fails_before_science(chat, reuse_model):
    client, backend, uploads = chat
    rid = upload(client, 'original.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
    send(client, 'first', 'Inspect this file.', 0, resource_id=rid, attachment_ids=[rid])
    Path(uploads.resources.load(rid).source_path).write_bytes(b'changed')
    result, _ = send(client, 'reuse', 'Reuse the file.', 1)
    assert result['status'] == 'failed', result
    assert backend.science_calls == ['inspect_scATAC']


def test_candidate_bound_never_silently_truncates_history(chat, reuse_model):
    client, backend, _ = chat
    rid = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
    notes = [upload(client, f'note-{i}.txt', b'note', token=f'note-{i}').json()['resource_id']
             for i in range(16)]
    send(client, 'first', 'Inspect this file.', 0, resource_id=rid, attachment_ids=[rid, *notes[:15]])
    send(client, 'second', 'Inspect this file.', 1, resource_id=rid, attachment_ids=[notes[15]])
    _, _, offered, _, _ = backend.service._checked_submission(
        'session', 'next', 'Which file?', expected_generation=2)
    assert not {'available_input', 'available_input_overflow', 'scientific_source_inventory'} & offered.keys()
    assert len(backend.science_calls) == 2
    assert len(backend.service.resources.session_records('session')) == 17


def test_large_session_resource_inventory_discovers_and_binds_early_and_late_uploads(chat, tmp_path, reuse_model):
    client, backend, uploads = chat
    smaller = tmp_path / 'one-cell.h5ad'
    ad.read_h5ad(backend.source)[:1].write_h5ad(smaller)
    ids = []
    for index in range(401):
        if index in (0, 400):
            path = backend.source if index == 0 else smaller
            name, data, kind = f'matrix-{index}.h5ad', path.read_bytes(), 'h5ad'
        else:
            name, data, kind = f'note-{index}.txt', b'note', 'attachment'
        response = upload(client, name, data, token=str(index), kind=kind)
        assert response.status_code == 201, response.text
        ids.append(response.json()['resource_id'])
    response = client.get('/api/v1/sessions/session/attachments?available_only=true')
    assert response.status_code == 200, response.text
    assert {row['resource_id'] for row in response.json()['choices']} == set(ids)
    assert not client.get('/api/v1/sessions/other/attachments?available_only=true').json()['choices']

    for generation, (rid, cells) in enumerate(((ids[0], 2), (ids[-1], 1))):
        result, _ = send(client, f'inspect-{generation}', 'Inspect my selected matrix.',
                         generation, attachment_ids=[rid])
        assert result['status'] == 'succeeded', result
        state = backend.service._application.sessions.load('session')
        current = state.interactions[-1]
        assert 'scientific_source_inventory' not in current.submission
        shown = reuse_model[-1]['dialogue']
        assert len(shown['session_files']) == 400
        assert len(shown['selected_sources']) == 1
        step = backend.service._application.run_store.load(result['run_id']).steps[0]
        assert step.resolved_arguments['path'] == uploads.resources.load(rid).source_path
        assert step.result['n_cells'] == cells

    question, _ = send(client, 'question', 'Inspect my matrix again.', 2)
    assert question['status'] == 'clarification', question
    choices = {choice['label']: choice['handle'] for choice in question['clarification_choices']}
    assert set(choices) == {'matrix-0.h5ad', 'matrix-400.h5ad'}
    continued, _ = send(client, 'continue', '', 2, clarification_choice=dict(
        question_turn_id='question', handle=choices['matrix-400.h5ad']))
    assert continued['status'] == 'succeeded', continued
    step = backend.service._application.run_store.load(continued['run_id']).steps[0]
    assert step.resolved_arguments['path'] == uploads.resources.load(ids[-1]).source_path
    assert backend.science_calls == ['inspect_scATAC'] * 3


def test_missing_unselected_source_does_not_block_evidence_answer(chat, reuse_model):
    client, backend, uploads = chat
    rid = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
    send(client, 'first', 'Inspect this file.', 0, resource_id=rid, attachment_ids=[rid])
    Path(uploads.resources.load(rid).source_path).unlink()
    result, _ = send(client, 'answer', 'How many cells?', 1)
    assert result['status'] == 'answered'
    assert backend.science_calls == ['inspect_scATAC']


def test_all_sixteen_offered_candidate_positions_are_selectable(chat, reuse_model):
    client, backend, uploads = chat
    notes = [upload(client, f'note-{i}.txt', b'note', token=f'note-{i}').json()['resource_id']
             for i in range(15)]
    rid = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
    send(client, 'first', 'Inspect this file.', 0, resource_id=rid, attachment_ids=[*notes, rid])
    result, _ = send(client, 'reuse', 'Reuse the last file and inspect it.', 1)
    assert result['status'] == 'succeeded', result
    current = backend.service._application.sessions.load('session').interactions[-1]
    assert len(reuse_model[-1]['dialogue']['session_files']) == 16
    assert current.admitted['file_inputs']['inspect']['path'][0]['resource_id'] == rid
    run = backend.service._application.run_store.load(result['run_id'])
    assert run.steps[0].resolved_arguments['path'] == uploads.resources.load(rid).source_path


def test_new_attachment_keeps_historical_source_and_retry_offer(chat, reuse_model):
    client, backend, uploads = chat
    rid = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
    send(client, 'first', 'Inspect this file.', 0, resource_id=rid, attachment_ids=[rid])
    note = upload(client, 'reference.tsv', b'opaque companion', token='reference').json()['resource_id']
    result, body = send(client, 'reuse', 'Reuse the second file and inspect it.', 1, attachment_ids=[note])
    assert result['status'] == 'succeeded', result
    prompt = reuse_model[-1]['dialogue']
    assert prompt['current_turn_sources'] == ['source.' + note]
    assert [s['label'] for s in prompt['selected_sources']] == ['reference.tsv']
    assert [s['label'] for s in prompt['session_files']] == ['matrix.h5ad']
    state = backend.service._application.sessions.load('session')
    assert [m['resource_id'] for m in state.interactions[-1].submission['registered_input']['members']] == [note]
    before = len(backend.models)
    other = upload(client, 'later.h5ad', backend.source.read_bytes(), token='later', kind='h5ad').json()['resource_id']
    send(client, 'later', 'Inspect this file.', 2, resource_id=other, attachment_ids=[other])
    Path(uploads.resources.load(rid).source_path).unlink()
    assert client.post('/api/v1/sessions/session/turns', json=body).status_code == 202
    assert client.get('/api/v1/sessions/session/turns/reuse').json() == result
    assert len(backend.models) == before + 1


def test_overflow_preserves_current_files_without_selecting_historical_subset(chat):
    client, backend, _ = chat
    rid = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
    notes = [upload(client, f'note-{i}.txt', b'note', token=f'note-{i}').json()['resource_id']
             for i in range(16)]
    send(client, 'first', 'Inspect.', 0, resource_id=rid, attachment_ids=[rid, *notes[:15]])
    send(client, 'second', 'Inspect.', 1, resource_id=rid, attachment_ids=[notes[15]])
    _, _, offered, _, _ = backend.service._checked_submission(
        'session', 'next', 'Use this attachment.', expected_generation=2, attachment_ids=[notes[0]])
    assert not {'available_input', 'available_input_overflow', 'scientific_source_inventory'} & offered.keys()
    assert [m['resource_id'] for m in offered['registered_input']['members']] == [notes[0]]


def test_mixed_candidate_clarification_keeps_captured_handles(chat, reuse_model):
    client, backend, uploads = chat
    rid = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
    send(client, 'first', 'Inspect.', 0, resource_id=rid, attachment_ids=[rid])
    note = upload(client, 'reference.tsv', b'companion', token='reference').json()['resource_id']
    pending, _ = send(client, 'pending', 'Clarify my source.', 1, attachment_ids=[note])
    assert pending['status'] == 'clarification'
    later = upload(client, 'later.txt', b'later companion', token='later').json()['resource_id']
    result, body = send(client, 'answer', 'Use the earlier matrix.', 1, attachment_ids=[later])
    assert result['status'] == 'succeeded', result
    prompt = reuse_model[-1]['dialogue']
    assert [s['label'] for s in prompt['selected_sources']] == ['later.txt']
    assert {s['label'] for s in prompt['session_files']} == {'reference.tsv', 'matrix.h5ad'}
    step = backend.service._application.run_store.load(result['run_id']).steps[0]
    assert step.resolved_arguments['path'] == uploads.resources.load(rid).source_path
    assert client.post('/api/v1/sessions/session/turns', json=body).status_code == 202
    assert backend.science_calls == ['inspect_scATAC', 'inspect_scATAC']
