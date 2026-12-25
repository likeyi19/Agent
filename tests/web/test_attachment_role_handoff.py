"""Candidate-first attachment Requirements, exact continuation and genuine inspection."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.application import InteractiveAgentApplication
from agent.providers import PlanningModelFactoryRegistry
from agent.application.uploads import H5ADUploadAdmission
from agent.web.app import create_app
from helpers import ScriptedModel, harness, submission, wait_turn
from test_chat_attachments import upload


OBJECTIVE = 'Inspect the dataset among these attachments.'


class RoleModel(ScriptedModel):
    def complete(self, *, prompt, response_schema):
        value = json.loads(prompt)
        if 'turn_schema_version' in value:
            self.calls.append(value)
            assert value['utterance'] == OBJECTIVE
            return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan',
                target='inspect_scATAC',input_files=[],input_results=[])))
        return super().complete(prompt=prompt, response_schema=response_schema)


def role_web(tmp_path, *, model_type=RoleModel):
    backend = harness(tmp_path)
    profiles = tuple(backend.service._profiles.values())
    def factory(profile):
        model = model_type(profile)
        backend.models.append(model)
        return model
    backend.service = InteractiveAgentApplication(tmp_path / 'workspace',
        model_profiles=profiles, default_profile_id='alpha',
        approved_source_roots=(tmp_path,), registry=backend.service._application.registry,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': factory}))
    root = backend.service._application._workspace._ensure_directory(tmp_path / 'workspace' / 'uploads')
    uploads = H5ADUploadAdmission(backend.service.resources, root)
    return backend, uploads


def send(client, *, turn='first', text=OBJECTIVE, ids=(), generation=0):
    body = submission(turn=turn, utterance=text, input_set_id=None,
                      attachment_ids=list(ids), generation=generation)
    if turn!='first' and text in ('Use the first file.','Use the second file.','Here is the file.'):
        previous=client.get('/api/v1/sessions/session/turns/first').json()
        question_turn='first'
        if ids:
            question_turn=turn+'-recheck'
            response=client.post('/api/v1/sessions/session/turns',json=dict(turn_id=question_turn,
                utterance='',expected_generation=generation,resume_task_id=previous['preparation_task_id'],attachment_ids=list(ids)))
            assert response.status_code==202,response.text
            previous=wait_turn(client,question_turn)
        assert previous.get('clarification_choices'),previous
        options=[c for c in previous['clarification_choices'] if c.get('source_input')]
        if ids:
            uploaded=client.get('/api/v1/sessions/session/attachments').json()['choices']
            label=next(r['label'] for r in uploaded if r['resource_id']==ids[-1])
            choice=next(c for c in options if c['label']==label)
        else:choice=options[1 if text=='Use the second file.' else 0]
        body=submission(turn=turn,utterance='',input_set_id=None,generation=generation,attachment_ids=list(ids))
        body['clarification_choice']=dict(question_turn_id=question_turn,handle=choice['handle'])
    response = client.post('/api/v1/sessions/session/turns', json=body)
    assert response.status_code == 202, response.text
    return wait_turn(client, turn), body


def test_missing_file_preserves_objective_without_run_then_upload_continues(tmp_path):
    backend, uploads = role_web(tmp_path)
    with TestClient(create_app(backend.service, uploads=uploads)) as client:
        client.post('/api/v1/sessions', json=dict(session_id='session'))
        pending, original = send(client)
        assert pending['status'] == 'clarification', pending
        assert pending['preparation_task_id'] and pending['response']['clarification']['reason']=='missing_parameter_value'
        state = backend.service._application.sessions.load('session')
        assert not state.turns and not state.revisions and not backend.science_calls
        assert not list((tmp_path / 'workspace' / 'runs').glob('**/*.json'))
        assert not list((tmp_path / 'workspace' / 'run_state').glob('**/*.json'))
        assert state.interactions[0].preparation['task_id'] is not None
        prompt = backend.models[0].calls[0]
        assert not prompt['dialogue'].get('selected_sources')
        assert sum('turn_schema_version' in c for c in backend.models[0].calls) == 1
        matrix = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
        accepted, body = send(client, turn='answer', text='Here is the file.', ids=(matrix,))
        assert accepted['status'] == 'succeeded', accepted
        assert backend.science_calls == ['inspect_scATAC']
        run = backend.service._application.run_store.load(accepted['run_id'])
        assert run.request.prompt == OBJECTIVE
        assert run.steps[0].resolved_arguments['path'] == uploads.resources.load(matrix).source_path
        assert backend.service._application.sessions.load('session').interactions[-1].preparation['task_id']==state.interactions[0].preparation['task_id']
        calls = sum(len(m.calls) for m in backend.models)
        assert client.post('/api/v1/sessions/session/turns', json=body).status_code == 202
        assert client.post('/api/v1/sessions/session/turns', json=original).status_code == 202
        assert client.get('/api/v1/sessions/session').status_code == 200
        assert backend.science_calls == ['inspect_scATAC']
        assert sum(len(m.calls) for m in backend.models) == calls


def test_candidate_roles_continue_original_objective_and_only_accept_bound_source(tmp_path):
    backend, uploads = role_web(tmp_path)
    with TestClient(create_app(backend.service, uploads=uploads)) as client:
        client.post('/api/v1/sessions', json=dict(session_id='session'))
        matrix = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
        notes = upload(client, 'notes.tsv', b'not scientific proof', token='notes').json()['resource_id']
        before = {rid: uploads.resources.load(rid).to_dict() for rid in (matrix, notes)}
        pending, original_body = send(client, ids=(matrix, notes))
        assert pending['status'] == 'clarification' and pending['revision_id'] is None, pending
        assert pending['preparation_task_id'] and pending['response']['clarification']['reason']=='missing_parameter_value'
        assert not backend.science_calls
        prompt = backend.models[0].calls[0]
        assert [m['source'] for m in prompt['dialogue']['selected_sources']] == ['source.'+matrix,'source.'+notes]
        encoded = json.dumps(prompt)
        for record in before.values():
            for key in ('source_path', 'source_sha256'):
                assert record[key] not in encoded
        accepted, body = send(client, turn='answer', text='Use the first file.')
        assert accepted['status'] == 'succeeded', accepted
        assert [a['use'] for a in accepted['attachments']] == ['consumed', 'staged']
        assert backend.science_calls == ['inspect_scATAC']
        run = backend.service._application.run_store.load(accepted['run_id'])
        assert run.request.prompt == OBJECTIVE
        assert run.steps[0].resolved_arguments['path'] == before[matrix]['source_path']
        assert notes not in json.dumps(run.request.to_dict())
        assert before == {rid: uploads.resources.load(rid).to_dict() for rid in before}
        assert client.post('/api/v1/sessions/session/turns', json=body).status_code == 202
        assert backend.science_calls == ['inspect_scATAC']
        assert client.post('/api/v1/sessions/session/turns', json={**original_body, 'attachment_ids': [notes, matrix]}).status_code == 409
        revision = client.get(f"/api/v1/sessions/session/revisions/{accepted['revision_id']}").json()
        assert revision
    # Reopen/retry without provider construction or access to historical source bytes.
    def forbidden(_):
        raise AssertionError('Historical read constructed a provider')
    restored = InteractiveAgentApplication(tmp_path / 'workspace',
        model_profiles=tuple(backend.service._profiles.values()), default_profile_id='alpha',
        approved_source_roots=(tmp_path,),
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': forbidden}))
    restored_uploads = H5ADUploadAdmission(restored.resources, uploads.root)
    with TestClient(create_app(restored, uploads=restored_uploads)) as client:
        assert client.get('/api/v1/sessions/session/turns/answer').json() == accepted
        for record in before.values():
            Path(record['source_path']).unlink()
        assert client.post('/api/v1/sessions/session/turns', json=body).status_code == 202
        assert client.get('/api/v1/sessions/session/turns/answer').json() == accepted


def test_followup_upload_appends_without_replacing_captured_attachment(tmp_path):
    backend, uploads = role_web(tmp_path)
    with TestClient(create_app(backend.service, uploads=uploads)) as client:
        client.post('/api/v1/sessions', json=dict(session_id='session'))
        notes = upload(client, 'notes.txt', b'neutral', token='notes').json()['resource_id']
        pending, _ = send(client, ids=(notes,))
        assert pending['status'] == 'clarification'
        matrix = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
        accepted, _ = send(client, turn='answer', text='Use the second file.', ids=(matrix,))
        assert accepted['status'] == 'succeeded', accepted
        assert [a['resource_id'] for a in accepted['attachments']] == [matrix]
        assert [a['use'] for a in accepted['attachments']] == ['consumed']
        original=backend.service._application.sessions.load('session').interactions[0]
        assert original.submission['attachments'][0]['resource_id']==notes
        state=backend.service._application.sessions.load('session')
        assert len({i.preparation['task_id'] for i in state.interactions})==1
        assert [m['resource_id'] for m in state.interactions[-1].admitted['file_inputs']['inspect']['path']]==[matrix]


def test_llm_role_does_not_qualify_neutral_bytes(tmp_path):
    backend, uploads = role_web(tmp_path)
    with TestClient(create_app(backend.service, uploads=uploads)) as client:
        client.post('/api/v1/sessions', json=dict(session_id='session'))
        neutral = upload(client, 'misleading.h5ad', b'invalid matrix').json()['resource_id']
        result, _ = send(client, ids=(neutral,))
        assert result['status'] == 'clarification' and result['revision_id'] is None, result
        assert not any(c.get('source_input') for c in result['clarification_choices'])
        assert not backend.science_calls
        assert result['attachments'][0]['use'] != 'consumed'
        assert uploads.resources.load(neutral).input_type == 'attachment'
        assert not backend.service._application.sessions.load('session').revisions


@pytest.mark.parametrize('variant', ['foreign', 'unknown', 'stale', 'changed_bytes', 'reordered'])
def test_pending_attachment_references_fail_closed(tmp_path, variant):
    backend, uploads = role_web(tmp_path)
    with TestClient(create_app(backend.service, uploads=uploads)) as client:
        for session in ('session', 'other'):
            client.post('/api/v1/sessions', json=dict(session_id=session))
        first = upload(client, 'first.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
        second = upload(client, 'second.h5ad', backend.source.read_bytes(), kind='h5ad', token='second').json()['resource_id']
        question,_ = send(client, ids=(first, second))
        ids = []
        if variant == 'foreign':
            ids = [upload(client, 'foreign.h5ad', backend.source.read_bytes(), kind='h5ad', session='other').json()['resource_id']]
        elif variant == 'unknown':
            ids = ['local-' + 'f' * 64]
        elif variant == 'changed_bytes':
            Path(uploads.resources.load(first).source_path).write_bytes(b'changed')
        elif variant == 'reordered':
            ids = [second, first]
        choice = next(row for row in question['clarification_choices'] if row.get('choice_identity')=='source.'+first)
        body = submission(turn='answer', utterance='', input_set_id=None,
            clarification_choice=dict(question_turn_id='first', handle=choice['handle']),
            attachment_ids=ids, generation=1 if variant == 'stale' else 0)
        response = client.post('/api/v1/sessions/session/turns', json=body)
        if variant in ('foreign', 'unknown', 'stale'):
            assert response.status_code in (404, 409), response.text
            assert sum('turn_schema_version' in c for m in backend.models for c in m.calls)==1
        elif variant == 'reordered':
            assert response.status_code == 202, response.text
            done = wait_turn(client,'answer')
            assert done['status']=='succeeded',done
            step, = backend.service._application.run_store.load(done['run_id']).steps
            assert step.resolved_arguments['path']==uploads.resources.load(first).source_path
            return
        else:
            assert response.status_code == 202, response.text
            result = wait_turn(client, 'answer')
            assert result['revision_id'] is None and result['status'] != 'succeeded', result
        assert not backend.science_calls
        state = backend.service._application.sessions.load('session')
        assert not state.revisions and state.interactions[0].preparation['task_id'] is not None


def test_staged_unused_bytes_do_not_gate_independent_scientific_consumption(tmp_path):
    backend, uploads = role_web(tmp_path)
    with TestClient(create_app(backend.service, uploads=uploads)) as client:
        client.post('/api/v1/sessions', json=dict(session_id='session'))
        matrix = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
        notes = upload(client, 'notes.txt', b'notes', token='notes').json()['resource_id']
        send(client, ids=(matrix, notes))
        Path(uploads.resources.load(notes).source_path).unlink()
        accepted, _ = send(client, turn='answer', text='Use the first file.')
        assert accepted['status'] == 'succeeded', accepted
        assert [item['use'] for item in accepted['attachments']] == ['consumed', 'staged']


def test_explicit_candidate_group_cannot_bypass_session_scope(tmp_path):
    from agent.application import InteractiveBoundaryError
    backend, uploads = role_web(tmp_path)
    with TestClient(create_app(backend.service, uploads=uploads)) as client:
        for session in ('session', 'other'):
            client.post('/api/v1/sessions', json=dict(session_id=session))
        rid = upload(client, 'notes.txt', b'notes').json()['resource_id']
        group = uploads.resources.compose_group([rid], attachment_candidates=True)
        with pytest.raises(InteractiveBoundaryError):
            backend.service.validate_submission('other', 'bad', OBJECTIVE,
                expected_generation=0, registered_input=group)
        assert not backend.models and not backend.science_calls


def test_pending_role_survives_new_application_before_answer(tmp_path):
    backend, uploads = role_web(tmp_path)
    with TestClient(create_app(backend.service, uploads=uploads)) as client:
        client.post('/api/v1/sessions', json=dict(session_id='session'))
        rid = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
        pending, _ = send(client, ids=(rid,))
        assert pending['status'] == 'clarification'
    service = InteractiveAgentApplication(tmp_path / 'workspace',
        model_profiles=tuple(backend.service._profiles.values()), default_profile_id='alpha',
        registry=backend.service._application.registry, approved_source_roots=(tmp_path,),
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': RoleModel}))
    restored_uploads = H5ADUploadAdmission(service.resources, uploads.root)
    with TestClient(create_app(service, uploads=restored_uploads)) as client:
        assert client.get('/api/v1/sessions/session/turns/first').json() == pending
        accepted, _ = send(client, turn='answer', text='Use the first file.')
        assert accepted['status'] == 'succeeded', accepted
        assert service._application.run_store.load(accepted['run_id']).request.prompt == OBJECTIVE
        assert backend.science_calls == ['inspect_scATAC']
