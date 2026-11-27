import json
from threading import Event
from time import monotonic, sleep

from fastapi.testclient import TestClient

from agent.web.app import create_app
from helpers import ScriptedModel, harness, submission, wait_turn


def test_turn_language_inherits_then_switches_before_scientific_completion(tmp_path, monkeypatch):
    entered, resolve = Event(), Event()
    interpretations = []
    complete = ScriptedModel.complete

    def scripted(self, *, prompt, response_schema):
        request = json.loads(prompt)
        payload = complete(self, prompt=prompt, response_schema=response_schema)
        if 'turn_schema_version' not in request:
            return payload
        assert 'language' in response_schema['required']
        interpretation = json.loads(payload)
        interpretations.append(request['conversation_language'])
        if '请' in request['utterance']:
            interpretation['language'] = 'zh'
        else:
            entered.set()
            assert resolve.wait(10)
            interpretation['language'] = 'en'
        return json.dumps(interpretation)

    monkeypatch.setattr(ScriptedModel, 'complete', scripted)
    backend = harness(tmp_path)
    with TestClient(create_app(backend.service, input_sets=backend.input_sets)) as client:
        session_url = '/api/v1/sessions/session'
        assert 'language' not in client.post('/api/v1/sessions', json={'session_id':'session'}).json()
        assert client.post(session_url + '/turns',
            json=submission(utterance='Inspect 请检查矩阵。')).status_code == 202
        first = wait_turn(client)
        assert first['status'] == 'succeeded' and first['language'] == 'zh'
        assert first['submitted_attachment_ids'] == []

        assert client.post(session_url + '/turns',
            json=submission('second', 1, 'Inspect this matrix again. Please use English.')).status_code == 202
        try:
            assert entered.wait(8)
            deadline = monotonic() + 10
            url = session_url + '/turns/second/status'
            while True:
                response = client.get(url)
                if response.status_code == 200:
                    pending = response.json()
                    break
                assert monotonic() < deadline
                sleep(.05)
            assert pending['language'] == 'zh' and pending['run_id'] is None
            assert client.get(session_url + '?limit=1').json()['language'] == 'zh'
        finally:
            resolve.set()
        second = wait_turn(client, 'second')
        assert second['status'] == 'succeeded' and second['language'] == 'en'
        assert client.get(session_url + '?limit=1').json()['language'] == 'en'
        history = client.get(session_url).json()
        assert [turn['language'] for turn in history['turns']] == ['zh', 'en']
        original = client.get(session_url + '/revisions/' + first['revision_id']).json()
        assert original['language'] == 'en' and original['result'] == first['response']
    assert interpretations == [None, 'zh']
    assert backend.science_calls == ['inspect_scATAC'] * 2
