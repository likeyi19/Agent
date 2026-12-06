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


# Exact replay fixtures. The selected model owns language recognition in production.
# These examples exercise its two independent structured contracts through the Web API.
REPLIES = {
    '请解释 TP53 的作用。': ('zh-CN', 'zh-CN', '请提供 TP53 的研究背景。'),
    'Explain the role of TP53.': ('en', 'en', 'Please provide the context for TP53.'),
    'TP53 の役割を説明してください。': ('ja-JP', 'ja-JP', 'TP53 の研究背景を教えてください。'),
    'Pouvez-vous expliquer le rôle de TP53 ?': ('fr-FR', 'fr-FR', 'Veuillez préciser le contexte de TP53.'),
    '请将这篇论文的摘要翻译成英文，并解释一下主要发现。': (
        'zh-CN', 'zh-CN', '摘要译文：We examined TP53.\n\n主要发现需要结合原文解释。'),
    'Please summarize this Chinese paper in Chinese.': ('en', 'zh-CN', '论文讨论了 TP53。'),
    '请解释这段引文：“The manuscript discusses the study design and highlights the importance of matching the controls to the question.”': (
        'zh-CN', 'zh-CN', '这段引文讨论了对照设计。'),
    '这份 scATAC-seq 的 TP53 signal 怎么解释？': ('zh-CN', 'zh-CN', '解释 TP53 signal 需要背景。'),
}


def replay_language(request, schema):
    from agent.application.responses import CONVERSATION_LANGUAGE, INTERACTION_LANGUAGE
    if 'turn_schema_version' in request:
        assert INTERACTION_LANGUAGE in request['instructions']
        assert schema['properties']['language']['type'] == 'string'
        row = REPLIES.get(request['utterance'])
        tag = row[0] if row else {
            'not a tag': ['invalid'], '??': 'other', 'missing': None,
        }.get(request['utterance'], 'und')
        decision = dict(kind='answer_guidance', candidate=None, targets=[], capability_details=[])
        return dict(turn_schema_version=1, decision=decision, **({'language': tag} if tag is not None else {}))
    assert 'guidance_schema_version' in request and CONVERSATION_LANGUAGE in request['instructions']
    tag = request['conversation_language']
    default_text = '请补充 TP53 的背景。' if tag == 'zh-CN' else 'Please provide the context for TP53.'
    _, response_tag, text = REPLIES.get(request['question'], (None, tag, default_text))
    advice = dict(language=response_tag, support='insufficient_evidence',
                  paragraphs=[dict(text=text, kind='limitation', citations=[], comparisons=[])])
    return dict(advice=advice, candidates=[])


def test_authored_instructions_and_actual_response_language_across_restarts(tmp_path, monkeypatch):
    from agent.locales import resolve_locale
    from agent.orchestration.planning_model import PlanningModelError
    calls = []

    def complete(self, *, prompt, response_schema):
        request = json.loads(prompt)
        calls.append(request)
        if request.get('utterance') == 'failed before interpretation':
            raise PlanningModelError('Fixture interruption', code='PROVIDER_RATE_LIMITED')
        return json.dumps(replay_language(request, response_schema))

    monkeypatch.setattr(ScriptedModel, 'complete', complete)
    backend = harness(tmp_path)
    service = backend.service
    for index, (question, (language, reply_language, text)) in enumerate(REPLIES.items()):
        session = 'fresh-' + str(index)
        assert service.create_session(session).language is None
        view = service.submit_turn(session, 'q', question, expected_generation=0)
        assert (view.language_source, view.language) == ('authored', language), view.to_dict()
        assert (view.response.language, view.response.text) == (reply_language, text)
        assert resolve_locale(language) == {'zh-CN': 'zh-CN', 'en': 'en', 'ja-JP': 'ja', 'fr-FR': 'fr'}[language]
        assert calls[-2]['conversation_language'] is None and calls[-1]['conversation_language'] == language
        assert len(calls) == (index + 1) * 2
        assert service.reopen_session(session).language == language
    session = 'fresh-0'
    for i, question in enumerate(('42', 'TP53 = counts[0]', 'OK', 'not a tag', 'missing', '??', 'failed before interpretation')):
        count = len(calls)
        view = service.submit_turn(session, str(i), question, expected_generation=0)
        assert (view.language_source, view.language) == ('inherited', 'zh-CN')
        assert len(calls) - count == (1 if question.startswith('failed') else 2)
        if question.startswith('failed'):
            assert view.error or view.response.error
        else:
            assert view.response.text == '请补充 TP53 的背景。'
        assert service.submit_turn(session, str(i), question, expected_generation=0) == view
        assert len(calls) - count == (1 if question.startswith('failed') else 2)
    switched = service.submit_turn(session, 'switch', 'Explain the role of TP53.', expected_generation=0)
    assert switched.language == 'en' and switched.response.language == 'en'
    restarted = harness(tmp_path).service
    assert restarted.reopen_session(session, before_turn_id='switch', limit=1).language == 'en'
    assert restarted.reopen_session('fresh-4').language == 'zh-CN'
    assert restarted.reopen_session('fresh-1').language == 'en'
    assert restarted.create_session('empty').language is None
    fallback = restarted.submit_turn('empty', 'first', 'missing', expected_generation=0)
    assert (fallback.language_source, fallback.language) == ('inherited', 'en')
    assert not backend.science_calls and not service._application.sessions.load(session).turns


def test_legacy_response_language_stays_with_its_historical_turn(tmp_path):
    from dataclasses import replace
    from agent.application.session_state import Interaction, canonical
    from agent.application.interactive_schemas import PresentedResponse
    service = harness(tmp_path).service
    service.create_session('saved')
    store = service._application.sessions._store
    row = Interaction('original', 'Please write in Chinese.', None, 0, {'relations': {}, 'bases': {}},
        status='clarification', admitted={'kind': 'clarify', 'reason': 'ambiguous_subject'},
        presentation=PresentedResponse('clarify', 'clarification', '原始记录', language='zh').to_dict())
    store._update('saved', lambda s: replace(s, interactions=(row,)))
    path = store._path('saved', '.json')
    before = path.read_bytes()
    service = harness(tmp_path).service
    view = service.reopen_session('saved')
    assert view.language is None and view.turns[0].language == 'zh' and view.turns[0].language_source is None
    assert path.read_bytes() == before
    later = replace(row, turn_id='later', language='ja-JP', language_source='authored')
    store._update('saved', lambda s: replace(s, interactions=(row, later)))
    page = service.reopen_session('saved', limit=1, before_turn_id='later')
    assert page.language == 'ja-JP' and page.turns[0].response.text == '原始记录'
    assert canonical(json.loads(path.read_bytes())['record']['interactions'][0]) == canonical(
        json.loads(before)['record']['interactions'][0])


def test_polling_observes_language_before_reply_publication(tmp_path, monkeypatch):
    interpreting, accept = Event(), Event()
    generating, publish = Event(), Event()
    calls = []

    def complete(self, *, prompt, response_schema):
        request = json.loads(prompt)
        calls.append(request['conversation_language'])
        if 'turn_schema_version' in request:
            interpreting.set()
            assert accept.wait(10)
        else:
            generating.set()
            assert publish.wait(10)
        return json.dumps(replay_language(request, response_schema))

    monkeypatch.setattr(ScriptedModel, 'complete', complete)
    backend = harness(tmp_path)
    with TestClient(create_app(backend.service)) as client:
        url = '/api/v1/sessions/session'
        client.post('/api/v1/sessions', json={'session_id': 'session'}).raise_for_status()
        body = dict(turn_id='q', utterance='请解释 TP53 的作用。', expected_generation=0)
        assert client.post(url + '/turns', json=body).status_code == 202
        try:
            for event, source, language in ((interpreting, 'inherited', 'en'), (generating, 'authored', 'zh-CN')):
                assert event.wait(8)
                status = client.get(url + '/turns/q/status').json()
                assert (status['language_source'], status['language']) == (source, language)
                assert client.get(url + '?limit=1').json()['language'] == language
                assert not status.get('response') and not status.get('run_id')
                accept.set()
        finally:
            accept.set()
            publish.set()
        assert wait_turn(client, 'q')['response']['language'] == 'zh-CN'
    assert calls == [None, 'zh-CN'] and not backend.science_calls


def test_guidance_button_inherits_before_planning(tmp_path, monkeypatch):
    from agent.application import turns
    from agent.application.turns import TurnOutcome
    calls, selections = [], []

    def complete(self, *, prompt, response_schema):
        request = json.loads(prompt)
        calls.append(request)
        raw = replay_language(request, response_schema)
        if 'guidance_schema_version' in request:
            raw['candidates'] = [dict(capability='inspect_scATAC', explanation=raw['advice'])]
        return json.dumps(raw)

    def withhold(sessions, interaction, admitted):
        selections.append(admitted['selected_candidate'])
        return admitted, None, TurnOutcome('execute', 'failed')

    monkeypatch.setattr(ScriptedModel, 'complete', complete)
    monkeypatch.setattr(turns, '_prepare_research', withhold)
    backend = harness(tmp_path)
    service = backend.service
    service.create_session('session')
    with TestClient(create_app(service)) as client:
        url = '/api/v1/sessions/session/turns'
        assert client.post(url, json=dict(turn_id='guide', utterance='请解释 TP53 的作用。', expected_generation=0)).status_code == 202
        guide = wait_turn(client, 'guide')
        candidate, = guide['response']['guidance']['candidates']
        choice = dict(origin_turn_id=candidate['origin_turn_id'], candidate_id=candidate['candidate_id'])
        body = dict(turn_id='choose', expected_generation=0, utterance='Select this option',
                    predecessor_turn_id='guide', candidate_selection=choice)
        assert client.post(url, json=body).status_code == 202
        view = wait_turn(client, 'choose')
    assert (view['language'], view['language_source']) == ('zh-CN', 'inherited')
    assert len(calls) == 2 and len(selections) == 1 and candidate['option'] == 1
    assert all(selections[0][k] == v for k, v in choice.items())
    state = service._application.sessions.load('session')
    assert dict(state.interactions[-1].submission['candidate_selection']) == choice
    assert not state.turns and not backend.science_calls


def test_reopening_historical_preparation_preserves_display_offers_and_file_bytes(tmp_path):
    from dataclasses import replace
    from agent.application import preparation_state as prep
    from agent.application.interactive_schemas import PresentedResponse
    from agent.application.session_state import Interaction
    from agent.orchestration.semantic_compiler import ScientificRequirement

    service = harness(tmp_path).service
    store = service._application.sessions._store
    for session, text, choices in [('single', '原文 A&B', ['operand']),
                                   ('compound', 'Historical scientific explanation.', ['a', 'b']),
                                   ('empty', '', [])]:
        service.create_session(session)
        row = Interaction('origin', 'original', None, 0, dict(relations={}, bases={}))
        record = prep.start(session, row, row.utterance)
        req = ScientificRequirement('', '@task', 'annotate_scATAC_cell_types', None, 'tissue', 'tissue', 'resource').to_dict()
        req.update(offers=[dict(handle='tissue:ALL', label='Original archived ALL caption', value='ALL')],
                   messages=['Original scoped instruction.'])
        result = prep.question(record, row, [req])
        response = PresentedResponse('clarify', 'clarification', text, language='zh' if session == 'single' else 'en',
                                     clarification=dict(reason='missing_resources', choices=choices, value_required=True))
        saved = replace(row, status='clarification', preparation=record, admitted={'preparation_result': result},
                        presentation=response.to_dict())
        store._update(session, lambda state: replace(state, interactions=(saved,)))
        path = store._path(session, '.json')
        before = path.read_bytes()
        reopened = harness(tmp_path).service.reopen_session(session)
        turn, = reopened.turns
        assert reopened.language is None and turn.response == response
        assert turn.preparation_question['text'] == (text if session == 'single' else prep.question_text(req, 'en'))
        assert turn.clarification_choices == prep.choices(saved)
        assert turn.clarification_choices[0]['label'] == 'Original archived ALL caption'
        assert path.read_bytes() == before
