"""Ordinary Web factories use selected transports without external requests."""
import base64
import json
import socket
import sys
from threading import Thread
from types import ModuleType, SimpleNamespace

from fastapi.testclient import TestClient
import pytest
import uvicorn

from agent.application import InteractiveAgentApplication
from agent.orchestration import PlanningModelProfile
from agent.providers import PlanningModelFactoryRegistry
from agent.web.app import create_app
from agent.web.config import build_interactive_application, load_web_configuration
from helpers import ScriptedModel, wait_turn
from test_parameter_editor_browser import eventually, firefox


PROFILES = [
    dict(profile_id='openrouter-primary', provider_id='openrouter',
         model_id='openai/gpt-5.6-sol', display_label='Development model',
         request_timeout_seconds=90),
    dict(profile_id='groq-primary', provider_id='groq',
         model_id='openai/gpt-oss-120b', display_label='Groq model'),
    dict(profile_id='openrouter-future', provider_id='openrouter',
         model_id='compatible/future-model', display_label='Third configured model'),
    dict(profile_id='disabled', provider_id='openrouter', model_id='compatible/disabled',
         enabled=False),
    dict(profile_id='incapable', provider_id='openrouter', model_id='compatible/incapable',
         supports_structured_output=False),
]


QWEN_PROFILE = dict(profile_id='alibaba-qwen3-8-max', provider_id='alibaba',
                    model_id='qwen3.8-max', display_label='Qwen3.8-Max · Alibaba Cloud',
                    request_timeout_seconds=120)

OPENAI_MODELS = (
    ('gpt-6.2-astra', 'GPT-6.2 Astra', 'high'),
    ('gpt-6.2-sol', 'GPT-6.2 Sol', 'medium'),
    ('gpt-6.1-terra', 'GPT-6.1 Terra', 'medium'),
    ('gpt-6-luna', 'GPT-6 Luna', 'medium'),
    ('gpt-5.6-sol', 'GPT-5.6 Sol', None),
)


def configured_application(tmp_path, monkeypatch, *, fail_chat=False, include_alibaba=False, include_openai=False):
    initialized, requests, owner_calls = [], [], []
    decision = json.dumps(dict(turn_schema_version=1,
                              decision=dict(kind='clarify', reason='ambiguous_subject')))

    class Client:
        def __init__(self, **kwargs):
            initialized.append(kwargs)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.chat_completion))
            self.responses = SimpleNamespace(create=self.response, with_raw_response=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(parse=lambda: self.response(**kwargs))))

        def chat_completion(self, **kwargs):
            requests.append(('chat', kwargs))
            if fail_chat:
                raise RuntimeError('provider-secret-sentinel /private/operator/credential')
            return dict(model=kwargs['model'], choices=[dict(finish_reason='stop',
                        message=dict(role='assistant', content=decision, refusal=None, tool_calls=None,
                                     reasoning_content='PRIVATE_REASONING_SENTINEL'))])

        def response(self, **kwargs):
            requests.append(('responses', kwargs))
            return dict(status='completed', output_text=decision, error=None, output=[])

    sdk = ModuleType('openai')
    sdk.OpenAI = Client
    monkeypatch.setitem(sys.modules, 'openai', sdk)
    monkeypatch.setenv('OPENROUTER_API_KEY', 'injected-openrouter-test-key')
    monkeypatch.setenv('OPENAI_API_KEY', 'injected-openai-test-key')
    monkeypatch.setenv('GROQ_API_KEY', 'injected-groq-test-key')
    monkeypatch.setenv('DASHSCOPE_API_KEY', 'injected-alibaba-test-key')
    monkeypatch.setenv('DASHSCOPE_BASE_URL', 'https://workspace.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1')

    # Scientific dispatch is prohibited for these transport/selection tests.
    from dataclasses import replace
    from agent.orchestration import ToolRegistry, build_default_tool_registry

    def forbidden(**arguments):
        owner_calls.append(arguments)
        raise AssertionError('A model-selection test attempted scientific execution.')

    default = build_default_tool_registry()
    registry = ToolRegistry(tuple(replace(default.get(name), function=forbidden)
                                  for name in default.names()))
    path = tmp_path / 'operator.json'
    profiles = PROFILES + ([QWEN_PROFILE] if include_alibaba else [])
    if include_openai:
        profiles += [
            dict(profile_id=model_id.replace('.', '-'), provider_id='openai', model_id=model_id, display_label=label,
                 **({'reasoning_effort': effort} if effort is not None else {}))
            for model_id, label, effort in OPENAI_MODELS
        ]
    path.write_text(json.dumps(dict(workspace_root=str(tmp_path / 'workspace'),
                                   default_profile_id='gpt-6-2-sol' if include_openai else 'groq-primary',
                                   model_profiles=profiles)))
    configuration = load_web_configuration(path)
    application = build_interactive_application(configuration, registry=registry)
    return application, initialized, requests, owner_calls


def test_catalog_and_history_do_not_construct_or_complete_providers(tmp_path, monkeypatch):
    application, initialized, requests, owners = configured_application(tmp_path, monkeypatch)
    with TestClient(create_app(application)) as client:
        choices = client.get('/api/v1/models').json()['choices']
        assert [choice['profile_id'] for choice in choices] == [
            'openrouter-primary', 'groq-primary', 'openrouter-future']
        assert [choice['profile_id'] for choice in choices if choice['is_default']] == ['groq-primary']
        assert choices[0]['provider_id'] == 'openrouter'
        assert choices[0]['model_id'] == 'openai/gpt-5.6-sol'
        assert client.get('/').status_code == 200
        assert client.get('/api/v1/health').json() == {'status': 'ok'}
        assert client.get('/api/v1/resources').json() == {'enabled': False, 'choices': []}
        assert client.post('/api/v1/sessions', json={'session_id': 'selection'}).status_code == 201
        assert client.get('/api/v1/sessions/selection').json()['turns'] == []
        assert initialized == requests == owners == []


def test_qwen_uses_normal_web_selection_interpretation_and_saved_history(tmp_path, monkeypatch, caplog):
    application, initialized, requests, owners = configured_application(
        tmp_path, monkeypatch, include_alibaba=True)
    with TestClient(create_app(application)) as client:
        choices = client.get('/api/v1/models').json()['choices']
        assert [item['profile_id'] for item in choices] == [
            'openrouter-primary', 'groq-primary', 'openrouter-future', 'alibaba-qwen3-8-max']
        assert [item['profile_id'] for item in choices if item['is_default']] == ['groq-primary']
        assert initialized == requests == owners == []
        client.post('/api/v1/sessions', json={'session_id': 'qwen-selection'})
        for index in range(2):
            accepted = client.post('/api/v1/sessions/qwen-selection/turns', json=dict(
                turn_id=f'qwen-{index}', expected_generation=0,
                utterance='Please clarify the intended analysis.', profile_id=QWEN_PROFILE['profile_id']))
            assert accepted.status_code == 202
            view = wait_turn(client, f'qwen-{index}', session='qwen-selection')
            assert view['status'] == 'clarification' and view['profile_id'] == QWEN_PROFILE['profile_id']
        history = client.get('/api/v1/sessions/qwen-selection').json()
        assert history['generation'] == 0 and history['active_revision_id'] is None
        assert len(history['turns']) == len(initialized) == 2
        # Each turn interprets intent and then prepares clarification prose.
        assert len(requests) == 4
        assert all(item['model'] == 'qwen3.8-max' and item['extra_body'] == {'enable_thinking': False}
                   and item['response_format']['json_schema']['strict'] for _, item in requests)
        assert all(item['base_url'].startswith('https://workspace.ap-southeast-1.maas.') for item in initialized)
        assert 'PRIVATE_REASONING_SENTINEL' not in json.dumps(history) + caplog.text
        assert 'injected-alibaba-test-key' not in json.dumps(history) + caplog.text
        before = len(requests)
        assert client.get('/api/v1/sessions/qwen-selection').json() == history
        assert len(requests) == before and owners == []


def test_selected_profiles_use_real_default_transport_factories_without_fallback(tmp_path, monkeypatch):
    application, initialized, requests, owners = configured_application(tmp_path, monkeypatch)
    with TestClient(create_app(application)) as client:
        client.post('/api/v1/sessions', json={'session_id': 'selection'})
        bodies = []
        for turn, profile in enumerate(PROFILES[:3]):
            body = dict(turn_id=f'turn-{turn}', expected_generation=0,
                        utterance='Please clarify the intended analysis.', profile_id=profile['profile_id'])
            bodies.append(body)
            accepted = client.post('/api/v1/sessions/selection/turns', json=body)
            assert accepted.status_code == 202, accepted.text
            view = wait_turn(client, body['turn_id'], session='selection')
            assert view['status'] == 'clarification' and view['profile_id'] == profile['profile_id']
            assert view['revision_id'] is None
        assert [kind for kind, _ in requests] == ['chat', 'chat', 'responses', 'responses', 'chat', 'chat']
        assert [request['model'] for _, request in requests] == [profile['model_id'] for profile in PROFILES[:3] for phase in range(2)]
        assert [request['timeout'] for _, request in requests] == [90, 90, 60, 60, 60, 60]
        assert [item['base_url'] for item in initialized] == [
            'https://openrouter.ai/api/v1', 'https://api.groq.com/openai/v1', 'https://openrouter.ai/api/v1']
        assert all(item['max_retries'] == 0 for item in initialized)
        history = client.get('/api/v1/sessions/selection').json()
        assert history['generation'] == 0 and history['active_revision_id'] is None
        assert [turn['profile_id'] for turn in history['turns']] == [profile['profile_id'] for profile in PROFILES[:3]]
        before = (len(initialized), len(requests))
        assert client.post('/api/v1/sessions/selection/turns', json=bodies[0]).status_code == 202
        assert wait_turn(client, 'turn-0', session='selection')['profile_id'] == 'openrouter-primary'
        assert client.get('/api/v1/sessions/selection').json() == history
        assert before == (len(initialized), len(requests))
        assert owners == []


def test_provider_failure_keeps_selected_model_and_sanitizes_error(tmp_path, monkeypatch):
    application, initialized, requests, owners = configured_application(tmp_path, monkeypatch, fail_chat=True)
    with TestClient(create_app(application)) as client:
        client.post('/api/v1/sessions', json={'session_id': 'selection'})
        response = client.post('/api/v1/sessions/selection/turns', json=dict(
            turn_id='failed', expected_generation=0, utterance='Please clarify.',
            profile_id='openrouter-primary'))
        assert response.status_code == 202
        view = wait_turn(client, 'failed', session='selection', terminal_status='failed')
        # A transport failure remains a failed interpretation, not missing intent.
        assert view['status'] == 'failed' and view['profile_id'] == 'openrouter-primary'
        assert view['error']['code'] == 'PLANNING_PROVIDER_ERROR'
        assert 'provider-secret-sentinel' not in json.dumps(view)
        assert '/private/operator' not in json.dumps(view)
        assert len(initialized) == len(requests) == 1
        assert initialized[0]['base_url'] == 'https://openrouter.ai/api/v1'
        assert owners == []


@pytest.mark.parametrize('profile_id', ['missing', 'disabled', 'incapable'])
def test_unavailable_profiles_fail_before_provider_construction(tmp_path, monkeypatch, profile_id):
    application, initialized, requests, owners = configured_application(tmp_path, monkeypatch)
    with TestClient(create_app(application)) as client:
        client.post('/api/v1/sessions', json={'session_id': 'selection'})
        response = client.post('/api/v1/sessions/selection/turns', json=dict(
            turn_id='invalid', expected_generation=0, utterance='Please clarify.', profile_id=profile_id))
        assert response.status_code == 400
        assert response.json()['error']['code'] == 'INTERACTIVE_MODEL_UNAVAILABLE'
        assert initialized == requests == owners == []
        assert client.get('/api/v1/sessions/selection').json()['turns'] == []


def test_reasoning_configuration_is_validated_captured_and_used_by_each_provider(tmp_path, monkeypatch):
    application, initialized, requests, owners = configured_application(
        tmp_path, monkeypatch, include_openai=True, include_alibaba=True)
    with TestClient(create_app(application)) as client:
        catalog = {c['profile_id']: c for c in client.get('/api/v1/models').json()['choices']}
        for model_id, _, default in OPENAI_MODELS:
            choices = ['low', 'medium', 'high', 'xhigh', 'max']
            if not model_id.startswith('gpt-6.2'):
                choices.insert(0, 'none')
            assert catalog[model_id.replace('.', '-')]['reasoning_efforts'] == choices
            assert catalog[model_id.replace('.', '-')]['default_reasoning_effort'] == (default or 'medium')
            assert catalog[model_id.replace('.', '-')]['is_default'] == (model_id == 'gpt-6.2-sol')
        assert catalog['groq-primary']['reasoning_efforts'] == ['low', 'medium', 'high']
        assert catalog[QWEN_PROFILE['profile_id']]['reasoning_efforts'] == ['none', 'low', 'medium', 'xhigh']
        assert 'reasoning_efforts' not in catalog['openrouter-primary']
        client.post('/api/v1/sessions', json={'session_id': 'selection'}).raise_for_status()
        url = '/api/v1/sessions/selection/turns'
        body = dict(expected_generation=0, utterance='Please clarify the intended analysis.')
        for profile, invalid_effort in [
            ('gpt-6-2-astra', 'none'), ('groq-primary', 'max'),
            (QWEN_PROFILE['profile_id'], 'high'), ('openrouter-primary', 'medium'),
        ]:
            response = client.post(url, json=dict(body, turn_id='invalid', profile_id=profile,
                                                  reasoning_effort=invalid_effort))
            assert response.status_code == 400
        assert not initialized and not requests

        cases = [
            ('gpt-6-2-sol', None, 'medium', {'reasoning': {'effort': 'medium'}}),
            ('gpt-6-2-sol', 'low', 'low', {'reasoning': {'effort': 'low'}}),
            ('gpt-5-6-sol', None, None, {}),
            ('openrouter-primary', None, None, {}),
        ]
        cases.extend(('groq-primary', e, e, {'reasoning': {'effort': e}}) for e in ('low', 'medium', 'high'))
        cases.append((QWEN_PROFILE['profile_id'], None, None, {'extra_body': {'enable_thinking': False}}))
        cases.extend((QWEN_PROFILE['profile_id'], e, e, {'extra_body': {'reasoning_effort': e}})
                     for e in ('none', 'low', 'medium', 'xhigh'))
        for index, (profile, override, captured, expected) in enumerate(cases):
            turn_id = f'reasoning-{index}'
            payload = dict(body, turn_id=turn_id, profile_id=profile)
            if override is not None:
                payload['reasoning_effort'] = override
            before = len(requests)
            assert client.post(url, json=payload).status_code == 202
            turn = wait_turn(client, turn_id, session='selection')
            assert turn['status'] == 'clarification' and turn['profile_id'] == profile
            assert turn.get('reasoning_effort') == captured
            assert len(requests) == before + 2
            for _, request in requests[before:]:
                assert request['model'] == catalog[profile]['model_id']
                for field, value in expected.items():
                    assert request[field] == value
                for field in ('reasoning', 'reasoning_effort', 'thinking_budget'):
                    if field not in expected:
                        assert field not in request
                    assert request.get('extra_body', {}).get(field) == expected.get('extra_body', {}).get(field)
            assert client.post(url, json=payload).status_code == 202
            assert len(requests) == before + 2
        assert client.post(url, json=dict(body, turn_id='reasoning-1', profile_id='gpt-6-2-sol',
                                          reasoning_effort='high')).status_code == 409
        saved = client.get('/api/v1/sessions/selection').json()['turns']
        assert [turn.get('reasoning_effort') for turn in saved] == [row[2] for row in cases]
        assert owners == []


def test_browser_groups_profiles_and_submits_the_exact_selected_identity(tmp_path, firefox):
    # Interleave provider rows and reuse a bare model ID across providers.
    openai = [('openai-' + model.replace('.', '-'), 'openai', model, label)
              for model, label, _ in OPENAI_MODELS]
    groq = ('groq-gpt-oss-120b', 'groq', 'openai/gpt-oss-120b', 'GPT-OSS 120B')
    floor = ('openrouter-gpt-5-6-sol', 'openrouter', 'openai/gpt-5.6-sol:floor', 'GPT-5.6 Sol (Floor)')
    alibaba = ('alibaba-qwen3-8-max', 'alibaba', 'qwen3.8-max', 'Qwen3.8-Max')
    standard = ('openrouter-gpt-5-6-sol-standard', 'openrouter', 'gpt-5.6-sol', 'GPT-5.6 Sol (Standard)')
    available = [
        openai[0], groq, floor, alibaba, standard, *openai[1:],
        ('future', 'future-cloud_lab', 'future-model', 'Future model'),
    ]
    default_id = openai[1][0]
    standard_id = standard[0]
    defaults = {model: effort for model, _, effort in OPENAI_MODELS}
    profiles = tuple(PlanningModelProfile(*row[:3], reasoning_effort=defaults.get(row[2])
        if row[1] == 'openai' else None) for row in available) + (
        PlanningModelProfile('disabled', 'hidden-provider', 'other', enabled=False),
        PlanningModelProfile('incapable', 'openrouter', 'other', supports_structured_output=False),
    )
    service = InteractiveAgentApplication(tmp_path / 'workspace', model_profiles=profiles,
        default_profile_id=default_id, display_labels={row[0]: row[3] for row in available},
        planning_model_factory_registry=PlanningModelFactoryRegistry(
            {profile.provider_id: ScriptedModel for profile in profiles}))
    app = create_app(service)
    submissions = []

    @app.middleware('http')
    async def capture_turn(request, call_next):
        if request.url.path == '/' and request.query_params.get('viewport') == 'mobile-test':
            response = await call_next(request)
            response.headers['Content-Security-Policy'] = response.headers['Content-Security-Policy'].replace(
                "frame-ancestors 'none'", "frame-ancestors 'self'")
            return response
        if request.method == 'POST' and request.url.path.endswith('/turns'):
            body = await request.json()
            response = await call_next(request)
            submissions.append((request.url.path.split('/')[4], body, response.status_code))
            return response
        return await call_next(request)

    def js(script):
        return firefox.request('POST', firefox.path + '/execute/sync', dict(script=script, args=[]))

    def check_composer(hint_visible):
        layout = js("""const footer = document.querySelector('.composer-footer');
            const region = footer.getBoundingClientRect();
            const attach = document.querySelector('#attach-chat-files').getBoundingClientRect();
            const uploads = document.querySelector('#choose-uploads').getBoundingClientRect();
            const send = document.querySelector('#submit-turn').getBoundingClientRect();
            const hint = document.querySelector('#composer-help');
            const files = [...footer.querySelectorAll('.composer-attachments button')];
            const iconCenters = files.map(button => {
                const icon = button.querySelector('svg').getBoundingClientRect();
                return icon.top + icon.height / 2;
            });
            const singleLine = files.every(button => {
                const text = document.createRange();
                text.selectNodeContents(button.querySelector('span'));
                return text.getClientRects().length === 1 && text.getBoundingClientRect().right <= button.getBoundingClientRect().right;
            });
            return {locale: document.documentElement.lang, labels: [...files.map(button => button.textContent.trim()),
                    document.querySelector('#submit-turn').textContent.trim()],
                descriptions: files.map(button => button.title),
                fileGeometry: singleLine && attach.height === uploads.height && attach.height === send.height &&
                    attach.height === (innerWidth <= 620 ? 44 : 36) && attach.top === send.top &&
                    Math.abs(iconCenters[0] - iconCenters[1]) < 1,
                width: region.width, hintVisible: getComputedStyle(hint).clipPath === 'none',
                anchored: Math.abs(send.right - region.right) < 1 && Math.abs(send.bottom - region.bottom) < 1,
                left: Math.abs(attach.left - region.left) < 1,
                attachmentsFit: uploads.left >= attach.right && uploads.right <= send.left,
                oneRow: Math.min(send.bottom, attach.bottom, uploads.bottom) > Math.max(send.top, attach.top, uploads.top),
                noOverflow: footer.scrollWidth <= footer.clientWidth,
                quiet: files.every(button => getComputedStyle(button).backgroundColor === "rgba(0, 0, 0, 0)")};""")
        assert layout['hintVisible'] is hint_visible, layout
        assert all(layout[key] for key in ('anchored', 'left', 'attachmentsFit', 'oneRow', 'noOverflow', 'fileGeometry', 'quiet')), layout
        chinese = layout['locale'] == 'zh-CN'
        assert layout['labels'] == (['上传', '已有文件', '发送'] if chinese else ['Upload', 'Files', 'Send'])
        descriptions = ['上传新文件', '选择已有文件'] if chinese else ['Upload new files', 'Choose uploaded files']
        assert layout['descriptions'] == descriptions
        for selector, name in zip(('#attach-chat-files', '#choose-uploads'), descriptions):
            assert firefox.request('GET', firefox.element(selector) + '/computedlabel') == name
        return layout['width']

    def check_desktop_widths():
        intermediate = check_composer(False)
        firefox.type('#workspace-splitter', '\ue011')
        wide = check_composer(True)
        firefox.type('#workspace-splitter', '\ue010')
        narrow = check_composer(False)
        assert narrow < intermediate < wide
        firefox.type('#workspace-splitter', '\ue012' * 17)

    choice = '#model-choice'
    selected = '#model-options [aria-checked="true"]'
    menu_open = "return !document.querySelector('#model-menu').hidden"
    effort_value = "return document.querySelector('#model-efforts [aria-checked=true]')?.value"
    hidden_effort = "return document.querySelector('#model-reasoning').hidden"
    overrides = {openai[0][0]: 'medium', groq[0]: 'medium', alibaba[0]: 'low'}
    focus = 'return document.activeElement.value || document.activeElement.id'
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level='warning'))
        thread = Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
        thread.start()
        try:
            eventually(lambda: server.started)
            firefox.request('POST', firefox.path + '/url',
                            dict(url=f'http://127.0.0.1:{listener.getsockname()[1]}/'))
            eventually(lambda: firefox.request('GET', firefox.element('#submit-turn') + '/enabled'))
            assert firefox.request('GET', firefox.element(choice) + '/computedlabel') == 'Conversation model GPT-6.2 Sol Medium'
            assert js(effort_value) == 'medium'
            check_desktop_widths()
            toolbar_height = js("return document.querySelector('.page-header').offsetHeight")
            firefox.screenshot(tmp_path / 'desktop-collapsed.png')
            firefox.click(choice)
            assert js("""return [...document.querySelectorAll('#model-options [role="group"]')].map(group =>
                [document.getElementById(group.getAttribute('aria-labelledby')).textContent,
                 [...group.querySelectorAll('[role="menuitemradio"]')].map(option => option.value)])""") == [
                ['OpenAI', [row[0] for row in openai]], ['Groq', [groq[0]]],
                ['OpenRouter', [floor[0], standard_id]], ['Alibaba Cloud', [alibaba[0]]],
                ['Future Cloud Lab', ['future']],
            ]
            assert firefox.request('GET', firefox.element(selected) + '/text') == 'GPT-6.2 Sol — Default'
            assert js(focus) == default_id
            firefox.screenshot(tmp_path / 'desktop-light-openai.png')
            firefox.type(selected, '\ue010')
            assert js(focus) == 'max'
            firefox.type('#model-efforts [value="max"]', '\ue012\ue007')
            assert js(effort_value) == 'xhigh' and js(menu_open)
            firefox.type('#model-efforts [value="xhigh"]', '\ue00c')
            assert not js(menu_open) and js('return document.activeElement.id') == 'model-choice'
            firefox.type(choice, '\ue015')
            firefox.click(f'#model-options [value="{standard_id}"]')
            assert js(menu_open) and js(hidden_effort) and js(focus) == standard_id
            assert firefox.request('GET', firefox.element(choice) + '/computedlabel') == 'Conversation model GPT-5.6 Sol (Standard)'
            firefox.screenshot(tmp_path / 'desktop-openrouter.png')
            firefox.type(selected, '\ue004')
            assert not js(menu_open) and js(focus) == 'recent-toggle'
            firefox.click(choice)
            firefox.click(choice)
            assert not js(menu_open)
            firefox.click(choice)
            firefox.click('#utterance')
            assert not js(menu_open)
            assert js("return document.querySelector('.page-header').offsetHeight") == toolbar_height

            firefox.click('#appearance')
            check_desktop_widths()
            firefox.click('#language-toggle')
            firefox.click('#language-menu [value="zh-CN"]')
            check_desktop_widths()
            firefox.click('#appearance')
            check_desktop_widths()
            firefox.click('#appearance')
            firefox.click(choice)
            assert js("return document.documentElement.dataset.theme") == 'dark'
            assert js("return document.documentElement.lang") == 'zh-CN'
            assert js("return document.querySelector('#model-menu .model-default').textContent") == '默认值'
            firefox.screenshot(tmp_path / 'desktop-dark-openai.png')

            for index, (profile_id, provider_id, model_id, label) in enumerate([*openai, groq, floor, alibaba, standard], start=1):
                if js("return document.querySelector('#model-menu').hidden"):
                    firefox.click(choice)
                firefox.click(f'#model-menu [value="{profile_id}"]')
                assert js("return document.querySelector('#model-value').textContent") == label
                assert js(focus) == profile_id
                if profile_id in (openai[0][0], groq[0], alibaba[0]):
                    expected_options = {
                        openai[0][0]: ['low', 'medium', 'high', 'xhigh', 'max'],
                        groq[0]: ['low', 'medium', 'high'],
                        alibaba[0]: ['none', 'low', 'medium', 'xhigh'],
                    }
                    assert js("return Array.from(document.querySelectorAll('#model-efforts button'), b => b.value)") == expected_options[profile_id]
                    firefox.click(f'#model-efforts [value="{overrides[profile_id]}"]')
                    assert js(menu_open) and js(effort_value) == overrides[profile_id]
                if profile_id in (floor[0], standard_id):
                    assert js(hidden_effort)
                firefox.type('#utterance', f'Clarify model selection {index}.')
                firefox.click('#submit-turn')
                eventually(lambda: len(submissions) == index)
                session_id, body, status = submissions[-1]
                assert status == 202 and body['profile_id'] == profile_id
                expected_override = 'xhigh' if profile_id == default_id else overrides.get(profile_id)
                assert body.get('reasoning_effort') == expected_override
                eventually(lambda: service.turn(session_id, body['turn_id']).response)
                turn = service.turn(session_id, body['turn_id'])
                assert turn.status == 'clarification' and turn.profile_id == profile_id
                configured_effort = defaults.get(model_id) if provider_id == 'openai' else None
                assert turn.reasoning_effort == (expected_override or configured_effort)
                eventually(lambda: firefox.request('GET', firefox.element('#submit-turn') + '/enabled'))

            # Reload an unsupported choice, then return to previously used models.
            firefox.request('POST', firefox.path + '/refresh', {})
            eventually(lambda: firefox.request('GET', firefox.element('#submit-turn') + '/enabled'))
            assert js("return document.querySelector('#model-choice').value") == standard_id
            firefox.click(choice)
            for profile_id, saved in overrides.items():
                firefox.click(f'#model-options [value="{profile_id}"]')
                assert js(menu_open) and js(effort_value) == saved
            assert firefox.request('GET', firefox.element('#model-reasoning') + '/computedlabel') == '推理强度'
            assert js("return document.querySelector('#model-effort-value').textContent") == '低'

            # Firefox desktop windows have a minimum width. A same-origin
            # frame gives the application an exact 390 × 844 CSS viewport.
            js("""const frame = document.createElement('iframe');
                frame.id = 'mobile-viewport';
                frame.style = 'position:fixed;left:0;top:0;z-index:9999;width:390px;height:844px;border:0';
                frame.src = '/?viewport=mobile-test';
                document.body.append(frame);""")
            frame = firefox.request('POST', firefox.path + '/element',
                                    dict(using='css selector', value='#mobile-viewport'))
            firefox.request('POST', firefox.path + '/frame', dict(id=frame))
            eventually(lambda: firefox.request('GET', firefox.element('#submit-turn') + '/enabled'))
            def capture_mobile(filename):
                firefox.request('POST', firefox.path + '/frame', dict(id=None))
                png = firefox.request('GET', firefox.element('#mobile-viewport') + '/screenshot')
                (tmp_path / filename).write_bytes(base64.b64decode(png))
                firefox.request('POST', firefox.path + '/frame', dict(id=frame))

            for locale in ('zh-CN', 'en'):
                firefox.click('#language-toggle')
                firefox.click(f'#language-menu [value="{locale}"]')
                for theme in ('dark', 'light'):
                    if js("return document.documentElement.dataset.theme") != theme:
                        firefox.click('#appearance')
                    for width in (320, 375, 390):
                        firefox.request('POST', firefox.path + '/frame', dict(id=None))
                        js(f"document.querySelector('#mobile-viewport').style.width = '{width}px';")
                        firefox.request('POST', firefox.path + '/frame', dict(id=frame))
                        assert js("return [innerWidth, innerHeight]") == [width, 844]
                        check_composer(False)
                        if width in (320, 390) and (locale, theme) in (('en', 'light'), ('zh-CN', 'dark')):
                            capture_mobile(f'composer-{width}-{locale}-{theme}.png')

            firefox.click('#appearance')
            firefox.click('#language-toggle')
            firefox.click('#language-menu [value="zh-CN"]')
            assert js("""const trigger = document.querySelector('#model-choice');
                return trigger.scrollWidth <= trigger.clientWidth &&
                    document.querySelector('.page-header').offsetHeight === 87;""")
            firefox.click(choice)
            firefox.click(f'#model-options [value="{default_id}"]')
            assert js("""const menu = document.querySelector('#model-menu').getBoundingClientRect();
                const footer = document.querySelector('#model-reasoning').getBoundingClientRect();
                const name = document.querySelector('#model-value');
                return menu.left >= 11 && menu.right <= innerWidth - 11 && footer.bottom <= innerHeight
                    && name.scrollWidth <= name.clientWidth;""")
            capture_mobile('mobile-dark-openai.png')
            firefox.click('#appearance')
            firefox.click('#language-toggle')
            firefox.click('#language-menu [value="en"]')
            assert js("return document.documentElement.dataset.theme") == 'light'
            check_composer(False)
            firefox.click(choice)
            assert firefox.request('GET', firefox.element('#model-reasoning') + '/computedlabel') == 'Reasoning effort'
            capture_mobile('mobile-light-openai.png')
            firefox.request('POST', firefox.path + '/frame', dict(id=None))
            js("document.querySelector('#mobile-viewport').style.height = '490px';")
            firefox.request('POST', firefox.path + '/frame', dict(id=frame))
            assert js("""const list = document.querySelector('#model-options');
                const footer = document.querySelector('#model-reasoning').getBoundingClientRect();
                return list.scrollHeight > list.clientHeight && footer.bottom <= innerHeight;""")
            firefox.click('#new-session')
            eventually(lambda: js("return document.querySelector('#model-choice').value") == default_id)
            assert js(effort_value) == 'medium'
            assert service.reopen_session(session_id).turns[-1].profile_id == standard_id
            assert len(submissions) == 9
        finally:
            server.should_exit = True
            thread.join(timeout=15)
