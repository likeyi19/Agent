"""The Recent popover opens existing sessions and clears only browser history."""
from helpers import harness
from test_annotation_tissue_browser import serve
from test_parameter_editor_browser import eventually, firefox


def test_recent_buttons_open_exact_sessions_and_keep_local_history(tmp_path, firefox):
    backend = harness(tmp_path)
    service = backend.service
    ids = ('current-history', 'previous-history')
    for session_id in ids:
        service.create_session(session_id)
        service.submit_turn(session_id, 'question', 'Clarify the analysis in ' + session_id, expected_generation=0)
    titles = [service.reopen_session(session_id).conversation_title for session_id in ids]
    rows = [dict(id=session_id, label=title) for session_id, title in zip(ids, titles)]
    before = [service.reopen_session(session_id) for session_id in ids]
    provider_calls = [tuple(model.calls) for model in backend.models]

    def script(code, *args):
        return firefox.request('POST', firefox.path + '/execute/sync', dict(script=code, args=args))

    with serve(service) as port:
        base = f'http://127.0.0.1:{port}'
        firefox.request('POST', firefox.path + '/url', dict(url=base + '/static/styles.css'))
        script("""
          sessionStorage.setItem('agent.web.presentation.v1', JSON.stringify({sessionId:arguments[0]}));
          localStorage.setItem('agent.web.recent-sessions.v1', JSON.stringify(arguments[1]));
        """, ids[0], rows)
        firefox.request('POST', firefox.path + '/url', dict(url=base + '/'))
        eventually(lambda: script("return document.querySelector('#recent-sessions [aria-checked=true]')?.value") == ids[0])
        firefox.type('#recent-toggle', '\ue015')
        eventually(lambda: script("return document.activeElement.value") == ids[0])
        assert script("return document.querySelector('#recent-by-id').open") is False
        assert script("return [...document.querySelectorAll('#recent-sessions .recent-title')].map(n=>n.textContent)") == titles
        firefox.type('#recent-sessions [aria-checked=true]', '\ue015')
        eventually(lambda: script("return document.activeElement.value") == ids[1])
        firefox.type(f'#recent-sessions [value="{ids[1]}"]', '\ue007')
        eventually(lambda: script("return document.getElementById('session-input').value") == ids[1])
        assert script("return document.getElementById('recent-menu').open") is False
        firefox.click('#recent-toggle')
        assert script("return document.querySelector('#recent-sessions [aria-checked=true]').value") == ids[1]
        firefox.click('#recent-by-id summary')
        assert script("return document.querySelector('#session-input').getBoundingClientRect().height") > 0
        firefox.click('#clear-recent-sessions')
        assert script("return JSON.parse(localStorage.getItem('agent.web.recent-sessions.v1'))") == []
        assert script("return document.getElementById('session-input').value") == ids[1]
    assert [service.reopen_session(session_id) for session_id in ids] == before
    assert [tuple(model.calls) for model in backend.models] == provider_calls
