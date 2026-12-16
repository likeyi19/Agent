"""Firefox renders one public failure explanation and retains the exact diagnostics."""
from agent.application.interactive_schemas import ClientError, PresentedResponse, SessionView, StepView, TurnView
from agent.locales import message
from helpers import harness
from test_annotation_tissue_browser import serve
from test_parameter_editor_browser import eventually, firefox


def test_firefox_unsuccessful_turns_keep_diagnostics_in_execution_details(tmp_path, monkeypatch, firefox):
    app = harness(tmp_path).service
    invalid = ClientError('INVALID_ARGUMENT', 'Scientific tool arguments are invalid.')
    cancelled = ClientError('RUN_CANCELLED', 'Run cancellation was observed at a cooperative checkpoint.')
    interrupted = ClientError('INTERACTIVE_PROCESSING_INTERRUPTED', 'Processing stopped before the response was saved. Existing scientific results are preserved. Reopening or retrying does not repeat execution.')
    additional = ClientError('POST_RUN_CHECK_FAILED', 'A separate verification record is unavailable.')
    explanation = '请为这次比较选择两个不同的字段。'
    dependency = ClientError('NATIVE_SCIENTIFIC_RUNTIME_UNAVAILABLE',
        message('en', 'error.nativeScientificRuntimeNamed', runtime='episcanpy 0.4.0'))
    session_id = 'failure-presentation'
    app.create_session(session_id)

    def turn(identity, status, error, text=None, **kwargs):
        return TurnView(session_id, identity, '请检查分析。', 0, status=status, error=error,
            response=None if text is None else PresentedResponse('execute', status, text, error=error, language='zh-CN'),
            language='zh-CN', **kwargs)

    saved = (
        turn('failed', 'failed', invalid, invalid.message, run_id='run',
             steps=(StepView('neighbors', 'run_scanpy', 'SUCCEEDED', 1, function_name='pp.neighbors'),
                    StepView('cluster', 'run_scanpy', 'FAILED', 1, function_name='tl.leiden',
                             error_message=invalid.message, error_code=invalid.code)),
             execution_errors=(additional,)),
        turn('explained', 'failed', invalid, explanation),
        turn('cancelled', 'cancelled', cancelled, f'{cancelled.code}: {cancelled.message}',
             steps=(StepView('cancelled-step', 'run_scanpy', 'SKIPPED', 0, function_name='tl.leiden',
                             error_message=cancelled.message, error_code=cancelled.code),)),
        turn('interrupted', 'interrupted', interrupted,
             steps=(StepView('interrupted-step', 'run_scanpy', 'RUNNING', 1, function_name='tl.umap'),)),
        turn('unavailable', 'unavailable', ClientError('RESPONSE_UNAVAILABLE', 'Response unavailable: RESPONSE_UNAVAILABLE'),
             'RESPONSE_UNAVAILABLE; INTERACTIVE_PRESENTATION_UNAVAILABLE'),
        turn('runtime', 'failed', dependency),
    )
    original = app.reopen_session
    monkeypatch.setattr(app, 'reopen_session', lambda session, **kwargs:
        SessionView(session, 0, None, turns=saved, language='zh-CN') if session == session_id else original(session, **kwargs))

    def script(code, *args):
        return firefox.request('POST', firefox.path + '/execute/sync', dict(script=code, args=args))

    def article(identity):
        return f'article[data-turn-id="{identity}"]'

    def visible(selector):
        return firefox.request('GET', firefox.element(selector) + '/text')

    with serve(app) as port:
        firefox.request('POST', firefox.path + '/url', dict(url=f'http://127.0.0.1:{port}/'))
        eventually(lambda: firefox.request('GET', firefox.element('#submit-turn') + '/enabled'))
        firefox.click('.conversation-navigation summary')
        script("document.getElementById('session-input').value = arguments[0]; document.getElementById('reopen-form').requestSubmit();", session_id)
        eventually(lambda: '科研工具的参数无效。' in visible(article('failed')))
        script("document.querySelector('.conversation-navigation').open = false;")
        assert visible(article('failed')).count('科研工具的参数无效。') == 1
        assert invalid.code not in visible(article('failed')) and additional.message not in visible(article('failed'))
        assert visible(article('explained') + ' .assistant .message-text') == explanation
        assert visible(article('cancelled')).count('运行已在检查点取消。') == 1
        assert cancelled.code not in visible(article('cancelled'))
        assert interrupted.code not in visible(article('interrupted'))
        assert visible(article('unavailable')).count('结果暂不可用') == 1
        assert 'RESPONSE_UNAVAILABLE' not in visible(article('unavailable'))
        assert '隔离科学运行环境 episcanpy 0.4.0' in visible(article('runtime'))
        assert 'systemd' not in visible(article('runtime'))
        firefox.screenshot(tmp_path / 'failures-automatic-zh.png')

        firefox.click('#language-toggle')
        firefox.click('#language-menu [value="en"]')
        assert visible(article('failed')).count(invalid.message) == 1
        assert visible(article('explained') + ' .assistant .message-text') == explanation
        assert visible(article('cancelled')).count(cancelled.message) == 1
        assert visible(article('interrupted')).count(interrupted.message) == 1
        assert dependency.message in visible(article('runtime'))
        assert not visible('#client-error')

        for identity, operations in (('failed', ['pp.neighbors', 'tl.leiden']),
                                     ('cancelled', ['tl.leiden']), ('interrupted', ['tl.umap'])):
            disclosure = article(identity) + ' .execution-steps details'
            firefox.click(disclosure + ' summary')
            assert script("return [...document.querySelectorAll(arguments[0]+' li')].map(el=>el.textContent)", disclosure) == operations
            assert invalid.code not in visible(disclosure) and cancelled.code not in visible(disclosure)

        firefox.click('#open-history')
        records = '#turn-records details[data-turn-id="failed"]'
        firefox.click(records + ' summary')
        details = visible(records)
        assert details.count(f'{invalid.code}: {invalid.message}') == 1
        assert f'{additional.code}: {additional.message}' in details
        assert 'pp.neighbors · Succeeded' in details and 'tl.leiden · Failed' in details
        unavailable = '#turn-records details[data-turn-id="unavailable"]'
        firefox.click(unavailable + ' summary')
        assert 'INTERACTIVE_PRESENTATION_UNAVAILABLE' in visible(unavailable)
        firefox.screenshot(tmp_path / 'failures-technical-details.png')


def test_firefox_retry_stays_beside_the_error_and_retries_once(tmp_path, monkeypatch, firefox):
    from test_saved_attempts import fail_stage, submit
    from test_submission_browser import browser_script, open_research_session

    h = harness(tmp_path)
    fail_stage(monkeypatch, 'turn_schema_version', ['PROVIDER_TIMEOUT', 'PROVIDER_CONNECTION_FAILED'])
    assert submit(h).retry_attempt == 0
    with serve(h.service) as port:
        open_research_session(firefox, f'http://127.0.0.1:{port}')
        firefox.click('#language-toggle')
        firefox.click('#language-menu [value="zh-CN"]')
        button = '[data-action-key="retry"]'
        for width in (1440, 500):
            firefox.request('POST', firefox.path + '/window/rect', dict(width=width, height=900))
            assert browser_script(firefox, """
                const retry = document.querySelector(arguments[0]), turn = retry.closest('.turn');
                const text = turn.querySelector('.turn-error p').getBoundingClientRect();
                const note = turn.querySelector('.turn-status-note').getBoundingClientRect();
                const box = retry.getBoundingClientRect();
                return note.top >= Math.max(text.bottom, box.bottom) && turn.scrollWidth <= turn.clientWidth
                  && box.left > text.right && box.left - text.right <= 12
                  && Math.abs(text.top + text.height/2 - box.top - box.height/2) < 1;
            """, button)
            firefox.screenshot(tmp_path / f'retry-{width}.png')
        # Firefox enforces a minimum window width. Exercise a narrower chat column too.
        assert browser_script(firefox, """
            const retry = document.querySelector(arguments[0]), turn = retry.closest('.turn');
            turn.style.maxWidth = '220px';
            const box = retry.getBoundingClientRect();
            return box.top >= turn.querySelector('.turn-error').getBoundingClientRect().bottom
              && turn.querySelector('.turn-status-note').getBoundingClientRect().top >= box.bottom
              && turn.scrollWidth <= turn.clientWidth;
        """, button)
        firefox.screenshot(tmp_path / 'retry-wrapped.png')
        firefox.click(button)
        eventually(lambda: h.service.turn('session', 'inspect').retry_attempt == 1)
        eventually(lambda: browser_script(firefox, "return document.querySelectorAll('[data-action-key=retry]').length === 1"))
        assert not h.science_calls
