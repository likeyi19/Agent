"""The researcher transcript presents one submission before any server receipt."""
import json
from threading import Event
from urllib.request import Request, urlopen

import pytest

from agent.application import InteractiveBoundaryError
from agent.application.local_resources import LocalResourceAdmission
from agent.application.uploads import H5ADUploadAdmission
from helpers import harness
from test_annotation_tissue_browser import serve
from test_parameter_editor_browser import eventually, firefox


def browser_script(browser, code, *args):
    return browser.request('POST', browser.path + '/execute/sync', dict(script=code, args=args))


def open_research_session(browser, base):
    browser.request('POST', browser.path + '/url', dict(url=base + '/static/styles.css'))
    browser_script(browser, """
      sessionStorage.setItem('agent.web.presentation.v1', JSON.stringify({sessionId:'session'}));
    """)
    browser.request('POST', browser.path + '/url', dict(url=base + '/'))
    eventually(lambda: browser_script(browser, """
      return document.querySelector('#session-input').value === 'session' && !document.querySelector('#submit-turn').disabled;
    """))


def measure_submission(browser, text):
    browser_script(browser, """
      const [text] = arguments;
      const history = document.querySelector('#conversation-history');
      const sample = window.submissionSample = {historyRenders:0, composerMeasurements:0};
      const render = window.renderHistory;
      const bounds = Element.prototype.getBoundingClientRect;
      window.renderHistory = (...args) => {
        if (sample.start !== undefined) sample.historyRenders++;
        return render(...args);
      };
      Element.prototype.getBoundingClientRect = function () {
        if (sample.start !== undefined && this.classList.contains('composer')) sample.composerMeasurements++;
        return bounds.call(this);
      };
      document.querySelector('#submit-turn').addEventListener('click', () => {
        sample.start = performance.now();
        new MutationObserver((_, observer) => {
          const user = history.querySelector('[data-local-submission] .user');
          if (user?.querySelector('.message-text').textContent !== text) return;
          observer.disconnect();
          window.sentUser = user;
          window.sentFile = user.querySelector('.message-attachments li');
          sample.domMs = performance.now() - sample.start;
          sample.draft = document.querySelector('#utterance').value;
          requestAnimationFrame(() => requestAnimationFrame(() => {
            sample.paintBoundMs = performance.now() - sample.start;
            window.renderHistory = render;
            Element.prototype.getBoundingClientRect = bounds;
          }));
        }).observe(history, {childList:true, subtree:true});
      }, {capture:true, once:true});
    """, text)


def test_firefox_researcher_echo_precedes_receipt_and_capture(tmp_path, monkeypatch, firefox):
    backend = harness(tmp_path, blocked=True)
    app = backend.service
    app.create_session('session')
    older = app.submit_turn('session', 'question', 'Clarify the source. ' + 'Earlier conversation context. ' * 100,
                            expected_generation=0)
    assert older.status == 'clarification'
    root = app._application.workspace_root / 'uploads'
    root.mkdir()
    app.resources = LocalResourceAdmission(app._application._workspace, approved_source_roots=(root,),
                                           registry=app._application.registry)
    uploads = H5ADUploadAdmission(app.resources, root)
    entered_post, release_post, entered_worker, release_worker = Event(), Event(), Event(), Event()
    validate, submit = app.validate_submission, app.submit_turn
    requests = []

    def delayed_validation(session_id, turn_id, *args, **kwargs):
        requests.append((turn_id, kwargs['attachment_ids']))
        entered_post.set()
        assert release_post.wait(20)
        return validate(session_id, turn_id, *args, **kwargs)

    def delayed_capture(*args, **kwargs):
        entered_worker.set()
        assert release_worker.wait(20)
        return submit(*args, **kwargs)

    monkeypatch.setattr(app, 'validate_submission', delayed_validation)
    monkeypatch.setattr(app, 'submit_turn', delayed_capture)
    text = 'Inspect the attached matrix.'
    with serve(app, uploads=uploads) as port:
        base = f'http://127.0.0.1:{port}'
        open_research_session(firefox, base)
        upload = Request(base + '/api/v1/sessions/session/uploads/matrix?input_type=h5ad&filename=matrix.h5ad',
                         data=backend.source.read_bytes(), method='PUT', headers={'Content-Type': 'application/octet-stream'})
        with urlopen(upload, timeout=10) as response:
            resource_id = json.load(response)['resource_id']
        firefox.click('#choose-uploads')
        firefox.click('#uploaded-choices input')
        firefox.click('#add-uploaded')
        firefox.type('#utterance', text)
        assert browser_script(firefox, """
          window.previousTurn = document.querySelector('[data-turn-id=question]');
          const history = document.querySelector('#conversation-history');
          history.scrollTop = 0;
          return history.scrollHeight - history.clientHeight > 80;
        """)
        measure_submission(firefox, text)
        firefox.click('#submit-turn')
        try:
            assert entered_post.wait(5)
            sample = eventually(lambda: browser_script(firefox, """
              return submissionSample.paintBoundMs === undefined ? null : submissionSample;
            """), timeout=5)
            assert sample['draft'] == ''
            assert sample['domMs'] < 150
            assert sample['paintBoundMs'] < 300
            assert sample['historyRenders'] == sample['composerMeasurements'] == 0
            (tmp_path / 'submission-latency.json').write_text(json.dumps(sample))
            assert browser_script(firefox, """
              const history = document.querySelector('#conversation-history');
              return sentFile.firstChild.textContent === 'matrix.h5ad'
                && document.querySelector('#chat-attachments').childElementCount === 0
                && previousTurn === document.querySelector('[data-turn-id=question]')
                && history.scrollHeight - history.scrollTop - history.clientHeight <= 1
                && document.querySelector('#submit-turn').disabled;
            """)
            assert len(app.reopen_session('session').turns) == 1
            assert not backend.science_calls
            firefox.screenshot(tmp_path / 'before-receipt.png')
            firefox.type('#utterance', 'Next draft')
            firefox.type('#utterance', '\ue007')
            release_post.set()
            assert entered_worker.wait(5)
            assert len(app.reopen_session('session').turns) == 1
            release_worker.set()
            assert backend.started.wait(10)
            turn_id, attached = requests[0]
            assert attached == [resource_id]
            assert len(requests) == 1
            article = f'article[data-turn-id="{turn_id}"]'
            eventually(lambda: browser_script(firefox, """
              const row = document.querySelector(arguments[0]);
              return row && !row.hasAttribute('data-local-submission') && row.contains(document.querySelector('#cancel-turn'));
            """, article))
            assert browser_script(firefox, """
              const row = document.querySelector(arguments[0]);
              const history = document.querySelector('#conversation-history');
              return row.querySelector('.user') === sentUser && row.contains(sentFile)
                && history.scrollHeight - history.scrollTop - history.clientHeight <= 1
                && document.querySelector('#utterance').value === 'Next draft';
            """, article)
            assert app.status('session', turn_id).submitted_attachment_ids == (resource_id,)
            firefox.screenshot(tmp_path / 'accepted-capture.png')
            browser_script(firefox, """
              document.querySelector('#conversation-history').scrollTop = 30;
              window.readingSince = performance.now();
            """)
            eventually(lambda: browser_script(firefox, """
              return performance.getEntriesByType('resource').some(entry =>
                entry.name.endsWith('/status') && entry.startTime >= readingSince);
            """), timeout=8)
            assert browser_script(firefox, "return document.querySelector('#conversation-history').scrollTop === 30;")
        finally:
            release_post.set()
            release_worker.set()
            backend.release.set()
        eventually(lambda: browser_script(firefox, "return !document.querySelector('#submit-turn').disabled"))
        assert app.status('session', turn_id).status == 'succeeded'
        assert backend.science_calls == ['inspect_scATAC']
        assert browser_script(firefox, """
          return document.querySelectorAll(arguments[0]).length === 1
             && document.querySelector(arguments[0] + ' .user') === sentUser
             && document.querySelector('#conversation-history').scrollTop === 30;
        """, article)


@pytest.mark.parametrize('failure,new_draft', [('reject', False), ('reject', True), ('retry', True)])
def test_firefox_unconfirmed_submission_has_recovery(tmp_path, monkeypatch, firefox, failure, new_draft):
    app = harness(tmp_path).service
    app.create_session('session')
    validate = app.validate_submission
    validations = []
    entered, release = Event(), Event()

    def reject_first(*args, **kwargs):
        validations.append((args, kwargs))
        if len(validations) == 1:
            entered.set()
            assert release.wait(15)
            raise InteractiveBoundaryError('INTERACTIVE_TURN_CONFLICT' if failure == 'reject' else 'INTERACTIVE_APPLICATION_FAILED')
        return validate(*args, **kwargs)

    monkeypatch.setattr(app, 'validate_submission', reject_first)
    text = 'Clarify the pending request.'
    with serve(app) as port:
        open_research_session(firefox, f'http://127.0.0.1:{port}')
        firefox.type('#utterance', text)
        firefox.click('#submit-turn')
        try:
            assert entered.wait(5)
            assert browser_script(firefox, """
              return document.querySelector('[data-local-submission] .message-text').textContent;
            """) == text
            if new_draft:
                firefox.type('#utterance', 'Unsupplied next draft')
        finally:
            release.set()
        eventually(lambda: browser_script(firefox, "return !document.querySelector('#submit-turn').disabled"))
        assert not app.reopen_session('session').turns
        expected = 'Unsupplied next draft' if new_draft else text
        assert browser_script(firefox, "return document.querySelector('#utterance').value") == expected
        if failure == 'retry':
            firefox.request('POST', firefox.path + '/refresh', {})
            eventually(lambda: browser_script(firefox, "return !document.querySelector('#retry-turn').hidden"))
            assert browser_script(firefox, "return document.querySelector('[data-local-submission] .message-text').textContent") == text
            assert len(validations) == 1
            firefox.click('#retry-turn')
            eventually(lambda: app.reopen_session('session').turns)
            eventually(lambda: browser_script(firefox, "return !document.querySelector('#submit-turn').disabled"))
            assert validations[0] == validations[1]
            assert browser_script(firefox, "return document.querySelector('#utterance').value") == expected
            assert browser_script(firefox, "return document.querySelectorAll('article.turn .user').length") == 1
        elif new_draft:
            assert browser_script(firefox, "return document.querySelector('[data-local-submission] .message-text').textContent") == text
            assert browser_script(firefox, "return document.querySelector('[data-local-submission] .turn-status-note').textContent") == 'Request rejected'
        else:
            assert not browser_script(firefox, "return !!document.querySelector('[data-local-submission]')")
