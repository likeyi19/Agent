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
from test_preparation_owner_contracts import representation_confirmation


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


@pytest.mark.parametrize('correct,language', [(False, 'zh'), (True, 'en')])
def test_firefox_training_confirmations_keep_their_question_and_answer(tmp_path, monkeypatch, firefox, correct, language):
    app, executor, _, _, initial = representation_confirmation(tmp_path, monkeypatch, language)
    assert initial.preparation_question['mode'] == 'confirm'
    attempted, release = Event(), Event()
    submit = app.submit_turn

    def wait_for_submission(*args, **kwargs):
        attempted.set()
        assert release.wait(15)
        return submit(*args, **kwargs)

    monkeypatch.setattr(app, 'submit_turn', wait_for_submission)
    with serve(app) as port:
        base = f'http://127.0.0.1:{port}'
        if correct:
            firefox.request('POST', firefox.path + '/window/rect', dict(width=500, height=900))
        open_research_session(firefox, base)
        if correct:
            firefox.click('#appearance')
        original = '[data-turn-id="original"]'
        script = lambda code, *args: browser_script(firefox, code, *args)
        assert script("""const turn = document.querySelector(arguments[0]);
          window.prompt = turn.querySelector('.assistant .message-text');
          window.promptText = prompt.textContent;
          return Boolean(promptText) && !turn.querySelector('.question-heading');""", original)
        original_text = script("return promptText")
        firefox.screenshot(tmp_path / 'species-question.png')

        if correct:
            firefox.click(original + ' [data-action-key="correct-clarification"]')
            assert script("return document.activeElement.id") == 'utterance'
            first_answer = 'Actually, these cells are 小鼠.'
            firefox.type('#utterance', first_answer)
            firefox.click('#submit-turn')
        else:
            first_answer = '人类'
            firefox.click(original + ' .clarification-confirm:not(.secondary)')
        try:
            assert attempted.wait(10)
            assert script("""const pending = document.querySelector('[data-local-submission]');
              window.echo = pending.querySelector('.user .message-text');
              window.sentId = pending.dataset.turnId;
              return prompt.textContent === promptText && prompt.getClientRects().length > 0
                && echo.textContent === arguments[1] && echo.getClientRects().length > 0
                && document.querySelector(arguments[0] + ' .clarification-choices').hidden;""", original, first_answer)
            assert not executor.plans
            firefox.screenshot(tmp_path / 'species-submitted.png')
        finally:
            release.set()
        active_choice = '.turn .clarification-confirm:not(.secondary)'
        def next_choice(value):
            return script("""const button = document.querySelector(arguments[0]);
              return button && !button.disabled && button.getAttribute('aria-label').includes(arguments[1]);""",
                          active_choice, value)
        assembly = 'mm10' if correct else 'hg38'
        eventually(lambda: next_choice('epizoo' if correct else assembly))
        assert script("""const turn = document.querySelector(arguments[0]);
          return turn.querySelector('.assistant .message-text') === prompt && prompt.textContent === promptText
            && !turn.querySelector('.clarification-choices, .question-heading')
            && document.querySelector(`[data-turn-id="${sentId}"] .user .message-text`) === echo
            && echo.textContent === arguments[1];""", original, first_answer)
        if correct:
            firefox.click(active_choice)
            eventually(lambda: next_choice(assembly))
        firefox.click(active_choice)
        eventually(lambda: script("""const form = document.querySelector('.clarification-group');
          return form && form.querySelectorAll('input, select').length === form.querySelectorAll('fieldset').length;"""))
        assert not executor.plans
        assert script("""return Array.from(document.querySelectorAll('.clarification-group > fieldset input'), e=>e.value);""")[:2] == ['9', '7']
        from agent.locales import message
        labels = script("return Array.from(document.querySelectorAll('.clarification-group label'), e=>e.textContent)")
        for key in ('batchSize', 'learningRate', 'warmupSteps', 'logInterval'):
            assert message(language, 'preparation.' + key) in labels
        firefox.click('.clarification-group summary')
        firefox.screenshot(tmp_path / 'training-review.png')
        firefox.type('.clarification-group > fieldset:nth-child(2) input', '1')
        firefox.click('.clarification-group button[type=submit]')
        eventually(lambda: len(executor.plans) == 1)
        assert executor.plans[0].steps[0].arguments['batch_size'] == 71
        eventually(lambda: script("""return !document.querySelector('[data-local-submission], .clarification-actions')
          && !document.querySelector('#submit-turn').disabled;"""))

        def transcript():
            return script("""return Array.from(document.querySelectorAll('#conversation-history .user .message-text'), node => node.textContent);""")

        answers = transcript()
        assert answers[1] == first_answer and answers[-2] == assembly and '71' in answers[-1]
        assert not script("return Boolean(document.querySelector('#conversation-history .question-heading, .turn-arrived'))")
        firefox.screenshot(tmp_path / 'accepted-answers.png')
        firefox.request('POST', firefox.path + '/refresh', {})
        eventually(lambda: transcript() == answers)
        firefox.click('#new-session')
        eventually(lambda: script("return document.querySelector('#session-input').value") != 'session')
        firefox.click('#recent-toggle')
        firefox.click('#recent-sessions [value="session"]')
        eventually(lambda: transcript() == answers)
        assert script("return document.querySelector(arguments[0] + ' .assistant .message-text').textContent", original) == original_text
        firefox.screenshot(tmp_path / 'reopened-answers.png')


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


@pytest.mark.parametrize('existing', [False, True], ids=['new-upload', 'existing-file'])
def test_firefox_researcher_echo_precedes_receipt_and_capture(tmp_path, monkeypatch, firefox, existing):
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
        if existing:
            upload = Request(base + '/api/v1/sessions/session/uploads/matrix?input_type=h5ad&filename=tiny.h5ad',
                             data=backend.source.read_bytes(), method='PUT', headers={'Content-Type': 'application/octet-stream'})
            with urlopen(upload, timeout=10) as response:
                resource_id = json.load(response)['resource_id']
            firefox.click('#choose-uploads')
            firefox.click('#uploaded-choices input')
            firefox.click('#add-uploaded')
        else:
            firefox.click('#attach-chat-files')
            firefox.type('#chat-files', str(backend.source))
            firefox.click('#upload-file-button')
            eventually(lambda: browser_script(firefox, "return !!document.querySelector('#chat-attachments .attachment-uploaded');"))
            with urlopen(base + '/api/v1/sessions/session/attachments?available_only=true', timeout=10) as response:
                resource_id = json.load(response)['choices'][0]['resource_id']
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
              return sentFile.textContent === 'tiny.h5ad'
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


def test_firefox_registered_file_stays_with_its_message(tmp_path, firefox):
    backend = harness(tmp_path)
    app = backend.service
    app.create_session('session')
    root = app._application.workspace_root / 'uploads'
    root.mkdir()
    app.resources = LocalResourceAdmission(app._application._workspace, approved_source_roots=(root,),
                                           registry=app._application.registry)
    with serve(app, uploads=H5ADUploadAdmission(app.resources, root)) as port:
        base = f'http://127.0.0.1:{port}'
        upload = Request(base + '/api/v1/uploads/registered?input_type=h5ad&filename=registered.h5ad',
                         data=backend.source.read_bytes(), method='PUT', headers={'Content-Type': 'application/octet-stream'})
        with urlopen(upload, timeout=10) as response:
            resource_id = json.load(response)['resource_id']
        open_research_session(firefox, base)
        eventually(lambda: browser_script(firefox, """const choice = document.querySelector('#resource-choice');
            if (!Array.from(choice.options).some(option => option.value === arguments[0])) return false;
            choice.value = arguments[0]; choice.dispatchEvent(new Event('change')); return true;""", resource_id))
        firefox.type('#utterance', 'Inspect the registered file.')
        firefox.click('#submit-turn')
        assert browser_script(firefox, """return !document.querySelector('#utterance').value
            && document.querySelector('#selected-scientific-inputs').hidden;""")
        eventually(lambda: browser_script(firefox, "return !document.querySelector('#submit-turn').disabled"))
        turn, = app.reopen_session('session').turns
        assert turn.status == 'succeeded'
        assert not turn.submitted_attachment_ids
        assert turn.to_dict()['submitted_references'] == [dict(resource_id=resource_id, label='registered.h5ad')]
        selector = f'[data-turn-id="{turn.turn_id}"] .message-attachments li'
        filename = lambda: browser_script(firefox, 'return document.querySelector(arguments[0])?.textContent;', selector)
        assert filename() == 'registered.h5ad'
        firefox.request('POST', firefox.path + '/refresh', {})
        eventually(lambda: filename() == 'registered.h5ad')
        firefox.screenshot(tmp_path / 'registered-file-reloaded.png')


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


def test_firefox_dynamic_native_menu_preserves_selection_and_supply(tmp_path, firefox, monkeypatch):
    monkeypatch.setenv('AGENT_NATIVE_EXECUTION_BACKEND', 'managed')
    monkeypatch.setenv('AGENT_NATIVE_MEMORY_BYTES', str(2 * 1024**3))
    from test_preparation_owner_contracts import Model, setup
    app, _ = setup(tmp_path, Model())
    with serve(app) as port:
        open_research_session(firefox, f'http://127.0.0.1:{port}')
        firefox.click('#mode-native')
        firefox.click('#native-package + .selection-trigger')
        assert browser_script(firefox, """
            const menu = document.querySelector('#selection-menu');
            const search = menu.querySelector('input[type=search]');
            const list = search.nextElementSibling;
            const top = search.getBoundingClientRect().top;
            list.scrollTop = 100;
            return list.scrollTop > 0 && search.getBoundingClientRect().top === top
                && !menu.querySelector('button[value=""], button[value="Agent"]');
        """)
        firefox.type('#selection-menu input[type=search]', 'numpy')
        firefox.click('#selection-menu button[value="numpy"]')
        firefox.click('#native-function + .selection-trigger')
        assert not browser_script(firefox, "return !!document.querySelector('#selection-menu button[value=\"\"]')")
        firefox.click('#selection-menu button[value="random.hypergeometric"]')
        firefox.click('#native-parameters summary')
        field = '#native-fields .native-argument:first-child'
        select = field + ' select:not([hidden]):has(option:nth-child(3))'
        trigger = select + ' + .selection-trigger'
        assert browser_script(firefox, """
            const input = document.querySelector(arguments[0]);
            input.options[2].disabled = true;
            window.events = [];
            for (const name of ['input', 'change']) input.addEventListener(name, () => events.push(name));
            return input.nextElementSibling.matches(':disabled') && input.value === 'null';
        """, select)
        firefox.click(field + ' input[type=checkbox]')
        firefox.click(trigger)
        assert browser_script(firefox, "return document.querySelector('#selection-menu button:nth-child(3)').disabled")
        firefox.request('POST', firefox.path + '/actions', dict(actions=[dict(type='key', id='keys',
            actions=[dict(type=action, value=key) for key in ('\ue015', '\ue007') for action in ('keyDown', 'keyUp')])]))
        assert browser_script(firefox, """
            const button = document.querySelector(arguments[0]);
            return [button.getAttribute('aria-expanded'), document.activeElement === button,
                    button.previousElementSibling.value, window.events];
        """, trigger) == ['false', True, 'r_matrix', ['input', 'change']]


def test_firefox_concurrent_attachments(tmp_path, firefox, monkeypatch):
    import asyncio
    from agent.application.uploads import UploadError

    app = harness(tmp_path).service
    app.create_session('session')
    root = app._application.workspace_root / 'uploads'
    root.mkdir()
    app.resources = LocalResourceAdmission(app._application._workspace, approved_source_roots=(root,),
                                           registry=app._application.registry)
    uploads = H5ADUploadAdmission(app.resources, root, max_concurrent=2)
    receive = uploads.receive
    starts = []
    release = Event()

    async def controlled(key, name, chunks, **kwargs):
        starts.append((key, name))
        if len(starts) <= 2:
            while not release.is_set():
                await asyncio.sleep(.02)
            if name == 'retry.txt':
                raise UploadError('UPLOAD_BUSY')
        return await receive(key, name, chunks, **kwargs)

    monkeypatch.setattr(uploads, 'receive', controlled)
    files = ['cancel.txt', 'retry.txt', 'ready.txt', 'remove.txt']
    for name in files:
        (tmp_path / name).write_text(name)
    with serve(app, uploads=uploads) as port:
        open_research_session(firefox, f'http://127.0.0.1:{port}')
        firefox.click('#attach-chat-files')
        firefox.type('#chat-files', '\n'.join(str(tmp_path / f) for f in files))
        firefox.click('#upload-file-button')
        script = lambda code: browser_script(firefox, code)
        try:
            eventually(lambda: len(starts) == 2)
            assert script("return document.querySelectorAll('#chat-attachments progress').length") == 2
            firefox.screenshot(tmp_path/'concurrent.png')
            assert script("return document.querySelector('#submit-turn').disabled")
            firefox.click('#chat-attachments li:last-child button')
            firefox.click('#chat-attachments li:first-child button')
            eventually(lambda: script("return !!document.querySelector('.attachment-uploaded')"))
            firefox.screenshot(tmp_path/'overlap.png')
        finally:
            release.set()
        firefox.click('.attachment-failed button:first-of-type')
        eventually(lambda: script("return document.querySelectorAll('.attachment-uploaded').length") == 2)
        assert not script("return document.querySelector('#submit-turn').disabled")
        assert len(starts) == 4 and [name for _, name in starts[2:]] == ['ready.txt', 'retry.txt']
        assert starts[-1] in starts[:2]
        firefox.request('POST', firefox.path + '/refresh', {})
        eventually(lambda: script("return Array.from(document.querySelectorAll('.attachment-uploaded strong'), n=>n.textContent)") == files[1:3])


def test_firefox_training_warmup_preview(tmp_path, firefox):
    from agent.tools.analysis import cell_representation as owner

    app = harness(tmp_path).service
    app.create_session('session')
    with serve(app) as port:
        open_research_session(firefox, f'http://127.0.0.1:{port}')
        rule = owner.automatic_warmup(owner.TRAIN, dict(model_type=owner.cancer.MODEL_TYPE))
        browser_script(firefox, """
          const items = ["steps", "warmup_steps"].map(argument => ({
            argument, requirement_id: argument, label: argument, step_id: "fit", action: "parameter",
            tool: arguments[0], handle: argument, training_review: true,
            ...(argument === "steps" ? {previous_value: 1000} : {previous_value: 200, automatic_warmup: arguments[1]})
          }));
          document.body.append(groupedParameters("preview", items, items, "en"));
        """, owner.TRAIN, rule)
        eventually(lambda: browser_script(firefox, "return document.querySelectorAll('.clarification-group input').length === 2"))
        assert browser_script(firefox, """
          const [steps, warmup] = document.querySelectorAll('.clarification-group input');
          const set = (input, value) => {
            input.value = value;
            input.dispatchEvent(new Event("input", {bubbles: true}));
            return warmup.value;
          };
          return [set(steps, 40), set(steps, 2000), set(warmup, 7), set(steps, 90)];
        """) == ['8', '200', '7', '7']
