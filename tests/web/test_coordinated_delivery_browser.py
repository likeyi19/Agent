"""Exercise actual Revision publication and delayed responses through Firefox."""
import json
from pathlib import Path
from threading import Event
from urllib.request import urlopen

import anndata as ad
import numpy as np
import pytest

from agent.application import InteractiveAgentApplication, InteractiveBoundaryError
from agent.orchestration import PlanningModelProfile
from agent.orchestration.planning_model import PlanningModelError
from agent.providers import PlanningModelFactoryRegistry
from agent.web.config import ScientificInputSet
from test_active_execution_browser import editable_result
from test_annotation_tissue_browser import serve
from test_parameter_editor_browser import eventually, firefox
from test_submission_browser import browser_script, open_research_session


@pytest.mark.parametrize('newer_draft', [False, True])
def test_firefox_continuation_artifact_clears_and_survives_rejection(tmp_path, monkeypatch, firefox, newer_draft):
    app, uploads, _, first = editable_result(tmp_path, monkeypatch, lambda: None)
    entered, release = Event(), Event()
    captured = []

    def reject(*args, **kwargs):
        captured.append(kwargs['selected_results'])
        entered.set()
        assert release.wait(20)
        raise InteractiveBoundaryError('INTERACTIVE_TURN_CONFLICT')

    monkeypatch.setattr(app, 'validate_submission', reject)
    with serve(app, uploads=uploads) as port:
        base = f'http://127.0.0.1:{port}'
        open_research_session(firefox, base)
        firefox.click('[data-action-key="continue-result"]')
        firefox.click('.continuation-outputs input')
        script = lambda code, *args: browser_script(firefox, code, *args)
        with urlopen(base + '/api/v1/sessions/session/interaction-options', timeout=10) as response:
            selected, = [row['identity'] for row in json.load(response)['results']
                         if row['identity']['output_name'] == 'scaled']
        assert selected['revision_id'] == first.revision_id
        assert selected['output_name'] == 'scaled'
        firefox.type('#utterance', 'Inspect the selected artifact.')
        firefox.click('#submit-turn')
        try:
            assert entered.wait(10)
            firefox.screenshot(tmp_path / 'artifact-submitted.png')
            assert script("""return !document.querySelector('#utterance').value
              && document.querySelector('#selected-result-inputs').hidden
              && document.querySelector('[data-local-submission] .message-attachments').textContent.includes('result.h5ad');""")
            assert captured == [[selected]]
            if newer_draft:
                firefox.type('#utterance', 'A newer draft')
        finally:
            release.set()
        eventually(lambda: script("return !document.querySelector('#submit-turn').disabled"))
        assert len(app.reopen_session('session').turns) == 1
        if newer_draft:
            assert script("""return document.querySelector('#utterance').value === 'A newer draft'
              && document.querySelector('#selected-result-inputs').hidden
              && document.querySelector('[data-local-submission] .message-attachments').textContent.includes('result.h5ad');""")
        else:
            assert script("""return document.querySelector('#utterance').value === 'Inspect the selected artifact.'
              && !document.querySelector('#selected-result-inputs').hidden
              && document.querySelector('.continuation-outputs input').checked;""")


@pytest.mark.parametrize('locale, result_label', [('en', 'Result 1'), ('zh-CN', '结果 1')])
def test_firefox_artifact_label_stays_with_its_message(tmp_path, monkeypatch, firefox, locale, result_label):
    entered, release = Event(), Event()
    posting, accept = Event(), Event()
    block = Event()

    def before_native():
        if block.is_set() and not release.is_set():
            entered.set()
            assert release.wait(20)

    app, uploads, calls, first = editable_result(tmp_path, monkeypatch, before_native)
    validate = app.validate_submission

    def before_capture(*args, **kwargs):
        posting.set()
        assert accept.wait(20)
        return validate(*args, **kwargs)

    monkeypatch.setattr(app, 'validate_submission', before_capture)
    block.set()
    with serve(app, uploads=uploads) as port:
        open_research_session(firefox, f'http://127.0.0.1:{port}')
        script = lambda code, *args: browser_script(firefox, code, *args)
        firefox.click('#language-toggle')
        firefox.click(f'#language-menu [value="{locale}"]')
        firefox.click('[data-action-key="continue-result"]')
        picker = script("return document.querySelector('.continuation-outputs label')?.textContent;")
        firefox.click('.continuation-outputs input')
        chip = script("return document.querySelector('#selected-result-inputs li').firstChild.textContent;")
        marker = script("return getComputedStyle(document.querySelector('#selected-result-inputs li'), '::before').content;")
        firefox.screenshot(tmp_path / 'artifact-selection.png')
        request = 'Scale the selected result with Scanpy.'
        firefox.type('#utterance', request)
        firefox.click('#submit-turn')
        try:
            assert posting.wait(10)
            assert script("""return !document.querySelector('#utterance').value
                && document.querySelector('#selected-result-inputs').hidden;""")
            optimistic = script("""return document.querySelector('[data-local-submission] .message-attachments li').textContent;""")
            firefox.screenshot(tmp_path / 'artifact-optimistic.png')
            accept.set()
            assert entered.wait(12)
            submitted = app.reopen_session('session').turns[-1]
            article = f'[data-turn-id="{submitted.turn_id}"]:not([data-local-submission])'
            row = article + ' .user .message-attachments li'
            def reference():
                return script("""const row = document.querySelector(arguments[0]);
                  return row && [row.textContent, row.title];""", row)
            expected = [f'result.h5ad · {result_label}', first.revision_id]
            eventually(lambda: script('return !!document.querySelector(arguments[0]);', article))
            firefox.screenshot(tmp_path / 'artifact-captured.png')
            labels = [picker, chip, optimistic, reference()[0]]
            (tmp_path / 'artifact-labels.json').write_text(json.dumps(labels, ensure_ascii=False))
            assert labels == [expected[0]] * 4
            assert marker in ('none', 'normal')
            assert reference() == expected
        finally:
            accept.set()
            release.set()
        eventually(lambda: script("return !document.querySelector('#submit-turn').disabled"))
        completed = app.reopen_session('session')
        assert completed.turns[-1].status == 'succeeded'
        assert completed.active_revision_id != first.revision_id
        assert reference() == expected
        firefox.screenshot(tmp_path / 'artifact-completed.png')
        # The next analysis consumes Current Focus without an explicit selection.
        firefox.type('#utterance', 'Scale the current matrix again with Scanpy.')
        firefox.click('#submit-turn')
        eventually(lambda: len(calls) == 3 and script("return !document.querySelector('#submit-turn').disabled"))
        later = app.reopen_session('session')
        assert later.turns[-1].status == 'succeeded'
        assert not later.turns[-1].submitted_references
        assert reference() == expected
        assert not script("""return !!document.querySelector(
           `[data-turn-id="${arguments[0]}"] .message-attachments`);""", later.turns[-1].turn_id)
        firefox.request('POST', firefox.path + '/refresh', {})
        eventually(lambda: reference() == expected)
        firefox.click('#new-session')
        eventually(lambda: script("return document.querySelector('#session-input').value !== 'session'"))
        assert reference() is None
        firefox.click('#recent-toggle')
        firefox.click('#recent-sessions [value="session"]')
        eventually(lambda: reference() == expected)
        assert calls == ['pp.scale'] * 3
        firefox.screenshot(tmp_path / 'artifact-reopened.png')


@pytest.mark.parametrize('failure', [False, True], ids=['response', 'provider-timeout'])
def test_firefox_accepted_figure_and_response_arrive_together(tmp_path, monkeypatch, firefox, failure):
    runtime = Path('/home/likeyi/program/agent-data/resources/runtimes/episcanpy-0.4.0/env/bin/python')
    if not runtime.is_file():
        pytest.skip('Optional Scanpy runtime unavailable')
    monkeypatch.setenv('AGENT_SCANPY_PYTHON', str(runtime))
    monkeypatch.setenv('AGENT_NATIVE_EXECUTION_BACKEND', 'managed')
    monkeypatch.setenv('AGENT_NATIVE_MEMORY_BYTES', str(4 * 1024**3))
    monkeypatch.setenv('AGENT_NATIVE_CPU_COUNT', '2')
    preparing, publish, projecting, deliver = Event(), Event(), Event(), Event()
    answers = []

    class Model:
        model_id = 'scripted'

        def complete(self, *, prompt, response_schema):
            value = json.loads(prompt)
            if 'turn_schema_version' in value:
                return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan', target='run_scanpy',
                    delivery=['visualization'])))
            if 'output_selection_schema_version' in value:
                return json.dumps(dict(outputs=[dict(name='embedding', step_id='umap', output_key='matrix_path')]))
            if value.get('focus') == 'completion':
                answers.append(value)
                if len(answers) == 2:
                    preparing.set()
                    assert publish.wait(30)
                    if failure:
                        raise PlanningModelError(code='PROVIDER_TIMEOUT')
                claim = next(claim for claim in value['evidence']['claims'] if claim['field'] == 'n_cells')
                return json.dumps(dict(support='supported', paragraphs=[dict(text=f"UMAP contains {claim['value']} cells.",
                    kind='finding', citations=[claim['claim_id']], comparisons=[])]))
            steps = []
            for step, function, parent in [('graph', 'pp.neighbors', None), ('umap', 'tl.umap', 'graph')]:
                source = dict(kind='input', input='input_path') if parent is None else dict(
                    kind='step_port', step=parent, source_port='dataset')
                steps.append(dict(step_id=step, tool='run_scanpy', control_dependencies=[], sources=[
                    dict(target='dataset', source=source),
                    dict(target='function_name', source=dict(kind='registered_choice', choice=function)),
                ]))
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=steps)))

    profile = PlanningModelProfile('fixture', 'scripted', Model.model_id)
    app = InteractiveAgentApplication(tmp_path / 'workspace', model_profiles=(profile,), default_profile_id=profile.profile_id,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: Model()}))
    source = tmp_path / 'matrix.h5ad'
    ad.AnnData(np.random.default_rng(41).uniform(size=(40, 8)).astype('float32')).write_h5ad(source)
    app.create_session('session')
    first = app.submit_turn('session', 'first', 'Compute and plot a Scanpy UMAP.',
        expected_generation=0, execution_inputs={'input_path': str(source)})
    assert first.status == 'succeeded' and first.response.error is None, first.to_dict()
    initial = app.revision('session', first.revision_id)
    assert any(artifact.figure for artifact in initial.artifacts)
    revision = app.revision
    reads = []

    def delay_projection(session_id, revision_id):
        reads.append(revision_id)
        if revision_id != first.revision_id and publish.is_set():
            projecting.set()
            assert deliver.wait(20)
        return revision(session_id, revision_id)

    monkeypatch.setattr(app, 'revision', delay_projection)
    with serve(app, input_sets=(ScientificInputSet('tiny', 'Tiny matrix', {'input_path': str(source)}),)) as port:
        open_research_session(firefox, f'http://127.0.0.1:{port}')
        script = lambda code, *args: browser_script(firefox, code, *args)
        viewed = lambda: script("""return document.querySelector('#revision-view').hidden ? null
            : new URL(document.querySelector('#evidence-download').href).pathname.split('/').at(-2);""")
        figure_loaded = lambda: script("""const image = document.querySelector('#result-figures img');
            return image?.complete && image.naturalWidth > 0;""")
        eventually(lambda: viewed() == first.revision_id and figure_loaded())
        firefox.screenshot(tmp_path / 'previous-result.png')
        script("document.querySelector('#input-choice').value = 'tiny';")
        firefox.type('#utterance', 'Compute and plot another Scanpy UMAP.')
        firefox.click('#submit-turn')
        try:
            assert preparing.wait(90)
            pending = app.reopen_session('session')
            turn = pending.turns[-1]
            assert turn.status == 'finalizing' and turn.response is None
            assert pending.active_revision_id == turn.revision_id != first.revision_id
            early = revision('session', turn.revision_id)
            assert early.result is None and early.artifacts
            eventually(lambda: script("return document.querySelector('#turn-status').textContent.includes('Preparing')"))
            firefox.screenshot(tmp_path / 'response-pending.png')
            assert viewed() == first.revision_id
            assert turn.revision_id not in reads
            firefox.request('POST', firefox.path + '/refresh', {})
            eventually(lambda: viewed() == first.revision_id and figure_loaded())
            script("""
              const id = arguments[0];
              window.pair = () => [
                !document.querySelector('#revision-view').hidden && document.querySelector('#evidence-download').href.includes(id),
                Boolean(document.querySelector(`[data-turn-id="${arguments[1]}"] .assistant .message-text`)),
              ];
              window.swaps = [];
              window.previousFigure = document.querySelector('#result-figures img');
              new MutationObserver(() => { const seen = pair(); if (seen.some(Boolean)) swaps.push(seen); })
                .observe(document.querySelector('#research-layout'), {childList:true, subtree:true});
            """, turn.revision_id, turn.turn_id)
            publish.set()
            assert projecting.wait(10)
            assert script("""return pair().every(value => !value)
              && document.querySelector('#result-figures img') === previousFigure;""")
        finally:
            publish.set()
            deliver.set()
        eventually(lambda: script("return pair().every(Boolean)") and figure_loaded())
        saved = app.turn('session', turn.turn_id)
        assert saved.status == 'succeeded' and (saved.response.error is not None) == failure
        assert reads.count(turn.revision_id) == 1
        assert script("""return swaps.length > 0 && swaps.every(pair => pair.every(Boolean))
          && performance.getEntriesByType('resource').filter(entry =>
            entry.name.includes(arguments[0]) && entry.name.includes('/artifacts/')).length === 1;""", turn.revision_id)
        firefox.screenshot(tmp_path / 'coordinated-delivery.png')
        script("""const select = document.querySelector('#result-choice'); select.value = arguments[0];
          select.dispatchEvent(new Event('change'));""", first.revision_id)
        eventually(lambda: viewed() == first.revision_id)
        firefox.request('POST', firefox.path + '/refresh', {})
        eventually(lambda: viewed() == first.revision_id and figure_loaded())
        firefox.click('#new-session')
        eventually(lambda: viewed() is None and script("return document.querySelector('#session-input').value !== 'session'"))
        firefox.click('#recent-toggle')
        firefox.click('#recent-by-id summary')
        script("""document.querySelector('#session-input').value = 'session';
          document.querySelector('#reopen-form').requestSubmit();""")
        eventually(lambda: viewed() == turn.revision_id and figure_loaded())
        assert len(answers) == 2


def test_firefox_native_call_presents_without_a_provider(tmp_path, monkeypatch, firefox):
    monkeypatch.setenv('AGENT_NATIVE_EXECUTION_BACKEND', 'managed')
    monkeypatch.setenv('AGENT_NATIVE_MEMORY_BYTES', str(2 * 1024**3))
    monkeypatch.setenv('AGENT_NATIVE_CPU_COUNT', '1')
    profile = PlanningModelProfile('unused', 'scripted', 'unused')

    def unexpected_provider(*args, **kwargs):
        pytest.fail('Native Functions accessed the provider')

    app = InteractiveAgentApplication(tmp_path / 'workspace', model_profiles=(profile,), default_profile_id=profile.profile_id,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': unexpected_provider}))
    app.create_session('session')
    with serve(app) as port:
        base = f'http://127.0.0.1:{port}'
        open_research_session(firefox, base)
        firefox.click('#mode-native')

        firefox.click('#native-package + .selection-trigger')
        firefox.type('#selection-menu input[type=search]', 'ump')
        assert browser_script(firefox, """
          return [...document.querySelectorAll('#selection-menu button:not([hidden])')]
            .map(item => item.value);
        """) == ['numpy']
        firefox.click('#selection-menu button[value="numpy"]')
        firefox.click('#native-function + .selection-trigger')
        firefox.click('#selection-menu button[value="random.hypergeometric"]')
        for name, value in [('ngood', '5'), ('nbad', '0'), ('nsample', '2')]:
            selector = f'#native-inputs fieldset[aria-label="{name}"] :is(input, textarea):not([hidden])'
            eventually(lambda: firefox.element(selector))
            firefox.type(selector, value)
        firefox.click('#native-run')
        row = eventually(lambda: browser_script(firefox, """
          const result = document.querySelector('#native-call-results [data-revision]');
          const saved = JSON.parse(sessionStorage.getItem('agent.native.inspected'));
          return result?.dataset.revision && saved;
        """))
        with urlopen(f"{base}/api/v1/native/sessions/{row['session']}", timeout=10) as response:
            saved, = json.load(response)['calls']
        assert saved['call_id'] == row['call'] and saved['status'] == 'succeeded', saved
        assert saved['preview']['return_value']['value'] == 2
        assert browser_script(firefox, """
          const pane = document.querySelector('#native-outputs');
          return pane.querySelector('#native-cancel').hidden && !pane.querySelector('#native-status').textContent
            && pane.querySelector('#native-history-controls').hidden
            && !pane.innerText.includes(arguments[0]) && pane.querySelector('details:not([open])').textContent.includes(arguments[0]);
        """, saved['call_id'])
        assert not app.reopen_session('session').turns
        firefox.screenshot(tmp_path / 'native-delivery.png')
