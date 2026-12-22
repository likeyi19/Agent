"""Firefox exercises the busy state against a tiny editable Scanpy result."""
from dataclasses import replace
import json
from pathlib import Path
from threading import Event

import anndata as ad
import pytest
from scipy import sparse

from agent.application import InteractiveAgentApplication
from agent.application.interactive_schemas import StepView, TurnView
from agent.application.uploads import H5ADUploadAdmission
from agent.locales import message
from agent.orchestration import PlanningModelProfile
from agent.providers import PlanningModelFactoryRegistry
from agent.tools import _native_process
from agent.tools.analysis.native_matrix import SCANPY
from test_annotation_tissue_browser import serve
from test_parameter_editor_browser import eventually, firefox


def editable_result(tmp_path, monkeypatch, before_native):
    runtime = Path('/home/likeyi/program/agent-data/resources/runtimes/episcanpy-0.4.0/env/bin/python')
    if not runtime.is_file():
        pytest.skip('Optional Scanpy runtime unavailable')
    monkeypatch.setenv('AGENT_SCANPY_PYTHON', str(runtime))
    monkeypatch.setattr(_native_process, 'call', lambda operation, arguments, local: local())
    native = SCANPY.native
    calls = []

    def execute(args, *rest, **kwargs):
        calls.append(args['function_name'])
        before_native()
        return native(args, *rest, **kwargs)

    monkeypatch.setattr(SCANPY, 'native', execute)

    class Model:
        model_id = 'scripted-scale'

        def complete(self, *, prompt, response_schema):
            payload = json.loads(prompt)
            if 'turn_schema_version' in payload:
                decision = dict(kind='execute_plan', target='run_scanpy')
                if 'current matrix' in payload['utterance'].lower():
                    decision['context'] = 'current'
                return json.dumps(dict(turn_schema_version=1, decision=decision))
            if 'output_selection_schema_version' in payload:
                selected = dict(outputs=[dict(name='scaled', step_id='scale', output_key='matrix_path')])
                if payload['output_selection_schema_version'] == 2:
                    selected['retain'] = []
                return json.dumps(selected)
            if payload.get('focus') == 'outcome':
                return json.dumps(dict(language='en', support='supported', paragraphs=[dict(
                    text='The operation did not complete.', kind='limitation', citations=[], comparisons=[])]))
            if 'dialogue_schema_version' in payload:
                count = next(claim for claim in payload['evidence']['claims'] if claim['field'] == 'n_cells')
                return json.dumps(dict(language='en', support='supported', paragraphs=[dict(
                    text=f"The scaled matrix contains {count['value']} cells.", kind='finding',
                    citations=[count['claim_id']], comparisons=[])]))
            active = payload.get('active_outputs', [])
            dataset = dict(kind='context', handle=active[0]['handle']) if active else dict(kind='input', input='input_path')
            sources = [dict(target='dataset', source=dataset),
                       dict(target='function_name', source=dict(kind='registered_choice', choice='pp.scale'))]
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[
                dict(step_id='scale', tool='run_scanpy', sources=sources, control_dependencies=[])])))

    profile = PlanningModelProfile('scale', 'scripted', Model.model_id)
    upload_root = tmp_path / 'workspace' / 'uploads'
    upload_root.mkdir(parents=True)
    app = InteractiveAgentApplication(tmp_path / 'workspace', model_profiles=(profile,), default_profile_id=profile.profile_id,
        approved_source_roots=(upload_root,),
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: Model()}))
    source = tmp_path / 'counts.h5ad'
    ad.AnnData(sparse.eye(8, format='csr')).write_h5ad(source)
    app.create_session('session')
    result = app.submit_turn('session', 'first', 'Scale this matrix with Scanpy.',
        expected_generation=0, execution_inputs={'input_path': str(source)})
    assert result.status == 'succeeded', result.to_dict()
    return app, H5ADUploadAdmission(app.resources, upload_root), calls, result


@pytest.mark.parametrize('outcome', ['succeeded', 'failed', 'cancelled'])
def test_firefox_busy_controls_after_reopening_active_result_edit(tmp_path, monkeypatch, firefox, outcome):
    block, started, release = Event(), Event(), Event()

    def before_native():
        if block.is_set():
            started.set()
            assert release.wait(45)
            if outcome == 'failed':
                raise ValueError('Fixture failure during the native call.')

    app, uploads, calls, first = editable_result(tmp_path, monkeypatch, before_native)
    assert set(first.result_actions) == {'details', 'continue', 'adjust'}
    calls.clear()
    block.set()
    body = dict(turn_id='edit', utterance='', expected_generation=1, rerun_revision_id=first.revision_id,
        parameter_overrides=[dict(tool='run_scanpy', native_function='pp.scale', step_id='scale',
                                  argument='kwargs', value={'max_value': 3})])
    history = 'article[data-turn-id="first"]'
    disabled = ['#submit-turn', '#attach-chat-files', '#choose-uploads',
                history + ' [data-action-key="continue-result"]', history + ' [data-action-key="adjust-parameters"]']

    def script(code, *args):
        return firefox.request('POST', firefox.path + '/execute/sync', dict(script=code, args=args))

    def enabled(selector):
        return firefox.request('GET', firefox.element(selector) + '/enabled')

    def verify_busy(draft):
        eventually(lambda: enabled('#cancel-turn') and script(
            "return document.querySelector('#inline-activity .execution-operation')?.textContent") == 'Feature scaling · Scanpy')
        assert not script("return !!document.querySelector('#inline-activity [role=progressbar]')?.getClientRects().length")
        for selector in disabled:
            assert not enabled(selector)
        assert script("""return arguments[0].every(selector => {
            const style = getComputedStyle(document.querySelector(selector));
            return style.opacity === '0.58' && style.cursor === 'default';
        });""", disabled)
        assert enabled('#utterance')
        firefox.type('#utterance', draft)
        firefox.type('#utterance', '\ue007')
        for selector in disabled:
            firefox.request('POST', firefox.element(selector) + '/click', {})
        script("document.getElementById('turn-form').requestSubmit();")
        assert script("return document.getElementById('utterance').value") == draft
        assert script("return !document.querySelector('dialog[open]')")
        firefox.click(history + ' .view-result')
        evidence = '#evidence-download'
        eventually(lambda: first.revision_id in script("return document.querySelector(arguments[0]).href", evidence))
        download = firefox.request('POST', firefox.path + '/execute/async', dict(args=[evidence], script="""
          const [selector, done] = arguments;
          fetch(document.querySelector(selector).href).then(response =>
            done([response.ok, response.headers.get('content-disposition')]), () => done(null));
        """))
        assert download[0] and 'attachment' in download[1]
        assert len(app._application.sessions.load('session').interactions) == 2

    with serve(app, uploads=uploads) as port:
        base = f'http://127.0.0.1:{port}'
        firefox.request('POST', firefox.path + '/url', dict(url=base + '/'))
        eventually(lambda: enabled('#submit-turn'))
        firefox.click('#recent-toggle')
        firefox.click('#recent-by-id summary')
        script("document.getElementById('session-input').value = 'session'; document.getElementById('reopen-form').requestSubmit();")
        eventually(lambda: enabled(history + ' .view-result'))
        # Execute an exact result-scoped edit through the ordinary Web worker.
        assert firefox.request('POST', firefox.path + '/execute/async', dict(args=[body], script="""
          const [body, done] = arguments;
          fetch('/api/v1/sessions/session/turns', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)})
            .then(response => done(response.status), () => done(null));
        """)) == 202
        try:
            assert started.wait(10)
            firefox.request('POST', firefox.path + '/refresh', {})
            verify_busy('Draft after reload')
            firefox.screenshot(tmp_path / 'active-after-reload.png')
            # A new browser window shares Recent conversations and has fresh tab storage.
            window = firefox.request('POST', firefox.path + '/window/new', dict(type='window'))
            firefox.request('POST', firefox.path + '/window', dict(handle=window['handle']))
            firefox.request('POST', firefox.path + '/url', dict(url=base + '/'))
            eventually(lambda: enabled('#submit-turn'))
            firefox.click('#recent-toggle')
            firefox.click('#recent-sessions [value="session"]')
            verify_busy('Draft after reopening')
            firefox.screenshot(tmp_path / 'active-from-recent.png')
            if outcome == 'cancelled':
                firefox.click('#cancel-turn')
                eventually(lambda: app._application.run_store.load_cancellation(app.status('session', 'edit').run_id))
        finally:
            release.set()
        eventually(lambda: all(enabled(selector) for selector in disabled))
        assert script("return document.getElementById('cancel-turn').hidden")
        assert not script("return !!document.querySelector('#inline-activity .execution-progress')")
        assert script("return document.getElementById('utterance').value") == 'Draft after reopening'
        assert app.status('session', 'edit').status == outcome
        assert calls == ['pp.scale']
        steps = history + ' .execution-steps details'
        assert script("return document.querySelector(arguments[0]).open", steps) is False
        firefox.click(steps + ' summary')
        assert script("""return Array.from(document.querySelector(arguments[0] + ' li').querySelectorAll('span'),
            node => node.textContent)""", steps) == ['Feature scaling', 'scanpy.pp.scale']


@pytest.mark.parametrize('language,dark', [('en', False), ('zh-CN', True)])
@pytest.mark.parametrize('training', [False, True])
def test_firefox_measured_progress_survives_operation_handoffs(tmp_path, monkeypatch, firefox, language, dark, training):
    profile = PlanningModelProfile('progress', 'scripted', 'fixture')
    app = InteractiveAgentApplication(tmp_path / 'workspace', model_profiles=(profile,),
        default_profile_id=profile.profile_id,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: object()}))
    session = app.create_session('workflow')
    steps = tuple(StepView(name, 'run_scanpy', 'PENDING', 0, function_name=function, package_name='scanpy')
                  for name, function in [('input', 'pp.normalize_total'), ('neighbors', 'pp.neighbors'),
                                         ('layout', 'tl.umap')])
    current = TurnView('workflow', 'turn', 'Measure workflow progress', 0, run_id='fixture-run',
                       status='running', steps=steps, submitted_attachment_ids=(), language=language)
    delivered = None
    reopen = app.reopen_session

    def fixture_session(session_id, **options):
        if session_id != session.session_id:
            return reopen(session_id, **options)
        return replace(session, turns=(current,), conversation_title='Workflow progress', language=language)

    def fixture_status(session_id, turn_id):
        nonlocal delivered
        assert (session_id, turn_id) == ('workflow', 'turn')
        delivered = current
        return delivered

    monkeypatch.setattr(app, 'reopen_session', fixture_session)
    monkeypatch.setattr(app, 'status', fixture_status)

    def script(code, *args):
        return firefox.request('POST', firefox.path + '/execute/sync', dict(script=code, args=args))

    with serve(app) as port:
        if dark:
            firefox.request('POST', firefox.path + '/window/rect', dict(width=460, height=860))
        firefox.request('POST', firefox.path + '/url', dict(url=f'http://127.0.0.1:{port}/'))
        eventually(lambda: script("return !document.querySelector('#submit-turn').disabled"))
        firefox.click('#language-toggle')
        firefox.click(f'#language-menu [value="{language}"]')
        if dark:
            firefox.click('#appearance')

        path = f'http://127.0.0.1:{port}/api/v1/sessions/workflow/turns/turn/status'
        firefox.click('#recent-toggle')
        firefox.click('#recent-by-id summary')
        script("document.getElementById('session-input').value = 'workflow'; document.getElementById('reopen-form').requestSubmit();")
        def count_polls():
            return script('return performance.getEntriesByName(arguments[0]).length', path)

        eventually(count_polls)

        if training:
            # Script browser responses. The Native Functions test covers the real endpoint and checkpoint.
            script("""
                const send = window.fetch;
                window.fetch = (path, options) => {
                    if (path.endsWith('/native/packages')) return Promise.resolve(Response.json({packages:[]}));
                    if (path.endsWith('/native/sessions') || path.includes('/native/sessions/workflow?'))
                        return Promise.resolve(Response.json({session_id:'workflow', calls:[
                            {call_id:'first', status:'running', function:'train.EpiZooFinetuneTrainer.train',
                            training_progress:{phase:'training',completed:1,total:5,finish_token:'native'}}]}));
                    if (!path.includes('/finish-training?')) return send(path, options);
                    window.finish = [path, options.method];
                    return Promise.resolve(new Response('{"finishing":true}'));
                };
            """)
            for phase in ('preparing_ot', 'training', 'validation', 'saving_checkpoint', 'embedding_inference'):
                observation = dict(phase=phase, completed=2, total=8)
                if phase == 'training':
                    observation.update(finish_token='attempt', finishing=False)
                step = StepView('train', 'train_rdi_model', 'RUNNING', 1, training_progress=observation)
                current = replace(current, steps=(step,))
                eventually(lambda: delivered is current and script(
                    "return document.querySelector('#finish-training').hidden") == (phase != 'training'))
                if phase == 'training':
                    assert script("return document.querySelector('#finish-training').textContent") == message(language, 'action.finishTraining')
                    firefox.screenshot(tmp_path / 'training.png')
                    firefox.click('#finish-training')
                    assert script("return window.finish") == ['/api/v1/sessions/workflow/turns/turn/finish-training?token=attempt', 'POST']
                    assert script("""return document.querySelector('#finish-training').disabled &&
                        !document.querySelector('#cancel-turn').disabled""")
                    assert script("return document.querySelector('#finish-training').textContent") == message(language, 'progress.finishingTraining')
                    firefox.screenshot(tmp_path / 'finishing.png')
            firefox.click('#mode-native')
            if dark:
                firefox.click('#native-show-outputs')
            eventually(lambda: script("return !document.querySelector('#native-finish-training').hidden"))
            firefox.screenshot(tmp_path / 'native-training.png')
            firefox.click('#native-finish-training')
            assert script("return window.finish") == ['/api/v1/native/sessions/workflow/calls/first/finish-training?token=native', 'POST']
            assert script("return document.querySelector('#native-finish-training').disabled")
            return

        # A fused checkpoint owner can be RUNNING with executing=false before
        # the worker reports a member and again while the unit is published.
        outcome = []
        succeeded = dict(status='SUCCEEDED', attempts=1)
        fused = dict(status='RUNNING', attempts=1, executing=False)
        for index, (name, status, patches, completed, label, elapsed) in enumerate([
            ('initial-gap', 'running', ({}, {}, {}), 0, None, None),
            ('ordinary', 'running', (dict(status='RUNNING', attempts=1, elapsed_seconds=2), {}, {}),
             0, 'task.normalizeCounts', '2s'),
            ('between-units', 'running', (succeeded, {}, {}), 1, None, None),
            ('fused-start', 'running', (succeeded, {}, fused), 1, None, None),
            ('fused-observed', 'running', (succeeded, dict(executing=True), fused), 1, 'task.buildNeighborGraph', None),
            ('fused-publishing', 'running', (succeeded, {}, fused), 1, None, None),
            ('steps-complete', 'running', (succeeded, succeeded, succeeded), 3, None, None),
            ('terminal', 'succeeded', (succeeded, succeeded, succeeded), None, None, None),
        ]):
            if index:
                polls = count_polls()
                snapshot = tuple(replace(step, **patch) for step, patch in zip(steps, patches, strict=True))
                current = replace(current, status=status, steps=snapshot, state_revision=index,
                                  request_steps=snapshot if status == 'succeeded' else None)
                eventually(lambda: delivered is current and count_polls() > polls)
            if status == 'succeeded':
                eventually(lambda: script("return document.querySelector('#cancel-turn').hidden"))
            view = script("""
                const panel = document.querySelector('#inline-activity .execution-progress');
                const bar = panel?.querySelector('[role="progressbar"]');
                if (panel && !window.fixtureProgressPanel) window.fixtureProgressPanel = panel;
                return {current:panel?.querySelector('.execution-operation').textContent ?? null,
                    count: panel?.querySelector('.progress-quantity').textContent ?? null,
                    percent: bar?.getAttribute('aria-valuenow') ?? null,
                    displayedPercent: panel?.querySelector('.execution-percentage').textContent ?? null,
                    visible: !!bar?.getClientRects().length,
                    same: panel === window.fixtureProgressPanel,
                    elapsed: panel?.querySelector('.execution-duration').textContent || null};
            """)
            if name in {'ordinary', 'between-units', 'fused-observed', 'terminal'}:
                firefox.request('POST', firefox.path + '/execute/async', dict(args=[], script="""
                    const track = document.querySelector('#inline-activity .execution-progress-track');
                    Promise.allSettled((track?.getAnimations({subtree:true}) ?? []).map(a => a.finished))
                        .then(arguments[0]);
                """))
                firefox.screenshot(tmp_path / f'{name}.png')
            expected_label = message(language, label) + ' · Scanpy' if label else message(language, 'progress.stepProgress')
            outcome.append((name, view, completed, expected_label, elapsed))

        (tmp_path / 'progress-frames.json').write_text(json.dumps(outcome, ensure_ascii=False, indent=2))
        for name, view, completed, expected_label, elapsed in outcome:
            if completed is None:
                assert view['current'] is None and not view['visible'], (name, view)
                continue
            assert view['same'] and view['visible'], (name, view)
            assert view['current'] == expected_label and view['count'] == f'{completed}/3', (name, view)
            assert float(view['percent']) == pytest.approx(completed / 3 * 100), (name, view)
            assert view['displayedPercent'] == {0: '0.0%', 1: '33.3%', 3: '100.0%'}[completed], (name, view)
            assert view['elapsed'] == elapsed, (name, view)
