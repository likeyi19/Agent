"""Small contracts for the framework-free, same-origin browser client."""
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest


STATIC = Path(__file__).resolve().parents[2] / 'src' / 'agent' / 'web' / 'static'


def test_coordinate_only_download_has_an_explicit_reviewed_label():
    code = (STATIC / 'app.js').read_text()
    predicate = code[code.index('function supportedScientificFile'):code.index('function resultFileNode')]
    assert '"scientific_analysis"' in predicate
    from agent.application.interactive_schemas import ScientificArtifactHandle
    descriptor = ScientificArtifactHandle('a'*64, 'scientific_analysis', 'b'*64, 'revision', 'turn', 32,
                                        'analysis.h5ad', 'Embeddings and UMAP — safe export').to_dict()
    assert descriptor['title'] == 'UMAP analysis (compact H5AD)'
    assert 'X=None' in descriptor['description']


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags = []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def test_main_page_resolves_only_local_static_assets():
    page = Page((STATIC / 'index.html').read_text())
    assets = [attrs[key] for tag, attrs in page.tags
              for key in ('src', 'href') if key in attrs]
    assert set(assets) == {'/static/app.js', '/static/styles.css'}
    for asset in assets:
        assert (STATIC / asset.removeprefix('/static/')).is_file()
    assert any(tag == 'meta' and attrs.get('name') == 'viewport' for tag, attrs in page.tags)


def test_required_browser_controls_and_dom_references_exist():
    page = Page((STATIC / 'index.html').read_text())
    ids = [attrs['id'] for _, attrs in page.tags if 'id' in attrs]
    assert len(ids) == len(set(ids))
    assert {
        'new-session', 'reopen-form', 'session-input', 'model-choice',
        'input-choice', 'conversation-history', 'turn-form', 'utterance',
        'submit-turn', 'cancel-turn', 'turn-status', 'client-error',
    } <= set(ids)
    code = (STATIC / 'app.js').read_text()
    references = set(re.findall(r'element\("([\w-]+)"\)', code))
    assert references <= set(ids)


def test_models_and_configured_scientific_inputs_are_api_populated():
    code = (STATIC / 'app.js').read_text()
    assert 'api("/models")' in code
    assert 'api("/input-sets")' in code
    assert 'option.value = choice.profile_id' in code
    assert 'option.value = choice.input_set_id' in code
    assert 'body.input_set_id' in code
    assert 'execution_inputs' not in code
    assert 'provider_endpoint' not in code


def test_session_submission_poll_and_cancellation_are_wired():
    code = (STATIC / 'app.js').read_text()
    assert 'api("/sessions", "POST", {})' in code
    assert 'api(sessionPath(sessionId))' in code
    assert 'expected_generation: state.session.generation' in code
    assert 'watchTurn(submission.sessionId, submission.body.turn_id)' in code
    assert '/status`)' in code
    assert '/cancel`, "POST", {})' in code
    assert '["planning", "validated", "running"].includes(state.activeTurn.status)' in code
    assert 'setTimeout(tick, POLL_INTERVAL_MS)' in code
    assert 'POLL_INTERVAL_MS = 2000' in code


def test_exact_presentation_is_rendered_as_text():
    code = (STATIC / 'app.js').read_text()
    assert 'content.textContent = text' in code
    assert 'turn.response.text' in code
    assert 'innerHTML' not in code
    assert 'insertAdjacentHTML' not in code
    assert 'eval(' not in code
    assert 'messageNode("Agent", text' in code
    assert 'const original = assistantText(savedText, savedLanguage)' in code


def test_refresh_reopens_instead_of_replaying_and_retry_keeps_identity():
    code = (STATIC / 'app.js').read_text()
    initialize = code[code.index('async function initialize()'):]
    assert 'await openSession(conveniences.sessionId' in initialize
    assert 'postSubmission(' not in initialize
    assert 'Object.freeze(body)' in code
    assert 'postSubmission(state.submission)' in code
    convenience_fields = code[code.index('const value = {', code.index('function saveConveniences')):]
    convenience_fields = convenience_fields[:convenience_fields.index('};')]
    assert set(re.findall(r'^\s+(\w+):', convenience_fields, re.M)) == {
        'sessionId', 'profileId', 'polledTurnId', 'draft', 'inputSetId',
        'viewedRevisionId', 'workspacePanel',
    }


def test_theme_restores_only_the_independent_light_or_dark_preference():
    code = (STATIC / 'app.js').read_text()
    init = code[code.index('const THEME_KEY'):code.index('// Browser storage')]
    script = """
      const document = {documentElement: {dataset: {}}};
      let saved;
      const localStorage = {getItem(key) {
        if (key !== 'agent.web.theme.v1') throw Error('unexpected preference');
        if (saved === false) throw Error('storage unavailable');
        return saved;
      }};
    """ + init + """
      return [null, 'dark', 'light', 'auto', false].map(value => {saved = value; return restoreTheme();});
    """
    assert _javascript_value('(() => {' + script + '})()') == ['light', 'dark', 'light', 'light', 'light']


def test_terminal_poll_stops_and_transient_failure_remains_visible():
    code = (STATIC / 'app.js').read_text()
    polling = code[code.index('function watchTurn'):code.index('async function openSession')]
    assert 'if (!state.durableTurnIds.has(turnId))' in polling
    error = dict(code='INTERACTIVE_TURN_CONFLICT', message='The submission was rejected.')
    turn = dict(session_id='session', turn_id='turn', status='failed', response=None, steps=[], error=error)
    result = _javascript_poll(turn, durable=False)
    assert result['errors'] == [error]
    assert result['delays'] == [] and result['state']['activeTurn'] is None
    assert result['dom']['submit-turn']['disabled'] is False


def test_browser_uses_application_status_without_reconstructing_presentation_lifecycle():
    code = (STATIC / 'app.js').read_text()
    assert 'PRESENTATION_PENDING_STATES' not in code
    assert 'awaitingPresentation' not in code
    assert 'PRESENTATION_POLL_INTERVAL_MS' not in code
    gate = code[code.index('function terminal'):code.index('function checkpointText')]
    assert 'Boolean(turn.response) || TERMINAL_STATES.has(turn.status)' in gate
    assert 'profile_id' not in gate and 'turn.error' not in gate and 'run_id' not in gate


def _javascript_predicates(code, turns):
    """Evaluate the actual shared predicates in an optional system JS runtime."""
    constants = code[code.index('const TERMINAL_STATES'):code.index('const element =')]
    functions = code[code.index('function terminal'):code.index('function checkpointText')]
    script = ('(() => {\n' + constants + '\n' + functions + '\nreturn ' + json.dumps(turns) +
              '.map(turn => terminal(turn));})()')
    return _javascript_value(script)


def _javascript_value(script):
    code = (STATIC / 'app.js').read_text()
    runtime = code[code.index('const UI_CATALOG'):code.index('function labelAppearance')]
    script = 'globalThis.document ??= {documentElement:{lang:"en"}};\n' + runtime + '\n;' + script
    runner = '''
import ctypes, ctypes.util, sys
library = ctypes.util.find_library('javascriptcoregtk-4.1') or ctypes.util.find_library('javascriptcoregtk-4.0')
if library is None:
    raise SystemExit(77)
try:
    runtime = ctypes.CDLL(library)
    runtime.jsc_context_new.restype = ctypes.c_void_p
    runtime.jsc_context_evaluate.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ssize_t]
    runtime.jsc_context_evaluate.restype = ctypes.c_void_p
    runtime.jsc_context_get_exception.argtypes = [ctypes.c_void_p]
    runtime.jsc_context_get_exception.restype = ctypes.c_void_p
    runtime.jsc_value_to_json.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    runtime.jsc_value_to_json.restype = ctypes.c_void_p
except (OSError, AttributeError):
    raise SystemExit(77)
context = runtime.jsc_context_new()
value = runtime.jsc_context_evaluate(context, sys.stdin.buffer.read(), -1)
if runtime.jsc_context_get_exception(context):
    raise RuntimeError('Production JavaScript predicates raised an exception')
result = runtime.jsc_value_to_json(value, 0)
if not result:
    raise RuntimeError('Production JavaScript predicates returned no JSON')
print(ctypes.string_at(result).decode())
'''
    interpreters = [sys.executable]
    # Isolate a system JS library from a Python environment's C++ runtime.
    system_python = Path('/usr/bin/python3')
    if system_python.is_file() and system_python.resolve() != Path(sys.executable).resolve():
        interpreters.append(str(system_python))
    for interpreter in interpreters:
        result = subprocess.run([interpreter, '-c', runner], input=script, text=True,
                                capture_output=True, timeout=15)
        if result.returncode == 77:
            continue
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    pytest.skip('Optional JavaScriptCore runtime is unavailable')


def test_application_finalizing_is_pending_and_saved_or_historical_outcomes_are_terminal():
    code = (STATIC / 'app.js').read_text()
    pending = dict(profile_id='captured-profile', status='finalizing', response=None)
    turns = [pending, dict(pending, profile_id=None),
             dict(pending, response={'kind': 'execute', 'error': {'code': 'APP_REPORT_FAILED'}})]
    for status in ('answered', 'clarification', 'navigated', 'succeeded', 'failed',
                   'cancelled', 'interrupted', 'unavailable', 'stale', 'planned'):
        turns.append(dict(pending, status=status))
    assert _javascript_predicates(code, turns) == [False, False] + [True] * 11


def test_failed_and_interrupted_states_are_not_overridden_by_profile_or_error_inference():
    code = (STATIC / 'app.js').read_text()
    pending = dict(profile_id='captured-profile', status='failed', run_id=None,
                   response=None, error={'code': 'INTERACTIVE_PRESENTATION_UNAVAILABLE'})
    published = dict(pending, response={'kind': 'answer', 'status': 'unavailable',
                                     'text': 'The recorded answer.'}, error=None)
    turns = [
        pending,
        published,
        dict(pending, error=None),
        dict(pending, status='cancelled'),
        dict(pending, status='cancelled', error=None),
        dict(pending, error={'code': 'INTERACTIVE_APPLICATION_FAILED'}),
        dict(pending, status='cancelled', error={'code': 'INTERACTIVE_APPLICATION_FAILED'}),
        dict(pending, profile_id=None),
        dict(pending, status='cancelled', profile_id=None),
        dict(pending, status='interrupted'),
        dict(pending, run_id='run'),
    ]
    assert _javascript_predicates(code, turns) == [
        True, True, True, True, True, True, True, True, True, True, True,
    ]


def test_status_labels_distinguish_saved_work_without_claiming_an_absent_result():
    code = (STATIC / 'app.js').read_text()
    label = code[code.index('function statusLabel'):code.index('function evidenceValueNode')]
    result = _javascript_value('(() => {\n' + label + '''
      return [statusLabel(id => uiMessage("en", id), "finalizing", null, "accepted-revision"),
        statusLabel(id => uiMessage("en", id), "finalizing"), statusLabel(id => uiMessage("en", id), "finalizing", "execute", "accepted-revision"),
        statusLabel(id => uiMessage("en", id), "failed", "answer"), statusLabel(id => uiMessage("en", id), "failed", "answer", "accepted-revision")];
    })()''')
    assert result == [
        'Analysis completed. Preparing the results and explanation.',
        'Preparing response…', 'Saved progress requires recovery',
        'Answer unavailable', 'Answer unavailable',
    ]


def test_result_chrome_tracks_language_and_keeps_other_language_fallback():
    code = (STATIC / 'app.js').read_text()
    locale = code[code.index('const UI_CATALOG'):code.index('function preparationButton')]
    assert _javascript_value('(() => {' + locale + '''
      const heading = {dataset:{presentationText:"results.summary"}, textContent:"Summary"};
      const access = {dataset:{presentationLabel:"progress.stepProgress"}, label:"Step progress",
        getAttribute() {return this.label;}, setAttribute(_, text) {this.label = text;}};
      const appearance = {setAttribute(_, value) {this.label = value;}};
      const document = {body:{dataset:{mode:"research"}}, documentElement:{dataset:{theme:"dark"}},
        querySelectorAll(selector) {
          return selector === "[data-presentation-text]" ? [heading] : selector === "[data-presentation-label]" ? [access] : [];
        }};
      const element = id => id === "appearance" ? appearance : {setAttribute(){}};
      return ["zh", "en", "other", "zh"].map(language => {
        localizeChrome(language);
        return [heading.textContent, access.label, document.documentElement.lang, appearance.label];
      });
    })()''') == [
        ['结果摘要', '步骤进度', 'zh-CN', '切换到浅色外观'],
        ['Summary', 'Step progress', 'en', 'Switch to light appearance'],
        ['Summary', 'Step progress', 'en', 'Switch to light appearance'],
        ['结果摘要', '步骤进度', 'zh-CN', '切换到浅色外观'],
    ]


def _javascript_poll(turn, *, refresh_error=None, reopen=False, durable=True, title='Analysis'):
    """Run the production poll/control functions with a bounded DOM/HTTP transport.

    JavaScriptCore drains the async Promise jobs after evaluation. setTimeout is
    captured rather than run, so a pending response cannot finish by test timing.
    The Session endpoint supplies the independently authoritative accepted result.
    """
    code = (STATIC / 'app.js').read_text()
    constants = code[code.index('const POLL_INTERVAL_MS'):code.index('const element =')]
    predicates = code[code.index('function terminal'):code.index('function shortIdentity')]
    labels = code[code.index('function readableLabel'):code.index('function evidenceValueNode')]
    locale = code[code.index('const UI_CATALOG'):code.index('function preparationButton')]
    controls = code[code.index('function updateControls'):code.index('function mergeTurn')]
    polling = code[code.index('function stopPolling'):code.index('// Display choice only:')]
    polling += code[code.index('function revisionIsPresentable'):code.index('function displaySession')]
    polling += code[code.index('async function refreshCurrentSession'):code.index('async function openSession')]
    if reopen:
        polling += code[code.index('async function openSession'):code.index('function newTurnId')]
    session = dict(session_id='session', generation=1, turns=[turn], conversation_title='Analysis', active_revision_id=turn.get('revision_id'),
                   revisions=[dict(revision_id=turn['revision_id'], turn_id=turn['turn_id'])] if turn.get('revision_id') else [])
    setup = '''
      const result = {calls: [], errors: [], delays: [], displayed: [], merged: []};
      const dom = {};
      const element = id => dom[id] || (dom[id] = {
        children: [], options: [], dataset: {}, parentElement: {}, append() {}, classList: {toggle() {}}, setAttribute() {},
        replaceChildren() {}, querySelector() {return {append(){}};}, querySelectorAll() {return [];},
      });
      const document = {body:{dataset:{}}, documentElement:{dataset:{theme:"light"}},
        querySelectorAll() {return [];}, createElement() {return {append() {}, setAttribute() {}};}};
      const inlineActivity = element("inline-activity");
      const canAddScientificInput = () => true;
      const selectedResourceType = () => null;
      const clearTimeout = () => {};
      const setTimeout = (callback, delay) => {result.delays.push(delay); return "pending-timer";};
      const showError = error => {result.errors.push(error);};
      const saveConveniences = () => {};
      const readConveniences = () => ({});
      const renderHistory = () => {};
      const inputContext = () => {};
      const setComposerDraft = value => {element('utterance').value = value;};
      const sessionPath = () => "/session";
      const turnPath = () => "/turn";
      const revisionPath = () => "/revision";
      const readRequestedArtifacts = async () => undefined;
      const mergeTurn = turn => {result.merged.push(turn);};
      const displaySession = (view, preferred, addRecent, refreshOptions, read) => {
        state.session = view; result.displayed.push(view); result.read = read; updateControls();
      };
      element("retry-turn").hidden = true;
    '''
    setup += '\nconst turn = ' + json.dumps(turn) + ';'
    setup += '\nconst refreshed = ' + json.dumps(session) + ';'
    setup += '\nconst refreshError = ' + json.dumps(refresh_error) + ';'
    setup += '\nconst state = ' + json.dumps(dict(
        session=dict(session_id='session', conversation_title=title, turns=[], revisions=[]),
        models=[{}], activeTurn=None, submission=dict(body=dict(turn_id='turn')), epoch=1, pollEpoch=0, posting=False,
        attachments=[], resources=[], fastqMembers=[], epizooResources=[])) + ';'
    setup += 'state.durableTurnIds = new Set(' + json.dumps(['turn'] if durable else []) + ');\n'
    setup += '''
      state.scientificFiles = new Map();
      const api = async path => {
        result.calls.push(path);
        if (path === "/turn/status") return turn;
        if (path === "/revision") return {revision_id:turn.revision_id, result:turn.response};
        if (refreshError) throw refreshError;
        return refreshed;
      };
      result.dom = dom;
      result.state = state;
    '''
    invocation = 'openSession("session", "turn")' if reopen else 'watchTurn("session", "turn")'
    return _javascript_value('(() => {\n' + constants + predicates + labels + locale + controls + polling
                             + setup + '\n' + invocation + '; return result;})()')


def test_pending_poll_keeps_previous_revision_and_disables_submission():
    turn = dict(session_id='session', turn_id='turn', status='finalizing', revision_id='new-result',
                response=None, error=None, steps=[])
    pending = _javascript_poll(turn)
    assert pending['calls'] == ['/turn/status']
    assert pending['displayed'] == []
    assert pending['state']['activeTurn'] == turn and pending['state']['submission'] == {'body': {'turn_id': 'turn'}}
    assert pending['delays'] == [2000] and pending['errors'] == [None]
    assert pending['dom']['submit-turn']['disabled'] is True
    assert pending['dom']['cancel-turn']['hidden'] is True
    assert pending['dom']['retry-turn'].get('hidden') is not False
    assert 'Preparing' in pending['dom']['turn-status']['textContent']


def test_read_only_answer_poll_remains_pending_without_a_scientific_run():
    turn = dict(session_id='session', turn_id='turn', status='finalizing', revision_id=None,
                run_id=None, response=None, error=None, steps=[])
    result = _javascript_poll(turn)
    assert result['calls'] == ['/turn/status'] and result['delays'] == [2000]
    assert result['errors'] == [None] and result['dom']['submit-turn']['disabled'] is True
    assert result['dom']['turn-status']['textContent'] == 'Preparing response…'


def test_reopen_during_finalization_resumes_read_only_polling_without_submission():
    turn = dict(session_id='session', turn_id='turn', status='finalizing', revision_id='accepted-result',
                run_id='accepted-run', response=None, error=None, utterance='Explain this result.', steps=[])
    result = _javascript_poll(turn, reopen=True)
    assert result['calls'] == ['/session', '/turn/status'] and result['delays'] == [2000]
    assert result['state']['activeTurn'] == turn and result['state']['submission'] is None
    assert result['displayed'][0]['active_revision_id'] == 'accepted-result'
    assert result['dom']['submit-turn']['disabled'] is True
    assert all(error is None for error in result['errors'])


@pytest.mark.parametrize('status,error', [
    ('interrupted', 'INTERACTIVE_PROCESSING_INTERRUPTED'),
    ('unavailable', 'INTERACTIVE_PRESENTATION_UNAVAILABLE'),
    ('failed', 'INTERACTIVE_APPLICATION_FAILED'),
])
def test_terminal_errors_stop_polling_and_are_owned_by_the_turn(status, error):
    turn = dict(session_id='session', turn_id='turn', status=status, revision_id=None,
                response=None, error=dict(code=error, message='Recorded failure.'), steps=[])
    result = _javascript_poll(turn)
    assert result['errors'] == [None]
    assert result['displayed'][0]['turns'][0]['error'] == turn['error']
    assert result['delays'] == [] and result['state']['activeTurn'] is None
    assert result['state']['submission'] is None
    assert result['dom']['submit-turn']['disabled'] is False


def test_saved_response_and_artifacts_complete_exactly_without_pending_inference():
    shown = dict(kind='answer', text='The exact saved response.', artifacts=[
        dict(artifact_id='pinned-figure', png_sha256='a' * 64)])
    turn = dict(session_id='session', turn_id='turn', status='answered', revision_id='result',
                response=shown, error=None, steps=[])
    result = _javascript_poll(turn)
    assert result['calls'] == ['/turn/status', '/session', '/revision']
    assert result['merged'] == []
    assert result['displayed'][0]['turns'][0]['response'] == shown
    assert result['read']['revision']['result'] == shown
    assert result['state']['activeTurn'] is None and result['delays'] == []
    assert result['dom']['submit-turn']['disabled'] is False


def test_title_refresh_failure_does_not_stop_an_active_response_poll():
    turn = dict(session_id='session', turn_id='turn', status='finalizing', revision_id='result',
                response=None, error=None, steps=[])
    result = _javascript_poll(turn, title='', refresh_error=dict(code='RESPONSE_UNAVAILABLE', message='Retry reading Session.'))
    assert result['calls'] == ['/turn/status', '/session'] and result['delays'] == [2000]
    assert result['state']['activeTurn'] == turn
    assert result['errors'][-1]['code'] == 'RESPONSE_UNAVAILABLE'
    assert result['dom']['submit-turn']['disabled'] is True


def test_authoritative_interruption_offers_recovery_with_the_original_native_error():
    code = (STATIC / 'app.js').read_text()
    history = code[code.index('function renderHistory'):code.index('function updateControls')]
    condition = next(line.strip()[4:-3] for line in history.splitlines()
                     if line.strip().startswith('if (!retry && ((!turn.response &&'))
    turns = [
        dict(status='interrupted', response=None, error=dict(code='NATIVE_RUN_FAILED')),
        dict(status='cancelled', response=None, error=dict(code='RUN_CANCELLED')),
        dict(status='cancelled', response=dict(kind='execute'), error=dict(code='RUN_CANCELLED')),
        dict(status='finalizing', response=None, error=dict(code='NATIVE_RUN_FAILED')),
        dict(status='unavailable', response=None, error=dict(code='INTERACTIVE_PRESENTATION_UNAVAILABLE')),
        dict(status='finalizing', response=dict(kind='execute'), error=dict(code='APP_REPORT_FAILED')),
        dict(status='interrupted', response=None, error=dict(code='INTERACTIVE_PROCESSING_INTERRUPTED'), preparation_recheck=True),
    ]
    script = '(() => { return ' + json.dumps(turns) + '.map(turn => {const error=turn.error; const retry=turn.preparation_recheck; return Boolean(' + condition + ');});})()'
    assert _javascript_value(script) == [True, True, False, False, False, True, False]


class HierarchyPage(Page):
    def __init__(self, text):
        self.stack, self.ancestors = [], {}
        super().__init__(text)

    def handle_starttag(self, tag, attrs):
        super().handle_starttag(tag, attrs)
        attrs = dict(attrs)
        if 'id' in attrs:
            self.ancestors[attrs['id']] = tuple(a.get('id') for _, a in self.stack)
        if tag not in {'input', 'meta', 'link', 'img', 'br', 'hr'}:
            self.stack.append((tag, attrs))

    def handle_endtag(self, tag):
        for i in range(len(self.stack)-1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break


def test_results_and_conversation_are_independent_workspace_panels():
    page = HierarchyPage((STATIC / 'index.html').read_text())
    ids = [attrs['id'] for _, attrs in page.tags if 'id' in attrs]
    assert ids.index('scientific-details') < ids.index('conversation-history') < ids.index('turn-form')
    assert 'conversation-panel' in page.ancestors['conversation-history']
    assert 'conversation-panel' in page.ancestors['turn-form']
    assert 'conversation-panel' not in page.ancestors['scientific-details']
    assert 'research-layout' in page.ancestors['scientific-panel']
    details = next(attrs for tag, attrs in page.tags if attrs.get('id') == 'scientific-details')
    assert details['tabindex'] == '-1' and details['aria-labelledby'] == 'scientific-heading'
    css = (STATIC / 'styles.css').read_text()
    layouts = re.findall(r'\.research-layout\s*\{([^}]+)\}', css)
    assert any('--results-width: 58%' in rule and 'grid-template-columns: var(--results-width)' in rule for rule in layouts)
    assert '@media (max-width: 900px)' in css
    results_button = next(attrs for _, attrs in page.tags if attrs.get('id') == 'show-results')
    assert 'disabled' not in results_button and results_button['aria-controls'] == 'scientific-panel'
    assert '[data-panel="conversation"]' in css and '[data-panel="results"]' in css


def test_pane_choice_survives_empty_session_refresh_and_resets_for_a_new_session():
    code = (STATIC / 'app.js').read_text()
    navigation = code[code.index('function showWorkspacePanel'):code.index('function showResult(')]
    revisions = code[code.index('function renderRevisionHistory'):code.index('function clearArtifactView')]
    display = code[code.index('function revisionIsPresentable'):code.index('async function refreshCurrentSession')]
    actual = _javascript_value('(() => {' + navigation + revisions + display + """
      const nodes = {}, state = {}, snapshots = [];
      let focused = null;
      const element = id => nodes[id] ||= {
        dataset:{}, classList:{toggle() {}}, setAttribute(k,v) {this[k]=v;},
        replaceChildren() {}, focus() {focused=id;}
      };
      const refreshRequestOptions=()=>{}, rememberSession=()=>{}, restoreAttachments=()=>{},
        renderHistory=()=>{}, updateControls=()=>{}, localizeChrome=()=>{}, saveConveniences=()=>{},
        clearRevisionView=()=>{};
      function snapshot() {
        snapshots.push([element('research-layout').dataset.panel, element('show-results')['aria-pressed'],
          element('show-conversation')['aria-pressed'], element('result-navigation').hidden,
          element('result-choice').disabled]);
      }
      const first = {session_id:'first', revisions:[], turns:[]};
      displaySession(first);
      showWorkspacePanel('results', true);
      displaySession(first);
      snapshot();
      displaySession({...first, session_id:'new'});
      snapshot();
      return {snapshots, focused};
    })()""")
    assert actual['snapshots'] == [
        ['results', 'true', 'false', True, True],
        ['conversation', 'false', 'true', True, True],
    ]
    assert actual['focused'] == 'scientific-details'


@pytest.mark.parametrize('opened_session,expected_panel', [('saved', 'results'), (None, 'conversation')])
def test_pane_restore_requires_the_saved_session_but_accepts_an_empty_revision_history(opened_session, expected_panel):
    code = (STATIC / 'app.js').read_text()
    initialize = code[code.index('async function initialize()'):code.index('\ninitialize();')]
    actual = _javascript_value('(() => {' + initialize + """
      const result = {panel:'conversation'}, nodes = {}, state = {initializing:true};
      const element = id => nodes[id] ||= {replaceChildren() {}};
      const setComposerDraft = value => {element('utterance').value = value;};
      const document = {createElement() {return {};}};
      const readConveniences = () => ({sessionId:'saved', draft:'retained', workspacePanel:'results'});
      const api = async () => ({choices:[]});
      const loadResources=()=>{}, inputContext=()=>{}, renderModelChoices=()=>{},
        saveConveniences=()=>{}, updateControls=()=>{}, showError=error=>{result.error=String(error);};
      const openSession = async () => {state.session = OPENED ? {session_id:OPENED, revisions:[]} : null;};
      const showWorkspacePanel = panel => {result.panel = panel;};
      initialize().then(() => {result.draft = element('utterance').value;});
      return result;
    })()""".replace('OPENED', json.dumps(opened_session)))
    assert actual == {'panel': expected_panel, 'draft': 'retained'}


def test_technical_details_are_closed_and_primary_downloads_are_visible():
    page = HierarchyPage((STATIC / 'index.html').read_text())
    details = {attrs['id']: attrs for tag, attrs in page.tags if tag == 'details' and 'id' in attrs}
    assert 'open' not in details['result-methods']
    assert 'open' in details['artifact-panel']
    assert 'result-methods' in page.ancestors['result-operations']
    assert 'evidence-panel' in page.ancestors['evidence-download']
    assert 'result-methods' not in page.ancestors['evidence-panel']


def test_primary_downloads_keep_independent_branches_and_explicit_native_outputs():
    code=(STATIC/'app.js').read_text()
    supported=code[code.index('function supportedScientificFile'):code.index('function guardDownload')]
    primary=code[code.index('function primaryScientificFiles'):code.index('function loadRequestedArtifacts')]
    rows=[
        dict(handle='annotation',artifact_type='scientific_annotation',filename='annotated.h5ad'),
        dict(handle='pca',artifact_type='scientific_integrated',filename='integrated-embeddings.h5ad',source_step=dict(original_sha256='source1',run_id='run',step_id='pca',ancestors=[])),
        dict(handle='umap',artifact_type='scientific_integrated',filename='integrated-analysis.h5ad',source_step=dict(original_sha256='source1',run_id='run',step_id='umap',ancestors=['pca'])),
        dict(handle='other',artifact_type='scientific_integrated',filename='integrated-embeddings.h5ad',source_step=dict(original_sha256='source2')),
        dict(handle='native',artifact_type='scientific_native_result',filename='result.h5ad',source_step=dict(terminal=True,output_names=['native'])) ,
        dict(handle='intermediate',artifact_type='scientific_native_result',filename='result.h5ad',source_step=dict(terminal=False,output_names=['import'])) ,
        dict(handle='receipt',artifact_type='scientific_native_result',filename='native-receipt.json',source_step=dict(terminal=True,data_output=False)),
        dict(handle='rp',artifact_type='scientific_annotation_evidence',filename='native-rp.npz'),
    ]
    result=_javascript_value('(() => {'+supported+primary+'const rows='+json.dumps(rows)+';return [[...primaryScientificFiles(rows)], [...primaryScientificFiles(rows,["import"])],rows.length];})()')
    assert set(result[0])=={'annotation','umap','other','native'}
    assert 'intermediate' in result[1] and 'receipt' not in result[1]
    assert result[2]==len(rows)  # ranking never deletes or deduplicates source files.


def test_selected_input_label_and_result_details_use_existing_safe_read_paths():
    page = Page((STATIC / 'index.html').read_text())
    assert any(attrs.get('id') == 'selected-input-context' for _, attrs in page.tags)
    code = (STATIC / 'app.js').read_text()
    context = code[code.index('function inputContext()'):code.index('element("new-session")', code.index('function inputContext()'))]
    assert 'selectedOptions[0]' in context and 'choice.textContent' in context
    assert 'element("selected-input-context").textContent' in context
    assert 'inputContext();' in code
    button = code[code.index('result.className = "secondary view-result"'):code.index('buttons.append(result)')]
    assert 'result.textContent = wording("conversation.viewResultDetails")' in button
    assert 'loadRevision(targets.details)' in button
    assert 'showWorkspacePanel("results")' in button and 'details.focus' in button
    assert 'submitRequest(' not in button and 'postSubmission(' not in button
    assert 'execution_inputs' not in code and 'innerHTML' not in code


def test_header_keeps_navigation_without_global_settings():
    page = HierarchyPage((STATIC / 'index.html').read_text())
    assert 'advanced-controls' not in page.ancestors
    assert 'connection-state' not in page.ancestors
    for control in ('session-input', 'recent-sessions', 'clear-recent-sessions'):
        assert 'recent-menu' in page.ancestors[control]
    assert 'reopen-form' in page.ancestors['session-input']
    assert 'recent-by-id' in page.ancestors['reopen-form']
    attrs = {node['id']: node for _, node in page.tags if 'id' in node}
    assert attrs['recent-sessions']['role'] == 'menu'
    assert 'open' not in attrs['recent-by-id'] and 'recent-context' not in attrs
    assert attrs['result-choice']['data-selection-menu'] == attrs['native-history']['data-selection-menu'] == 'navigation'
    assert attrs['native-package']['data-selection-menu'] == attrs['native-function']['data-selection-menu'] == 'field'
    for control in ('model-choice', 'model-menu', 'new-session', 'appearance', 'language-toggle',
                    'language-menu', 'mode-native', 'mode-research'):
        assert 'global-toolbar' in page.ancestors[control]
        assert 'recent-menu' not in page.ancestors[control]
    assert 'research-only' not in attrs['appearance']['class'].split()
    assert attrs['language-toggle']['aria-controls'] == 'language-menu'
    assert attrs['language-toggle']['aria-expanded'] == 'false'
    assert attrs['language-toggle']['aria-haspopup'] == attrs['language-menu']['role'] == 'menu'
    assert attrs['language-menu']['aria-labelledby'] == 'language-toggle'
    assert attrs['model-choice']['aria-controls'] == 'model-menu'
    assert attrs['model-choice']['aria-expanded'] == 'false'
    assert attrs['model-choice']['aria-haspopup'] == attrs['model-menu']['role'] == 'menu'
    assert attrs['model-choice']['aria-labelledby'] == 'model-label model-value model-effort-value'
    assert attrs['model-menu']['aria-labelledby'] == 'model-label'
    assert attrs['mode-native']['aria-controls'] == 'native-workspace'
    assert attrs['mode-research']['aria-controls'] == 'research-layout'
    assert 'scientific-panel' in page.ancestors['scientific-details']


def test_composer_keeps_message_selected_files_and_transfer_state_outside_disclosures():
    page = HierarchyPage((STATIC / 'index.html').read_text())
    ids = [attrs['id'] for _, attrs in page.tags if 'id' in attrs]
    assert ids.index('selected-scientific-inputs') < ids.index('utterance') < ids.index('attachment-dialog')
    for identifier in ('utterance', 'selected-scientific-inputs'):
        assert 'turn-form' in page.ancestors[identifier]
        assert 'attachment-dialog' not in page.ancestors[identifier]
        assert 'scientific-input-settings' not in page.ancestors[identifier]
    assert 'uploaded-dialog' in page.ancestors['resource-choice']
    for identifier in ('upload-type', 'fastq-fields', 'upload-status', 'upload-progress'):
        assert 'attachment-dialog' in page.ancestors[identifier]
    assert 'scientific-input-settings' in page.ancestors['input-choice']


def test_history_restores_details_and_focus_by_exact_turn_and_action_identity():
    code = (STATIC / 'app.js').read_text()
    capture = code[code.index('function captureConversationUi'):code.index('function renderHistory')]
    assert 'details.closest(".turn").dataset.turnId' in capture
    assert 'focused.dataset.actionKey' in capture
    assert 'node.dataset.turnId === captured.focus.turnId' in capture
    assert 'node.dataset.actionKey === captured.focus.actionKey' in capture
    assert 'target.focus({ preventScroll: true })' in capture
    assert 'restoreConversationUi(history, captured)' in code
    history = code[code.index('function renderHistory'):code.index('function updateControls')]
    assert 'const liveHere = state.activeTurn?.turn_id === turn.turn_id && !terminal(turn)' in history
    assert 'if (!liveHere && (!response ||' in history
    assert 'checkpointText(turn)' in code[code.index('function renderTurnRecords'):code.index('async function createSession')]


@pytest.mark.parametrize('previous_active,viewed,active,offered,expected', [
    (None, None, 'one', ['one'], 'one'),
    ('one', 'one', 'two', ['one', 'two'], 'two'),
    ('two', 'one', 'three', ['one', 'two', 'three'], 'one'),
    ('two', 'two', 'two', ['one', 'two'], 'two'),
    ('two', 'one', 'two', ['one', 'two'], 'one'),
    ('two', 'removed', 'two', ['two'], 'two'),
    (None, None, None, [], None),
    (None, None, None, ['unactivated'], None),
    ('two', 'two', 'not-offered', ['two'], 'two'),
])
def test_result_display_follows_server_active_identity_without_discarding_preview(previous_active, viewed, active, offered, expected):
    code = (STATIC / 'app.js').read_text()
    function = code[code.index('function revisionIsPresentable'):code.index('function displaySession')]
    previous = dict(session_id='s', active_revision_id=previous_active)
    view = dict(session_id='s', active_revision_id=active,
                revisions=[dict(revision_id=name) for name in offered])
    script = ('(() => {' + function + 'return revisionToDisplay(' + json.dumps(previous) + ','
              + json.dumps(view) + ',' + json.dumps(viewed) + ');})()')
    assert _javascript_value(script) == expected


def test_result_display_does_not_carry_preview_into_another_session():
    code = (STATIC / 'app.js').read_text()
    function = code[code.index('function revisionIsPresentable'):code.index('function displaySession')]
    assert _javascript_value('(() => {' + function + "return revisionToDisplay({session_id:'old',active_revision_id:'two'}, {session_id:'new',active_revision_id:'two',revisions:[{revision_id:'one'},{revision_id:'two'}]}, 'one');})()") == 'two'


def test_answer_and_failed_turn_refresh_do_not_replace_same_revision_content():
    code = (STATIC / 'app.js').read_text()
    functions = code[code.index('function revisionIsPresentable'):code.index('async function refreshCurrentSession')]
    # Run the production refresh path with the same accepted revision and changed
    # conversation status. No tool or provider interface exists in this renderer.
    script = """(() => {
      const nodes = new Map(); const element = id => {if(!nodes.has(id)) nodes.set(id, {});return nodes.get(id)};
      const state = {session:{session_id:'s',active_revision_id:'one',generation:1},
        attachmentSession:'s',viewedRevisionId:'one',revision:{revision_id:'one'}};
      const loads=[];
      const loadRevision=id=>loads.push(id), clearRevisionView=()=>loads.push(null);
      const rememberSession=()=>{},renderHistory=()=>{},renderRevisionHistory=()=>{},renderRevisionContext=()=>{},renderResultNavigation=()=>{},updateControls=()=>{},refreshRequestOptions=()=>{},localizeChrome=()=>{};
      const shortIdentity=x=>x,resultLabel=x=>x,terminal=()=>true;
    """ + functions + """
      for(const status of ['answered','clarification','running','failed','cancelled']) {
        displaySession({session_id:'s',active_revision_id:'one',generation:1,
          turns:[{turn_id:'t',status}],revisions:[{revision_id:'one'}]});
      }
      return loads;
    })()"""
    assert _javascript_value(script) == []


def test_failure_without_run_does_not_claim_science_failed():
    code=(STATIC/'app.js').read_text()
    label=code[code.index('function statusLabel'):code.index('function evidenceValueNode')]
    assert _javascript_value('(() => {'+label+"""
      return [statusLabel(id => uiMessage('en', id), 'failed',null,null,null), statusLabel(id => uiMessage('en', id), 'failed','answer',null,null),
              statusLabel(id => uiMessage('en', id), 'failed',null,null,'run'),
              statusLabel(id => uiMessage('en', id), 'failed',null,null,'planning-run',[]),
              statusLabel(id => uiMessage('en', id), 'failed',null,null,'preflight-run',[{attempts:0}]),
              statusLabel(id => uiMessage('en', id), 'failed',null,null,'native-run',[{attempts:1}]),
              statusLabel(id => uiMessage('en', id), 'failed','answer','accepted','native-run',[{attempts:1}])];})()
""")==['Request failed before analysis started','Answer unavailable','Analysis failed',
        'Request failed before analysis started','Request failed before analysis started',
        'Analysis failed','Answer unavailable']


def _execution_progress_javascript(body):
    code = (STATIC / 'app.js').read_text()
    functions = code[code.index('function stepLabel'):code.index('function placeActivity')]
    labels = (code[code.index('function summaryLocaleKey'):code.index('function summaryFactLabel')]
              + code[code.index('function toolTitle'):code.index('function statusLabel')])
    script = """(() => {
      let now = 1000;
      const performance = {now: () => now};
      let scheduled = null, scheduledAt = null;
      const setTimeout = (fn, delay) => { scheduled = fn; scheduledAt = now + delay; return 1; };
      const clearTimeout = () => { scheduled = null; scheduledAt = null; };
      const document = {createElement(tag) {
        return {tag, isConnected:true, children:[], dataset:{}, attrs:{}, style:{setProperty(){}}, textContent:'',
          append(...items){this.children.push(...items)}, prepend(item){this.children.unshift(item)},
          replaceChildren(...items){this.children = items}, remove(){},
          setAttribute(k,v){this.attrs[k]=v}, getAttribute(k){return this.attrs[k]}};
      }};
    """ + labels + functions + body + "})()"
    return _javascript_value(script)


def test_compact_execution_duration_boundaries():
    assert _execution_progress_javascript("""
      return [0,18,59,60,132,3599,3600,3845,86399,86400,90000].map(formatExecutionDuration);
    """) == ['0s','18s','59s','1m 00s','2m 12s','59m 59s','1h 00m 00s',
              '1h 04m 05s','23h 59m 59s','1d 00h 00m','1d 01h 00m']


def test_measured_progress_rounds_without_rounding_up_to_completion():
    assert _execution_progress_javascript("""
      return [0, 35, 100, 19999, 20000, null].map(n => measuredProgress(n, 20000, "en"));
    """) == [
        dict(fraction=0, quantity='0/20000', percent='0.0%'),
        dict(fraction=35 / 20000, quantity='35/20000', percent='0.2%'),
        dict(fraction=100 / 20000, quantity='100/20000', percent='0.5%'),
        dict(fraction=19999 / 20000, quantity='19999/20000', percent='99.9%'),
        dict(fraction=1, quantity='20000/20000', percent='100.0%'),
        None,
    ]


def test_elapsed_clock_keeps_second_boundaries_through_quantized_polling():
    assert _execution_progress_javascript("""
      const panel = executionProgressPanel();
      const value = () => panel.children[0].children[2].textContent;
      const poll = (elapsed, key = "phase") => panel.updateProgress({elapsed, key, name:"Running"}, "en");
      const frames = [];
      poll(0);
      now = 1950; poll(1); frames.push([value(), scheduledAt]);
      now = 2000; scheduled(); frames.push([value(), scheduledAt]);
      now = 2950; poll(2); frames.push([value(), scheduledAt]);
      now = 3000; scheduled(); frames.push([value(), scheduledAt]);
      now = 3050; poll(1); frames.push([value(), scheduledAt]);
      now = 4000; scheduled(); frames.push([value(), scheduledAt]);
      now = 4200; poll(0, "next"); frames.push([value(), scheduledAt]);
      panel.updateProgress(null, "en"); frames.push(scheduledAt);
      return frames;
    """) == [['0s', 2000], ['1s', 3000], ['1s', 3000], ['2s', 4000],
            ['2s', 4000], ['3s', 5000], ['0s', 5200], None]


@pytest.mark.parametrize('status,phase,expected_name,percent,elapsed', [
    ('running', 'inference', 'Cell embedding extraction', '57.1%', '2s'),
    ('running', 'embedding_inference', 'Cell embedding extraction', '57.1%', '2s'),
    ('running', 'training', 'Cell embedding extraction', '57.1%', '5s'),
    ('running', 'saving_result', 'Cell embedding extraction', None, '5s'),
    ('running', None, 'Cell embedding extraction', None, '5s'),
    ('activated', None, None, None, None),
    ('failed', None, None, None, None),
    ('cancelled', None, None, None, None),
])
def test_scientific_execution_progress_displays_only_measured_percentage(status, phase, expected_name, percent, elapsed):
    step = dict(tool_name='extract_cell_embeddings', status='RUNNING', elapsed_seconds=5, attempts=1)
    if phase:
        key = 'training_progress' if phase == 'training' else 'inference_progress'
        step[key] = dict(phase=phase, completed=4, total=7, elapsed_seconds=5, inference_elapsed_seconds=2,
                         cells_per_second=2, updates=3, skipped=1)
    if status == 'failed':
        step['error_message'] = 'Native input rejected'
    value = _execution_progress_javascript('const section = stepProgress(' + json.dumps([step]) + ', ' +
        json.dumps(status) + """, true, "en");
        const details = section.children.at(-1);
        const progress = section.children.find(node => node.className === "execution-progress");
        const row = progress?.children[0], phase = progress?.children[1], measure = progress?.children[2];
        return {label: row?.children[0].textContent ?? null, elapsed: row?.children[2].textContent ?? null,
          phase: phase && !phase.hidden ? phase.textContent : null,
          percent: measure && !measure.hidden ? measure.children[1].textContent : null,
          operations: details.children[1].children.map(row => row.children[0].children[0].textContent),
          errors: section.children.at(-2).children.map(note => note.textContent)};
    """)
    assert value == dict(label=expected_name, elapsed=elapsed, percent=percent,
                         phase={'saving_result': 'Saving result', 'training': 'Training'}.get(phase),
                         operations=['Cell embedding extraction'],
                         errors=[])


@pytest.mark.parametrize('tool,phase,label', [
    ('impute_accessibility', 'signal_reconstruction', '可及性信号重建'),
    ('infer_reference_embeddings', 'pretrained_embeddings', '计算预训练模型嵌入'),
    ('infer_reference_embeddings', 'integrated_embeddings', '计算整合嵌入'),
    ('predict_cell_types', 'classification_inference', None),
    ('predict_osp_response', 'resting_embeddings', '提取静息或对照细胞表征'),
    ('predict_pt_response', 'conditional_response', '预测条件响应'),
    ('evaluate_cell_predictions', 'stimulated_embeddings', '提取实测刺激细胞表征'),
])
def test_inference_progress_preserves_counts_and_reports_the_native_phase(tool, phase, label):
    step = dict(tool_name=tool, status='RUNNING', elapsed_seconds=10, attempts=1, model_name='EpiAgent',
                inference_progress=dict(phase=phase, completed=104, total=2034,
                                        elapsed_seconds=10, inference_elapsed_seconds=8))
    value = _execution_progress_javascript('const step = ' + json.dumps(step) + ';' + """
      const [row, phase, measure] = stepProgress([step], 'running', true, 'zh-CN').children[0].children;
      return {name: row.children[0].textContent, quantity: row.children[1].textContent,
              phase: phase.hidden ? null : phase.textContent,
              percent: measure.children[1].textContent};
    """)
    assert value['name'].endswith(' · EpiAgent')
    assert value['phase'] == label and value['quantity'] == '104/2034' and value['percent'] == '5.1%'


@pytest.mark.parametrize('tool,phase,label', [
    ('train_pt_model', 'iterations_complete', '训练收尾中…'),
    ('predict_pt_response', 'prediction_summary', '正在汇总预测结果'),
])
def test_pt_finalization_replaces_counts_and_percentage(tool, phase, label):
    step = dict(tool_name=tool, status='RUNNING', attempts=1, model_name='EpiAgent',
                training_progress=dict(phase=phase, completed=20, total=20, elapsed_seconds=10))
    value = _execution_progress_javascript('const step = ' + json.dumps(step) + ';' + """
      const [row, phase, measure] = stepProgress([step], 'running', true, 'zh-CN').children[0].children;
      return [phase.textContent, !phase.hidden, row.children[1].hidden, measure.hidden];
    """)
    assert value == [label, True, True, True]


def test_workflow_percentage_counts_only_finished_operations_and_completion_keeps_order():
    value = _execution_progress_javascript("""
      const steps = ["SUCCEEDED","RUNNING","PENDING"].map((status, i) => ({
        status, function_name: ["pp.import_fragments","pp.select_features","tl.umap"][i], elapsed_seconds: 18}));
      const active = stepProgress(steps, "running", true, "en");
      const final = stepProgress(steps.map(s => ({...s,status:"SUCCEEDED"})), "succeeded", true, "en");
      const [row, , measure] = active.children[0].children;
      return {name:row.children[0].textContent, percent: measure.children[1].textContent,
         finalProgress:final.children.some(node => node.className === "execution-progress"),
         names:final.children.at(-1).children[1].children.map(item => item.children[0].children[0].textContent)};
    """)
    assert value == dict(name='Feature selection', percent='33.3%', finalProgress=False,
                         names=['Fragment import', 'Feature selection', 'UMAP embedding'])


def test_execution_titles_preserve_native_identity_across_all_catalogs():
    assert _execution_progress_javascript("""
      const scanpy = {tool_name:"run_scanpy", package_name:"scanpy", function_name:"pp.neighbors"};
      const snap = {tool_name:"run_snapatac2", package_name:"snapatac2", function_name:"snapatac2.pp.knn"};
      return Object.keys(UI_CATALOG).every(language =>
        stepLabel(scanpy, language) === uiMessage(language, "task.buildNeighborGraph") &&
        stepLabel(snap, language) === stepLabel(scanpy, language)
      ) && stepImplementation(scanpy) === "scanpy.pp.neighbors" &&
        stepImplementation(snap) === "snapatac2.pp.knn" &&
        stepLabel({function_name:"pp.future_function"}, "zh-CN") === "pp.future_function";
    """) is True


def test_registered_execution_operations_have_localized_scientific_labels():
    from agent.orchestration.registry import build_default_tool_registry

    registry = build_default_tool_registry()
    steps = []
    for tool in registry.names():
        spec = registry.get(tool)
        if spec.native_functions is None:
            steps.append(dict(tool_name=tool))
        else:
            steps.extend(dict(tool_name=tool, package_name=spec.native_functions.package, function_name=name)
                         for name, _ in spec.native_functions.functions)
    assert _execution_progress_javascript('const steps = ' + json.dumps(steps) + """;
      return steps.flatMap(step => Object.keys(UI_CATALOG).filter(language => {
        const name = stepLabel(step, language);
        return !name || name === step.function_name || name.endsWith(" · " + step.tool_name);
      }).map(language => [language, step.tool_name, step.function_name]));
    """) == []


def test_execution_list_hides_receipts_and_retains_explicit_plotting():
    assert _execution_progress_javascript("""
      const steps = [
        {tool_name:"subset_cells", package_name:"AnnData"},
        {tool_name:"run_scanpy", package_name:"scanpy", function_name:"pl.paga"},
        {tool_name:"deliver_scientific_figures", presentation_turn_id:"compute"},
        {tool_name:"visualize_scientific_results", presentation_turn_id:"recolor"},
      ];
      const section = stepProgress(steps, "activated", true, "zh-CN");
      return section.children.at(-1).children[1].children.map(item =>
        item.children[0].children.map(child => child.textContent));
    """) == [['细胞子集筛选', 'AnnData'], ['PAGA 骨架图绘制', 'scanpy.pl.paga'], ['科学结果可视化']]


def test_annotation_progress_uses_recorded_activity_and_child_counts():
    assert _execution_progress_javascript("""
      const progress = {level:2, completed_children:8, pending_branches:3,
        running:[{status:"RUNNING", function_name:"pp.knn"}],
        children:[{status:"SUCCEEDED", function_name:"pp.make_gene_matrix"}],
        current_function_name:"pp.knn", last_completed_function_name:"pp.make_gene_matrix"};
      return [annotationProgressText(progress, "zh-CN"),
        annotationProgressText({...progress,current_function_name:null}, "zh-CN")];
    """) == [
        dict(phase='第 2 层 · 正在运行：构建邻居图', counts='已完成 8 个子步骤 · 待处理 3 个分支'),
        dict(phase='第 2 层 · 最近完成：基因活性计算', counts='已完成 8 个子步骤 · 待处理 3 个分支'),
    ]


def test_workflow_overview_uses_the_accepted_summary_projection():
    code = (STATIC / 'app.js').read_text()
    renderer = code[code.index('function renderResultSelection'):code.index('function renderResultArtifacts')]
    assert 'state.revision.summary || []' in renderer
    assert 'summary_fields' not in renderer
    assert 'clustering_summary' not in renderer
    assert 'noFeatureMatrix' not in renderer


def test_gallery_downloads_and_conversation_use_the_existing_result_owners():
    code=(STATIC/'app.js').read_text()
    gallery=code[code.index('function resultFigureGallery'):code.index('function sequenceResultGallery')]
    assert 'Open figure & provenance' not in gallery
    assert 'download.href' not in gallery
    assert 'viewArtifact(' not in gallery
    assert 'figure-preview' not in gallery
    assert 'card.append(header, image)' in gallery
    assert 'figcaption' not in gallery and 'figure_id' not in gallery and 'technicalReport' not in gallery
    assert 'artifactInspectButton(sessionId, artifact, name, language)' in gallery
    conversation=code[code.index('function loadRequestedArtifacts'):code.index('function renderArtifacts')]
    assert 'message-artifacts' not in conversation and 'scientificFileGroups(' not in conversation
    history=code[code.index('function renderHistory'):code.index('function updateControls')]
    assert 'metadata.append(note)' in code[code.index('function renderTurnRecords'):code.index('async function createSession')]
    assert '(response || article).append(note)' not in history
    assert 'loadRevision(targets.details)' in history


def test_report_uses_a_primary_file_row_without_nested_list_or_preview_action():
    code=(STATIC/'app.js').read_text()
    renderer=code[code.index('function renderArtifacts'):code.index('async function viewArtifact')]
    assert 'Read technical report' not in renderer
    assert 'primary.append(resultFileNode(' in renderer
    assert 'artifact.download_filename' in renderer
    assert 'artifact.artifact_type === "analysis_figure"' in renderer
    row = code[code.index('function resultFileNode'):code.index('function scientificFileGroups')]
    assert 'row.className = "scientific-file"' in row
    assert 'guardDownload(download, language)' in row


def test_finite_choice_buttons_submit_question_and_option_identity_directly():
    source=(STATIC/'app.js').read_text()
    history=source[source.index('function renderHistory'):source.index('function updateControls')]
    assert 'option.requirement_id === question.requirement_id' in history
    assert 'button.type = "button"' in history
    assert 'submitRequest("", null,' in history
    assert 'submitRequest(option.label, null,' not in history
    assert '{question_turn_id: turn.turn_id, handle: option.handle}' in history
    submission=source[source.index('function submitRequest'):source.index('element("turn-form").addEventListener')]
    assert 'body.clarification_choice = Object.freeze(clarificationChoice)' in submission


def test_reopen_polls_conversation_without_blocking_on_metadata_only_runs():
    source = (STATIC/'app.js').read_text()
    constants = source[source.index('const TERMINAL_STATES'):source.index('const element =')]
    terminal = source[source.index('function terminal('):source.index('function checkpointText(')]
    reopen = source[source.index('async function openSession('):source.index('function newTurnId(')]
    script = '''
    const state={epoch:0,scientificFiles:new Map()};
    const nodes={};const element=id=>nodes[id]||(nodes[id]={value:''});
    const setComposerDraft=value=>{element('utterance').value=value;};
    const readConveniences=()=>({}),restoreModelConfiguration=()=>{};
    const stopPolling=()=>{},renderExecution=()=>{},showError=()=>{},saveConveniences=()=>{},updateControls=()=>{};
    let view,watched=[];
    const api=async()=>view,sessionPath=id=>id;
    const displaySession=value=>{state.session=value;};
    const watchTurn=(session,turn)=>watched.push(turn);
    ''' + constants + terminal + reopen + '''
    const result={};(async()=>{
      const metadata={turn_id:'native-only',run_id:'native-run',status:'running'};
      const continuation={turn_id:'continued',run_id:'accepted-run',status:'succeeded',revision_id:'accepted'};
      view={session_id:'session',turns:[metadata,continuation]};
      await openSession('session');
      const metadataOnly={active:state.activeTurn,watched:[...watched],history:state.session.turns};
      view={...view,turns:[{turn_id:'question',utterance:'Analyze these cells',status:'running'},metadata,continuation]};
      await openSession('session');
      const authored = state.activeTurn.turn_id;
      const answer = {turn_id:'answer',utterance:'',profile_id:'model',status:'running',run_id:'running-run'};
      view={...view,turns:[metadata,continuation,answer]};
      await openSession('session', 'continued');
      return {metadataOnly,authored,active:state.activeTurn.turn_id,watched};
    })().then(value=>Object.assign(result,value)).catch(error=>{result.error=String(error);});
    return result;
    '''
    # JavaScriptCore runs promise reactions before this evaluation completes.
    result = _javascript_value('(()=>{' + script + '})()')
    assert result['metadataOnly']['active'] is None
    assert result['metadataOnly']['watched'] == []
    assert result['metadataOnly']['history'][-1]['revision_id'] == 'accepted'
    assert result['authored'] == 'question' and result['active'] == 'answer'
    assert result['watched'] == ['question', 'answer']


def test_marker_activity_viewer_does_not_require_categorical_sources():
    code=(STATIC/'app.js').read_text()
    view=(code[code.index('function figureSourceUrl'):code.index('function inspectFigureButton')]
          + code[code.index('async function viewArtifact('):code.index('function readableLabel(')])
    script='''
    const state={epoch:0,artifactEpoch:0,revisionEpoch:0,session:{session_id:'session'},
      revision:{revision_id:'revision',artifacts:[]}};
    const nodes={};const element=id=>nodes[id]||(nodes[id]={hidden:true,textContent:'',dataset:{},scrollIntoView(){},showModal(){},focus(){},decode:async()=>{}});

    const showWorkspacePanel=()=>{},clearArtifactView=()=>{state.artifactEpoch++;};
    const readableLabel=x=>x,artifactPath=()=>'/accepted.png';
    const URL={createObjectURL:()=> 'blob:accepted'};
    const fetch=async()=>({ok:true,headers:{get:()=> 'image/png'},blob:async()=>({})});
    class ApiError extends Error {}
    '''+view+'''
    const result={};viewArtifact('session','revision',{handle:'accepted',artifact_type:'analysis_figure',
      figure:{kind:'marker_activity_umap',coordinate_reused:true,run_id:'run',
        step_ids:['annotation','umap'],sources:[{run_id:'run',step_id:'annotation'},{run_id:'run',step_id:'umap'}]}},
      'UMAP · marker activity')
      .then(()=>Object.assign(result,{errorHidden:element('artifact-view-error').hidden,
        title:element('artifact-title').textContent,
        imageVisible:!element('figure-content').hidden,description:element('figure-description').textContent,
        fullSize:element('figure-full-size').href,fullSizeVisible:!element('figure-full-size').hidden}));
    return result;
    '''
    result=_javascript_value('(()=>{'+script+'})()')
    assert result['errorHidden'] and result['imageVisible']
    assert result['title'] == 'UMAP · marker activity'
    assert result['description'] == ''
    assert result['fullSize'] == '/api/v1/accepted.png' and not result['fullSizeVisible']


def test_parameter_provenance_is_rendered_only_when_its_details_open():
    code=(STATIC/'app.js').read_text()
    show=code[code.index('function parameterDetails('):code.index('function parameterValue(')]
    script='''
    const state={},created=[],nodes={};let reads=0;
    class Node {
      constructor(tag){this.tag=tag;this.dataset={};this.children=[];this.listeners={};this.open=false;created.push(this);}
      append(...items){this.children.push(...items);} replaceChildren(...items){this.children=items;}
      setAttribute(){} addEventListener(event,fn){this.listeners[event]=fn;}
      get childElementCount(){return this.children.length;} showModal(){}
    }
    const document={createElement:tag=>new Node(tag)},element=id=>nodes[id]||(nodes[id]=new Node(id));
    const readableLabel=x=>x,selectOptions=()=>{},evidenceValueNode=value=>{reads++;return new Node('evidence');};
    '''+show+'''
    const recorded={features:Array.from({length:10000},(_,i)=>'peak-'+i)};
    showParameters({revisionId:'revision',steps:[{step_id:'umap',tool:'run_episcanpy',recorded,
      parameters:[{argument:'min_dist',value:.5,recorded:true,description:'Executed native parameter'}]}]});
    const closedReads=reads,group=created.find(node=>node.tag==='details');
    if (state.parameterEditor.rows.length) throw Error('Collapsed task created controls');
    if (!group.open) throw Error('Operations must open initially');group.listeners.toggle();
    const operation=group.children[1];if(operation.open) throw Error('Each operation must start collapsed');operation.open=true;operation.listeners.toggle();
    const details=created.find(node=>node.tag==='details' && node!==group && node!==operation);
    details.listeners.toggle();details.open=true;details.listeners.toggle();
    details.open=false;details.listeners.toggle();details.open=true;details.listeners.toggle();
    return {closedReads,openReads:reads,value:state.parameterEditor.rows[0].input.value,
      features:recorded.features.length,detailsChildren:details.childElementCount};
    '''
    result=_javascript_value('(()=>{'+script+'})()')
    assert result == {'closedReads':0,'openReads':1,'value':'0.5','features':10000,'detailsChildren':2}


def test_recent_conversation_title_uses_recorded_task_and_source():
    from types import SimpleNamespace as View
    from agent.application.interactive import _conversation_title
    first = View(utterance='Analyze the uploaded fragments.', submission={
        'attachments': [{'label': 'Sample fragments.tsv.gz'}]})
    state = View(interactions=[first], revisions=[])
    steps = [View(tool_name='run_snapatac2', function_name=name) for name in ('tl.leiden', 'tl.umap')]
    assert _conversation_title(View(interactions=[], revisions=[]), ()) is None
    assert _conversation_title(state, (View(steps=steps, revision_id=None),)) == first.utterance
    assert _conversation_title(state, (View(steps=steps, revision_id='accepted', attachments=()),)) == 'Sample fragments.tsv.gz · Clustering and UMAP'


def test_figure_inspection_preserves_its_source_on_failure_and_ignores_a_closed_read():
    code = (STATIC / 'app.js').read_text()
    viewer = code[code.index('async function openFigureViewer('):code.index('function readableLabel(')]
    script = '''
      const state = {epoch:1, artifactEpoch:0};
      const nodes = {};
      const element = id => nodes[id] ||= {dataset:{}, hidden:true, focus(){}, showModal(){}};
      const clearArtifactView = () => {
        state.artifactEpoch++;
        element('artifact-view-error').hidden = true;
        element('figure-content').hidden = true;
      };

      class ApiError extends Error {
        constructor(code, message) { super(message); this.code = code; }
      }
      const observed = {};
      let fetch = async () => ({ok:false, status:404,
        json:async () => ({error:{code:'ARTIFACT_UNAVAILABLE', message:'Missing saved file'}})});
    ''' + viewer + '''
      (async () => {
        await openFigureViewer('/exact/scientific-artifacts/handle', 'Stored plot', true);
        observed.failure = element('artifact-view-error').textContent;
        observed.failureVisible = !element('artifact-view-error').hidden;
        observed.source = element('figure-full-size').href;
        observed.action = element('figure-full-size').textContent;
        let release;
        fetch = () => new Promise(resolve => { release = resolve; });
        const pending = openFigureViewer('/other/artifacts/handle', 'Other plot');
        clearArtifactView();
        release({ok:true, headers:{get:()=>'image/png'}, blob:async()=>({})});
        await pending;
        observed.staleImage = element('figure-content').src || null;
        observed.staleError = !element('artifact-view-error').hidden;
      })();
      return observed;
    '''
    assert _javascript_value('(() => {' + script + '})()') == {
        'failure': 'ARTIFACT_UNAVAILABLE: Missing saved file', 'failureVisible': True,
        'source': '/exact/scientific-artifacts/handle', 'action': 'Download original PNG',
        'staleImage': None, 'staleError': False,
    }


def test_exact_transport_groups_and_reuse_in_step_details():
    assert _execution_progress_javascript("""
        const step = {tool_name:'train_osp_model', status:'RUNNING', attempts:1,
          training_progress:{phase:'preparing_ot', completed:1, total:2, elapsed_seconds:8},
          ot_summary:{ot_max_iterations:1, preparation:'reused',
            incomplete:{group:'Beta',source_cells:7,target_cells:8}}};
        const [progress, , details] = stepProgress([step], 'running', true, 'zh-CN').children;
        return [progress.children[0].children[1].textContent,
          details.children[1].children[0].children[1].textContent];
    """) == ['1/2', '未完成组 Beta（7 → 8） · 已复用零样本嵌入']


def test_step_details_render_only_projected_parameters_with_localized_labels():
    assert _execution_progress_javascript("""
        const step = {ot_summary:{ot_max_iterations:2000000}};
        return [stepDetails(step, 'en'), stepDetails({...step, parameter_summary:{
          'preparation.otMaxIterations':2000000, 'preparation.shuffle':false}}, 'zh-CN')];
    """) == ['', '每次精确最优传输的迭代上限 · 2000000 · 打乱训练样本顺序 · 否']


def test_step_parameter_projection_requires_exact_consumer_and_preserves_defaults():
    from types import SimpleNamespace as NS
    from agent.application.interactive import _step_parameters
    from agent.orchestration import build_default_tool_registry
    from agent.schemas import PlanStep
    registry = build_default_tool_registry()
    for tool, name, value, label in [
        ('evaluate_cell_predictions', 'ot_max_iterations', 2000000, 'preparation.otMaxIterations'),
        ('train_regulatory_sequence_model', 'shuffle', False, 'preparation.shuffle'),
    ]:
        args = {name: value}
        plan = NS(steps=[PlanStep(k, tool, args) for k in ('left', 'right')])
        run = NS(plan=plan, steps=[NS(step_id=s.step_id, resolved_arguments=dict(args), result=None)
                                  for s in plan.steps])
        i = NS(turn_id='t', utterance='', preparation=None, submission={},
               admitted=dict(inputs={}, arguments=[]))
        assert _step_parameters(run, registry, i, [i]) == {}
        i.admitted.update(inputs=args, arguments=[dict(tool=tool, argument=name, value=value,
                                                      origin='structured', step_id='right')])
        assert _step_parameters(run, registry, i, [i]) == {'right': {label: value}}
        assert all(s.resolved_arguments == {name: value} for s in run.steps)
    run.steps[0].result = dict(parameters=dict(parameter_selection=dict(
        parameter='resolution', origin='automatic', status='selected', selected_value=0.7)))
    assert _step_parameters(run, registry, None, ()) == {'left': {'clustering.selectedResolution': 0.7}}


def test_download_roles_keep_requested_and_combined_upstream_files():
    code = (STATIC / 'app.js').read_text()
    supported = code[code.index('function supportedScientificFile'):code.index('function guardDownload')]
    primary = code[code.index('function primaryScientificFiles'):code.index('function requestedArtifactKey')]
    rows = [
        dict(handle=handle, artifact_type=kind, filename='model.pth', source_step=dict(run_id=run_id),
             requested=handle == 'requested')
        for handle, run_id, kind in [('parent', 'a', 'scientific_model'), ('child', 'b', 'scientific_model'),
                                     ('requested', 'a', 'scientific_model'), ('combined', 'a', 'scientific_composition')]
    ]
    assert _javascript_value('(() => {' + supported + primary + 'const rows=' + json.dumps(rows)
        + ';return [...primaryScientificFiles(rows, [], "b")];})()') == ['child', 'requested', 'combined']
