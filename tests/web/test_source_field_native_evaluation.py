"""Source-qualified field selection reaches existing native scientific owners.

The data and semantic client are simulated. Registration, HTTP worker, role
binding, compiler, Leiden/evaluation and verification use production code.
"""
import json
from dataclasses import replace
from datetime import datetime, timezone
from threading import Event

import anndata as ad
from fastapi.testclient import TestClient
import pandas as pd
import pytest

pytestmark = pytest.mark.usefixtures("native_research_subprocess")

from agent.application import InteractiveAgentApplication, InteractiveBoundaryError
from agent.application.uploads import H5ADUploadAdmission
from agent.orchestration import ToolRegistry, build_default_tool_registry
from agent.providers import PlanningModelFactoryRegistry
from agent.tools import training_progress
from agent.web.app import create_app
from test_annotation_tissue_browser import serve
from test_parameter_editor_browser import eventually, firefox
from test_multi_input_scientific_roles import (
    LABEL, PROFILE, MultiInputModel, execute, multi_body, multi_input_harness,
    multi_input_work, upload_sources,
)


PHRASE = 'the supplied cell identities'
REQUEST = f'Cluster the analysis at resolution 0.7 and evaluate agreement with {PHRASE} in the other file.'


class SourceModel(MultiInputModel):
    def complete(self, *, prompt, response_schema):
        value = json.loads(prompt)
        if 'turn_schema_version' in value:
            self.calls.append(dict(value=value, prompt=prompt, schema=response_schema))
            decision = dict(kind='execute_plan', target='evaluate_cell_clustering',
                roles=[dict(tool='run_snapatac2', port='dataset', source='source.0')],
                arguments=[dict(tool='run_snapatac2', argument='kwargs',native_function='tl.leiden',members=[dict(name='resolution',kind='number',literal='0.7',evidence='resolution 0.7')]),
                    dict(tool='evaluate_cell_clustering', argument='label_key',
                    source='source.1', mode='offered', value=LABEL,
                    literal=PHRASE, evidence=PHRASE)])
            return json.dumps(dict(turn_schema_version=1, decision=decision), ensure_ascii=False)
        if 'output_selection_schema_version' in value:
            return json.dumps(dict(outputs=[dict(name='communities',step_id='clustering',output_key='matrix_path'),
                dict(name='evaluation',step_id='evaluation',output_key='report_path')]))
        return super().complete(prompt=prompt, response_schema=response_schema)


@pytest.mark.parametrize('wrong_order', [False, True])
def test_source_field_role_assertion_preserves_native_cell_axis_qualification(tmp_path, wrong_order):
    harness = multi_input_harness(tmp_path, content='wrong_cell_order' if wrong_order else None)
    def factory(profile):
        model = SourceModel(); harness.models.append(model); return model
    harness.service = InteractiveAgentApplication(harness.service._application.workspace_root,
        model_profiles=(PROFILE,), default_profile_id=PROFILE.profile_id,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':factory}),
        approved_source_roots=(harness.uploads.root,))
    harness.uploads = H5ADUploadAdmission(harness.service.resources, harness.uploads.root)
    with TestClient(create_app(harness.service, uploads=harness.uploads)) as client:
        records = upload_sources(client, harness)
        with multi_input_work() as calls:
            result = execute(client, multi_body([record['resource_id'] for record in records], utterance=REQUEST))
        state = harness.service._application.sessions.load('session')
        interaction, = state.interactions
        roles = {(row['tool'],row['port']):row['source'] for row in interaction.admitted['roles']}
        assert roles == {('run_snapatac2','dataset'):'source.0',
                         ('evaluate_cell_clustering','ground_truth_dataset'):'source.1'}
        field, = [row for row in interaction.admitted['arguments'] if row['argument'] == 'label_key']
        assert field['mode'] == 'offered'
        assert interaction.admitted['inputs']['label_key'] == LABEL and LABEL not in REQUEST
        assert calls['interpreter'] == calls['planner'] == calls['compiler'] == 1
        assert calls['production.epizoo'] == calls['production.neighbors'] == 0
        assert calls['production.leiden'] == 1
        run = harness.service._application.run_store.load(result['run_id'])
        if wrong_order:
            assert result['status'] == 'failed' and not state.revisions
            assert calls['production.evaluation'] == calls['source.evaluation'] == 1
            assert calls['verification.evaluation'] == 0
            assert any(error.code == 'INVALID_ARGUMENT' and error.tool_name == 'evaluate_cell_clustering'
                       for error in run.errors)
        else:
            assert result['status'] == 'succeeded' and len(state.revisions) == 1, result
            assert calls['production.evaluation'] == 1
            assert all(step.verification.passed for step in run.steps)
            for name, parameter in (('communities','kwargs'),('evaluation','label_key')):
                summary = harness.service.evidence('session',result['revision_id'],name)
                assert summary.status == 'available', summary
                provenance, = [fact for fact in summary.facts if fact.field == 'explicit_user_parameters']
                assert provenance.value['parameters'][parameter] == 'explicit_user_instruction'
        public = harness.models[0].calls[0]['value']['dialogue']
        assert LABEL in public['source_fields'][1]['fields']
        assert LABEL not in public['source_fields'][0]['fields']


@pytest.mark.parametrize('single,theme,width', [
    pytest.param(False, 'light', 1440, id='selection-desktop-light'),
    pytest.param(False, 'dark', 500, id='selection-mobile-dark'),
    pytest.param(True, 'light', 1440, id='confirmation-desktop-light'),
    pytest.param(True, 'dark', 1440, id='confirmation-desktop-dark'),
    pytest.param(True, 'light', 500, id='confirmation-mobile-light'),
    pytest.param(True, 'dark', 500, id='confirmation-mobile-dark'),
])
def test_firefox_reference_choice_uses_exact_field_in_shared_h5ad(tmp_path, firefox, monkeypatch, single, theme, width):
    field = 'obs.细胞类型 Δ (reference)!'
    predicted_field = 'External clustering (α)'
    path = tmp_path / 'clustered.h5ad'
    data = ad.AnnData(obs=pd.DataFrame({
        predicted_field: ['a', 'a', 'b', 'b', 'c', 'c'],
        field: ['x', 'x', 'x', 'y', 'y', 'z'],
        **({} if single else {'donor': ['p', 'q', 'p', 'q', 'p', 'q']}),
    }, index=[f'cell-{i}' for i in range(6)]))
    data.write_h5ad(path)

    class BrowserModel:
        model_id = PROFILE.model_id

        def complete(self, *, prompt, response_schema):
            value = json.loads(prompt)
            if 'turn_schema_version' in value:
                return json.dumps(dict(turn_schema_version=1, language='zh-CN',
                    decision=dict(kind='execute_plan', target='evaluate_cell_clustering', roles=[], arguments=[])))
            if 'output_selection_schema_version' in value:
                return json.dumps(dict(outputs=[dict(name='evaluation', step_id='score', output_key='report_path')]))
            sources = [dict(target=port, source=dict(kind='input', input=argument))
                       for port, argument in (('analysis', 'analysis_path'), ('ground_truth_dataset', 'reference_h5ad_path'),
                                              ('cluster_key', 'cluster_key'))]
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[
                dict(step_id='score', tool='evaluate_cell_clustering', sources=sources, control_dependencies=[])])))

    started, release, advance = Event(), Event(), Event()
    registry = build_default_tool_registry()
    evaluation = registry.get('evaluate_cell_clustering')

    def evaluate(**kwargs):
        started.set()
        assert release.wait(45)
        return evaluation.function(**kwargs)

    # Expose a bounded observation through the same StepView field as EpiAgent.
    def progress(run, step):
        if run.lifecycle_status.value == 'RUNNING' and step.status.value == 'RUNNING':
            elapsed = int((datetime.now(timezone.utc) - datetime.fromisoformat(step.started_at)).total_seconds())
            return dict(inference_progress=dict(phase='inference', elapsed_seconds=19 + elapsed,
                                                completed=2 if advance.is_set() else 1, total=4))
        return {}

    monkeypatch.setattr(training_progress, 'step_fields', progress)
    app = InteractiveAgentApplication(tmp_path / 'workspace', model_profiles=(PROFILE,),
        default_profile_id=PROFILE.profile_id, approved_source_roots=(tmp_path,),
        registry=ToolRegistry(tuple(replace(evaluation, function=evaluate) if name == evaluation.name
                                   else registry.get(name) for name in registry.names())),
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: BrowserModel()}))
    app.create_session('session')
    question = app.submit_turn('session', 'question', '请比较聚类和参考注释。',
        expected_generation=0, execution_inputs=dict(analysis_path=str(path), reference_h5ad_path=str(path),
                                                     cluster_key=predicted_field))
    assert question.status == 'clarification', question.to_dict()
    assert {choice['value'] for choice in question.clarification_choices} == ({field} if single else {field, 'donor'})
    selected = next(choice for choice in question.clarification_choices if choice.get('value') == field)
    assert selected['label'] == 'obs.' + field
    assert selected['field_presentation']['count'] == 3
    article = 'article[data-turn-id="question"]'
    prompt_text = article + ' .assistant .message-text'
    button = article + f' button[data-handle="{selected["handle"]}"]'
    script = lambda code, *args: firefox.request('POST', firefox.path + '/execute/sync', dict(script=code, args=args))
    browser_text = lambda selector: firefox.request('GET', firefox.element(selector) + '/text')
    attempted, continue_submission = Event(), Event()
    submissions = []
    submit = app.submit_turn

    def submit_choice(session_id, turn_id, *args, **kwargs):
        submissions.append(turn_id)
        if len(submissions) == 1:
            attempted.set()
            assert continue_submission.wait(10)
            if not single:
                raise InteractiveBoundaryError('INTERACTIVE_TURN_CONFLICT')
        return submit(session_id, turn_id, *args, **kwargs)

    monkeypatch.setattr(app, 'submit_turn', submit_choice)
    with serve(app) as port:
        firefox.request('POST', firefox.path + '/window/rect', dict(width=width, height=900))
        firefox.request('POST', firefox.path + '/url', dict(url=f'http://127.0.0.1:{port}/'))
        eventually(lambda: firefox.request('GET', firefox.element('#submit-turn') + '/enabled'))
        if theme == 'dark':
            firefox.click('#appearance')
        assert script("return document.documentElement.dataset.theme") == theme
        assert script("return innerWidth") == width
        firefox.click('.conversation-navigation summary')
        script("document.getElementById('session-input').value = 'session'; document.getElementById('reopen-form').requestSubmit();")
        eventually(lambda: '参考注释字段' in browser_text(prompt_text))
        script("document.querySelector('.conversation-navigation').open = false;")
        eventually(lambda: script("return getComputedStyle(document.querySelector('.recent-content')).visibility === 'hidden';"))
        if single:
            assert question.preparation_question['mode'] == 'confirm'
            assert field in script("return document.querySelector(arguments[0]).getAttribute('aria-label')", button)
            assert browser_text(button + ' > span:first-child') == '确认并继续'
            assert field in browser_text(prompt_text)
            assert script("""const actions = document.querySelector('.clarification-actions');
              const group = actions.parentElement;
              const prompt = group.querySelector('.message-text').getBoundingClientRect();
              const correct = group.querySelector('fieldset > .secondary').getBoundingClientRect();
              return actions.childElementCount === 1 && actions.firstElementChild.matches('.clarification-confirm')
                && !group.querySelector('input[type=checkbox]') && prompt.right < correct.left
                && Math.abs(prompt.top + prompt.height / 2 - correct.top - correct.height / 2) < 1
                && actions.getBoundingClientRect().top > Math.max(prompt.bottom, correct.bottom);""")
        else:
            assert browser_text(button + ' > span:first-child') == field
            assert browser_text(button + ' .clarification-value') == '3 个类别'
            assert script("""const list = document.querySelector('.clarification-list');
                const [first, divider, second] = list.children;
                const [a, line, b] = [...list.children].map(node => node.getBoundingClientRect());
                return list.children.length === 3 && divider.tagName === 'HR' && divider.ariaHidden === 'true'
                  && line.height === 1 && a.bottom <= line.top && line.bottom <= b.top && line.width > 0
                  && getComputedStyle(divider).borderRadius === '0px'
                  && [first, second].every(row => {
                    const style = getComputedStyle(row);
                    return !row.querySelector('svg,img') && style.borderTopWidth === '0px' && style.boxShadow === 'none'
                      && style.backgroundColor === 'rgba(0, 0, 0, 0)' && style.fontWeight === '400';
                  });""")
        firefox.screenshot(tmp_path / 'automatic-zh.png')
        firefox.click('#language-toggle')
        firefox.click('#language-menu [value="en"]')
        assert 'reference annotation field' in browser_text(prompt_text)
        if single:
            assert browser_text(button + ' > span:first-child') == 'Confirm and continue'
        else:
            assert browser_text(button + ' > span:first-child') == field
            assert browser_text(button + ' .clarification-value') == 'Categories · 3'
        firefox.screenshot(tmp_path / 'manual-en.png')
        if not single:
            firefox.type(button, '\ue004')
            firefox.request('POST', firefox.path + '/actions', dict(actions=[
                dict(type='key', id='keyboard', actions=[
                    dict(type='keyDown', value='\ue008'), dict(type='keyDown', value='\ue004'),
                    dict(type='keyUp', value='\ue004'), dict(type='keyUp', value='\ue008'),
                ]),
            ]))
            assert script("""const row = document.querySelector(arguments[0]);
                const style = getComputedStyle(row);
                return row === document.activeElement && row.matches(':focus-visible')
                  && style.borderRadius === '6px' && style.outlineStyle === 'solid';""", button)
            firefox.screenshot(tmp_path / 'focus.png')
        script("""const row = window.choiceButton = document.querySelector(arguments[0]);
          window.choiceStates = [];
          new MutationObserver(records => choiceStates.push(...records.map(record => record.attributeName)))
            .observe(row, {attributes: true, attributeFilter: ['aria-current']});""", button)
        if single:
            center = script("""const button = document.querySelector(arguments[0]);
                const send = document.querySelector('#submit-turn');
                const bounds = button.getBoundingClientRect();
                const group = button.parentElement.getBoundingClientRect();
                const label = button.firstElementChild.getBoundingClientRect();
                const style = getComputedStyle(button), primary = getComputedStyle(send);
                if (button.parentElement.classList.contains('clarification-list') || button.querySelector('svg,img')
                    || !['backgroundColor', 'color', 'borderTopWidth', 'borderRadius', 'paddingInlineStart', 'fontWeight']
                        .every(property => style[property] === primary[property])
                    || bounds.left !== group.left || bounds.width >= group.width
                    || Math.abs(bounds.width - label.width - 2 * (parseFloat(style.paddingLeft) + parseFloat(style.borderLeftWidth))) > 1
                    || bounds.height !== parseFloat(style.minHeight) || style.minHeight !== primary.minHeight) return null;
                return [Math.round(bounds.x + bounds.width / 2), Math.round(bounds.y + bounds.height / 2)];""", button)
            assert center is not None, 'Confirmation should match the primary button style and fit its label'
            x, y = center
            move = dict(type='pointerMove', x=x, y=y, duration=0)
            if width == 500:
                firefox.request('POST', firefox.path + '/actions', dict(actions=[
                    dict(type='pointer', id='finger', parameters=dict(pointerType='touch'), actions=[
                        move, dict(type='pointerDown', button=0), dict(type='pointerUp', button=0),
                    ]),
                ]))
            else:
                firefox.request('POST', firefox.path + '/actions', dict(actions=[
                    dict(type='pointer', id='mouse', actions=[move]),
                ]))
                eventually(lambda: script("""const button = document.querySelector(arguments[0]);
                    return button.matches(':hover') && getComputedStyle(button).backgroundColor
                        === getComputedStyle(document.querySelector('#appearance')).color;""", button))
                firefox.screenshot(tmp_path / 'hover.png')
                if theme == 'light':
                    script("document.querySelector(arguments[0]).focus();", button)
                    firefox.request('POST', firefox.path + '/actions', dict(actions=[
                        dict(type='key', id='keyboard', actions=[
                            dict(type='keyDown', value='\ue008'), dict(type='keyDown', value='\ue004'),
                            dict(type='keyUp', value='\ue004'), dict(type='keyUp', value='\ue008'),
                            dict(type='keyDown', value='\ue004'), dict(type='keyUp', value='\ue004'),
                        ]),
                    ]))
                    assert script("""const button = document.querySelector(arguments[0]);
                        return button === document.activeElement && button.matches(':focus-visible')
                          && getComputedStyle(button).outlineStyle === 'solid';""", button)
                    firefox.screenshot(tmp_path / 'focus.png')
                    firefox.type(button, '\ue007')
                else:
                    firefox.click(button)
        else:
            firefox.click(button)
        try:
            assert attempted.wait(10)
            assert field == browser_text('article[data-local-submission] .user .message-text')
            assert len(app.reopen_session('session').turns) == 1
            assert script("""const history = document.querySelector('#conversation-history');
              const users = history.querySelectorAll('[data-local-submission] .user');
              window.sentUser = users[0];
              choiceButton.click();
              return users.length === 1 && choiceButton.closest('.clarification-choices').hidden
                && choiceButton.getClientRects().length === 0 && choiceStates.length === 0
                && history.scrollHeight - history.scrollTop - history.clientHeight <= 1;""")
            assert len(submissions) == 1
            firefox.screenshot(tmp_path / 'before-answer-capture.png')
        finally:
            continue_submission.set()
        if not single:
            eventually(lambda: browser_text('#client-error'))
            eventually(lambda: script("""const row = document.querySelector(arguments[0]);
              return row && !row.disabled && !row.closest('.clarification-choices').hidden && !sentUser.isConnected;""", button))
            firefox.click(button)
            script("window.sentUser = document.querySelector('article:has(#inline-activity) .user');")
        try:
            assert started.wait(10)
            progress_bar = '#inline-activity [role="progressbar"]'
            eventually(lambda: script("return document.querySelector(arguments[0])?.getAttribute('aria-valuenow')", progress_bar) == '25')
            firefox.screenshot(tmp_path / 'executing.png')
            eventually(lambda: script("return !document.querySelector(arguments[0])", button), timeout=5)
            assert field == browser_text('article:has(#inline-activity) .user .message-text')
            assert script("return sentUser === document.querySelector('article:has(#inline-activity) .user');")
            if not single:
                firefox.request('POST', firefox.path + '/refresh', {})
                eventually(lambda: 'Analysis in progress' == browser_text('#turn-status'), timeout=5)
                firefox.screenshot(tmp_path / 'reloaded.png')
                assert script("return document.querySelector(arguments[0])?.getAttribute('aria-valuenow')", progress_bar) == '25'
                assert firefox.request('GET', firefox.element('#cancel-turn') + '/enabled')
                assert script("return parseInt(document.querySelector('.execution-duration').textContent)") >= 19
                firefox.click('#new-session')
                eventually(lambda: script("return document.getElementById('session-input').value") != 'session')
                firefox.click('#recent-toggle')
                firefox.click('#recent-sessions [value="session"]')
                eventually(lambda: script("return document.querySelector(arguments[0])?.getAttribute('aria-valuenow')", progress_bar) == '25')
                advance.set()
                eventually(lambda: script("return document.querySelector(arguments[0])?.getAttribute('aria-valuenow')", progress_bar) == '50')
                firefox.screenshot(tmp_path / 'reopened.png')
        finally:
            release.set()
        assert len(submissions) == (1 if single else 2)
        sessions = app._application.sessions
        state = eventually(lambda: (state if (state := sessions.load('session')).turns else None))
        run = eventually(lambda: app._application.run_store.load(state.turns[-1].run_id))
        run = eventually(lambda: (state if (state := app._application.run_store.load(run.run_id))
                                   .lifecycle_status.value in ('SUCCEEDED', 'FAILED') else None))
        assert run.lifecycle_status.value == 'SUCCEEDED', run.to_dict()
        step, = run.steps
        assert step.verification.passed
        assert step.resolved_arguments['label_key'] == field
        assert step.resolved_arguments['cluster_key'] == predicted_field
        assert step.resolved_arguments['analysis_path'] == step.resolved_arguments['reference_h5ad_path'] == str(path)
        assert sessions.load('session').interactions[0].presentation['text'] == question.response.text
