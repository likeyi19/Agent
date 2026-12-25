"""HTTP selection and parameter transport share ordinary immutable submissions."""
from pathlib import Path
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

import helpers
from helpers import submission, wait_turn
from test_h5ad_composition_api import web_composition
from test_upload_api import attach


def test_catalog_and_source_options_are_read_only(tmp_path):
    backend, uploads, app = web_composition(tmp_path)
    with TestClient(app) as client:
        client.post('/api/v1/sessions', json={'session_id': 'session'})
        record = attach(client, backend.source.read_bytes()).json()
        view = client.get('/api/v1/parameters?tool=run_snapatac2').json()
        assert any(row['tool'] == 'run_snapatac2' for row in view['tools'])
        function = client.get('/api/v1/parameters?tool=run_scanpy&function=pp.scale')
        assert function.status_code == 200, function.text
        assert 'zero_center' in {row['argument'] for row in function.json()['tools'][0]['kwargs']}
        assert client.get('/api/v1/parameters?tool=run_scanpy&function=unknown').status_code == 400
        offered = client.get('/api/v1/sessions/session/interaction-options', params={'resource_ids': record['resource_id']})
        assert offered.status_code == 200, offered.text
        assert offered.json()['sources'][0]['label'] == record['label']
        assert offered.json()['slots'] == [dict(source='source.'+record['resource_id'], values=['X'])]
        assert not backend.models and not backend.science_calls
        assert str(tmp_path) not in function.text and str(tmp_path) not in offered.text


def test_exact_accepted_result_identity_reaches_existing_input_results(tmp_path, monkeypatch):
    original = helpers.ScriptedModel.complete
    def choose(self, *, prompt, response_schema):
        public = json.loads(prompt)
        if selected := public.get('dialogue', {}).get('selected_input_results'):
            assert public['utterance'] == 'Inspect this accepted result.'
            return json.dumps(dict(turn_schema_version=1, language='en', decision=dict(
                kind='execute_plan', target='inspect_scATAC', candidates=['inspect_scATAC'],
                input_files=[], input_results=selected)))
        return original(self, prompt=prompt, response_schema=response_schema)
    monkeypatch.setattr(helpers.ScriptedModel, 'complete', choose)
    backend, uploads, app = web_composition(tmp_path)
    with TestClient(app) as client:
        record = attach(client, backend.source.read_bytes()).json()
        client.post('/api/v1/sessions', json={'session_id': 'session'})
        body = submission(resource_id=record['resource_id'], input_set_id='mouse')
        client.post('/api/v1/sessions/session/turns', json=body)
        first = wait_turn(client)
        assert first['status'] == 'succeeded', first
        options = client.get('/api/v1/sessions/session/interaction-options')
        assert options.status_code == 200, options.text
        selected, = options.json()['results']
        assert selected['identity']['object_id'] == selected['object_id']
        follow = dict(turn_id='reuse', expected_generation=1, utterance='Inspect this accepted result.',
            selected_results=[selected['identity']])
        # The fake planner cannot inspect an inspection scalar. Withhold its
        # execution; admission still must retain the exact selected operand.
        client.post('/api/v1/sessions/session/turns', json=follow)
        result = wait_turn(client, 'reuse')
        assert result['submitted_references'] == [selected['reference']]
        state = backend.service._application.sessions.load('session')
        assert state.interactions[-1].admitted['input_results']
        handle = state.interactions[-1].admitted['input_results'][0]
        from agent.application.turn_context import result_groups
        assert 'results' not in state.interactions[-1].snapshot['dialogue']
        rows = result_groups(state.interactions[-1].snapshot, state)
        assert selected['object_id'] == handle and any(row['handle'] == handle for row in rows)
        assert state.revisions[0].revision_id == selected['reference']['revision_id']


def test_model_reference_uses_the_published_filename_and_selected_revision(tmp_path, monkeypatch):
    from agent.application import turn_context

    digest = 'a' * 64
    locator = SimpleNamespace(run_id='published', step_id='train', name='trained_model', accepted_step_sha256=digest, output_key='manifest_path')
    port = SimpleNamespace(publication_output_field='model_path', members=[SimpleNamespace(field_name='manifest_path')])
    registry = {'train': SimpleNamespace(collection_members=lambda result:(),semantic_planning=SimpleNamespace(producer_ports=[port]))}
    sessions = SimpleNamespace(_application=SimpleNamespace(registry=registry))
    step = SimpleNamespace(tool_name='train',
                           result={'manifest_path': str(tmp_path / 'manifest.json'), 'model_path': str(tmp_path / 'model.pth')})
    monkeypatch.setattr(turn_context, 'stored_step', lambda sessions, selected: step)
    state = SimpleNamespace(active_revision_id='newest', results=[
        SimpleNamespace(run_id='published', revision_id='original', turn_id='train', outputs=[locator]),
        SimpleNamespace(revision_id='newest', turn_id='followup', outputs=[locator]),
    ], interactions=[SimpleNamespace(turn_id='train', language_source='authored', language='zh-CN'),
                     SimpleNamespace(turn_id='followup', language_source='authored', language='en')])
    identity = dict(revision_id='original', output_name='trained_model', accepted_step_sha256=digest)
    assert turn_context.result_reference(sessions, state, identity) == dict(
        revision_id='original', revision_number=1, output_name='trained_model', label='model.pth', language='zh-CN')


def test_parameter_payload_validates_before_any_model_call(tmp_path):
    backend, _, app = web_composition(tmp_path)
    with TestClient(app) as client:
        client.post('/api/v1/sessions', json={'session_id': 'session'})
        for override in [dict(tool='made_up', argument='value', value=1),
                         dict(tool='run_scanpy', argument='kwargs', value={'foreign_name': 2}, native_function='pp.scale')]:
            body = dict(turn_id='invalid', expected_generation=0, utterance='Run selected method.', parameter_overrides=[override])
            response = client.post('/api/v1/sessions/session/turns', json=body)
            assert response.status_code == 400, response.text
        response = client.post('/api/v1/sessions/session/turns', json=dict(turn_id='no-objective',
            expected_generation=0, utterance='', parameter_overrides=[dict(tool='run_scanpy',
            argument='kwargs', native_function='pp.scale', value={'max_value':2})]))
        assert response.status_code == 400
        assert not backend.models and not backend.science_calls


def test_known_clarification_uses_no_language_generation(tmp_path, monkeypatch):
    original = helpers.ScriptedModel
    class NoClarificationRewrite(original):
        def complete(self, *, prompt, response_schema):
            value = json.loads(prompt)
            assert 'clarification' not in value, 'Deterministic question called the language model'
            return super().complete(prompt=prompt, response_schema=response_schema)
    monkeypatch.setattr(helpers, 'ScriptedModel', NoClarificationRewrite)
    backend, _, app = web_composition(tmp_path)
    with TestClient(app) as client:
        client.post('/api/v1/sessions', json={'session_id': 'session'})
        client.post('/api/v1/sessions/session/turns', json=dict(turn_id='question', expected_generation=0,
            utterance='clarify parameter'))
        question = wait_turn(client, 'question')
        assert question['status'] == 'clarification'
        assert sum('turn_schema_version' in c for m in backend.models for c in m.calls) == 1
        assert not backend.science_calls


def test_global_parameter_editor_removed_and_candidate_click_is_structured():
    root = Path(__file__).resolve().parents[2] / 'src/agent/web/static'
    html = (root / 'index.html').read_text()
    js = (root / 'app.js').read_text()
    assert 'id="parameter-panel"' not in html
    assert 'id="configure-native"' not in html
    assert 'id="parameter-dialog"' in html
    assert 'parameter_overrides: overrides' in js
    assert 'Apply the selected parameters.' not in js
    assert 'body.candidate_selection = Object.freeze(candidateSelection)' in js
    assert 'Run option ${candidate.option}' not in js
    assert 'origin_turn_id: candidate.origin_turn_id, candidate_id: candidate.candidate_id' in js
    assert 'literal:' not in js and 'start:' not in js


def test_ordinary_preplan_reference_request_is_rejected_without_science(tmp_path, monkeypatch):
    from test_target_resource_continuation import target_choice
    original = helpers.ScriptedModel
    class ReferenceModel(original):
        def complete(self, *, prompt, response_schema):
            value = json.loads(prompt)
            if 'turn_schema_version' in value:
                assert value['utterance'].startswith('Inspect'), 'Unexpected reference click interpretation'
                self.calls.append(value)
                return json.dumps(dict(turn_schema_version=1, decision=dict(kind='request_resources', target='inspect_scATAC', arguments=[])))
            assert 'clarification' not in value, 'Unexpected question rewrite'
            return super().complete(prompt=prompt, response_schema=response_schema)
    monkeypatch.setattr(helpers, 'ScriptedModel', ReferenceModel)
    choice = target_choice()
    backend, uploads, app = web_composition(tmp_path, companions=(choice,))
    with TestClient(app) as client:
        client.post('/api/v1/sessions', json={'session_id': 'session'})
        source = attach(client, backend.source.read_bytes()).json()
        body = dict(turn_id='task', expected_generation=0, utterance='Inspect with selected reference.', resource_id=source['resource_id'])
        client.post('/api/v1/sessions/session/turns', json=body)
        first = wait_turn(client, 'task')
        assert first['error']['code']=='INTERACTIVE_INTENT_BINDING_INVALID',first
        assert not backend.science_calls
        state=backend.service._application.sessions.load('session')
        assert not state.turns and not state.revisions
        assert sum('turn_schema_version' in c for m in backend.models for c in m.calls)==1


def test_new_file_answers_captured_role_without_interpreter(tmp_path, monkeypatch):
    original = helpers.ScriptedModel
    class FileModel(original):
        def complete(self, *, prompt, response_schema):
            value = json.loads(prompt)
            if 'turn_schema_version' in value:
                assert value['utterance'] == 'Inspect current file.', 'Unexpected file-role interpretation'
            return super().complete(prompt=prompt, response_schema=response_schema)
    monkeypatch.setattr(helpers, 'ScriptedModel', FileModel)
    backend, uploads, app = web_composition(tmp_path)
    with TestClient(app) as client:
        client.post('/api/v1/sessions', json={'session_id': 'session'})
        client.post('/api/v1/sessions/session/turns', json=dict(turn_id='task', expected_generation=0, utterance='Inspect current file.'))
        first = wait_turn(client, 'task')
        assert first['status'] == 'clarification' and not backend.science_calls
        state = backend.service._application.sessions.load('session')
        task = first['preparation_task_id']
        assert task == state.interactions[-1].preparation['task_id']
        assert state.current_task['operations'][0]['step_id'] == 'inspect'
        assert first['clarification_choices'][0]['action']=='upload_source'
        from test_chat_attachments import upload
        uploaded = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()
        response = client.post('/api/v1/sessions/session/turns', json=dict(turn_id='recapture', expected_generation=0,
            utterance='', attachment_ids=[uploaded['resource_id']], resume_task_id=task))
        assert response.status_code == 202, response.text
        recaptured = wait_turn(client, 'recapture')
        role=next(c for c in recaptured['clarification_choices'] if c.get('source_input'))
        assert not backend.science_calls
        response = client.post('/api/v1/sessions/session/turns', json=dict(turn_id='file', expected_generation=0,
            utterance='', clarification_choice=dict(question_turn_id='recapture', handle=role['handle'])))
        assert response.status_code == 202, response.text
        result = wait_turn(client, 'file')
        assert result['status'] == 'succeeded', result
        assert backend.science_calls == ['inspect_scATAC']
        assert sum('turn_schema_version' in c for m in backend.models for c in m.calls) == 1
        state = backend.service._application.sessions.load('session')
        assert state.interactions[-1].admitted['file_inputs']['inspect']['path'][0]['resource_id'] == uploaded['resource_id']


def test_catalog_refresh_preserves_checked_result_identity():
    from test_static import _javascript_value, STATIC
    code = (STATIC/'app.js').read_text()
    compare = code[code.index('function sameSelectedResult'):code.index('function selectedResultReference')]
    function = compare + code[code.index('async function refreshRequestOptions'):code.index('\n}', code.index('async function refreshRequestOptions')) + 2]
    identity = dict(revision_id='rev', output_name='counts', accepted_step_sha256='a'*64)
    script = """(() => {
      const selector = {value:"", options:[], selectedOptions:[], querySelectorAll:()=>[]};
      const element=()=>selector, selectedResourceIds=()=>[], sessionPath=()=>"/s";
      const URLSearchParams=class {append(){} toString(){return "";}};
      const inputContext=()=>{}, showError=e=>{throw e};
      const identity=IDENTITY;
      const state={session:{session_id:"s",generation:1},attachments:[],optionsEpoch:0,
        selectedResults:[identity]};
      const api=async()=>({results:[{identity,label:"Counts",tool:"run_snapatac2",current:true}],sources:[]});
      const result={};
    """.replace('IDENTITY', json.dumps(identity)) + function + """
      refreshRequestOptions("s").then(view=>{
        result.values=state.selectedResults;
        result.refreshed=view.results[0].identity;
      });
      return result;
    })()"""
    assert _javascript_value(script) == {'values': [identity], 'refreshed': identity}
