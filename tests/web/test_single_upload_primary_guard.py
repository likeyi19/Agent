"""Real HTTP uploads bind the explicit operation operand independently of attachment order.

Only semantic model responses are scripted. Registration, typed admission,
Session persistence and HTTP workers are real. Tiny
synthetic H5ADs establish software scope, never biological qualification.
"""
import json

import anndata as ad
from fastapi.testclient import TestClient
import pytest

pytestmark = pytest.mark.usefixtures('isolated_binding_catalog')


from agent.web.app import create_app
from test_uploaded_multiturn import body, submit, uploaded_backend


def sources(client, backend, tmp_path):
    def upload(payload, upload_id, filename):
        response = client.put('/api/v1/sessions/session/uploads/' + upload_id,
            params={'filename': filename}, content=payload,
            headers={'Content-Type': 'application/octet-stream'})
        assert response.status_code == 201, response.text
        return response.json()

    first = upload(backend.source.read_bytes(), 'source-a', 'Selected A.h5ad')
    second_path = tmp_path / 'distinct-b.h5ad'
    second = ad.read_h5ad(backend.source)
    second.obs_names = ['other-cell-a', 'other-cell-b']
    second.write_h5ad(second_path)
    other = upload(second_path.read_bytes(), 'source-b', 'Companion B.h5ad')
    return [backend.service.resources.load(r['resource_id']) for r in (first, other)]



@pytest.mark.parametrize('pending', [True, False])
@pytest.mark.parametrize('selected_index', [0, 1])
def test_operation_selects_exact_upload(tmp_path, selected_index, pending):
    from helpers import ScriptedModel
    selected = None

    class Model(ScriptedModel):
        def complete(self, *, prompt, response_schema):
            value = json.loads(prompt)
            if 'turn_schema_version' in value:
                self.calls.append(value)
                return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan',
                    target='inspect_scATAC', input_files=[] if selected is None else [selected])))
            return super().complete(prompt=prompt, response_schema=response_schema)

    backend, uploads, _ = uploaded_backend(tmp_path, model_type=Model)
    with TestClient(create_app(backend.service, uploads=uploads)) as client:
        assert client.post('/api/v1/sessions', json={'session_id': 'session'}).status_code == 201
        records = sources(client, backend, tmp_path)
        if pending:
            initial = submit(client, body(turn='pending'))
            assert initial['status'] == 'clarification' and not backend.science_calls
        selected = 'source.' + records[selected_index].resource_id
        result = submit(client, body(turn='chosen', attachment_ids=[r.resource_id for r in records],
            utterance='Inspect the specified matrix.'))
        assert result['status'] == 'succeeded', result
        app = backend.service._application
        state = app.sessions.load('session')
        step, = app.run_store.load(state.turn('chosen').run_id).steps
        assert step.resolved_arguments['path'] == records[selected_index].source_path
        op, = state.current_task['operations']
        assert op['sources'][0]['input_name'] == selected
        assert op['step_id'] == step.step_id and op['status'] == 'succeeded'
        assert backend.science_calls == ['inspect_scATAC']


@pytest.mark.parametrize('unknown', ['source.0', 'source.other-session'])
def test_unoffered_identity_cannot_redirect_attachments(tmp_path, unknown):
    from helpers import ScriptedModel

    class Model(ScriptedModel):
        def complete(self, *, prompt, response_schema):
            value = json.loads(prompt)
            if 'turn_schema_version' in value:
                return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan',
                    target='inspect_scATAC', input_files=[unknown])))
            if 'semantic_prompt_version' in value:
                return json.dumps(dict(schema_version=4,decision=dict(kind='plan',
                    products=[dict(name='inspection',step_id='inspect',product='n_cells',use=[])],
                    steps=[dict(step_id='inspect',tool='inspect_scATAC',control_dependencies=[],
                        sources=[dict(target='dataset',source=dict(kind='input',input=unknown))])])))
            return super().complete(prompt=prompt, response_schema=response_schema)

    backend, uploads, _ = uploaded_backend(tmp_path, model_type=Model)
    with TestClient(create_app(backend.service, uploads=uploads)) as client:
        assert client.post('/api/v1/sessions', json={'session_id': 'session'}).status_code == 201
        selected, companion = sources(client, backend, tmp_path)
        result = submit(client, body(selected.resource_id, attachment_ids=[companion.resource_id]))
        assert result['status'] == 'failed'
        state = backend.service._application.sessions.load('session')
        assert not backend.science_calls and not state.turns and not state.results
