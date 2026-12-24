"""Real Session, RunStore, application and HTTP with a scripted language provider."""
from concurrent.futures import ThreadPoolExecutor
import json

import pytest
from fastapi.testclient import TestClient

from agent.application import InteractiveAgentApplication, InteractiveBoundaryError
from agent.application.session_state import SessionConflictError
from agent.orchestration import PlanningModelError
from agent.report import analysis_report
from agent.web.app import create_app
from helpers import harness, ScriptedModel


def restart(service):
    return InteractiveAgentApplication(service._application.workspace_root,
        model_profiles=tuple(service._profiles.values()), default_profile_id='alpha',
        registry=service._application.registry, planning_model_factory_registry=service._factory)


def submit(h):
    h.service.create_session('session')
    return h.service.submit_turn('session', 'inspect', 'Inspect this matrix.', expected_generation=0,
                                 execution_inputs={'input_path': str(h.source)})


def test_repair_report_after_reopen_uses_the_same_successful_run(tmp_path, monkeypatch):
    h = harness(tmp_path)
    with monkeypatch.context() as patch:
        def missing(*args):
            raise KeyError('project_response_umap')
        patch.setattr(analysis_report, '_render_summary', missing)
        failed = submit(h)
        assert failed.error.code == 'APP_REPORT_FAILED' and failed.retry_attempt is None
        service = restart(h.service)
        again = service.recover_turn('session', 'inspect', complete_presentation=True)
        assert again.error == failed.error
        assert service._load('session').turn('inspect').status == 'run_succeeded'
        assert not service._load('session').revisions
    service = restart(service)
    before = service._application.run_store.load(failed.run_id)
    recovered = service.recover_turn('session', 'inspect', complete_presentation=True)
    assert recovered.run_id == failed.run_id and recovered.status == 'succeeded'
    assert not recovered.error and recovered.response.scientific and recovered.response.text
    assert service._application.run_store.load(failed.run_id) == before
    saved = service._load('session')
    assert len(saved.revisions) == saved.generation == len(saved.turns) == 1
    item, = saved.interactions
    assert [r['presentation']['error']['code'] for r in item.failed_attempts] == ['APP_REPORT_FAILED'] * 2
    assert any(a.artifact_type == 'analysis_report' for a in service.revision('session', recovered.revision_id).artifacts)
    with pytest.raises(SessionConflictError):
        service._application.sessions.store_presentation('session', 'inspect', failed.response.to_dict())
    service = restart(service)
    assert service.reopen_session('session').turns == (recovered,)
    assert service.recover_turn('session', 'inspect', complete_presentation=True) == recovered
    assert service._load('session') == saved and h.science_calls == ['inspect_scATAC']
    print('Verified original Run, unchanged steps, retained failures, accepted Revision, calls:',
          before.run_id, len(item.failed_attempts), recovered.revision_id, h.science_calls)


def fail_stage(monkeypatch, stage, codes):
    original = ScriptedModel.complete
    calls = []

    def scripted(self, **kwargs):
        data = json.loads(kwargs['prompt'])
        calls.append(data)
        if stage in data and codes:
            raise PlanningModelError(code=codes.pop(0))
        return original(self, **kwargs)
    monkeypatch.setattr(ScriptedModel, 'complete', scripted)
    return calls


@pytest.mark.parametrize('stage', ['turn_schema_version', 'semantic_prompt_version' ])
def test_provider_attempt_is_single_use_and_replays_only_before_execution(tmp_path, monkeypatch, stage):
    h = harness(tmp_path)
    # The existing planner has one bounded transport retry. Exhaust it
    # independently for each user-initiated attempt.
    count = 2 if stage == 'semantic_prompt_version' else 1
    calls = fail_stage(monkeypatch, stage, ['PROVIDER_CONNECTION_FAILED'] * count + ['PROVIDER_TIMEOUT'] * count)
    first = submit(h)
    assert first.retry_attempt == 0 and not h.science_calls, first
    saved = h.service._load('session').interactions[0]
    service = restart(h.service)
    second = service.retry_turn('session', 'inspect', attempt=0)
    assert second.error and second.error.code == 'PROVIDER_TIMEOUT' and second.retry_attempt == 1, second
    assert service.retry_turn('session', 'inspect', attempt=0) == second and not h.science_calls
    service = restart(service)
    result = service.retry_turn('session', 'inspect', attempt=1)
    assert result.revision_id and result.retry_attempt is None and not result.error, result
    assert restart(service).retry_turn('session', 'inspect', attempt=1) == result
    state = service._load('session')
    item, = state.interactions
    assert item.submission == saved.submission and item.snapshot == saved.snapshot
    assert len(item.failed_attempts) == 2 and len(state.revisions) == 1
    assert h.science_calls == ['inspect_scATAC']
    assert sum('turn_schema_version' in c for c in calls) == (3 if stage == 'turn_schema_version' else 1)


def test_retry_during_reload_and_duplicate_click(tmp_path, monkeypatch):
    h = harness(tmp_path, blocked=True)
    fail_stage(monkeypatch, 'turn_schema_version', ['PROVIDER_UNAVAILABLE'])
    assert submit(h).retry_attempt == 0
    url = '/api/v1/sessions/session/turns/inspect/retry'
    with TestClient(create_app(h.service)) as client, ThreadPoolExecutor(1) as pool:
        future = pool.submit(client.post, url, json={'attempt': 0})
        try:
            assert h.started.wait(60)
            live, = restart(h.service).reopen_session('session').turns
            assert not live.response and not live.error and live.retry_attempt is None
            assert client.post(url, json={'attempt': 0}).json()['response'] is None
        finally:
            h.release.set()
        assert future.result().json()['revision_id']
    assert h.science_calls == ['inspect_scATAC']


@pytest.mark.parametrize('code', ['PROVIDER_AUTHENTICATION_FAILED', 'PROVIDER_QUOTA_EXCEEDED',
                                  'PROVIDER_SCHEMA_INVALID', 'PROVIDER_INVALID_REQUEST'])
def test_permanent_provider_error_is_not_retryable(tmp_path, monkeypatch, code):
    h = harness(tmp_path)
    fail_stage(monkeypatch, 'turn_schema_version', [code])
    view = submit(h)
    assert view.error.code == code and view.retry_attempt is None
    with pytest.raises(InteractiveBoundaryError):
        h.service.retry_turn('session', 'inspect', attempt=0)
    assert not h.science_calls


def test_retry_rejects_changed_source_and_newer_conversation(tmp_path, monkeypatch):
    h = harness(tmp_path)
    fail_stage(monkeypatch, 'turn_schema_version', ['PROVIDER_TIMEOUT'])
    first = submit(h)
    h.source.write_bytes(b'changed')
    with pytest.raises(InteractiveBoundaryError) as caught:
        h.service.retry_turn('session', 'inspect', attempt=0)
    assert caught.value.error.code == 'PREPARATION_CONTEXT_CHANGED'
    assert h.service.turn('session', 'inspect') == first
    h.service.submit_turn('session', 'new', 'Clarify.', expected_generation=0)
    assert h.service.turn('session', 'inspect').retry_attempt is None
    with pytest.raises(InteractiveBoundaryError):
        h.service.retry_turn('session', 'inspect', attempt=0)
    assert not h.science_calls


def test_retry_preserves_registered_upload_and_explicit_result(tmp_path, monkeypatch):
    from test_h5ad_composition_api import web_composition
    from test_chat_attachments import upload
    from helpers import wait_turn
    backend, _, app = web_composition(tmp_path)
    codes = ['PROVIDER_CONNECTION_FAILED']
    fail_stage(monkeypatch, 'turn_schema_version', codes)
    with TestClient(app) as client:
        base = '/api/v1/sessions/session'
        client.post('/api/v1/sessions', json={'session_id': 'session'})
        resource = upload(client, 'matrix.h5ad', backend.source.read_bytes(), kind='h5ad').json()['resource_id']
        body = dict(turn_id='inspect', expected_generation=0, utterance='Inspect this matrix.',
                    resource_id=resource, attachment_ids=[resource], input_set_id='mouse')
        receipt = client.post(base + '/turns', json=body)
        assert receipt.status_code == 202, receipt.text
        failed = wait_turn(client, 'inspect')
        assert failed['retry_attempt'] == 0
        first = client.post(base + '/turns/inspect/retry', json={'attempt': 0}).json()
        assert first['submitted_attachment_ids'] == [resource] and first['revision_id'], first
        selected, = client.get(base + '/interaction-options').json()['results']
        codes.append('PROVIDER_UNAVAILABLE')
        body = dict(turn_id='question', expected_generation=1, utterance='How many cells?',
                    selected_results=[selected['identity']])
        receipt = client.post(base + '/turns', json=body)
        assert receipt.status_code == 202, receipt.text
        failed = wait_turn(client, 'question')
        answer = client.post(base + '/turns/question/retry', json={'attempt': 0}).json()
        assert failed['submitted_references'] == answer['submitted_references'] == [selected['reference']]
        assert answer['response']['scientific'] and not answer['error'], answer
        assert len(backend.science_calls) == 1


def test_recovery_after_publication_before_response_and_source_validation(tmp_path, monkeypatch):
    from agent.application.local_resources import ResourceAdmissionError
    h = harness(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(analysis_report, '_render_summary', lambda *args: {}['project_response_umap'])
        failed = submit(h)
    original = h.source.read_bytes()
    h.source.write_bytes(b'changed source')
    with pytest.raises(ResourceAdmissionError):
        restart(h.service).recover_turn('session', 'inspect', complete_presentation=True)
    assert not h.service._load('session').revisions
    h.source.write_bytes(original)
    state = h.service._application.sessions.complete_presentation('session', 'inspect')
    assert len(state.revisions) == 1
    service = restart(h.service)
    pending = service.turn('session', 'inspect')
    assert pending.status == 'finalizing' and pending.error == failed.error
    done = service.recover_turn('session', 'inspect', complete_presentation=True)
    assert not done.error and done.revision_id == state.active_revision_id
    assert state.revisions == service._load('session').revisions
    assert h.science_calls == ['inspect_scATAC']


def test_recovery_preserves_corrupt_evidence_and_shows_latest_stage(tmp_path, monkeypatch):
    from agent.application import service
    h = harness(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(analysis_report, '_render_summary', lambda *args: {}['project_response_umap'])
        failed = submit(h)
    app = restart(h.service)
    paths = app._application._workspace.run_paths(failed.run_id)
    evidence = paths.evidence / service.ANALYSIS_EVIDENCE_FILENAME
    original = evidence.read_bytes()
    evidence.write_bytes(b'changed')
    invalid = app.recover_turn('session', 'inspect', complete_presentation=True)
    assert invalid.error.code == 'APP_EVIDENCE_FAILED' and invalid.retry_attempt is None
    assert not app._load('session').revisions and evidence.read_bytes() == b'changed'
    evidence.write_bytes(original)
    with monkeypatch.context() as patch:
        def unavailable(*args, **kwargs):
            raise ValueError('visualization unavailable')
        patch.setattr(service, 'get_supported_visualization_kinds', unavailable)
        again = app.recover_turn('session', 'inspect', complete_presentation=True)
        assert again.error.code == 'APP_VISUALIZATION_FAILED'
        assert restart(app).turn('session', 'inspect') == again
    assert app.recover_turn('session', 'inspect', complete_presentation=True).revision_id
    saved = app._load('session')
    assert [a['presentation']['error']['code'] for a in saved.interactions[0].failed_attempts] == [
        'APP_REPORT_FAILED', 'APP_EVIDENCE_FAILED', 'APP_VISUALIZATION_FAILED']
    assert len(saved.revisions) == 1 and h.science_calls == ['inspect_scATAC']


def test_preparation_failure_does_not_authorize_a_retry_after_scientific_reservation(tmp_path, monkeypatch):
    h = harness(tmp_path)
    fail_stage(monkeypatch, 'semantic_prompt_version', ['PROVIDER_TIMEOUT'] * 2)
    failed = submit(h)
    assert failed.retry_attempt == 0 and failed.run_id
    from agent.orchestration.run_store import RunNotFoundError
    store = h.service._application.run_store
    with pytest.raises(RunNotFoundError):
        store.load(failed.run_id)
    assert not h.science_calls
    from dataclasses import replace
    state = h.service._load('session')
    last = state.interactions[-1]
    assert h.service._retry_attempt(state, last, None) == 0
    ready = replace(last, admitted=dict(last.admitted or {}, preparation_result=dict(status='READY')))
    assert h.service._retry_attempt(replace(state, interactions=(ready,)), ready, None) is None
    result = h.service.retry_turn('session', 'inspect', attempt=0)
    assert result.revision_id and result.retry_attempt is None
    assert h.service.retry_turn('session', 'inspect', attempt=0) == result
    assert h.science_calls == ['inspect_scATAC']
