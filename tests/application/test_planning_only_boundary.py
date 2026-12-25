"""Operator-only planning stop through real upload, interpretation and compilation.

All model responses and matrix measurements here are simulated. No registered
scientific callable, scientific execution, durable Run or result publication is
permitted. The operator intercept is a verification harness, not a product mode.
"""
from dataclasses import replace
import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest



from scipy import sparse

from agent.application import InteractiveAgentApplication, ResearchAgentApplication
from agent.application import dialogue_execution
from agent.application.sessions import AnalysisSessions
from agent.application.uploads import H5ADUploadAdmission
from agent.orchestration import (AgentRuntime, PlanningModelProfile, PlanningRecoveryPolicy,
                                 ToolRegistry, build_default_tool_registry)
from agent.orchestration.executor import PlanExecutor
from agent.orchestration.run_store import FileRunStore
from agent.providers import PlanningModelFactoryRegistry
from agent.schemas import AgentRequest, RunMode, RunStatus, StepOutputRef


REQUEST = ('Use PCA with 3 components, construct neighbors, identify Leiden clusters '
           'and show a UMAP of the uploaded matrix.')
POLICY = PlanningRecoveryPolicy(max_transport_retries=0, max_repairs=0,
    max_profile_failovers=0, max_primary_local_recovery_actions=0,
    max_total_provider_calls=1, max_retry_delay_seconds=0)


class PlanningBoundaryReached(BaseException):
    """Harness-only stop which application exception recovery cannot swallow."""

    def __init__(self, result, request, planner):
        self.result, self.request, self.planner = result, request, planner


def install_operator_stop(monkeypatch):
    """Inspect the compiled plan at the last boundary before reservation."""
    def stopped(sessions, interaction, admitted, *, calls, work, delivery, state, effective, workspace):
        application = sessions._application
        from dataclasses import replace
        from agent.orchestration.semantic_compiler import submission
        ops = {op['step_id']: op for op in work['operations']}
        assert calls and all(ops[call.step_id]['status']=='pending' for call in calls)
        plan = submission(effective, calls, application.runtime.planner.name)
        effective = replace(effective, mode=RunMode.PLAN_ONLY)
        runtime = AgentRuntime(planner=SimpleNamespace(plan=lambda request, registry: plan),
            registry=application.registry, executor=application.runtime.executor)
        assert runtime.run_store is None
        raise PlanningBoundaryReached(runtime.run(effective), effective, plan)
    monkeypatch.setattr(dialogue_execution, 'execute', stopped)


def forbidden(*args, **kwargs):
    pytest.fail('Planning boundary reached scientific execution or publication')


@pytest.fixture(autouse=True)
def prevent_execution_and_publication(monkeypatch):
    monkeypatch.setattr(PlanExecutor, 'execute', forbidden)
    monkeypatch.setattr(AgentRuntime, '_run_execute', forbidden)
    monkeypatch.setattr(AgentRuntime, '_run_durable_execute', forbidden)
    monkeypatch.setattr(FileRunStore, 'create', forbidden)
    monkeypatch.setattr(AnalysisSessions, '_record_result', forbidden)
    monkeypatch.setattr(dialogue_execution, 'SessionTurn', forbidden)


def wire_steps():
    steps = []
    for sid, function, parent in [('pca','pp.pca',None), ('graph','pp.neighbors','pca'),
                                  ('clusters','tl.leiden','graph'), ('umap','tl.umap','clusters')]:
        source = dict(kind='input',input='input_path') if parent is None else dict(
            kind='step_port',step=parent,source_port='dataset')
        steps.append(dict(step_id=sid,tool='run_scanpy',control_dependencies=[],sources=[
            dict(target='dataset',source=source),
            dict(target='function_name',source=dict(kind='registered_choice',choice=function))]))
    return steps


class ScriptedPlanningModel:
    def __init__(self, profile, *, decision=None, steps=None, after_plan=None):
        self.model_id, self.calls = profile.model_id, []
        self.decision, self.steps = decision, steps
        self.after_plan = after_plan

    def complete(self, *, prompt, response_schema):
        payload = json.loads(prompt)
        self.calls.append((payload, response_schema))
        if 'turn_schema_version' in payload:
            self.files = payload['dialogue']['current_turn_sources']
            decision = self.decision or dict(kind='execute_plan', target='run_scanpy', candidates=['run_scanpy'])
            if decision['kind'] == 'execute_plan':
                decision.update(input_files=self.files, input_results=[])
            return json.dumps(dict(turn_schema_version=1, decision=decision))
        if 'semantic_prompt_version' in payload:
            if self.after_plan is not None:
                self.after_plan()
            steps = wire_steps() if self.steps is None else self.steps
            for step in steps:
                for row in step['sources']:
                    if row['source'].get('input') == 'input_path':
                        row['source']['input'] = self.files[0]
            if self.decision is None:
                steps[0]['sources'].append(dict(target='kwargs',source=dict(kind='json',json='{"n_comps":3}')))
            layout = next(row for row in steps if any(
                src['source'].get('choice') == 'tl.umap' for src in row['sources']))
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan',steps=steps,
                products=[dict(name='map',step_id=layout['step_id'],product='dataset',use=[])])))
        if 'dialogue_schema_version' in payload:
            return json.dumps(dict(support='supported',paragraphs=[dict(text='Preparation did not execute science.',kind='limitation',citations=[],comparisons=[])]))
        pytest.fail('Unexpected extra model phase during planning qualification')


def setup_upload(tmp_path, **model_options):
    base = build_default_tool_registry()
    registry = ToolRegistry(tuple(replace(base.get(name), function=forbidden) for name in base.names()))
    assert registry.names() == base.names()
    models = []
    def factory(profile):
        model = ScriptedPlanningModel(profile, **model_options)
        models.append(model)
        return model
    workspace = tmp_path / 'workspace'
    root = workspace / 'uploads'
    root.mkdir(parents=True)
    facade = InteractiveAgentApplication(workspace,
        model_profiles=(PlanningModelProfile('local', 'scripted', 'test/planning'),),
        default_profile_id='local', registry=registry,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': factory}),
        planning_recovery_policy=POLICY, approved_source_roots=(root,))
    facade.create_session('session')
    uploads = H5ADUploadAdmission(facade.resources, root)
    source = tmp_path / 'simulated.h5ad'
    ad.AnnData(sparse.csr_matrix(np.arange(24*8).reshape(24, 8) % 7),
        obs=pd.DataFrame(index=[f'cell-{i}' for i in range(24)]),
        var=pd.DataFrame(index=[f'feature-{i}' for i in range(8)])).write_h5ad(source)
    original = source.read_bytes()
    async def chunks():
        yield original[:100]
        yield original[100:]
    record = asyncio.run(uploads.receive('matrix', 'simulated.h5ad', chunks(),
        expected_size=len(original), session_id='session'))
    return SimpleNamespace(facade=facade, uploads=uploads, record=record, models=models,
        original=original, original_sha256=hashlib.sha256(original).hexdigest())


def submit(case):
    result = case.facade.submit_turn('session', 'request', REQUEST, expected_generation=0,
        attachment_ids=(case.record.resource_id,))
    return result


def assert_no_scientific_records(case):
    app = case.facade._application
    state = app.sessions.load('session')
    assert state.turns == state.revisions == ()
    assert state.active_revision_id is None and state.generation == 0
    assert not list(app._workspace.run_state.rglob('*.json'))
    assert not any(path.is_file() for path in app._workspace.runs.rglob('*'))
    return state


def test_uploaded_turn_reaches_same_detailed_planner_and_validated_plan_without_science(tmp_path, monkeypatch):
    case = setup_upload(tmp_path)
    install_operator_stop(monkeypatch)
    with pytest.raises(PlanningBoundaryReached) as caught:
        submit(case)
    stopped = caught.value
    result = stopped.result
    assert result.status is RunStatus.PLANNED and result.planning_only
    assert result.verification.passed and result.steps == ()
    assert result.plan.planner_name.endswith(':wire-v4')
    assert stopped.request.mode is RunMode.PLAN_ONLY and stopped.request.prompt == REQUEST
    assert len(case.models) == 1
    assert stopped.planner == result.plan
    phases = [next(key for key in ('turn_schema_version', 'semantic_prompt_version') if key in p)
              for p, _ in case.models[0].calls]
    assert phases == ['turn_schema_version', 'semantic_prompt_version']
    detailed = case.models[0].calls[1][0]
    assert detailed['user_request'] == REQUEST
    steps = {step.step_id: step for step in result.plan.steps}
    assert steps['pca'].arguments['input_path'] == case.record.source_path
    assert steps['pca'].arguments['kwargs']['n_comps'] == 3
    assert steps['graph'].arguments['input_path'] == StepOutputRef('pca', 'matrix_path')
    assert steps['clusters'].arguments['input_path'] == StepOutputRef('graph', 'matrix_path')
    assert steps['umap'].arguments['input_path'] == StepOutputRef('clusters', 'matrix_path')
    assert {step.tool_name for step in steps.values()} == {'run_scanpy'}
    state = assert_no_scientific_records(case)
    assert state.interactions[-1].status == 'admitted'
    assert state.current_task['operations'][0]['sources'][-1]['value']['n_comps'] == 3
    assert Path(case.record.source_path).read_bytes() == case.original
    assert case.record.source_sha256 == case.original_sha256
    # The deliberate operator stop uses the existing interruption closure. A
    # refresh or duplicate never invokes the models or resumes science.
    closed = case.facade.recover_turn('session', 'request')
    assert closed.status == 'failed' and closed.response.status == 'unavailable'
    assert 'Scientific execution has not been resumed' in closed.response.text
    assert submit(case) == closed
    assert sum('turn_schema_version' in p or 'semantic_prompt_version' in p for p,_ in case.models[0].calls) == 2
    assert_no_scientific_records(case)


@pytest.mark.parametrize('invalid', ['unknown_tool', 'missing_dependency'])
def test_invalid_detailed_plan_cannot_reach_planned_status(tmp_path, monkeypatch, invalid):
    steps = wire_steps()
    if invalid == 'unknown_tool':
        steps[-1]['tool'] = 'invented_science'
    else:
        steps[1]['sources'][0]['source']['step'] = 'absent'
    case = setup_upload(tmp_path, steps=steps)
    install_operator_stop(monkeypatch)
    if invalid == 'missing_dependency':
        with pytest.raises(PlanningBoundaryReached) as caught:
            submit(case)
        assert [s.step_id for s in caught.value.result.plan.steps] == ['pca']
        _, graph, clusters, umap = assert_no_scientific_records(case).current_task['operations']
        assert graph['failure'] == 'UNKNOWN_DEPENDENCY'
        assert tuple(clusters['waiting_for']) == ('graph',) and tuple(umap['waiting_for']) == ('clusters',)
    else:
        view = submit(case)
        assert view.status == 'failed' and view.error.code == 'UNKNOWN_TOOL', view.to_dict()
    assert sum('turn_schema_version' in p or 'semantic_prompt_version' in p for p,_ in case.models[0].calls) == 2
    assert_no_scientific_records(case)


def test_plan_only_retains_registered_source_integrity_check(tmp_path, monkeypatch):
    case = setup_upload(tmp_path, after_plan=lambda:
        Path(case.record.source_path).write_bytes(b'changed simulated source'))
    # The source changes during the last (detailed-planning) provider completion.
    install_operator_stop(monkeypatch)
    view = submit(case)
    assert view.status == 'failed' and view.error.code == 'LOCAL_RESOURCE_INTEGRITY_INVALID',view.to_dict()
    assert sum('turn_schema_version' in p or 'semantic_prompt_version' in p for p,_ in case.models[0].calls) == 2
    assert_no_scientific_records(case)


def test_default_reservation_checks_source_after_preparation(tmp_path, monkeypatch):
    case = setup_upload(tmp_path)
    execute = dialogue_execution.execute
    def mutate(*args, **kwargs):
        Path(case.record.source_path).write_bytes(b'changed after preparation')
        return execute(*args, **kwargs)
    monkeypatch.setattr(dialogue_execution, 'execute', mutate)
    view = submit(case)
    assert view.status == 'failed' and view.error.code == 'LOCAL_RESOURCE_INTEGRITY_INVALID'
    assert_no_scientific_records(case)


def test_genuine_model_clarification_never_reaches_detailed_planning(tmp_path, monkeypatch):
    case = setup_upload(tmp_path, decision=dict(kind='clarify', reason='ambiguous_subject'))
    install_operator_stop(monkeypatch)
    view = submit(case)
    assert view.status == 'clarification' and view.response.kind == 'clarify'
    assert view.response.clarification['reason'] == 'ambiguous_subject'
    assert sum('turn_schema_version' in p for p,_ in case.models[0].calls) == 1
    assert not any('semantic_prompt_version' in p for p,_ in case.models[0].calls)
    assert_no_scientific_records(case)


DEFAULT_REQUEST = ('Inspect the uploaded matrix and explore cellular heterogeneity '
    'with PCA, neighbors, Leiden clustering and UMAP using reasonable defaults. '
    'Explain the methods used.')


def shared_source_decision():
    return dict(kind='execute_plan', target='run_scanpy', delivery=['explanation'],
                candidates=['inspect_scATAC', 'run_scanpy'])


def test_authentic_shared_source_roles_reach_inspection_pca_plan_without_science(tmp_path, monkeypatch):
    steps = wire_steps()
    steps[0]['sources'][0] = dict(target='dataset',source=dict(kind='step_port',step='inspect',source_port='dataset'))
    steps.insert(0, dict(step_id='inspect', tool='inspect_scATAC', sources=[dict(target='dataset',source=dict(kind='input',input='input_path'))], control_dependencies=[]))
    case = setup_upload(tmp_path, decision=shared_source_decision(), steps=steps)
    install_operator_stop(monkeypatch)
    with pytest.raises(PlanningBoundaryReached) as caught:
        view = case.facade.submit_turn('session', 'request', DEFAULT_REQUEST, expected_generation=0,
            attachment_ids=(case.record.resource_id,))
        pytest.fail(str(view.to_dict()))
    stopped = caught.value
    assert stopped.result.status is RunStatus.PLANNED
    assert stopped.result.verification.passed and stopped.result.steps == ()
    assert stopped.request.prompt == DEFAULT_REQUEST
    assert 'n_components' not in stopped.request.inputs
    assert sum('turn_schema_version' in p or 'semantic_prompt_version' in p for p,_ in case.models[0].calls) == 2
    assert case.models[0].calls[1][0]['user_request'] == DEFAULT_REQUEST
    task = case.models[0].calls[1][0]['research_context']['task']
    assert task['delivery'] == ['explanation'] and task['delivery_status'] == 'deferred'
    compiled = {step.step_id: step for step in stopped.result.plan.steps}
    assert len(compiled) == 5
    assert compiled['inspect'].arguments['path'] == case.record.source_path
    assert compiled['pca'].arguments['input_path'] == StepOutputRef('inspect', 'input_path')
    assert compiled['pca'].depends_on == ('inspect',)
    assert compiled['pca'].arguments.get('n_components') is None
    assert compiled['graph'].arguments['input_path'] == StepOutputRef('pca','matrix_path')
    assert compiled['clusters'].arguments['input_path'] == StepOutputRef('graph', 'matrix_path')
    assert compiled['umap'].arguments['input_path'] == StepOutputRef('clusters', 'matrix_path')
    state = assert_no_scientific_records(case)
    admitted = state.interactions[-1].admitted
    assert admitted['file_inputs']['inspect']['path'][0]['resource_id'] == case.record.resource_id
    assert state.current_task['operations'][1]['sources'][0]['step_id'] == 'inspect'
    assert Path(case.record.source_path).read_bytes() == case.original


def test_shared_request_alias_cannot_bind_different_registered_sources(tmp_path, monkeypatch):
    steps = wire_steps()
    steps[0]['sources'][0]['source']['input'] = 'unknown-file'
    case = setup_upload(tmp_path, decision=shared_source_decision(), steps=steps)
    async def chunks():
        yield case.original
    other = asyncio.run(case.uploads.receive('other-matrix', 'other-simulated.h5ad', chunks(),
        expected_size=len(case.original), session_id='session'))
    # Identical simulated bytes at distinct registered locators cannot authorize
    # incompatible values for one request alias or collapse the selected files.
    assert other.source_sha256 == case.record.source_sha256
    assert other.source_path != case.record.source_path
    install_operator_stop(monkeypatch)
    view = case.facade.submit_turn('session', 'request', DEFAULT_REQUEST, expected_generation=0,
        attachment_ids=(case.record.resource_id, other.resource_id))
    assert view.status == 'failed' and view.error.code == 'UNKNOWN_REQUEST_INPUT'
    assert sum('turn_schema_version' in p for p,_ in case.models[0].calls) == 1
    assert any('semantic_prompt_version' in p for p,_ in case.models[0].calls)
    assert_no_scientific_records(case)
