"""Genuine lifecycle witnesses on the current annotation owner."""
from pathlib import Path
import shutil

import pytest

from agent.application import ResearchAgentApplication
from agent.orchestration.annotation_runs import _AnnotationInvocation, continuation_anchor
from agent.schemas import AgentPlan, AgentRequest, PlanStep, PriorOutputRef
from agent.schemas.prior_output import PriorOutputBinding
from agent.tools.analysis import hierarchical_annotation as owner

from test_production_annotation import application


@pytest.fixture
def specimen(application, tmp_path):
    source, state = application
    app = ResearchAgentApplication(tmp_path/'workspace')
    for path in source.run_store.root.glob('*.json'):
        shutil.copyfile(path, app.run_store.root/path.name)
    run = app.run_store.load(state.revisions[0].run_id)
    step = run.steps[0]
    result = step.result
    hierarchy = owner.read_evidence(result['hierarchy_path'],result['hierarchy_sha256'])
    args = dict(run.plan.steps[0].arguments)
    activity = PriorOutputRef(PriorOutputBinding(**hierarchy['activity']),'matrix_path')
    def prepare(name, **updates):
        request = AgentRequest(name, None, {})
        _, task = app._prepare_request(request)
        return request,AgentPlan(name+':plan',name,'Registered annotation fixture',
            (PlanStep('annotation',owner.TOOL,dict(args,**updates) | dict(output_dir=str(task.scientific/'annotation'))),))
    return app, activity, prepare


def test_cancellation_after_accepted_activity_and_exact_continuation(specimen, monkeypatch):
    app, _, prepare = specimen
    original = _AnnotationInvocation.invoke
    def cancel(inv, **kwargs):
        result = original(inv, **kwargs)
        if kwargs['operation_id'] == 'activity':
            app.runtime.cancel('cancel-parent:run')
        return result
    with monkeypatch.context() as patch:
        patch.setattr(_AnnotationInvocation,'invoke',cancel)
        result = app.runtime.run_prepared(*prepare('cancel-parent',maximum_levels=1))
    assert result.status.value == 'CANCELLED'
    run = app.run_store.load(result.run_id)
    reserve, = [e.details for e in run.trace if e.details.get('event')=='reserved']
    child = reserve['request']['request_id']+':run'
    before = app.run_store.load(child).to_dict()
    assert before['lifecycle_status'] == 'SUCCEEDED'
    from agent.tools import _native_process
    monkeypatch.setattr(_native_process,'call',lambda *a,**k:pytest.fail('Accepted activity repeated'))
    result = app.runtime.continue_annotation(*prepare('continued',maximum_levels=1),
        previous=continuation_anchor(app.run_store,run.run_id,'annotation'))
    assert result.status.value == 'SUCCEEDED'
    assert app.run_store.load(child).to_dict() == before
    assert any(e.details.get('event')=='outcome' and e.details.get('child_run_id')==child for e in result.trace)


def test_native_error_cannot_publish_a_stopping_decision(specimen):
    app, activity, prepare = specimen
    request, plan = prepare('native-failure',activity_path=activity,
        local_kwargs={'pp.select_features': {'n_features': 1.5}})
    result = app.runtime.run_prepared(request, plan)
    assert result.status.value == 'FAILED'
    assert result.steps[0].error.code == 'NATIVE_FUNCTION_REJECTED'
    assert not Path(plan.steps[0].arguments['output_dir'],'manifest.json').exists()
