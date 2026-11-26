"""Accepted activity supplies a valid single-layer annotation without peak space."""
from agent.orchestration.prior_outputs import validate_binding
from agent.schemas.orchestration import _serialize
from agent.tools.analysis import hierarchical_annotation as owner

from test_iterative_annotation import specimen
from test_production_annotation import application


def test_single_layer_with_accepted_activity_and_no_peak_space(specimen):
    app, activity, prepare = specimen
    native = validate_binding(activity.binding,store=app.run_store,registry=app.registry,integrity=True)
    values = _serialize(native.result)
    request, plan = prepare('activity-only',input_path=values['matrix_path'],
        input_sha256=values['matrix_sha256'],activity_path=activity,maximum_levels=3)
    result = app.runtime.run_prepared(request,plan)
    assert result.status.value == 'SUCCEEDED', result.errors
    output = result.steps[0].result
    h = owner.read_evidence(output['hierarchy_path'],output['hierarchy_sha256'])
    assert {r['stopping_reason'] for r in h['branches']} == {'peak_space_unavailable'}
    assert h['operations'] == [] and output['levels_reached'] == 1
