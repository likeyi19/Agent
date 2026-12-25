"""Historical matrix cooutputs retain exact output identities without an execution recipe."""
from dataclasses import replace
import pytest
from agent.application.turn_context import snapshot
from test_dialogue_evidence import app, accepted


@pytest.mark.parametrize('reverse', [False, True])
def test_matrix_cooutputs_capture_one_exact_source(app, monkeypatch, reverse):
    accepted(app, 'inspect_scATAC')
    state = app.sessions.load('session')
    revision = state.revisions[0]
    revision_id = revision.revision_id
    # Archived cooutputs predate publication IDs and retained their original step grouping.
    source = replace(revision.outputs[0], object_id=None, source_port=None)
    outputs = (source, replace(source, name='cells', output_key='n_cells'),
               replace(source, name='features', output_key='n_features'))
    if reverse:
        outputs = tuple(reversed(outputs))
    turn = state.turn('initial')
    selections = tuple(replace(turn.selections[0], name=o.name, output_key=o.output_key) for o in outputs)
    state = replace(state, turns=(replace(turn, selections=selections, outputs=outputs),))
    from agent.application.scientific_dialogue import capture
    reads = []
    load = app.run_store.load

    def observe(run_id):
        reads.append(run_id)
        return load(run_id)

    monkeypatch.setattr(app.run_store, 'load', observe)
    captured = snapshot(app.sessions, state)
    dialogue = capture(app.sessions, state, captured, None)
    assert 'bases' not in captured and 'results' not in dialogue and not reads
    from agent.application.turn_context import result_groups
    group, = result_groups(dict(captured, dialogue=dialogue), state)
    assert [o['output_name'] for o in group['members']] == [o.name for o in outputs]


def test_independent_historical_matrix_sources_are_preserved_without_arbitrary_selection(app):
    accepted(app, 'inspect_scATAC', copies=2)
    captured = snapshot(app.sessions, app.sessions.load('session'))
    base, = app.sessions.load('session').to_dict()['turns']
    assert len(base['outputs']) == 2
    assert {o['step_id'] for o in base['outputs']} == {'step0', 'step1'}
    assert 'matrix_source' not in base


def test_coordinate_lineage_keeps_original_cells_and_transformed_measurements(monkeypatch):
    from types import SimpleNamespace as Record
    from agent.application.result_reading import handoff
    from agent.orchestration import verification_authority
    from agent.schemas import PlanStep, StepOutputRef, StepStatus

    transform = PlanStep('transform', 'run_episcanpy', {'input_path': 'counts'})
    layout = PlanStep('layout', 'run_scanpy', {'input_path': StepOutputRef('transform', 'matrix_path')},
                      ('transform',))

    def completed(step, function, source, matrix, slots):
        package = step.tool_name.removeprefix('run_')
        result = dict(contract_version=f'native-{package}-matrix.v1', function_name=function,
                      matrix_path=matrix, matrix_sha256=matrix*64, result_slots=slots,
                      source_identity={'sha256': source[0]*64})
        return Record(step_id=step.step_id, tool_name=step.tool_name, result=result,
                      resolved_arguments={'input_path': source}, status=StepStatus.SUCCEEDED, error=None,
                      verification=Record(passed=True, target_type='step', target_id=step.step_id))

    run = Record(run_id='r', plan=Record(steps=[transform, layout]), steps=[
        completed(transform, 'episcanpy.pp.tfidf', 'counts', 't', []),
        completed(layout, 'scanpy.tl.umap', 't', 'u', ['obsm.X_umap'])])
    monkeypatch.setattr(verification_authority, '_step_authority', lambda store, step, *args:
                        (step, Record(record={'resources': {'result_metadata': step.result}}), None, run))
    result = handoff(Record(load=lambda _: run), 'r', 'layout')
    assert result['source'] == dict(path='t', sha256='t'*64)
    assert result['cell_source'] == dict(path='counts', sha256='c'*64)
