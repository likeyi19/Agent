"""Native plan reuse and exact step scopes with explicitly simulated native work."""
import json
import pytest
from agent.application import InteractiveAgentApplication
from agent.application.structured_parameters import result_parameters
from agent.providers import PlanningModelFactoryRegistry
from agent.schemas import PriorOutputRef
from agent.schemas.orchestration import _serialize
from test_structured_interaction import setup, PROFILE


def test_annotation_parameter_operations_decode_self_contained_effective_arrays(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace as N
    from agent.tools.analysis.hierarchical_annotation import annotation_operations
    from agent.tools.analysis.hierarchical_annotation import scientific_evidence
    from agent.report.annotation import method_facts
    binding=dict(run_id='child', step_id='operation', tool_name='run_snapatac2',
        source_port='dataset', semantic_type='h5ad', accepted_step_sha256='a'*64,
        manifest_sha256='b'*64, authority_sha256='c'*64)
    native=dict(function_name='snapatac2.pp.select_features', manifest_sha256='b'*64,
        parameters=dict(kwargs={'features':['peak-a', 'peak-b']},
            effective_native_parameters={'features':['peak-a', 'peak-b'], 'min_pct':.05}))
    hierarchy=dict(input_results=[], operations=[dict(binding=binding, native_result=native,
        branch_id='branch', operation_id='pp.select_features')], grouping=dict(origin='user_supplied',
        groupby='groups', qualification='Supplied grouping'), source={'sha256':'d'*64},
        interpretation={'method':'S0-M4'}, marker_reference={'database':{'sha256':'a'*64},'version':'phase6b-v2'})
    path=tmp_path/'hierarchy.json'
    path.write_text(json.dumps(scientific_evidence(hierarchy, 'hierarchy.json', encode=True)))
    result=dict(hierarchy_path=str(path), hierarchy_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    parent=N(tool_name='annotate_scATAC_cell_types', step_id='annotation', result=result,
        verification=N(passed=True))
    child=N(result=native)
    monkeypatch.setattr('agent.orchestration.prior_outputs.validate_binding', lambda *a, **k:child)
    rows, _=annotation_operations(parent, None, None)
    assert len(rows)==1
    assert next(iter(rows.values()))['step'].result == native
    assert method_facts(result)['native_methods'][0]['parameters'] == native['parameters']
    changed=json.loads(path.read_text())
    changed['operations'][0]['native_result']['parameters']['kwargs']['features'][0]='changed'
    path.write_text(json.dumps(changed))
    result['hierarchy_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='differs from accepted evidence'):
        annotation_operations(parent, None, None)


@pytest.mark.parametrize('changed', ['scale', 'again', 'both'])
def test_native_repeated_step_edits_preserve_defaults_and_lineage(tmp_path, monkeypatch, changed):
    from agent.tools import _native_process
    from agent.tools.analysis import native_matrix
    monkeypatch.setattr(_native_process, 'call', lambda operation, arguments, local: local())
    calls = []
    def simulated_native(self, args, stage, matrix, *, direct_input):
        import anndata as ad
        matrix = ad.read_h5ad(direct_input['path'] if direct_input else stage / 'input.h5ad')
        calls.append(args)
        matrix.write_h5ad(stage / 'result.h5ad')
        return dict(n_cells=matrix.n_obs, n_features=matrix.n_vars, completion='succeeded', versions={'scanpy': 'SIMULATED'}, implementation=[],
            native_output_type='NoneType', result_slots=[], measurement='unchanged technical fixture',
            effective_parameters={'zero_center':True, 'max_value':None, **args.get('kwargs', {})})
    monkeypatch.setattr(native_matrix.MatrixPackage, 'native', simulated_native)
    seed, _, model, inputs = setup(tmp_path, repeated=True)
    import anndata as ad
    import numpy as np
    ad.AnnData(np.eye(4)).write_h5ad(inputs['input_path'])
    original_complete = model.complete
    def complete(**kwargs):
        result = json.loads(original_complete(**kwargs))
        if 'products' in json.loads(kwargs['prompt']):
            result['decision']['products'] = [dict(name=s['step_id'],step_id=s['step_id'],product='dataset',use=[])
                                              for s in result['decision']['steps']]
        return json.dumps(result)
    model.complete = complete
    def application():
        return InteractiveAgentApplication(seed._application.workspace_root, registry=seed._application.registry,
            model_profiles=(PROFILE,), default_profile_id=PROFILE.profile_id,
            planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _:model}))
    app = application()
    first = app.submit_turn('session', 'first', 'Scale twice.', expected_generation=0, execution_inputs=inputs)
    assert first.status == 'succeeded', first.to_dict()
    before = app._application.sessions.load('session')
    revision = before.revisions[0]
    original_run = app._application.run_store.load(revision.run_id).to_dict()
    metadata = result_parameters(app._application.sessions, 'session', revision.revision_id)
    assert [s['step_id'] for s in metadata['steps']] == ['scale','again']
    assert all(next(p for p in s['parameters'] if p['argument']=='zero_center')['value'] is True for s in metadata['steps'])
    # Both Interpretation and normal planning/output selection are forbidden.
    def forbidden(**kwargs):
        raise AssertionError('Selected accepted operation called the model')
    model.complete = forbidden
    rows = [dict(tool='run_scanpy', native_function='pp.scale', step_id=changed,
                 argument='kwargs', value={'max_value': 3, 'zero_center': False})]
    if changed == 'both':
        rows[0]['step_id'] = 'scale'
        rows.append(dict(tool='run_scanpy', native_function='pp.scale', step_id='again',
                         argument='kwargs', value={'max_value':2, 'zero_center':True}))
    result = app.submit_turn('session', 'edited', '', expected_generation=1,
        rerun_revision_id=revision.revision_id, parameter_overrides=rows)
    assert result.status == 'succeeded', result.to_dict()
    reopened = application()
    state = reopened._application.sessions.load('session')
    assert state.revisions[0] == revision
    run = reopened._application.run_store.load(state.revisions[-1].run_id)
    assert [s.step_id for s in run.steps] == (['scale','again'] if changed in ('scale','both') else ['again'])
    selected = next(s for s in run.plan.steps if s.step_id==('scale' if changed=='both' else changed))
    assert _serialize(selected.arguments['kwargs']) == {'max_value':3,'zero_center':False}
    if changed == 'again':
        assert isinstance(selected.arguments['input_path'], PriorOutputRef)
        prior = run.plan.steps[0].arguments['input_path'].binding
        assert (prior.run_id, prior.step_id) == (revision.run_id, 'scale')
        assert any(o.run_id == prior.run_id and o.step_id == prior.step_id for o in state.results[0].outputs)
    elif changed == 'scale':
        assert 'kwargs' not in run.plan.steps[1].arguments
    else:
        assert _serialize(run.plan.steps[1].arguments['kwargs']) == {'max_value':2,'zero_center':True}
    assert reopened._application.run_store.load(revision.run_id).to_dict() == original_run
    # Duplicate transport reads the existing response; it does not execute again.
    count = len(calls)
    assert reopened.submit_turn('session', 'edited', '', expected_generation=1,
        rerun_revision_id=revision.revision_id, parameter_overrides=rows).status == 'succeeded'
    assert len(calls) == count

    if changed == 'both':
        from test_direct_task import edit, operand
        def amend(**kwargs):
            prompt = json.loads(kwargs['prompt'])
            if 'turn_schema_version' in prompt:
                return json.dumps(dict(turn_schema_version=1, language='en', decision=dict(
                    kind='update_task', task_id=state.active_task_id, target='run_scanpy',
                    candidates=['run_scanpy'], input_files=[], input_results=[])))
            if 'semantic_prompt_version' in prompt:
                return json.dumps(dict(schema_version=4, decision=edit(changes=[dict(
                    step_id='again', clear=[], control_dependencies=None,
                    sources=[operand('kwargs','keywords',json=json.dumps({'max_value': 7}))])])))
            return original_complete(**kwargs)
        model.complete = amend
        modified = reopened.submit_turn('session', 'modify', 'Change only the second maximum to seven.',
                                        expected_generation=state.generation)
        assert modified.status == 'succeeded', modified.to_dict()
        actual, = reopened._application.run_store.load(modified.run_id).steps
        assert _serialize(actual.resolved_arguments['kwargs']) == {'max_value':7, 'zero_center':True}
        assert actual.resolved_arguments['input_path'] == run.steps[0].result['matrix_path']
        assert reopened._application.run_store.load(run.run_id) == run

    from dataclasses import replace
    corrupt = _serialize(state.interactions[-1].admitted)
    corrupt['result_edit']['run_result_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='accepted-run anchor'):
        replace(state, interactions=state.interactions[:-1] + (replace(state.interactions[-1], admitted=corrupt),))


def test_result_parameter_fields_share_one_invocation_local_hierarchy_decode(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace as N
    from agent.application import structured_parameters as owner
    from agent.tools.analysis import hierarchical_annotation as annotation
    values = dict(maximum_levels=5, tissue='UBERON:0001264', species='NCBITaxon:9606')
    path=tmp_path/'hierarchy.json'
    path.write_text(json.dumps(dict(operations=[], maximum_levels=5, marker_reference={k:values[k] for k in ('species','tissue')})))
    result=dict(parameters={}, hierarchy_path=str(path),
        hierarchy_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    parent=N(tool_name='annotate_scATAC_cell_types', step_id='annotation', result=result,
        resolved_arguments={'marker_reference_id':'test'}, verification=N(passed=True))
    monkeypatch.setattr(owner, 'accepted_analysis', lambda *args:(N(generation=1), None, N(steps=[parent])))
    monkeypatch.setattr(owner, 'catalog', lambda *args:[dict(parameters=[
        dict(argument=name, description=name) for name in values])])
    original=annotation.read_evidence
    reads=[]
    def observed(*args):
        reads.append(args)
        return original(*args)
    monkeypatch.setattr(annotation, 'read_evidence', observed)
    from agent.orchestration import build_default_tool_registry
    sessions=N(_application=N(registry=build_default_tool_registry(), run_store=None))
    response=owner.result_parameters(sessions, 'session', 'revision')
    assert len(reads)==1
    assert {row['argument']:row['value'] for row in response['steps'][0]['parameters']} == values
    owner.result_parameters(sessions, 'session', 'revision')
    assert len(reads)==2  # No reuse across invocations or altered accepted inputs.
