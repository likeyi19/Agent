"""Target-count worker, typed label selection and accepted Revision continuation."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from agent.tools.analysis import target_cluster_count as tcs
from agent.tools.analysis.cell_result import describe
from agent.tools.analysis.native_clustering import array_sha
from test_asw_selection import Model, fixture_data


def test_native_search_stops_at_first_match_and_keeps_seed_graph_and_order():
    data = fixture_data(12)
    data.obsp['distances'] = sparse.eye(12, format='csr')
    source_graph = data.obsp['distances']
    calls = []

    def leiden(adata, resolution, random_state, inplace):
        assert adata is data and adata.obsp['distances'] is source_graph
        calls.append((resolution, random_state, inplace))
        # The native SnapATAC2 -1 label is unassigned and remains in the output.
        return np.arange(12) % 4 if resolution > 1 else np.array([0, 1, -1] * 4)

    kwargs = {'random_state': 17, 'inplace': False}
    labels, evidence = tcs.invoke(leiden, data, 'snapatac2', 'tl.leiden', kwargs, 'resolution',
                                  {'target_cluster_count': 2}, [])
    assert calls == [(1.5, 17, False), (.75, 17, False)]
    assert np.array_equal(labels, np.array([0, 1, -1] * 4))
    assert evidence['unassigned_cells'] == 4 and evidence['matched']
    assert evidence['input']['graph_sha256'] == array_sha(source_graph)
    assert kwargs['resolution'] == .75 and 'leiden' not in data.obs


def test_reference_counts_observed_population_and_direct_native_count():
    data = fixture_data(12)
    data.obs['type'] = pd.Categorical(['one', 'two', None] * 4, categories=['one', 'two', 'unused'])
    options = {'target_count_source': 'reference', 'target_reference_field': 'type'}
    calls = []

    def hc(adata, num_clusters):
        calls.append(num_clusters)
        adata.obs['hc'] = pd.Categorical(np.arange(12) % num_clusters)

    _, evidence = tcs.invoke(hc, data, 'episcanpy', 'tl.hc', {}, 'num_clusters', options, [])
    assert calls == [2]
    assert evidence['matched'] and evidence['trial_count'] == 0
    assert evidence['target_source'] == dict(kind='reference', field='type', observed_categories=2,
                                              missing_labels=4, population_size=12)


def test_retained_candidate_is_native_and_does_not_retry(tmp_path):
    data = fixture_data(12)
    data.obsp['connectivities'] = sparse.eye(12, format='csr')
    data.obs['leiden'] = pd.Categorical(['preexisting'] * 12)
    calls = []

    def leiden(adata, resolution):
        calls.append(resolution)
        adata.obs['leiden'] = pd.Categorical(np.arange(12) % (4 if resolution >= 1 else 2))
        adata.uns['leiden'] = {'params': {'resolution': resolution}}

    args = dict(target_cluster_count=3, target_max_trials=4)
    original = data.copy()
    _, evidence = tcs.invoke(leiden, data, 'scanpy', 'tl.leiden', {}, 'resolution', args, [])
    assert not evidence['matched'] and evidence['actual_count'] is None and evidence['trial_count'] == 4
    assert [(row['side'], row['n_labels']) for row in evidence['nearest']] == [('below', 2), ('above', 4)]
    assert set(data.obs['leiden']) == {'preexisting'}
    path = tmp_path / 'retained.h5ad'
    data.write_h5ad(path)
    _, selected = tcs.invoke(lambda *_a, **_kw: pytest.fail('replayed'), original,
        'scanpy', 'tl.leiden', {}, 'resolution', args, [], retained=(ad.read_h5ad(path), evidence, 1))
    assert selected['status'] == 'candidate_accepted' and selected['actual_count'] == 4
    assert selected['selected_value'] == 1.5 and selected['trials_reused']
    assert list(original.obs['leiden']) == list(np.arange(12) % 4)


def test_target_count_preparation_and_candidate_revision(tmp_path, monkeypatch):
    from test_execution_consolidation import _scanpy_runtime
    from agent.application import InteractiveAgentApplication
    from agent.application.structured_parameters import result_parameters
    from agent.orchestration import PlanningModelProfile
    from agent.providers import PlanningModelFactoryRegistry
    from agent.schemas import PriorOutputRef
    from agent.tools import _native_process

    _scanpy_runtime(monkeypatch)
    monkeypatch.setattr(_native_process, 'call', lambda operation, arguments, local: local())
    model = Model('scanpy', 'tl.leiden', 'X_pca', retain_prerequisite=True)
    profile = PlanningModelProfile('target', 'scripted', model.model_id)
    app = InteractiveAgentApplication(tmp_path/'workspace', model_profiles=(profile,), default_profile_id='target',
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted':lambda _:model}))
    app.create_session('target')
    data = fixture_data()
    data.obsm['X_pca'] = np.repeat(np.eye(3), 30, axis=0).astype('float64')
    data.obs['celltype'] = pd.Categorical(['a', 'b', None] * 30, categories=['a', 'b', 'unused'])
    data.obs['celltype_fine'] = pd.Categorical(['a', 'b', 'c'] * 30)
    data.obs['donor'] = pd.Categorical(['d1', 'd2'] * 45)
    path = tmp_path/'dataset.h5ad'
    data.write_h5ad(path)

    def setting(argument, value):
        return dict(tool='run_scanpy', native_function='tl.leiden', argument=argument, value=value)

    first = app.submit_turn('target', 'initial', 'Cluster and match the reference category count.',
        expected_generation=0, execution_inputs={'input_path':str(path)},
        parameter_overrides=[setting('target_count_source','reference'), setting('target_max_trials', 1)])
    assert first.status == 'clarification', first.to_dict()
    choices = {choice.get('value'): choice for choice in first.clarification_choices}
    assert set(choices) == {'celltype', 'celltype_fine'}
    assert {field: choice['field_presentation']['count'] for field, choice in choices.items()} == {
        'celltype': 2, 'celltype_fine': 3}
    assert choices['celltype']['label'] == 'obs.celltype'
    answer = app.submit_turn('target', 'reference', '', expected_generation=0,
        clarification_choice=dict(question_turn_id=first.turn_id, handle=choices['celltype']['handle']))
    assert answer.status == 'succeeded', answer.to_dict()
    sessions = app._application.sessions
    revision = sessions.load('target').revisions[-1]
    run = app._application.run_store.load(revision.run_id)
    output = run.steps[-1].result
    selection = output['parameters']['parameter_selection']
    assert selection['trial_count'] == 1 and selection['target_count'] == 2
    assert selection['target_source']['missing_labels'] == 30
    assert selection['status'] == 'unmatched' and describe('run_scanpy', output)['grouping'] is None
    effective = output['parameters']['effective_native_parameters']
    assert effective['random_state'] == 0 and 'resolution' not in effective
    trial = selection['nearest'][0]['trial']
    assert any(p['argument'] == 'target_candidate_trial' and p['choices'] == [trial] for p in
               result_parameters(sessions, 'target', revision.revision_id)['steps'][-1]['parameters'])
    chosen = app.submit_turn('target', 'accept', '', expected_generation=1, rerun_revision_id=revision.revision_id,
        parameter_overrides=[dict(setting('target_candidate_trial', trial), step_id='clusters')])
    assert chosen.status == 'succeeded', chosen.to_dict()
    final = sessions.load('target').revisions[-1]
    later = app._application.run_store.load(final.run_id)
    assert [step.step_id for step in later.steps] == ['clusters']
    assert isinstance(later.plan.steps[0].arguments['input_path'], PriorOutputRef)
    result = later.steps[0].result
    assert result['parameters']['parameter_selection']['trials_reused']
    assert list(ad.read_h5ad(result['matrix_path']).obs['leiden']) == list(
        ad.read_h5ad(output['matrix_path']).obs[selection['nearest'][0]['label_field']])
    assert final.parent_revision_id == revision.revision_id

    adjusted = app.submit_turn('target', 'adjust', '', expected_generation=2, rerun_revision_id=final.revision_id,
        parameter_overrides=[dict(setting(arg, val), step_id='clusters') for arg, val in (
            ('target_cluster_count', 3), ('target_resolution_min', .5),
            ('target_resolution_max', 2.5), ('target_max_trials', 2))])
    assert adjusted.status == 'succeeded', adjusted.to_dict()
    latest = app._application.run_store.load(sessions.load('target').revisions[-1].run_id)
    final_search = latest.steps[0].result['parameters']['parameter_selection']
    assert list(step.step_id for step in latest.steps) == ['clusters']
    assert final_search['target_count'] == 3 and final_search['matched']
    assert final_search['settings'] == {'lower': .5, 'upper': 2.5, 'max_trials': 2}
    assert final_search['input']['graph_sha256'] == selection['input']['graph_sha256']


def test_unmatched_pipeline_keeps_umap_and_defers_grouping_consumers(tmp_path, monkeypatch):
    from agent.application import InteractiveAgentApplication, OutputSelection
    from agent.application.result_reading import handoff
    from agent.orchestration import PlanningModelProfile
    from agent.providers import PlanningModelFactoryRegistry
    from agent.schemas import AgentPlan, AgentRequest, PlanStep, StepOutputRef
    from agent.tools import _native_process
    from test_execution_consolidation import _scanpy_runtime

    _scanpy_runtime(monkeypatch)
    monkeypatch.setattr(_native_process, 'call', lambda operation, arguments, local: local())
    model = Model('scanpy', 'tl.leiden', 'X_pca')
    profile = PlanningModelProfile('target', 'scripted', model.model_id)
    app = InteractiveAgentApplication(tmp_path/'workspace', model_profiles=(profile,), default_profile_id='target',
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: model}))
    app.create_session('target')
    sessions = app._application.sessions
    data = fixture_data()
    data.obsm['X_pca'] = np.repeat(np.eye(3), 30, axis=0).astype('float64')
    data.obs['reference'] = pd.Categorical(['a', 'b'] * 45)
    data.obs['leiden'] = data.obs['reference'].copy()  # Plausible but stale assignment.
    source = tmp_path/'source.h5ad'
    data.write_h5ad(source)
    request = AgentRequest('pipeline', 'Cluster, lay out and evaluate.', {})
    prepared, _ = app._application._prepare_request(request)
    output = prepared.inputs['output_dir']

    def native(step, method, dataset, dependencies=(), **options):
        return PlanStep(step, 'run_scanpy', dict(input_path=dataset, output_dir=f'{output}/{step}',
                        function_name=method, **options), depends_on=dependencies)

    plan = AgentPlan('pipeline', request.request_id, request.prompt, (
        native('neighbors', 'pp.neighbors', str(source), kwargs={'use_rep': 'X_pca'}),
        native('search', 'tl.leiden', StepOutputRef('neighbors', 'matrix_path'), ('neighbors',),
               parameter_selection='target_count', target_cluster_count=2, target_max_trials=1),
        native('umap', 'tl.umap', StepOutputRef('search', 'matrix_path'), ('search',)),
        PlanStep('evaluation', 'evaluate_cell_clustering', dict(
            analysis_path=StepOutputRef('umap', 'matrix_path'), reference_h5ad_path=str(source),
            label_key='reference', cluster_key='leiden', output_dir=f'{output}/evaluation'), depends_on=('umap',)),
    ))
    from agent.application.scientific_task import bound_operation
    state = sessions.run('target', 'pipeline', request, (
        OutputSelection('layout', 'umap', 'matrix_path'),
        OutputSelection('evaluation', 'evaluation', 'report_path'),
    ), expected_generation=0, operations=[bound_operation(s.step_id, s.tool_name, s.arguments,
        sessions._application.registry, s.depends_on) for s in plan.steps])
    revision = state.revisions[-1]
    run = app._application.run_store.load(revision.run_id)
    assert tuple(s.status.value for s in run.steps) == ('SUCCEEDED', 'SUCCEEDED', 'SUCCEEDED', 'SKIPPED')
    assert run.steps[-1].error.code == 'CLUSTER_GROUPING_UNRESOLVED'
    assert {output.step_id for output in revision.outputs} == {'search', 'umap'}
    umap = handoff(app._application.run_store, run.run_id, 'umap')
    assert umap['coordinates'] == 'X_umap' and umap['groups'] is None
    assert set(ad.read_h5ad(umap['file']['path']).obs['leiden']) == {'a', 'b'}

    from agent.orchestration.clustering_dependencies import pending_grouping
    annotation = PlanStep('annotation', 'annotate_scATAC_cell_types',
                          {'grouping_path': StepOutputRef('umap', 'matrix_path')}, depends_on=('umap',))
    assert pending_grouping(annotation, {s.step_id:s for s in plan.steps},
                            {s.step_id:s.result for s in run.steps if s.result}, {}) == 'search'

    trial = run.steps[1].result['parameters']['parameter_selection']['nearest'][0]['trial']
    accepted = app.submit_turn('target', 'accept-pipeline', '', expected_generation=1,
        rerun_revision_id=revision.revision_id, parameter_overrides=[dict(
            tool='run_scanpy', native_function='tl.leiden', step_id='search',
            argument='target_candidate_trial', value=trial)])
    assert accepted.status == 'succeeded', accepted.to_dict()
    next_revision = sessions.load('target').revisions[-1]
    sequel = app._application.run_store.load(next_revision.run_id)
    assert [s.step_id for s in sequel.steps] == ['search', 'umap', 'evaluation']
    assert sequel.steps[-1].result['n_predicted_clusters'] == 3
    assert any(item.name == 'evaluation' for item in next_revision.outputs)
