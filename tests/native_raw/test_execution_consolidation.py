"""Production catalog/semantic contracts; real native numerical work on small inputs."""
import hashlib
import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from agent.application import InteractiveAgentApplication
from agent.application.structured_parameters import result_parameters
from agent.orchestration import AgentRequest, LLMPlanner, PlanningModelProfile, build_default_tool_registry
from agent.providers import PlanningModelFactoryRegistry
from agent.schemas import PriorOutputRef
from agent.tools.analysis.native_matrix import SNAPATAC2, SCANPY, EPISCANPY


def test_catalog_retires_agent_implementations_and_retains_native_methods():
    registry = build_default_tool_registry()
    for tool in ('build_cell_neighbors', 'cluster_cells', 'compute_cell_umap'):
        assert tool not in registry.names()
        from agent.orchestration.registry import UnknownToolError
        with pytest.raises(UnknownToolError): registry.get(tool)
    for owner in (SCANPY, EPISCANPY):
        assert {'pp.neighbors', 'tl.leiden', 'tl.umap'} <= owner.FUNCTIONS.keys()
        assert 'resolution' in owner.FUNCTIONS['tl.leiden']
        assert owner.native_arguments(dict(function_name='tl.leiden', kwargs={'resolution': 1.7}))['resolution'] == 1.7
    assert {'tl.pca', 'tl.dpt', 'tl.tsne', 'pp.log1p', 'pp.normalize_total'} <= EPISCANPY.FUNCTIONS.keys()
    assert {'pp.knn', 'tl.leiden', 'tl.umap', 'tl.dbscan'} <= SNAPATAC2.FUNCTIONS.keys()
    assert {'pp.tfidf', 'pp.lsi', 'tl.louvain', 'tl.kmeans', 'tl.hc', 'tl.rank_features'} <= EPISCANPY.FUNCTIONS.keys()
    assert {'pp.pca', 'tl.diffmap', 'tl.dpt', 'tl.paga', 'tl.tsne'} <= SCANPY.FUNCTIONS.keys()
    assert {'run_signac', 'run_macs3', 'call_scATAC_peaks', 'run_chromvar', 'compute_motif_accessibility',
            'run_motifmatchr', 'run_cicero', 'run_cicero_cds', 'run_archr', 'run_monalisa', 'run_chromap'} <= set(registry.names())

    for consumer in ('annotate_scATAC_cell_types', 'call_scATAC_peaks', 'evaluate_cell_clustering'):
        assert any(p.accepts_output(o) for p in registry.get(consumer).input_ports.values()
                   for o in registry.get('run_snapatac2').semantic_planning.producer_ports)


class Model:
    model_id = 'scripted-consolidation'

    def __init__(self, embedding=False, infer=False, umap=True, package="snapatac2", retain_neighbors=False):
        self.package = package
        self.embedding, self.infer, self.umap = embedding, infer, umap
        self.retain_neighbors = retain_neighbors
        self.calls = []

    def complete(self, *, prompt, response_schema):
        value = json.loads(prompt)
        self.calls.append(value)
        if 'turn_schema_version' in value:
            return json.dumps(dict(turn_schema_version=1, decision=dict(kind='execute_plan', target='run_' + self.package)))
        steps = []
        if self.infer:
            steps.append(dict(step_id='embed', tool='extract_cell_embeddings', sources=[
                dict(target='method', source=dict(kind='input', input='method')),
                dict(target='assembly', source=dict(kind='input', input='assembly')),
                dict(target='dataset', source=dict(kind='input', input='input_path')),
                dict(target='species', source=dict(kind='input', input='species'))], control_dependencies=[]))
        if self.package == 'snapatac2':
            operations = ([] if self.embedding else [('features', 'pp.select_features'), ('spectral', 'tl.spectral')])
            operations += [('neighbors', 'pp.knn')]
        else:
            operations = ([] if self.embedding else [('pca', 'pp.pca' if self.package == 'scanpy' else 'tl.pca')])
            operations += [('neighbors', 'pp.neighbors')]
        operations += [('clusters', 'tl.leiden')]
        if self.umap:
            operations += [('umap', 'tl.umap')]
        for name, fn in operations:
            source = (dict(kind='step_port', step=steps[-1]['step_id'], source_port='dataset') if steps
                      else dict(kind='input', input='input_path'))
            sources = [dict(target='dataset', source=source),
                dict(target='function_name', source=dict(kind='registered_choice', choice=fn))]
            if fn in ('pp.knn', 'pp.neighbors') or fn == 'tl.umap' and self.package == 'snapatac2':
                sources.append(dict(target='use_rep', source=dict(kind='registered_choice',
                    choice='X_epizoo' if self.embedding else 'X_spectral' if self.package == 'snapatac2' else 'X_pca')))
            steps.append(dict(step_id=name, tool='run_' + self.package, sources=sources, control_dependencies=[]))
        products = [dict(name='analysis', step_id='umap' if self.umap else 'clusters', product='dataset', use=[])]
        if self.retain_neighbors:
            products.append(dict(name='neighbor_matrix', step_id='neighbors', product='dataset', use=[]))
        return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=steps,
            **(dict(products=products) if 'products' in value else {}))))


@pytest.mark.parametrize('package', ['scanpy', 'episcanpy', 'snapatac2'])
def test_epizoo_producer_compiles_to_native_dataset_without_counts(tmp_path, package):
    registry = build_default_tool_registry()
    plan = LLMPlanner(Model(embedding=True, infer=True, package=package)).plan(AgentRequest('epizoo', 'Embed then cluster.',
        dict(input_path=str(tmp_path/'input.h5ad'), output_dir=str(tmp_path/'out'), species='human', assembly='hg38', method='epizoo')), registry)
    assert [s.tool_name for s in plan.steps] == ['extract_cell_embeddings'] + ['run_' + package]*3
    assert plan.steps[1].arguments['input_path'].output_key == 'analysis_path'
    assert plan.steps[1].arguments['use_rep'] == 'X_epizoo'
    if package == 'snapatac2':
        assert plan.steps[-1].arguments['use_rep'] == 'X_epizoo'
    else:
        assert 'use_rep' not in plan.steps[-1].arguments
    assert 'tl.spectral' not in [s.arguments.get('function_name') for s in plan.steps]


@pytest.mark.parametrize('embedding', [False, True])
@pytest.mark.parametrize('package', ['snapatac2', 'scanpy', 'episcanpy'])
def test_native_plan_edit_read_download_and_exact_upstream_reuse(tmp_path, monkeypatch, embedding, package):
    runtime = Path('/home/likeyi/program/agent-data/resources/runtimes/native-matrix-1/env/bin/python')
    if not runtime.is_file():
        pytest.skip('Optional SnapATAC2 runtime unavailable')
    monkeypatch.setenv('AGENT_SNAPATAC2_PYTHON', str(runtime))
    _scanpy_runtime(monkeypatch)
    # Only the outer process boundary is simulated in this regression. The
    # installed package still runs in the real native subprocess. The external
    # acceptance run separately exercises the unmodified isolation owner.
    from agent.tools import _native_process
    monkeypatch.setattr(_native_process, 'call', lambda operation, arguments, local: local())
    # epiScanpy's native PCA default is 50 components; supply a fixture large
    # enough for that default instead of changing the native request.
    n_cells = 64 if package == 'episcanpy' and not embedding else 40
    ids = [f'cell-{i:03d}' for i in reversed(range(n_cells))]
    data = ad.AnnData(obs=pd.DataFrame(index=ids)) if embedding else ad.AnnData(
        sparse.csr_matrix(np.random.default_rng(4).poisson(.4, (n_cells, 71)).astype('float32')), obs=pd.DataFrame(index=ids))
    if embedding:
        data.obsm['X_epizoo'] = np.random.default_rng(8).normal(size=(n_cells, 512)).astype('float32')
    source = tmp_path/'source.h5ad'; data.write_h5ad(source); original = source.read_bytes()
    profile = PlanningModelProfile('consolidation', 'scripted', Model.model_id)
    model = Model(embedding=embedding, umap=False, package=package, retain_neighbors=True)
    app = InteractiveAgentApplication(tmp_path/'app', model_profiles=(profile,), default_profile_id=profile.profile_id,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _:model}))
    app.create_session('analysis')
    first = app.submit_turn('analysis', 'initial', 'Cluster the supplied representation.', expected_generation=0,
        execution_inputs=dict(input_path=str(source)))
    assert first.status == 'succeeded', first.to_dict()
    state = app._application.sessions.load('analysis'); revision = state.revisions[-1]
    run = app._application.run_store.load(revision.run_id)
    functions = [s.arguments['function_name'] for s in run.plan.steps]
    assert [s.result['function_name'] for s in run.steps] == [package + '.' + f for f in functions]
    assert functions[-2:] == ['pp.knn' if package == 'snapatac2' else 'pp.neighbors', 'tl.leiden']
    assert run.steps[-2].result['parameters']['kwargs']['use_rep'] == (
        'X_epizoo' if embedding else 'X_spectral' if package == 'snapatac2' else 'X_pca')
    downloads = app.scientific_artifact_handles('analysis', revision.revision_id)
    matrix_steps = {ref.source_step['step_id'] for ref in downloads if ref.filename.endswith('.h5ad')}
    assert matrix_steps == {'neighbors', 'clusters'}
    original_run = run.to_dict()
    pins = {p:p.read_bytes() for p in app._application._workspace.run_paths(run.run_id).scientific.rglob('*') if p.is_file()}
    fields = result_parameters(app._application.sessions, 'analysis', revision.revision_id)
    assert any(s['step_id'] == 'clusters' for s in fields['steps'])
    def summary_only(*, prompt, response_schema):
        assert 'dialogue_schema_version' in json.loads(prompt), 'Result edit invoked planning'
        return json.dumps(dict(support='supported', summary=[], paragraphs=[dict(
            kind='limitation', text='See the accepted result.', citations=[], comparisons=[])]))
    model.complete = summary_only
    result = app.submit_turn('analysis', 'edit', '', expected_generation=1, rerun_revision_id=revision.revision_id,
        parameter_overrides=[dict(tool='run_' + package, native_function='tl.leiden', step_id='clusters',
            argument='kwargs', value={'resolution': 1.7})])
    assert result.status == 'succeeded', result.to_dict()
    state = app._application.sessions.load('analysis'); edited = state.revisions[-1]
    later = app._application.run_store.load(edited.run_id)
    assert [s.step_id for s in later.steps] == ['clusters']
    assert isinstance(later.plan.steps[0].arguments['input_path'], PriorOutputRef)
    assert later.steps[0].result['parameters']['kwargs']['resolution'] == 1.7
    assert edited.parent_revision_id == revision.revision_id
    assert all(p.read_bytes() == raw for p,raw in pins.items())
    assert app._application.run_store.load(revision.run_id).to_dict() == original_run
    output = ad.read_h5ad(later.steps[0].result['matrix_path'])
    assert output.obs_names.tolist() == ids
    if embedding:
        assert output.X is None and output.n_vars == 0
        np.testing.assert_array_equal(output.obsm['X_epizoo'], data.obsm['X_epizoo'])
    else:
        assert (output.X != data.X).nnz == 0
    from agent.tools.analysis.categorical import observations
    observed_ids, labels = observations(later.steps[0].result['matrix_path'], later.steps[0].result['matrix_sha256'], 'leiden')
    assert list(observed_ids) == ids and len(labels) == n_cells
    artifact = next(a for a in app.scientific_artifact_handles('analysis', edited.revision_id) if a.filename.endswith('.h5ad'))
    download = app.prepare_scientific_artifact('analysis', edited.revision_id, artifact.handle)
    try:
        (tmp_path/'download.h5ad').write_bytes(b''.join(download.iter_chunks()))
    finally:
        download.close()
    delivered = ad.read_h5ad(tmp_path/'download.h5ad')
    assert delivered.obs_names.tolist() == ids
    assert source.read_bytes() == original



@pytest.mark.parametrize('integrated', [False, True])
def test_epizoo_export_preserves_values_and_checks_completed_size(tmp_path, integrated):
    from io import BytesIO
    from agent.application.analysis_delivery import create_analysis_export, create_integrated_export, EXPORT_KEY
    from agent.tools.analysis.h5ad_delivery import H5ADExportLimitError

    values = np.random.default_rng(3).normal(size=(3,512)).astype('float32')
    source = tmp_path/'embedding.h5ad'
    ad.AnnData(obs=pd.DataFrame(index=['c3','c1','c2']), obsm={'X_epizoo':values}).write_h5ad(source)
    before = source.read_bytes()
    manifest = dict(stage='embedding', n_cells=3)
    original = BytesIO()
    counts = np.array([[1, 0], [2, 4], [0, 3]], dtype=np.uint32)
    if integrated:
        original_data = ad.AnnData(
            X=counts,
            obs=pd.DataFrame(index=['c3', 'c1', 'c2']),
            var=pd.DataFrame(index=['peak-2', 'peak-1']),
            uns={'private_path': '/private/original.h5ad'},
        )
        with h5py.File(original, 'w') as handle:
            ad.io.write_elem(handle, '/', original_data)
        manifest['original_source'] = {'sha256': hashlib.sha256(original.getvalue()).hexdigest()}

    def export(destination, max_bytes):
        with source.open('rb') as supplied:
            if integrated:
                create_integrated_export(supplied, original, destination, manifest,
                    source_sha256=hashlib.sha256(before).hexdigest(), max_bytes=max_bytes)
            else:
                create_analysis_export(supplied, destination, manifest,
                    source_sha256=hashlib.sha256(before).hexdigest(), max_bytes=max_bytes)

    destination = BytesIO()
    export(destination, 1024 * 1024)
    delivered = ad.read_h5ad(destination)
    if integrated:
        assert delivered.var_names.tolist() == ['peak-2', 'peak-1']
        np.testing.assert_array_equal(delivered.X, counts)
        assert 'private_path' not in delivered.uns
    else:
        assert delivered.X is None and delivered.n_vars == 0
    assert delivered.obs_names.tolist()==['c3','c1','c2']
    np.testing.assert_array_equal(delivered.obsm['X_epizoo'],values)
    assert not delivered.uns[EXPORT_KEY]['clustering_present']
    too_small = BytesIO()
    with pytest.raises(H5ADExportLimitError):
        export(too_small, destination.getbuffer().nbytes - 1)
    assert too_small.getbuffer().nbytes == 0
    assert source.read_bytes()==before


@pytest.mark.parametrize('owner,function', [(SCANPY, 'pp.neighbors'), (EPISCANPY, 'pp.neighbors'),
    (SNAPATAC2, 'pp.knn')])
def test_representation_binding_uses_the_selected_native_parameter(owner, function):
    assert owner.native_arguments(dict(function_name=function, use_rep='X_epizoo')) == {'use_rep': 'X_epizoo'}
    assert owner.native_arguments(dict(function_name=function, use_rep='X_epizoo',
        kwargs={'use_rep': 'researcher_embedding'})) == {'use_rep': 'researcher_embedding'}
    with pytest.raises(ValueError, match='native use_rep'):
        owner.native_arguments(dict(function_name='tl.leiden', use_rep='X_epizoo'))
    if owner is not SNAPATAC2:
        with pytest.raises(ValueError, match='native use_rep'):
            owner.native_arguments(dict(function_name='tl.umap', use_rep='X_epizoo'))


class DependencyModel:
    """Fixed provider responses; the production compiler owns all binding."""
    model_id = 'scripted-native-dependencies'

    def __init__(self, operations):
        self.operations = operations

    def complete(self, **kwargs):
        steps = []
        for index, (package, function, parameters) in enumerate(self.operations):
            step = 'step' + str(index)
            sources = [dict(target='function_name', source=dict(kind='registered_choice', choice=function)),
                dict(target='dataset', source=dict(kind='step_port', step=steps[-1]['step_id'], source_port='dataset')
                    if steps else dict(kind='input', input='input_path'))]
            if parameters:
                sources.append(dict(target='kwargs', source=dict(kind='input',
                    input=function)))
            steps.append(dict(step_id=step, tool='run_' + package, sources=sources, control_dependencies=[]))
        return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=steps)))


@pytest.mark.parametrize('method', ['paga', 'dpt'])
def test_native_prerequisite_composition(tmp_path, monkeypatch, method):
    from agent.application import ResearchAgentApplication, ApplicationStatus
    from agent.tools import _native_process
    monkeypatch.setattr(_native_process, 'call', lambda operation, arguments, local: local())
    _scanpy_runtime(monkeypatch)
    run_dependency_composition(tmp_path, method)


def run_dependency_composition(tmp_path, method):
    """Also called by isolated acceptance, without the test's process-boundary stub."""
    from agent.application import ResearchAgentApplication, ApplicationStatus
    source = tmp_path / 'source.h5ad'
    data = ad.AnnData(sparse.csr_matrix(np.random.default_rng(17).poisson(2, (60, 24)).astype('float32')),
        obs=pd.DataFrame(index=[f'c{i}' for i in range(60)]))
    data.uns['iroot'] = 3  # A supplied fixture root, never inferred by the planner.
    data.write_h5ad(source)
    before = source.read_bytes()
    operations = ([('scanpy', 'pp.pca', {'n_comps': 10}),
        ('scanpy', 'pp.neighbors', {'use_rep': 'X_pca', 'n_neighbors': 8}),
        ('scanpy', 'tl.leiden', {'resolution': 0.8}),
        ('scanpy', 'tl.paga', {'groups': 'leiden'})] if method == 'paga' else [
        ('episcanpy', 'tl.pca', {'n_comps': 10}),
        ('episcanpy', 'pp.neighbors', {'use_rep': 'X_pca', 'n_neighbors': 8}),
        ('scanpy', 'tl.diffmap', {'n_comps': 8}),
        ('episcanpy', 'tl.dpt', {'n_dcs': 6})])
    inputs = {'input_path': str(source)}
    inputs.update({'run_' + p + '__' + f.replace('.', '_') + '__kwargs': kw for p, f, kw in operations})
    profile = PlanningModelProfile('dependency', 'scripted', DependencyModel.model_id)
    app = ResearchAgentApplication(tmp_path / 'app', primary_planning_profile=profile,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: DependencyModel(operations)}))
    assert isinstance(app.runtime.planner, LLMPlanner)
    result = app.run(AgentRequest(method, 'Execute the supplied native dependency composition.', inputs))
    assert result.status is ApplicationStatus.SUCCEEDED, result.to_dict()
    run = result.run_result
    assert [s.result['function_name'] for s in run.steps] == [p + '.' + f for p, f, _ in operations]
    expected = hashlib.sha256(before).hexdigest()
    for index, step in enumerate(run.steps):
        if step.result.get('execution_unit'):
            assert 'matrix_path' not in step.result
        else:
            assert step.result['source_identity']['sha256'] == expected
            expected = step.result['matrix_sha256']
        assert dict(step.result['parameters']['kwargs']) == operations[index][2]
    out = ad.read_h5ad(run.steps[-1].result['matrix_path'])
    assert out.obs_names.equals(data.obs_names) and (out.X != data.X).nnz == 0
    assert source.read_bytes() == before
    if method == 'paga':
        assert 'connectivities' in out.obsp and 'connectivities' in out.uns['paga']
        assert 'leiden' in out.obs
    else:
        assert out.uns['iroot'] == 3 and 'X_diffmap' in out.obsm
        assert np.isfinite(out.obs['dpt_pseudotime']).all()
        assert out.obs['dpt_pseudotime'].iloc[3] == 0
    return result.to_dict()


def _scanpy_runtime(monkeypatch):
    runtime = Path('/home/likeyi/program/agent-data/resources/runtimes/episcanpy-0.4.0/env/bin/python')
    if not runtime.is_file():
        pytest.skip('Optional Scanpy/epiScanpy runtime unavailable')
    for package in ('SCANPY', 'EPISCANPY'):
        monkeypatch.setenv('AGENT_' + package + '_PYTHON', str(runtime))


@pytest.mark.parametrize('cancel', [False, True])
def test_failed_run_partition_members_feed_a_later_analysis(tmp_path, monkeypatch, cancel):
    from dataclasses import replace
    from agent.application import OutputSelection
    from agent.application.result_reading import dependency, handoff
    from agent.application.turn_context import revision_results
    from agent.orchestration.prior_outputs import prior_output_store, resolve, validate_binding, validated_output
    from agent.schemas import AgentPlan, AgentRequest, PlanStep, PriorOutputRef, StepStatus
    from agent.schemas.verification_authority import AuthorityError
    from agent.tools import _native_process
    from agent.tools.analysis.native_matrix import SCANPY

    _scanpy_runtime(monkeypatch)
    app = InteractiveAgentApplication(tmp_path/'workspace', model_profiles=(), default_profile_id=None)
    app.create_session('session')
    service = app._application
    store = service.run_store
    root = service._workspace.run_paths('groups:run').scientific
    source = tmp_path/'samples.h5ad'
    obs = pd.DataFrame({'batch': ['a','a','a','b','b','b']}, index=list('abcdef'))
    ad.AnnData(sparse.eye(6, format='csr', dtype='f4'), obs=obs).write_h5ad(source)
    split = PlanStep('split', 'split_cells', dict(input_path=str(source), output_dir=str(root/'split'),
        method='groupwise', field='batch'), materialize=True)
    unrelated = PlanStep('other', 'run_scanpy', dict(input_path=str(source), output_dir=str(root/'other'),
        function_name='pp.pca'), ('split',))
    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise ValueError('Controlled independent failure')
        if cancel:
            update = service.runtime._update_state
            def cancel_after_split(*args, **kwargs):
                saved = update(*args, **kwargs)
                if saved.steps and saved.steps[0].status is StepStatus.SUCCEEDED and saved.lifecycle_status.value == 'RUNNING':
                    service.cancel(saved.run_id)
                return saved
            patch.setattr(service.runtime, '_update_state', cancel_after_split)
        patch.setattr(SCANPY, 'native', fail)
        from agent.application.scientific_task import bound_operation
        state = service.sessions.run('session', 'partition', AgentRequest('groups', 'Split and analyze', {}),
            [OutputSelection('Subsets', 'split', 'manifest_path'), OutputSelection('PCA', 'other', 'matrix_path')],
            expected_generation=0, operations=[bound_operation(s.step_id, s.tool_name, s.arguments,
            service.sessions._application.registry, s.depends_on) for s in (split, unrelated)])
    assert state.turn('partition').status == ('cancelled' if cancel else 'failed')
    assert state.results == (state.turn('partition'),)
    run = store.load('groups:run')
    assert run.steps[0].verification.passed and run.steps[1].status is not StepStatus.SUCCEEDED
    assert run.lifecycle_status.value == ('CANCELLED' if cancel else 'FAILED')
    from agent.orchestration.prior_outputs import bindings_for_outputs
    products = [b for _, bindings in bindings_for_outputs(state.turn('partition').outputs, store, service.registry)
                for b in bindings]
    assert [b.source_port for b in products] == ['partition', 'dataset_1', 'dataset_2']
    _, first, second = products
    assert first.manifest_sha256 == second.manifest_sha256
    with pytest.raises(AuthorityError):
        validate_binding(replace(second, source_port='dataset_3'), store=store, registry=service.registry)
    with pytest.raises(AuthorityError):
        validate_binding(replace(second, accepted_step_sha256='f'*64), store=store, registry=service.registry)
    root = service._workspace.run_paths('analysis:run').scientific
    pca = PlanStep('pca', 'run_scanpy', dict(function_name='pp.pca', kwargs={'n_comps': 1},
        output_dir=str(root/'pca'), input_path=PriorOutputRef(second, 'dataset_2_path')))
    state = service.sessions.run('session', 'continue', AgentRequest('analysis', 'Analyze the second subset', {}),
        [OutputSelection('Second subset PCA', 'pca', 'matrix_path')], expected_generation=0,
        operations=[bound_operation(s.step_id, s.tool_name, s.arguments,
            service.sessions._application.registry, s.depends_on) for s in (pca,)])
    assert state.turn('continue').status == 'activated', store.load('analysis:run').errors
    assert dependency(store, 'analysis:run', 'pca', 'input_path') == ('groups:run', 'split')
    assert handoff(store, 'analysis:run', 'pca')['file']['path'] == store.load('analysis:run').steps[0].result['matrix_path']
    results = revision_results(service.sessions, state, state.results[-1])
    assert {r['tool'] for r in results} == {'run_scanpy'}
    assert len({r['handle'] for r in results}) == len(results) == len(state.results[-1].outputs)
    assert ad.read_h5ad(store.load('analysis:run').steps[0].result['matrix_path']).obs_names.tolist() == list('def')
    assert store.load('groups:run').lifecycle_status == run.lifecycle_status

    with pytest.raises(AuthorityError):
        validated_output(second, store=store, registry=service.registry, output_key='dataset_1_path')
    reader = InteractiveAgentApplication(tmp_path/'workspace', model_profiles=(), default_profile_id=None)
    rid = state.turn('partition').revision_id
    assert reader.revision('session', rid).revision_id == rid
    evidence = reader.evidence('session', rid, 'Subsets')
    assert evidence.status == 'available', evidence
    assert evidence.source.step_pointer == '/steps/0'
    assert reader.evidence('session', rid, 'PCA').status == 'unavailable'
    member = Path(run.steps[0].result['dataset_2_path'])
    handles = reader.scientific_artifact_handles('session', rid)
    item = next(a for a in handles if a.filename == member.name)
    with reader.prepare_scientific_artifact('session', rid, item.handle) as downloaded:
        saved = tmp_path/'reopened.h5ad'
        saved.write_bytes(b''.join(downloaded.iter_chunks()))
    assert ad.read_h5ad(saved).obs_names.tolist() == list('def')
    member.write_bytes(b'changed')
    with prior_output_store(store):
        with pytest.raises(ValueError):
            resolve(PriorOutputRef(second, 'dataset_2_path'), registry=service.registry)
        member.unlink()
        with pytest.raises((ValueError, OSError)):
            resolve(PriorOutputRef(second, 'dataset_2_path'), registry=service.registry)
