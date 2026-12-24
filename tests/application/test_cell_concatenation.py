"""Native equivalence and offline AI Research delivery for observation concatenation."""
import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from agent.application import InteractiveAgentApplication
from agent.orchestration import PlanningModelProfile, build_default_tool_registry
from agent.orchestration.concat_registry import prepare_operation
from agent.orchestration.scientific_inputs import OperationPreparationContext, ScientificInputRequired
from agent.providers import PlanningModelFactoryRegistry
from agent.tools.analysis import cell_concatenation as owner


def datasets(root, features):
    paths = []
    for i, names in enumerate(features):
        path = root / f'{i}.h5ad'
        data = ad.AnnData(sparse.csr_matrix([[i + 1, i + 2]]),
            obs=pd.DataFrame({'study': [f's{i}'], f'extra{i}': [i]}, index=['barcode']),
            var=pd.DataFrame({'name': list(names)}, index=list(names)), uns={'shared': 'yes'})
        data.layers['counts'] = data.X.copy()
        data.write_h5ad(path)
        paths.append(str(path))
    return paths


@pytest.mark.parametrize('options', [{}, dict(join='outer', merge='first', uns_merge='same',
    index_unique='-', keys=['c', 'a', 'b'], label='dataset', fill_value=3)])
def test_native_equivalence(tmp_path, options):
    paths = datasets(tmp_path, ['ab', 'bc', 'cb'])
    if not options:
        paths.pop()
    args = {f'input_{i}_path': path for i, path in enumerate(paths, 1)}
    registry = build_default_tool_registry()
    context = OperationPreparationContext(registry.get(owner.TOOL), 'combine', registry, {}, {}, {}, [], None, None, {})
    with pytest.raises(ScientificInputRequired) as exc:
        prepare_operation(args, context)
    assert exc.value.requirements[0].choices == ('inner', 'outer')
    assert prepare_operation(dict(args, join='inner'), context)['join'] == 'inner'
    result = owner._execute(dict(args, output_dir=tmp_path/'out', **options), 'fixture')
    assert result['parameters']['join'] == options.get('join', 'inner')
    actual = ad.read_h5ad(result['matrix_path'])
    expected = ad.concat([ad.read_h5ad(path) for path in paths], **options)
    pd.testing.assert_frame_equal(actual.obs, expected.obs)
    pd.testing.assert_frame_equal(actual.var.astype(object), expected.var.astype(object))
    assert actual.uns == expected.uns
    assert sparse.issparse(actual.X) and (actual.X != expected.X).nnz == 0
    assert (actual.layers['counts'] != expected.layers['counts']).nnz == 0


def test_order_and_source_label_collision(tmp_path):
    from agent.application.local_resources import LocalResourceAdmission
    from agent.application.turn_decisions import Execute, InputRole

    paths = datasets(tmp_path, ['ab', 'ba'] * 6)
    data = ad.read_h5ad(paths[1])
    data.obs['dataset'] = 'original'
    data.write_h5ad(paths[1])
    resources = LocalResourceAdmission(tmp_path/'workspace', approved_source_roots=(tmp_path,))
    ids = [resources.register(f'sample-{i}', path, label=f'Sample {i}', attribution='synthetic').resource_id
           for i, path in enumerate(paths)]
    group = resources.compose_group(ids, attachment_candidates=True)
    decision = Execute(owner.TOOL, roles=tuple(InputRole(owner.TOOL, f'dataset_{i+1}', f'source.{i}')
                                              for i in range(len(paths))))
    args = resources.bind_group(group, [vars(role) for role in decision.roles]).execution_inputs
    registry = build_default_tool_registry()
    context = OperationPreparationContext(registry.get(owner.TOOL), 'combine', registry, {}, {}, {}, [], None, None, {})
    assert prepare_operation(args, context) == args
    assert owner.sources(dict(sorted(args.items()))) == paths
    with pytest.raises(ScientificInputRequired) as exc:
        prepare_operation(dict(args, source_label='dataset'), context)
    assert exc.value.requirements[0].argument == 'label'
    result = owner._execute(dict(args, output_dir=tmp_path/'out', label='batch', index_unique='-'), 'fixture')
    combined = ad.read_h5ad(result['matrix_path'])
    assert combined.obs.study.tolist() == [f's{i}' for i in range(len(paths))]
    assert combined.obs.batch.tolist() == list(map(str, range(len(paths))))


class Planner:
    model_id = 'offline-concat'
    target = owner.TOOL
    reuse = False
    keep = None

    def complete(self, *, prompt, response_schema):
        public = json.loads(prompt)
        if 'turn_schema_version' in public:
            decision = dict(kind='execute_plan', target=self.target, context='current')
            if self.target == 'split_cells':
                decision.update(context='new', roles=[dict(tool=self.target, port='dataset', source='source.0')],
                    arguments=[
                        dict(tool=self.target, argument='method', literal='按数据集来源拆分', value='groupwise',
                             evidence='按数据集来源拆分'),
                        dict(tool=self.target, argument='field', literal='数据集来源', value='dataset',
                             source='source.0', mode='offered', evidence='按数据集来源拆分'),
                        dict(tool=self.target, argument='n_subsets', native_function=None, literal='两个', value='2',
                             evidence='拆分成两个独立的 H5AD 文件')])
            elif self.reuse:
                decision['input_results'] = [group['handle'] for group in public['dialogue']['result_groups']
                                             if group['tool'] in (owner.TOOL, 'subset_cells', 'split_cells')]
            elif self.target == owner.TOOL:
                decision.update(context='new', roles=[dict(tool=owner.TOOL, port=f'dataset_{i}', source=f'source.{j}')
                                                      for i, j in enumerate([2, 0, 1], 1)])
            return json.dumps(dict(turn_schema_version=1, decision=decision))
        if 'semantic_prompt_version' in public:
            sources = []
            if self.target == 'split_cells':
                sources = [dict(target='dataset', source=dict(kind='input', input='input_path'))]
            elif self.reuse == 'split':
                members = [item for item in public['active_outputs']
                           if item['producer_tool'] == 'split_cells' and item['source_port'].startswith('dataset_')]
                sources = [dict(target=f'dataset_{i}', source=dict(kind='context', handle=item['handle']))
                           for i, item in enumerate(members, 1)]
            elif self.reuse:
                by_tool = {item['producer_tool']: item['handle'] for item in public['active_outputs']}
                sources = [dict(target=f'dataset_{i}', source=dict(kind='context', handle=by_tool[name]))
                           for i, name in enumerate(['subset_cells', owner.TOOL], 1)]
            elif self.target == owner.TOOL:
                sources = [dict(target=f'dataset_{i}', source=dict(kind='input', input=f'input_{i}_path'))
                           for i in range(1, 4)]
            step = dict(step_id='cells', tool=self.target, sources=sources, control_dependencies=[])
            offered = public['products'][step['tool']]
            port = offered.get('complete', 'dataset')
            assert port in offered['choices']
            keep = []
            if self.keep:
                old, = [o for o in public['research_context']['task']['retainable'] if o['name'] == self.keep]
                keep.append(old['name'])
            result = dict(name='Study s0 cells' if keep else 'cells', step_id=step['step_id'], product=port, use=[])
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[step],
                                                                  products=[result], retain=keep)))
        if 'dialogue_schema_version' in public:
            if public['focus'] == 'outcome':
                error = public['evidence']['outcome']['error']
                return json.dumps(dict(support='supported', paragraphs=[dict(kind='limitation',
                    text=error['message'], citations=[], comparisons=[])]))
            claim = next(row for row in public['evidence']['claims'] if row['field'] == 'n_cells')
            text = f"共有 {claim['value']} 个细胞。" if self.target == 'split_cells' else f"{claim['value']} cells."
            return json.dumps(dict(support='supported', paragraphs=[dict(kind='finding', text=text,
                citations=[claim['claim_id']], comparisons=[])]))
        raise AssertionError('Unexpected provider request')

    def close(self):
        pass


@pytest.fixture
def research(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_NATIVE_EXECUTION_BACKEND", "managed")
    monkeypatch.setenv("AGENT_NATIVE_MEMORY_BYTES", "2147483648")
    model = Planner()
    app = InteractiveAgentApplication(tmp_path/'workspace', approved_source_roots=(tmp_path,),
        model_profiles=(PlanningModelProfile('offline', 'scripted', model.model_id),),
        default_profile_id='offline', planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: model}))
    app.create_session('session')
    return app, model


def combine_registered(tmp_path, app):
    ids = [app.resources.register(f'dataset{i}', path, input_type='h5ad', label=f'Sample {i}',
        session_id='session', attribution='synthetic').resource_id
        for i, path in enumerate(datasets(tmp_path, ['ab', 'ba', 'ac', 'xy']))]
    group = app.resources.compose_group(ids, attachment_candidates=True)
    result = app.submit_turn('session', 'combine', 'Combine samples 2, 0 and 1, label dataset.', expected_generation=0,
        attachment_ids=ids, registered_input=group,
        parameter_overrides=[dict(tool=owner.TOOL, argument='label', value='dataset'),
                             dict(tool=owner.TOOL, argument='index_unique', value='-')])
    assert result.status == 'clarification', result.to_dict()
    outer = next(choice for choice in result.clarification_choices if choice.get('value') == 'outer')
    return app.submit_turn('session', 'choose', '', expected_generation=0,
        clarification_choice=dict(question_turn_id='combine', handle=outer['handle']))


def test_failed_report_keeps_accepted_matrix_independent_of_uploads(tmp_path, research, monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock
    from agent.application import service
    from agent.application.interactive import InteractiveBoundaryError
    from agent.application.matrix_delivery import MatrixDeliveryError
    from agent.tools import _native_process

    app, _ = research
    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    monkeypatch.setattr(service, '_publish_report', Mock(side_effect=OSError('report failure')))
    result = combine_registered(tmp_path, app)
    assert result.status == 'finalizing' and result.response.error.code == 'APP_REPORT_FAILED'
    for i in range(4):
        (tmp_path / f'{i}.h5ad').unlink()
    reader = InteractiveAgentApplication(tmp_path/'workspace', model_profiles=(), default_profile_id=None)
    sessions = reader._application.sessions
    state = sessions.load('session')
    turn = state.turn(result.turn_id)
    assert turn.run_result_sha256 and not turn.completion_files and not state.revisions
    binding, = sessions.recoverable_outputs(state, turn.turn_id)
    assert binding.tool_name == owner.TOOL
    item = next(a for a in reader.scientific_artifacts_for_turn('session', turn.turn_id)
                if a.filename.endswith('.h5ad'))
    with reader.prepare_turn_scientific_artifact('session', turn.turn_id, item.handle) as saved:
        target = tmp_path/'download.h5ad'
        target.write_bytes(b''.join(saved.iter_chunks()))
    assert ad.read_h5ad(target).obs.study.tolist() == ['s2', 's0', 's1']
    reader.create_session('other')
    with pytest.raises(InteractiveBoundaryError):
        reader.prepare_turn_scientific_artifact('other', turn.turn_id, item.handle)
    step, = reader._application.run_store.load(turn.run_id).steps
    path = Path(step.result['matrix_path'])
    path.write_bytes(b'x' * path.stat().st_size)
    with pytest.raises(MatrixDeliveryError):
        reader.prepare_turn_scientific_artifact('session', turn.turn_id, item.handle)
    assert sessions.load('session') == state


def test_research_download_and_reuse(tmp_path, research):
    app, model = research
    result = combine_registered(tmp_path, app)
    assert result.status == 'succeeded', result.to_dict()
    assert '3 cells.' in result.response.text, result.response
    artifact = next(a for a in app.scientific_artifact_handles('session', result.revision_id) if a.filename.endswith('.h5ad'))
    target = tmp_path/'download.h5ad'
    with app.prepare_scientific_artifact('session', result.revision_id, artifact.handle) as snapshot:
        target.write_bytes(b''.join(snapshot.iter_chunks()))
    data = ad.read_h5ad(target)
    assert set(data.var_names) == set('abc')
    assert data.obs.study.tolist() == ['s2', 's0', 's1']
    assert data.obs.dataset.tolist() == ['0', '1', '2']
    model.target = 'subset_cells'
    selected = app.submit_turn('session', 'subset', 'Keep s0.', expected_generation=1,
        parameter_overrides=[dict(tool=model.target, argument='criteria', value={'field_1':'study', 'in_1_1':'s0'})])
    assert selected.status == 'succeeded', selected.to_dict()
    step, = app._application.run_store.load(selected.run_id).steps
    assert step.result['n_cells'] == 1 and step.result['n_original_cells'] == 3

    model.target = owner.TOOL
    model.reuse = True
    combined = app.submit_turn('session', 'reuse', 'Combine the selected subset and the previous combined result.',
        expected_generation=2, selected_results=[dict(revision_id=r.revision_id, output_name=r.outputs[0].name,
            accepted_step_sha256=r.outputs[0].accepted_step_sha256) for r in app._application.sessions.load('session').revisions])
    assert combined.status == 'succeeded', combined.to_dict()
    reused, = app._application.run_store.load(combined.run_id).steps
    assert reused.result['n_cells'] == 4
    assert reused.resolved_arguments['input_1_path'] == step.result['matrix_path']


def split_samples(app, tmp_path, obs):
    path = tmp_path/'samples.h5ad'
    ad.AnnData(sparse.eye(3, format='csr'), obs=obs).write_h5ad(path, convert_strings_to_categoricals=False)
    resource = app.resources.register('samples', path, input_type='h5ad', label='Samples',
        session_id='session', attribution='synthetic')
    ids = [resource.resource_id]
    return app.submit_turn('session', 'split', '按数据集来源拆分成两个独立的 H5AD 文件', expected_generation=0,
        attachment_ids=ids, registered_input=app.resources.compose_group(ids, attachment_candidates=True))


def test_requested_count_conflicts_with_observed_groups(tmp_path, research):
    app, model = research
    model.target = 'split_cells'
    obs = pd.DataFrame({'dataset': ['B', 'A', 'C']}, index=['z', 'b', 'c'])
    result = split_samples(app, tmp_path, obs)
    assert result.status == 'failed', result.to_dict()
    assert result.revision_id is None
    assert 'One output per observed group yields 3 subsets, but 2 were requested' in result.response.text, result.to_dict()


def test_split_download_and_recombine(tmp_path, research):
    from pathlib import Path
    from fastapi.testclient import TestClient
    from agent.web.app import create_app

    app, model = research
    model.target = 'split_cells'
    text = '细胞🙂' * 10677 + '尾'
    obs = pd.DataFrame({'dataset': pd.Categorical(['B', 'A', 'B'], categories=['A', 'B', 'unused']),
                        'cell_sentences': [text, 'x' * 81113, text],
                        'notes': pd.Categorical([text, text, 'ok'])}, index=['z', 'b', 'c'])
    result = split_samples(app, tmp_path, obs)
    assert result.status == 'succeeded', result.to_dict()
    step, = app._application.run_store.load(result.run_id).steps
    assert '共有 3 个细胞。' in result.response.text, result.response
    assert step.result['parameters']['n_subsets'] == 2
    assert step.result['parameters']['allocation'] == 'per_value'
    assert step.result['parameters']['seed'] is None

    def download(client, revision, filename, accepted):
        artifact = next(a for a in app.scientific_artifact_handles('session', revision) if a.filename == filename)
        url = f'/api/v1/sessions/session/revisions/{revision}/scientific-artifacts/{artifact.handle}'
        if filename == 'combined.h5ad':
            app.create_session('other')
            assert client.get(url.replace('/sessions/session/', '/sessions/other/')).status_code == 404
            assert client.get(url.replace(artifact.handle, 'f' * 64)).status_code == 404
        response = client.get(url)
        assert response.status_code == 200, response.text[:500]
        assert response.headers['content-disposition'] == f'attachment; filename="{filename}"'
        assert response.headers['x-artifact-content-sha256'] == response.headers['x-artifact-source-sha256'] == artifact.sha256
        target = tmp_path/filename
        target.write_bytes(response.content)
        assert target.read_bytes() == Path(accepted).read_bytes()
        return ad.read_h5ad(target)

    with TestClient(create_app(app)) as client:
        for i, rows in enumerate([[0, 2], [1]], 1):
            actual = download(client, result.revision_id, f'subset-{i}.h5ad', step.result[f'dataset_{i}_path'])
            assert actual.obs_names.tolist() == obs.index[rows].tolist()
            assert actual.obs.cell_sentences.tolist() == obs.cell_sentences.iloc[rows].tolist()
            assert actual.obs.notes.tolist() == obs.notes.iloc[rows].tolist()
        model.target = owner.TOOL
        model.reuse = 'split'
        combined = app.submit_turn('session', 'recombine', 'Combine the two partition results.', expected_generation=1)
        assert combined.status == 'succeeded', combined.to_dict()
        reused, = app._application.run_store.load(combined.run_id).steps
        actual = download(client, combined.revision_id, 'combined.h5ad', reused.result['matrix_path'])
        assert actual.obs_names.tolist() == ['z', 'c', 'b']
        assert actual.obs.cell_sentences.tolist() == [text, text, 'x' * 81113]


def test_failed_continuous_unit_keeps_only_its_published_input(tmp_path, research, monkeypatch):
    from unittest.mock import Mock
    from agent.application import OutputSelection
    from agent.orchestration.prior_outputs import validate_binding
    from agent.schemas import AgentPlan, AgentRequest, PlanStep, StepOutputRef, StepStatus
    from agent.tools import _native_process
    from agent.tools.analysis.native_matrix import SCANPY

    app, _ = research
    service = app._application
    root = service._workspace.run_paths('chain:run').scientific
    a, b = datasets(tmp_path, ['ab', 'ab'])
    concat = PlanStep('combine', owner.TOOL, dict(input_1_path=a, input_2_path=b,
        output_dir=str(root/'combine'), index_unique='-'))

    def scanpy(name, function, source):
        return PlanStep(name, 'run_scanpy', dict(function_name=function, output_dir=str(root/name),
            input_path=StepOutputRef(source, 'matrix_path'),
            input_sha256=StepOutputRef(source, 'matrix_sha256')), (source,))

    fail = Mock(side_effect=ValueError('Controlled failure inside the continuous Scanpy unit'))

    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    monkeypatch.setattr(SCANPY, 'native', fail)
    plan = AgentPlan('p', 'chain', 'fixture', (concat, scanpy('pca', 'pp.pca', 'combine'),
                                              scanpy('graph', 'pp.neighbors', 'pca')))
    state = service.sessions.run('session', 'first', AgentRequest('chain', 'Combine and analyze', {}),
        [OutputSelection('graph', 'graph', 'matrix_path')], expected_generation=0, prepared_plan=plan)
    turn = state.turn('first')
    run = service.run_store.load(turn.run_id)
    assert turn.status == 'failed' and not state.revisions
    combined, intermediate, failed = run.steps
    assert intermediate.status is StepStatus.SKIPPED and intermediate.result is None
    fail.assert_called_once()
    assert combined.verification.passed and failed.status is StepStatus.FAILED
    assert failed.resolved_arguments['continuous_operations'][0]['step_id'] == 'graph'
    assert failed.resolved_arguments['input_path'] == combined.result['matrix_path']
    assert [str(p) for p in root.rglob('*.h5ad')] == [combined.result['matrix_path']]
    binding, = service.sessions.recoverable_outputs(state, turn.turn_id)
    assert (binding.step_id, binding.source_port) == ('combine', 'dataset')
    assert validate_binding(binding, store=service.run_store, registry=service.registry) == combined
    items = app.scientific_artifacts_for_turn('session', turn.turn_id)
    assert {item.source_step['step_id'] for item in items} == {'combine'}
    matrix, = [item for item in items if item.filename.endswith('.h5ad')]
    with app.prepare_turn_scientific_artifact('session', turn.turn_id, matrix.handle) as saved:
        target = tmp_path/'download.h5ad'
        target.write_bytes(b''.join(saved.iter_chunks()))
    assert ad.read_h5ad(target).obs.study.tolist() == ['s0', 's1']


@pytest.mark.parametrize('size', [4, 8])
@pytest.mark.parametrize('published', [True, False])
def test_collection_shares_membership_and_identity(tmp_path, research, monkeypatch, size, published):
    from unittest.mock import Mock
    from agent.application import OutputSelection, service
    from agent.orchestration import prior_outputs
    from agent.orchestration.registry import ToolSpec
    from agent.schemas import AgentPlan, AgentRequest, PlanStep
    from agent.schemas.verification_authority import AuthorityError
    from agent.tools import _native_process

    app, _ = research
    backend = app._application
    root = backend._workspace.run_paths('split:run').scientific
    source = tmp_path/'groups.h5ad'
    groups = [f'group{i}' for i in range(size)]
    obs = pd.DataFrame({'batch': groups}, index=groups)
    ad.AnnData(sparse.eye(size, format='csr'), obs=obs).write_h5ad(source)
    step = PlanStep('parts', 'split_cells', dict(input_path=str(source), output_dir=str(root/'parts'),
        method='groupwise', field='batch'))
    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    if not published:
        monkeypatch.setattr(service, '_publish_report', Mock(side_effect=OSError('report failure')))
    state = backend.sessions.run('session', 'first', AgentRequest('split', 'Split cells', {}),
        [OutputSelection('split', 'parts', 'manifest_path')], expected_generation=0,
        prepared_plan=AgentPlan('p', 'split', 'fixture', (step,)))
    turn = state.turn('first')
    constructed = []
    member = ToolSpec.collection_member

    def counted(spec, *args, **kwargs):
        port = member(spec, *args, **kwargs)
        if port:
            constructed.append(port.name)
        return port

    monkeypatch.setattr(ToolSpec, 'collection_member', counted)
    digest = Mock(wraps=prior_outputs.accepted_step_digest)
    monkeypatch.setattr(prior_outputs, 'accepted_step_digest', digest)
    if published:
        from agent.application.interactive import InteractiveBoundaryError
        from agent.application.matrix_delivery import MatrixDeliveryError
        assert turn.status == 'activated'
        revision = state.active_revision_id
        load = Mock(wraps=backend.run_store.load)
        monkeypatch.setattr(backend.run_store, 'load', load)
        source.unlink()
        files = [item for item in app.scientific_artifact_handles('session', revision)
                 if item.filename.endswith('.h5ad')]
        assert len(files) == size
        assert len(constructed) <= size and load.call_count == digest.call_count == 1
        constructed.clear()
        last = files[-1]
        assert tuple(last.source_step['output_names']) == ('split', state.revisions[-1].outputs[-1].name)
        target = root / 'parts' / last.filename
        with app.prepare_scientific_artifact('session', revision, last.handle) as saved:
            downloaded = tmp_path / 'download.h5ad'
            downloaded.write_bytes(b''.join(saved.iter_chunks()))
        assert load.call_count == digest.call_count == 2 and not constructed
        assert ad.read_h5ad(downloaded).obs_names.tolist() == [groups[-1]]
        app.create_session('other')
        with pytest.raises(InteractiveBoundaryError):
            app.prepare_scientific_artifact('other', revision, last.handle)
        target.write_bytes(b'x' * target.stat().st_size)
        with pytest.raises(MatrixDeliveryError):
            app.prepare_scientific_artifact('session', revision, last.handle)
        with app.prepare_scientific_artifact('session', revision, files[0].handle) as saved:
            downloaded.write_bytes(b''.join(saved.iter_chunks()))
        assert ad.read_h5ad(downloaded).obs_names.tolist() == [groups[0]]
        return

    assert turn.status == 'run_succeeded' and not state.revisions
    bindings = backend.sessions.recoverable_outputs(state, turn.turn_id)
    expected = [f'dataset_{i}' for i in range(1, size + 1)]
    assert [b.source_port for b in bindings] == ['partition', *expected]
    items = app.scientific_artifacts_for_turn('session', turn.turn_id)
    assert len([i for i in items if i.filename.endswith('.h5ad')]) == size
    assert constructed == expected * 2  # Once per independent discovery.
    assert digest.call_count == 2
    assert prior_outputs.bind_output(backend.run_store, backend.registry, turn.run_id,
                                     'parts', expected[-1]) == bindings[-1]
    with pytest.raises(AuthorityError):
        prior_outputs.bind_output(backend.run_store, backend.registry, turn.run_id, 'parts', f'dataset_{size + 1}')


def test_keep_combined_result_alongside_a_subset(tmp_path, research, monkeypatch):
    from agent.tools import _native_process
    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    app, model = research
    combined = combine_registered(tmp_path, app)
    assert combined.status == 'succeeded'
    original, = app._application.sessions.load('session').revisions[0].outputs
    model.target = 'subset_cells'
    model.keep = original.name
    view = app.submit_turn('session', 'subset', 'Select study s0 and keep the combined population alongside it.',
        expected_generation=1, parameter_overrides=[dict(tool=model.target, argument='criteria',
            value={'field_1':'study', 'in_1_1':'s0'})])
    assert view.status == 'succeeded', view.to_dict()
    subset, retained = app._application.sessions.load('session').revisions[-1].outputs
    assert retained == original
    assert subset.name == 'Study s0 cells' and subset.run_id == view.run_id
