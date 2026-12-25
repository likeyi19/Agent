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
    args = dict(input_paths=paths)
    registry = build_default_tool_registry()
    context = OperationPreparationContext(registry.get(owner.TOOL), 'combine', registry, {}, {}, {}, [], None, None)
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
    from agent.application.turn_decisions import interpret

    paths = datasets(tmp_path, ['ab', 'ba'] * 19)
    data = ad.read_h5ad(paths[1])
    data.obs['dataset'] = 'original'
    data.write_h5ad(paths[1])
    resources = LocalResourceAdmission(tmp_path/'workspace', approved_source_roots=(tmp_path,))
    ids = [resources.register(f'sample-{i}', path, label=f'Sample {i}', attribution='synthetic').resource_id
           for i, path in enumerate(paths)]
    group = resources.compose_group(ids, attachment_candidates=True)
    from agent.application.local_resources import group_sources
    from agent.application.dialogue_execution import scientific_capabilities
    from agent.orchestration import AgentRequest, parse_semantic_wire_v4, compile_semantic_plan
    registry = build_default_tool_registry()
    choices = group_sources(group)
    public = dict(dialogue=dict(outputs=[], selected_sources=choices,
                                tools=registry.planning_names, capabilities=scientific_capabilities(registry)))
    class Interpreter:
        def complete(self, *, prompt, response_schema):
            assert choices[37]['source'] in prompt
            from test_interpretation_protocol import accepts
            reply = dict(turn_schema_version=1, decision=dict(kind='execute_plan', target=owner.TOOL,
                candidates=[owner.TOOL],input_files=[r['source'] for r in choices],input_results=[]))
            assert accepts(response_schema, reply)
            return json.dumps(reply)
    decision = interpret(Interpreter(), '按所选顺序合并所有数据集。', public)
    req = AgentRequest('order', 'Combine all datasets', dict(output_dir=str(tmp_path/'out')))
    sources = [dict(target='datasets', source=dict(kind='input', input=h)) for h in decision.input_files]
    step = dict(step_id='combine', tool=owner.TOOL, sources=sources, control_dependencies=[])
    raw = json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[step])))
    from agent.orchestration.active_context import ActivePlanningContext,planning_context
    with planning_context(ActivePlanningContext('session',None,0,(),task=dict(selected_sources=choices),
            files=dict(zip(decision.input_files,group.members)))):
        parsed = parse_semantic_wire_v4(raw, req, registry)
        args = compile_semantic_plan(req, parsed, registry).steps[0].arguments
    context = OperationPreparationContext(registry.get(owner.TOOL), 'combine', registry, {}, {}, {}, [], None, None)
    assert prepare_operation(args, context) == args
    assert list(args['input_paths']) == paths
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
    mixed = ()
    keep = None

    def complete(self, *, prompt, response_schema):
        public = json.loads(prompt)
        if 'turn_schema_version' in public:
            self.files = public['dialogue'].get('current_turn_sources', [])
            decision = dict(kind='execute_plan', target=self.target, context='current', input_files=self.files)
            if self.target == 'split_cells':
                if not public.get('object_details'):
                    return json.dumps(dict(turn_schema_version=1, decision=dict(kind='inspect_capabilities',
                        requests=[dict(object=self.files[0])])))
                assert 'dataset' in public['object_details'][0]['fields']
                decision.update(context='new', input_files=self.files)
            elif self.target == 'subset_cells':
                decision['input_results'] = [group['handle'] for group in public['dialogue']['result_groups']
                                             if group['tool'] == owner.TOOL]
            elif self.reuse:
                decision['input_results'] = [group['handle'] for group in public['dialogue']['result_groups']
                                             if group['tool'] in (owner.TOOL, 'subset_cells', 'split_cells')]
            elif self.target == owner.TOOL:
                decision.update(context='new', input_files=[self.files[i] for i in (2,0,1)])
            return json.dumps(dict(turn_schema_version=1, decision=decision))
        if 'semantic_prompt_version' in public:
            sources = []
            steps = []
            if self.mixed:
                if 'producer' in self.mixed:
                    steps.append(dict(step_id='check', tool='inspect_scATAC', control_dependencies=[],
                        sources=[dict(target='dataset', source=dict(kind='input',input=self.files[-1]))]))
                prior = next(item for item in public['active_outputs'] if item['producer_tool'] == owner.TOOL)
                operands = dict(history=dict(kind='context', handle=prior['handle']),
                                upload=dict(kind='input',input=self.files[0]),
                                producer=dict(kind='step_port',step='check',source_port='dataset'))
                sources = [dict(target='datasets', source=operands[k]) for k in self.mixed]
            elif self.target == 'split_cells':
                sources = [dict(target='dataset', source=dict(kind='input', input=self.files[-1])),
                           dict(target='method', source=dict(kind='value', value='groupwise')),
                           dict(target='field', source=dict(kind='value', value='dataset')),
                           dict(target='n_subsets', source=dict(kind='value', value=2))]
            elif self.reuse == 'split':
                members = [item for item in public['active_outputs']
                           if item['producer_tool'] == 'split_cells' and item['source_port'].startswith('dataset_')]
                sources = [dict(target='datasets', source=dict(kind='context', handle=item['handle']))
                           for i, item in enumerate(members, 1)]
            elif self.target == 'subset_cells':
                sources = [dict(target='dataset', source=dict(kind='context', handle=public['active_outputs'][0]['handle']))]
            elif self.reuse:
                by_tool = {item['producer_tool']: item['handle'] for item in public['active_outputs']}
                sources = [dict(target='datasets', source=dict(kind='context', handle=by_tool[name]))
                           for i, name in enumerate(['subset_cells', owner.TOOL], 1)]
            elif self.target == owner.TOOL:
                sources = [dict(target='datasets', source=dict(kind='input', input=self.files[i]))
                           for i in (2, 0, 1)]
            step = dict(step_id='cells', tool=self.target, sources=sources, control_dependencies=[])
            offered = public['products'][step['tool']]
            port = offered.get('complete', 'dataset')
            assert port in offered['choices']
            result = dict(name='Study s0 cells' if self.keep else 'cells', step_id=step['step_id'], product=port, use=[])
            return json.dumps(dict(schema_version=4, decision=dict(kind='plan', steps=[*steps,step],
                                                                  products=[result])))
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
        parameter_overrides=[dict(step_id='cells', tool=owner.TOOL, argument='label', value='dataset'),
                             dict(step_id='cells', tool=owner.TOOL, argument='index_unique', value='-')])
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
    assert turn.run_result_sha256 and not turn.completion_files and state.results == (turn,)
    assert reader.evidence('session', turn.revision_id, turn.outputs[0].name).status == 'available'
    binding, = result_bindings(sessions, turn)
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
        parameter_overrides=[dict(step_id='cells', tool=model.target, argument='criteria', value={'field_1':'study', 'in_1_1':'s0'})])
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
    assert reused.resolved_arguments['input_paths'][0] == step.result['matrix_path']


@pytest.mark.parametrize('order', [('history','upload'), ('upload','history'), ('history','producer','upload')])
def test_mixed_ordered_datasets(tmp_path, research, order):
    app, model = research
    first = combine_registered(tmp_path, app)
    assert first.status == 'succeeded', first.to_dict()
    previous, = app._application.run_store.load(first.run_id).steps
    revision, = app._application.sessions.load('session').revisions
    incoming = tmp_path/'incoming'
    incoming.mkdir()
    files = datasets(incoming, ['ab','ac'] if 'producer' in order else ['ab'])
    ids = [app.resources.register(f'new{i}', path, input_type='h5ad', label=f'Fresh {i}',
        session_id='session', attribution='synthetic').resource_id for i,path in enumerate(files)]
    model.reuse = True
    model.mixed = order
    result = app.submit_turn('session','mixed','Combine in this order ' + ', '.join(order) + ' with outer join.',
        expected_generation=1, registered_input=app.resources.compose_group(ids, attachment_candidates=True),
        attachment_ids=ids, selected_results=[dict(revision_id=revision.revision_id,
            output_name=revision.outputs[0].name, accepted_step_sha256=revision.outputs[0].accepted_step_sha256)],
        parameter_overrides=[dict(step_id='cells', tool=owner.TOOL, argument='join',value='outer')])
    assert result.status == 'succeeded', result.to_dict()
    run = app._application.run_store.load(result.run_id)
    combined = run.steps[-1]
    expected = dict(history=previous.result['matrix_path'], upload=files[0], producer=files[-1])
    assert list(combined.resolved_arguments['input_paths']) == [expected[k] for k in order]
    from agent.application.turn_context import revision_results
    sessions = app._application.sessions
    state = sessions.load('session')
    groups = revision_results(sessions, state, state.results[-1])
    detail = next(g for g in groups if g['tool'] == owner.TOOL)
    expected_parents = dict(history=revision_results(sessions,state,revision)[0]['handle'], upload='Fresh 0')
    if 'producer' in order:
        inspected = next(g for g in groups if g['tool'] == 'inspect_scATAC')
        expected_parents['producer'] = inspected['handle']
        assert inspected['derived_from'][0]['label'] == 'Fresh 1'
    assert [item.get('result', item.get('label')) for item in detail['derived_from']] == [
        expected_parents[k] for k in order]
    data = ad.read_h5ad(combined.result['matrix_path'])
    assert data.obs.study.tolist() == [s for k in order for s in ad.read_h5ad(expected[k]).obs.study]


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
    concat = PlanStep('combine', owner.TOOL, dict(input_paths=[a,b],
        output_dir=str(root/'combine'), index_unique='-'))

    def scanpy(name, function, source):
        return PlanStep(name, 'run_scanpy', dict(function_name=function, output_dir=str(root/name),
            input_path=StepOutputRef(source, 'matrix_path'),
            input_sha256=StepOutputRef(source, 'matrix_sha256')), (source,))

    fail = Mock(side_effect=ValueError('Controlled failure inside the continuous Scanpy unit'))

    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    monkeypatch.setitem(vars(SCANPY), 'native', fail)
    plan = AgentPlan('p', 'chain', 'fixture', (concat, scanpy('pca', 'pp.pca', 'combine'),
                                              scanpy('graph', 'pp.neighbors', 'pca')))
    from agent.application.scientific_task import bound_operation
    state = service.sessions.run('session', 'first', AgentRequest('chain', 'Combine and analyze', {}),
        [OutputSelection('graph', 'graph', 'matrix_path')], expected_generation=0, operations=[bound_operation(s.step_id, s.tool_name, s.arguments,
        service.sessions._application.registry, s.depends_on) for s in plan.steps])
    turn = state.turn('first')
    run = service.run_store.load(turn.run_id)
    assert turn.status == 'failed' and state.results == (turn,)
    combined, intermediate, failed = run.steps
    assert intermediate.status is StepStatus.SKIPPED and intermediate.result is None
    fail.assert_called_once()
    assert combined.verification.passed and failed.status is StepStatus.FAILED
    assert failed.resolved_arguments['continuous_operations'][0]['step_id'] == 'graph'
    assert failed.resolved_arguments['input_path'] == combined.result['matrix_path']
    assert [str(p) for p in root.rglob('*.h5ad')] == [combined.result['matrix_path']]
    binding, = result_bindings(service.sessions, turn)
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
    from agent.application.scientific_task import bound_operation
    state = backend.sessions.run('session', 'first', AgentRequest('split', 'Split cells', {}),
        [OutputSelection('split', 'parts', 'manifest_path')], expected_generation=0,
        operations=[bound_operation(s.step_id, s.tool_name, s.arguments,
        backend.registry, s.depends_on) for s in (step,)])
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

    assert turn.status == 'run_succeeded' and state.results == (turn,)
    bindings = result_bindings(backend.sessions, turn)
    expected = [f'dataset_{i}' for i in range(1, size + 1)]
    assert [b.source_port for b in bindings] == ['partition', *expected]
    items = app.scientific_artifacts_for_turn('session', turn.turn_id)
    assert len([i for i in items if i.filename.endswith('.h5ad')]) == size
    assert constructed == expected * 2  # Once per independent discovery.
    assert digest.call_count == 2
    from dataclasses import replace
    assert [b.object_id for b in bindings] == [o.identity for o in turn.outputs]
    assert len({b.object_id for b in bindings}) == size + 1
    proof = prior_outputs.bind_output(backend.run_store, backend.registry, turn.run_id, 'parts', expected[-1])
    assert replace(proof, object_id=turn.outputs[-1].identity) == bindings[-1]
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
        expected_generation=1, parameter_overrides=[dict(step_id='cells', tool=model.target, argument='criteria',
            value={'field_1':'study', 'in_1_1':'s0'})])
    assert view.status == 'succeeded', view.to_dict()
    first, second = app._application.sessions.load('session').results
    subset, = second.outputs
    assert first.outputs == (original,)
    assert subset.name == 'Study s0 cells' and subset.run_id == view.run_id


class SelectedFiles(Planner):
    def __init__(self, case):
        self.case = case
        self.calls = []
        if case in ('single', 'missing', 'scalar', 'subset'):
            self.target = 'inspect_scATAC'

    def complete(self, *, prompt, response_schema):
        public = json.loads(prompt)
        if 'turn_schema_version' in public:
            decision = dict(kind='execute_plan', target=self.target, candidates=[self.target])
            self.files = public['dialogue'].get('current_turn_sources', [])
            decision.update(input_files=self.files[1:] if self.case == 'subset' else self.files, input_results=[])
            reply = dict(turn_schema_version=1, language='en', decision=decision)
        elif 'semantic_prompt_version' in public:
            if self.target == owner.TOOL:
                handles, port = self.files[::-1], 'datasets'
            else:
                handles = [] if self.case == 'missing' else self.files[-1:]
                port = 'dataset'
            sources = [dict(target=port, source=dict(kind='input', input=h)) for h in handles]
            step = dict(step_id='cells', tool=self.target, sources=sources, control_dependencies=[])
            result = dict(name='cells', step_id='cells', product='dataset', use=[])
            reply = dict(schema_version=4, decision=dict(kind='plan', steps=[step], products=[result]))
        elif public.get('focus') == 'outcome':
            reply = dict(support='supported', language='en', paragraphs=[dict(kind='limitation',
                text='No result was produced.', citations=[], comparisons=[])])
        else:
            reply = json.loads(super().complete(prompt=prompt, response_schema=response_schema))
            reply.update(language='en', summary=[])
        raw = json.dumps(reply)
        self.calls.append((public, raw))
        return raw


@pytest.mark.parametrize('case', ['registered', 'uploaded', 'explicit', 'single', 'scalar', 'missing', 'subset'])
def test_web_planning_binds_selected_files(tmp_path, monkeypatch, case):
    from fastapi.testclient import TestClient
    from agent.application.uploads import H5ADUploadAdmission
    from agent.web.app import create_app
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'web'))
    from helpers import wait_turn

    monkeypatch.setenv('AGENT_NATIVE_EXECUTION_BACKEND', 'managed')
    monkeypatch.setenv('AGENT_NATIVE_MEMORY_BYTES', '2147483648')
    model = SelectedFiles(case)
    root = tmp_path/'workspace'/'uploads'
    root.mkdir(parents=True)
    app = InteractiveAgentApplication(root.parent, approved_source_roots=(root,),
        model_profiles=(PlanningModelProfile('offline', 'scripted', model.model_id),),
        default_profile_id='offline', planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: model}))
    body = dict(turn_id='first', expected_generation=0, utterance='Concatenate the second sample then the first.')
    if model.target == 'inspect_scATAC':
        body['utterance'] = 'Inspect the second sample.' if case in ('scalar', 'subset') else 'Inspect the dataset.'
    with TestClient(create_app(app, uploads=H5ADUploadAdmission(app.resources, root))) as client:
        assert client.post('/api/v1/sessions', json={'session_id': 'session'}).status_code == 201
        ids = []
        for i, path in enumerate(datasets(tmp_path, {'missing': [], 'single': ['ab']}.get(case, ['ab', 'ab']))):
            endpoint = '/api/v1/uploads/' if case in ('registered', 'explicit', 'subset') else '/api/v1/sessions/session/uploads/'
            response = client.put(endpoint + f'sample-{i}', params=dict(filename=f'Sample {i}.h5ad', input_type='h5ad'),
                                  content=Path(path).read_bytes(), headers={'Content-Type': 'application/octet-stream'})
            assert response.status_code == 201, response.text
            ids.append(response.json()['resource_id'])
        if case in ('registered', 'explicit', 'subset'):
            body.update(resource_ids=ids)
        elif case in ('uploaded', 'scalar'):
            body.update(attachment_ids=ids)
        elif case == 'single':
            body.update(attachment_ids=ids[:1], resource_id=ids[0])
        response = client.post('/api/v1/sessions/session/turns', json=body)
        assert response.status_code == 202, response.text
        result = wait_turn(client)
    assert result['status'] == ('clarification' if case == 'missing' else 'succeeded'), result
    plans = [value for value, _ in model.calls if 'semantic_prompt_version' in value]
    assert len(plans) == 1
    task = plans[0]['research_context']['task']
    assert list(plans[0]['catalog']['tools']) == [model.target]
    if case in ('registered', 'uploaded', 'scalar'):
        assert [(s['source'], s['label']) for s in task['selected_sources']] == [
            ('source.' + ids[0], 'Sample 0.h5ad'), ('source.' + ids[1], 'Sample 1.h5ad')]
    if case == 'subset':
        assert [s['source'] for s in task['selected_sources']] == ['source.' + ids[1]]
    if case == 'explicit':
        assert 'input_roles' not in task
    if case == 'missing':
        state = app._application.sessions.load('session')
        assert not state.turns
        requirement, = state.interactions[0].preparation['requirements']
        assert requirement['kind'] == 'external_input' and requirement['port'] == 'dataset'
        return
    args = app._application.run_store.load(result['run_id']).steps[0].resolved_arguments
    paths = [app.resources.load(rid).source_path for rid in ids]
    if case in ('single', 'scalar', 'subset'):
        assert args['path'] == paths[int(case != 'single')]
    else:
        assert list(args['input_paths']) == paths[::-1]


def result_bindings(sessions, turn):
    from agent.orchestration.prior_outputs import bindings_for_outputs
    app = sessions._application
    return [b for _, bindings in bindings_for_outputs(turn.outputs, app.run_store, app.registry) for b in bindings]


def test_session_object_discovery_and_ordered_reuse(tmp_path, monkeypatch):
    from agent.tools import _native_process
    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())

    from agent.tools.analysis import peak_h5ad
    inspected = []
    inspect_file = peak_h5ad.inspect
    def observe(*args, **kwargs):
        inspected.append(args[0].filename)
        return inspect_file(*args, **kwargs)
    monkeypatch.setattr(peak_h5ad, 'inspect', observe)

    class Select(SelectedFiles):
        ui = None
        previous = False
        inspect = False

        def complete(self, *, prompt, response_schema):
            public = json.loads(prompt)
            if 'turn_schema_version' in public:
                dialogue = public['dialogue']
                assert owner.TOOL in dialogue['capabilities']
                self.results = [r['handle'] for r in dialogue['result_groups']]
                if self.ui:
                    assert dialogue['selected_input_results'] == [self.results[2], self.results[0], self.results[1]]
                    assert 'Sample 2' in public['utterance']
                    mixed = dialogue['result_groups'][2]
                    assert mixed['derived_from'][0]['label'] == 'Sample 2'
                    assert mixed['derived_from'][1]['result'] == self.results[0]
                    if self.ui == 'question':
                        decision = dict(kind='answer_scientific', target=dict(output=self.results[1], subject=None),
                            comparison=dict(output=self.results[0], subject=None), focus='question',
                            detail=None, export=None, visualization=None)
                    elif not public.get('object_details'):
                        decision = dict(kind='inspect_capabilities', requests=[dict(object=self.results[2])])
                    else:
                        detail, = public['object_details']
                        assert detail['derived_from'] == mixed['derived_from']
                        decision = dict(kind='execute_plan', target=owner.TOOL, candidates=[owner.TOOL],
                                        input_files=[], input_results=[self.results[1],self.results[0]])
                    reply = dict(turn_schema_version=1, language='en', decision=decision)
                    self.calls.append((public, json.dumps(reply)))
                    return json.dumps(reply)
                if self.previous:
                    first, second = dialogue['result_groups']
                    assert [row['label'] for row in first['derived_from']] == ['Sample 1','Sample 0']
                    assert [row['label'] for row in second['derived_from']] == ['Sample 2','Sample 1']
                    assert first['tool'] == second['tool'] == owner.TOOL
                    assert not any('parameters' in g for g in (first, second))
                    selected = next(r['source'] for r in dialogue['session_files'] if r['label'] == 'Sample 2')
                    files, results = [selected], [first['handle']]
                    if self.inspect and 'object_details' not in public:
                        decision = dict(kind='inspect_capabilities', requests=[
                            dict(tool=owner.TOOL, function=None), dict(object=first['handle']), dict(object=selected)])
                        reply = dict(turn_schema_version=1, language='en', decision=decision)
                        self.calls.append((public, json.dumps(reply)))
                        return json.dumps(reply)
                    if self.inspect:
                        assert public['details'] and public['object_details'][0]['handle'] == first['handle']
                        assert public['object_details'][0]['derived_from'] == first['derived_from']
                        assert public['object_details'][1]['source'] == selected
                        assert 'study' in public['object_details'][1]['fields']
                        self.reads = len(inspected)
                else:
                    assert not dialogue.get('source_fields')
                    assert not inspected
                    self.files = dialogue['current_turn_sources']
                    files, results = self.files[::-1], []
                decision = dict(kind='execute_plan', target=owner.TOOL, candidates=[owner.TOOL],
                                input_files=files, input_results=results)
                reply = dict(turn_schema_version=1, language='en', decision=decision)
            elif self.ui == 'question':
                counts = [c for c in public['evidence']['claims'] if c['field'] == 'n_cells']
                assert [c['target'] for c in counts] == ['t0', 't1']
                reply = dict(support='supported', language='en', paragraphs=[dict(kind='finding',
                    text=f"The two combinations contain {counts[0]['value']} and {counts[1]['value']} cells.",
                    citations=[c['claim_id'] for c in counts], comparisons=[])])
            elif self.ui and 'semantic_prompt_version' in public:
                assert not public['research_context']['task'].get('selected_sources')
                results = public['research_context']['results']
                assert [r['handle'] for r in results] == [self.results[1],self.results[0]]
                assert len(public['active_outputs']) == 2
                step = dict(step_id='merge', tool=owner.TOOL, control_dependencies=[], sources=[
                    dict(target='datasets', source=dict(kind='context',handle=row['reusable_inputs'][0]))
                    for row in results])
                reply = dict(schema_version=4, decision=dict(kind='plan', steps=[step],
                    products=[dict(name='comparison', step_id='merge', product='dataset', use=[])]))
            elif self.previous and 'semantic_prompt_version' in public:
                assert len(inspected) == self.reads
                research = public['research_context']
                result, = research['results']
                assert result['handle'] == self.results[0] and result['reusable_inputs'] == [self.results[0]]
                selected, = research['task']['selected_sources']
                assert selected['label'] == 'Sample 2'
                step = dict(step_id='merge', tool=owner.TOOL, control_dependencies=[], sources=[
                    dict(target='datasets', source=dict(kind='input', input=selected['source'])),
                    dict(target='datasets', source=dict(kind='context', handle=self.results[0]))])
                reply = dict(schema_version=4, decision=dict(kind='plan', steps=[step],
                    products=[dict(name='merged', step_id='merge', product='dataset', use=[])]))
            else:
                return super().complete(prompt=prompt, response_schema=response_schema)
            self.calls.append((public, json.dumps(reply)))
            return json.dumps(reply)

    provider = Select('registered')
    def reopen():
        return InteractiveAgentApplication(tmp_path/'workspace', approved_source_roots=(tmp_path,),
            model_profiles=(PlanningModelProfile('offline', 'scripted', provider.model_id),),
            default_profile_id='offline',
            planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: provider}))
    app = reopen()
    app.create_session('session')
    ids = [app.resources.register(f'dataset{i}', path, input_type='h5ad', label=f'Sample {i}',
        session_id='session', attribution='synthetic').resource_id
        for i, path in enumerate(datasets(tmp_path, ['ab']*4))]
    for n in range(2):
        group = app.resources.compose_group(ids[n:n+2])
        inspected.clear()
        view = app.submit_turn('session', f'study{n}', 'Combine the second sample then the first.',
            registered_input=group, expected_generation=n)
        assert view.status == 'succeeded', view.to_dict()
    provider.previous = True
    provider.inspect = True
    app = reopen()
    view = app.submit_turn('session', 'reuse', 'Combine Sample 2 with the first combination, in that order.',
                           expected_generation=2)
    assert view.status == 'succeeded', view.to_dict()
    service = app._application
    first, second, last = service.sessions.load('session').results
    step, = service.run_store.load(last.run_id).steps
    original, = service.run_store.load(first.run_id).steps
    assert list(step.resolved_arguments['input_paths']) == [
        app.resources.load(ids[2]).source_path, original.result['matrix_path']]
    assert ad.read_h5ad(step.result['matrix_path']).obs.study.tolist() == ['s2','s1','s0']
    assert all(str(tmp_path) not in json.dumps(prompt) for prompt, _ in provider.calls)

    from agent.application.structured_parameters import interaction_options
    state = service.sessions.load('session')
    choices = interaction_options(service.sessions, state)['results']
    selection = [choices[i]['identity'] for i in (2,0,1)]
    provider.ui = 'question'
    answer = app.submit_turn('session', 'question',
        'For the two earlier combinations, compare the cell counts for Sample 2 plus 1 and Sample 1 plus 0.',
        selected_results=selection, expected_generation=3)
    state = service.sessions.load('session')
    assert answer.status == 'answered', answer.to_dict()
    assert len(state.turns) == 3
    question = state.interactions[-1].admitted
    assert question['target']['revision_id'] == second.revision_id
    assert question['comparison']['revision_id'] == first.revision_id
    provider.ui = 'plan'
    merged = app.submit_turn('session','pair',
        'Combine only the second result (Sample 2 plus 1) and the first result, in that order.',
        registered_input=app.resources.compose_group([ids[3]]),
        selected_results=selection, expected_generation=3)
    assert merged.status == 'succeeded', merged.to_dict()
    pair, = service.run_store.load(merged.run_id).steps
    assert list(pair.resolved_arguments['input_paths']) == [
        service.run_store.load(second.run_id).steps[0].result['matrix_path'], original.result['matrix_path']]
    assert all(str(tmp_path) not in json.dumps(prompt) for prompt, _ in provider.calls)
