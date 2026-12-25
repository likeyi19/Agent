"""Network-free discovery, optional reuse, and exact HTTP decisions."""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from agent.application import InteractiveAgentApplication
from agent.providers import PlanningModelFactoryRegistry
from agent.web.app import create_app
from test_direct_task import Script, operation, product, file_input, PROFILE, datasets


class Reuse(Script):
    def complete(self, *, prompt, response_schema):
        result = json.loads(super().complete(prompt=prompt, response_schema=response_schema))
        if 'recommendations' in result:
            objects = self.calls[-1]['evidence'].get('scientific_objects', [])
            result['recommendations'] = [dict(object_id=item['object_id'], reason=(
                'Reusable trained model.' if item.get('producer') else 'Reusable sparse reference.'))
                                         for item in objects if item['status'] == 'none']
        return json.dumps(result)


def backend(root, model):
    return InteractiveAgentApplication(root/'workspace', approved_source_roots=(root,),
        scientific_resource_root=root/'resources'/'library', model_profiles=(PROFILE,),
        default_profile_id=PROFILE.profile_id,
        planning_model_factory_registry=PlanningModelFactoryRegistry({'scripted': lambda _: model}))


def test_response_and_shared_input(tmp_path, monkeypatch):
    model = Reuse()
    app = backend(tmp_path, model)
    app.create_session('owner')
    app.create_session('other')
    path, unused = datasets(tmp_path, ['ab', 'bc'])
    records = [app.resources.register(str(index), p, input_type='h5ad', label='Study '+str(index),
               session_id='owner', attribution='fixture') for index, p in enumerate((path, unused))]
    record = records[0]
    handle = 'source.' + record.resource_id
    model.select = lambda d: dict(input_files=[handle])
    model.proposal = lambda: dict(kind='plan', steps=[operation('read', model.target, file_input(handle))],
                                  products=[product('read','n_cells')])
    first = app.submit_turn('owner', 'initial', 'Inspect this matrix.', expected_generation=0,
        attachment_ids=[record.resource_id], registered_input=app.resources.compose_group([record.resource_id],
                                                                                         attachment_candidates=True))
    assert first.status == 'succeeded', first.to_dict()
    assert len(model.calls) == 3
    assert [x['object_id'] for x in model.calls[-1]['evidence']['scientific_objects']] == [handle]
    original = app._application.sessions.load('owner').results
    app = backend(tmp_path, model)
    with TestClient(create_app(app)) as client:
        def view():
            return client.get('/api/v1/sessions/owner').json()['resource_choices'][0]

        def action(name, session='owner'):
            return client.post('/api/v1/sessions/'+session+'/resources', json=dict(object_id=handle, action=name))

        assert view()['status'] == 'pending'
        assert not app.resources.library.entries()
        assert action('share','other').status_code == 400
        for key, status in [('again','pending'), ('declined','declined')]:
            if key == 'declined':
                assert action('decline').status_code == 200
            turn = app.submit_turn('owner', key, 'Inspect the same data.', expected_generation=len(app.reopen_session('owner').revisions))
            assert turn.status == 'succeeded', turn.to_dict()
            assert model.calls[-1]['evidence']['scientific_objects'][0]['status'] == status
            assert view()['turn_id'] == 'initial' and view()['status'] == status
        assert Path(path).is_file()
        calls = len(model.calls)
        assert action('reconsider').json()['status'] == 'pending'
        with monkeypatch.context() as patch:
            def fail(*args):
                raise OSError(28, 'fixture')
            patch.setattr(app.resources.library, '_copy_file', fail)
            response = action('share')
            assert response.status_code == 400 and 'space' in response.text.lower(), response.text
            assert view()['confirmed']
        response = action('share')
        assert response.status_code == 200, response.text
        entry, = app.resources.library.entries()
        assert entry['resource']['object_id'] == handle
        assert action('share').json()['resource_id'] == entry['id']
        assert view()['status'] == 'registered'
        saved = app._application.sessions.load('owner').objects[handle]['reuse']
        assert saved['status'] == 'registered' and saved['resource_id'] == entry['id']
        assert len(model.calls) == calls
    assert app._application.sessions.load('owner').results[:1] == original
    assert Path(entry['files'][0]['path']).read_bytes() == Path(path).read_bytes()
    model.select = lambda d: dict(input_files=[])
    model.proposal = lambda: dict(kind='plan', steps=[operation('read', model.target, file_input(handle))],
                                  products=[product('read','n_cells')])
    result = app.submit_turn('other', 'reuse', 'Inspect the shared study.', expected_generation=0)
    assert result.status == 'succeeded', result.to_dict()
    assert model.calls[-3]['dialogue']['shared_resources'][0]['id'] == handle
    assert str(tmp_path) not in json.dumps(model.calls)
    assert app._application.run_store.load(result.run_id).steps[0].resolved_arguments['path'] == entry['files'][0]['path']


def test_generated_file_retains_accepted_identity(tmp_path, monkeypatch):
    from agent.tools import _native_process
    from agent.tools.analysis.cell_concatenation import TOOL
    monkeypatch.setattr(_native_process, 'call', lambda operation, args, local: local())
    model = Reuse()
    model.target = TOOL
    app = backend(tmp_path, model)
    app.create_session('owner')
    ids = [app.resources.register(str(i), p, input_type='h5ad', label='Study '+str(i),
           session_id='owner', attribution='fixture').resource_id
           for i, p in enumerate(datasets(tmp_path, ['ab', 'bc']))]
    model.proposal = lambda: dict(kind='plan', steps=[operation('pair', TOOL,
        *(file_input(h, 'datasets') for h in model.files))], products=[product('pair')])
    first = app.submit_turn('owner', 'make', 'Combine data.', expected_generation=0, attachment_ids=ids,
        registered_input=app.resources.compose_group(ids, attachment_candidates=True),
        parameter_overrides=[dict(step_id='pair', tool=TOOL, argument='join', value='inner')])
    assert first.status == 'succeeded', first.to_dict()
    state = app._application.sessions.load('owner')
    handle, = state.current_task['operations'][0]['results']
    run = app._application.run_store.load(first.run_id)
    assert handle in state.objects, (run.steps[0].result.keys(), model.calls[-1].keys(), state.objects.keys())
    with TestClient(create_app(app)) as client:
        response = client.post('/api/v1/sessions/owner/resources', json=dict(object_id=handle, action='share'))
        assert response.status_code == 200, response.text
    entry, = app.resources.library.entries()
    assert entry['resource']['object_id'] == handle
    assert app._application.sessions.load('owner').results == state.results
    assert app._application.run_store.load(first.run_id).steps == run.steps
    app.create_session('new')
    model.target = 'inspect_scATAC'
    model.proposal = lambda: dict(kind='plan', steps=[operation('check', model.target, file_input(handle))],
                                  products=[product('check','n_cells')])
    result = app.submit_turn('new', 'use', 'Inspect the combined matrix.', expected_generation=0)
    assert result.status == 'succeeded', result.to_dict()
    assert app._application.run_store.load(result.run_id).steps[0].resolved_arguments['path'] == entry['files'][0]['path']


def test_trained_model_shared_with_another_session(tmp_path, monkeypatch):
    """Exercise the existing CPU fixture with real checkpoint writes and reads."""
    import anndata
    from tests.tools.analysis.test_epiagent_rdi import controlled_reference
    from agent.tools.analysis import cell_representation as rep
    from test_preparation_owner_contracts import confirm_settings
    from test_direct_task import operand
    original_library = rep.library
    data, args = controlled_reference(tmp_path, monkeypatch, True)
    base = rep.library().entries()[0]['resource']
    monkeypatch.setattr(rep, 'library', original_library)
    import sys
    from types import SimpleNamespace
    # The fixture supplies its own CPU encoder. Do not initialize CUDA at import.
    if "epiagent.model" not in sys.modules:
        monkeypatch.setitem(sys.modules, "epiagent.model", None)
        del sys.modules["epiagent.model"]
    monkeypatch.setitem(sys.modules, "flash_attn.models.bert", SimpleNamespace(BertEncoder=None))
    model = Reuse()
    app = backend(tmp_path, model)
    installed = app.resources.library.install('representation_model', base, label='Synthetic reference',
        version='1', provenance='isolated CPU fixture', usage='test only')
    for session in ('owner', 'other'):
        app.create_session(session)
    def run(session, tool, settings):
        model.target = tool
        record = app.resources.register(session, args['input_path'], input_type='h5ad', label='Cells',
                                         session_id=session, attribution='fixture')
        def decide():
            catalog = model.calls[-1]['research_context']['task']['shared_resources']
            references = {r['id']:r for r in catalog if r['kind'] == 'representation_model'}
            selected = []
            if tool == rep.RDI_INFER:
                shared, = [r for r in catalog if r.get('input_type') == 'model']
                assert len(references) == 2
                reference = references[shared['model_resource_id']]
                assert 'model_config' in shared['inputs']
                selected.append(file_input(shared['id'], shared['input_port']))
            else:
                reference, = references.values()
            selected.append(operand(reference['argument'], 'value', value=reference['id']))
            return dict(kind='plan', steps=[operation('job', tool, file_input(model.files[0]),
                *selected, *(operand(k, 'value', value=v) for k, v in settings.items()))],
                products=[product('job', 'model' if tool == rep.RDI_TRAIN else 'dataset')])
        model.proposal = decide
        return app.submit_turn(session, 'start', 'Use the reference cells and selected model.',
            registered_input=app.resources.compose_group([record.resource_id], attachment_candidates=True),
            attachment_ids=[record.resource_id], expected_generation=0)
    params = {k:v for k,v in args.items() if k not in ('input_path', 'output_dir', 'model_resource_id')}
    review = run('owner', rep.RDI_TRAIN, params)
    assert review.status == 'clarification', review.to_dict()
    trained = confirm_settings(app, review)
    assert trained.status == 'succeeded', trained.to_dict()
    state = app._application.sessions.load('owner')
    handle, = [o.identity for o in state.results[-1].outputs if o.source_port == 'model']
    assert handle in state.current_task['operations'][0]['results']
    assert 'reuse' in state.objects[handle]
    with TestClient(create_app(app)) as client:
        response = client.post('/api/v1/sessions/owner/resources', json=dict(object_id=handle, action='share'))
        assert response.status_code == 200, response.text
    entry, = [e for e in app.resources.library.entries() if e['kind'] == 'object']
    assert entry['resource']['object_id'] == handle
    assert {'model.pth', 'training.json'} <= {Path(p['path']).name for p in entry['files']}
    assert not any(p['path'].endswith('.h5ad') for p in entry['files'])
    app = backend(tmp_path, model)
    app.resources.library.install('representation_model', dict(base, description='other synthetic model'),
        label='Other reference', version='2', provenance='isolated CPU fixture', usage='test only')
    inference = {k:v for k,v in params.items() if k not in ('steps', 'warmup_steps', 'log_steps')}
    result = run('other', rep.RDI_INFER, inference)
    assert result.status == 'succeeded', result.to_dict()
    step, = app._application.run_store.load(result.run_id).steps
    assert step.resolved_arguments['model_resource_id'] == installed['id']
    assert step.resolved_arguments['weights_path'] == entry['resource']['file']['path']
    assert step.resolved_arguments['model_config_path'] == entry['resource']['companions']['model_config']['path']
    matrix = anndata.read_h5ad(step.result['analysis_path'])
    assert matrix.obs_names.equals(data.obs_names)
    assert 'X_epiagent_rdi' in matrix.obsm
    assert app._application.sessions.load('owner').results == state.results

    # A damaged companion must stop the whole invocation before Run reservation.
    Path(step.resolved_arguments['model_config_path']).write_bytes(b'changed')
    app.create_session('damaged')
    rejected = run('damaged', rep.RDI_INFER, inference)
    assert rejected.error.code == 'LOCAL_RESOURCE_INTEGRITY_INVALID', rejected.to_dict()
    assert not app._application.sessions.load('damaged').turns
