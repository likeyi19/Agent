"""Software contracts with a simulated native process; genuine runs are external acceptance."""
import json
from pathlib import Path
import sys
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from agent.application.native_functions import bind, execute, history
from agent.tools.analysis import native_callable as owner
from agent.tools.analysis import native_callable_worker as worker
from agent.web.config import WebConfiguration, build_interactive_application


@pytest.fixture
def app(tmp_path, monkeypatch):
    from agent.tools import _native_process
    from agent.providers import PlanningModelFactoryRegistry
    monkeypatch.setattr(PlanningModelFactoryRegistry, 'create', lambda *a, **k: pytest.fail('Provider called'))
    monkeypatch.setattr(_native_process, 'call', lambda operation, arguments, local: local())
    monkeypatch.setattr(owner, 'call', lambda operation, arguments, local: local())
    monkeypatch.setattr(owner, 'executable', lambda p: Path(sys.executable))
    original = Path.cwd()
    def run(command, log_path, **kwargs):
        request = json.loads(Path(command[-1]).read_text())
        log_path.write_text('simulated native process')
        try:
            worker.invoke(request)
            return 0
        finally:
            import os
            os.chdir(original)
    monkeypatch.setattr(owner, 'run', run)
    application = build_interactive_application(WebConfiguration(tmp_path, (), None, upload_root=tmp_path/'uploads'))
    application._application.sessions.create('native')
    return application


def install(monkeypatch, fn):
    monkeypatch.setattr(worker, 'functions', lambda package: {'function': fn})
    monkeypatch.setattr(owner, 'discover', lambda package, function: dict(functions=[worker.metadata(function, fn)]))


def call(app, name, inputs=None, parameters=None, **options):
    payload = dict(call_id=name, expected_generation=app._application.sessions.load('native').generation,
        package='scanpy', function='function', inputs=inputs or {}, parameters=parameters or {}, **options)
    execute(app, 'native', payload, bind(app, 'native', payload))
    return history(app, 'native')['calls'][-1]


def test_omission_types_none_and_no_provider(app, monkeypatch):
    calls = []
    def fn(integer=17, floating=3.5, boolean=True, text='native', vector=None, nullable='omitted'):
        calls.append((integer, floating, boolean, text, vector, nullable))
        return {'scalar': integer, 'values': (floating, boolean, text, vector, nullable)}
    install(monkeypatch, fn)
    params = dict(integer=3, floating=2.25, boolean=False, text='literal', vector=[1,2], nullable=None)
    row = call(app, 'typed', parameters=params)
    assert row['status'] == 'succeeded', row
    assert calls == [(3, 2.25, False, 'literal', [1,2], None)]
    first = app._application.run_store.load(app._application.sessions.load('native').turn('typed').run_id)
    assert first.request.prompt is None
    assert dict(first.steps[0].resolved_arguments['parameters'])['nullable'] is None
    assert first.steps[0].attempt_count == 1
    call(app, 'omitted')
    assert calls[-1] == (17,3.5,True,'native',None,'omitted')
    assert len(calls) == 2


def test_explicit_save_after_axis_change(app, monkeypatch):
    path = app.resources._workspace.root/'uploads'/'input.h5ad'
    ad.AnnData(np.arange(12,dtype=float).reshape(4,3)).write_h5ad(path)
    original = path.read_bytes()
    record = app.resources.register('input', path, input_type='attachment', label='input.h5ad', attribution='test', session_id='native')
    def subset(data): data._inplace_subset_obs([True,False,True,False])
    install(monkeypatch, subset)
    row = call(app, 'subset', save_inputs=['data'], inputs={'data':dict(adapter='anndata',resource_id=record.resource_id)})
    assert row['status']=='succeeded', row
    assert row['preview']['return_value']['value'] is None
    assert row['preview']['modified_inputs']['data']['shape']==[2,3]
    assert path.read_bytes()==original
    again = call(app, 'independent', inputs={'data':dict(adapter='anndata',resource_id=record.resource_id)})
    assert again['preview']['modified_inputs'] == {}
    assert path.read_bytes() == original
    # Accepted downloads use the ordinary snapshot owner, and reopening runs no function.
    artifacts=app.scientific_artifact_handles('native',row['revision_id'])
    file=next(v for v in artifacts if v.filename.endswith('.h5ad'))
    snapshot=app.prepare_scientific_artifact('native',row['revision_id'],file.handle)
    try: assert b''.join(snapshot.iter_chunks())[:8]==b'\x89HDF\r\n\x1a\n'
    finally: snapshot.close()
    install(monkeypatch, lambda data: data.n_obs)
    selected = dict(adapter='anndata', resource_id=f"result.{row['revision_id']}.{file.handle}")
    reused = call(app, 'reuse', inputs={'data':selected})
    assert reused['preview']['return_value']['value'] == 2
    app.create_session('other')
    from agent.application.interactive import InteractiveBoundaryError
    with pytest.raises(InteractiveBoundaryError):
        bind(app, 'other', dict(package='scanpy', function='function', inputs={'data':selected}))


def test_no_live_anndata_serialization(tmp_path, monkeypatch):
    data = ad.AnnData(np.ones((3, 2)))
    data.obs['label'] = pd.Series(['a','a','b'], index=data.obs_names, dtype=object)
    def consume(data):
        assert data.obs.label.dtype == object
        data.X[0, 0] = 9
    install(monkeypatch, consume)
    monkeypatch.setattr(worker, 'construct', lambda *args: data)
    monkeypatch.chdir(tmp_path)
    worker.invoke(dict(package='scanpy', function='function', stage=str(tmp_path),
                       parameters={}, inputs={'data':{'adapter':'anndata'}}, save_inputs=['data']))
    assert data.obs.label.dtype == object
    saved = ad.read_h5ad(tmp_path/'objects/input-0.h5ad')
    assert saved.obs.label.dtype == object and saved.X[0,0] == 9


def test_hints_and_variadics_are_native_arguments(app, monkeypatch):
    seen = []
    def fn(path: str, /, size=1, *values, **kwargs):
        seen.append((path, size, values, kwargs))
        path.append(4)
    install(monkeypatch, fn)
    row = call(app, 'override', parameters=dict(path=[1], values=[False, None]),
               inputs=dict(size=dict(adapter='tuple', json='[2,3]'),
                           kwargs=dict(adapter='value', json='{"z":9007199254740993,"a":1}')),
               save_inputs=['path'])
    assert seen == [([1,4], (2,3), (False,None), dict(z=9007199254740993,a=1))]
    assert list(seen[0][-1]) == ['z','a']
    assert row['preview']['modified_inputs']['path']['length'] == 2


def test_private_paths_and_directory_layout(app, monkeypatch):
    def fn(single, many, tree, output):
        paths = list(map(Path, [single, *many, str(Path(tree)/'nested'/'counts.tsv.gz')]))
        assert len(set(paths)) == 4 and all(p.name == 'counts.tsv.gz' for p in paths)
        assert [p.read_text() for p in paths] == ['A','B','A','B']
        paths[0].write_text('changed')
        (Path(output)/'result.tsv.gz').write_text('result')
    install(monkeypatch, fn)
    members = []
    for key in ('A','B'):
        path = app.resources._workspace.root/'uploads'/key
        path.write_text(key)
        record = app.resources.register(key, path, input_type='attachment', label='counts.tsv.gz',
                                        attribution='test', session_id='native')
        members.append(dict(resource_id=record.resource_id))
    tree = dict(members[1], relative_path='folder/nested/counts.tsv.gz')
    inputs = dict(single=dict(adapter='file', **members[0]), many=dict(adapter='files',members=members[::-1]),
                  tree=dict(adapter='directory', members=[tree]))
    row = call(app, 'paths', inputs=inputs, outputs={'output':{'directory':'nested/out'}}, save_inputs=['single'])
    assert row['status'] == 'succeeded', row
    assert (app.resources._workspace.root/'uploads/A').read_text() == 'A'
    import zipfile
    run = app._application.run_store.load(app._application.sessions.load('native').turn('paths').run_id)
    with zipfile.ZipFile(Path(run.steps[0].result['manifest_path']).with_name('outputs.zip')) as archive:
        assert archive.read('files/work/nested/out/result.tsv.gz') == b'result'
        assert [archive.read(p) for p in archive.namelist() if p.startswith('files/inputs')] == [b'changed']
    for invalid in [[tree,tree], [dict(tree, relative_path='folder/../counts.tsv.gz')]]:
        with pytest.raises(ValueError):
            call(app,'invalid',inputs=dict(tree=dict(adapter='directory',members=invalid)))
    with pytest.raises(ValueError, match='Session'):
        bind(app,'other',dict(package='scanpy',function='function',inputs=inputs))


def table(path):
    import h5py
    from anndata._io.specs import read_elem
    with h5py.File(path) as handle:
        return read_elem(handle['value'])


def test_returns_are_complete_previews_are_bounded(tmp_path):
    value={'series':pd.Series([1,2],name=None), 'named_frame':pd.DataFrame({'x':[1,2]}).rename_axis(index='row',columns='column'), 'array':np.arange(1000,dtype=np.int32), 'tuple':(None,True,'text'), 'frame':pd.DataFrame({'x':np.array([1,2],dtype=np.int64)})}
    nonfinite = worker.preserve(float('inf'), tmp_path, 'nonfinite')
    assert worker.preview(nonfinite, tmp_path)['preview'] == 'inf'
    saved=worker.preserve(value,tmp_path,'result')
    members = {item['key']['value']:item['value'] for item in saved['items']}
    np.testing.assert_array_equal(np.load(tmp_path/members['array']['file']),value['array'])
    assert members['tuple']['encoding'] == 'tuple'
    for key in ('frame','named_frame'):
        pd.testing.assert_frame_equal(table(tmp_path/members[key]['file']), value[key],check_names=False)
    pd.testing.assert_series_equal(table(tmp_path/members['series']['file']).iloc[:,0],value['series'],check_names=False)
    preview=worker.preview(saved,tmp_path)
    assert len(preview['items'][2]['value']['preview'])<300


def test_named_result_and_path_hints(tmp_path):
    from collections import namedtuple

    def read(path, file=None):
        """Read data.

        path
            Path to directory containing data.
        file
            File name used to save an object.
        """
    fields = worker.metadata('read', read)['parameters']
    assert [p['input_kind'] for p in fields] == ['directory', 'output']
    assert fields[1]['default'] is None and not fields[1]['required']
    pair = namedtuple('Pair', 'count sample')(2, np.arange(40))
    descriptor = worker.preserve(pair, tmp_path, 'pair')
    preview = worker.preview(descriptor, tmp_path)
    assert preview['fields'] == ['count', 'sample']
    assert preview['items'][0]['value'] == 2
    np.testing.assert_array_equal(np.load(tmp_path / descriptor['items'][1]['file']), pair.sample)


def test_no_data_and_unsupported_output_after_success(tmp_path,monkeypatch):
    def no_data(): return None
    install(monkeypatch,no_data)
    request=dict(package='scanpy',function='function',inputs={},parameters={},outputs={},stage=str(tmp_path))
    import os
    before=Path.cwd()
    try: worker.invoke(request)
    finally: os.chdir(before)
    result=json.loads((tmp_path/'result.json').read_text())
    assert result==dict(return_value=dict(type='builtins.NoneType',encoding='json',value=None),modified_inputs={},produced_files=[])
    other=tmp_path/'unsupported';other.mkdir()
    def unsupported():
        Path('retained.txt').write_text('native output before unsupported return')
        return object()
    install(monkeypatch, unsupported)
    try:
        worker.invoke(dict(request,stage=str(other)))
    finally: os.chdir(before)
    receipt = json.loads((other/'execution.json').read_text())
    assert receipt['native_execution']=='succeeded' and receipt['result_representation']=='partial'
    result = json.loads((other/'result.json').read_text())
    assert result['return_value'] == dict(type='builtins.object', encoding='summary')
    assert (other/'work/retained.txt').read_text() == 'native output before unsupported return'


def test_failed_optional_export_keeps_native_outputs(app, monkeypatch):
    def fn(data):
        Path('note.txt').write_text('completed')
        return [np.arange(3), object(), np.arange(2)]
    install(monkeypatch, fn)
    monkeypatch.setattr(worker, 'construct', lambda *args: np.ones(2))
    original = np.save
    def fail_one(path, value, **kwargs):
        if path.name in ('input-0.npy', 'return-2.npy'):
            path.write_bytes(b'partial')
            raise OSError('writer unavailable')
        original(path, value, **kwargs)
    monkeypatch.setattr(np, 'save', fail_one)
    row = call(app, 'partial', inputs=dict(data=dict(adapter='array',value=[1,1])), save_inputs=['data'])
    assert row['status'] == 'succeeded'
    preview = row['preview']
    assert preview['return_value']['items'][1]['encoding'] == 'summary'
    assert preview['modified_inputs']['data']['type'] == 'numpy.ndarray'
    assert 'writer unavailable' in preview['export_errors']['data']
    assert 'writer unavailable' in preview['export_errors']['return-2']
    files = {d['filename'] for d in row['downloads']}
    assert {'return-0.npy', 'outputs.zip', preview['produced_files'][0]['file']} <= files
    assert not {'input-0.npy', 'return-2.npy'} & files


def test_isolation_failure_never_retries(app, monkeypatch):
    install(monkeypatch, lambda: pytest.fail('unisolated execution'))
    calls = []
    def denied(command, log, **kwargs):
        calls.append(command)
        log.write_text('bwrap: Creating new namespace failed: Operation not permitted')
        return 1
    monkeypatch.setattr(owner, 'run', denied)
    row = call(app, 'denied')
    assert len(calls) == 1 and row['status'] == 'failed'
    assert row['native_error']['native_execution'] == 'not_started'
    assert 'user namespaces' in row['native_error']['message']
    monkeypatch.setattr(owner.shutil, 'which', lambda _: None)
    row = call(app, 'missing')
    assert len(calls) == 1 and row['native_error']['type'] == 'IsolationError'
    assert 'Install Bubblewrap' in row['native_error']['message']


def test_sequence_weights_need_the_fixed_embeddings(app, tmp_path, monkeypatch):
    import torch
    from epizoo.models import epizoo_seq
    from agent.tools.models import epizoo_sequence
    monkeypatch.setattr(epizoo_seq, 'SEAM', lambda cfg: torch.nn.Linear(2, 2))
    config = dict(seq_emb_dim=2, hidden_dim=3)
    embeddings = np.eye(2, dtype=np.float32)
    original = epizoo_seq.EpiZooSeq(embeddings, epizoo_seq.EpiZooSeqConfig(
        str(epizoo_sequence.config_directory()), **config))
    folder = tmp_path/'uploads'
    folder.mkdir(exist_ok=True)
    saved = worker.preserve(original, folder, 'tiny')
    assert 'cell_type_emb' not in original.state_dict()
    def register(key):
        filename = saved[key]
        return app.resources.register(key, folder/filename, input_type='attachment', label=filename,
                                      attribution='synthetic', session_id='native').resource_id
    weights = dict(adapter='weights', architecture='EpiZooSeq', config=saved['config'], resource_id=register('file'))
    install(monkeypatch, lambda model: model)
    def bind_model(**options):
        payload = dict(package='epizoo', function='function', inputs=dict(model=dict(weights, **options)),
                       parameters={}, outputs={}, call_id='sequence', expected_generation=0)
        return owner.arguments(bind(app, 'native', payload)[1].steps[0].arguments)['inputs']['model']
    with pytest.raises(ValueError, match='group_embeddings'):
        bind_model()
    for source in (embeddings.tolist(), dict(resource_id=register('embeddings'))):
        loaded = worker.construct(bind_model(group_embeddings=source), tmp_path)
        torch.testing.assert_close(loaded.cell_type_emb, original.cell_type_emb)
        torch.testing.assert_close(loaded.state_dict(), original.state_dict())

    bundle = folder/'arbitrary'
    epizoo_sequence.save_bundle(bundle, original, folder/saved['file'], ['B','A'], 'counts','human',20)
    uploaded = app.resources.register('bundle', bundle, input_type='attachment', label='arbitrary',
                                    attribution='synthetic', session_id='native')
    loaded = worker.construct(bind_model(resource_id=uploaded.resource_id), tmp_path)
    torch.testing.assert_close(loaded.cell_type_emb, original.cell_type_emb)
    torch.testing.assert_close(loaded.state_dict(), original.state_dict())


def test_files_and_multiple_outputs_are_distinct(tmp_path,monkeypatch):
    def generate():
        Path('actual.txt').write_text('actual native bytes')
        return [1, np.arange(3)]
    install(monkeypatch,generate)
    import os
    before=Path.cwd()
    try: worker.invoke(dict(package='scanpy',function='function',inputs={},parameters={},outputs={},stage=str(tmp_path)))
    finally: os.chdir(before)
    result=json.loads((tmp_path/'result.json').read_text())
    assert result['return_value']['encoding']=='list'
    assert result['modified_inputs']=={}
    result['produced_files'] = owner.collect_files(tmp_path, set())
    assert len(result['produced_files'])==1
    assert (tmp_path/'objects'/result['produced_files'][0]['file']).read_text()=='actual native bytes'


def test_structured_requests_never_enter_planner(app):
    from agent.schemas import AgentRequest
    with pytest.raises(ValueError,match='cannot enter planning'):
        app._application.runtime.run(AgentRequest('direct',None,{}))


def test_restarted_native_http_identity_is_exact(app, monkeypatch):
    from agent.web.app import _LocalWorkers
    install(monkeypatch, lambda value=1: value)
    call(app, 'saved', parameters={'value': 1})
    workers = _LocalWorkers(app, 1)
    payload = dict(call_id='saved', expected_generation=0, package='scanpy', function='function', inputs={}, parameters={'value': 1}, outputs={})
    try:
        workers.submit_native('native', payload)
        assert not workers.receipts
        with pytest.raises(ValueError, match='different parameters'):
            workers.submit_native('native', dict(payload, parameters={'value': 2}))
        assert len(app._application.sessions.load('native').turns) == 1
    finally:
        workers.close()


def test_long_table_cells_are_bounded_only_in_preview(tmp_path):
    value = pd.DataFrame({'text': ['x' * 100000]})
    saved = worker.preserve(value, tmp_path, 'long-table')
    assert len(worker.preview(saved, tmp_path)['preview']) < 1000
    pd.testing.assert_frame_equal(table(tmp_path/saved['file']), value)


def test_figure_axes_nested_identity_and_actual_rendering(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots()
    try:
        axes.plot([1, 3, 2], label='Native trace')
        axes.set_title('Actual native figure')
        reference = tmp_path / 'reference.png'
        figure.savefig(reference, bbox_inches='tight')
        value = {'figure': figure, 'nested': [axes, (figure, 7)]}
        saved = worker.preserve(value, tmp_path, 'result')
        members = saved['items']
        descriptors = [members[0]['value'], members[1]['value']['items'][0],
            members[1]['value']['items'][1]['items'][0]]
        assert [d['type'] for d in descriptors] == [
            'matplotlib.figure.Figure', type(axes).__module__ + '.' + type(axes).__qualname__, 'matplotlib.figure.Figure']
        assert len({d['file'] for d in descriptors}) == 1
        assert all(d['restorable'] is False for d in descriptors)
        assert (tmp_path / descriptors[0]['file']).read_bytes() == reference.read_bytes()
        assert '<svg' in (tmp_path / descriptors[0]['images']['svg']).read_text()
        assert len(list(tmp_path.glob('result*.png'))) == 1
        assert len(list(tmp_path.glob('result*.svg'))) == 1
        assert worker.preview(saved, tmp_path)['items'][0]['value']['file'] == descriptors[0]['file']
    finally:
        plt.close(figure)


def test_none_plot_captures_only_new_open_figures(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    import os
    existing = plt.figure()
    def plot():
        figure, ax = plt.subplots()
        ax.plot([2, 5, 1])
        # Native None stays None; no forced show/save/return argument.
    install(monkeypatch, plot)
    before = Path.cwd()
    try:
        worker.invoke(dict(package='scanpy', function='function', inputs={}, parameters={}, outputs={}, stage=str(tmp_path)))
    finally:
        os.chdir(before)
        for figure in worker.open_figures():
            if figure is not existing: plt.close(figure)
        plt.close(existing)
    data = json.loads((tmp_path / 'result.json').read_text())
    assert data['return_value'] == dict(type='builtins.NoneType', encoding='json', value=None)
    assert data['modified_inputs'] == {}
    assert len(data['produced_files']) == 2
    assert {Path(f['file']).suffix for f in data['produced_files']} == {'.png', '.svg'}
    assert all(f['representation'] == 'rendered_figure' for f in data['produced_files'])


def test_closed_unreturned_figure_is_not_fabricated(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    import os
    def plot():
        figure, ax = plt.subplots()
        ax.plot([1, 3])
        plt.close(figure)
    install(monkeypatch, plot)
    before = Path.cwd()
    try:
        worker.invoke(dict(package='scanpy', function='function', inputs={}, parameters={}, outputs={}, stage=str(tmp_path)))
    finally:
        os.chdir(before)
    data = json.loads((tmp_path/'result.json').read_text())
    assert data['return_value']['value'] is None and data['produced_files'] == []


def test_history_is_download_only(app, monkeypatch):
    import matplotlib.pyplot as plt
    figure, ax = plt.subplots()
    ax.plot([1, 2])
    try:
        install(monkeypatch, lambda: [figure, np.arange(3)])
        row = call(app, 'visual')
        assert row['status'] == 'succeeded', row
        assert 'outputs' not in row
        install(monkeypatch, lambda data: data)
        payload = dict(call_id='invalid-reuse', expected_generation=1, package='scanpy', function='function',
            inputs={'data': dict(adapter='accepted', revision_id=row['revision_id'], output='return/0')})
        with pytest.raises(ValueError, match='No input adapter'):
            bind(app, 'native', payload)
        assert len(app._application.sessions.load('native').turns) == 1
        # Images and ZIP go through the ordinary byte-checked delivery owner.
        import zipfile
        import io
        downloaded = {}
        for handle in app.scientific_artifact_handles('native', row['revision_id']):
            snapshot = app.prepare_scientific_artifact('native', row['revision_id'], handle.handle)
            try: downloaded[handle.filename] = b''.join(snapshot.iter_chunks())
            finally: snapshot.close()
        png = next(k for k in downloaded if k.endswith('.png'))
        assert downloaded[png].startswith(b'\x89PNG\r\n\x1a\n')
        with zipfile.ZipFile(io.BytesIO(downloaded['outputs.zip'])) as archive:
            assert archive.read('objects/' + png) == downloaded[png]
        install(monkeypatch, lambda: pytest.fail('Reopening replayed science'))
        assert history(app, 'native')['calls'][-1] == row
    finally:
        plt.close(figure)


def test_mixed_scientific_members_keep_values_and_native_types(tmp_path):
    from scipy import sparse
    value = [np.int32(4), sparse.csc_matrix([[0., 3.], [1., 0.]]),
        ad.AnnData(np.array([[1., 2.]])),
        {'x': (False, None, pd.Series([3, 4], name='series'))}]
    saved = worker.preserve(value, tmp_path, 'mixed')
    files = [tmp_path/item['file'] for item in saved['items'][:3]]
    assert np.load(files[0]).dtype == np.int32
    assert sparse.isspmatrix_csc(sparse.load_npz(files[1]))
    np.testing.assert_array_equal(ad.read_h5ad(files[2]).X, value[2].X)
    preview = worker.preview(saved, tmp_path)
    assert preview['items'][1]['shape'] == [2, 2]
    assert '3.0' in preview['items'][1]['preview']


def test_polars_ipc_retains_native_values(tmp_path):
    pl = pytest.importorskip('polars')
    value = pl.DataFrame({'a': [1, 2], 'text': ['native', None]})
    saved = worker.preserve(value, tmp_path, 'polars')
    assert pl.read_ipc(tmp_path/saved['file']).equals(value)
    assert worker.preview(saved, tmp_path)['preview'] == value.to_dicts()


def test_fortran_array_preview_keeps_native_order_and_full_data(tmp_path):
    value = np.asfortranarray(np.arange(120).reshape(12, 10))
    saved = worker.preserve(value, tmp_path, 'fortran')
    assert worker.preview(saved, tmp_path)['preview'] == repr(list(range(24)))
    restored = np.load(tmp_path/saved['file'])
    assert restored.flags.f_contiguous
    np.testing.assert_array_equal(restored, value)


def test_native_http_only_offers_installed_packages(tmp_path):
    from fastapi.testclient import TestClient
    from agent.web.app import create_app

    application = build_interactive_application(WebConfiguration(tmp_path, (), None))
    with TestClient(create_app(application)) as client:
        base = '/api/v1/native'
        packages = client.get(base + '/packages').json()['packages']
        assert 'Agent' not in {package['name'] for package in packages}
        assert client.get(base + '/functions', params={'package': 'Agent'}).status_code == 422
        session = client.post(base + '/sessions', json={}).json()
        path = base + '/sessions/' + session['session_id']
        for function in ('split_cells', 'summarize_cell_observations'):
            request = dict(package='Agent', function=function)
            assert client.get(base + '/functions', params=request).status_code == 422
            response = client.post(path + '/calls', json=dict(request, call_id=function, expected_generation=0))
            assert response.status_code == 422
        assert client.get(path).json() == session


@pytest.mark.parametrize('logging,finish', [(False,False), (True,False), (True,True)])
def test_native_epiagent_checkpoint_branch(app, tmp_path, monkeypatch, logging, finish):
    """Native binding, worker and publication. Substitute only tiny object construction and process isolation."""
    from epiagent.model import EpiAgent
    from epiagent.dataset import CellDatasetForUFE, collate_fn_for_UFE
    from agent.tools.models.training_checkpoint import session_checkpoints
    from agent.application.shared_resources import ScientificResourceLibrary
    from agent.tools._file_identity import file_closure
    from scipy import sparse
    import torch

    catalog = ScientificResourceLibrary(tmp_path/'library')
    monkeypatch.setattr(app.resources,'library',catalog)
    name='train.fine_tune_epiagent_for_UFE'
    fn=worker.functions('epiagent')[name]
    monkeypatch.setattr(owner,'discover',lambda *a:dict(functions=[worker.metadata(name,fn)]))
    paths={k:tmp_path/k for k in ('vocabulary','frequency','checkpoint')}
    for path in paths.values():
        path.write_bytes(b'tiny fixture')
    model=catalog.install('representation_model',dict(method='epiagent',species='human',assembly='hg38',
        files={k:file_closure([v])[0] for k,v in paths.items()}),
        label='tiny UFE',version='1',provenance='synthetic',usage='native smoke')
    matrix=ad.AnnData(sparse.eye(6,format='csr',dtype='f4'))
    matrix.obs['cell_sentences']=[str([i+4]) for i in range(6)]
    source=tmp_path/'uploads'/'data.h5ad'
    source.parent.mkdir(exist_ok=True)
    matrix.write_h5ad(source)
    data=app.resources.register('native-cells',source,input_type='h5ad',label='test',
        attribution='local',session_id='native')
    def construct(binding,work):
        if binding['adapter']=='model':
            return EpiAgent(vocab_size=10,num_layers=1,embedding_dim=16,num_attention_heads=2,
                            max_rank_embeddings=12,use_flash_attn=False,decoder_features=6)
        cells=ad.read_h5ad(binding['path'])
        dataset=CellDatasetForUFE(cells,cells.obs.cell_sentences.tolist(),num_cCRE=6)
        return torch.utils.data.DataLoader(dataset,batch_size=2,shuffle=True,collate_fn=collate_fn_for_UFE)
    monkeypatch.setattr(worker,'construct',construct)
    if finish:
        from fastapi.testclient import TestClient
        from agent.tools import training_progress as progress
        from agent.web.app import create_app
        write = progress._write
        def request(value, observation):
            write(value, observation)
            if generation == 0 and observation.get('completed') == 1 and observation['phase'] == 'training':
                with TestClient(create_app(app)) as client:
                    path = '/api/v1/native/sessions/native/calls/native-0/finish-training'
                    def status():
                        return history(app, 'native')['calls'][-1]['training_progress']
                    token = status()['finish_token']
                    assert client.post(path, params=dict(token='stale')).status_code == 409
                    assert not status()['finishing']
                    assert client.post(path, params=dict(token=token)).status_code == 200
                    assert status()['finishing']
        monkeypatch.setattr(progress, '_write', request)
    inputs=dict(model=dict(adapter='model',model_resource_id=model['id']),
                train_dataloader=dict(adapter='cell_loader',resource_id=data.resource_id,options={}))
    for generation in (0,1):
        if generation:
            paths['checkpoint'].unlink()
            if not logging:
                inputs.pop('model')
            duplicate = source.with_name('renamed.h5ad')
            duplicate.write_bytes(source.read_bytes())
            uploaded = app.resources.register('reupload',duplicate,input_type='h5ad',label='renamed.h5ad',
                attribution='local',session_id='native')
            inputs['train_dataloader']['resource_id'] = uploaded.resource_id
        payload=dict(call_id='native-'+str(generation),expected_generation=generation,
            package='epiagent',function=name,inputs=inputs,outputs={},
            parameters=dict(num_steps=3 if finish else 2+generation,save_steps=4 if finish else 1,
                is_logging=logging,log_steps=1,optimizer_fused=False,
                device='cpu',warmup_steps=1,**(dict(resume_checkpoint=parent,extra_steps=1) if generation else {})))
        execute(app,'native',payload,bind(app,'native',payload))
        state=app._application.sessions.load('native')
        run=app._application.run_store.load(state.turns[-1].run_id)
        assert state.generation==generation+1,run.to_dict()
        pointer,record=next(session_checkpoints(app._application,'native'))
        assert record['step']==2+generation and not record['split']
        preview = history(app, 'native')['calls'][-1]['preview']
        files = {item['file'] for item in preview['produced_files']}
        assert {'training_history.tsv', 'training_summary.json'} <= files
        assert ('training.png' in files) == logging
        assert preview['training_summary']['records'] == (2+generation if logging else 0)
        if finish and generation == 0:
            summary = preview['training_summary']
            assert summary['requested_iterations'] == record['horizon'] == 3
            assert summary['completion_reason'] == record['completion_reason'] == 'user_requested'
            assert summary['optimizer_updates'] == summary['executed_iterations'] == 2
        else:
            assert 'completion_reason' not in record
        if generation:
            assert record['parent']['checkpoint']==parent
        parent=pointer['checkpoint']

    # The trainer itself checks its effective settings on exact continuation.
    if not logging:
        incompatible = dict(payload, call_id='wrong-warmup', expected_generation=2,
            parameters=dict(payload['parameters'], resume_checkpoint=parent, num_steps=4, warmup_steps=2))
        row = execute(app, 'native', incompatible, bind(app, 'native', incompatible))['calls'][0]
        assert row['status'] == 'failed'
        assert 'Incompatible checkpoint training configuration' in str(row['errors'])


@pytest.mark.parametrize('name', ['epizoo_x.EpiZooX', 'epizoo_cancer.EpiZooCancer'])
def test_configured_native_constructor(tmp_path, monkeypatch, name):
    fn = 'models.' + name
    metadata = worker.metadata(fn, worker.functions('epizoo')[fn])
    cfg, = metadata['parameters']
    assert cfg['configuration'] == name.split('.')[-1] + 'Config'
    assert cfg['default'] is None and not cfg['required']
    options = dict(vocab_size=12, emb_dim=32, num_heads=2, num_layers=1, max_rank=8, use_flash_attn=False)
    if name.endswith('Cancer'):
        options.update(human_vocab_size=4, mouse_vocab_size=4, num_cancer_types=2)
    monkeypatch.chdir(tmp_path)
    worker.invoke(dict(package='epizoo', function=fn, stage=str(tmp_path), parameters={},
                       inputs=dict(cfg=dict(adapter='configuration', config=options))))
    model = json.loads((tmp_path/'result.json').read_text())['return_value']
    assert model['config'].items() >= options.items()
    assert model['architecture'] == name.split('.')[-1]
    assert (tmp_path/'objects'/model['file']).stat().st_size > 0


def test_native_storage_inspection_avoids_string_reads(tmp_path, monkeypatch):
    import h5py
    from agent.tools.analysis import peak_h5ad
    path = tmp_path / 'cells.h5ad'
    with h5py.File(path, 'w') as f:
        f.create_group('obs').create_dataset('labels', data=['one', 'two'])
        f.create_dataset('records', data=np.array([(b'one',)], dtype=[('name','S3')]))
    def unexpected(*args):
        pytest.fail('read string values during storage-only inspection')
    with monkeypatch.context() as scope:
        scope.setattr(peak_h5ad, 'strings', unexpected)
        scope.setattr(peak_h5ad, 'record_strings', unexpected)
        peak_h5ad.inspect(path, require_matrix=False, max_logical_bytes=None, storage_only=True)
    with pytest.raises(ValueError, match='storage limit'):
        peak_h5ad.inspect(path, require_matrix=False, max_logical_bytes=1)
    with h5py.File(path, 'a') as f:
        f['external'] = h5py.ExternalLink('other.h5', 'data')
    with pytest.raises(ValueError, match='Indirect'):
        peak_h5ad.inspect(path, require_matrix=False, max_logical_bytes=None, storage_only=True)


def test_installed_and_uploaded_backbones_and_exact_classifier(app, tmp_path, monkeypatch):
    import torch
    from epiagent.model import EpiAgent
    from agent.application.shared_resources import ScientificResourceLibrary
    from agent.tools._file_identity import file_closure
    from agent.tools.analysis.native_model_objects import descriptor

    install(monkeypatch, lambda model: model)
    catalog = ScientificResourceLibrary(tmp_path/'library')
    monkeypatch.setattr(app.resources, 'library', catalog)
    cfg = dict(num_attention_heads=2, use_flash_attn=False)
    source = EpiAgent(**cfg, vocab_size=16, embedding_dim=16, num_layers=1, max_rank_embeddings=12)
    folder = tmp_path/'uploads'
    folder.mkdir(exist_ok=True)
    path = folder/'backbone.pth'
    torch.save(source.state_dict(), path)
    paths = dict(checkpoint=path, frequency=folder/'frequency', vocabulary=folder/'vocabulary')
    for name in ('frequency', 'vocabulary'):
        paths[name].write_bytes(b'not consumed')
    resource = catalog.install('representation_model',dict(method='epiagent',species='human',assembly='hg38',
        architecture=cfg,files={k:file_closure([v])[0] for k,v in paths.items()}),
        label='tiny',version='1',provenance='synthetic',usage='test')

    def register(path):
        return app.resources.register(path.stem, path, input_type='attachment', label=path.name,
                                      attribution='synthetic', session_id='native').resource_id
    def binding(**kwargs):
        entry = dict(architecture='EpiAgent_supervised', **kwargs)
        payload = dict(package='epiagent', function='function', inputs=dict(model=entry),
                       parameters={}, outputs={}, call_id='classifier', expected_generation=0)
        return owner.arguments(bind(app, 'native', payload)[1].steps[0].arguments)['inputs']['model']

    labels = ['B','A']
    installed = binding(adapter='model', model_resource_id=resource['id'], classes=labels)
    uploaded = binding(adapter='weights', resource_id=register(path), classes=labels,
                       from_backbone=True, config=dict(architecture='EpiAgent', config=cfg))
    torch.manual_seed(41)
    first = worker.construct(installed, tmp_path)
    torch.manual_seed(41)
    second = worker.construct(uploaded, tmp_path)
    torch.testing.assert_close(first.state_dict(), second.state_dict(), atol=0, rtol=0)
    export = folder/'classifier.pth'
    info = descriptor(first, export)
    exact = dict(adapter='weights', resource_id=register(export), config=info)
    restored = worker.construct(binding(**exact), tmp_path)
    assert restored._agent_classes == labels and restored.config.num_attention_heads == 2
    torch.testing.assert_close(first.state_dict(), restored.state_dict())
    with pytest.raises(ValueError, match='Conflicting'):
        binding(**exact, classes=labels[::-1])


@pytest.mark.parametrize('architecture', ['EpiZooDI', 'EpiAgent_MSE', 'EpiAgent_supervised', 'EpiAgent_BC'])
def test_native_export_identifies_exact_model(app, tmp_path, monkeypatch, architecture):
    import torch
    from epiagent.model import EpiAgent, EpiAgent_BC, EpiAgent_supervised
    from epizoo.models.epizoo import EpiZooConfig
    from epizoo.models.epizoo_di import EpiZooDI
    from agent.tools.analysis.native_model_objects import descriptor

    install(monkeypatch, lambda model: model)
    cfg = dict(vocab_size=16, embedding_dim=16, num_layers=1, num_attention_heads=2,
               max_rank_embeddings=12, use_flash_attn=False)
    if architecture == 'EpiZooDI':
        model = EpiZooDI(EpiZooConfig(vocab_size=16, human_vocab_size=6, mouse_vocab_size=6,
                         emb_dim=16, num_layers=1, num_heads=2, max_rank=12, use_flash_attn=False))
    elif architecture == 'EpiAgent_MSE':
        model = EpiAgent(**cfg)
        model.criterion_SR = torch.nn.MSELoss()
    elif architecture == 'EpiAgent_BC':
        model = EpiAgent_BC(**cfg, batch_num=2)
    else:
        model = EpiAgent_supervised(**cfg, num_classes=2)
        model._agent_classes = ['B', 'A']
    path = tmp_path/'uploads'/'model.pth'
    path.parent.mkdir(exist_ok=True)
    info = descriptor(model, path)
    resource = app.resources.register('weights', path, input_type='attachment', label=path.name,
                                      attribution='synthetic', session_id='native')
    def binding(**settings):
        entry = dict(adapter='weights', resource_id=resource.resource_id, config=info, **settings)
        payload = dict(package=info['package'], function='function', inputs=dict(model=entry),
                       parameters={}, outputs={}, call_id='restore', expected_generation=0)
        return owner.arguments(bind(app, 'native', payload)[1].steps[0].arguments)['inputs']['model']

    restored = worker.construct(binding(), tmp_path)
    assert type(restored) is type(model)
    if architecture in ('EpiAgent_MSE', 'EpiZooDI'):
        loss = restored.criterion_SR if architecture == 'EpiAgent_MSE' else restored.signal_loss_fn
        assert isinstance(loss, torch.nn.MSELoss)
    if architecture == 'EpiAgent_supervised':
        assert restored._agent_classes == ['B', 'A']
    torch.testing.assert_close(model.state_dict(), restored.state_dict(), atol=0, rtol=0)
    with pytest.raises(ValueError, match='architecture'):
        binding(architecture='EpiZoo' if architecture == 'EpiZooDI' else 'EpiAgent')
