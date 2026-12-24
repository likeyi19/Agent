"""Simulated native-layout fixtures exercise delivery, not biological validity."""
from io import BytesIO
from types import SimpleNamespace
import hashlib

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from agent.application import statistical_delivery as owner
from agent.application.delivery_policy import DeliveryPolicy
from agent.application.matrix_delivery import MatrixDownloadPreparer, MatrixDeliveryError


def fixture(tmp_path, tool):
    x = sparse.csr_matrix([[2, 0, 4], [0, 5, 1]], dtype=np.int64) if tool == 'build_replicate_pseudobulk' else None
    data = ad.AnnData(X=x, obs=pd.DataFrame({'condition':['treated','control'],
        'replicate':['mouse-2','mouse-1']},index=['sample-2','sample-1']),
        var=pd.DataFrame({'logFC':[1.,np.nan,-1.], 'da_status':['tested','filtered','tested']},
                         index=['peak-3','peak-1','peak-2']),
        uns={'method':{'source_path':'/private/server/input.h5ad', 'model':{'checkpoint_path':'/private/model'},
            'normalization':'TMM', 'optional':None, 'version':2,
            'credentials':{'value':'private-credential-fixture'}}})
    path = tmp_path/'result.h5ad';data.write_h5ad(path,compression='gzip')
    item = SimpleNamespace(path=path,managed_root=tmp_path,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        size_bytes=path.stat().st_size,contract=owner.CONTRACT,role=owner.ROLE,
        manifest={},
        reference=SimpleNamespace(filename=owner.TOOLS[tool][2]))
    return item,data


@pytest.mark.parametrize('tool',list(owner.TOOLS))
def test_statistical_snapshot_preserves_axes_values_and_safe_methods(tmp_path,tool):
    item,source=fixture(tmp_path,tool);before=item.path.read_bytes()
    manager=MatrixDownloadPreparer();snapshot=manager.prepare(item)
    try:
        payload=b''.join(snapshot.iter_chunks())
        assert snapshot.source_sha256==item.sha256
        assert snapshot.sha256==hashlib.sha256(payload).hexdigest()
        result=ad.read_h5ad(BytesIO(payload))
        pd.testing.assert_frame_equal(source.obs,result.obs)
        pd.testing.assert_frame_equal(source.var,result.var)
        assert result.uns['method']['normalization']=='TMM' and result.uns['method']['optional'] is None
        assert 'source_path' not in result.uns['method']
        assert 'credentials' not in result.uns['method']
        assert 'checkpoint_path' not in result.uns['method']['model']
        assert 'agent_scientific_export' not in result.uns
        if source.X is None:assert result.X is None
        else:assert sparse.isspmatrix_csr(result.X) and (source.X!=result.X).nnz==0
    finally:snapshot.close()
    assert manager.active_count==0 and item.path.read_bytes()==before


@pytest.mark.parametrize('damage',['missing','changed_bytes','private_identity','external_link'])
def test_statistical_export_rejects_invalid_bytes_or_scientific_identity(tmp_path,damage):
    item,_=fixture(tmp_path,'build_replicate_pseudobulk')
    if damage == 'missing':
        item.path.unlink()
    elif damage == 'changed_bytes':
        item.sha256 = '0' * 64
    else:
        with h5py.File(item.path,'r+') as f:
            if damage=='private_identity':f['obs/replicate'][0]='/private/identity'
            else:f['external']=h5py.ExternalLink('/private/file','/data')
        item.sha256=hashlib.sha256(item.path.read_bytes()).hexdigest();item.size_bytes=item.path.stat().st_size
    manager=MatrixDownloadPreparer()
    with pytest.raises(MatrixDeliveryError) as error:
        manager.prepare(item)
    assert error.value.code == ('SCIENTIFIC_DOWNLOAD_UNAVAILABLE' if damage == 'missing' else 'SCIENTIFIC_DOWNLOAD_FAILED')
    assert manager.active_count==0


def test_axis_only_delivery_does_not_admit_missing_count_matrix(tmp_path):
    from agent.tools.analysis.peak_h5ad import inspect
    item,_=fixture(tmp_path,'run_replicate_differential_accessibility')
    with pytest.raises(ValueError,match='requires X'):
        inspect(item.path)
    inspect(item.path,require_matrix=False)


def test_native_peak_export_reencodes_filters_and_enforces_completed_size(tmp_path):
    from anndata.io import write_elem
    from agent.application.native_delivery import definitions

    plugin = pytest.importorskip('hdf5plugin')
    counts = np.random.default_rng(4).integers(1, 65537, size=(64, 4096), dtype=np.uint32)
    data = ad.AnnData(
        sparse.csr_matrix(counts),
        obs=pd.DataFrame(index=[f'cell-{i}' for i in range(64, 0, -1)]),
        var=pd.DataFrame(
            {'chrom': ['chr1'] * 4096},
            index=[f'chr1:{i * 10}-{i * 10 + 9}' for i in range(4096, 0, -1)],
        ),
    )
    path = tmp_path / 'result.h5ad'
    with h5py.File(path, 'w') as handle:
        handle.attrs.update({'encoding-type': 'anndata', 'encoding-version': '0.1.0'})
        write_elem(handle, 'X', data.X, dataset_kwargs=plugin.Blosc(
            cname='zstd', clevel=5, shuffle=plugin.Blosc.BITSHUFFLE))
        write_elem(handle, 'obs', data.obs, dataset_kwargs={'compression': 'gzip'})
        write_elem(handle, 'var', data.var)
        write_elem(handle, 'uns', {'method': {
            'source_path': '/private/input.h5ad', 'counting': 'paired-insertion',
        }})
        assert handle['X/data'].compression == 'unknown'
        for key in ('var/_index', 'var/chrom'):
            assert handle[key].chunks is None
            assert h5py.check_string_dtype(handle[key].dtype).length is None

    before = path.read_bytes()
    spec = dict(definitions())['run_snapatac2']
    item = SimpleNamespace(
        path=path, managed_root=tmp_path, sha256=hashlib.sha256(before).hexdigest(),
        size_bytes=len(before), contract=spec.contract, role='result.h5ad',
        manifest=dict(tool_name='run_snapatac2', function_name='snapatac2.pp.make_peak_matrix'),
    )
    preparer = MatrixDownloadPreparer()
    with preparer.prepare(item) as snapshot:
        payload = b''.join(snapshot.iter_chunks())
        assert len(payload) > len(before) + 65536
        assert preparer._reserved_bytes == len(payload)
        assert snapshot.source_sha256 == item.sha256
    result = ad.read_h5ad(BytesIO(payload))
    pd.testing.assert_frame_equal(result.obs, data.obs)
    pd.testing.assert_frame_equal(result.var, data.var)
    assert sparse.isspmatrix_csr(result.X) and result.X.dtype == counts.dtype
    assert (result.X != data.X).nnz == 0
    assert result.uns['method'] == {'counting': 'paired-insertion'}
    assert 'agent_scientific_export' not in result.uns
    with h5py.File(BytesIO(payload), 'r') as handle:
        assert handle['X/data'].compression == 'gzip'

    capped = MatrixDownloadPreparer(DeliveryPolicy(delivered_bytes=len(payload) - 1))
    with pytest.raises(MatrixDeliveryError) as error:
        capped.prepare(item)
    assert error.value.code == 'SCIENTIFIC_DOWNLOAD_LIMIT'
    assert capped.active_count == 0
    assert capped._reserved_bytes == 0
    assert preparer.active_count == 0
    assert path.read_bytes() == before


@pytest.mark.parametrize('tool', ['subset_cells', 'concat_cells', 'integrate_reference_data', 'map_query_data'])
@pytest.mark.parametrize('redact', [False, True])
def test_native_long_annotations(tmp_path, tool, redact):
    from agent.application.native_delivery import definitions

    first, second = 'a' * 106773, '细胞🙂' * 8111 + '尾'
    obs = pd.DataFrame({'cell_sentences': [first, second, first],
                        'other': pd.Categorical([second, first, first], ordered=True)},
                       index=['c', 'b', 'a'])
    data = ad.AnnData(sparse.eye(3, format='csr'), obs=obs)
    if redact:
        data.uns['method'] = {'private': second + ' /private/source', 'safe': first}
    path = tmp_path/'native.h5ad'
    data.write_h5ad(path, convert_strings_to_categoricals=False)
    before = path.read_bytes()
    spec = dict(definitions())[tool]
    item = SimpleNamespace(path=path, managed_root=tmp_path, sha256=hashlib.sha256(before).hexdigest(),
        size_bytes=len(before), contract=spec.contract, role=spec.h5ad_roles[0], manifest=dict(tool_name=tool))
    policy = DeliveryPolicy() if redact else DeliveryPolicy(temporary_bytes=len(before))
    with MatrixDownloadPreparer(policy).prepare(item) as snapshot:
        payload = b''.join(snapshot.iter_chunks())
        assert snapshot.source_sha256 == item.sha256
        assert hashlib.sha256(payload).hexdigest() == snapshot.sha256
    if not redact:
        assert payload == before
    result = ad.read_h5ad(BytesIO(payload))
    pd.testing.assert_frame_equal(result.obs, obs)
    assert result.uns == ({'method': {'safe': first}} if redact else {})
    assert b'/private/source' not in payload
    assert path.read_bytes() == before


def test_composed_export_retains_long_annotations_and_requires_ordered_cells(tmp_path):
    from agent.application import analysis_delivery as analysis

    text = '细胞🙂' * 12000
    obs = pd.DataFrame({'note': [text, 'x'], 'hidden': ['/private/file', 'y']}, index=['z', 'a'])
    original = ad.AnnData(sparse.eye(2, format='csr'), obs=obs)
    path = tmp_path/'original.h5ad'
    original.write_h5ad(path)
    accepted = ad.AnnData(obs=pd.DataFrame({'annotation': pd.Categorical(['a', text])}, index=obs.index))
    extra = tmp_path/'output.h5ad'

    def pin(file):
        return dict(path=file, managed_root=tmp_path, size_bytes=file.stat().st_size,
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest())

    def prepare(data, field='result:annotation'):
        data.write_h5ad(extra)
        source = pin(path)
        manifest = dict(original_source=source, sources=[pin(extra)], recipe_handle='e' * 64, contents={},
                        components=[dict(slot='obs', field=field, source_index=0, destination='assigned')])
        item = SimpleNamespace(**source, contract=analysis.COMPOSED_CONTRACT, role=analysis.COMPOSED_ROLE,
            reference=SimpleNamespace(filename=analysis.COMPOSED_FILENAME), manifest=manifest)
        return MatrixDownloadPreparer().prepare(item)

    with prepare(accepted) as snapshot:
        result = ad.read_h5ad(BytesIO(b''.join(snapshot.iter_chunks())))
    assert result.obs.note.tolist() == [text, 'x']
    assert 'hidden' not in result.obs
    pd.testing.assert_series_equal(result.obs.assigned, accepted.obs.annotation.rename('assigned'))
    with pytest.raises(MatrixDeliveryError, match='prepared'):
        prepare(accepted, 'source:hidden')
    with pytest.raises(MatrixDeliveryError, match='prepared') as error:
        prepare(accepted[::-1].copy())
    assert error.value.code == 'SCIENTIFIC_DOWNLOAD_FAILED'


def test_overlapping_h5ad_rewrites_account_only_for_live_bytes(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Barrier
    from agent.tools.analysis import h5ad_delivery

    item, source = fixture(tmp_path, 'build_replicate_pseudobulk')
    manager = MatrixDownloadPreparer(DeliveryPolicy(temporary_bytes=8 * item.size_bytes))
    original = h5ad_delivery.export_destination
    overlap = Barrier(2, timeout=10)

    @contextmanager
    def observed(stream, max_bytes):
        with original(stream, max_bytes) as target:
            yield target
            target.flush()
            # Both sources and both unfinished derivatives must coexist.
            overlap.wait()
            assert manager.active_count == 2
            assert 2 * item.size_bytes < manager._reserved_bytes < manager.policy.temporary_bytes
            overlap.wait()

    monkeypatch.setattr(h5ad_delivery, 'export_destination', observed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(manager.prepare, item) for _ in range(2)]
        with futures[0].result() as first, futures[1].result() as second:
            assert manager._reserved_bytes == first.size_bytes + second.size_bytes
            for download in (first, second):
                payload = b''.join(download.iter_chunks())
                assert hashlib.sha256(payload).hexdigest() == download.sha256
                assert (ad.read_h5ad(BytesIO(payload)).X != source.X).nnz == 0
                assert b'/private/' not in payload
    assert manager.active_count == manager._reserved_bytes == 0


@pytest.mark.parametrize('failure', ['disk', 'temporary', 'interrupted'])
def test_rewrite_failure_releases_source_and_derivative(tmp_path, monkeypatch, failure):
    from agent.application import matrix_delivery as delivery
    item, _ = fixture(tmp_path, 'build_replicate_pseudobulk')
    before = item.path.read_bytes()
    policy = DeliveryPolicy(temporary_bytes=len(before) + 1) if failure == 'temporary' else DeliveryPolicy()
    manager = MatrixDownloadPreparer(policy)
    original = delivery._copy

    def interrupted(source, target, omitted):
        target.create_dataset('sample', data=[1, 2, 3])
        target.flush()
        assert manager._reserved_bytes > len(before)
        raise InterruptedError()

    if failure == 'interrupted':
        monkeypatch.setattr(delivery, '_copy', interrupted)
    if failure == 'disk':
        def no_room(source, target, omitted):
            monkeypatch.setattr(delivery, "_copy", original)
            monkeypatch.setattr(delivery.shutil, 'disk_usage',
                                lambda _: SimpleNamespace(free=delivery._DISK_MARGIN_BYTES))
            original(source, target, omitted)
        monkeypatch.setattr(delivery, '_copy', no_room)
    with pytest.raises(MatrixDeliveryError) as error:
        manager.prepare(item)
    assert error.value.code == ('SCIENTIFIC_DOWNLOAD_FAILED' if failure == 'interrupted' else 'SCIENTIFIC_DOWNLOAD_BUSY')
    assert manager.active_count == manager._reserved_bytes == 0
    assert item.path.read_bytes() == before
