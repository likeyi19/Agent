"""Align a measured scATAC matrix to a model's ordered cCRE BED."""
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from agent.tools.analysis.sequence_reference import coordinates


MEASUREMENTS = ('peak_counts', 'fragment_counts', 'binary_accessibility', 'insertion_counts',
                'paired_insertion_counts', 'summed_peak_signal')


@lru_cache(maxsize=128)
def prepared_count_like(path, snapshot):
    """Reuse a bounded X check across questions only for the same file snapshot."""
    import h5py
    from agent.tools._file_identity import unchanged
    from agent.tools.analysis.peak_h5ad import inspect

    with h5py.File(path, 'r') as handle:
        inspect(handle, require_matrix=False, metadata_paths=('X',), storage_only=True, max_logical_bytes=None)
        compatible = count_like_matrix(handle)
    unchanged({str(path): snapshot})
    return compatible


def count_like_matrix(handle):
    """Check numeric compatibility with count-based preprocessing without assigning a measurement."""
    import h5py
    from agent.tools._cancellation import cancellation_checkpoint
    from agent.tools.analysis.peak_h5ad import metadata_item

    values = metadata_item(handle, 'X')
    if isinstance(values, h5py.Group) and values.attrs.get('encoding-type') in ('csr_matrix', 'csc_matrix', b'csr_matrix', b'csc_matrix'):
        values = metadata_item(handle, 'X/data')
    if not isinstance(values, h5py.Dataset) or values.ndim not in (1, 2):
        return None
    if values.dtype.kind not in 'biuf':
        return False
    rows = max(1, 1_000_000 // (max(1, values.shape[1]) if values.ndim == 2 else 1))
    for start in range(0, len(values), rows):
        cancellation_checkpoint()
        block = values[start:start + rows]
        if (block < 0).any() or (values.dtype.kind == 'f' and
                                 (not np.isfinite(block).all() or (block != np.floor(block)).any())):
            return False
    return True


def _vocabulary(vocabulary):
    target = pd.read_csv(vocabulary, sep='\t', header=None, usecols=[0, 1, 2],
                         names=['chrom', 'start', 'end'], dtype={'chrom': str})
    names = pd.Index(target.chrom + ':' + target.start.astype(str) + '-' + target.end.astype(str))
    if not names.is_unique:
        raise ValueError('Model vocabulary contains duplicate intervals')
    return target, names


def prepare_matrix(data, vocabulary, *, assembly, reference_assembly,
                   coordinate_source='feature_names', coordinate_system='zero_based_half_open'):
    """Return the matrix and transformation applied to the selected source."""
    if assembly != reference_assembly or not assembly:
        raise ValueError('Source and cCRE reference assemblies must agree')
    if data.X is None:
        raise ValueError('A measured matrix is required')
    target, names = vocabulary if isinstance(vocabulary, tuple) else _vocabulary(vocabulary)
    canonical_names = coordinate_source == "feature_names" and coordinate_system == "zero_based_half_open"
    if canonical_names and data.var_names.equals(names):
        return data, 'ordered_cCRE_matrix'
    if canonical_names and data.n_vars == len(names) and data.var_names.is_unique:
        order = data.var_names.get_indexer(names)
        if (order >= 0).all():
            return data[:, order], 'reordered_cCRE_matrix'

    peaks, _ = coordinates(data.var, dict(coordinate_source=coordinate_source,
                                          coordinate_system=coordinate_system))
    if len(peaks) == len(names):
        source_names = pd.Index([f'{chrom}:{start}-{end}' for chrom,start,end in peaks])
        if source_names.is_unique:
            order = source_names.get_indexer(names)
            if (order >= 0).all():
                aligned = ad.AnnData(sparse.csr_matrix(data.X)[:,order], obs=data.obs.copy(),
                                     var=pd.DataFrame(index=names))
                return aligned, 'reordered_cCRE_matrix'
    with tempfile.TemporaryDirectory(prefix='peak-ccre-') as temp:
        root = Path(temp)
        pd.DataFrame(peaks).assign(position=np.arange(len(peaks))).to_csv(
            root / 'peaks.bed', sep='\t', index=False, header=False)
        target.assign(position=np.arange(len(target))).to_csv(
            root / 'targets.bed', sep='\t', index=False, header=False)
        pairs = root / 'overlaps.tsv'
        with pairs.open('wb') as output:
            subprocess.run(['bedtools', 'intersect', '-wa', '-wb', '-a', str(root / 'peaks.bed'),
                            '-b', str(root / 'targets.bed')], stdout=output, check=True)
        if pairs.stat().st_size:
            rows, cols = np.loadtxt(pairs, usecols=(3, 7), dtype=np.int64, ndmin=2).T
        else:
            rows = cols = np.empty(0, dtype=np.int64)
    # Integral accumulation must not overflow the source count storage (often uint8).
    dtype = np.result_type(data.X.dtype, np.int64)
    overlap = sparse.csr_matrix((np.ones(len(rows), dtype=dtype), (rows, cols)),
                                shape=(data.n_vars, len(target)))
    matrix = sparse.csr_matrix(data.X) @ overlap
    return ad.AnnData(matrix, obs=data.obs.copy(), var=pd.DataFrame(index=names)), 'summed_peak_signal'


def measured_input(path, checksum, vocabulary, *, context, assembly, reference_assembly, declared_measurement=None, in_memory_counts=False):
    """Use exact accepted population ancestry when fragment measurements are available."""
    import h5py
    import hdf5plugin  # Register native fragment compression filters.
    from anndata.io import read_elem, sparse_dataset
    from agent.tools.analysis.native_gene_activity import population_ancestry
    from agent.tools.analysis.native_matrix import SNAPATAC2
    from agent.tools.analysis.peak_h5ad import matrix_measurement, scientific_properties
    from agent.tools.data.authority_context import authority_operation

    if assembly != reference_assembly:
        raise ValueError('Source and model vocabulary assemblies differ')
    path = str(path)
    with h5py.File(path, 'r') as handle:
        axis = None
        if 'uns' in handle and 'assembly' in handle['uns'] and read_elem(handle['uns']['assembly']) != assembly:
            raise ValueError('Declared assembly differs from the source')
        measurement = matrix_measurement(handle, 'X')
        if measurement == 'unspecified_retained_measurement':
            measurement = None
        measured = (measurement or declared_measurement) in MEASUREMENTS and not (
            measurement and declared_measurement and measurement != declared_measurement)
        if measured and 'X' in handle and handle['X'].attrs.get('encoding-type') not in ('null', b'null'):
            from agent.tools.analysis.peak_h5ad import _axis_names
            var = pd.Index(_axis_names(handle, 'var'))
            axis = _vocabulary(vocabulary['path'])
            _, names = axis
            if var.equals(names):
                return ad.read_h5ad(path), 'ordered_cCRE_matrix', path, checksum
            if len(var) == len(names) and var.is_unique:
                order = var.get_indexer(names)
                if (order >= 0).all():
                    return ad.read_h5ad(path)[:, order], 'reordered_cCRE_matrix', path, checksum
        obs = read_elem(handle['obs'])
    lineage = population_ancestry(path, checksum, context) if context is not None else {(path,checksum):range(len(obs))}
    for (source, source_sha), positions in lineage.items():
        if not scientific_properties(source, ('fragment_storage',)).get('fragment_storage'):
            continue
        # The isolated SnapATAC2 interpreter exchanges sparse arrays with the
        # model worker. Use shared memory for this private, short-lived transfer.
        ipc_dir = '/dev/shm' if in_memory_counts and Path('/dev/shm').is_dir() else None
        with tempfile.TemporaryDirectory(prefix='model-fragments-', dir=ipc_dir) as tmp:
            original = Path(source)
            with h5py.File(original, 'r') as handle:
                src_obs = read_elem(handle['obs'])
                if not src_obs.index.take(positions).equals(obs.index):
                    raise ValueError('Fragment lineage differs from the selected cell identities')
                if not in_memory_counts and (len(positions) != len(src_obs) or list(positions) != list(range(len(obs)))):
                    key = next(k for k in ('fragment_paired','fragment_single') if k in handle['obsm'])
                    subset = ad.AnnData(obs=obs.copy(), obsm={key:sparse_dataset(handle['obsm'][key])[list(positions)]},
                                        uns=read_elem(handle['uns']))
                    original = Path(tmp)/'selected.h5ad'
                    subset.write_h5ad(original)
            if in_memory_counts:
                stage = Path(tmp)/'counts'
                stage.mkdir()
                args = dict(input_path=str(original), function_name='pp.make_peak_matrix',
                            peaks_path=vocabulary['path'], counting_strategy='fragment')
                SNAPATAC2.native(args, stage, None, fragment_rows=positions)
                with np.load(stage/'region-counts.npz', allow_pickle=False) as result:
                    counts = sparse.csr_matrix((result['data'], result['indices'], result['indptr']),
                                               shape=tuple(result['shape']))
                    matrix = ad.AnnData(counts, obs=pd.DataFrame(index=result['cells']),
                                        var=pd.DataFrame(index=result['regions']))
            else:
                with authority_operation(None):
                    result = SNAPATAC2.invoke_snapatac2(input_path=str(original), output_dir=str(Path(tmp)/'counts'),
                        function_name='pp.make_peak_matrix', peaks_path=vocabulary['path'], peaks_sha256=vocabulary['sha256'],
                        counting_strategy='fragment')
                matrix = ad.read_h5ad(result['matrix_path'])
            if not matrix.obs_names.equals(obs.index):
                raise ValueError('Native region matrix changed selected cell order')
            matrix.obs = obs.copy()
            matrix, route = prepare_matrix(matrix, axis or vocabulary['path'], assembly=assembly,
                                           reference_assembly=reference_assembly)
            if route == 'summed_peak_signal':
                raise ValueError('Native count matrix differs from the model vocabulary')
            return matrix,'fragment_overlap_counts',source,source_sha
    if not measured:
        if measurement or declared_measurement:
            raise ValueError('Model preprocessing requires measured accessibility compatible with count-based normalization')
        with h5py.File(path, 'r') as handle:
            if not count_like_matrix(handle):
                raise ValueError('Model preprocessing requires count-like accessibility, a supported measurement declaration, or source fragments')
    data = ad.read_h5ad(path)
    coordinate_source = 'var_columns' if {'chrom', 'start', 'end'} <= set(data.var) else 'feature_names'
    matrix, route = prepare_matrix(data, axis or vocabulary['path'], assembly=assembly,
                                   reference_assembly=reference_assembly, coordinate_source=coordinate_source)
    return matrix,route,path,checksum
