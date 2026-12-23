"""Align a measured scATAC matrix to a model's ordered cCRE BED."""
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from agent.tools.analysis.sequence_reference import assembly_labels_match, coordinates


MEASUREMENTS = ('peak_counts', 'fragment_counts', 'binary_accessibility', 'insertion_counts',
                'paired_insertion_counts', 'summed_peak_signal')


@lru_cache(maxsize=128)
def prepared_count_like(path, snapshot):
    """Reuse a bounded X check across questions only for the same file snapshot."""
    import h5py
    from agent.tools._file_identity import unchanged
    from agent.tools.analysis.peak_h5ad import inspect, metadata_item

    with h5py.File(path, 'r') as handle:
        inspect(handle, require_matrix=False, metadata_paths=('X',), storage_only=True, max_logical_bytes=None)
        values = metadata_item(handle, 'X')
        if isinstance(values, h5py.Group) and values.attrs.get('encoding-type') in ('csr_matrix', 'csc_matrix', b'csr_matrix', b'csc_matrix'):
            values = metadata_item(handle, 'X/data')
        compatible = count_like_matrix(values) if isinstance(values, h5py.Dataset) else None
    unchanged({str(path): snapshot})
    return compatible


def count_like_matrix(values):
    """Check bounded blocks from planning storage or the matrix consumed by the worker."""
    from agent.tools._cancellation import cancellation_checkpoint

    if values is None or values.ndim not in (1, 2):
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
    if not assembly or not assembly_labels_match((assembly, reference_assembly)):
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


def measured_input(path, checksum, vocabulary, *, context, assembly, reference_assembly, declared_measurement=None, original=None, count_slot='X'):
    """Use exact accepted population ancestry when fragment measurements are available."""
    import h5py
    import hdf5plugin  # Register native fragment compression filters.
    from anndata.io import read_elem
    from agent.tools.analysis.native_gene_activity import population_ancestry
    from agent.tools.analysis.native_matrix import SNAPATAC2
    from agent.tools.analysis.peak_h5ad import matrix_measurement, scientific_properties

    if not assembly_labels_match((assembly, reference_assembly)):
        raise ValueError('Source and model vocabulary assemblies differ')
    path = str(path)

    def read_counts():
        if original is not None and not original.isbacked:
            return original
        if 'X' not in handle:
            raise ValueError('Model preprocessing requires count-like accessibility or source fragments')
        matrix = read_elem(handle['X'])
        from agent.tools.analysis.model_inputs import preprocessing_identity
        identities = preprocessing_identity(original.uns if original is not None else {
            key: read_elem(handle['uns'][key]) for key in ('frequency_sha256', 'vocabulary_sha256', 'resources')
            if 'uns/' + key in handle})
        return ad.AnnData(matrix, obs=obs, var=var, uns=identities)

    with h5py.File(path, 'r') as handle:
        obs = original.obs if original is not None else read_elem(handle['obs'])
        # Fragment-only SnapATAC2 inputs have no feature axis before counting.
        var = original.var if original is not None else read_elem(handle['var']) if 'var' in handle else None
        axis = None
        if 'uns/assembly' in handle and not assembly_labels_match((read_elem(handle['uns/assembly']), assembly)):
            raise ValueError('Declared assembly differs from the source')
        # Private count layers already carry their own checked measurement.
        measurement = matrix_measurement(handle, 'X') if count_slot == 'X' else declared_measurement
        if measurement in ('counts', 'raw_counts') and declared_measurement == 'peak_counts':
            measurement = declared_measurement
        if measurement == 'unspecified_retained_measurement':
            measurement = None
        measured = (measurement or declared_measurement) in MEASUREMENTS and not (
            measurement and declared_measurement and measurement != declared_measurement)
        available = original is not None and not original.isbacked or ('X' in handle and handle['X'].attrs.get('encoding-type') not in ('null', b'null'))
        if measured and var is not None and available:
            axis = _vocabulary(vocabulary['path'])
            _, names = axis
            if var.index.equals(names):
                return read_counts(), 'ordered_cCRE_matrix', path, checksum
            if len(var) == len(names) and var.index.is_unique:
                order = var.index.get_indexer(names)
                if (order >= 0).all():
                    return read_counts()[:, order], 'reordered_cCRE_matrix', path, checksum

        # Never substitute fragment ancestry for an explicitly selected count layer.
        lineage = {}
        if count_slot == 'X':
            lineage = (population_ancestry(path, checksum, context, n_cells=len(obs)) if context is not None
                       else {(path, checksum): range(len(obs))})
        for (source, source_sha), positions in lineage.items():
            if scientific_properties(handle if source == path else source, ('fragment_storage',)).get('fragment_storage'):
                break
        else:
            if not measured and (measurement or declared_measurement):
                raise ValueError('Model preprocessing requires measured accessibility compatible with count-based normalization')
            data = read_counts()
            if not measured and not count_like_matrix(data.X.data if sparse.issparse(data.X) else data.X):
                raise ValueError('Model preprocessing requires count-like accessibility, a supported measurement declaration, or source fragments')
            coordinate_source = 'var_columns' if {'chrom', 'start', 'end'} <= set(data.var) else 'feature_names'
            matrix, route = prepare_matrix(data, axis or vocabulary['path'], assembly=assembly,
                                           reference_assembly=reference_assembly, coordinate_source=coordinate_source)
            return matrix,route,path,checksum

    # The isolated SnapATAC2 interpreter exchanges sparse arrays with the
    # model worker. Use shared memory for this private, short-lived transfer.
    ipc_dir = '/dev/shm' if Path('/dev/shm').is_dir() else None
    with tempfile.TemporaryDirectory(prefix='model-fragments-', dir=ipc_dir) as tmp:
        stage = Path(tmp) / 'native'
        stage.mkdir()
        args = dict(input_path=source, function_name='pp.make_peak_matrix',
                    peaks_path=vocabulary['path'], counting_strategy='fragment')
        SNAPATAC2.native(args, stage, None, fragment_rows=positions)
        with np.load(stage/'region-counts.npz', allow_pickle=False) as result:
            counts = sparse.csr_matrix((result['data'], result['indices'], result['indptr']),
                                       shape=tuple(result['shape']))
            matrix = ad.AnnData(counts, obs=pd.DataFrame(index=result['cells']),
                                var=pd.DataFrame(index=result['regions']))
        if not matrix.obs_names.equals(obs.index):
            raise ValueError('Native region matrix changed selected cell order')
        matrix.obs = obs
        matrix, route = prepare_matrix(matrix, axis or vocabulary['path'], assembly=assembly,
                                       reference_assembly=reference_assembly)
        if route == 'summed_peak_signal':
            raise ValueError('Native count matrix differs from the model vocabulary')
        return matrix,'fragment_overlap_counts',source,source_sha
