"""Bounded source declarations for the existing direct peak annotation owner.

Observations are source-bound admission evidence, not proof of counting history
or biological validity. Native consumers retain scientific qualification.
"""
import anndata as ad
import pandas as pd
import numpy as np
from agent.tools import _file_identity as science
from . import peak_h5ad


def observe(path, sha256):
    from agent.tools._native_process import call
    return call('annotation_observe', dict(path=str(path), sha256=sha256), lambda: _observe(path, sha256))


def _observe(path, sha256):
    path = science.checked_file(path, sha256)
    import h5py
    with h5py.File(path, 'r') as handle:
        peak_h5ad.inspect(handle, max_logical_bytes=None)
        obs = ad.io.read_elem(handle['obs'])
        uns = {}
        for key in ('species', 'assembly', 'measurement', 'context', 'tissue_context', 'count_slot', 'matrix_semantics'):
            item = peak_h5ad.metadata_item(handle, 'uns/' + key)
            if item is not None:
                uns[key] = ad.io.read_elem(item)
        declarations = {}
        for name in ('species', 'assembly', 'measurement', 'context', 'tissue_context', 'count_slot'):
            if name in uns:
                value = uns[name]
                if name == 'species' and isinstance(value, (int, np.integer)) and not isinstance(value, bool):
                    value = int(value)
                    if value <= 0:
                        raise ValueError('Invalid NCBI taxonomy identifier.')
                else:
                    science.identifier(value)
                declarations[name] = value
        if 'measurement' not in declarations and 'matrix_semantics' in uns:
            science.identifier(uns['matrix_semantics'])
            declarations['measurement'] = uns['matrix_semantics']
        columns = [str(name) for name in obs.columns
                   if not obs[name].isna().any() and 1 < obs[name].nunique() < len(obs)
                   and (isinstance(obs[name].dtype, pd.CategoricalDtype)
                        or obs[name].dtype.kind in 'Obiu')]
        umap = peak_h5ad.metadata_item(handle, 'obsm/X_umap')
        coordinates = ad.io.read_elem(umap) if umap is not None else None
        compatible_umap = (coordinates is not None and coordinates.ndim == 2
            and coordinates.shape == (len(obs), 2)
            and coordinates.dtype.kind in 'fi' and np.isfinite(coordinates).all())
        from .embedding_analysis import _cell_order_digest
        return dict(interface_version=6, source_sha256=sha256, declarations=declarations,
                    grouping_columns=columns, compatible_umap=bool(compatible_umap),
                    cell_order_sha256=_cell_order_digest(obs.index.tolist()))
