"""Bounded source declarations for the existing direct peak annotation owner.

Observations are source-bound admission evidence, not proof of counting history
or biological validity. Native consumers retain scientific qualification.
"""
import anndata as ad
from pathlib import Path
import pandas as pd
import numpy as np
from agent.tools import _file_identity as science
from . import peak_h5ad


def observe(path, sha256):
    from agent.tools._native_process import call
    return call('annotation_observe', dict(path=str(path), sha256=sha256), lambda: _observe(path, sha256))


def _observe(path, sha256):
    path = science.checked_file(path, sha256)
    peak_h5ad.inspect(path, max_logical_bytes=None)
    a = ad.read_h5ad(path, backed='r')
    try:
        declarations = {}
        for name in ('species', 'assembly', 'measurement', 'context', 'tissue_context', 'count_slot'):
            if name in a.uns:
                value = a.uns[name]
                if name == 'species' and isinstance(value, (int, np.integer)) and not isinstance(value, bool):
                    value = int(value)
                    if value <= 0:
                        raise ValueError('Invalid NCBI taxonomy identifier.')
                else:
                    science.identifier(value)
                declarations[name] = value
        if 'measurement' not in declarations and 'matrix_semantics' in a.uns:
            science.identifier(a.uns['matrix_semantics'])
            declarations['measurement'] = a.uns['matrix_semantics']
        columns = [str(name) for name in a.obs.columns
                   if not a.obs[name].isna().any() and 1 < a.obs[name].nunique() < len(a.obs)
                   and (isinstance(a.obs[name].dtype, pd.CategoricalDtype)
                        or a.obs[name].dtype.kind in 'Obiu')]
        coordinates = a.obsm.get('X_umap')
        compatible_umap = (coordinates is not None and coordinates.ndim == 2
            and coordinates.shape == (a.n_obs, 2)
            and coordinates.dtype.kind in 'fi' and np.isfinite(coordinates).all())
        from .embedding_analysis import _cell_order_digest
        return dict(interface_version=6, source_sha256=sha256, declarations=declarations,
                    grouping_columns=columns, compatible_umap=bool(compatible_umap),
                    cell_order_sha256=_cell_order_digest(a.obs_names.tolist()))
    finally:
        a.file.close()
