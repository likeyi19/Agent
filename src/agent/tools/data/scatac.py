"""Lightweight, read-only inspection of scATAC-seq AnnData files."""

from __future__ import annotations

from pathlib import Path
from typing import NotRequired, TypedDict

import anndata as ad
import scipy.sparse as sp


_NAME_SAMPLE_SIZE = 5


def read_feature_names(path: str | Path) -> list[str]:
    """Read the bounded, ordered feature index, without consuming X or annotations.

    This is a vocabulary observation, not scientific matrix qualification. Legacy
    AnnData dataframe 0.1.0 indexes and current 0.2.0 indexes have the same meaning.
    Only consumed HDF5 objects are checked; unrelated annotations impose no gate.
    """
    import h5py

    if Path(path).stat().st_size > 1024 ** 3:
        raise ValueError('H5AD exceeds the supported vocabulary admission size.')
    with h5py.File(path, 'r') as handle:
        if not isinstance(handle.get('var', getlink=True), h5py.HardLink):
            raise ValueError('The feature axis must be stored in the supplied H5AD.')
        var = handle['var']
        if (not isinstance(var, h5py.Group) or var.attrs.get('encoding-type') != 'dataframe'
                or var.attrs.get('encoding-version') not in ('0.1.0', '0.2.0')):
            raise ValueError('Unsupported H5AD feature axis encoding.')
        key = var.attrs.get('_index')
        if (not isinstance(key, str) or not key or '/' in key or key in ('.', '..')
                or not isinstance(var.get(key, getlink=True), h5py.HardLink)):
            raise ValueError('The feature index must be a local dataset.')
        index = var[key]
        if (not isinstance(index, h5py.Dataset) or index.ndim != 1
                or not 1 <= len(index) <= 2_000_000
                or h5py.check_string_dtype(index.dtype) is None
                or index.is_virtual or bool(index.external)):
            raise ValueError('Unsupported H5AD feature index storage or size.')
        creation = index.id.get_create_plist()
        if any(creation.get_filter(i)[0] not in (1, 2, 3)
               for i in range(creation.get_nfilters())):
            raise ValueError('Unsupported H5AD feature index compression.')
        names, total = [], 0
        # Fixed-width reads bound variable-length HDF5 strings before allocation.
        reader = index.astype('S257')
        for left in range(0, len(index), 1024):
            for offset, value in enumerate(reader[left:left + 1024]):
                raw = bytes(value)
                if len(raw) > 256:
                    raw = bytes(index.astype('S65537')[left + offset])
                total += len(raw)
                if not raw or len(raw) > 65_536 or total > 2 * 1024 ** 3:
                    raise ValueError('Feature names exceed the supported decoding bound.')
                names.append(raw.decode('utf-8', errors='strict'))
    if len(set(names)) != len(names):
        raise ValueError('The feature vocabulary must be unique.')
    return names


class ScATACInspection(TypedDict):
    """JSON-serializable summary returned by :func:`inspect_scATAC`."""

    input_path: str
    n_cells: int
    n_features: int
    x_storage_type: str
    x_is_sparse: bool
    x_dtype: str
    nnz: int | None
    density: float | None
    obs_columns: list[str]
    var_columns: list[str]
    obs_names_sample: list[str]
    var_names_sample: list[str]
    structures: NotRequired[dict]
    obs_metadata: NotRequired[dict]
    var_metadata: NotRequired[dict]
    source_sha256: NotRequired[str]
    obs_relationships: NotRequired[list]


def _resolve_h5ad_path(path: str | Path) -> Path:
    if not isinstance(path, (str, Path)):
        raise TypeError("`path` must be a string or pathlib.Path.")

    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"scATAC AnnData file not found: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"scATAC AnnData path is not a file: {resolved}")
    return resolved


def _is_sparse_matrix(matrix: object) -> bool:
    return sp.issparse(matrix) or isinstance(
        matrix, (ad.abc.CSRDataset, ad.abc.CSCDataset)
    )


def _sparse_nnz(matrix: object) -> int:
    if sp.issparse(matrix):
        return int(matrix.nnz)

    if isinstance(matrix, (ad.abc.CSRDataset, ad.abc.CSCDataset)):
        group = matrix.group
        if "data" not in group:
            raise ValueError(
                "Sparse AnnData X encoding is missing its required `data` array."
            )
        return int(group["data"].shape[0])

    raise TypeError("Cannot calculate nnz for a non-sparse matrix.")


def _storage_type(value: object) -> str:
    value_type = type(value)
    return f"{value_type.__module__}.{value_type.__qualname__}"


def _shape(node):
    import h5py

    encoding = node.attrs.get('encoding-type')
    if isinstance(node, h5py.Dataset):
        return list(node.shape)
    if encoding in ('csr_matrix', 'csc_matrix'):
        return [int(size) for size in node.attrs['shape']]
    if encoding == 'dataframe':
        return [len(node[node.attrs['_index']]), len(node.attrs['column-order'])]
    return None


def _structure(handle, name):
    from agent.tools.analysis.peak_h5ad import metadata_item

    node = metadata_item(handle, name)
    if node is None or node.attrs.get('encoding-type') == 'null':
        return None
    result = dict(encoding=str(node.attrs.get('encoding-type', 'unknown')), shape=_shape(node))
    if hasattr(node, 'keys'):
        keys = list(node.keys())
        result.update(n_members=len(keys), members={
            key: _shape(metadata_item(handle, f'{name}/{key}')) for key in keys[:32]})
    return result


def _metadata(handle, axis):
    from agent.tools.analysis.categorical import selected_observations
    from agent.tools.analysis.metadata_statistics import PREVIEW_FIELDS, field_summary
    from agent.tools.analysis.peak_h5ad import metadata_item

    node = metadata_item(handle, axis)
    names = [str(name) for name in node.attrs['column-order']]
    index = metadata_item(handle, f"{axis}/{node.attrs['_index']}")
    # AnnData indices are ordered vectors. Read only the examples used here.
    sample = [str(value) for value in index.asstr()[:_NAME_SAMPLE_SIZE]]
    summaries, comparable = {}, {}
    for name in names[:PREVIEW_FIELDS]:
        try:
            column = selected_observations(handle, (name,), axis=axis, include_index=False)[name]
            summary = summaries[name] = field_summary(column)
            if (axis == 'obs' and len(index) <= 50_000 and len(comparable) < 8
                    and summary.get('categories')):
                comparable[name] = column
        except (ValueError, TypeError, KeyError, OSError, NotImplementedError):
            item = metadata_item(handle, f'{axis}/{name}')
            summaries[name] = dict(dtype=str(getattr(item, 'dtype', item.attrs.get('encoding-type', 'unknown'))),
                                   summary_status='unavailable')
    return len(index), names, sample, dict(fields=summaries, n_fields=len(names),
                                            n_summarized=len(summaries), complete=len(names) == len(summaries)), comparable


def inspect_scATAC(path: str | Path) -> ScATACInspection:
    """Read AnnData structure and bounded metadata without accessing matrix values."""
    import h5py
    from agent.tools.analysis.peak_h5ad import metadata_item
    from agent.tools._file_identity import file_closure, snapshots, unchanged

    resolved = _resolve_h5ad_path(path)
    before = snapshots([resolved])
    identity, = file_closure([resolved])
    try:
        handle = h5py.File(resolved, 'r')
    except OSError as exc:
        raise ValueError(f'Unable to read scATAC AnnData file {resolved}: {exc}') from exc
    with handle:
        from agent.tools.analysis.metadata_statistics import relationships
        n_cells, obs, cell_examples, obs_metadata, comparable = _metadata(handle, 'obs')
        n_features, var, feature_examples, var_metadata, _ = _metadata(handle, 'var')
        node = metadata_item(handle, 'X')
        matrix = None
        if node is not None and node.attrs.get('encoding-type') != 'null':
            matrix = node if isinstance(node, h5py.Dataset) else ad.io.sparse_dataset(node)
        sparse = _is_sparse_matrix(matrix)
        nnz = _sparse_nnz(matrix) if sparse else None
        size = n_cells * n_features
        structures = {name: _structure(handle, name) for name in
                      ('obsm', 'varm', 'obsp', 'varp', 'layers', 'uns', 'raw')}
        if structures['raw'] is not None and (raw_x := metadata_item(handle, 'raw/X')) is not None:
            structures['raw']['shape'] = _shape(raw_x)
        unchanged(before)
        return dict(input_path=str(resolved), source_sha256=identity['sha256'], n_cells=n_cells, n_features=n_features,
                    x_storage_type=_storage_type(matrix) if matrix is not None else 'absent',
                    x_is_sparse=sparse, x_dtype=str(matrix.dtype) if matrix is not None else 'absent',
                    nnz=nnz, density=float(nnz / size) if nnz is not None and size else None,
                    obs_columns=obs, var_columns=var, obs_names_sample=cell_examples,
                    var_names_sample=feature_examples, structures=structures,
                    obs_metadata=obs_metadata, var_metadata=var_metadata, obs_relationships=relationships(comparable))


__all__ = ["ScATACInspection", "inspect_scATAC"]


def scientific_contract(arguments):
    from agent.orchestration.scientific_inputs import ScientificContract
    return ScientificContract(inputs={'dataset': {'format': 'h5ad'}}, effects={'dataset_focus': 'preserve'})
