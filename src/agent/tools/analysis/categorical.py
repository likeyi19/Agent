"""Read-only categorical observations and descriptive counts, never inference.

Only selected observations and qualified 2D coordinates are decoded; X and graphs
are never read. The application binds accepted identities and source lineage.
"""
from collections import Counter
import json
import math
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

READ_VERSION = 'categorical-observations.v1'


def classifier_label_fields(method):
    return {f'{method}_{role}_cell_type': role for role in ('predicted', 'filtered')}


QDM_METHODS = ('L2', 'cosine')


def qdm_columns(k):
    return {method: f'predicted_label_{method}_k{k}' for method in QDM_METHODS}


def _qdm_roles(handle):
    from anndata.io import read_elem
    from .peak_h5ad import inspect, metadata_item
    status, k = 'uns/epiagent_qdm/transfer_status', 'uns/epiagent_qdm/k'
    if metadata_item(handle, status) is None or metadata_item(handle, k) is None:
        return {}
    inspect(handle, require_matrix=False, metadata_paths=(status, k))
    if read_elem(handle[status]) != 'performed':
        return {}
    return {field: method for method, field in qdm_columns(read_elem(handle[k])).items()}


def annotation_fields(path, names):
    """Read producer-owned roles, including historical H5AD provenance."""
    from contextlib import nullcontext
    from .hierarchical_annotation import UNS
    with (nullcontext(path) if isinstance(path, h5py.File) else h5py.File(path, 'r')) as handle:
        from .peak_h5ad import metadata_item
        roles = _qdm_roles(handle)
        if metadata_item(handle, 'uns/' + UNS) is not None:
            roles.update({name: 'annotation_level' for name in names if name.startswith('cell_type_level_')})
            roles.update(cell_type_final='annotation', cell_type_observed='observed_annotation')
        if metadata_item(handle, 'uns/agent_milestone6_label_transfer') is not None:
            roles['predicted_label'] = 'label_transfer'
        if metadata_item(handle, 'uns/joint_model') is not None:
            roles['epizoo_prediction'] = 'label_transfer'
        for method in ('epiagent', 'epizoo'):
            prefix = 'uns/' + method + '_classifier'
            if metadata_item(handle, prefix) is not None:
                published = metadata_item(handle, prefix + '/label_fields')
                legacy = classifier_label_fields(method)
                if published is None:
                    roles.update(legacy)
                elif isinstance(published, h5py.Group):
                    roles.update({name: legacy.get(name, 'classifier') for name in names if name in published
                                  and metadata_item(handle, prefix + '/label_fields/' + name) is not None})
    return {name: roles[name] for name in names if name in roles}


def cell_label_fields(path, names):
    """Identify conventional or producer-declared cell annotation columns."""
    roles = annotation_fields(path, names)
    return [name for name in names if not name.startswith('_agent_') and
            (name in roles or re.search(
                r'cell.?type|subtype|subclass|annotat|label|cell.?identit|cell.?class|细胞类型|細胞類型',
                name, re.I))]


def matching_positions(selected, available, *, source='Reference', axis='cell'):
    """Join the complete selected population by distinct, nonempty cell IDs."""
    selected, available = pd.Index(selected), pd.Index(available)
    if any(not index.is_unique or index.hasnans or not all(index) for index in (selected, available)):
        raise ValueError(f'Evaluation requires distinct nonempty {axis} identities.')
    positions = available.get_indexer(selected)
    missing = int(np.count_nonzero(positions < 0))
    if missing:
        raise ValueError(f'{source} lacks {missing} of {len(selected)} selected {axis} identities.')
    return positions


def label_table(path, cell_id_column, *, columns=None):
    separator = {'.csv': ',', '.tsv': '\t'}.get(Path(path).suffix.lower())
    selected = None if columns is None else list(dict.fromkeys((cell_id_column, *columns)))
    labels = pd.read_csv(path, sep=separator, engine='python', dtype=str, keep_default_na=False, usecols=selected)
    return labels.set_index(cell_id_column, verify_integrity=True)


def is_label_table(path):
    return (isinstance(path, (str, Path)) and Path(path).suffix.lower() in ('.tsv', '.csv', '.attachment')
            and not h5py.is_hdf5(path))


def table_fields(path):
    separator = {'.csv': ',', '.tsv': '\t'}.get(Path(path).suffix.lower())
    return list(pd.read_csv(path, sep=separator, engine='python', nrows=0))


def ordered_ids(index, *, source):
    # Names are labels on a positional axis, not necessarily unique join keys.
    return tuple(str(value) for value in index)


def require_same_cells(left, right, *, left_source=None, right_source=None):
    if left_source is None or left_source != right_source:
        if not left or not right or any(not value for value in (*left, *right)):
            raise ValueError('Cross-artifact association requires nonempty cell identifiers.')
        if len(set(left)) != len(left) or len(set(right)) != len(right):
            raise ValueError('Cross-artifact association requires unique cell identifiers; repeated identifiers require the same pinned artifact for positional association.')
    if len(left) != len(right):
        raise ValueError('Scientific artifacts must contain identical cell counts.')
    if left != right:
        raise ValueError('Scientific entities must have identical cell identities and exact order.')


def coordinates(path, sha, field='X_umap'):
    """Read pinned two-dimensional coordinates and their exact ordered obs axis."""
    from anndata.io import read_elem
    from agent.tools._file_identity import checked_file
    with h5py.File(checked_file(path, sha), 'r') as handle:
        from .peak_h5ad import inspect
        inspect(handle, require_matrix=False, observation_fields=())
        obs = handle['obs']
        inspect(handle, require_matrix=False, observation_fields=(obs.attrs['_index'],))
        ids = ordered_ids(_series(obs[obs.attrs['_index']]), source='Coordinates')
        if (not isinstance(handle.get('obsm', getlink=True), h5py.HardLink)
                or not isinstance(handle['obsm'], h5py.Group)
                or not isinstance(field, str) or '/' in field or field not in handle['obsm']):
            raise ValueError('Select an exact coordinate slot.')
        # Validate the selected storage before decoding, not unrelated X.
        item = handle['obsm'][field]
        if not isinstance(handle['obsm'].get(field, getlink=True), h5py.HardLink):
            raise ValueError('Indirect coordinate storage is unsupported.')
        if not isinstance(item, h5py.Dataset) or item.shape != (len(ids), 2):
            raise ValueError('Selected coordinates must be a two-dimensional cell layout.')
        if item.is_virtual or item.external or item.dtype.kind not in 'fi':
            raise ValueError('Unsupported coordinate storage.')
        import math
        if item.chunks and math.prod(item.chunks) * item.dtype.itemsize > 16 * 1024**2:
            raise ValueError('Coordinate storage chunk exceeds the read bound.')
        creation = item.id.get_create_plist()
        if any(creation.get_filter(i)[0] not in (1, 2, 3, 32001, 32015) for i in range(creation.get_nfilters())):
            raise ValueError('Unsupported coordinate filter.')
        values = np.asarray(read_elem(item))
        if values.shape != (len(ids), 2) or values.dtype.kind not in 'fi' or not np.isfinite(values).all():
            raise ValueError('Selected coordinates must be a finite two-dimensional cell layout.')
        return ids, values


def label_token(value, *, source, allow_boolean=False):
    """Typed identities keep text, integer and float category labels distinct."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        if not allow_boolean:
            raise ValueError(f'{source} contains unsupported boolean label values.')
        payload, kind = value, 'boolean'
    elif isinstance(value, str):
        if not value.strip():
            raise ValueError(f'{source} contains blank-string label values.')
        payload, kind = value, 'string'
    elif isinstance(value, int):
        payload, kind = str(value), 'integer'
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f'{source} contains non-finite label values.')
        payload, kind = value.hex(), 'float'
    else:
        raise ValueError(f'{source} contains unsupported or unhashable label value type {type(value).__name__}.')
    return json.dumps(dict(type=kind, value=payload), ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def _labels(series):
    # Uncategorised numerical columns are measurements, not inferred categories.
    categorical = isinstance(series.dtype, pd.CategoricalDtype)
    if not categorical and not (pd.api.types.is_string_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype) or series.dtype == object):
        raise ValueError('Select a categorical or text observation field.')
    missing = series.isna().tolist()
    values = series.tolist()
    tokens = [None if absent else label_token(value, source='Observation', allow_boolean=True)
              for value, absent in zip(values, missing)]
    categories = list(series.cat.categories) if categorical else list(dict.fromkeys(
        value for value, absent in zip(values, missing) if not absent))
    labels = {label_token(value, source='Category', allow_boolean=True): value.item() if isinstance(value, np.generic) else value
              for value in categories}
    return tokens, labels, categorical and bool(series.cat.ordered)


def _page(rows, offset, total):
    return dict(records=rows, total_records=total, offset=offset, returned_records=len(rows),
                omitted_records=total-len(rows), complete=offset == 0 and len(rows) == total,
                order='declared category order, otherwise first observed order; not a ranking')


def grouping_summary(series, field, *, dbscan=False):
    """Observed groups of one executed native assignment, including missing labels."""
    counts = series.value_counts(sort=False)
    rows = [dict(label=label.item() if isinstance(label, np.generic) else label, count=int(count))
            for label, count in counts.items() if count]
    labeled = sum(row['count'] for row in rows)
    summary = dict(field=field, n_observations=len(series), n_missing=len(series) - labeled)
    if dbscan:
        groups = [row for row in rows if str(row['label']) != '-1']
        summary['n_unassigned'] = labeled - sum(row['count'] for row in groups)
        rows = groups
    return dict(summary, n_groups=len(rows), groups=rows)


def counts(series, *, offset=0, limit=8):
    tokens, labels, ordered = _labels(series)
    observed = Counter(tokens)
    n = len(tokens); labeled = n - observed[None]
    from itertools import islice
    rows = [dict(category=label, count=observed[token],
                 proportion_all=observed[token]/n if n else None,
                 proportion_labeled=observed[token]/labeled if labeled else None)
            for token, label in islice(labels.items(), offset, offset+limit)]
    return dict(read_version=READ_VERSION, statistic='categorical_counts', n_entities=n,
                n_labeled=labeled, n_missing=observed[None], n_categories=len(labels),
                ordered_categories=ordered, denominator_all=n, denominator_labeled=labeled,
                **_page(rows, offset, len(labels)))


def association(left_ids, left, right_ids, right, *, offset=0, limit=8, left_source=None, right_source=None):
    require_same_cells(left_ids, right_ids, left_source=left_source, right_source=right_source)
    if len(left) != len(left_ids) or len(right) != len(right_ids):
        raise ValueError('Categorical vectors must match the exact cell axis.')
    a, al, _ = _labels(left); b, bl, _ = _labels(right)
    pairs = Counter((x, y) for x, y in zip(a, b) if x is not None and y is not None)
    am, bm = Counter(), Counter()
    for (x, y), count in pairs.items():
        am[x] += count; bm[y] += count
    n = len(a); paired = sum(pairs.values())
    # Sparse contingency records avoid a potentially enormous category product.
    ai, bi = {k:i for i,k in enumerate(al)}, {k:i for i,k in enumerate(bl)}
    selected = sorted(pairs.items(), key=lambda p:(ai[p[0][0]],bi[p[0][1]]))[offset:offset+limit]
    rows = [dict(left=al[x], right=bl[y], count=count, row_total=am[x], column_total=bm[y],
                 proportion_paired=count/paired, proportion_row=count/am[x], proportion_column=count/bm[y])
            for (x,y),count in selected]
    return dict(read_version=READ_VERSION, statistic='categorical_contingency', n_entities=n,
                n_paired=paired, n_agree=sum(count for (x, y), count in pairs.items() if x == y),
                proportion_agree=sum(count for (x, y), count in pairs.items() if x == y) / paired if paired else None, n_left_missing=a.count(None), n_right_missing=b.count(None),
                n_both_missing=sum(x is None and y is None for x,y in zip(a,b)),
                denominator=paired, zero_pairs='Unlisted pairs have zero count only when complete=true.',
                left_categories=counts(left, offset=offset, limit=limit),
                right_categories=counts(right, offset=offset, limit=limit),
                interpretation='Descriptive association only; source labels are not independent biological validation.',
                **_page(rows, offset, len(pairs)))


def _eligible_field(item, axis, include_numeric):
    encoding = item.attrs.get('encoding-type')
    if isinstance(item, h5py.Dataset):
        if axis == 'uns':
            return item.ndim == 0
        return item.ndim <= (2 if axis == 'obsm' else 1) and (
            axis != 'obs' or include_numeric or 'categories' in item.attrs
            or h5py.check_string_dtype(item.dtype) is not None)
    return axis in ('obs', 'var') and (
        encoding in ('categorical', 'nullable-string-array')
        or include_numeric and encoding in ('nullable-integer', 'nullable-boolean', 'nullable-float'))


def has_field(path, name, *, axis='obs'):
    """Check the actual declared axis, including an explicitly named field."""
    if axis not in ('obs', 'var', 'uns', 'obsm'):
        return False
    if is_label_table(path):
        return axis == 'obs' and name in table_fields(path)
    with h5py.File(path, 'r') as handle:
        from .peak_h5ad import metadata_item
        section = metadata_item(handle, axis)
        if section is None:
            return False
        names = section.attrs.get('column-order', ()) if axis not in ('uns','obsm') else section.keys()
        if name not in names:
            return False
        field = metadata_item(handle, axis + '/' + name)
        if field is None:
            return False
        return _eligible_field(field, axis, include_numeric=axis == 'obs')


def fields(path, *, axis='obs', include_numeric=False):
    """Inspect shallow field identities, without decoding matrix or field values."""
    if axis not in ('obs', 'var', 'uns', 'obsm'):
        raise ValueError('Unknown source field axis.')
    from contextlib import nullcontext
    if not isinstance(path, h5py.File) and is_label_table(path):
        return table_fields(path) if axis == 'obs' else []
    with (nullcontext(path) if isinstance(path, h5py.File) else h5py.File(path, 'r')) as handle:
        from .peak_h5ad import inspect
        if not isinstance(path, h5py.File):
            inspect(handle, require_matrix=False, observation_fields=())
        if axis not in handle:
            return []
        if not isinstance(handle.get(axis, getlink=True), h5py.HardLink):
            raise ValueError('Indirect metadata fields are unsupported.')
        obs = handle[axis]
        names = obs.attrs['column-order'] if axis not in ('uns','obsm') else tuple(obs)
        if any(not isinstance(obs.get(key, getlink=True), h5py.HardLink) for key in names):
            raise ValueError('Indirect observation fields are unsupported.')
        return [str(key) for key in names if _eligible_field(obs[key], axis, include_numeric)]


def _series(item):
    # AnnData owns the older dataframe 0.1 categorical encoding too. Use its
    # selected-column reader, not a second implementation or full obs decoding.
    if 'categories' in item.attrs or item.parent.attrs.get('encoding-version') == '0.1.0':
        from anndata._io.specs.methods import read_series
        return read_series(item)
    from anndata.io import read_elem
    return read_elem(item)


def selected_observations(handle, fields, *, axis='obs', include_index=True, max_logical_bytes=128 * 1024**2):
    """AnnData selected-column decoding after bounded storage validation.

    Legacy category levels are a separate referenced dataset. Validate that
    dependency before AnnData follows it; never read X or unrelated obs fields.
    """
    from .peak_h5ad import inspect
    inspect(handle, require_matrix=False, observation_fields=())
    if axis not in ('obs', 'var'):
        raise ValueError('Select the obs or var metadata axis.')
    from .peak_h5ad import metadata_item
    obs = metadata_item(handle, axis); index = obs.attrs['_index']
    requested = set(fields)
    fields = tuple(dict.fromkeys((index, *fields) if include_index else fields))
    allowed = {index, *obs.attrs['column-order']}
    if any(field not in allowed or '/' in field for field in fields):
        raise ValueError('Selected observation column is absent or not an exact column name')
    dependencies = [f'{axis}/{field}' for field in fields]
    for field in fields:
        if not isinstance(obs.get(field, getlink=True), h5py.HardLink):
            raise ValueError('Indirect observation storage is unsupported')
        item = obs[field]
        if 'categories' in item.attrs:
            try:
                target = obs[item.attrs['categories']]
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError('Invalid legacy categorical reference') from exc
            # Inspect every path component, including a referenced dataset's parents.
            parent = handle
            for part in target.name.strip('/').split('/'):
                if not isinstance(parent.get(part, getlink=True), h5py.HardLink):
                    raise ValueError('Indirect categorical levels are unsupported')
                parent = parent[part]
            if not isinstance(target, h5py.Dataset) or target.ndim != 1:
                raise ValueError('Categorical levels require a vector dataset')
            dependencies.append(target.name)
    inspect(handle, require_matrix=False, metadata_paths=tuple(dict.fromkeys(dependencies)), max_logical_bytes=max_logical_bytes)
    values = {field: _series(obs[field]) for field in fields}
    identities = values.pop(index) if index in values else None
    length = len(obs[index])
    if (identities is not None and getattr(identities, 'ndim', None) != 1 or any(
            getattr(value, 'ndim', None) != 1 or len(value) != length for value in values.values())):
        raise ValueError('Selected H5AD observations require one value per cell; scalar broadcasting is forbidden')
    # Explicit index-column selection has the same original values, not a new axis.
    if index in requested:
        values[index] = identities
    return pd.DataFrame(values, index=identities if identities is not None else pd.RangeIndex(length))


def is_continuous(series):
    from pandas.api.types import is_bool_dtype, is_float_dtype, is_integer_dtype

    return not is_bool_dtype(series.dtype) and (is_float_dtype(series.dtype) or is_integer_dtype(series.dtype))


def observations(path, sha, field, *, include_numeric=False):
    from agent.tools._file_identity import checked_file
    path = checked_file(path, sha)
    with h5py.File(path, 'r') as handle:
        frame = selected_observations(handle, (field,))
        ids = ordered_ids(frame.index, source='Accepted observation axis')
        values = frame[field].reset_index(drop=True)
    if len(values) != len(ids):
        raise ValueError('Observation field and entity axis differ.')
    if not include_numeric or not is_continuous(values):
        _labels(values)
    return ids, values


def axis(path, sha):
    from agent.tools._file_identity import checked_file
    with h5py.File(checked_file(path, sha), 'r') as handle:
        from .peak_h5ad import inspect
        inspect(handle, require_matrix=False, observation_fields=())
        obs = handle['obs']
        inspect(handle, require_matrix=False, observation_fields=(obs.attrs['_index'],))
        return ordered_ids(_series(obs[obs.attrs['_index']]), source='Accepted observation axis')
