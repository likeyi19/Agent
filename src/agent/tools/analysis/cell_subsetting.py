"""Native AnnData subsetting and its standard scientific publication."""

import math
import operator
from importlib.metadata import version
from pathlib import Path

from agent.schemas.verification_authority import AuthorityError, digest
from agent.tools.data.authority_context import current
from agent.tools._file_identity import pins, snapshots, unchanged
from .native_publication import NativePublication
from .sequence_prediction import write

TOOL = 'subset_cells'
KIND = 'cell_subset'
CONTRACT = 'cell-subset.v1'
POLICY = 'cell-subset-v1'
VERIFIER = dict(id='agent.cell_subset', compatibility_version='1')
DELIVERY_FILES = {
    'subset.h5ad': ('Selected cells with inherited AnnData slots (H5AD)', 'application/octet-stream'),
    'metadata.json': ('Selection criteria, cell counts and source provenance', 'application/json'),
}
RESULT_FIELDS = dict(status=(str,), contract_version=(str,), manifest_path=(str,), manifest_sha256=(str,),
        matrix_path=(str,), matrix_sha256=(str,), function_name=(str,), n_original_cells=(int,),
        n_cells=(int,), n_features=(int,), retained_proportion=(float,), parameters=(dict,),
        source_identity=(dict,), software_versions=(dict,), result_slots=(list,), limitations=(str,))
FACT_FIELDS = ('function_name', 'n_original_cells', 'n_cells', 'retained_proportion',
               'n_features', 'parameters', 'source_identity', 'software_versions', 'limitations')
MISSINGNESS = ('isna', 'notna')
COMPARISONS = dict(gt=operator.gt, ge=operator.ge, lt=operator.lt, le=operator.le,
                   eq=operator.eq, ne=operator.ne)


def numeric(series):
    from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype
    return is_numeric_dtype(series.dtype) and not (is_bool_dtype(series.dtype) or is_complex_dtype(series.dtype))


def finite_number(value):
    return type(value) is int or type(value) is float and math.isfinite(value)


def typed(value):
    """JSON scalar identity, retaining exact string, numeric and boolean types."""
    import numpy as np
    if isinstance(value, np.generic):
        value = value.item()
    return type(value), value


def observed_values(series):
    return [(value, int(count)) for label, count in series.value_counts(sort=False, dropna=True).items()
            if count and (value := typed(label)[1]) is not None
            and (type(value) in (str, bool) or finite_number(value))]


def combine_filters(filters):
    """Unify category lists for the same field and inclusion/exclusion mode."""
    combined, categories = [], {}
    for condition in filters:
        key = condition['field'], condition['mode']
        if condition['mode'] not in ('in', 'out'):
            combined.append(condition)
            continue
        if key not in categories:
            categories[key] = dict(condition, values=[])
            combined.append(categories[key])
        values = categories[key]['values']
        seen = {typed(value) for value in values}
        for value in condition['values']:
            if typed(value) not in seen:
                values.append(value)
                seen.add(typed(value))
    return combined


def positions(obs, filters):
    import numpy as np
    mask = np.ones(len(obs), dtype=bool)
    for condition in filters:
        field, mode = condition['field'], condition['mode']
        series = obs[field]
        if mode in MISSINGNESS:
            if set(condition) != {'field', 'mode'}:
                raise ValueError('Missingness predicates take no category or threshold.')
            selected = series.isna() if mode == 'isna' else series.notna()
            mask &= selected.to_numpy(dtype=bool)
        elif mode in COMPARISONS:
            value = condition['threshold']
            if not numeric(series) or not finite_number(value):
                raise ValueError('A numeric comparison requires a real observation column and a finite threshold.')
            selected = COMPARISONS[mode](series, value)
            mask &= (series.notna() & selected).to_numpy(dtype=bool, na_value=False)
        else:
            if mode not in ('in', 'out'):
                raise ValueError('Unknown cell selection operator.')
            values = {typed(value) for value in condition['values']}
            if not values or not values <= {typed(value) for value, _ in observed_values(series)}:
                raise ValueError('Cell selection values must occur in the exact observation field.')
            matches = np.fromiter((typed(value) in values for value in series), dtype=bool, count=len(series))
            mask &= matches if mode == 'in' else ~matches
    return np.flatnonzero(mask).tolist()


def arguments(values):
    from .native_matrix import arguments as native_arguments
    return native_arguments(values)


publication = NativePublication(tool=TOOL, kind=KIND, contract=CONTRACT,
    profile=digest(dict(contract=CONTRACT, selection='typed obs predicates and native AnnData row indexing')),
    verifier=VERIFIER, files=tuple(DELIVERY_FILES), arguments=arguments,
    outputs={'matrix': 'subset.h5ad'})
load, result = publication.load, publication.result


def execute(values, execution_identity=None):
    from agent.tools._native_process import call
    return call(TOOL, dict(values=values, execution_identity=execution_identity),
                lambda: _execute(values, execution_identity))


def _execute(values, execution_identity):
    import anndata
    import h5py
    from . import peak_h5ad
    from .native_matrix import subset_input

    args = arguments(values)
    root = Path(args['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Cell subset destination must be empty.')
    path = args['input_path']
    before = snapshots([path])
    sources = pins([path])
    source = sources[0]
    if args.get('input_sha256', source['sha256']) != source['sha256']:
        raise AuthorityError('Cell subset source bytes changed.')
    filters = combine_filters(args.get('filters', ()))
    if not filters:
        raise ValueError('Cell subsetting requires at least one resolved observation condition.')
    # AnnData's backed X accessor requires the X node. Compact embeddings may
    # have no X node at all, and can be read directly without a matrix load.
    with h5py.File(path, 'r') as handle:
        peak_h5ad.inspect(handle, require_matrix=False, max_logical_bytes=None, storage_only=True)
        backed = 'X' in handle and handle['X'].attrs.get('encoding-type') != 'null'
    matrix = anndata.read_h5ad(path, backed='r' if backed else None)
    try:
        original = matrix.n_obs
        selected, membership = subset_input(matrix, dict(input_path=path,
            cell_subset=dict(positions=positions(matrix.obs, filters), source_sha256=source['sha256'])), source)
    finally:
        if matrix.isbacked:
            matrix.file.close()
    summary = dict(status='success', contract_version=CONTRACT, function_name='AnnData row indexing',
        n_original_cells=original, n_cells=selected.n_obs, n_features=selected.n_vars,
        retained_proportion=selected.n_obs / original if original else 0.0,
        parameters=dict(filters=filters, inherited_graphs=list(selected.obsp),
                        inherited_representations=list(selected.obsm),
                        missing_values='Pandas isna/notna test missingness. Category inclusion and numeric comparisons exclude missing values. Category exclusion retains them.'),
        source_identity=dict(sha256=source['sha256'], size_bytes=source['size_bytes']),
        software_versions=dict(anndata=version('anndata'), pandas=version('pandas')), result_slots=[],
        limitations='AnnData sliced inherited coordinates and pairwise graphs. No local graph or embedding was computed.')
    with anndata.settings.override(allow_write_nullable_strings=True):
        selected.write_h5ad(root / 'subset.h5ad', convert_strings_to_categoricals=False)
    write(root / 'metadata.json', dict(summary=summary, selection=membership))
    unchanged(before)
    manifest = root / 'manifest.json'
    value = dict(contract=CONTRACT, profile=publication.profile, arguments=args,
        execution_identity=execution_identity, native_completion='succeeded', result=summary,
        sources=sources, files=pins(root / name for name in DELIVERY_FILES))
    sha = write(manifest, value)
    if current() is not None:
        current().register_execution(KIND, root, execution_identity)
        return publication.verify_publication(manifest, expected_sha256=sha)
    return publication.result(value, manifest, sha)


def subset_cells(input_path, output_dir, criteria=None, selections=None, filters=None, input_sha256=None):
    return execute({key: value for key, value in locals().items() if value is not None})
