"""Partition exact AnnData populations using native sklearn splitters."""

from collections.abc import Mapping
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
import re

from agent.schemas.verification_authority import AuthorityError, digest
from agent.tools.data.authority_context import current
from agent.tools._file_identity import pins, snapshots, unchanged
from .native_matrix import NativeInvocationError, arguments, slice_cells
from .native_publication import NativePublication
from .sequence_prediction import write

TOOL = 'split_cells'
KIND = 'cell_partition'
CONTRACT = 'cell-partition.v1'
POLICY = 'cell-partition-v1'
VERIFIER = dict(id='agent.cell_partition', compatibility_version='1')
METHODS = ('random', 'stratified', 'groupwise')
NAME_MEMBER_PATTERN = r'name_[1-9][0-9]*'
GROUP_MEMBER_PATTERN = r'(?:group_[1-9][0-9]*_[1-9][0-9]*|remainder_[1-9][0-9]*)'
DELIVERY_FILES = {
    'assignments.tsv': ('Complete cell-to-subset assignments', 'text/tab-separated-values; charset=utf-8'),
    'metadata.json': ('Partition configuration, subset statistics and source provenance', 'application/json'),
    'composition.png': ('Partition composition by selected field', 'image/png'),
}
RESULT_FIELDS = dict(status=(str,), contract_version=(str,), manifest_path=(str,), manifest_sha256=(str,),
    n_cells=(int,), n_features=(int,), subsets=(list,), output_collection=(list,), parameters=(dict,),
    source_identity=(dict,), software_versions=(dict,), limitations=(str,))
FACT_FIELDS = ('n_cells', 'n_features', 'subsets', 'parameters', 'source_identity', 'software_versions', 'limitations')


def _members(manifest):
    return manifest['result']['subsets']


def _files(manifest):
    files = ('assignments.tsv', 'metadata.json')
    return files + (('composition.png',) if manifest['arguments'].get('field') else ()) + tuple(
        row['filename'] for row in _members(manifest))


def _outputs(manifest):
    return {f'dataset_{row["ordinal"]}': row['filename'] for row in _members(manifest)}


def delivery_file_definition(name):
    if re.fullmatch(r'subset-[1-9][0-9]*\.h5ad', name):
        return ('Partitioned cells (H5AD)', 'application/octet-stream')
    return None


def delivery_files(manifest):
    return {row['filename']: delivery_file_definition(row['filename']) for row in _members(manifest)}


publication = NativePublication(tool=TOOL, kind=KIND, contract=CONTRACT,
    profile=digest(dict(contract=CONTRACT, method='sklearn successive partition of remaining source positions')),
    verifier=VERIFIER, files=_files, arguments=arguments, outputs=_outputs)
load, result = publication.load, publication.result


def _items(value):
    if isinstance(value, str):
        return [item.strip() for item in re.split(r'[:：,，、;；]|\band\b|和|与|及', value, flags=re.IGNORECASE)]
    return list(value)


def requested_sizes(total, proportions=None, counts=None):
    if (proportions is None) == (counts is None):
        raise ValueError('Specify either relative proportions or absolute counts.')
    if proportions is not None:
        try:
            weights = [Fraction(str(item).removesuffix('%')) / (100 if str(item).endswith('%') else 1)
                       for item in _items(proportions)]
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError('Use positive ratios, fractions or percentages for subset proportions.') from exc
        if len(weights) < 2 or any(weight <= 0 for weight in weights):
            raise ValueError('A partition needs at least two positive subset proportions.')
        total_weight = sum(weights)
        exact = [total * value / total_weight for value in weights]
        sizes = [int(value) for value in exact]
        order = sorted(range(len(exact)), key=lambda index: exact[index] - sizes[index], reverse=True)
        for index in order[:total - sum(sizes)]:
            sizes[index] += 1
    else:
        parts = _items(counts)
        remainder = [i for i, item in enumerate(parts) if item is None or item == 'remainder']
        if len(remainder) > 1 or len(parts) < 2:
            raise ValueError('Use at least two counts, with at most one remainder.')
        sizes = []
        for i, item in enumerate(parts):
            if i in remainder:
                sizes.append(0)
            elif re.fullmatch(r'[0-9]+', str(item)):
                sizes.append(int(item))
            else:
                raise ValueError('Subset counts must be positive integers or a single remainder.')
        if remainder:
            sizes[remainder[0]] = total - sum(sizes)
    if sum(sizes) != total or any(size <= 0 for size in sizes):
        raise ValueError(f'Subset sizes must all be positive and cover all {total:,} allocation units.')
    return sizes


def names_for(names, n):
    if names is None:
        return [f'Subset {i}' for i in range(1, n + 1)]
    if isinstance(names, Mapping):
        labels = [names.get(f'name_{i}') for i in range(1, n + 1)] if len(names) == n else []
    elif isinstance(names, str):
        labels = [name.strip() for name in re.split(r'[,，]', names)]
    else:
        labels = list(names)
    if (len(labels) != n or any(not isinstance(label, str) or not label.strip() or len(label) > 120
                               or not label.isprintable() for label in labels)
            or len({label.strip().casefold() for label in labels}) != n):
        raise ValueError('Each subset needs one distinct printable name.')
    return labels


def partition(obs, *, method='random', proportions=None, counts=None, names=None, seed=None, field=None,
              groups=None, n_subsets=None):
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    from .cell_subsetting import observed_values, typed

    if method not in METHODS:
        raise ValueError('Choose random, stratified or groupwise partitioning.')
    if method == 'random' and field is not None or method != 'random' and field not in obs:
        raise ValueError('Select an exact observation field for stratified or groupwise partitioning.')
    if groups is not None and (method != 'groupwise' or proportions is not None or counts is not None or seed is not None):
        raise ValueError('Explicit groups require groupwise partitioning without sizes or a seed.')
    # Membership and assignments use exact source positions even when barcodes repeat.
    labels = obs[field] if field is not None else None
    codes = None
    if labels is not None:
        codes, uniques = pd.factorize(labels, sort=False)
        if (codes < 0).any():
            raise ValueError(f'{field} has missing values. Every partitioned cell needs an observed group or stratum.')
    per_value = method == 'groupwise' and groups is None and proportions is None and counts is None
    if per_value:
        if seed is not None:
            raise ValueError('A randomized whole-group split needs proportions or counts.')
        if not len(uniques):
            raise ValueError('There are no observed groups to partition.')
        # Factorization numbers only observed levels, in first-appearance order.
        memberships = np.split(np.argsort(codes, kind='stable'), np.cumsum(np.bincount(codes))[:-1])
        sizes = [1] * len(uniques)
    elif groups is not None:
        if len(groups) < 2:
            raise ValueError('Assign observed groups to at least two subsets.')
        lookup = {typed(label): code for code, label in enumerate(uniques)}
        chosen = []
        complement = None
        for values in groups:
            if values is None:
                if complement is not None:
                    raise ValueError('Declare at most one complement.')
                complement = []
                chosen.append(complement)
                continue
            if not values or any(typed(value) not in lookup for value in values):
                raise ValueError(f'Explicit assignments must use groups observed in {field}.')
            chosen.append([lookup[typed(value)] for value in values])
        flattened = [code for row in chosen for code in row]
        if complement is not None:
            complement.extend(sorted(set(range(len(uniques))) - set(flattened)))
            if not complement:
                raise ValueError('The complement must contain at least one observed group.')
            flattened.extend(complement)
        if sorted(flattened) != list(range(len(uniques))):
            raise ValueError('Assign every observed group exactly once across all subsets.')
        memberships = [np.flatnonzero(np.isin(codes, row)) for row in chosen]
        sizes = [len(row) for row in chosen]
    else:
        seed = 42 if seed is None else seed
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError('Seed must be an integer in [0, 2³²).')
        rng = np.random.RandomState(seed)
        sizes = requested_sizes(len(uniques) if method == 'groupwise' else len(obs), proportions, counts)
        remaining = np.arange(len(obs))
        memberships = []
        for size in sizes[:-1]:
            try:
                if method == 'groupwise':
                    choose, keep = next(GroupShuffleSplit(n_splits=1, train_size=size, random_state=rng).split(
                        remaining, groups=codes[remaining]))
                    selected, remaining = remaining[choose], remaining[keep]
                else:
                    selected, remaining = train_test_split(remaining, train_size=size, random_state=rng,
                        stratify=codes[remaining] if method == 'stratified' else None)
            except ValueError as exc:
                raise ValueError(f'{method} split cannot allocate subset {len(memberships) + 1}: {exc}') from exc
            memberships.append(np.sort(selected))
        memberships.append(np.sort(remaining))

    if n_subsets is not None and len(sizes) != n_subsets:
        allocation = 'One output per observed group' if per_value else 'The selected partition'
        raise ValueError(f'{allocation} yields {len(sizes)} subsets, but {n_subsets} were requested.')
    subset_names = names_for(names, len(sizes))
    positions = [indices.tolist() for indices in memberships]
    observed_sizes = [len(set(codes[indices])) if method == 'groupwise' else len(indices) for indices in positions]
    if (sorted(position for indices in positions for position in indices) != list(range(len(obs)))
            or sizes != observed_sizes or method == 'groupwise' and sum(observed_sizes) != len(uniques)):
        raise AuthorityError('Native split did not produce a complete, disjoint partition of the declared units.')
    summary = [dict(name=name, ordinal=i, filename=f'subset-{i}.h5ad', n_cells=len(indices),
                    proportion_cells=len(indices) / len(obs), allocation_units=size)
               for i, (name, indices, size) in enumerate(zip(subset_names, positions, sizes), 1)]
    if labels is not None:
        for row, indices in zip(summary, positions):
            row['composition'] = [dict(label=label, count=count, proportion=count / len(indices))
                                  for label, count in observed_values(labels.iloc[indices])]
    return positions, summary


def _explicit_groups(args):
    groups = args.get('groups')
    if groups is None:
        return None
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError('Explicit group assignments require a subset-to-observed-groups mapping.')
    if all(re.fullmatch(GROUP_MEMBER_PATTERN, name) for name in groups):
        indexed = {}
        remainder = None
        for key, value in groups.items():
            if key.startswith('remainder_'):
                if remainder is not None or not isinstance(value, str) or not value.strip():
                    raise ValueError('Declare at most one complement with a nonempty description.')
                remainder = int(key.split('_')[1])
                continue
            i, j = (int(number) for number in key.split('_')[1:])
            indexed.setdefault(i, {})[j] = value
        if remainder is not None:
            if not indexed or remainder in indexed:
                raise ValueError('The complement needs its own subset alongside explicit groups.')
            indexed[remainder] = None
        if set(indexed) != set(range(1, len(indexed) + 1)):
            raise ValueError('Assign groups to consecutively ordered subsets.')
        return [None if i == remainder else [value for _, value in sorted(indexed[i].items())]
                for i in sorted(indexed)]
    if not all(isinstance(value, (list, tuple)) for value in groups.values()):
        raise ValueError('Each named subset requires a list of observed groups.')
    names = args.get('names')
    if names is not None:
        labels = names_for(names, len(groups))
        if set(labels) == groups.keys():
            return [groups[name] for name in labels]
    return list(groups.values())


def execute(values, execution_identity=None):
    from agent.tools._native_process import call

    return call(TOOL, dict(values=arguments(values), execution_identity=execution_identity), lambda: _execute(values, execution_identity))


def _execute(values, execution_identity):
    import anndata
    import h5py
    import numpy as np
    import pandas as pd
    from . import peak_h5ad
    from .metadata_statistics import exploration, exploration_figure

    args = arguments(values)
    root = Path(args['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Cell partition destination must be empty.')
    path = args['input_path']
    before = snapshots([path])
    sources = pins([path])
    source, = sources
    if args.get('input_sha256', source['sha256']) != source['sha256']:
        raise AuthorityError('Selected cell partition source changed.')
    with h5py.File(path, 'r') as handle:
        peak_h5ad.inspect(handle, require_matrix=False, max_logical_bytes=None, storage_only=True)
        backed = 'X' in handle and handle['X'].attrs.get('encoding-type') != 'null'
    matrix = anndata.read_h5ad(path, backed='r' if backed else None)
    try:
        options = {key: args[key] for key in ('method', 'proportions', 'counts', 'names', 'seed', 'field', 'n_subsets') if key in args}
        groups = _explicit_groups(args)
        if groups is not None:
            options['groups'] = groups
            if 'names' not in options and isinstance(args['groups'], dict) and all(
                    isinstance(value, list) for value in args['groups'].values()):
                options['names'] = list(args['groups'])
        try:
            memberships, subsets = partition(matrix.obs, **options)
        except ValueError as exc:
            raise NativeInvocationError(str(exc)) from exc
        if 'counts' in options or 'proportions' in options:
            options.setdefault('seed', 42)
        else:
            options['seed'] = None
            if groups is None:
                options['allocation'] = 'per_value'
        membership = np.empty(matrix.n_obs, dtype=int)
        for indices, row in zip(memberships, subsets):
            subset = slice_cells(matrix, indices)
            if not subset.var_names.equals(matrix.var_names) or not subset.obs_names.equals(matrix.obs_names[indices]):
                raise AuthorityError('AnnData slice changed source feature or cell identity.')
            with anndata.settings.override(allow_write_nullable_strings=True):
                subset.write_h5ad(root / row['filename'], convert_strings_to_categoricals=False)
            membership[indices] = row['ordinal']
        subset_names = [row['name'] for row in subsets]
        pd.DataFrame(dict(position=np.arange(matrix.n_obs), cell_id=matrix.obs_names,
            subset_ordinal=membership, subset_name=[subset_names[i-1] for i in membership])).to_csv(
                root / 'assignments.tsv', sep='\t', index=False)
        if field := args.get('field'):
            labels_by_subset = pd.Categorical.from_codes(membership - 1, subset_names, ordered=True)
            frame = pd.DataFrame(dict(subset=labels_by_subset, label=matrix.obs[field].array)).sort_values(
                'subset', kind='stable')
            table = exploration(frame, ['label'], 'counts', groupby='subset')
            exploration_figure(frame.rename(columns={'label': field}) if field != 'subset' else frame,
                table.assign(field=field if field != 'subset' else 'label'),
                [field if field != 'subset' else 'label'], 'counts', 'subset', root / 'composition.png',
                proportion=True)
        summary = dict(status='success', contract_version=CONTRACT, n_cells=matrix.n_obs,
            n_features=matrix.n_vars, output_collection=subset_names, subsets=subsets,
            parameters=dict(options,
                allocation_unit='groups' if args.get('method') == 'groupwise' else 'cells',
                inherited_graphs=list(matrix.obsp), inherited_representations=list(matrix.obsm)),
            source_identity=dict(sha256=source['sha256'], size_bytes=source['size_bytes']),
            software_versions={'anndata': version('anndata'), 'scikit-learn': version('scikit-learn')},
            limitations='AnnData sliced inherited coordinates and pairwise graphs. Local graphs and embeddings require recomputation.')
    finally:
        if matrix.isbacked:
            matrix.file.close()
    write(root / 'metadata.json', dict(summary=summary))
    unchanged(before)
    manifest = root / 'manifest.json'
    value = dict(contract=CONTRACT, profile=publication.profile, arguments=args, execution_identity=execution_identity,
                 native_completion='succeeded', result=summary, sources=sources)
    value['files'] = pins(root / name for name in _files(value))
    sha = write(manifest, value)
    if current() is not None:
        current().register_execution(KIND, root, execution_identity)
        return publication.verify_publication(manifest, expected_sha256=sha)
    return publication.result(value, manifest, sha)


def split_cells(input_path, output_dir, method=None, proportions=None, counts=None, names=None,
                seed=None, field=None, groups=None, selections=None, input_sha256=None, n_subsets=None):
    input_path, output_dir = str(input_path), str(output_dir)
    if names is None and isinstance(groups, dict) and groups and all(isinstance(v, (list, tuple)) for v in groups.values()):
        names = list(groups)
    return execute({key: value for key, value in locals().items() if value is not None})
