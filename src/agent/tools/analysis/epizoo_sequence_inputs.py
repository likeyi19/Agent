"""Align EpiZoo cell representations with independently prepared peak targets."""
import numpy as np

from agent.tools._file_identity import pins
from . import sequence_reference

RAW_PEAK_MEASUREMENTS = ('peak_counts', 'raw_counts', 'counts', 'fragment_counts',
                         'insertion_counts', 'paired_insertion_counts')


def pin(args, role):
    path, expected = args[role + '_path'], args.get(role + '_sha256')
    identity, = pins([path])
    if expected is not None and identity['sha256'] != expected:
        raise ValueError(f'The captured {role} file changed')
    return identity


def labels(frame, name):
    if name is None:
        return frame.index.to_numpy(dtype=str)
    if name not in frame:
        raise ValueError(f'Grouping field {name!r} is absent from the selected source')
    values = frame[name]
    return values.astype('string').fillna('').to_numpy(dtype=str)


def selection(value):
    if isinstance(value, str):
        import csv

        return [field.strip() for field in next(csv.reader([value]))]
    return list(value)


def groups_from(values, selected):
    order = list(dict.fromkeys(values[values != ''].tolist())) if selected is None else selection(selected)
    if not order or len(order) != len(set(order)) or set(order) - set(values[values != '']):
        raise ValueError('Select unique, nonempty groups present in the actual observation field')
    return order


def _pseudobulk(matrix, observation_indices, group_labels, groups):
    from scipy import sparse

    group_index = {group: i for i, group in enumerate(groups)}
    sums = np.zeros((len(groups), matrix.shape[1]), dtype=np.float64)

    def membership(selected):
        codes = [group_index[group] for group in group_labels[selected]]
        return sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))),
                                 shape=(len(groups), len(codes)))

    def accumulate(block, design, target):
        values = block.data if sparse.issparse(block) else np.asarray(block)
        if not np.isfinite(values).all() or (values < 0).any() or np.any(values != np.floor(values)):
            raise ValueError('Peak-count CPM requires finite, nonnegative integer source counts')
        part = design @ block
        if sparse.issparse(part):
            part = part.tocoo(copy=False)
            np.add.at(target, (part.row, part.col), part.data)
        else:
            target += part

    # Backed CSC fancy row indexing loads the entire matrix. Slice its stored axis first.
    if getattr(matrix, 'format', None) == 'csc':
        design = membership(observation_indices)
        for start in range(0, matrix.shape[1], 1024):
            columns = slice(start, start + 1024)
            accumulate(matrix[:, columns][observation_indices], design, sums[:, columns])
    else:
        rows = 1024 if getattr(matrix, 'format', None) == 'csr' else max(1, min(1024, 4_000_000 // matrix.shape[1]))
        for start in range(0, len(observation_indices), rows):
            selected = observation_indices[start:start + rows]
            accumulate(matrix[selected], membership(selected), sums)
    totals = sums.sum(axis=1)
    if (totals <= 0).any():
        raise ValueError('Each selected group needs a positive measured peak-count total')
    sums *= 1e6 / totals[:, None]
    return sums, totals.tolist()


def _cell_species(*claims):
    from agent.tools.data.scatac_reference import species_match

    known = [value for value in claims if value is not None]
    if any(not species_match(known[0], value) for value in known[1:]):
        raise ValueError('Conflicting species declarations for the EpiZoo cells')
    return known[0] if known else None


def _cell_embeddings(args, target, counts, slot):
    from . import cell_representation as rep, sequence_prediction as shared

    if args.get('embedding_path'):
        import anndata as ad
        import h5py
        from anndata.io import read_elem
        from .peak_h5ad import dataset_species

        embedding = pin(args, 'embedding')
        with h5py.File(embedding['path'], 'r') as vectors:
            if 'obsm/X_epizoo' not in vectors:
                raise ValueError('Use ordered EpiZoo cell representations in obsm.X_epizoo')
            embedded = ad.AnnData(obs=read_elem(vectors['obs']),
                                  obsm={'X_epizoo': read_elem(vectors['obsm/X_epizoo'])})
            context = {}
            species = _cell_species(dataset_species(vectors, 'uns/representation/species'), dataset_species(vectors))
            if species is not None:
                context['species'] = species
            for key in ('method', 'assembly', 'source_sha256', 'measured_source_sha256',
                        'checkpoint_sha256', 'model_resource', 'preparation', 'input_measurement'):
                name = 'uns/representation/' + key
                if name in vectors:
                    context[key] = read_elem(vectors[name])
                elif key == 'assembly' and 'uns/assembly' in vectors:
                    context[key] = read_elem(vectors['uns/assembly'])
            embedded.uns['representation'] = context
        return embedded, [embedding]

    if counts is not None:
        source = target
        options = dict(species=args.get('species'), assembly=args.get('assembly'),
                       matrix_semantics=counts.uns['matrix_semantics'])
    else:
        if not args.get('input_path'):
            raise ValueError('Select an EpiZoo embedding result or a scATAC H5AD for extraction')
        source = pin(args, 'input')
        slot = 'X'
        options = dict(species=args.get('species'), assembly=args.get('representation_assembly'))
        if not options['assembly']:
            from .joint_cells import dataset_scope
            scope = dataset_scope(source['path'], source['sha256'])
            options['assembly'] = scope.get('assembly')
            options['species'] = _cell_species(options['species'], scope.get('species'))
    options['device'] = args.get('representation_device', 'cuda').lower()
    options.update({k: args['representation_' + k] for k in
                    ('trained_model_path', 'trained_model_sha256', 'model_resource_id',
                     'batch_size', 'max_length', 'model_dtype') if 'representation_' + k in args})
    if not options.get('model_resource_id') and not options.get('trained_model_path'):
        entries = rep.representation_resources(shared.library(), 'epizoo', options.get('species'),
                                               options.get('assembly'))
        if len(entries) != 1:
            raise ValueError('Select the applicable installed EpiZoo representation resource')
        options['model_resource_id'], = entries
    return rep._execute(rep.EMBED, dict(options, input_path=source['path'], method='epizoo',
                        output_dir=None, seed=args.get('seed', 0)), None,
                        embedding_source=source, original=counts, count_slot=slot)


def _normalize_peaks(targets, var, groups, work):
    import os
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import anndata as ad
    import pandas as pd

    from agent.tools._native_process import run
    from .sequence_prediction import library

    runtimes = {entry['resource']['runtime']['python'] for entry in library().entries()
                if entry['kind'] == 'sequence_predictor'
                and entry['resource']['family'] == 'DeepPBMC'}
    if len(runtimes) != 1:
        raise ValueError('Explicit peak normalization requires the installed CREsted runtime')
    executable, = runtimes
    with TemporaryDirectory(prefix='crested-normalization-', dir=work) as scratch:
        path = Path(scratch)
        source = path / 'observed.h5ad'
        output = path / 'normalized.h5ad'
        ad.AnnData(np.asarray(targets, dtype=np.float64),
                   obs=pd.DataFrame(index=groups), var=var).write_h5ad(source)
        program = ('import sys, anndata, crested; '
                   'data = anndata.read_h5ad(sys.argv[1]); '
                   'crested.pp.normalize_peaks(data); data.write_h5ad(sys.argv[2])')
        status = run([executable, '-I', '-B', '-c', program, source, output], path / 'crested.log',
                     environment=dict(os.environ, CUDA_VISIBLE_DEVICES=''))
        if status != 0:
            raise ValueError('Native CREsted peak normalization failed for the selected signals')
        return np.asarray(ad.read_h5ad(output).X)


def training_data(args, scratch, previous=None):
    import anndata as ad
    import h5py
    from anndata.io import read_elem, sparse_dataset
    from scipy import sparse
    from epizoo.inference.embeddings import compute_cell_type_embeddings

    from .peak_h5ad import dataset_species, matrix_measurement

    group_path = args.get('accessibility_path')
    slot = args.get('count_slot', 'X').removeprefix('layers.')
    if '/' in slot:
        raise ValueError('Select an exact layer name')
    if not group_path and not args.get('input_path'):
        raise ValueError('Select ordinary scATAC peak counts or a prepared group-level accessibility matrix')
    target_pin = pin(args, 'accessibility' if group_path else 'input')
    sources = [target_pin]
    embedding_context = {}
    counts = None
    share_counts = not group_path and previous is None and not args.get('embedding_path')
    with h5py.File(target_pin['path'], 'r') as handle:
        obs, var = read_elem(handle['obs']), read_elem(handle['var'])
        item = handle.get('X') if slot == 'X' else handle['layers'][slot]
        if item is None or item.attrs.get('encoding-type') in ('null', b'null'):
            raise ValueError('Select the original measured matrix or its count layer')
        matrix = sparse_dataset(item) if isinstance(item, h5py.Group) else item
        if matrix.shape != (len(obs), len(var)):
            raise ValueError('Accessibility matrix dimensions differ from the ordered cell and feature axes')
        declares = matrix_measurement(handle, 'X' if slot == 'X' else 'layers.' + slot)
        assembly = read_elem(handle['uns/assembly']) if 'uns/assembly' in handle else None
        if not obs.index.is_unique or not var.index.is_unique:
            raise ValueError('Accessibility sources require unique observation and feature identities')
        field = args.get('group_key')
        if group_path:
            target_labels = labels(obs, args.get('accessibility_group_key'))
            positions = {group: i for i, group in enumerate(target_labels)}
            if len(positions) != len(target_labels):
                raise ValueError('Prepared accessibility requires one row per exact group identity')
            group_axis = previous['groups'] if previous else groups_from(target_labels, args.get('groups'))
            if set(group_axis) - positions.keys():
                raise ValueError('A fixed model group is absent from the prepared accessibility matrix')
            ordered = np.array([positions[group] for group in group_axis])
            indices = np.argsort(ordered)
            block = matrix[ordered[indices]]
            if not np.array_equal(indices, np.arange(len(indices))):
                block = block[np.argsort(indices)]
            targets = block.toarray() if sparse.issparse(block) else np.asarray(block)
            measurement = args.get('measurement') or args.get('matrix_semantics') or declares
            if declares and measurement != declares:
                raise ValueError('Declared prepared accessibility differs from the recorded measurement')
            if previous and not measurement:
                measurement = previous['measurement']
            if not measurement:
                raise ValueError('Declare the actual prepared accessibility measurement')
            cell_ids, totals = None, None
        else:
            if field is None:
                raise ValueError('Select the grouping observation field for the scATAC matrix')
            naming = args.get('matrix_semantics') or declares
            if ((declares and declares not in RAW_PEAK_MEASUREMENTS)
                    or (naming and naming not in RAW_PEAK_MEASUREMENTS)):
                raise ValueError('The selected matrix declares a measurement other than raw peak counts')
            if declares and naming != declares:
                if naming in ('counts', 'raw_counts'):
                    naming = declares
                elif declares not in ('counts', 'raw_counts'):
                    raise ValueError('Declared count measurement differs from the recorded measurement')
            target_labels = labels(obs, field)
            group_axis = previous['groups'] if previous else groups_from(target_labels, args.get('groups'))
            indices = np.flatnonzero(np.isin(target_labels, group_axis))
            if share_counts:
                # Native tokenization needs the sparse counts. Share them with CPM.
                if isinstance(item, h5py.Group):
                    matrix = read_elem(item)
                else:
                    rows = max(1, 4_000_000 // max(1, len(var)))
                    matrix = sparse.vstack([sparse.csr_matrix(item[i:i + rows])
                                            for i in range(0, len(obs), rows)], format='csr')
                semantics = 'peak_counts' if naming in (None, 'counts', 'raw_counts') else naming
                counts = ad.AnnData(matrix, obs=obs, var=var, uns={'matrix_semantics': semantics})
            targets, totals = _pseudobulk(matrix, indices, target_labels, group_axis)
            cell_ids = dict(zip(obs.index[indices].tolist(), target_labels[indices].tolist()))
            measurement = 'pseudobulk_peak_count_cpm'
            if args.get('measurement', measurement) != measurement:
                raise ValueError('Ordinary peak-count preparation produces pseudobulk peak-count CPM')
        if args.get('normalize_peaks'):
            if 'obsm/weights' in handle or 'normalized' in measurement.lower():
                raise ValueError('CREsted normalization requires the unnormalized observed accessibility')
            targets = _normalize_peaks(targets, var, group_axis, scratch)
            measurement += '+crested_normalize_peaks'
        if previous and previous['measurement'] != measurement:
            raise ValueError('Continued training requires the same accessibility measurement as the model')
        if not np.isfinite(targets).all() or (targets < 0).any():
            raise ValueError('Native EpiZooSeq training requires finite nonnegative accessibility values')
        group_embeddings = embedding_cells = None
        if previous is None:
            embedded, inputs = _cell_embeddings(args, target_pin, counts, slot)
            sources.extend(row for row in inputs if row['path'] != target_pin['path'])
            embedding_context = embedded.uns.get('representation', {})
            if not embedded.obs_names.is_unique or '' in embedded.obs_names:
                raise ValueError('EpiZoo representations require unique, nonempty cell identities')
            if embedding_context.get('method', 'epizoo') != 'epizoo':
                raise ValueError('Incompatible EpiZoo representation method')
            species = _cell_species(embedding_context.get('species'), args.get('species'),
                                    None if group_path else dataset_species(handle))
            if species is not None:
                embedding_context['species'] = species
            if group_path:
                values = labels(embedded.obs, field)
                selected = np.flatnonzero(np.isin(values, group_axis))
                assignments = values[selected]
                embedding_cells = dict(zip(embedded.obs_names[selected].tolist(), assignments.tolist()))
            else:
                expected = assembly or args.get('assembly')
                if expected and not sequence_reference.assembly_labels_match((embedding_context.get('assembly', expected), expected)):
                    raise ValueError('EpiZoo and count sources disagree on assembly')
                # A shared barcode alone cannot link two populations. Require a
                # recorded source or matching group annotations for every selected cell.
                linked = target_pin['sha256'] in (embedding_context.get('source_sha256'),
                                                 embedding_context.get('measured_source_sha256'))
                selected = embedded.obs_names.get_indexer(obs.index[indices])
                if (selected < 0).any():
                    raise ValueError('Selected measured cells are missing from the EpiZoo representation')
                assignments = target_labels[indices]
                if field in embedded.obs:
                    if not np.array_equal(labels(embedded.obs, field)[selected], assignments):
                        raise ValueError('EpiZoo and count sources disagree on labels for the same selected cells')
                elif not linked:
                    raise ValueError('Supply corresponding group annotations or embeddings linked to the measured cells')
                embedding_cells = cell_ids
            vectors = embedded.obsm['X_epizoo']
            if len(selected) != len(vectors) or not np.array_equal(selected, np.arange(len(selected))):
                vectors = vectors[selected]
            group_embeddings = compute_cell_type_embeddings(vectors, assignments, label_order=group_axis, return_numpy=True)
        evidence = dict(group_field=field, accessibility_group_field=args.get('accessibility_group_key'),
                        groups=group_axis, cell_membership=cell_ids,
                        embedding_cell_membership=embedding_cells,
                        denominator=None if totals is None else {
                            'definition': 'sum of raw counts across all measured peak features before any region split',
                            'n_features': matrix.shape[1], 'group_totals': dict(zip(group_axis, totals)),
                            'source_measurement': naming},
                        count_slot=slot, embedding_context=embedding_context,
                        source_assembly=assembly)
    return var, targets.T, group_axis, group_embeddings, measurement, evidence, sources


def coordinate_columns(var, arguments):
    args = dict(arguments)
    if not args.get('coordinate_source'):
        if any(args.get(key) for key in ('feature_chrom_key','feature_start_key','feature_end_key')):
            args['coordinate_source'] = 'var_columns'
        elif {'chrom', 'start', 'end'} <= set(var):
            args['coordinate_source'] = 'var_columns'
        elif {'chr', 'start', 'end'} <= set(var):
            args.update(coordinate_source='var_columns', feature_chrom_key='chr',
                        feature_start_key='start', feature_end_key='end')
        else:
            args['coordinate_source'] = 'feature_names'
    return args


def regions(args, var, source_assembly):
    import pysam

    assembly = args.get('assembly') or source_assembly
    if source_assembly and not sequence_reference.assembly_labels_match((assembly, source_assembly)):
        raise ValueError('Selected genome assembly differs from the accessibility source')
    genome, entry = sequence_reference.resolve_genome(assembly, args.get('sequence_species'), args.get('genome_resource'))
    coordinates = {**args, 'coordinate_system': args.get('coordinate_system', 'zero_based_half_open')}
    coordinates = coordinate_columns(var, coordinates)
    intervals, _ = sequence_reference.coordinates(var, coordinates)
    reference = genome['genome']
    with pysam.FastaFile(reference['fasta']['path'], filepath_index=reference['fai']['path']) as fasta:
        sequences = [sequence_reference.extract(fasta, chrom, start, end) for chrom, start, end in intervals]
    return sequences, intervals, genome, entry['files']


def split_regions(args, var, intervals):
    mode = args.get('split_mode', 'annotated' if args.get('split_key', 'split') in var else None)
    if mode == 'annotated':
        key = args.get('split_key', 'split')
        if key not in var:
            raise ValueError('The selected split annotation field is absent')
        split = var[key].astype(str).replace({'val': 'validation', 'valid': 'validation'}).to_numpy()
    elif mode == 'chromosome':
        validation, test = (set(selection(args.get(key, ()))) for key in
                            ('validation_chromosomes', 'test_chromosomes'))
        chromosomes = {chrom for chrom, _, _ in intervals}
        if validation & test or not validation | test or (validation | test) - chromosomes:
            raise ValueError('Select disjoint held-out chromosome names present in the source')
        split = np.array(['validation' if chrom in validation else 'test' if chrom in test else 'train'
                          for chrom, _, _ in intervals])
    elif mode == 'all':
        split = np.repeat('train', len(var))
    else:
        raise ValueError('Choose existing split annotations, chromosome holdout, or explicitly train on all regions')
    if set(split) - {'train', 'validation', 'test'} or 'train' not in split:
        raise ValueError('Split labels require train and may include validation and test')
    # Different feature IDs can coincide genomically. Neither an identical
    # interval nor its duplicated target may cross a held-out boundary.
    masks = {}
    for interval, assignment in zip(intervals, split):
        if masks.setdefault(interval, assignment) != assignment:
            raise ValueError('An identical genomic interval appears on both sides of a split')
    return split
