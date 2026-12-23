"""Classification operands and statistics for the fixed-prediction evaluator."""
from collections import Counter
from functools import lru_cache
import warnings

import h5py
import numpy as np
import pandas as pd

from agent.tools._file_identity import checked_file
from .figure_fonts import optional_plot
from .categorical import annotation_fields, fields, is_label_table, label_table, matching_positions, selected_observations, table_fields

MODES = ('original', 'standardized', 'hierarchical')
SIDES = ('prediction', 'reference')
PATHS = dict(prediction='input_path', reference='reference_path')
STATUS = dict(missing='Missing label', abstained='Abstained')
MISSING = dict(prediction='Missing prediction label', reference='Missing reference label')


def resolve_fields(values, context=None):
    """Resolve exact columns, returning a scoped field question for real ambiguity."""
    from agent.orchestration.scientific_inputs import (
        ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement, parameter_requirements)
    args = dict(values)
    reference = args.get('reference_path') or args['input_path']
    args['reference_path'] = reference
    # Once both operands are selected, the shared reader validates the actual
    # columns and reads producer roles when it loads the aligned values.
    if context is None and all(args.get(side + '_label') and not is_label_table(args[PATHS[side]]) for side in SIDES):
        return args

    pending = []

    def question(argument, options, text, *, source=True):
        if context is None:
            raise ValueError(text + (' Available fields: ' + ', '.join(options) if options else ''))
        pending.append(ScientificInputRequirement(argument, argument, 'scalar',
            choices=tuple(options), dependencies=('source:bytes',),
            applicability={} if source else dict(observed_selection=True),
            messages=(text,)))

    @lru_cache(None)
    def schema(operand):
        path = operand
        if context is not None:
            observed = context.existing(operand)
            if observed is None:
                return None, context.planned(operand).get('prediction_fields'), False
            path = observed.path
        if is_label_table(path):
            return table_fields(path), {}, True
        from .peak_h5ad import inspect, metadata_item
        with h5py.File(path, 'r') as handle:
            inspect(handle, require_matrix=False, observation_fields=())
            columns = metadata_item(handle, 'obs').attrs['column-order']
            roles = annotation_fields(handle, columns)
            # Include numeric labels when selected or published. Numeric QC
            # columns alone cannot identify a prediction or reference.
            selected = {args.get(side + '_label') for side in SIDES if args[PATHS[side]] == operand}
            names = set(fields(handle)) | selected | roles.keys()
            return [name for name in columns if name in names], roles, False

    for side in SIDES:
        key = side + '_label'
        requested = args.get(key)
        available, roles, table = schema(args[PATHS[side]])
        if available is None:
            # Only the producer can offer fields before publication. Resolve
            # conditional predictions against the actual result at execution.
            if roles and not requested:
                if side == 'reference':
                    pending.extend(parameter_requirements(context.tool, (key,)))
                elif not args.get('prediction_method'):
                    question(key, roles, 'Select a prediction field.')
            continue
        names = list(available)
        if table:
            id_key = side + '_cell_id_column'
            if args.get(id_key) is None and args['input_path'] == reference:
                other = 'reference' if side == 'prediction' else 'prediction'
                if args.get(other + '_cell_id_column') in names:
                    args[id_key] = args[other + '_cell_id_column']
            if args.get(id_key) not in names:
                question(id_key, names, f'Select the cell identifier field in the {side} table.', source=False)
                continue
            names.remove(args[id_key])
        if requested in names:
            continue
        if args['input_path'] == reference:
            other = 'reference' if side == 'prediction' else 'prediction'
            names = [name for name in names if name != args.get(other + '_label')]
        candidates = [name for name in names if name not in roles and name != 'cell_sentences']
        if side == 'prediction' and requested is None:
            role = args.get('prediction_method')
            published = [name for name in names if name in roles]
            candidates = [name for name in published if roles[name] == role] if role else published or candidates
        # A separate single-field source is scoped to its selected operand.
        # Elimination within a shared dataset cannot establish a label role.
        if requested is None and len(candidates) == 1 and (
                candidates[0] in roles or (args['input_path'] != reference and len(names) == 1)):
            args[key] = candidates[0]
        elif candidates or (requested and names):
            question(key, names, f'Select the {side} label field.', source=not table)
        elif context is not None and side == 'reference' and args['input_path'] == reference:
            del args['reference_path']
            pending.extend(parameter_requirements(context.tool, ('reference_path',)))
        else:
            raise ScientificDiagnostic('ANNOTATION_LABEL_UNAVAILABLE',
                                       f'The selected {side} source has no available label field.')
    if pending:
        raise ScientificInputRequired(*pending, bindings=args)
    return args


def aligned_observations(args):
    output, roles, sources = {}, {}, {}
    for side in SIDES:
        path = args[PATHS[side]]
        label, status = args[side + '_label'], args.get(side + '_status_column')
        columns = [label, status] if status else [label]
        if side == 'prediction' and args.get('query_role'):
            columns.append('epizoo_role')
        if is_label_table(path):
            output[side] = label_table(path, args.get(side + '_cell_id_column'), columns=columns)
            roles[side] = None
        else:
            sources.setdefault(path, {})[side] = columns
    for path, operands in sources.items():
        with h5py.File(path, 'r') as handle:
            from .peak_h5ad import metadata_item
            available = metadata_item(handle, 'obs').attrs['column-order']
            published = annotation_fields(handle, [cols[0] for cols in operands.values()])
            for side, columns in operands.items():
                roles[side] = published.get(columns[0])
                if roles[side] == 'annotation':
                    extra = ('annotation_status', 'annotation_relation', 'agcell_id', 'cell_ontology_id', 'cell_ontology_mapping')
                    columns.extend(field for field in extra if field in available)
                if columns[0] == 'predicted_label' and roles[side] == 'label_transfer' and 'prediction_status' in available:
                    columns.append('prediction_status')
            frame = selected_observations(handle, [field for cols in operands.values() for field in cols])
            for side, columns in operands.items():
                output[side] = frame[list(dict.fromkeys(columns))]
    n_reference = len(output['reference'])
    selected = output['prediction'].index
    if not len(selected):
        raise ValueError('Select a nonempty prediction population.')
    # A single H5AD frame shares its positional axis. Tables may select different ID columns.
    if not any(len(operands) == 2 for operands in sources.values()):
        output['reference'] = output['reference'].iloc[matching_positions(selected, output['reference'].index)]
    role = args.get('query_role')
    if role:
        if args['input_path'] != args['reference_path'] or args['prediction_label'] != 'epizoo_prediction':
            raise ValueError('Select the transferred labels and original query annotations in the joint result.')
        query = output['prediction']['epizoo_role'].eq(role)
        n_reference = int(query.sum())
        truth = output['reference'][args['reference_label']]
        selected = query & truth.notna() & truth.astype(str).str.strip().ne('')
        output = {side: frame.loc[selected].copy() for side, frame in output.items()}
        label = args['prediction_label']
        votes = output['prediction'][label]
        if not len(votes) or votes.isna().any():
            raise ValueError('Select a query role with predictions and usable original annotations.')
        mapping = args.get('label_correspondence') or {}
        if any(not isinstance(v, str) or not v.strip() for pair in mapping.items() for v in pair):
            raise ValueError('Choose a flat mapping of predicted labels to reference labels.')
        output['prediction'][label] = [mapping.get(str(v), str(v)) for v in votes]
        output['reference'][args['reference_label']] = truth[selected].astype(str)
    elif args.get('label_correspondence'):
        raise ValueError('Choose the query role for directional label correspondence.')
    return output, roles, n_reference


def normalized_label(value):
    if pd.isna(value) or isinstance(value, str) and not value.strip():
        return None
    # Observation readers permit numeric categories. Keep their type distinct
    # from literal text while preserving exact string labels, including UNK.
    return value.item() if isinstance(value, np.generic) else value


def status_rows(frame, side, role, args):
    label = frame[args[side + '_label']].map(normalized_label).astype(object)
    label = label.where(label.notna(), None)
    missing = label.isna()
    declared = args.get(side + '_abstentions', ())
    declared = (declared,) if isinstance(declared, str) else declared
    abstained = label.isin(declared)
    if role == 'label_transfer' and 'prediction_status' in frame:
        abstained |= frame['prediction_status'].eq('unassigned')
    if role == 'annotation' and 'annotation_status' in frame:
        inherited = frame.get('annotation_relation', pd.Series(index=frame.index, dtype=object)).isin(
            ('inherited', 'parent_child_conflict'))
        abstained |= frame['annotation_status'].isin(('unassigned', 'unresolved', 'ambiguous', 'insufficient_evidence')) & ~inherited
    status = args.get(side + '_status_column')
    if status:
        levels = args.get(side + '_abstention_statuses', ())
        levels = (levels,) if isinstance(levels, str) else levels
        if not levels:
            raise ValueError(f'Declare which {side} statuses indicate abstention.')
        abstained |= frame[status].isin(levels)
    result = np.select([abstained, missing], ['abstained', 'missing'], default='labeled')
    return label.tolist(), result.tolist()


def identity_reference(mode):
    from .sequence_prediction import library
    from .unified_annotation import installed, read_only, read_ontology
    from agent.tools._native_process import NativeExecutionError
    try:
        entry = installed(library())
    except (NativeExecutionError, ValueError) as exc:
        return None, None, str(exc)
    resource = entry['resource']['database']
    path = checked_file(resource['path'], resource['sha256'])
    ontology = None
    if mode == 'hierarchical':
        with read_only(path) as db:
            ontology = read_ontology(db)
        checked_file(path, resource['sha256'])
    return entry, ontology, None


def identity_rows(data, roles, labels, statuses, mapping, mode):
    from .unified_annotation import observed_cell_identities

    if set(mapping) - set(SIDES) or any(not isinstance(rows, dict) for rows in mapping.values()):
        raise ValueError('Supply evaluation-only label mappings keyed by prediction or reference.')
    entry, ontology, unavailable = identity_reference(mode)
    aliases = {label for values in labels.values() for label in values if isinstance(label, str)}
    for side, rows in mapping.items():
        if any(name not in labels[side] or not isinstance(target, str) or not target.strip()
               for name, target in rows.items()):
            raise ValueError('Label mappings require observed source labels and nonempty exact targets.')
        aliases.update(rows.values())
    matches = observed_cell_identities(entry, aliases) if entry and aliases else {}

    def resolve(frame, side, mode_role):
        columns = {name: frame[name].astype(object).where(frame[name].notna(), None).tolist()
                   for name in ('agcell_id', 'cell_ontology_id', 'cell_ontology_mapping') if name in frame}
        for i, (label, status) in enumerate(zip(labels[side], statuses[side])):
            if status != 'labeled':
                yield (None, None, status)
                continue
            if label in mapping.get(side, {}):
                target = mapping[side][label]
                hit = matches.get(target)
                yield (hit['identity'], hit['cell_ontology_id'], 'researcher') if hit else (target, None, 'researcher')
                continue
            if mode_role == 'annotation':
                agcell = columns.get('agcell_id', ())
                term = columns.get('cell_ontology_id', ())
                relation = columns.get('cell_ontology_mapping', ())
                agcell, term, relation = (v[i] if v else None for v in (agcell, term, relation))
                if term and relation == 'equivalent':
                    yield (term, term, 'annotation')
                    continue
                if agcell:
                    yield (agcell, None, 'annotation')
                    continue
            hit = matches.get(label)
            yield (hit['identity'], hit['cell_ontology_id'], 'marker_reference') if hit else (None, None, 'unresolved')

    identities = {side: list(resolve(data[side], side, roles[side])) for side in SIDES}
    local_targets = {row[0] for rows in identities.values() for row in rows if row[2] == 'researcher'}
    for side, rows in identities.items():
        identities[side] = [(label, None, 'researcher_target') if record[2] == 'unresolved' and label in local_targets else record
                            for label, record in zip(labels[side], rows)]
    return identities, ontology, entry, unavailable


def relationship(prediction, reference, ontology):
    pred, p_cl, p_source = prediction
    ref, r_cl, r_source = reference
    if p_source in STATUS:
        return ('prediction_' + p_source, ())
    if r_source in STATUS:
        return ('reference_' + r_source, ())
    if pred is not None and pred == ref:
        return ('equivalent', ())
    if ontology is not None and p_cl in ontology.terms and r_cl in ontology.terms:
        if path := ontology.path(r_cl, p_cl):
            return ('broader_compatible', path)
        if path := ontology.path(p_cl, r_cl):
            return ('finer_unverified', path)
    # The published CL is_a graph has no disjointness assertion. Distinct
    # non-nested concepts remain unresolved rather than being inferred disjoint.
    return ('unresolved', ())


def comparison_keys(labels, statuses, identities=None):
    from .categorical import label_token
    keys, display = {}, {}
    for side in SIDES:
        values = labels[side]
        records = identities[side] if identities else [(None, None, None)] * len(values)
        keys[side] = []
        for label, status, (identity, _, _) in zip(values, statuses[side], records):
            if status != 'labeled':
                token = (status, side)
                title = MISSING[side] if status == 'missing' else f'Abstained {side}'
            elif identity is not None:
                token, title = ('identity', identity), identity
            else:
                token, title = ('label', label_token(label, source=side, allow_boolean=True)), str(label)
            keys[side].append(token)
            display[token] = title
    duplicates = Counter(display.values())
    for token, name in display.items():
        if duplicates[name] > 1:
            display[token] = f'{name} ({token[0]} {token[1]})'
    return keys, display


def reference_fractions(counts):
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0)


def publish_statistics(root, keys, display, *, prefix='', query_role=None, plot=True):
    from epizoo.metrics.classification import compute_classification_metrics
    from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, f1_score

    order = sorted(display, key=lambda key: (display[key], key))
    names = [display[key] for key in order]
    positions = {key: i for i, key in enumerate(order)}
    truth, prediction = ([positions[key] for key in keys[side]] for side in ('reference', 'prediction'))
    indices = list(range(len(order)))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', category=UserWarning, message='.*single label.*')
        warnings.filterwarnings('ignore', category=UserWarning, message='y_pred contains classes not in y_true')
        warnings.filterwarnings('ignore', category=RuntimeWarning, message='invalid value encountered.*')
        scores = compute_classification_metrics(truth, prediction)
        scores.update(micro_f1=f1_score(truth, prediction, average='micro', zero_division=0),
                      weighted_f1=f1_score(truth, prediction, average='weighted', zero_division=0),
                      balanced_accuracy=balanced_accuracy_score(truth, prediction))
        counts = confusion_matrix(truth, prediction, labels=indices)
        if root is not None:
            report = classification_report(truth, prediction, labels=indices, output_dict=True, zero_division=0)
            normalized = reference_fractions(counts)
    metrics = {key: float(value) if np.isfinite(value) else None for key, value in scores.items()}
    metrics.update(accuracy=metrics['acc'], cohen_kappa=metrics['kappa'], label_set=names,
                   reference_label_set=[names[i] for i in sorted(set(truth))],
                   prediction_label_set=[names[i] for i in sorted(set(prediction))],
                   n_cells=len(truth), n_correct=int(counts.trace()), undefined=dict(per_class='zero', confusion_zero_reference_row='zero',
                                                     undefined_kappa=None))
    if root is not None:
        rows = pd.DataFrame([dict(label=title, support=int(report[str(i)]['support']),
                                  **{k: report[str(i)][k] for k in ('precision', 'recall', 'f1-score')})
                             for i, title in enumerate(names)])
        per_class = rows.rename(columns={'f1-score': 'f1'})
        table(per_class, root / (prefix + 'per-class.tsv'))
        matrices = [('confusion-counts', counts), ('confusion-reference-normalized', normalized)]
        for name, matrix in matrices:
            data = pd.DataFrame(matrix, index=pd.Index(names, name='reference \\ prediction'), columns=names)
            table(data, root / (prefix + name + '.tsv'), index=True)
            if not prefix and plot:
                with optional_plot(root):
                    from agent.tools.models.scientific_figures import table_figure, save
                    view = name.removesuffix('-counts')
                    save(table_figure(view, data, query_role=query_role), root, view + '.png')
        if not prefix and plot:
            with optional_plot(root):
                from agent.tools.models.scientific_figures import per_class_scores, save
                save(per_class_scores(per_class), root, 'per-class.png')
    return metrics


def table(frame, path, *, index=False):
    frame.to_csv(path, sep='\t', index=index, na_rep='')


def evaluate_frames(data, roles, args, n_reference, root=None, *, source_pins=None):
    mode = args.get('classification_mode', 'original')
    mapping = args.get('label_mappings') or {}
    if mode not in MODES or mode == 'original' and mapping:
        raise ValueError('Select standardized or hierarchical evaluation to apply evaluation-only label mappings.')
    incompatible = args.get('incompatible_pairs') or {}
    if incompatible and mode != 'hierarchical':
        raise ValueError('Explicit incompatibility evidence applies to hierarchical evaluation.')
    labels, statuses = {}, {}
    comparison = pd.DataFrame(dict(cell_id=data['prediction'].index))
    for side in SIDES:
        labels[side], statuses[side] = status_rows(data[side], side, roles[side], args)
        comparison[side + '_label'] = labels[side]
        comparison[side + '_status'] = statuses[side]
    keys, titles = comparison_keys(labels, statuses)
    original = publish_statistics(root, keys, titles, query_role=args.get('query_role'), plot=args.get('plot', True))
    n = len(comparison)
    coverage = {side: dict(Counter(statuses[side])) for side in SIDES}
    scores = dict(original, reference_cells=n_reference, requested_prediction_cells=n,
                  aligned_cells=n, evaluation_coverage=n / len(data['prediction']),
                  reference_population_coverage=n / n_reference,
                  paired_labeled_cells=sum(a == b == 'labeled' for a, b in zip(*statuses.values())),
                  annotation_coverage=coverage['prediction'].get('labeled', 0) / n,
                  status_counts=coverage, classification_mode=mode,
                  evaluation_fields={side: dict(label=args[side + '_label'], source_role=roles[side],
                                                cell_id_column=args.get(side + '_cell_id_column')) for side in SIDES},
                  denominators=dict(population='all selected prediction cells',
                                    metrics=n, macro='observed union of both comparison label sets',
                                    weighted='reference support', balanced='mean recall over reference classes',
                                    missing='role-specific outcomes with zero exact credit, including when both sides are missing'))
    if source_pins is not None:
        for side, entry in scores['evaluation_fields'].items():
            entry['source_sha256'] = source_pins[args[PATHS[side]]]['sha256']
    if args.get('query_role'):
        scores.update(query_role=args['query_role'], label_correspondence=args.get('label_correspondence', {}),
                      requested_prediction_cells=n_reference, evaluation_coverage=n / n_reference)
        scores['denominators']['population'] = 'selected query cells with usable original annotations'
    resource_pin = None
    if mode != 'original':
        scores['original'] = original
        identities, ontology, entry, unavailable = identity_rows(data, roles, labels, statuses, mapping, mode)
        keys_std, names = comparison_keys(labels, statuses, identities)
        scores['standardized'] = publish_statistics(root, keys_std, names, prefix='standardized-')
        scores['standardized']['mapping_coverage'] = {side: sum(row[0] is not None for row in rows) / n
                                                      for side, rows in identities.items()}
        if entry is not None:
            resource_pin = entry['resource']['database']
            scores['identity_reference'] = dict(id=entry['id'], sha256=resource_pin['sha256'])
        elif unavailable:
            scores['identity_reference_unavailable'] = unavailable
        for side, rows in identities.items():
            comparison[side + '_identity'] = [row[0] for row in rows]
            comparison[side + '_cl'] = [row[1] for row in rows]
            comparison[side + '_mapping_source'] = [row[2] for row in rows]
        records = pd.concat([comparison[[side + suffix for suffix in ('_label', '_identity', '_cl', '_mapping_source')]]
            .set_axis(['label', 'identity', 'cell_ontology_id', 'source'], axis=1).assign(side=side) for side in SIDES])
        if root is not None:
            table(records.drop_duplicates().assign(scope='selected evaluation sources and fields'), root / 'label-mappings.tsv')
        if mode == 'hierarchical':
            pair = lru_cache(maxsize=None)(lambda p, r: relationship(p, r, ontology))
            relationships, paths = zip(*(pair(p, r) for p, r in zip(identities['prediction'], identities['reference'])))
            relationships = list(relationships)
            provenance = []
            for value, p, r in zip(relationships, identities['prediction'], identities['reference']):
                if value in ('broader_compatible', 'finer_unverified'):
                    provenance.append('cell_ontology_is_a')
                elif value == 'equivalent':
                    declared = any(row[2].startswith('researcher') for row in (p, r))
                    provenance.append('researcher' if declared else 'verified_identity')
                else:
                    provenance.append(None)
            declarations = set()
            for prediction, references in incompatible.items():
                references = (references,) if isinstance(references, str) else references
                if (prediction not in labels['prediction'] or not isinstance(references, (list, tuple))
                        or not references or any(not isinstance(ref, str) or ref not in labels['reference'] for ref in references)):
                    raise ValueError('Incompatibility evidence must name observed prediction and reference labels.')
                declarations.update((prediction, ref) for ref in references)
            for i, (p, r) in enumerate(zip(labels['prediction'], labels['reference'])):
                if (p, r) in declarations and statuses['prediction'][i] == statuses['reference'][i] == 'labeled':
                    if relationships[i] != 'unresolved':
                        raise ValueError('A declared incompatible pair conflicts with a qualified identity relationship.')
                    relationships[i] = 'incompatible'
                    provenance[i] = 'researcher'
            comparison['hierarchical_relationship'] = relationships
            comparison['relationship_source'] = provenance
            comparison['is_a_path'] = [' > '.join(path) for path in paths]
            relationship_counts = Counter(relationships)
            scores['hierarchical'] = dict(counts=dict(relationship_counts), denominator=n,
                proportions={name: count / n for name, count in relationship_counts.items()},
                exact_agreement=relationship_counts['equivalent'] / n,
                exact_or_broader_compatible=(relationship_counts['equivalent'] + relationship_counts['broader_compatible']) / n,
                incompatibility_evidence=incompatible,
                non_nested_policy='Non-nested pairs without explicit incompatibility evidence remain unresolved.')
    if root is not None:
        table(comparison, root / 'cell-comparison.tsv')
        if source_pins is not None:
            scores.update(evaluation_figures(root, args, data, keys, titles, source_pins))
    return scores, resource_pin


def evaluation_figures(root, args, data, keys, titles, source_pins):
    from .categorical_flow import sankey

    order = ('reference', 'prediction')
    plotted = {side.capitalize(): [titles[key] for key in keys[side]] for side in order}
    plot = args.get('plot', True)
    ids = data['prediction'].index
    flow = sankey(ids, [args[side + '_label'] for side in order],
                  [pd.Series(values) for values in plotted.values()],
                  [source_pins[args[PATHS[side]]] for side in order], root,
                  plot=plot, classification=True)

    if not plot:
        return {}
    with optional_plot(root):
        from agent.tools.models.scientific_figures import save
        save(label_composition(flow), root, 'composition.png')
    if args.get('plot_umap', True):
        with optional_plot(root):
            return comparison_umap(root, args, ids, plotted, source_pins)
    return {}


def label_composition(flow):
    from agent.tools.models.scientific_figures import composition
    counts = pd.DataFrame(flow['nodes']).pivot(index='label', columns='stage', values='count').fillna(0)
    counts.columns = ['Reference', 'Prediction']
    return composition(counts, 'Reference and predicted label composition')


def comparison_umap(root, args, ids, plotted, source_pins):
    from agent.tools.models.scientific_figures import save
    paths = [args['coordinates_path']] if args.get('coordinates_path') else [args[PATHS[side]] for side in SIDES]
    from .native_clustering import label_layout
    result = label_layout(paths, ids, args)
    if result is None:
        return {}
    xy, path, info = result
    info.update(source_sha256=source_pins[path]['sha256'], n_cells=len(xy))
    import anndata as ad
    ad.AnnData(obs=pd.DataFrame(plotted, index=ids), obsm={'X_umap': xy},
               uns={'layout': info}).write_h5ad(root/'layout.h5ad')
    with optional_plot(root):
        from matplotlib.figure import Figure
        from agent.report.annotation_visualization import label_umap
        palette = sorted(set().union(*map(set, plotted.values())))
        fig = Figure(figsize=(12, 5))
        label_umap(fig, xy, plotted['Reference'], palette, 'Reference labels',
                   adjacent=(xy, 'Predicted labels'), adjacent_labels=plotted['Prediction'])
        save(fig, root, 'umap-comparison.png')
    return dict(umap=info)
