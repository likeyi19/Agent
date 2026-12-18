"""Unpaired population evaluation of fixed human accessibility predictions."""
from pathlib import Path
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def rank_measured_features(rest, truth):
    """Rank measured OSP changes on an already aligned decoder axis."""
    from agent.tools.analysis.native_matrix import EPISCANPY
    from scipy.sparse import vstack
    signals = vstack([rest.X, truth.X], format='csr')
    # Features with no measured signal in either group have no DA direction.
    present = np.flatnonzero(signals.getnnz(axis=0))
    scores = np.empty(0)
    indices = np.empty(0, dtype=int)
    if min(rest.n_obs, truth.n_obs) >= 2 and len(present):
        with tempfile.TemporaryDirectory(prefix='accessibility-da-') as tmp:
            stage = Path(tmp)
            contrast = ad.AnnData(signals[:, present], obs=pd.DataFrame({'condition':pd.Categorical(
                ['rest']*rest.n_obs + ['stim']*truth.n_obs)}, index=rest.obs_names.append(truth.obs_names)),
                var=pd.DataFrame(index=rest.var_names[present]))
            contrast.write_h5ad(stage/'input.h5ad')
            kwargs = dict(groupby='condition', groups=['stim'], reference='rest', omic='ATAC',
                          use_raw=False, n_features=len(present))
            EPISCANPY.native(dict(function_name='tl.rank_features', input_path=str(stage/'input.h5ad'),
                                  kwargs=kwargs), stage, contrast)
            ranked = ad.read_h5ad(stage/'result.h5ad').uns['rank_features_groups']
            indices = rest.var_names.get_indexer(ranked['names']['stim'])
            if (indices < 0).any():
                raise ValueError('Native DA feature identity differs from the decoder axis')
            scores = ranked['scores']['stim']
    return indices, scores


def _rank_pt_features(rest, truth):
    """Run the PT notebook's measured contrast once on the entire decoder axis."""
    import scanpy as sc

    if min(rest.n_obs, truth.n_obs) < 2:
        return np.empty(0, dtype=int), pd.DataFrame(columns=['scores', 'pvals_adj', 'logfoldchanges'])
    contrast = ad.AnnData(sparse.vstack([rest.X, truth.X], format='csr'),
        obs=pd.DataFrame({'condition': pd.Categorical(['control'] * rest.n_obs + ['perturbed'] * truth.n_obs)},
                         index=rest.obs_names.append(truth.obs_names)), var=rest.var)
    sc.tl.rank_genes_groups(contrast, groupby='condition', groups=['perturbed'],
                            reference='control', method='wilcoxon', use_raw=False)
    result = contrast.uns['rank_genes_groups']
    indices = rest.var_names.get_indexer(result['names']['perturbed'])
    return indices, pd.DataFrame({key: result[key]['perturbed']
                                  for key in ('scores', 'pvals_adj', 'logfoldchanges')})


def _labels(data, column):
    if not column or column not in data.obs:
        raise ValueError(f'Select an existing observation column for evaluation (selected {column!r})')
    values = data.obs[column]
    if not all(isinstance(x, str) and x.strip() for x in values):
        raise ValueError(f'Observation column {column!r} contains missing or invalid identities')
    return values.to_numpy()


def _blocks(data, rows):
    # Bound dense reads even for a full canonical output.
    step = max(1, 1_000_000 // data.n_vars)
    for start in range(0, len(rows), step):
        yield data.X[rows[start:start + step], :]


def _measured(data, rows, cols, axis):
    chunks = []
    for block in _blocks(data, rows):
        matrix = sparse.csr_matrix(block[:, cols])
        if not np.isfinite(matrix.data).all() or np.any(matrix.data < 0):
            raise ValueError('Measured native TF-IDF must contain finite nonnegative values')
        matrix.eliminate_zeros()
        chunks.append(matrix)
    return ad.AnnData(sparse.vstack(chunks, format='csr'),
                      obs=pd.DataFrame(index=data.obs_names[rows]), var=pd.DataFrame(index=axis))


def _mean_prediction(data, rows):
    total = np.zeros(data.n_vars, dtype=np.float64)
    for block in _blocks(data, rows):
        total += np.asarray(block.sum(axis=0, dtype=np.float64)).ravel()
    if not np.isfinite(total).all():
        raise ValueError('Nonfinite predicted accessibility')
    return total / len(rows)


def evaluate_populations(predicted, reference, args, root=None, *, vocab=None):
    from .perturbation_panel import vocabulary, identities, context_labels, experimental_metadata
    from epiagent.utils import pt_response_metrics
    if predicted.uns.get('matrix_semantics') != 'pt_predicted_tfidf' or reference.uns.get('matrix_semantics') != 'native_tfidf':
        raise ValueError('Select fixed PT predicted TF-IDF and measured native TF-IDF')
    if any(data.uns.get('assembly') != 'hg38' for data in (predicted, reference)):
        raise ValueError('PT evaluation requires human hg38 cCREs')
    for key in ('frequency_sha256', 'vocabulary_sha256'):
        identity = predicted.uns.get(key)
        if not isinstance(identity, str) or len(identity) != 64 or any(c not in '0123456789abcdef' for c in identity) or reference.uns.get(key) != identity:
            raise ValueError(f'PT evaluation requires matching {key} for both inputs')
    for data in (predicted, reference):
        if not data.n_vars or not data.n_obs or data.X is None:
            raise ValueError('Evaluation requires cells and accessibility features')
        if any(not axis.is_unique or not all(x.strip() for x in axis) for axis in (data.var_names, data.obs_names)):
            raise ValueError('Cell and feature identities must be distinct and nonempty within each file')
    cols = reference.var_names.get_indexer(predicted.var_names)
    if (cols < 0).any():
        raise ValueError('Reference lacks one or more decoder feature identities')
    gene_labels = _labels(predicted, args.get('prediction_label') or 'target_gene')
    label_column = args.get('reference_label')
    if not label_column or label_column not in reference.obs:
        raise ValueError('Select the measured reference condition column')
    labels = reference.obs[label_column]
    control = args.get('control_label')
    controls = labels.eq(control).fillna(False).to_numpy(dtype=bool)
    if not control or not controls.any():
        raise ValueError('Select the exact measured control label')
    vocab = vocab or vocabulary()
    prediction_ids, _ = identities(gene_labels, vocab)
    genes = np.array([prediction_ids[g] for g in gene_labels])
    if 'target_hgnc_id' in predicted.obs and not np.array_equal(genes, predicted.obs.target_hgnc_id):
        raise ValueError('Predicted gene labels disagree with published HGNC identities')
    measured_ids, unmatched = identities(labels[~controls], vocab, allow_unmatched=True)
    truth_genes = labels.astype(object).map(measured_ids).to_numpy()
    column = args.get('context_column')
    contexts = context_labels(predicted.obs, column) if column else np.full(len(genes), None)
    truth_contexts = np.full(len(labels), None, dtype=object)
    if column:
        relevant = controls | np.isin(truth_genes, genes)
        truth_contexts[relevant] = context_labels(reference.obs.loc[relevant], column)
    results, frames = [], []
    for context in dict.fromkeys(contexts):
        control_rows = np.flatnonzero((truth_contexts == context) & controls)
        rest = _measured(reference, control_rows, cols, predicted.var_names) if len(control_rows) else None
        for key in sorted(set(genes[contexts == context]), key=vocab.names.get):
            gene = vocab.names[key]
            rows = np.flatnonzero((contexts == context) & (genes == key))
            truth_rows = np.flatnonzero((truth_contexts == context) & (truth_genes == key))
            result = dict(target_gene=gene, target_hgnc_id=key, context=context.item() if isinstance(context, np.generic) else context, predicted_cells=len(rows),
                          control_cells=len(control_rows), measured_perturbed_cells=len(truth_rows))
            if 'training_role' in predicted.obs:
                roles = predicted.obs['training_role'].iloc[rows].unique()
                if len(roles) != 1 or not isinstance(roles[0], str) or not roles[0].strip():
                    raise ValueError('Each perturbation must have a consistent training role')
                result['training_role'] = roles[0]
            results.append(result)
            if rest is None or not len(truth_rows):
                result.update(status='unavailable', reason='Missing matched control or perturbed population')
                continue
            truth = _measured(reference, truth_rows, cols, predicted.var_names)
            indices, scores = _rank_pt_features(rest, truth)
            metrics, changes = pt_response_metrics(_mean_prediction(predicted, rows),
                np.asarray(rest.X.mean(axis=0, dtype=np.float64)).ravel(),
                np.asarray(truth.X.mean(axis=0, dtype=np.float64)).ravel(), indices, scores)
            result.update(metrics, status='evaluated')
            if not len(changes):
                result['da_unavailable'] = 'Insufficient measured observations or informative DA features'
            changes.insert(0, 'ccre', predicted.var_names[changes.feature_index])
            changes.insert(0, 'target_gene', gene)
            changes.insert(0, 'target_hgnc_id', key)
            changes.insert(0, 'context', context)
            frames.append(changes)
    defined = [r['pearson_top1000'] for r in results if r.get('pearson_top1000') is not None]
    report = dict(n_cells=predicted.n_obs, n_features=predicted.n_vars, reference_cells=reference.n_obs,
                  ranking='Scanpy tl.rank_genes_groups Wilcoxon, measured perturbed versus control, ascending adjusted p-value',
                  pearson_operands='Per-cCRE mean predicted TF-IDF and mean measured perturbed TF-IDF across unpaired cells',
                  direction_operands='Sign of predicted mean minus measured control mean versus sign of measured Scanpy log fold change',
                  direction_denominator='Available features per direction. Combined accuracy pools correct calls',
                  control_label=control, context_column=column,
                  context_source='selected_column' if column else 'pooled',
                  prediction_labels=prediction_ids, measured_labels=measured_ids, unmatched_labels=unmatched,
                  measured_metadata=experimental_metadata(reference.obs, column),
                  comparisons=results,
                  defined_top1000_comparisons=len(defined),
                  macro_pearson_top1000=float(np.mean(defined)) if defined else None)
    report['macro_direction_accuracy'] = {}
    for n in ('100', '200', '500', '1000', '2000'):
        direction = [r['direction_accuracy'][n] for r in results if 'direction_accuracy' in r]
        summary = {'complete_comparisons': sum(entry['complete'] for entry in direction)}
        for side in ('up', 'down', 'combined'):
            scores = [entry['combined'] if side == 'combined' else entry[side]['accuracy'] for entry in direction]
            defined = [score for score in scores if score is not None]
            summary[side] = dict(defined=len(defined), mean=float(np.mean(defined)) if defined else None)
        report['macro_direction_accuracy'][n] = summary
    if root is not None:
        changes = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        from .pt_comparisons import comparison_table
        if not changes.empty:
            comparison_table(report, changes).to_csv(root/'pt-comparisons.tsv', sep='\t', index=False)
            changes.to_csv(root/'pt-da.tsv.gz', sep='\t', index=False)
            _draw(changes, results, root, column)
    return report


def _draw(changes, results, root, column):
    from agent.tools.models.scientific_figures import panels, save
    scope = f"Measured controls grouped by {column}" if column else "Pooled measured controls"
    from matplotlib import colormaps
    palette = colormaps['turbo'](np.linspace(.05, .95, len(results)))
    colors = {(row['target_gene'],row['context']):color for row,color in zip(results, palette)}
    selected = changes.loc[changes.top1000]
    for x, y, xlabel, ylabel, name in [
            ('predicted_mean', 'measured_mean', 'Predicted mean TF-IDF', 'Measured mean TF-IDF', 'pt-means.png'),
            ('measured_change', 'predicted_change', 'Measured mean change', 'Predicted mean change', 'pt-changes.png')]:
        fig, (axis,) = panels()
        for (context, gene), frame in selected.groupby(['context','target_gene'], dropna=False, observed=True):
            label = gene if pd.isna(context) else f'{gene} ({context})'
            color = colors[gene, None if pd.isna(context) else context]
            if x == 'predicted_mean':
                score = next(r['pearson_top1000'] for r in results if r['target_gene'] == gene
                             and (r['context'] == context or (r['context'] is None and pd.isna(context))))
                label += ' · r undefined' if score is None else f' · r={score:.3f}'
            axis.scatter(frame[x], frame[y], s=8, alpha=.5, label=label, color=color)
        axis.set(xlabel=xlabel, ylabel=ylabel, title=f'Overall top measured DA cCREs (up to 1,000 per comparison)\n{scope}')
        if len(selected):
            axis.legend(loc='center left', bbox_to_anchor=(1, .5), fontsize=8, ncols=1+len(results)//20)
        save(fig, root, name)
    fig, axes = panels(3)
    fig.suptitle(scope)
    for ax, direction in zip(axes, ('up', 'down', 'combined')):
        for result in results:
            values = result.get('direction_accuracy', {})
            pairs = [(int(n), v['combined'] if direction == 'combined' else v[direction]['accuracy'])
                     for n, v in values.items()]
            pairs = [(n, score) for n, score in pairs if score is not None]
            if pairs:
                label = result['target_gene']
                if result['context'] is not None:
                    label += f" ({result['context']})"
                ax.plot(*zip(*pairs), 'o-', label=label, color=colors[result['target_gene'], result['context']])
        ax.set(xlabel='Requested cCREs per direction', ylabel='Fraction correct among available',
               ylim=(-.05, 1.05), title={'up':'Upward', 'down':'Downward', 'combined':'Combined'}[direction])
    handles = {line.get_label():line for ax in axes for line in ax.lines}
    if handles:
        fig.legend(handles.values(), handles.keys(), loc='outside right center', fontsize=8)
    save(fig, root, 'pt-direction.png')
    _comparison_figures(results, root, column)


def osp_metrics(predicted_mean, resting_mean, observed_mean, predictions, measured, indices, scores, budget):
    """Extend the native fitted scores without changing the OT/matching source identity."""
    from epiagent.utils import osp_response_metrics
    from sklearn.linear_model import LinearRegression
    from agent.tools.training_progress import observe_ot

    metrics, features = osp_response_metrics(predicted_mean, resting_mean, observed_mean, predictions,
        measured, indices, scores, budget, _observe=observe_ot)
    change = predicted_mean - resting_mean
    observed = observed_mean - resting_mean
    top = features.loc[features.top1000, 'feature_index'].to_numpy()
    for scope, subset in [('all', slice(None)), ('top1000', top)]:
        if 'r2_' + scope in metrics:
            x, y = change[subset, None], observed[subset]
            metrics['change_r2_' + scope] = (float(LinearRegression().fit(x, y).score(x, y))
                                              if np.ptp(y) else None)
    # Native OSP returns the selected union, including non-directional top DA
    # features. Preserve its stable tie order and count each direction separately.
    for side, sign in [('up', 1), ('down', -1)]:
        ordered = np.argsort(-sign * scores, kind='stable')
        rows = indices[ordered[(sign * scores[ordered] > 0) & (sign * observed[indices[ordered]] > 0)]]
        for n, entry in metrics['direction_accuracy'].items():
            chosen = rows[:int(n)]
            hits = int((sign * change[chosen] > 0).sum())
            entry[side] = hits / len(chosen) if len(chosen) else None
            entry[side + '_count'] = len(chosen)
            entry[side + '_correct'] = hits
    for n, entry in metrics['direction_accuracy'].items():
        total = entry['up_count'] + entry['down_count']
        hits = entry['up_correct'] + entry['down_correct']
        if 'unavailable' in entry:
            entry['incomplete_reason'] = entry['unavailable']
            if total:
                del entry['unavailable']
        entry.update(complete=total == 2 * int(n),
                     combined=hits / total if total else None, combined_count=total, combined_correct=hits)
    features['resting_mean'] = resting_mean[features.feature_index]
    features['predicted_mean'] = predicted_mean[features.feature_index]
    features['observed_mean'] = observed_mean[features.feature_index]
    return metrics, features


def _observed_embeddings(predicted, truth, args, original, pins):
    from agent.tools.models import epiagent, epiagent_osp
    from agent.tools.models.epiagent_rdi import prepare_sentences
    from .cell_representation import OWNERS, OSP_PREDICT, OSP_TRAIN
    provenance = predicted.uns['osp_prediction']
    cached = predicted.uns.get('observed_stimulated_embeddings')
    if original and cached is not None:
        projection = predicted.uns['osp_state_projection']
        ids = np.asarray(projection['cell_ids'])[np.asarray(projection['states']) == 'Observed stimulated']
        if len(cached) == len(ids) and np.array_equal(ids, truth.obs_names):
            return cached, 'accepted_prediction'
    # Follow the verified prediction publication, never a path in user-supplied uns.
    path = Path(args['input_path']).parent / 'manifest.json'
    owner = OWNERS[OSP_PREDICT].publication
    from agent.tools._file_identity import pins as file_pins
    sha = file_pins([path])[0]['sha256']
    manifest, output = owner.selected(path, sha)
    if output['analysis_path'] != args['input_path'] or output['analysis_sha256'] != pins[args['input_path']]:
        raise ValueError('Joint projection requires the accepted OSP prediction')
    parent = manifest['arguments']['trained_model_path']
    pin = manifest['arguments']['trained_model_sha256']
    from agent.tools._file_identity import checked_file
    _, trained = OWNERS[OSP_TRAIN].publication.selected(parent, pin)
    checked_file(trained['model_path'], trained['model_sha256'])
    if pin != provenance['trained_manifest_sha256'] or trained['model_sha256'] != provenance['checkpoint_sha256']:
        raise ValueError('Observed embeddings require the exact trained prediction encoder')
    pins.update({str(path): sha, parent: pin, trained['model_path']: trained['model_sha256']})
    _, sentences = prepare_sentences(truth, None, dict(preparation='ordered_native_tfidf'))
    device = provenance['device']
    model = epiagent_osp.load_model(trained['model_path'], epiagent_osp.ARCHITECTURE, device, from_backbone=False)
    np.random.seed(int(provenance['seed']))
    values = epiagent.embed(model, sentences, device=device, batch_size=int(provenance['batch_size']),
        max_length=int(provenance['max_length']), is_random=True, phase='stimulated_embeddings')
    return values.astype('f4'), 'trained_encoder'


def evaluate_osp(predicted, reference, args, root, preparation, pins):
    from agent.tools.models.osp_figure import draw_evaluation, draw_states
    from .response_projection import state_projection
    from agent.tools.training_progress import phase
    from .cell_representation import DEFAULT_OT_ITERATIONS

    provenance = predicted.uns['osp_prediction']
    original = preparation['source_sha256'] == provenance['source_sha256']
    budget = args.get('ot_max_iterations', DEFAULT_OT_ITERATIONS)
    if type(budget) is not int or budget < 1:
        raise ValueError('ot_max_iterations must be a positive integer')
    column = args.get('reference_label') or (original and provenance.get('condition_column'))
    control = args.get('control_label')
    stimulus = args.get('stimulated_label')
    if original and column == provenance.get('condition_column'):
        control = control or provenance['query_resting_label']
        stimulus = stimulus or provenance['query_stimulated_label']
    if not column or column not in reference.obs or not control or not stimulus or control == stimulus:
        raise ValueError('Select a condition field and distinct resting and stimulated labels')
    if (predicted.uns.get('assembly') != 'hg38' or provenance.get('measurement') != predicted.uns['matrix_semantics']
            or any(not axis.is_unique for data in (predicted, reference) for axis in (data.obs_names, data.var_names))
            or any(preparation[key] != provenance[key] for key in ('frequency_sha256', 'vocabulary_sha256'))):
        raise ValueError('Select compatible OSP predictions and measured cells with unique identities')
    cols = reference.var_names.get_indexer(predicted.var_names)
    if (cols < 0).any() or len(cols) != reference.n_vars:
        raise ValueError('Measured cCREs must match the prediction decoder')
    labels = reference.obs[column]
    groups = [np.flatnonzero(labels.eq(label).fillna(False)) for label in (control, stimulus)]
    if not all(map(len, groups)):
        raise ValueError('Evaluation needs measured resting and stimulated populations')
    rest, truth = (_measured(reference, rows, cols, predicted.var_names) for rows in groups)
    if original and not rest.obs_names.equals(predicted.obs_names):
        raise ValueError('Original resting population differs from the predicted cell identities')
    phase('response_metrics')
    means = [_mean_prediction(predicted, np.arange(predicted.n_obs)),
             *(np.asarray(data.X.mean(axis=0, dtype=np.float64)).ravel() for data in (rest, truth))]
    indices, scores = rank_measured_features(rest, truth)
    metrics, features = osp_metrics(*means, predicted.X, truth.X, indices, scores, budget)
    metrics.update(response_model='OSP', reference_preparation=preparation,
        ot_max_iterations=budget, evaluation_scope='pooled_query_populations', resting_cells=rest.n_obs,
        reference_label=column, control_label=control, stimulated_label=stimulus,
        measurement=provenance['measurement'], trained_manifest_sha256=provenance['trained_manifest_sha256'],
        r2_definition='Linear regression with intercept of measured on predicted per-cCRE means',
        change_baseline='Subtract measured resting mean from both stimulated means before fitting change R²',
        direction_denominator='Available up and down cCREs per requested N. Combined accuracy pools correct calls.')
    if not original:
        metrics.update(prediction_source_sha256=provenance['source_sha256'],
            prediction_resting_cells=predicted.n_obs,
            change_baseline='Both changes subtract the measured reference resting mean. '
                            'The prediction uses resting cells from the original Query.')
    if len(features):
        features.insert(0, 'ccre', predicted.var_names[features.feature_index])
        features.to_csv(root/'da_ccres.tsv.gz', sep='\t', index=False)
    draw_evaluation(root, *means, features, metrics)
    if args.get('visualize_states'):
        if preparation['route'] == 'supplied_native_tfidf' and 'cell_sentences' in reference.obs:
            truth.obs['cell_sentences'] = reference.obs['cell_sentences'].iloc[groups[1]]
        observed, source = _observed_embeddings(predicted, truth, args, original, pins)
        phase('joint_states')
        vectors = [predicted.obsm['X_epiagent_resting'], predicted.obsm['X_epiagent_osp'], observed]
        labels = (('Observed resting', 'Predicted stimulated', 'Observed stimulated') if original else
                  ('Query resting', 'Query predicted stimulated', 'Reference observed stimulated'))
        states = [label for vector, label in zip(vectors, labels) for _ in range(len(vector))]
        projection = state_projection(vectors, states, list(predicted.obs_names)*2 + list(truth.obs_names),
                                      int(provenance['seed']))
        metrics.update(observed_embeddings=source, state_projection=projection['method'])
        if 'reason' in projection:
            metrics['projection_unavailable'] = projection['reason']
        if not original:
            projection['title'] = 'Joint cell-state UMAP\nChanges use the separate reference resting mean'
            metrics['state_populations'] = list(labels)
        draw_states(root, projection)
    return metrics


def _comparison_figures(results, root, column):
    """Display the already computed statistics, keeping context strata separate."""
    from epiagent.utils import TOP_COUNTS
    from agent.tools.models.scientific_figures import panels, save
    from .pt_comparisons import training_role
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig, (ax,) = panels(width=7, height=max(3.3, .32*len(results)+1.6))
    roles = {'held_out':'Held out', 'supervised':'Supervised', 'unknown':'Unknown role'}
    labels = []
    points = []
    for index, row in enumerate(results):
        label = row['target_gene']
        if row['context'] is not None:
            label += f" · {row['context']}"
        labels.append(label + ' · ' + roles[training_role(row)])
        score = row.get('pearson_top1000')
        if score is not None:
            points.append((score, index))
        ax.text(1.02, index, '—' if score is None else f'{score:.4f}',
                transform=ax.get_yaxis_transform(), va='center', fontsize=9)
    ax.axvline(0, color='#aab6bb', lw=1, zorder=0)
    if points:
        ax.scatter(*zip(*points), color='#116e76', s=32)
    ax.set(yticks=range(len(labels)), yticklabels=labels, ylim=(len(labels)-.5,-.5),
           xlim=(-1.05,1.05), xlabel='Pearson r of predicted and measured means',
           title=f'Overall top 1,000 measured DA cCREs · {len(points)}/{len(results)} defined')
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    save(fig, root, 'pt-pcc.png')

    groups = {}
    for row in results:
        groups.setdefault((row['context'], training_role(row)), []).append(row)
    fig = Figure(figsize=(9, 3.5*len(groups)+.65), layout='constrained')
    axes = fig.subplots(len(groups), 2, squeeze=False, sharey=True)
    fig.suptitle('Direction accuracy · both directions require N cCREs · included / total')
    for ((context, role), rows), pair in zip(groups.items(), axes):
        for ax, side, color in zip(pair, ('up','down'), ('#ac522e','#236e93')):
            ticks = []
            for i, n in enumerate(TOP_COUNTS):
                scores = [entry[side]['accuracy'] for row in rows
                          if (entry := row.get('direction_accuracy', {}).get(str(n)))
                          and all(entry[d]['count'] == n and entry[d]['accuracy'] is not None for d in ('up', 'down'))]
                ticks.append(f'{n:,}\n{len(scores)}/{len(rows)}')
                if not scores:
                    ax.text(i, .5, 'No eligible\ngroups', ha='center', va='center', fontsize=8, color='#555555')
                if scores:
                    ax.boxplot([scores], positions=[i], widths=.55, patch_artist=True,
                               boxprops=dict(facecolor=color, alpha=.35), showfliers=False,
                               medianprops=dict(color='#182d37', linewidth=1.6), manage_ticks=False)
                    # Show each defined value once, including outliers.
                    x = (np.arange(len(scores)) - (len(scores)-1)/2) * (.35/len(scores))
                    ax.scatter(i+x, scores, color=color, s=12, alpha=.75, zorder=3)
            ax.set_xticks(range(len(ticks)), ticks, fontsize=9)
            ax.set_xlim(-.5, len(ticks)-.5)
            ax.set(ylim=(-.05,1.05), xlim=(-.5,len(ticks)-.5), xlabel='Requested cCREs per direction',
                   title=side.title() + ' · ' + roles[role] + (f' · {column} = {context}' if context is not None else ''))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y', alpha=.18)
    save(fig, root, 'pt-direction-boxplots.png')
