"""Unpaired population evaluation of fixed human accessibility predictions."""
from pathlib import Path
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def rank_measured_features(rest, truth):
    """Rank measured changes on an already aligned decoder axis."""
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
            indices, scores = rank_measured_features(rest, truth)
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
                  ranking='epiScanpy 0.4.0 tl.rank_features, ATAC t-test, measured perturbed versus control',
                  pearson_operands='Per-cCRE mean predicted TF-IDF and mean measured perturbed TF-IDF across unpaired cells',
                  direction_operands='Signs of predicted and measured perturbed means after subtracting the measured control mean',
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
        if not changes.empty:
            changes.to_csv(root/'pt-da.tsv.gz', sep='\t', index=False)
            _draw(changes, results, root, column)
    return report


def _draw(changes, results, root, column):
    from agent.tools.models.scientific_figures import panels, save
    scope = f"Measured controls grouped by {column}" if column else "Pooled measured controls"
    selected = changes.loc[changes.top1000]
    for x, y, xlabel, ylabel, name in [
            ('predicted_mean', 'measured_mean', 'Predicted mean TF-IDF', 'Measured mean TF-IDF', 'pt-means.png'),
            ('measured_change', 'predicted_change', 'Measured mean change', 'Predicted mean change', 'pt-changes.png')]:
        fig, (axis,) = panels()
        for (context, gene), frame in selected.groupby(['context','target_gene'], dropna=False, observed=True):
            label = gene if pd.isna(context) else f'{gene} ({context})'
            if x == 'predicted_mean':
                score = next(r['pearson_available_da'] for r in results if r['target_gene'] == gene
                             and (r['context'] == context or (r['context'] is None and pd.isna(context))))
                label += ' · r undefined' if score is None else f' · r={score:.3f}'
            axis.scatter(frame[x], frame[y], s=8, alpha=.5, label=label)
        axis.set(xlabel=xlabel, ylabel=ylabel, title=f'Highest-ranked measured DA cCREs (up to 1,000)\n{scope}')
        if len(results) <= 12:
            axis.legend(fontsize=8)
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
                ax.plot(*zip(*pairs), 'o-', label=label)
        ax.set(xlabel='Requested cCREs per direction', ylabel='Fraction correct among available',
               ylim=(-.05, 1.05), title={'up':'Upward', 'down':'Downward', 'combined':'Combined'}[direction])
        if ax.lines and len(results) <= 12:
            ax.legend(fontsize=8)
    save(fig, root, 'pt-direction.png')
