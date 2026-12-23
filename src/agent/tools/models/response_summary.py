"""Descriptive decoder summaries. Both means refer to the same frozen cCRE order."""
import numpy as np
import pandas as pd


def verify_scale(data, provenance, saved, bindings):
    """Measured baseline and learned targets must use the same native IDF."""
    from agent.tools.analysis.model_inputs import preprocessing_identity, matching_preprocessing_files
    pins = preprocessing_identity(saved, data.uns)
    if not matching_preprocessing_files(pins, bindings):
        raise ValueError('Prediction and training TF-IDF resources differ')
    comparable = 'frequency_sha256' in preprocessing_identity(saved)
    for metadata in (saved, provenance):
        if metadata.get('preparation') == 'ordered_native_tfidf':
            supplied = preprocessing_identity(metadata.get('supplied_preprocessing_identity', {}))
            if 'frequency_sha256' not in supplied:
                comparable = False
            elif supplied['frequency_sha256'] != bindings['frequency']['sha256']:
                raise ValueError('Measured changes require the native TF-IDF frequency identity')
    if not comparable:
        provenance['baseline_unavailable'] = 'missing_external_tfidf_frequency'
    return comparable


def extremes(axis, predicted, baseline, delta, condition, context, cells, *, limit=5):
    if (len(axis) != len(predicted) or predicted.shape != delta.shape or
            not np.isfinite(predicted).all() or not np.isfinite(delta).all()):
        raise ValueError('Select finite TF-IDF means on the same decoder axis')
    rows = []
    for direction, sign in [('positive', 1), ('negative', -1)]:
        # Stable decoder order for ties, with linear scratch space for one condition.
        order = np.argsort(-sign * delta, kind='stable')[:limit]
        for rank, i in enumerate(order, 1):
            if sign * delta[i] <= 0:
                break
            rows.append(dict(condition=condition, context=context, input_cells=cells, features=len(axis),
                direction=direction, rank=rank, feature_index=int(i), ccre=axis[i], predicted_mean=predicted[i],
                measured_baseline_mean=baseline[i], predicted_change=delta[i]))
    return rows


def describe_change(condition, context, count, delta):
    return dict(condition=condition, context=context, input_cells=count, features=len(delta),
                positive=int((delta > 0).sum()), negative=int((delta < 0).sum()), zero=int((delta == 0).sum()),
                mean_change=delta.mean(), minimum_change=delta.min(), maximum_change=delta.max())


def overview(axis, rows, labels, values):
    from .scientific_figures import panels
    title = f'Predicted changes from controls · {len(labels)} groups'
    indices = list(dict.fromkeys(row['feature_index'] for row in rows if row['rank'] <= 2))
    candidates = len(indices)
    if not indices:
        indices = list(range(min(2, len(axis))))
        title += ' · no nonzero changes'
    # Keep a compact preview. The exported tables retain every condition.
    indices = indices[:24]
    if len(labels) > 24:
        title += f' · first 24 of {len(labels)} groups'
    labels = labels[:24]
    values = values[:24, indices]
    limit = abs(values).max() or 1.
    fig, (ax,) = panels(width=max(6, len(labels)*.55+3), height=max(3.8, .28*len(indices)+2))
    image = ax.imshow(values.T, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
    ax.set_yticks(range(len(indices)), [axis[i] for i in indices], fontsize=8)
    count = len(indices)
    features = 'cCRE' if count == 1 else 'cCREs'
    if candidates:
        shown = f'First {count} of {candidates}' if count < candidates else str(count)
        subtitle = f'{shown} distinct {features} · top two per sign in condition order'
    else:
        subtitle = f'First {count} {features} in decoder order'
    ax.set_title(title + '\n' + subtitle)
    fig.colorbar(image, ax=ax, label='Predicted − measured baseline mean TF-IDF')
    return fig


def distribution(values, labels, context, *, pt, change):
    if not pt:
        from .osp_figure import prediction_figure
        return prediction_figure(values[0], change)
    from .scientific_figures import panels
    title = 'Predicted change from measured Query controls' if change else 'Predicted mean accessibility'
    edges = np.histogram_bin_edges([values.min(), values.max()], bins=60)
    fig, (ax,) = panels()
    for label, row in zip(labels, values):
        ax.stairs(np.histogram(row, bins=edges)[0], edges, label=label)
    scope = f'grouped by {context}' if context else 'pooled'
    ax.set(title=f'{title}\nMeasured Query controls · {scope}', xlabel='Native TF-IDF',
           ylabel='cCREs', xlim=(edges[0], edges[-1]))
    ax.legend(loc='center left', bbox_to_anchor=(1, .5), fontsize=8)
    return fig


def read_means(path, summary, views):
    # Stream requested columns in the published group and decoder order.
    import tempfile
    columns = []
    if 'response-signal' in views:
        columns.append('predicted_mean')
    if 'response-change' in views or 'response-overview' in views:
        columns.append('predicted_change')
    fields = [*columns, 'target_gene', 'context']
    if 'response-overview' in views:
        fields.append('ccre')
    size = summary['n_features']
    labels, axis = [], None
    with tempfile.TemporaryFile() as scratch, pd.read_csv(path, sep='\t', chunksize=size, usecols=fields.__contains__,
            dtype={'ccre':str, 'target_gene':str, 'context':str}, keep_default_na=False, float_precision='round_trip') as groups:
        for frame in groups:
            if axis is None and 'ccre' in frame:
                axis = frame.ccre.to_numpy()
            row = frame.iloc[0]
            target = row.get('target_gene', 'Stimulated')
            labels.append(f'{target} ({row.context})' if summary['context_column'] else target)
            for column in columns:
                frame[column].to_numpy(dtype='f8').tofile(scratch)
        means = np.memmap(scratch, mode='r', dtype='f8', shape=(len(labels), len(columns), size))
    return dict(zip(columns, means.transpose(1, 0, 2)), labels=labels, axis=axis)


def response_rows(prediction):
    pt = prediction.uns.get('matrix_semantics') == 'pt_predicted_tfidf'
    if not pt and prediction.uns.get('matrix_semantics') != 'osp_predicted_tfidf':
        raise ValueError('Select PT or OSP response predictions.')
    info = prediction.uns.get('pt_prediction' if pt else 'osp_prediction', {})
    obs = prediction.obs
    cells = obs.query_cell_id.to_numpy() if pt else obs.index.to_numpy()
    targets = obs.target_gene.to_numpy() if pt else np.full(len(obs), info.get('query_stimulated_label', 'Stimulated'))
    if (not len(obs) or not pd.MultiIndex.from_arrays([cells, targets]).is_unique
            or any(not isinstance(v, str) or not v.strip() for values in (cells, targets) for v in values)):
        raise ValueError('Expected distinct source cell and condition pairs.')
    return pt, info, cells, targets


def summarize(prediction, reference, args, root, preparation):
    """Summarize fixed decoder rows. Changes require corresponding input measurements."""
    import gzip
    import tempfile
    from contextlib import nullcontext
    from agent.tools.analysis.model_inputs import same_scale
    from agent.tools.analysis.categorical import matching_positions
    from agent.tools.analysis.perturbation_panel import context_labels
    from agent.tools.analysis.response_evaluation import _mean_signal
    from agent.tools.analysis.figure_fonts import optional_plot

    pt, info, cells, targets = response_rows(prediction)
    cells = pd.Index(cells)
    context = args.get('context_column', info.get('context_column')) if pt else None
    obs, axis = prediction.obs, prediction.var_names
    if not len(axis) or not axis.is_unique or not all(axis):
        raise ValueError('Expected predictions on a distinct decoder axis.')
    groups = context_labels(obs, context) if context else np.full(len(obs), 'pooled')
    if reference is not None:
        if info.get('baseline_unavailable') or not same_scale(prediction.uns if pt else info, reference.uns):
            raise ValueError('Changes require matching native TF-IDF identities.')
        cols = matching_positions(axis, reference.var_names, axis='feature')
        original = info.get('source_sha256') == preparation['source_sha256']
        field = args.get('reference_label')
        if original and not field and info.get('condition_column') in reference.obs:
            field = info['condition_column']
        control = args.get('control_label') or (info.get('control_label' if pt else 'query_resting_label') if original else None)
        if ((not field and (not original or args.get('control_label')))
                or (field and (not control or field not in reference.obs))):
            raise ValueError('Identify the corresponding measured controls.')
    summary = dict(response_model='PT' if pt else 'OSP', n_cells=len(obs), n_features=len(axis),
                   context_column=context, measured_baseline=reference is not None)
    largest, summaries, labels = [], [], []
    grouped = obs.groupby([groups, targets], sort=False, observed=True).indices
    plot = args.get('plot', True)
    stream = gzip.open(root/('changes.tsv.gz' if reference is not None else 'means.tsv.gz'), 'wt', compresslevel=4)
    storage = tempfile.TemporaryFile(dir=root) if plot and len(grouped) > 1 else nullcontext()
    with storage as scratch, stream as table:
        # File-backed per-group means allow common histogram edges without loading the panel.
        shape = (len(grouped) if plot else 1, 2 if reference is not None else 1, len(axis))
        means = np.memmap(scratch, mode='w+', dtype='f8', shape=shape) if scratch else np.empty(shape)
        for i, ((group, target), rows) in enumerate(grouped.items()):
            batch = means[i if plot else 0]
            mean = batch[0]
            mean[:] = _mean_signal(prediction, rows)
            if plot:
                labels.append(f'{target} ({group})' if context else target)
            fields = {}
            if pt:
                fields['target_gene'] = target
                if 'target_hgnc_id' in obs:
                    fields['target_hgnc_id'], = obs.target_hgnc_id.iloc[rows].unique()
                fields.update(context_column=context, context=group, query_controls=len(rows))
            fields.update(ccre=axis, predicted_mean=mean)
            if reference is None:
                pd.DataFrame(fields).to_csv(table, sep='\t', index=False, header=i == 0)
                continue
            ids = cells[rows]
            if i == 0 or group != previous:
                positions = matching_positions(ids, reference.obs_names)
                measured = reference.obs.iloc[positions]
                if field and not measured[field].eq(control).fillna(False).all():
                    raise ValueError('Selected input cells differ from the measured controls.')
                if context and not np.all(context_labels(measured, context) == group):
                    raise ValueError('Measured and predicted contexts differ.')
                baseline = _mean_signal(reference, np.sort(positions), measured_columns=cols)
                previous, shared = group, ids
            elif len(ids) != len(shared):
                raise ValueError('PT conditions must share input controls.')
            else:
                matching_positions(ids, shared, source='Shared PT controls')
            delta = batch[1]
            np.subtract(mean, baseline, out=delta)
            largest.extend(extremes(axis, mean, baseline, delta, target, group, len(rows)))
            summaries.append(describe_change(target, group, len(rows), delta))
            fields['measured_control_mean' if pt else 'measured_resting_mean'] = baseline
            pd.DataFrame(dict(fields, predicted_change=delta)).to_csv(table, sep='\t', index=False, header=i == 0)
        if reference is not None:
            pd.DataFrame(summaries).to_csv(root/'change-summary.tsv', sep='\t', index=False)
            columns = ['condition','context','input_cells','features','direction','rank','feature_index',
                       'ccre','predicted_mean','measured_baseline_mean','predicted_change']
            pd.DataFrame(largest, columns=columns).to_csv(root/'largest-changes.tsv', sep='\t', index=False)
            summary['reference_preparation'] = preparation
        if plot:
            from .scientific_figures import save
            if reference is not None:
                with optional_plot(root):
                    save(overview(np.asarray(axis), largest, labels, means[:, 1]), root, 'response-overview.png')
            for key, values in zip(('signal', 'change'), means.transpose(1, 0, 2)):
                with optional_plot(root):
                    fig = distribution(values, labels, context, pt=pt, change=key == 'change')
                    save(fig, root, f"{summary['response_model'].lower()}-{key}.png")
    return summary
