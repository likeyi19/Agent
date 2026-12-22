"""Descriptive decoder summaries. Both means refer to the same frozen cCRE order."""
import numpy as np
import pandas as pd


def verify_scale(data, provenance, saved, bindings):
    """Measured baseline and learned targets must use the same native IDF."""
    for key in ('frequency','vocabulary'):
        expected = bindings[key]['sha256']
        if saved.get(key+'_sha256',expected) != expected or data.uns.get(key+'_sha256',expected) != expected:
            raise ValueError('Prediction and training TF-IDF resources differ')
    comparable = 'frequency_sha256' in saved or 'frequency' in saved.get('resources', {})
    for metadata in (saved, provenance):
        if metadata.get('preparation') == 'ordered_native_tfidf':
            supplied = metadata.get('supplied_preprocessing_identity', {})
            if 'frequency_sha256' not in supplied:
                comparable = False
            elif supplied['frequency_sha256'] != bindings['frequency']['sha256']:
                raise ValueError('Measured changes require the native TF-IDF frequency identity')
    if not comparable:
        provenance['baseline_unavailable'] = 'missing_external_tfidf_frequency'
    return comparable


def extremes(axis, predicted, baseline, condition, context, cells, *, limit=5):
    if (len(axis) != len(predicted) or predicted.shape != baseline.shape or
            not np.isfinite(predicted).all() or not np.isfinite(baseline).all()):
        raise ValueError('Select finite TF-IDF means on the same decoder axis')
    delta = predicted - baseline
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


def overview(root, axis, rows, series, summaries, *, title):
    from .scientific_figures import panels, save
    pd.DataFrame(summaries).to_csv(root/'change-summary.tsv', sep='\t', index=False)
    columns = ['condition','context','input_cells','features','direction','rank','feature_index',
               'ccre','predicted_mean','measured_baseline_mean','predicted_change']
    pd.DataFrame(rows, columns=columns).to_csv(root/'largest-changes.tsv', sep='\t', index=False)
    indices = list(dict.fromkeys(row['feature_index'] for row in rows if row['rank'] <= 2))
    candidates = len(indices)
    if not indices:
        indices = list(range(min(2, len(axis))))
        title += ' · no nonzero changes'
    # Keep a compact preview. The exported tables retain every condition.
    indices = indices[:24]
    if len(summaries)>24:
        title += f' · first 24 of {len(summaries)} groups'
    series = series[:24]
    values = np.stack([np.asarray(vector)[indices] for _, vector in series])
    limit = abs(values).max() or 1.
    fig, (ax,) = panels(width=max(6, len(series)*.55+3), height=max(3.8, .28*len(indices)+2))
    image = ax.imshow(values.T, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(series)), [label for label, _ in series], rotation=45, ha='right')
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
    save(fig, root, 'response-overview.png')
