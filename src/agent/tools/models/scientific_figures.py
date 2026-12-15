"""Plot published measurements without fitting models or projecting cells."""

import numpy as np
from matplotlib.figure import Figure

from agent.tools.analysis.figure_fonts import save_figure


def umap_point_size(n_points: int) -> float:
    """Marker area in pt² for the whole projection, before splitting by color.

    Follow Scanpy's inverse-count scaling with a smaller area budget and
    bounds to keep sparse and dense plots legible.
    """
    if isinstance(n_points, bool) or not isinstance(n_points, int) or n_points <= 0:
        raise ValueError("UMAP point sizing requires a positive point count.")
    return max(0.4, min(12.0, 9000.0 / n_points))


def panels(n=1, *, height=4.1, width=5):
    fig = Figure(figsize=(width*n, height), layout='constrained')
    return fig, fig.subplots(1, n, squeeze=False)[0]


def save(fig, root, name):
    save_figure(fig, root/name, dpi=180, bbox_inches='tight', facecolor='white')


def composition(groups, root, name, title):
    import pandas as pd
    counts = pd.DataFrame({group: pd.Series(labels).value_counts() for group, labels in groups.items()}).fillna(0)
    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    fig, (ax, fraction) = panels(2, height=max(3.7, .36*len(counts)+1.6), width=4.1)
    for panel, values, label in [(ax, counts, 'Cells'), (fraction, counts/counts.sum(), 'Proportion of cells')]:
        values.plot.barh(ax=panel, color=['#287a82', '#cb7036'][:len(groups)], legend=False, width=.8)
        panel.set_xlabel(label)
    if len(groups)>1:
        ax.legend(fontsize=9)
    fraction.tick_params(axis='y', labelleft=False)
    fig.suptitle(title)
    save(fig, root, name)


def classification(data, method, root):
    groups = {'Original':data.obs[method+'_predicted_cell_type']}
    if method+'_filtered_cell_type' in data.obs:
        groups['Rare-filtered'] = data.obs[method+'_filtered_cell_type']
    composition(groups, root, 'composition.png', 'Predicted cell types')
    fig, (ax,) = panels()
    ax.hist(np.asarray(data.obsm[method+'_class_probabilities']).max(axis=1),
            bins=np.linspace(0,1,41), color='#287a82')
    ax.set(title='Maximum predicted class probability', xlabel='Model probability (uncalibrated)', ylabel='Cells')
    save(fig, root, 'probability.png')
    if 'X_umap' in data.obsm:
        xy=np.asarray(data.obsm['X_umap'])
        if xy.shape==(data.n_obs,2) and np.isfinite(xy).all():
            from agent.report.annotation_visualization import label_umap
            fig=Figure(figsize=(7,5))
            labels=list(groups.values())[-1].tolist()
            label_umap(fig,xy,labels,labels,'Predicted cell types on input UMAP')
            save(fig,root,'classification-umap.png')


def imputation(data, indices, output, root):
    """Two bounded passes over the delivered columns; include every implicit zero."""
    from scipy import sparse
    def chunks():
        # Bound the source row slice as well as the delivered decoder slice.
        # An explicit one-cCRE request may still have a million-column input.
        rows = max(1, 500_000 // max(data.X.shape[1], len(indices)))
        for i in range(0, output.shape[0], rows):
            block = data.X[i:i+rows][:, indices]
            yield (block.toarray() if sparse.issparse(block) else np.asarray(block)), output[i:i+rows]
    low, high = np.inf, -np.inf
    for blocks in chunks():
        low = min(low, *(float(b.min()) for b in blocks))
        high = max(high, *(float(b.max()) for b in blocks))
    bins = np.linspace(low-.5 if low==high else low, high+.5 if low==high else high, 81)
    counts = np.zeros((2,80), dtype='int64')
    for blocks in chunks():
        for i, block in enumerate(blocks):
            counts[i] += np.histogram(block,bins)[0]
    fig, (ax,) = panels()
    for row,label,color in zip(counts,['Measured','Reconstructed'],['#287a82','#ae542d']):
        ax.stairs(row,bins,label=label,color=color,linewidth=1.8)
    ax.set(yscale='symlog',title='Measured and reconstructed accessibility',
           xlabel='Native TF-IDF', ylabel='Cell–cCRE observations (symlog)')
    ax.legend()
    save(fig,root,'signal-distributions.png')


def confusion(truth, predictions, root, *, name='confusion.png', transfer_title=None, effective_k=None):
    from sklearn.metrics import confusion_matrix
    labels=sorted(set(truth)|set(predictions))
    size=max(4.8,.36*len(labels)+2)
    fig,(ax,)=panels(width=size,height=size)
    counts = confusion_matrix(truth, predictions, labels=labels)
    if transfer_title:
        actual, inferred = sorted(set(truth)), sorted(set(predictions))
        positions = {label: i for i, label in enumerate(labels)}
        counts = counts[np.ix_([positions[v] for v in actual], [positions[v] for v in inferred])]
        image = ax.imshow(counts, cmap='Blues', interpolation='nearest', vmin=0, aspect='auto')
        if counts.size <= 200:
            for i,j in zip(*np.nonzero(counts)):
                ax.text(j,i,str(counts[i,j]),ha='center',va='center',
                        color='white' if counts[i,j] > counts.max()/2 else '#17324a')
        accuracy = np.mean(np.asarray(truth) == np.asarray(predictions))
        ax.set_title(f'{transfer_title}\n{len(truth):,} evaluated cells  ·  K = {effective_k}  ·  accuracy {accuracy:.1%}')
        ylabel = 'Observed query annotation'
    else:
        image = ax.imshow(counts, cmap='Blues', interpolation='nearest')
        actual = inferred = labels
        ax.set_title('Classification confusion matrix')
        ylabel = 'Reference label'
    ax.set(xticks=range(len(inferred)),yticks=range(len(actual)),xticklabels=inferred,yticklabels=actual,
           xlabel='Predicted label',ylabel=ylabel)
    ax.tick_params(axis='x',labelrotation=90)
    bar = fig.colorbar(image,ax=ax,label='Cells',shrink=.75)
    if transfer_title:
        from matplotlib.ticker import MaxNLocator
        bar.locator = MaxNLocator(integer=True)
        bar.update_ticks()
    save(fig,root,name)


def classification_evaluation(counts, normalized, per_class, root):
    from matplotlib.ticker import MaxNLocator

    names = per_class.label.tolist()
    size = max(5, .38 * len(names) + 2)
    for values, is_normalized, filename in ((counts, False, 'confusion.png'),
            (normalized, True, 'confusion-reference-normalized.png')):
        fig, (ax,) = panels(width=size, height=size)
        limit = 1 if is_normalized else int(counts.max())
        image = ax.imshow(values, cmap='Blues', interpolation='nearest', vmin=0, vmax=limit)
        ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
               xlabel='Predicted label', ylabel='Reference label',
               title='Reference-normalized confusion matrix' if is_normalized else 'Classification confusion matrix')
        ax.tick_params(axis='x', labelrotation=90)
        bar = fig.colorbar(image, ax=ax, shrink=.75, label='Reference fraction' if is_normalized else 'Cells')
        if not is_normalized:
            bar.locator = MaxNLocator(integer=True)
            bar.update_ticks()
        if values.size <= 225:
            for row, column in zip(*np.nonzero(values)):
                value = values[row, column]
                ax.text(column, row, f'{value:.2f}' if is_normalized else str(value), ha='center', va='center',
                        color='white' if value > limit / 2 else '#17324a')
        save(fig, root, filename)
    fig, (ax,) = panels(width=6.4, height=max(3.5, .32 * len(names) + 1.5))
    per_class.set_index('label')[['precision', 'recall', 'f1']].plot.barh(
        ax=ax, color=['#327b83', '#c47842', '#635493'], width=.78)
    ax.set(xlim=(0, 1), xlabel='Score', ylabel=None, title='Per-class precision, recall and F1')
    ax.invert_yaxis()
    save(fig, root, 'per-class.png')


def correlations(metrics, root, titles):
    for metric, values in metrics.items():
        fig, (ax,) = panels(width=5.4, height=4.5)
        valid = values[np.isfinite(values)]
        if valid.size > 1 and np.ptp(valid) > 0:
            shape = ax.violinplot(valid, positions=[1], widths=.72, points=160)
            for body in shape['bodies']:
                body.set(facecolor='#287a82', edgecolor='#245a60', alpha=.55)
            ax.boxplot(valid, positions=[1], widths=.14, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor='white', edgecolor='#17324a'),
                       medianprops=dict(color='#17324a', linewidth=1.5))
        elif valid.size:
            ax.scatter([1], [valid[0]], color='#287a82', s=42)
        else:
            ax.text(.5, .5, 'No defined correlations', transform=ax.transAxes, ha='center')
        ax.set(xlim=(.5, 1.5), xticks=[], ylim=(-1.02, 1.02),
               yticks=np.linspace(-1, 1, 5), ylabel='Pearson r')
        ax.grid(axis='y', alpha=.22)
        ax.set_title(titles[metric] + f'\n{len(valid):,} valid · {values.size-len(valid):,} undefined', pad=12)
        for suffix in ('.png', '.svg'):
            save(fig, root, metric.replace('_', '-') + suffix)
