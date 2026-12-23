"""Plot published measurements without fitting models or projecting cells."""

import numpy as np

from agent.tools.analysis.figure_fonts import save_figure, optional_plot


def umap_point_size(n_points: int) -> float:
    """Marker area in pt² for the whole projection, before splitting by color.

    Follow Scanpy's inverse-count scaling with a smaller area budget and
    bounds to keep sparse and dense plots legible.
    """
    if isinstance(n_points, bool) or not isinstance(n_points, int) or n_points <= 0:
        raise ValueError("UMAP point sizing requires a positive point count.")
    return max(0.4, min(12.0, 9000.0 / n_points))


def panels(n=1, *, height=4.1, width=5):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(width*n, height), layout='constrained')
    return fig, fig.subplots(1, n, squeeze=False)[0]


def save(fig, root, name):
    save_figure(fig, root/name, dpi=180, bbox_inches='tight', facecolor='white')


def composition(counts, title):
    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    fig, (ax, fraction) = panels(2, height=max(3.7, .36*len(counts)+1.6), width=4.1)
    for panel, values, label in [(ax, counts, 'Cells'), (fraction, counts/counts.sum(), 'Proportion of cells')]:
        values.plot.barh(ax=panel, color=['#287a82', '#cb7036'][:len(counts.columns)], legend=False, width=.8)
        panel.set_xlabel(label)
    if len(counts.columns)>1:
        ax.legend(fontsize=9)
    fraction.tick_params(axis='y', labelleft=False)
    fig.suptitle(title)
    return fig


def probability(path, slot, root, *, plot=True):
    import h5py
    from agent.tools.analysis.peak_h5ad import inspect, metadata_item
    from agent.tools.analysis.categorical import selected_observations

    with h5py.File(path) as handle:
        if slot is None:
            slots = [k for k in metadata_item(handle, 'obsm') if k.endswith('_class_probabilities')]
            if len(slots) != 1:
                raise ValueError('Select the exact probability matrix slot.')
            slot, = slots
        if '/' in slot:
            raise ValueError('Select an exact obsm slot.')
        key = 'obsm/' + slot
        inspect(handle, require_matrix=False, metadata_paths=(key,))
        data = handle[key]
        ids = selected_observations(handle, ()).index
        n = len(ids)
        if data.ndim != 2 or data.shape[0] != n or not data.shape[1] or not n:
            raise ValueError('Expected a probability row per cell.')
        maximum = np.empty(n)
        step = max(1, 500_000 // data.shape[1])
        for start in range(0, n, step):
            values = data[start:start+step]
            if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
                raise ValueError('Class probabilities must be finite and between zero and one.')
            maximum[start:start+step] = values.max(axis=1)
    import pandas as pd
    pd.DataFrame(dict(cell_id=ids, maximum_probability=maximum)).to_csv(root/'probability.tsv', sep='\t', index=False)
    if plot:
        with optional_plot(root):
            save(probability_histogram(maximum), root, 'probability.png')
    return dict(n_cells=n, probability_slot=slot, mean_maximum_probability=float(maximum.mean()))


def probability_histogram(maximum):
    fig, (ax,) = panels()
    ax.hist(maximum, bins=np.linspace(0,1,41), color='#287a82')
    ax.set(title='Maximum predicted class probability', xlabel='Model probability (uncalibrated)', ylabel='Cells')
    return fig


def imputation(measured, output, root, *, plot=True):
    """Two bounded passes for shared bins, including every implicit zero."""
    from scipy import sparse
    if output.shape[0] * output.shape[1] <= 500_000:
        output = output[:]

    def chunks():
        step = max(1, 500_000 // output.shape[1])
        for i in range(0, output.shape[0], step):
            yield tuple(b.toarray() if sparse.issparse(b) else np.asarray(b)
                        for b in (measured[i:i+step], output[i:i+step]))
    low, high = np.inf, -np.inf
    for blocks in chunks():
        low = min(low, *(float(b.min()) for b in blocks))
        high = max(high, *(float(b.max()) for b in blocks))
    bins = np.linspace(low-.5 if low==high else low, high+.5 if low==high else high, 81)
    counts = np.zeros((2,80), dtype='int64')
    for blocks in chunks():
        for i, block in enumerate(blocks):
            counts[i] += np.histogram(block,bins)[0]
    import pandas as pd
    pd.DataFrame(dict(left=bins[:-1], right=bins[1:], measured=counts[0], reconstructed=counts[1])).to_csv(
        root/'signal-distributions.tsv', sep='\t', index=False)
    if plot:
        with optional_plot(root):
            save(signal_histogram(counts, bins), root, 'signal-distributions.png')


def signal_histogram(counts, bins):
    fig, (ax,) = panels()
    for row,label,color in zip(counts,['Measured','Reconstructed'],['#287a82','#ae542d']):
        ax.stairs(row,bins,label=label,color=color,linewidth=1.8)
    ax.set(yscale='symlog',title='Measured and reconstructed accessibility',
           xlabel='Native TF-IDF', ylabel='Cell–cCRE observations (symlog)')
    ax.legend()
    return fig


def confusion(values, actual, inferred, *, normalized=False, query_role=None):
    title = 'Reference-normalized confusion matrix' if normalized else 'Classification confusion matrix'
    if query_role:
        rows, cols = values.any(axis=1), values.any(axis=0)
        actual, inferred = np.asarray(actual)[rows], np.asarray(inferred)[cols]
        if not normalized:
            title = f'{query_role.title()} query · {values.sum():,} evaluated cells · accuracy {values.trace()/values.sum():.1%}'
        values = values[np.ix_(rows, cols)]
    from matplotlib.ticker import MaxNLocator

    size = max(5, .38 * max(values.shape) + 2)
    fig, (ax,) = panels(width=size, height=size)
    limit = 1 if normalized else int(values.max())
    image = ax.imshow(values, cmap='Blues', interpolation='nearest', vmin=0, vmax=limit, aspect='auto')
    ax.set(xticks=range(len(inferred)), yticks=range(len(actual)), xticklabels=inferred, yticklabels=actual,
           xlabel='Predicted label', ylabel='Reference label', title=title)
    ax.tick_params(axis='x', labelrotation=90)
    bar = fig.colorbar(image, ax=ax, shrink=.75, label='Reference fraction' if normalized else 'Cells')
    if not normalized:
        bar.locator = MaxNLocator(integer=True)
        bar.update_ticks()
    if values.size <= 225:
        for row, column in zip(*np.nonzero(values)):
            value = values[row, column]
            ax.text(column, row, f'{value:.2f}' if normalized else str(value), ha='center', va='center',
                    color='white' if value > limit / 2 else '#17324a')
    return fig


def per_class_scores(per_class):
    fig, (ax,) = panels(width=6.4, height=max(3.5, .32 * len(per_class) + 1.5))
    per_class.set_index('label')[['precision', 'recall', 'f1']].plot.barh(
        ax=ax, color=['#327b83', '#c47842', '#635493'], width=.78)
    ax.set(xlim=(0, 1), xlabel='Score', ylabel=None, title='Per-class precision, recall and F1')
    ax.invert_yaxis()
    return fig


def correlation(values, title):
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
    ax.set_title(title + f'\n{len(valid):,} valid · {values.size-len(valid):,} undefined', pad=12)
    return fig


def metric_bars(axes, names, values, title, *, bounded=True):
    positions = np.arange(len(names))
    bars = axes.bar(positions, values, color=("#4c78a8", "#f58518", "#54a24b", "#b279a2"), width=0.68)
    axes.axhline(0.0, color="#333333", linewidth=0.8)
    if bounded:
        axes.set_ylim(-1.0, 1.0)
    axes.set_xticks(positions, names)
    axes.set_ylabel("Score")
    axes.set_title(title)
    axes.grid(axis="y", color="#dddddd", linewidth=0.6)
    axes.set_axisbelow(True)
    for bar, value in zip(bars, values, strict=True):
        offset = (0.035 if value >= 0 else -0.035) if bounded else 0
        vertical = "bottom" if value >= 0 else "top"
        axes.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + offset,
            f"{value:.3f}",
            ha="center",
            va=vertical,
            fontsize=8.0,
        )


def metric_rows(groups, metrics):
    rows = [(name, {key: values[key] for key in metrics if isinstance(values.get(key), (float, int))})
            for name, values in groups.items()]
    return [(name, row) for name, row in rows if row]


def metric_comparison(rows, *, bounded=True):
    from matplotlib.figure import Figure
    if not rows:
        return
    columns = min(2, len(rows))
    height = (len(rows) + columns - 1) // columns
    fig = Figure(figsize=(6 * columns, 3.6 * height), layout='constrained')
    for i, (name, row) in enumerate(rows, 1):
        metric_bars(fig.add_subplot(height, columns, i), tuple(row), tuple(row.values()), name, bounded=bounded)
    return fig


def read_plot_table(path, product=None):
    """Published tables have known columns. Keep the axis of a supplied table."""
    import pandas as pd
    axes = ('reference \\ prediction', 'reference')
    options = dict(sep='\t', float_precision='round_trip')
    if product is None:
        options = dict(sep=None, engine='python')
    elif product.endswith('-corr.tsv'):
        options.update(usecols=['pearson_r'])
    elif product == 'probability.tsv':
        options.update(usecols=['maximum_probability'])
    elif product == 'osp-means.tsv.gz':
        options.update(usecols=['predicted_mean', 'resting_mean', 'observed_mean'])
    elif product == 'da_ccres.tsv.gz':
        options.update(usecols=['feature_index', 'top1000'])
    elif product == 'pt-da.tsv.gz':
        options.update(usecols=['context', 'target_gene', 'top1000', 'predicted_mean', 'measured_mean',
                                'predicted_change', 'measured_change'])
    frame = pd.read_csv(path, **options, keep_default_na=False, na_values={'pearson_r': ['NA']},
        dtype=dict.fromkeys((*axes, 'label', 'context', 'target_gene', 'group', 'ccre'), str))
    if frame.columns[0] in axes:
        frame.set_index(frame.columns[0], inplace=True)
    return frame


def table_figure(view, frame, *, query_role=None, supplied=False, confusion_input=None):
    """A published product identifies its measure. Supplied columns must establish it."""
    from agent.orchestration.scientific_inputs import ScientificInputRequired, ScientificInputRequirement

    def require(message):
        raise ScientificInputRequired(ScientificInputRequirement('evaluation_table', 'source', messages=(message,)))

    if view in ('confusion', 'confusion-reference-normalized') and frame.index.name:
        normalized = view.endswith('normalized')
        values = frame.to_numpy()
        if supplied:
            if not values.size or values.dtype.kind not in 'ifu' or not np.isfinite(values).all() or values.min() < 0:
                require('Supply nonnegative confusion counts or reference fractions.')
            totals = values.sum(axis=1)
            can_be_fractions = confusion_input != 'counts' and np.all((totals == 0) | np.isclose(totals, 1))
            can_be_counts = confusion_input != 'fractions' and (
                values.dtype.kind in 'iu' or (values == np.floor(values)).all())
            if not can_be_counts and not can_be_fractions:
                require('Supply confusion counts or reference fractions consistent with the stated units.')
            if not normalized and can_be_fractions:
                if can_be_counts:
                    require('Does the supplied matrix contain cell counts or reference fractions?')
                require('Supply confusion counts. Reference fractions alone do not give cell totals.')
            if normalized and not can_be_fractions:
                from agent.tools.analysis.annotation_evaluation import reference_fractions
                values = reference_fractions(values)
        return confusion(values, frame.index, frame.columns, normalized=normalized, query_role=query_role)
    if view == 'per-class' and {'label', 'precision', 'recall', 'f1'} <= set(frame):
        return per_class_scores(frame)
    if view.endswith('-corr') and 'pearson_r' in frame:
        from agent.tools.analysis.prediction_evaluation import CORRELATION_TITLES
        if supplied:
            if ('cell_id' in frame) == ('ccre_id' in frame):
                require('Identify the Pearson axis with cell_id or ccre_id.')
            axis = 'feature' if 'ccre_id' in frame else 'cell-type' if 'reference_cell_type' in frame else 'cell'
            if view != axis + '-corr':
                require(f'This table contains {axis} correlations. Select the requested Pearson axis.')
        return correlation(frame.pearson_r.to_numpy(), CORRELATION_TITLES[view.replace('-', '_')])
    if view == 'probability' and 'maximum_probability' in frame:
        return probability_histogram(frame.maximum_probability)
    if view == 'signal-distributions' and {'left', 'right', 'measured', 'reconstructed'} <= set(frame):
        return signal_histogram((frame.measured, frame.reconstructed), np.r_[frame.left, frame.right.iloc[-1]])
    require('Select a table with the requested measurements and labeled axes.')


def evaluation_figure(view, primary, *tables, args):
    if view == 'clustering-metrics':
        return primary
    if view == 'composition':
        from agent.tools.analysis.annotation_evaluation import label_composition
        return label_composition(primary)
    if view == 'sankey':
        from agent.tools.analysis.categorical_flow import sankey_figure
        return sankey_figure(primary, classification=args['evaluation'] == 'classification')
    if view.startswith('response-'):
        from .response_summary import distribution, overview
        means = tables[0]
        if view == 'response-overview':
            return overview(means['axis'], tables[1].to_dict('records'), means['labels'], means['predicted_change'])
        change = view == 'response-change'
        return distribution(means['predicted_change' if change else 'predicted_mean'], means['labels'],
                            primary['context_column'], pt=primary['response_model'] == 'PT', change=change)
    if view.startswith('pt-'):
        from agent.tools.analysis.response_evaluation import pt_figure
        changes = tables[0] if tables else None
        if changes is not None and not primary['context_column']:
            changes['context'] = None
        return pt_figure(view + '.png', changes, primary['comparisons'], primary['context_column'])
    if view.startswith('osp-'):
        from .osp_figure import evaluation_figure
        return evaluation_figure(view + '.png', primary, *tables)
    if view == 'rdi-metrics':
        from agent.tools.analysis.integration_evaluation import METRICS
        return metric_comparison(metric_rows(primary['representations'], METRICS))
    if view == 'regulatory':
        if not tables:
            from agent.tools.analysis.sequence_prediction import metric_figure
            return metric_figure(primary['metrics'])
        from agent.tools.analysis.epizoo_sequence import track_figure, accessibility_figure
        table, = tables
        if 'evaluations' in primary:
            return accessibility_figure(table, primary['evaluations'][0])
        rows = [(group, x.position, x.observed, x.predicted) for group, x in table.groupby('group', sort=False)]
        return track_figure(rows, primary['chrom'])
    if view == 'distances':
        from .knockout_figures import distances
        import pandas as pd
        return distances(pd.DataFrame(primary['populations']), primary['scenarios'])
    return table_figure(view, primary, query_role=args.get('query_role'))
