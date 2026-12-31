"""用已有交叉计数展示标签对应关系。"""

import numpy as np


def plot_label_flow(counts, *, source="Reference", target="Prediction", title=None, options=None):
    import plotly.graph_objects as go

    values = counts.to_numpy()
    rows, cols = np.nonzero(values)
    labels = [f"{source} · {key}" for key in counts.index] + [f"{target} · {key}" for key in counts.columns]
    trace = go.Sankey(
        node=dict(label=labels), link=dict(source=rows, target=cols + len(counts), value=values[rows, cols])
    )
    trace.update(options or {})
    return go.Figure(trace).update_layout(title=title)


def plot_label_overlap(counts, *, normalize="row", source=None, target=None, show_totals=True,
                       annot=None, cmap="Blues", figsize=None):
    """按交叉计数表原顺序展示两组标签，双向比例始终使用同一行列布局。"""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    import seaborn as sns

    rows, cols = counts.shape
    if not rows or not cols or normalize not in ("row", "column", "both", None):
        raise ValueError("Expected a nonempty count table and row, column, both or null.")
    values = counts.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Counts must be finite and nonnegative.")
    modes = ("row", "column") if normalize == "both" else (normalize,)
    if annot is None:
        annot = max(rows, cols) <= 12
    unit = .66 if annot else .32
    size = (len(modes) * (max(4, cols * unit) + 2), max(3, rows * unit) + 1.6)
    fig, axes = plt.subplots(1, len(modes), figsize=figsize or size, layout="constrained", squeeze=False)
    for ax, mode in zip(axes[0], modes):
        data, totals = values, None
        if mode:
            totals = values.sum(axis=1 if mode == "row" else 0, keepdims=True)
            data = values / np.where(totals > 0, totals, np.nan)

        def labels(index, axis):
            if not show_totals or mode != axis:
                return index
            return [f"{key} ({n:g})" for key, n in zip(index, totals.ravel())]

        text = annot
        if mode and annot:
            text = np.array([[f"{x:.1%}" if 0 < x < 1 else f"{x:.0%}" for x in row] for row in data])
            text[(data > 0) & (text == "0.0%")] = "<0.1%"
            text[(data < 1) & (text == "100.0%")] = ">99.9%"
        sns.heatmap(data, ax=ax, cmap=cmap, vmin=0, vmax=1 if mode else None, cbar=False,
                    xticklabels=labels(counts.columns, "column"), yticklabels=labels(counts.index, "row"),
                    annot=text, fmt="" if mode else "g", annot_kws={"fontsize": 9})
        ax.set(xlabel=target or counts.columns.name or "Target", ylabel=source or counts.index.name or "Source",
               title={"row": "Row %", "column": "Column %", None: "Count"}[mode])
        ax.tick_params(axis="y", labelrotation=0)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.colorbar(axes[0, 0].collections[0], ax=list(axes[0]), shrink=.8,
                 format=PercentFormatter(1) if normalize else None)
    return fig
