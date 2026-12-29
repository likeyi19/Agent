"""使用已有交叉计数绘制标签流向。"""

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
