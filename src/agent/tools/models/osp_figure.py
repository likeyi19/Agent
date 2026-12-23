"""Scientific figures from OSP decoder signals and measured outcomes."""
import numpy as np
from .scientific_figures import panels, save


def prediction_figure(values, change):
    fig, (ax,) = panels()
    ax.hist(values, bins=80, color='#267880')
    if change:
        ax.axvline(0, linewidth=1, color='black')
        ax.set(title='Predicted accessibility change', xlabel='Predicted − resting mean TF-IDF')
    else:
        ax.set(title='Predicted stimulation signal', xlabel='Mean predicted TF-IDF')
    ax.set_ylabel('cCREs')
    return fig


def draw_evaluation(root, metrics, means, features):
    for name in ('osp-fitting.png', 'osp-change-fitting.png', 'osp-direction.png'):
        figure = evaluation_figure(name, metrics, means, features)
        if figure is not None:
            save(figure, root, name)


def evaluation_figure(name, metrics, means=None, features=None):
    if name == 'osp-direction.png':
        return direction_figure(metrics['direction_accuracy'])
    predicted, resting, truth = (means[k].to_numpy() for k in ('predicted_mean', 'resting_mean', 'observed_mean'))
    scopes = [('All cCREs', slice(None), 'all')]
    if 'r2_top1000' in metrics:
        scopes.append(('Top 1,000 measured DA cCREs', features.loc[features.top1000, 'feature_index'].to_numpy(), 'top1000'))
    if name == 'osp-fitting.png':
        prefix, label, x, y = 'r2_', 'mean TF-IDF', predicted, truth
    else:
        prefix, label, x, y = 'change_r2_', 'mean ΔTF-IDF', predicted-resting, truth-resting
    fig, axes = panels(len(scopes), width=5)
    for ax, (title, idx, key) in zip(axes, scopes):
        ax.scatter(x[idx], y[idx], s=4, alpha=.35, color='#336e90', rasterized=True)
        score = metrics[prefix + key]
        ax.set(title=title + ('\nFitted R² undefined' if score is None else f'\nFitted R² {score:.4g}'),
               xlabel='Predicted ' + label, ylabel='Observed ' + label)
    return fig


def direction_figure(direction):
    fig, (ax,) = panels()
    for side, color in [('up', '#ae542d'), ('down', '#3e7298'), ('combined', '#267880')]:
        pairs = sorted((int(n), v[side]) for n, v in direction.items() if v[side] is not None)
        if pairs:
            ax.plot(*zip(*pairs), marker='o', color=color, label=side.title())
    if ax.lines:
        ax.set(title='Direction of accessibility change', xlabel='Requested cCREs per direction',
               ylabel='Fraction correct among available', ylim=(-.05, 1.05))
        ax.legend()
        return fig
