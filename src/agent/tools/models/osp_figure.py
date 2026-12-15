"""Scientific figures from OSP decoder signals and the same encoder's CLS states."""
import numpy as np
from .scientific_figures import panels, save, umap_point_size


def state_projection(vectors, states, cell_ids, seed):
    import umap
    x = np.vstack(vectors)
    result = dict(states=states, cell_ids=cell_ids, random_state=seed, method='Joint UMAP')
    if len(x) < 3 or len(np.unique(x, axis=0)) < 2:
        result.update(method='Unavailable', reason='Joint UMAP needs at least three states and two distinct embeddings')
        return result
    neighbors = min(15, len(x) - 1)
    projection = umap.UMAP(n_neighbors=neighbors, init='random', random_state=seed, n_jobs=1)
    try:
        coords = projection.fit_transform(x)
        if not np.isfinite(coords).all():
            raise ValueError('Nonfinite UMAP coordinates')
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        result.update(method='Unavailable', reason=str(exc))
    else:
        result.update(coordinates=coords, n_neighbors=neighbors)
    return result


def draw_prediction(root, predicted, resting):
    for values,title,label,name in [
            (predicted,'Predicted stimulation signal','Mean predicted TF-IDF','osp-signal.png'),
            (None if resting is None else predicted-resting,'Predicted accessibility change','Predicted − resting mean TF-IDF','osp-change.png')]:
        if values is None:
            continue
        fig,(ax,)=panels()
        ax.hist(values,bins=80,color='#267880')
        if name == 'osp-change.png':
            ax.axvline(0, linewidth=1, color='black')
        ax.set(title=title,xlabel=label,ylabel='cCREs')
        save(fig,root,name)


def draw_states(root, projection):
    if 'coordinates' in projection:
        fig,(ax,)=panels()
        states=np.asarray(projection['states'])
        size = umap_point_size(len(states))
        for group,color in zip(dict.fromkeys(states),['#54749c','#cb7138','#398069']):
            points=projection['coordinates'][states==group]
            ax.scatter(*points.T,label=group,color=color,s=size,alpha=.85)
        ax.set(title=projection.get('title', 'Joint cell-state UMAP'),xlabel='UMAP 1',ylabel='UMAP 2')
        ax.legend(fontsize=9)
        save(fig,root,'osp-states.png')


def draw_evaluation(root, predicted, resting, truth, features, metrics):
    scopes = [('All cCREs', slice(None), 'all')]
    if 'r2_top1000' in metrics:
        scopes.append(('Top 1,000 measured DA cCREs', features.loc[features.top1000, 'feature_index'].to_numpy(), 'top1000'))
    for prefix, label, x, y, name in (
            ('r2_', 'mean TF-IDF', predicted, truth, 'osp-fitting.png'),
            ('change_r2_', 'mean ΔTF-IDF', predicted-resting, truth-resting, 'osp-change-fitting.png')):
        fig, axes = panels(len(scopes), width=5)
        for ax, (title, idx, key) in zip(axes, scopes):
            ax.scatter(x[idx], y[idx], s=4, alpha=.35, color='#336e90', rasterized=True)
            score = metrics[prefix + key]
            ax.set(title=title + ('\nFitted R² undefined' if score is None else f'\nFitted R² {score:.4g}'),
                   xlabel='Predicted ' + label, ylabel='Observed ' + label)
        save(fig, root, name)
    direction = metrics['direction_accuracy']
    fig, (ax,) = panels()
    for side, color in [('up', '#ae542d'), ('down', '#3e7298'), ('combined', '#267880')]:
        pairs = [(int(n), v[side]) for n, v in direction.items() if v[side] is not None]
        if pairs:
            ax.plot(*zip(*pairs), marker='o', color=color, label=side.title())
    if ax.lines:
        ax.set(title='Direction of accessibility change', xlabel='Requested cCREs per direction',
               ylabel='Fraction correct among available', ylim=(-.05, 1.05))
        ax.legend()
        save(fig, root, 'osp-direction.png')
