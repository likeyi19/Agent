"""Scientific figures from OSP decoder signals and the same encoder's CLS states."""
import numpy as np
from .scientific_figures import panels, save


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


def draw(root, projection, predicted, resting, truth, features, metrics):
    for values,title,label,name in [
            (predicted,'Predicted stimulation signal','Mean predicted TF-IDF','osp-signal.png'),
            (predicted-resting,'Predicted accessibility change','Predicted − resting mean TF-IDF','osp-change.png')]:
        fig,(ax,)=panels()
        ax.hist(values,bins=80,color='#267880')
        if name == 'osp-change.png':
            ax.axvline(0, linewidth=1, color='black')
        ax.set(title=title,xlabel=label,ylabel='cCREs')
        save(fig,root,name)
    if 'coordinates' in projection:
        fig,(ax,)=panels()
        states=np.asarray(projection['states'])
        for group,color in zip(dict.fromkeys(states),['#54749c','#cb7138','#398069']):
            points=projection['coordinates'][states==group]
            ax.scatter(*points.T,label=group,color=color,s=22,alpha=.85)
        ax.set(title='Joint cell-state UMAP',xlabel='UMAP 1',ylabel='UMAP 2')
        ax.legend(fontsize=9)
        save(fig,root,'osp-states.png')
    if truth is None:
        return
    comparisons=[('All cCREs',slice(None),'r2_all')]
    if 'r2_top1000' in metrics:
        comparisons.append(('Top 1,000 DA cCREs',features.loc[features.top1000,'feature_index'].to_numpy(),'r2_top1000'))
    fig,axes=panels(len(comparisons),width=4.4)
    for ax,(title,idx,key) in zip(axes,comparisons):
        ax.scatter(predicted[idx],truth[idx],s=4,alpha=.35,color='#336e90',rasterized=True)
        score=metrics[key]
        ax.set(title=title + (' · fitted R² undefined' if score is None else f' · fitted R² {score:.4g}'),
               xlabel='Predicted mean TF-IDF',ylabel='Observed stimulated mean TF-IDF')
    save(fig,root,'osp-fitting.png')
    direction=metrics['direction_accuracy']
    fig,(ax,)=panels()
    for side,color in [('up','#ae542d'),('down','#3e7298')]:
        pairs=sorted((int(n),v[side]) for n,v in direction.items() if side in v)
        if pairs:
            ax.plot(*zip(*pairs),marker='o',color=color,label=side.title())
    if ax.lines:
        ax.set(title='Direction of accessibility change',xlabel='Top N per direction',ylabel='Fraction correct',ylim=(-.05,1.05))
        ax.legend()
        save(fig,root,'osp-direction.png')
    if len(features):
        fig,(ax,)=panels()
        ax.scatter(features.observed_change,features.predicted_change,s=6,color='#336e90',alpha=.45)
        ax.axhline(0,color='gray',lw=.7);ax.axvline(0,color='gray',lw=.7)
        ax.set(title='Accessibility changes at selected DA cCREs',xlabel='Observed stimulated − resting TF-IDF',
               ylabel='Predicted stimulated − resting TF-IDF')
        save(fig,root,'osp-da-changes.png')
