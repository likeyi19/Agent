"""Views of paired edits and their shared synthetic reference coordinates."""

import json
import textwrap

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .scientific_figures import panels, save

TARGET = '#167976'
CONTROL = '#b6602c'
BASE = '#465871'


def _label(row):
    name, repeat = row['scenario'], row['random_repeat']
    scenario_type = row.get('scenario_type')
    if scenario_type == 'single' or (scenario_type is None and name in row['targets']):
        name = 'Single · ' + name
    elif scenario_type == 'joint' or (scenario_type is None and name == 'joint'):
        name = 'Joint · ' + str(len(row['targets'])) + ' cCREs'
    else:
        name = 'Custom · ' + name
    return textwrap.fill(name, 36) + (f'\nRandom control {repeat}' if repeat else '')


def _axes(ax, labels):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', alpha=0.16)
    ax.set_axisbelow(True)


def coverage(frame, n_cells, group, root):
    has_group = bool(group and any(json.loads(v) for v in frame.group_accessibility_json))
    fig, axes = panels(2 if has_group else 1, width=5.2, height=max(3.3, 0.47 * len(frame) + 2.1))
    ax = axes[0]
    y = np.arange(len(frame))
    ax.barh(y, frame.accessible_cells / n_cells, height=0.62, color='#c8ddda', label='Measured accessibility')
    ax.barh(y, frame.effective_cells / n_cells, height=0.28, color=TARGET, label='In effective sentence')
    _axes(ax, frame.target)
    ax.set(
        xlim=(0, 1.02), xlabel=f'Fraction of {n_cells} Query cells', title='Observed and model-visible cCREs'
    )
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.20), frameon=False)
    if has_group:
        group_ax = axes[1]
        groups = list(dict.fromkeys(k for v in frame.group_accessibility_json for k in json.loads(v)))
        points = [
            (groups.index(k), i, rec)
            for i, v in enumerate(frame.group_accessibility_json)
            for k, rec in json.loads(v).items()
        ]
        # Area encodes fraction and color encodes the mean measured value.
        dots = group_ax.scatter(
            [x for x, y, r in points],
            [y for x, y, r in points],
            s=[190 * r['accessible_fraction'] for x, y, r in points],
            c=[r['mean'] for x, y, r in points],
            cmap='viridis',
            vmin=0,
        )
        group_ax.set(
            xticks=range(len(groups)),
            xticklabels=groups,
            yticks=y,
            yticklabels=[],
            ylim=ax.get_ylim(),
            title='Accessibility by ' + group,
        )
        group_ax.tick_params(axis='x', labelrotation=25)
        fig.colorbar(dots, ax=group_ax, label='Mean accessibility', shrink=0.7)
        group_ax.legend(
            [
                Line2D([], [], linestyle='', marker='o', color=BASE, markersize=np.sqrt(190 * f))
                for f in (0.1, 0.5, 1)
            ],
            ['10%', '50%', '100%'],
            title='Accessible fraction',
            loc='upper center',
            bbox_to_anchor=(0.5, -0.2),
            ncols=3,
            frameon=False,
            fontsize=8,
        )
    save(fig, root, 'coverage.png')


def _distribution(ax, values, y, color):
    # Empirical range, interquartile range and median. Identical observations remain visible.
    low, q1, median, q3, high = np.percentile(values, [0, 25, 50, 75, 100])
    ax.plot([low, high], [y, y], color=color, lw=1.2)
    ax.plot([q1, q3], [y, y], color=color, lw=5, solid_capstyle='butt')
    ax.scatter([median], [y], s=27, c=color, edgecolor='white', linewidth=0.6, zorder=3)


def effects(cells, labels, root):
    fig, (all_ax, affected_ax) = panels(2, width=4.7, height=max(3.8, 0.58 * len(labels) + 2))
    for i, label in enumerate(labels):
        rows = cells[cells.embedding == label['embedding']]
        affected = rows[rows.actual_deletions > 0]
        color = CONTROL if label['random_repeat'] else TARGET
        _distribution(all_ax, rows.euclidean, i, color)
        if len(affected):
            _distribution(affected_ax, affected.euclidean, i, color)
        else:
            affected_ax.text(
                0.03,
                i,
                'No deletions',
                va='center',
                transform=affected_ax.get_yaxis_transform(),
                color=BASE,
                fontsize=9,
            )
    for ax, title in [(all_ax, 'All Query cells'), (affected_ax, 'Cells with token deletions')]:
        _axes(ax, [_label(label) for label in labels] if ax is all_ax else [''] * len(labels))
        ax.set(title=title, xlabel='Euclidean CLS displacement')
        ax.set_xlim(
            left=-0.025 * max(float(cells.euclidean.max()), 0.01),
            right=max(0.01, 1.05 * float(cells.euclidean.max())),
        )
    fig.suptitle('Paired embedding effects\nRange, interquartile range and median')
    save(fig, root, 'effects.png')


def fit_projection(ref):
    from sklearn.decomposition import PCA

    values = ref.obsm['X_reference']
    if min(values.shape) < 2 or np.all(values == values[0]):
        return False
    model = PCA(n_components=2, svd_solver='full').fit(values)
    ref.uns['reference_pca_mean'] = model.mean_
    ref.uns['reference_pca_components'] = model.components_
    ref.obsm['X_reference_pca'] = model.transform(values)
    return True


def projection_available(ref):
    if 'reference_pca_components' in ref.uns:
        return True
    # Older accepted references saved coordinates only. Recover their reference-only PCA
    # and use it only when it reproduces the displayed axes.
    if 'X_reference_pca' not in ref.obsm:
        return False
    old = ref.obsm['X_reference_pca'].copy()
    return fit_projection(ref) and np.allclose(old, ref.obsm['X_reference_pca'], rtol=2e-4, atol=2e-4)


def _reference_cloud(ax, xy, fraction):
    return ax.scatter(*xy.T, c=fraction, cmap='viridis', vmin=0, vmax=1, s=25, alpha=0.77, linewidths=0)


def reference(ref, a, b, root):
    fig, (ax,) = panels(width=6.2, height=4.3)
    dots = _reference_cloud(ax, ref.obsm['X_reference_pca'], ref.obs.requested)
    ax.set(xlabel='Reference PC 1', ylabel='Reference PC 2', title='Continuous synthetic reference')
    fig.colorbar(dots, ax=ax, label=f'Requested State B fraction\n0 = {a}    1 = {b}')
    save(fig, root, 'reference.png')


def shifts(frame, labels, a, b, root):
    fig, (ax,) = panels(width=6.5, height=max(3.7, 0.58 * len(labels) + 2))
    ax.axvline(0, color='#535860', lw=1, ls='--')
    for i, label in enumerate(labels):
        values = frame.loc[
            (frame.scenario == label['scenario']) & (frame.random_repeat == label['random_repeat']), 'change'
        ]
        _distribution(ax, values, i, CONTROL if label['random_repeat'] else TARGET)
    _axes(ax, [_label(label) for label in labels])
    ax.set(
        title='Change in neighbor-based state score\nRange, interquartile range and median',
        xlabel=f'After − before (State B fraction)\n← {a}                          {b} →',
    )
    extent = max(0.001, float(frame.change.abs().max()) * 1.08)
    ax.set_xlim(-extent, extent)
    save(fig, root, 'shift.png')


def displacement(ref, inputs, labels, a, b, root):
    import pandas as pd

    def project(values):
        return (values - ref.uns['reference_pca_mean']) @ ref.uns['reference_pca_components'].T

    original = project(inputs['X_original'])
    reference_xy = ref.obsm['X_reference_pca']
    cols = min(2, len(labels))
    rows = (len(labels) + cols - 1) // cols
    fig = Figure(figsize=(4.4 * cols + 1.1, 3.4 * rows + 1.15), layout='constrained')
    axes = fig.subplots(rows, cols, squeeze=False, sharex=True, sharey=True).ravel()
    for ax, label in zip(axes, labels):
        dots = _reference_cloud(ax, reference_xy, ref.obs.requested)
        after = project(inputs[label['embedding']])
        xy, delta = original, after - original
        if len(xy) > 150:
            # Display mean start and mean paired vector within occupied spatial bins.
            bins = np.minimum(11, ((xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1e-12) * 12).astype(int))
            means = (
                pd.DataFrame(np.column_stack((xy, delta))).groupby([bins[:, 0], bins[:, 1]]).mean().to_numpy()
            )
            xy, delta = means[:, :2], means[:, 2:]
        color = CONTROL if label['random_repeat'] else '#9a214d'
        ax.scatter(*xy.T, s=17, facecolors='none', edgecolors=BASE, linewidths=0.7)
        moved = np.any(delta != 0, axis=1)
        if moved.any():
            ax.quiver(
                *xy[moved].T,
                *delta[moved].T,
                color=color,
                angles='xy',
                scale_units='xy',
                scale=1,
                width=0.006,
                minlength=0,
            )
            ax.scatter(*(xy[moved] + delta[moved]).T, c=color, marker='x', s=14)
            ax.update_datalim(xy[moved] + delta[moved])
            ax.autoscale_view()
        ax.set_title(_label(label), fontsize=10)
        ax.label_outer()
    for ax in axes[len(labels) :]:
        ax.set_visible(False)
    fig.supxlabel('Reference PC 1')
    fig.supylabel('Reference PC 2')
    unit = 'Spatial-bin means' if len(original) > 150 else 'Paired Query cells'
    fig.suptitle(f'Knockout displacement in the fitted reference PCA\n{unit} · ○ before   → after')
    fig.colorbar(
        dots, ax=list(axes[: len(labels)]), shrink=0.65, label=f'Requested B fraction\n0 = {a}    1 = {b}'
    )
    save(fig, root, 'reference-displacement.png')


def distances(frame, labels, root):
    identity = {(l['scenario'], l['random_repeat']): l for l in labels}
    names = []
    fig, (absolute, change) = panels(2, width=4.8, height=max(3.8, 0.65 * len(frame) + 2))
    for i, row in enumerate(frame.itertuples(index=False)):
        name = _label(identity[(row.scenario, row.random_repeat)])
        names.append(
            name
            + '\n'
            + str(row.observed_population)
            + (f' · {row.context}' if row.context is not None else '')
        )
        color = CONTROL if row.random_repeat else TARGET
        absolute.plot([row.before, row.after], [i, i], color=BASE, lw=1)
        absolute.scatter(row.before, i, marker='o', s=48, facecolors='none', edgecolors=BASE)
        absolute.scatter(row.after, i, marker='x', s=32, color=color)
        change.barh(i, row.change, color=color, height=0.42)
        change.scatter(row.change, i, s=16, c=color)
    for ax, ys in ((absolute, names), (change, [''] * len(names))):
        _axes(ax, ys)
    absolute.set(title='Distance to observed cells', xlabel='Wasserstein distance (Euclidean CLS)')
    absolute.legend(
        [
            Line2D([], [], marker='o', fillstyle='none', ls='', c=BASE),
            Line2D([], [], marker='x', ls='', c=TARGET),
        ],
        ['Original', 'Knockout / control'],
        loc='upper center',
        bbox_to_anchor=(0.5, -0.18),
        ncols=2,
        frameon=False,
    )
    change.axvline(0, color=BASE, ls='--', lw=1)
    change.set(title='Signed distance change', xlabel='After − before · negative = closer')
    left, right = change.get_xlim()
    padding = max(0.05 * (right - left), 1e-12)
    change.set_xlim(min(left, -padding), max(right, padding))
    fig.suptitle('Experimental population comparison')
    save(fig, root, 'distances.png')
