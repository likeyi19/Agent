"""Publication figures using exact GO IDs and the complete native result."""

from textwrap import fill

from agent.tools.analysis.figure_fonts import save_figure

LABELS = {
    'adjusted_p_value': '−log₁₀(BH-adjusted P)',
    'raw_p_value': '−log₁₀(raw P)',
    'fold_enrichment': 'Fold enrichment',
}
ZERO_FLOOR = float.fromhex('0x0.0000000000001p-1022')


def leading(rows, metric, limit):
    return sorted((row for row in rows if row['direction'] == 'enriched' and row['significant']),
                  key=lambda row: ((-1 if metric == 'fold_enrichment' else 1) * row[metric],
                                   row['adjusted_p_value'], row['go_id']))[:limit]


def score(row, metric):
    from math import log10
    value = row[metric]
    return value if metric == 'fold_enrichment' else -log10(max(value, ZERO_FLOOR))


def _save(fig, root, stem):
    save_figure(fig, root / (stem + '.png'), dpi=170, bbox_inches='tight', facecolor='white')
    save_figure(fig, root / (stem + '.pdf'), bbox_inches='tight', facecolor='white')


def _dot(ax, fig, rows, group, metric):
    ax.set_title(f'{group["name"]}  ·  {group["species"]}' if group['species'] not in group['name'] else group['name'],
                 loc='left', fontsize=12, fontweight='semibold', pad=14)
    if not rows:
        message = {
            'empty_effective_study': 'No study genes fall within the effective background.',
            'no_selected_associations': 'No GO associations in the selected namespaces for this background.',
            'tested': 'No positively enriched terms met the adjusted P-value threshold.',
        }[group['condition']]
        ax.text(.02, .5, fill(message, 64), transform=ax.transAxes, va='center', color='#475569', fontsize=11)
        ax.set_axis_off()
        return
    rows = rows[::-1]
    scale = max(row['study_count'] for row in rows)
    sizes = [16 + 156 * row['study_count'] / scale for row in rows]
    positions = list(range(len(rows)))
    x = [score(row, metric) for row in rows]
    color = [score(row, 'adjusted_p_value') for row in rows]
    ax.hlines(positions, 0, x, color='#e2e8f0', linewidth=1, zorder=1)
    points = ax.scatter(x, positions, s=sizes, c=color, cmap='viridis',
                        edgecolors='#1e293b', linewidths=.45, zorder=2)
    ax.set_yticks(positions, [f'{fill(row["name"], 47)}\n{row["go_id"]} · {row["namespace"]}' for row in rows])
    ax.set_ylim(-.6, len(rows) - .4)
    ax.set_xlim(left=0)
    ax.set_xlabel(LABELS[metric])
    ax.tick_params(axis='y', length=0, labelsize=8.5, pad=9)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    levels = sorted({min(row['study_count'] for row in rows), scale})
    handles = [ax.scatter([], [], s=16 + 156 * number / scale, facecolors='none', edgecolors='#475569')
               for number in levels]
    ax.legend(handles, [str(n) for n in levels], title='Study genes', loc='upper left',
              bbox_to_anchor=(1.03, .98), borderaxespad=0, frameon=False, fontsize=8, title_fontsize=8)
    colorbar = fig.colorbar(points, ax=ax, location='bottom', pad=.23, shrink=.72, aspect=32)
    colorbar.set_label(LABELS['adjusted_p_value'], size=8)
    colorbar.ax.tick_params(labelsize=8)
    if metric != 'fold_enrichment' and any(row[metric] == 0 for row in rows):
        ax.text(0, -0.17, 'Native P = 0 shown at the float64 display limit.', transform=ax.transAxes, fontsize=8)

def heatmap_score(row, metric):
    """Keep the sign of the observed ratio even for a two-sided P-value."""
    from math import copysign

    fold = row['fold_enrichment']
    if metric == 'fold_enrichment':
        return fold
    return 0.0 if fold == 1 else copysign(score(row, metric), fold - 1)


def _heatmap(plt, root, groups, rows_by_group, selected, metric):
    import numpy as np
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.transforms import offset_copy

    terms = {row['go_id']: row for rows in selected.values() for row in rows}
    labels = list(terms)
    if not labels:
        fig, ax = plt.subplots(figsize=(8, 2.5), layout='constrained')
        ax.text(.03, .50, 'No groups have positively enriched terms at the applied threshold.',
                transform=ax.transAxes, color='#475569', va='center')
        ax.set_axis_off()
    else:
        fig, ax = plt.subplots(figsize=(max(7, 4 + len(groups) * 1.35), max(3.5, 2.1 + len(labels) * .39)),
                               layout='constrained')
        values = np.full((len(terms), len(groups)), np.nan)
        zero_p = False
        for column, group in enumerate(groups):
            results = {row['go_id']: row for row in rows_by_group[group['name']]}
            for line, go in enumerate(labels):
                row = results.get(go)
                if row is None:
                    ax.text(column, line, '—', ha='center', va='center', color='#475569')
                    continue
                values[line, column] = heatmap_score(row, metric)
                zero_p |= metric != 'fold_enrichment' and row[metric] == 0
                if not row['significant']:
                    ax.scatter(column, line, s=25, facecolors='white', edgecolors='#334155', linewidth=.7)
                else:
                    direction = '+' if row['fold_enrichment'] > 1 else '−' if row['fold_enrichment'] < 1 else '='
                    ax.text(column, line, direction, ha='center', va='center', color='#111827', fontweight='bold',
                            bbox=dict(boxstyle='round,pad=.15', facecolor='white', edgecolor='none', alpha=.85))
        if metric == 'fold_enrichment':
            norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=max(1.05, np.nanmax(values)))
            label = 'Fold enrichment (centered at 1)'
        else:
            extent = max(1.0, np.nanmax(np.abs(values)))
            norm = TwoSlopeNorm(vmin=-extent, vcenter=0, vmax=extent)
            label = 'Signed ' + LABELS[metric]
        cmap = plt.get_cmap('RdBu_r').with_extremes(bad='#e2e8f0')
        im = ax.imshow(values, cmap=cmap, aspect='auto', norm=norm)
        names = [group['name'] if group['species'] in group['name'] else group['name'] + '\n' + group['species']
                 for group in groups]
        names = ['\n'.join(fill(part, 22) for part in name.splitlines()) for name in names]
        ax.set_xticks(range(len(groups)), names, fontsize=8)
        ax.set_yticks(range(len(labels)), [fill(terms[go]['name'], 54) + '\n' + go for go in labels], fontsize=8)
        ax.tick_params(length=0, pad=6)
        ax.spines[:].set_visible(False)
        fig.colorbar(im, ax=ax, label=label, shrink=.72)
        label_offset = 14 + 10 * max(name.count('\n') + 1 for name in names)
        legend_transform = offset_copy(ax.transAxes, fig=fig, y=-label_offset - 14 * zero_p, units='points')
        ax.legend(handles=[
            Patch(facecolor=cmap(.85), label='+ Significant enrichment'),
            Patch(facecolor=cmap(.15), label='− Significant depletion'),
            Line2D([], [], marker='o', markerfacecolor='white', markeredgecolor='#334155',
                   color='none', label='Evaluated, non-significant'),
            Patch(facecolor='#e2e8f0', label='— Not evaluated')],
            loc='upper center', bbox_to_anchor=(.5, 0), bbox_transform=legend_transform,
            frameon=False, fontsize=8, ncols=2)
        if zero_p:
            note_transform = offset_copy(ax.transAxes, fig=fig, y=-label_offset, units='points')
            ax.text(.5, 0, 'Native P = 0 shown at the float64 display limit.',
                    transform=note_transform, ha='center', va='top', fontsize=8)
    ax.set_title('GO enrichment across gene sets', loc='left', fontsize=13, fontweight='semibold', pad=12)
    _save(fig, root, 'go-comparison')
    plt.close(fig)


def render(root, rows_by_group, groups, metric, limit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    selected = {name: leading(rows, metric, limit) for name, rows in rows_by_group.items()}
    heights = [max(1.7, 1.8 + .46 * len(selected[group['name']])) for group in groups]
    fig, axes = plt.subplots(len(groups), 1, figsize=(10, sum(heights)), constrained_layout=True,
                             squeeze=False, gridspec_kw={'height_ratios': heights})
    for group, ax in zip(groups, axes[:, 0], strict=True):
        _dot(ax, fig, selected[group['name']], group, metric)
    _save(fig, root, 'go-dotplot')
    plt.close(fig)
    if len(groups) > 1:
        _heatmap(plt, root, groups, rows_by_group, selected, metric)
