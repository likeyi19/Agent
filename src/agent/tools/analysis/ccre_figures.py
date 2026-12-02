"""Figures rendered from the complete accepted regulatory analysis measurements."""
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_rgb
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

from agent.tools.models.scientific_figures import panels, save

CATEGORY_COLORS = {'anchor_specific': '#4169a2', 'partner_specific': '#bd6637', 'shared': '#258476'}
METHOD_COLORS = {'embedding': '#425e96', 'random': '#9a7050'}


def _categories(lineage):
    species = lineage['species']
    return {'anchor_specific': species['anchor']['species'] + ' specific',
            'partner_specific': species['partner']['species'] + ' specific', 'shared': 'Shared'}


def _cluster_palette(labels):
    colors = colormaps['tab20'].colors if len(labels) <= 20 else colormaps['turbo'](
        np.linspace(.05, .95, len(labels)))
    return {name: to_rgb(color) for name, color in zip(labels, colors)}


def grouping_colors(obs, field):
    """Keep the Louvain colors for groups with exactly the same members."""
    original = obs.groupby('louvain', observed=True).indices
    source_colors = _cluster_palette(original)
    if field == 'louvain':
        return source_colors, source_colors

    groups = obs.groupby(field, observed=True).indices
    colors = {name: source_colors[name] for name, members in groups.items()
              if name in original and np.array_equal(original[name], members)}
    candidates = list(dict.fromkeys(to_rgb(color)
        for name in ('tab20', 'Dark2', 'Set1', 'tab20b', 'tab20c')
        for color in colormaps[name].colors))
    candidates.extend(map(to_rgb, colormaps['turbo'](np.linspace(.04, .96, max(64, len(groups))))))
    original_colors = set(source_colors.values())
    distinct = [color for color in dict.fromkeys(candidates) if color not in original_colors]
    choices = np.array(distinct if len(distinct) >= len(groups) - len(colors) else candidates)
    # Keep new groups separated from all colors already in use in the refined panel.
    distances = np.full(len(choices), np.inf)
    for color in colors.values():
        distances = np.minimum(distances, np.linalg.norm(choices - color, axis=1))
    for name in groups:
        if name in colors:
            continue
        color = tuple(choices[np.argmax(distances)])
        colors[name] = color
        distances = np.minimum(distances, np.linalg.norm(choices - color, axis=1))
    return source_colors, colors


def landscape(root, data, lineage, composition, *, grouping='louvain'):
    from matplotlib.lines import Line2D

    group_title = 'Louvain cluster' if grouping == 'louvain' else 'Refined group'
    labels = _categories(lineage)
    clusters = [row['cluster'] for row in composition]
    displayed = min(30, len(composition))
    shown = composition[:displayed]
    display_note = '' if displayed == len(clusters) else f' · {displayed} of {len(clusters)} clusters shown'
    cluster_colors = (_cluster_palette(clusters) if grouping == 'louvain'
                      else grouping_colors(data.obs, grouping)[1])
    xy = np.asarray(data.obsm['X_umap'])
    y = xy[:, 1] if xy.shape[1] > 1 else np.zeros(len(xy))
    fig, axes = panels(2, width=5.7, height=5.4)
    for ax, (field, colors, title) in zip(axes, (
            (grouping, cluster_colors, group_title),
            ('category', CATEGORY_COLORS, 'Joint cCRE category')), strict=True):
        if field == 'category':
            # Draw small categories above dominant categories to keep them visible.
            order = sorted(colors, key=lambda key: -int(data.obs[field].eq(key).sum()))
        else:
            order = colors
        groups = data.obs.groupby(field, observed=True).indices
        for key in order:
            idx = groups.get(key)
            if idx is None:
                continue
            rare_category = field == 'category' and len(idx) < .01 * len(xy)
            size = max(1, min(16, 28000 / len(xy)))
            ax.scatter(xy[idx, 0], y[idx], s=max(9, size) if rare_category else size, color=colors[key],
                       linewidths=.28 if rare_category else 0, edgecolors='white', alpha=.94 if rare_category else .72,
                       rasterized=True)
        if field == grouping:
            for row in shown:
                key = row['cluster']
                idx = groups[key]
                ax.text(np.median(xy[idx, 0]), np.median(y[idx]), key, ha='center', va='center',
                    fontsize=7, bbox=dict(boxstyle='round,pad=0.18', fc='white', ec=colors[key], alpha=.9))
        else:
            counts = data.obs.category.value_counts()
            handles = [Line2D([], [], color=color, ls='', marker='o',
                              label=f"{labels[key]} ({counts.get(key, 0):,})") for key, color in colors.items()]
            ax.legend(handles=handles, loc='best', fontsize=8, framealpha=.94)
        ax.set(title=title, xlabel='UMAP 1', ylabel='UMAP 2' if xy.shape[1] > 1 else '')
        if xy.shape[1] == 1:
            ax.set_yticks([])
        ax.set_aspect('equal', adjustable='datalim')
    note = '' if not display_note else f'  ·  {displayed} cluster IDs labeled'
    fig.suptitle(f'Joint cCRE identity landscape  ·  {len(xy):,} tokens{note}')
    save(fig, root, 'ccre-umap.png')

    composition = shown
    clusters = [row['cluster'] for row in shown]
    fig, axes = panels(2, width=5.1, height=max(4.1, .29 * len(clusters) + 2.0))
    positions = np.arange(len(clusters))
    for ax, field, xlabel in zip(axes, ('category_counts', 'category_fractions'),
            ('Unique joint cCRE tokens', 'Fraction of all tokens in cluster'), strict=True):
        totals = np.zeros(len(clusters))
        for key, color in CATEGORY_COLORS.items():
            values = np.array([row[field][key] for row in composition])
            ax.barh(positions, values, left=totals, color=color, label=labels[key])
            totals += values
        ax.set(yticks=positions, yticklabels=clusters, xlabel=xlabel)
        ax.invert_yaxis()
    for position, row in zip(positions, composition, strict=True):
        axes[0].annotate(f"{row['tokens']:,}", (row['tokens'], position), xytext=(4, 0),
                         textcoords='offset points', va='center', fontsize=7)
    axes[0].set_xlim(0, max(row['tokens'] for row in composition) * 1.18)
    axes[0].set_ylabel(group_title)
    if grouping != 'louvain':
        axes[0].xaxis.set_major_locator(MaxNLocator(nbins=5))
        axes[0].xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_xlim(0, 1)
    axes[1].legend(loc='upper center', bbox_to_anchor=(.5, -.17), fontsize=8, frameon=False)
    fig.suptitle('Species composition by ' + group_title.lower() + display_note)
    save(fig, root, 'composition.png')

    if 'fraction_of_shared' in composition[0]:
        fig, axes = panels(2, width=5.05, height=max(4.1, .29 * len(clusters) + 1.8))
        for ax, field, denominator, xlabel in zip(axes, ('fraction_of_shared', 'fraction_of_all'),
                ('shared_tokens', 'tokens'), ('Fraction of shared tokens', 'Fraction of all cluster tokens'), strict=True):
            valid = [(i, row) for i, row in enumerate(composition) if row[field] is not None]
            ax.barh([i for i, _ in valid], [row[field] for _, row in valid], color=CATEGORY_COLORS['shared'])
            extent = 1 if field == 'fraction_of_shared' else max(row[field] for row in composition) or 1
            ax.set(yticks=positions, yticklabels=clusters, xlabel=xlabel,
                   xlim=(0, extent * 1.28), ylim=(len(positions) - .35, -.65))
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            if field == 'fraction_of_shared':
                ax.set_xticks(np.linspace(0, 1, 6))
            else:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=6, prune='upper'))
            for i, row in enumerate(composition):
                text = (f"{row['promoter_shared_tokens']:,}/{row[denominator]:,}"
                        if row[field] is not None else 'No shared tokens')
                ax.annotate(text, (row[field] or 0, i), xytext=(5, 0), textcoords='offset points',
                            va='center', fontsize=7)
        axes[0].set_ylabel(group_title)
        fig.suptitle('Promoter-proximal shared cCREs  ·  2,500 bp upstream' + display_note)
        save(fig, root, 'promoter.png')


def compare_groupings(root, data, field):
    xy = np.asarray(data.obsm['X_umap'])
    y = xy[:, 1] if xy.shape[1] > 1 else np.zeros(len(xy))
    fig, axes = panels(2, width=5.8, height=5.25)
    original, refined = grouping_colors(data.obs, field)
    for ax, grouping, title, colors in zip(axes, ('louvain', field),
            ('Original Louvain', 'Confirmed grouping'), (original, refined), strict=True):
        groups = data.obs.groupby(grouping, observed=True).indices
        for index, (name, rows) in enumerate(groups.items()):
            color = colors[name]
            ax.scatter(xy[rows, 0], y[rows], s=max(1, min(16, 28000 / len(xy))),
                       color=color, linewidths=0, alpha=.72, rasterized=True)
            if index < 30:
                ax.text(np.median(xy[rows, 0]), np.median(y[rows]), name, ha='center', va='center',
                        fontsize=7, bbox=dict(boxstyle='round,pad=0.18', fc='white', ec=color, alpha=.9))
        ax.set(title=f'{title} · {len(groups)} groups', xlabel='UMAP 1',
               ylabel='UMAP 2' if xy.shape[1] > 1 else '')
        ax.set_aspect('equal', adjustable='box')
        if xy.shape[1] == 1:
            ax.set_yticks([])
    fig.suptitle(f'Grouping comparison on the same UMAP · {len(xy):,} joint cCRE tokens')
    save(fig, root, 'grouping-comparison.png')


def macro(root, comparisons, lineage, opts):
    from matplotlib.figure import Figure

    total = len(comparisons)
    comparisons = sorted(comparisons, key=lambda row: row['status'] != 'paired')[:30]
    display_note = '' if len(comparisons) == total else f' · {len(comparisons)} of {total} comparisons shown'
    species = {k: row['species'] for k, row in lineage['species'].items()}
    labels = []
    for row in comparisons:
        query, partner = row['direction'].split('_to_')
        labels.append(f"Cluster {row['cluster']}  ·  {species[query]} → {species[partner]}")
    columns = min(3, len(comparisons))
    rows = (len(comparisons) + columns - 1) // columns
    fig = Figure(figsize=(4.4 * columns, 2.75 * rows + .7), layout='constrained')
    axes = fig.subplots(rows, columns, squeeze=False).flat
    for ax, label, row in zip(axes, labels, comparisons):
        for method, color in METHOD_COLORS.items():
            information = row[method]
            if information['total_pairs']:
                ax.stairs(np.asarray(information['cosine']['histogram']) / information['total_pairs'],
                          np.linspace(-1, 1, 41), label=method.title(), color=color, linewidth=1.6)
        if not row['embedding']['total_pairs']:
            ax.text(.5, .5, 'No cross-species pairs', transform=ax.transAxes, ha='center')
        else:
            ax.legend(frameon=False, fontsize=8)
        ax.set(title=label, xlabel='Cosine similarity', ylabel='Fraction of pairs', xlim=(-1, 1))
        ax.title.set_size(9)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.set_visible(False)
    fig.suptitle('cCRE identity similarity by pairing method' + display_note)
    save(fig, root, 'cosine.png')

    if opts['homology_analysis']:
        fig, (ax,) = panels(width=10, height=max(4.0, .68 * len(labels) + 1.7))
        y = np.arange(len(labels))
        for (method, color), shift in zip(METHOD_COLORS.items(), (-.18, .18), strict=True):
            for index, row in enumerate(comparisons):
                info = row[method]
                fraction = info['homologous_fraction']
                ax.barh(index + shift, fraction or 0, color=color, height=.32,
                        label=method.title() if index == 0 else None)
                text = (f"{info['gene_evidence']['supported']:,}/{info['resolved_pairs']:,}"
                        if fraction is not None else 'No resolved pairs')
                ax.annotate(text, (fraction or 0, index + shift), xytext=(4, 0),
                            textcoords='offset points', va='center', fontsize=8, color=color)
        extent = max(row[method]['homologous_fraction'] or 0
                     for row in comparisons for method in METHOD_COLORS) or 1
        ax.set(yticks=y, yticklabels=labels, xlim=(0, extent * 1.28),
               xlabel='Fraction of pairs with resolved gene evidence')
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, prune='upper'))
        ax.legend(loc='lower right', frameon=False)
        fig.suptitle('Nearest genes with a recorded cross-species relationship' + display_note)
        save(fig, root, 'homology.png')
