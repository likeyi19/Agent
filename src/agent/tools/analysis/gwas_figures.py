"""Render actual sampled distributions and effect states without recalculation."""

from itertools import islice

from agent.tools.analysis.figure_fonts import save_figure


PLOTS = {'gwas-fold-enrichment': 'GWAS fold enrichment by original interval population',
         'gwas-random-overlaps': 'Random overlap counts and observed overlap',
         'gwas-heatmap': 'GWAS log₂ fold-enrichment heatmap'}


def save(fig, destination):
    from matplotlib import pyplot as plt

    for extension in ('png', 'pdf'):
        save_figure(fig, destination.with_suffix('.' + extension), dpi=180, bbox_inches='tight')
    plt.close(fig)


def significance(row, measure):
    value = row.get(measure)
    return '' if value is None else '***' if value <= .001 else '**' if value <= .01 else '*' if value <= .05 else ''


def render(root, rows, draws, *, significance_measure, figure_page):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np

    populations = list(dict.fromkeys(row['projection_id'] for row in rows))
    traits = list(dict.fromkeys(row['trait_id'] for row in rows))
    page_columns = (len(traits) + 5) // 6
    pages = ((len(populations) + 7) // 8) * page_columns
    if not 1 <= figure_page <= pages:
        raise ValueError(f'Figure page must be within 1–{pages}.')
    population_page, trait_page = divmod(figure_page - 1, page_columns)
    active_pop = populations[population_page * 8:(population_page + 1) * 8]
    active_traits = traits[trait_page * 6:(trait_page + 1) * 6]
    matrix = {(row['projection_id'], row['trait_id']): row for row in rows}
    pop_names = {row['projection_id']: row['population_label'] for row in rows}
    trait_names = {row['trait_id']: row['trait_label'] for row in rows}
    measure = 'empirical_p' if significance_measure == 'raw' else 'bh_p'
    title = f'Page {figure_page}/{pages} · {"Raw empirical P" if measure == "empirical_p" else "BH-adjusted P"}'
    colors = plt.get_cmap('tab10').colors
    width = .8 / len(active_traits)
    positions = np.arange(len(active_pop))
    figuresize = (max(7, 1.5 * len(active_pop)), 5.0)
    fig, axis = plt.subplots(figsize=figuresize, layout='constrained')
    for column, trait in enumerate(active_traits):
        selected = [matrix.get((population, trait), {}) for population in active_pop]
        offsets = positions - .4 + width * (column + .5)
        axis.bar(offsets, [row.get('fold_enrichment') or 0 for row in selected], width,
                 label=trait_names[trait], color=colors[column])
        for offset, row in zip(offsets, selected):
            if not row:
                continue
            label = significance(row, measure)
            if row['fold_status'] != 'finite':
                label = {'infinite': '∞', 'undefined': 'NA', 'not_tested': 'NT'}[row['fold_status']] + label
            axis.annotate(label, (offset, row['fold_enrichment'] or 0), xytext=(0, 4),
                          textcoords='offset points', ha='center', fontsize=8)
    axis.axhline(1, color='#222222', linestyle='--', linewidth=1)
    axis.set(ylim=(0, None), ylabel='Fold enrichment (O / sampled mean)', title=title)
    axis.margins(y=.24)
    axis.set_xticks(positions, [pop_names[population] for population in active_pop], rotation=30, ha='right')
    axis.legend(frameon=False, bbox_to_anchor=(1, 1), loc='upper left')
    save(fig, root / 'gwas-fold-enrichment')

    fig, axis = plt.subplots(figsize=figuresize, layout='constrained')
    heat = np.full((len(active_traits), len(active_pop)), np.nan)
    annotations = {}
    for row_index, trait in enumerate(active_traits):
        for column, population in enumerate(active_pop):
            row = matrix.get((population, trait))
            label = '—'
            if row:
                fold = row['fold_enrichment']
                if fold is not None and fold > 0:
                    heat[row_index, column] = np.log2(fold)
                    label = f'{fold:.2g}×'
                else:
                    label = {'finite': '0×', 'infinite': '∞', 'undefined': 'NA', 'not_tested': 'NT'}[row['fold_status']]
                label += significance(row, measure)
            annotations[row_index, column] = label
    bound = max(1, float(np.nanmax(np.abs(heat)))) if np.isfinite(heat).any() else 1
    cmap = plt.get_cmap('RdBu_r').with_extremes(bad='#e5e7eb')
    image = axis.imshow(heat, aspect='auto', cmap=cmap, vmin=-bound, vmax=bound)
    for (row_index, column), label in annotations.items():
        axis.text(column, row_index, label, ha='center', va='center', fontsize=9,
                  color='white' if abs(heat[row_index, column]) > .7 * bound else 'black')
    axis.set_xticks(positions, [pop_names[population] for population in active_pop], rotation=30, ha='right')
    axis.set_yticks(range(len(active_traits)), [trait_names[trait] for trait in active_traits])
    axis.set_title(title)
    fig.colorbar(image, ax=axis, label='log₂ fold enrichment (cells show untransformed FE)')
    save(fig, root / 'gwas-heatmap')

    selected = {row['test_id']: row for row in rows if row['projection_id'] in active_pop
                and row['trait_id'] in active_traits and row['empirical_p'] is not None}
    for index, ids in enumerate(range(0, max(1, len(selected)), 12), 1):
        subset = dict(islice(selected.items(), ids, ids + 12))
        fig, axes = plt.subplots(max(1, (len(subset) + 2) // 3), min(3, max(1, len(subset))),
            figsize=(min(3, max(1, len(subset))) * 4.2, max(1, (len(subset) + 2) // 3) * 2.8),
            layout='constrained', squeeze=False)
        for axis in axes.flat:
            axis.set_axis_off()
        if not subset:
            axes.flat[0].text(.5, .5, 'No valid tests on this page', va='center', ha='center')
        for axis, (test_id, row) in zip(axes.flat, subset.items()):
            counts = draws[test_id]
            low, high = min(counts), max(counts)
            bins = np.arange(low - .5, high + 1.5) if high - low <= 45 else 40
            axis.set_axis_on()
            axis.hist(counts, bins=bins, color='#407599')
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.axvline(row['O'], color='#b03535', label='Observed')
            axis.axvline(row['expected'], color='#222222', linestyle='--', label='Sampled mean')
            axis.set(title=row['population_label'] + '\n' + row['trait_label'], xlabel='Overlap count', ylabel='Draws')
            axis.title.set_fontsize(9)
        if subset:
            axes.flat[0].legend(frameon=False, fontsize=8)
        name = 'gwas-random-overlaps' + (f'-{index}' if index > 1 else '')
        save(fig, root / name)
    return pages
