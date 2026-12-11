"""Draw downstream figures exclusively from published rows and statistics."""

import json
import math

from agent.tools.analysis.figure_fonts import save_figure

from .dna_variant_figures import genomic_positions

COLORS = {'A': '#2468a2', 'B': '#b04a56'}


def _group(row):
    name = row['population']
    cancer = row['selection_cancer']
    return f'{name} / {cancer}' if cancer else name


def render(root, limit):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd

    if type(limit) is not int or limit < 1:
        raise ValueError('Figure item limit must be a positive integer.')
    summary = json.loads((root/'comparisons.json').read_text())
    rows = pd.read_csv(root/'prioritization.tsv.gz', sep='\t', keep_default_na=False)
    models = summary['models']

    def save(fig, name):
        save_figure(fig, root/(name + '.png'), dpi=160, bbox_inches='tight')
        plt.close(fig)

    comparison = root/'mutation-comparison.tsv.gz'
    pairs = pd.read_csv(comparison, sep='\t', keep_default_na=False) if comparison.exists() else None
    if not rows.empty:
        _effects(plt, save, rows, pairs, models, limit)
    if any('all' in row for row in summary['comparisons']):
        _candidates(plt, save, summary['comparisons'], models, limit)
    if summary['tests']:
        _drivers(plt, save, summary['tests'], models, limit)
        _driver_loa(plt, save, rows, models, limit)


def _effects(plt, save, rows, pairs, models, limit):
    plotted = rows.assign(scope=rows.apply(_group, axis=1))
    if pairs is None:
        visible = []
        for row in plotted[plotted['high_impact']].nlargest(limit, 'directional_loa').to_dict('records'):
            label = f"{row['id']} [{row['match']}]"
            visible.append((label, row['scope'], {row['result']: row['directional_loa']}))
    else:
        visible = []
        for row in pairs.to_dict('records'):
            if not any(str(row[f'high_impact_{side}']) == 'True' for side in ('a', 'b')):
                continue
            scores = {side.upper(): float(row[f'directional_loa_{side}']) for side in ('a', 'b')
                      if row[f'directional_loa_{side}'] != ''}
            name = f"{row['chrom']}:{row['pos']} {row['ref']}>{row['alt']}" if row['pos'] else row['ccre']
            matches = '/'.join(str(row[f'match_{side}']) or '–' for side in ('a', 'b'))
            visible.append((f'{name} [{matches}]', _group(row), scores))
        visible = sorted(visible, key=lambda row: max(row[2].values()), reverse=True)[:limit]
    fig, ax = plt.subplots(figsize=(8, max(3, len(visible)*.32+1.45)), layout='constrained')
    for index, (_, _, scores) in enumerate(visible):
        for model, score in scores.items():
            dy = 0 if len(models) == 1 else -.10 if model == 'A' else .10
            ax.scatter(score, index + dy, color=COLORS[model], marker='o', ec='white', lw=.45, s=42)
    ax.set(yticks=range(len(visible)), yticklabels=[f'{label} · {scope}' for label, scope, _ in visible],
           xlabel='Directional LoA (−mean local log₂ fold change)')
    ax.axvline(0, lw=.8, color='.5')
    ax.invert_yaxis()
    handles = [ax.scatter([], [], color=COLORS[key], label=label) for key, label in models.items()]
    ax.legend(handles=handles, loc='best')
    save(fig, 'loa')

    genomic = plotted[plotted['pos'] != ''].copy()
    if genomic.empty:
        return
    genomic['pos'] = genomic['maf_end'].where(genomic['maf_end'] != '', genomic['pos'])
    genomic['chrom'] = genomic['resolved_chrom'].where(genomic['resolved_chrom'] != '', genomic['chrom'])
    selected_scopes = list(dict.fromkeys(genomic['scope']))[:min(limit, 8)]
    fig, axes = plt.subplots(len(selected_scopes), 1, squeeze=False,
                            figsize=(9, 2.6*len(selected_scopes)), layout='constrained')
    for scope, ax in zip(selected_scopes, axes[:, 0]):
        group = genomic[genomic['scope'] == scope].copy()
        group['x'], contigs, ticks, first = genomic_positions(group)
        for model, subset in group.groupby('result', sort=False):
            high = subset['high_impact']
            driver = subset['is_tier1'] == True
            ax.scatter(subset['x'], subset['directional_loa'], c=COLORS[model],
                       s=[40 if h else 12 for h in high], alpha=.45, label=models[model])
            ax.scatter(subset.loc[high & driver, 'x'], subset.loc[high & driver, 'directional_loa'],
                       s=60, facecolors='none', edgecolors=COLORS[model], linewidth=1.1)
            ax.axhline(subset['threshold'].iloc[0], color=COLORS[model], lw=.85, ls='--')
        ax.set(xticks=ticks, xticklabels=contigs, title=scope, ylabel='Directional LoA',
               xlabel='Genomic position')
        if len(contigs) == 1:
            from matplotlib.ticker import FuncFormatter
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda tick, _: f'{int(tick)+first:,}'))
            ax.set_xlabel(f'{contigs[0]} position (1-based)')
        ax.legend(loc='best', fontsize=8)
    save(fig, 'genomic')


def _candidates(plt, save, comparisons, models, limit):
    scope = 'tier1' if any('tier1' in row for row in comparisons) else 'all'
    unit = 'hit' if scope == 'tier1' else 'gene'
    selected = [(row, label) for row in comparisons[:limit] if scope in row for label in models]
    fig, ax = plt.subplots(figsize=(7, max(3, .43*len(selected) + 1.55)), layout='constrained')
    for y, (row, label) in enumerate(selected):
        side = label.lower()
        coverage = row.get('evaluation_coverage')
        if coverage is None:  # Existing publications store the underlying coverage counts.
            coverage = ('complete' if row['evaluated_a'] == row['evaluated_b'] == row['evaluated_shared']
                        and row['evaluated_shared'] else 'incomplete')
        additional = row[scope][f'additional_{unit}_percent_{side}']
        if coverage != 'complete':
            note = 'Population not evaluated' if row[f'evaluated_{side}'] == 0 else 'Incomplete paired coverage'
            ax.text(1, y, note, va='center', fontsize=8)
        elif additional is None:
            ax.text(1, y, 'No high-impact Tier 1 hits' if scope == 'tier1' else 'No candidates',
                    va='center', fontsize=8)
        else:
            ax.barh(y, 100 - additional, color='#aebbc6')
            ax.barh(y, additional, left=100-additional, color=COLORS[label])
    ax.set(yticks=range(len(selected)), yticklabels=[f'{_group(row)} · {label}' for row, label in selected],
           xlim=(0, 100), xlabel='% of high-impact Tier 1 mutation hits' if scope == 'tier1'
           else '% of candidate genes')
    ax.invert_yaxis()
    ax.barh([], [], color='#aebbc6', label='Assigned to shared genes' if scope == 'tier1' else 'Shared')
    ax.barh([], [], color=COLORS['A'], label='Result A only')
    ax.barh([], [], color=COLORS['B'], label='Result B only')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.12), ncol=3, fontsize=8)
    save(fig, 'candidates')


def _drivers(plt, save, tests, models, limit):
    groups = sorted({_group(row) for row in tests})[:limit]
    tested = [row for row in tests if _group(row) in groups]
    fig, ax = plt.subplots(figsize=(max(6, len(groups)*1.05), 2.8), layout='constrained')
    from numpy import nextafter
    scatter = ax.scatter([groups.index(_group(r)) for r in tested],
        [list(models).index(r['result']) for r in tested],
        c=[-math.log10(max(r['p_value'], nextafter(0, 1))) for r in tested],
        s=[(12 + 24*r['a']) for r in tested], cmap='Blues', edgecolors='#345673', linewidth=.75)
    ax.set(xticks=range(len(groups)), xticklabels=groups, yticks=range(len(models)), yticklabels=list(models.values()))
    ax.tick_params(axis='x', labelrotation=28)
    fig.colorbar(scatter, ax=ax, label='−log₁₀ two-sided P')
    for count in sorted({min(r['a'] for r in tested), max(r['a'] for r in tested)}):
        ax.scatter([], [], s=12 + 24*count, facecolors='none', edgecolors='#345673', label=str(count))
    ax.legend(title='High-impact Tier 1 mutation hits', fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.40))
    ax.margins(y=.4)
    save(fig, 'driver-bubbles')

    fig, ax = plt.subplots(figsize=(7.2, max(3, .40*len(groups)+1.6)), layout='constrained')
    finite = [float(r['odds_ratio']) for r in tested if isinstance(r['odds_ratio'], (float, int))]
    right = max([1, *finite])*1.15
    for y, group in enumerate(groups):
        pair = [r for r in tested if _group(r) == group]
        odds = [r['odds_ratio'] for r in pair if isinstance(r['odds_ratio'], (float, int))]
        if len(odds) == 2:
            ax.plot(odds, [y, y], color='.65', linestyle=':', zorder=1)
        for r in pair:
            model, value = r['result'], r['odds_ratio']
            if value == 'Infinity':
                ax.scatter(right, y, marker='>', color=COLORS[model], zorder=2)
            elif value is None:
                ax.text(.02, y + (.13 if model == 'A' else -.13), 'undefined', color=COLORS[model], fontsize=7,
                        transform=ax.get_yaxis_transform())
            else:
                ax.scatter(value, y, color=COLORS[model], zorder=2)
    ax.axvline(1, color='.5', ls='--', lw=.8)
    ax.set(yticks=range(len(groups)), yticklabels=groups, xlabel='Fisher odds ratio')
    ax.invert_yaxis()
    for k, v in models.items():
        ax.scatter([], [], color=COLORS[k], label=v)
    ax.legend(loc='best', fontsize=8)
    if any(r['odds_ratio'] == 'Infinity' for r in tested):
        ax.text(1, 1, '▶ Infinite odds ratio', transform=ax.transAxes, ha='right', va='bottom', fontsize=8)
    save(fig, 'driver-odds')


def _driver_loa(plt, save, rows, models, limit):
    selected = rows[rows['high_impact'] & (rows['is_tier1'] == True)].copy()
    if selected.empty:
        return
    import pandas as pd
    from epizoo.inference.variant_prioritization import aggregate_driver_hit_loa

    sums = pd.DataFrame(aggregate_driver_hit_loa(selected.to_dict('records')))
    sums['selection_cancer'] = sums['selection_cancer'].fillna('')
    scores = sums.pivot(index=['population', 'selection_cancer', 'gene_id', 'gene_name'],
                        columns='result', values='directional_loa')
    order = scores.abs().max(axis=1).nlargest(limit).index
    scores = scores.loc[order]
    fig, ax = plt.subplots(figsize=(8.5, max(3, .32*len(scores)+1.65)), layout='constrained')
    for label in models:
        if label not in scores:
            continue
        valid = scores[label].notna()
        positions = [i + (-.15 if label == 'A' else .15) for i, show in enumerate(valid) if show]
        ax.barh(positions, scores.loc[valid, label], height=.27, color=COLORS[label], label=models[label])
    labels = [f'{name} · ' + _group(dict(population=pop, selection_cancer=cancer))
              for pop, cancer, _, name in scores.index]
    ax.set(yticks=range(len(scores)), yticklabels=labels,
           xlabel='Sum of directional LoA for high-impact Tier 1 mutation hits')
    ax.axvline(0, color='.5', lw=.8)
    ax.invert_yaxis()
    ax.legend()
    save(fig, 'driver-loa')
