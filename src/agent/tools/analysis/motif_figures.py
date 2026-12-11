"""Figures from accepted native motif statistics and probability matrices."""

from functools import lru_cache
import math
from pathlib import Path
import textwrap

from agent.tools.analysis.figure_fonts import save_figure

from .meme_suite import matrices

METRICS = ('p_value', 'q_value', 'enrichment_ratio')
LABELS = {
    'p_value': '−log₁₀ native SEA P-value',
    'q_value': '−log₁₀ native SEA q-value',
    'enrichment_ratio': 'Native SEA enrichment ratio',
}
COLORS = {'A': '#098063', 'C': '#2461ad', 'G': '#ae6207', 'T': '#b4364a'}
GROUP_COLORS = ('#245f88', '#a34962')


def measure(row, metric):
    value = row.get(metric)
    if value in (None, ''):
        return None
    number = float(value)
    if metric == 'enrichment_ratio':
        return number if math.isfinite(number) else None
    if number > 0 and math.isfinite(number):
        return -math.log10(number)
    log = row.get('log_' + metric)
    return -float(log) / math.log(10) if log not in (None, '') and math.isfinite(float(log)) else None


@lru_cache(maxsize=4)
def letter(base):
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    return TextPath((0, 0), base, size=1, prop=FontProperties(family='DejaVu Sans', weight='bold'))


def logo(axis, probability):
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D

    for x, position in enumerate(probability):
        # Shannon information with a uniform DNA reference, in bits.
        information = max(0, 2 + sum(p * math.log2(p) for p in position if p > 0))
        height = 0
        for p, base in sorted(zip(position, 'ACGT')):
            size = p * information
            if size < .001:
                continue
            path = letter(base)
            box = path.get_extents()
            transform = Affine2D().translate(-box.x0, -box.y0).scale(.91 / box.width, size / box.height)
            transform.translate(x + .045, height)
            axis.add_patch(PathPatch(path, transform=transform + axis.transData, facecolor=COLORS[base], lw=0))
            height += size
    axis.set(xlim=(0, len(probability)), ylim=(0, 2.05))
    axis.set_axis_off()


def save(fig, root, name):
    import matplotlib.pyplot as plt
    for extension in ('png', 'pdf'):
        save_figure(fig, root / (name + '.' + extension), dpi=170, facecolor='white', bbox_inches='tight', pad_inches=.24)
    plt.close(fig)


def style(axis):
    axis.spines[['top', 'right']].set_visible(False)
    axis.spines[['left', 'bottom']].set_color('#aab4bf')
    axis.tick_params(colors='#283844', length=3)
    axis.set_axisbelow(True)


def ranked(root, groups, terms, metric, top, threshold, matrix):
    import matplotlib.pyplot as plt

    for index, (population_id, name) in enumerate(groups.items(), 1):
        candidates = [(row, measure(row, metric)) for row in terms if row['population_id'] == population_id
                      and (row.get('xstreme_rank') or row['source'] != 'known')]
        selected = sorted(((row, value) for row, value in candidates if value is not None),
                          key=lambda pair: (-pair[1], int(pair[0]['xstreme_rank']) if pair[0].get('xstreme_rank')
                                            else math.inf, pair[0]['motif_id']))[:top]
        count = max(1, len(selected))
        fig = plt.figure(figsize=(10.4, max(3.15, 2.0 + .52 * count)), layout='constrained')
        grid = fig.add_gridspec(count, 3, width_ratios=(3.2, 2.7, 5.0))
        bars = fig.add_subplot(grid[:, 2])
        fig.suptitle(f'Motif enrichment · {name}\nXSTREME reporting E-value setting {threshold:g} · SEA family shown per motif', x=.02,
                     ha='left', fontsize=13, color='#203548', fontweight='semibold')
        if selected:
            for y, (row, value) in enumerate(selected):
                identity = row['motif_id'] if row['source'] == 'known' else row['name'] or row['motif_id']
                display = row['name'] if row['source'] == 'known' else row.get('annotation_motif') or row['motif_id']
                caption = fig.add_subplot(grid[y, 0])
                caption.text(0, .61, textwrap.shorten(display or identity, width=36, placeholder='…'),
                             va='center', fontsize=10, weight='semibold', color='#203548')
                family = {'xstreme_joint': 'Joint SEA', 'discovered_only': 'Discovery-only SEA'}.get(row.get('sea_family'), 'SEA')
                caption.text(0, .04, f"{identity}  ·  {row['source']}  ·  {family}", fontsize=7, color='#535f69')
                caption.set_axis_off()
                logo(fig.add_subplot(grid[y, 1]), matrix(row))
                bars.barh(y, value, height=.66, color={'known': '#327e8b', 'MEME': '#6c6db0', 'STREME': '#ba7547'}[row['source']])
            bars.set(ylim=(count-.5, -.5), yticks=[], xlabel=LABELS[metric])
            bars.grid(axis='x', alpha=.24)
            bars.axvline(0, color='#9ca7ae', lw=.7)
        else:
            bars.text(.5, .5, 'No reported motifs with this statistic', transform=bars.transAxes, ha='center')
            bars.set_axis_off()
        style(bars)
        # The first group has a fixed Registry role. Additional groups have
        # the same complete figures in the report archive.
        save(fig, root, 'motif-enrichment' if index == 1 else 'motif-enrichment-' + str(index))


def known_comparison(root, groups, panel, metric, top, matrix):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    import numpy as np

    table = {}
    for row in panel:
        table.setdefault(row['motif_id'], {})[row['population_id']] = row
    if len(groups) > 2:
        ranked_ids = sorted(table, key=lambda key: (-max((measure(row, metric) for row in table[key].values()
            if measure(row, metric) is not None), default=-math.inf), key))[:top]
        data = np.array([[measure(table[key].get(group, {}), metric) for group in groups] for key in ranked_ids], dtype=float)
        fig, axis = plt.subplots(figsize=(max(7, 1.2 * len(groups)), max(3.4, .36 * len(ranked_ids) + 2.0)),
                                 layout='constrained')
        scale = plt.get_cmap('viridis').with_extremes(bad='#e2e5e8')
        image = axis.imshow(np.ma.masked_invalid(data), aspect='auto', cmap=scale, interpolation='nearest')
        axis.set(xticks=range(len(groups)), xticklabels=list(groups.values()), yticks=range(len(ranked_ids)), yticklabels=ranked_ids,
                 title='Known motifs · common SEA panel')
        axis.tick_params(axis='x', labelrotation=27)
        fig.colorbar(image, label=LABELS[metric] + '  ·  gray = unavailable')
        save(fig, root, 'motif-heatmap')
        return
    left, right = groups
    a, b = groups.values()
    points = [(key, measure(rows.get(left, {}), metric), measure(rows.get(right, {}), metric)) for key, rows in table.items()]
    selected = sorted((point for point in points if any(value is not None for value in point[1:])),
                      key=lambda row: (-max(val for val in row[1:] if val is not None), row[0]))[:top]
    count = max(len(selected), 1)
    fig = plt.figure(figsize=(10.8, max(3.3, 1.85 + .48 * count)), layout='constrained')
    grid = fig.add_gridspec(count, 3, width_ratios=(2.85, 2.15, 6))
    bars = fig.add_subplot(grid[:, 2])
    fig.suptitle(f'{a}  |  {b}\nKnown motifs · common SEA panel', fontsize=13, fontweight='semibold',
                 color='#203548', x=.02, ha='left')
    for i, (key, x, y) in enumerate(selected):
        row = next(iter(table[key].values()))
        caption = fig.add_subplot(grid[i, 0])
        caption.text(0, .6, textwrap.shorten(row['name'] or key, width=30, placeholder='…'),
                     fontsize=10, weight='semibold', color='#203548')
        caption.text(0, .08, key, fontsize=8, color='#535f69')
        caption.set_axis_off()
        logo(fig.add_subplot(grid[i, 1]), matrix(row))
        for side, value in enumerate((x, y)):
            direction = -1 if side == 0 else 1
            if value is not None:
                bars.barh(i, direction * value, color=GROUP_COLORS[side], height=.66)
            else:
                bars.annotate('NA', (0, i), xytext=(direction * 6, 0), textcoords='offset points',
                              ha='right' if side == 0 else 'left', va='center', color='#515b63', fontsize=8)
    if not selected:
        bars.text(.5, .5, 'No evaluated common-panel values', transform=bars.transAxes, ha='center')
    maximum = max((abs(v) for row in selected for v in row[1:] if v is not None), default=1) or 1
    bars.set(xlim=(-maximum * 1.08, maximum * 1.08), yticks=[], ylim=(count-.5, -.5), xlabel=LABELS[metric])
    bars.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{abs(value):g}'))
    bars.axvline(0, color='#545d66', lw=1)
    bars.grid(axis='x', alpha=.24)
    bars.set_title(f'{a}   ←    Group axis    →   {b}', fontsize=9, pad=10)
    style(bars)
    save(fig, root, 'motif-bilateral')

    paired = [(key, x, y) for key, x, y in points if x is not None and y is not None]
    fig, axis = plt.subplots(figsize=(7, 6.65), layout='constrained')
    axis.scatter([row[1] for row in paired], [row[2] for row in paired], s=15, c='#397f8c', alpha=.55,
                 linewidths=0, rasterized=len(paired) > 2500)
    low = min(0, *(v for point in paired for v in point[1:])) if paired else 0
    high = max(1, *(v for point in paired for v in point[1:])) if paired else 1
    limits = (low - (high-low)*.04, high + (high-low)*.12)
    axis.plot(limits, limits, c='#a4adb7', lw=1, linestyle='--', zorder=0)
    budget = min(top, 6)
    extremes = sorted(paired, key=lambda row: (-abs(row[1]-row[2]), row[0]))
    common = sorted(paired, key=lambda row: (-min(row[1:]), -max(row[1:]), row[0]))
    labels, positions = set(), []
    span = limits[1] - limits[0]
    for candidates, count in ((extremes, (budget + 1) // 2), (common, budget // 2)):
        placed = 0
        for key, x, y in candidates:
            if placed >= count:
                break
            if key in labels or any(abs(x-a) < .17 * span and abs(y-b) < .085 * span for a, b in positions):
                continue
            name = next(iter(table[key].values())).get('name')
            caption = key if not name else key + ' · ' + textwrap.shorten(name, width=16, placeholder='…')
            right = x < limits[0] + .64 * span
            axis.annotate(caption, (x, y), xytext=(5 if right else -5, 7),
                          ha='left' if right else 'right', textcoords='offset points', fontsize=7, color='#244454')
            labels.add(key)
            positions.append((x, y))
            placed += 1
    axis.set(xlim=limits, ylim=limits, aspect='equal', xlabel=f'{a}\n{LABELS[metric]}', ylabel=f'{b}\n{LABELS[metric]}',
             title='Known motifs · common SEA panel')
    axis.text(.02, .98, f'{len(paired):,} paired motifs\nIndependent enrichment evidence',
              transform=axis.transAxes, va='top', fontsize=9, color='#475765')
    style(axis)
    save(fig, root, 'motif-scatter')


def alignments(root, matches, top):
    import matplotlib.pyplot as plt

    selected = sorted((row for row in matches if row.get('alignment')), key=lambda row: float(row['q-value']))[:top]
    if not selected:
        return
    fig, axes = plt.subplots(len(selected), 1, figsize=(8.7, 1.6 + 1.8*len(selected)), squeeze=False, layout='constrained')
    fig.suptitle('De novo motif similarity · native Tomtom alignments',
                 fontsize=13, fontweight='semibold', color='#203548')
    for row, axis in zip(selected, axes[:, 0]):
        axis.imshow(plt.imread(root / row['alignment']))
        axis.set_axis_off()
        axis.set_title(f"{row['query_group']} → {row['target_group']}  ·  {row['Query_ID']} → {row['Target_ID']}\n"
                       f"q = {row['q-value']}   •   orientation {row['Orientation']}   •   offset {row['Optimal_offset']}   •   "
                       f"overlap {row['Overlap']} bases", fontsize=9)
    save(fig, root, 'motif-alignments')


def figures(root, groups, terms, panel, matches, *, metric, top, threshold):
    collections = {}

    def matrix(row):
        path = row['matrix_file']
        if path not in collections:
            collections[path] = matrices(root / path, alternate_identity=row['source'] == 'MEME')
        identity = row.get('motif_identity') or (row['name'] if row['source'] == 'MEME' else row['motif_id'])
        return collections[path][identity]['matrix']

    ranked(root, groups, terms, metric, top, threshold, matrix)
    if len(groups) > 1 and panel:
        known_comparison(root, groups, panel, metric, top, matrix)
    alignments(root, matches, top)
