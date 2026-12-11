"""Plot list-specific native significance and leave unreported cells unscored."""

from decimal import Decimal
import math

from agent.tools.analysis.figure_fonts import save_figure


def _strength(row):
    if row.get('log10_p') is not None:
        return -row['log10_p']
    p = Decimal(row.get('p_value') or 0)
    return float(-p.log10()) if p else None


def render(root, lists, rows, limit):
    from matplotlib import pyplot as plt

    names = list(lists)
    terms = {}
    for row in rows:
        entry = terms.setdefault(row['term_id'], (row['description'], {}))
        strength = _strength(row)
        if strength is not None:
            entry[1][row['list_name']] = strength
    terms = [(term, label, scores) for term, (label, scores) in terms.items() if scores]
    if not terms:
        return
    terms.sort(key=lambda item: (-max(item[2].values()), item[0]))
    terms = terms[:limit]
    if len(names) == 2:
        first, second = names
        terms.sort(key=lambda item: (len(item[2]) != 2, item[2][second] - item[2][first]
                                    if len(item[2]) == 2 else -max(item[2].values()), item[0]))
    title = 'TF-target enrichment' if len(names) == 1 else 'Reported TF-target enrichment across lists'
    fig, ax = plt.subplots(figsize=(10, max(3.6, .37 * len(terms) + 2)))
    try:
        scale = -math.log10(.05)
        ax.axvline(scale, color='#777777', linestyle='--', linewidth=1, label='Raw P = 0.05')
        if len(names) == 2:
            for y, (_, _, scores) in enumerate(terms):
                if len(scores) == 2:
                    ax.plot([scores[first], scores[second]], [y, y], color='#97a3ae', linewidth=1.5)
        for index, name in enumerate(names):
            plotted = [(scores[name], y) for y, (_, _, scores) in enumerate(terms) if name in scores]
            xs, ys = zip(*plotted) if plotted else ((), ())
            ax.scatter(xs, ys, marker=('o', 'D', '^', 's', 'v')[index % 5], label=lists[name]['label'])
        descriptions = [label for _, label, _ in terms]
        ax.set_yticks(range(len(terms)), [f'{label} ({term})' if descriptions.count(label) > 1 else label
                                         for term, label, _ in terms])
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        ax.set_xlabel('Native enrichment significance (−log₁₀ raw P)')
        ax.set_title(title)
        ax.legend(loc='upper left', bbox_to_anchor=(0, -.13), frameon=False, fontsize='small')
        fig.tight_layout()
        save_figure(fig, root/'tf-targets.png', dpi=155, bbox_inches='tight')
        save_figure(fig, root/'tf-targets.pdf', bbox_inches='tight')
    finally:
        plt.close(fig)
