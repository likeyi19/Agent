"""Render accepted EpiZoo variant evidence without invoking the model."""

from pathlib import Path
import json

from agent.tools.analysis.figure_fonts import save_figure
from agent.tools.models.scientific_figures import umap_point_size


def _signed_colors(values):
    return ['#a84037' if v < 0 else '#18739a' if v > 0 else '#787878' for v in values]


def _match_label(record, match):
    alleles = f" {record['ref']}>{record['alt']}" if record.get('ref') and record.get('alt') else ''
    return f"{record['id']}{alleles} [{match}]"


def genomic_positions(genomic):
    contigs = list(dict.fromkeys(genomic['chrom']))
    offsets = {}
    cursor = 0
    for chrom in contigs:
        positions = genomic.loc[genomic['chrom'] == chrom, 'pos'].astype(int)
        offsets[chrom] = (int(positions.min()), cursor, int(positions.max()-positions.min()))
        cursor += offsets[chrom][2] + 1
    spacing = max(cursor*.045, 1)
    x = [int(r.pos)-offsets[r.chrom][0]+offsets[r.chrom][1]+contigs.index(r.chrom)*spacing
         for r in genomic.itertuples()]
    ticks = [offsets[chrom][1]+offsets[chrom][2]/2+i*spacing for i, chrom in enumerate(contigs)]
    return x, contigs, ticks, offsets[contigs[0]][0]


def render(root, options):
    import h5py
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Patch, Rectangle

    root = Path(root)
    with (root/'variant-evidence.json').open(encoding='utf-8') as stream:
        matches = json.load(stream)['scored_candidates']
    if not matches:
        return
    displayed, limit = options['figure_match'], options['figure_limit']
    if not 1 <= displayed <= len(matches) or limit < 1:
        raise ValueError('Choose a published variant–cCRE match and a positive figure limit.')
    table = pd.read_csv(root/'variant-effects.tsv.gz', sep='\t', dtype={'id': str, 'population': str},
                        keep_default_na=False)
    signed = 'signed_mean_local_log2_fold_change'
    record = matches[displayed-1]
    title = f"{_match_label(record, displayed)} · {record['ccre']}"

    def save(fig, name):
        save_figure(fig, root/(name + '.png'), dpi=160, bbox_inches='tight')
        plt.close(fig)

    ref, alt = record['ref_sequence'], record['alt_sequence']
    from epizoo.inference.mutation_encoding import mutation_spans

    correspondence, spans = mutation_spans(ref, alt, record.get('offset'))
    encoding = record.get('encoding_evidence')
    flank = 12
    fig, ax = plt.subplots(figsize=(10, 2.4), layout='constrained')
    for y, (label, dna, allele_spans) in enumerate(zip(('REF', 'ALT'), (ref, alt), spans)):
        start, end = allele_spans[0] if allele_spans else (0, 0)
        lower, upper = max(0, start-flank), min(len(dna), end+flank, start+33)
        ax.text(-1.8, y, label, ha='right', va='center')
        for index in range(lower, upper):
            x = index - start
            if allele_spans and any(left <= index < right for left, right in allele_spans):
                ax.add_patch(Rectangle((x-.48, y-.33), .96, .66, color='#f1c67c', lw=0))
            ax.text(x, y, dna[index], va='center', ha='center', fontfamily='monospace')
        if allele_spans and start == end:
            ax.plot([-.5, -.5], [y-.30, y+.30], color='#a84037', lw=2)
    if correspondence == 'ambiguous_indel_correspondence':
        caption = 'Indel placement is ambiguous'
    elif encoding:
        ref_status, alt_status = (encoding[allele]['alteration_status'].replace('_', ' ')
                                 for allele in ('reference', 'alternative'))
        caption = f'Effective tokens · REF {ref_status} · ALT {alt_status}'
        if encoding['effective_inputs_identical']:
            caption += ' · identical model inputs'
    else:
        caption = 'SEAM encoding coverage was not recorded'
    ax.text(0, 1.64, caption, ha='center', va='center')
    ax.set(xlim=(-flank-4, 26), ylim=(1.95, -.65), title=title)
    ax.axis('off')
    save(fig, 'sequence')

    lead = table.sort_values(['rank', 'population', 'match']).head(limit).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, max(3.2, .26*len(lead)+1.6)), layout='constrained',
                            gridspec_kw={'width_ratios': (1, 2)})
    axes[0].hist(table[signed], bins='auto', color='#4e7180')
    axes[0].axvline(0, color='0.5', lw=1)
    axes[0].set(xlabel='Signed local log₂ fold change', ylabel='Variant–cCRE effects')
    labels = [f'{_match_label(matches[row.match-1], row.match)} · {row.population}' for row in lead.itertuples()]
    axes[1].barh(range(len(lead)), lead['directional_loa'], color=_signed_colors(lead[signed]))
    axes[1].set(yticks=range(len(lead)), yticklabels=labels, xlabel='Directional LoA (−mean local log₂ fold change)',
                title='Ranked by directional LoA within each population')
    axes[1].axvline(0, color='0.5', lw=1)
    directions = [('Decrease', -1), ('Unchanged', 0), ('Increase', 1)]
    present = set(np.sign(lead[signed]))
    axes[1].legend(handles=[Patch(color=_signed_colors([sign])[0], label=label)
                            for label, sign in directions if sign in present], loc='lower right')
    save(fig, 'ranking')

    def scale(values):
        extent = max(float(np.max(np.abs(values))), 1e-12)
        return TwoSlopeNorm(vmin=-extent, vcenter=0, vmax=extent)

    if table['population'].nunique() > 1:
        selection = table.groupby('match', sort=False)['directional_loa'].max().nlargest(limit).index
        matrix = table.pivot(index='match', columns='population', values=signed).loc[selection]
        fig, ax = plt.subplots(figsize=(max(5.5, 1.2*len(matrix.columns)), max(2.8, .27*len(matrix)+1.5)),
                               layout='constrained')
        im = ax.imshow(matrix, aspect='auto', cmap='RdBu', norm=scale(matrix.to_numpy()))
        ax.set(xticks=range(len(matrix.columns)), xticklabels=matrix.columns,
               yticks=range(len(matrix)), yticklabels=[_match_label(matches[i-1], i) for i in matrix.index])
        ax.tick_params(axis='x', labelrotation=35)
        fig.colorbar(im, ax=ax, label='Signed local log₂ fold change')
        save(fig, 'populations')

    genomic = table[table['chrom'] != ''].copy()
    if not genomic.empty:
        if 'resolved_chrom' in genomic:
            genomic['chrom'] = genomic['resolved_chrom'].where(genomic['resolved_chrom'] != '', genomic['chrom'])
        x, contigs, ticks, first = genomic_positions(genomic)
        fig, ax = plt.subplots(figsize=(9, 3.7), layout='constrained')
        ax.scatter(x, genomic['directional_loa'], c=_signed_colors(genomic[signed]), s=24, alpha=.75)
        ax.axhline(0, color='0.5', lw=1)
        ax.set(xticks=ticks, xticklabels=contigs, xlabel='Genomic position within chromosome',
               ylabel='Directional LoA (−mean local log₂ fold change)')
        if len(contigs) == 1:
            from matplotlib.ticker import FuncFormatter
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda tick, _: f'{int(tick)+first:,}'))
            ax.set_xlabel(f'{contigs[0]} position (1-based)')
        save(fig, 'genomic')

    with h5py.File(root/'cell-effects.h5') as data:
        point = data[f'matches/{displayed}/point'][:]
        fig, ax = plt.subplots(figsize=(6, 4), layout='constrained')
        if 'X_umap' in data:
            coords = data['X_umap'][:]
            im = ax.scatter(*coords.T, c=point, cmap='RdBu', norm=scale(point), s=umap_point_size(len(coords)))
            ax.set(xlabel='Existing UMAP 1', ylabel='Existing UMAP 2')
            fig.colorbar(im, ax=ax, label='Cell-local log₂ fold change')
        else:
            ax.hist(point, bins='auto', color='#4e7180')
            ax.axvline(0, color='0.5', lw=1)
            ax.set(xlabel='Cell-local log₂ fold change', ylabel='Cells')
        ax.set_title(title)
        save(fig, 'cells')
