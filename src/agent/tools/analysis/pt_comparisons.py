"""Tabulate accepted PT comparisons. Run as a module with the result directory to audit read-only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def training_role(item):
    role = item.get('training_role')
    return role if role in ('supervised', 'held_out') else 'unknown'


def comparison_table(metrics, changes):
    rows = []
    for item in metrics['comparisons']:
        context = item['context']
        frame = changes
        if not frame.empty:
            match = frame.context.isna() if context is None else frame.context.astype(str).eq(str(context))
            frame = frame.loc[match & frame.target_gene.eq(item['target_gene'])]
        top = frame.loc[frame.top1000] if len(frame) else frame
        delta = top.measured_change if len(top) else np.empty(0)
        common = {k:item.get(k) for k in ('context', 'target_gene', 'target_hgnc_id', 'status',
            'predicted_cells', 'control_cells', 'measured_perturbed_cells', 'pearson_top1000')}
        common.update(training_role=training_role(item), overall=len(top), positive=int((delta > 0).sum()), negative=int((delta < 0).sum()),
                      zero=int((delta == 0).sum()), zero_measured_mean=int((top.measured_mean == 0).sum()) if len(top) else 0)
        for n, entry in sorted(item.get('direction_accuracy', {None:None}).items(), key=lambda pair: int(pair[0] or 0)):
            row = dict(common, requested_per_direction=n)
            if entry:
                for side in ('up', 'down'):
                    row.update({side + '_' + k:entry[side][k] for k in ('count', 'correct', 'accuracy')})
                row.update(combined_count=row['up_count'] + row['down_count'],
                           combined_correct=row['up_correct'] + row['down_correct'],
                           combined_accuracy=entry['combined'], complete=entry['complete'])
            rows.append(row)
    return pd.DataFrame(rows)


def audit(root):
    """Recheck the exported union, including incomplete groups, without reopening cell matrices."""
    metrics = json.loads((root/'metrics.json').read_text())
    path = root/'pt-da.tsv.gz'
    changes = pd.read_csv(path, sep='\t', keep_default_na=False, dtype={'context':str,'target_gene':str},
                          float_precision='round_trip') if path.exists() else pd.DataFrame()
    if len(changes):
        changes.loc[changes.context == '', 'context'] = None
    table = comparison_table(metrics, changes)
    counted = 0
    def check(actual, expected):
        if expected is None:
            if not pd.isna(actual):
                raise ValueError('Expected undefined statistic')
        else:
            np.testing.assert_allclose(actual, expected, atol=1e-10)
    for item in metrics['comparisons']:
        if item['status'] != 'evaluated':
            continue
        if changes.empty:
            check(0, item['top_da_features'])
            check(item['pearson_top1000'], None)
            for entry in item['direction_accuracy'].values():
                for side in ('up','down'):
                    check(entry[side]['count'], 0)
                    check(entry[side]['correct'], 0)
                    check(entry[side]['accuracy'], None)
                check(entry['combined'], None)
                check(entry['complete'], False)
            continue
        subset = changes[(changes.target_gene == item['target_gene']) &
            (changes.context.isna() if item['context'] is None else changes.context.eq(str(item['context'])))]
        if not subset.feature_index.is_unique:
            raise ValueError('Repeated decoder feature')
        counted += len(subset)
        for key in ('predicted', 'measured'):
            check(subset[key+'_mean'] - subset.control_mean, subset[key+'_change'])
        if 'pvals_adj' in subset:
            ranked = subset.sort_values(['pvals_adj', 'da_rank'])
            check(ranked.head(1000).da_rank, np.arange(min(len(ranked), 1000)) + 1)
            directional = subset.sort_values(['pvals_adj', 'direction_rank'])
            direction = directional.logfoldchanges
        else:
            # Older downloads used signed DA scores.
            check(np.sign(subset.da_score), np.sign(subset.measured_change))
            ranked = subset.sort_values(['da_score','feature_index'], key=lambda s: -abs(s) if s.name=='da_score' else s)
            directional, direction = ranked, ranked.measured_change
        check(ranked.top1000, np.arange(len(ranked)) < 1000)
        top = ranked.head(1000)
        check(len(top), item['top_da_features'])
        defined = len(top) == 1000 and top.measured_mean.nunique() > 1 and top.predicted_mean.nunique() > 1
        check(top.measured_mean.corr(top.predicted_mean) if defined else None, item['pearson_top1000'])
        for n, entry in item['direction_accuracy'].items():
            hits = total = 0
            for sign, side in ((1,'up'),(-1,'down')):
                chosen = directional[sign*direction > 0].head(int(n))
                if 'direction_rank' in chosen:
                    check(chosen.direction_rank, np.arange(len(chosen)) + 1)
                correct = (sign*chosen.predicted_change > 0).sum()
                check(correct, entry[side]['correct'])
                check(len(chosen), entry[side]['count'])
                check(correct / len(chosen) if len(chosen) else None, entry[side]['accuracy'])
                hits += correct
                total += len(chosen)
            check(hits / total if total else None, entry['combined'])
            if entry['complete'] is not (total == 2 * int(n)):
                raise ValueError('Direction completeness differs from the measured counts')
    check(counted, len(changes))
    defined = [r['pearson_top1000'] for r in metrics['comparisons'] if r.get('pearson_top1000') is not None]
    check(len(defined), metrics['defined_top1000_comparisons'])
    check(np.mean(defined) if defined else None, metrics['macro_pearson_top1000'])
    for n, summary in metrics['macro_direction_accuracy'].items():
        selected = table.loc[table.requested_per_direction == n]
        check(selected['complete'].sum() if len(selected) else 0, summary['complete_comparisons'])
        for side in ('up','down','combined'):
            values = table.loc[table.requested_per_direction == n].get(side + '_accuracy', pd.Series(dtype=float))
            check(values.count(), summary[side]['defined'])
            check(values.mean(), summary[side]['mean'])
    return table


if __name__ == '__main__':
    import sys
    audit(Path(sys.argv[1])).to_csv(sys.stdout, sep='\t', index=False)
