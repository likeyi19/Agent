"""Descriptive summaries shared by AnnData inspection and explicit exploration."""

import numpy as np
import pandas as pd

from agent.tools.analysis.figure_fonts import save_figure

from .categorical import is_continuous

NUMERICAL = ('count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max')
PREVIEW_FIELDS = 24
PREVIEW_CATEGORIES = 16


def finite(series):
    values = series.to_numpy(dtype=float, na_value=np.nan)
    return pd.Series(np.where(np.isfinite(values), values, np.nan), index=series.index)


def scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    if pd.isna(value):
        return None
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value if isinstance(value, (str, int, float, bool)) else str(value)


def category_table(series):
    counts = series.value_counts(sort=False, dropna=True)
    table = counts[counts > 0].rename_axis('category').reset_index(name='count')
    table['denominator_all'] = len(series)
    table['denominator_labeled'] = int(series.notna().sum())
    table['proportion_all'] = table['count'] / len(series)
    table['proportion_labeled'] = table['count'] / table['denominator_labeled']
    return table


def describe(series):
    valid = finite(series)
    return {name: scalar(value) for name, value in valid.describe().items()}


def field_summary(series, *, category_limit=PREVIEW_CATEGORIES):
    distinct = int(series.nunique(dropna=True))
    result = dict(dtype=str(series.dtype), n_values=len(series), n_missing=int(series.isna().sum()),
                  n_unique=distinct)
    if is_continuous(series) and not isinstance(series.dtype, pd.CategoricalDtype):
        result['numerical'] = describe(series)
    elif distinct <= category_limit:
        result['categories'] = records(category_table(series))
    return result


def records(table):
    return [{name: scalar(value) for name, value in zip(table.columns, row)}
            for row in table.itertuples(index=False, name=None)]


def exploration(frame, fields, analysis, *, groupby=None, statistics=()):
    """Return complete long-form descriptive tables on the requested axis."""
    tables = []
    for field in fields:
        series = frame[field]
        groups = frame[groupby] if groupby is not None else None
        if analysis == 'comparison':
            paired = series.notna() & groups.notna()
            matched = series.astype(object).eq(groups.astype(object)) & paired
            pairs = pd.DataFrame(dict(category=series[paired], group=groups[paired]))
            table = pairs.groupby(['group', 'category'], observed=True, sort=False).size().reset_index(name='count')
            table['denominator_all'] = len(series)
            table['denominator_paired'] = int(paired.sum())
            table['denominator_group'] = table.groupby('group', observed=True)['count'].transform('sum')
            table['denominator_category'] = table.groupby('category', observed=True)['count'].transform('sum')
            table['proportion_paired'] = table['count'] / table['denominator_paired']
            table['proportion_group'] = table['count'] / table['denominator_group']
            table['proportion_category'] = table['count'] / table['denominator_category']
            table['n_agree'] = int(matched.sum())
            table['proportion_agree'] = matched.sum() / paired.sum() if paired.any() else None
            table['n_missing_field'] = int(series.isna().sum())
            table['n_missing_group'] = int(groups.isna().sum())
            if table.empty:
                table = pd.DataFrame([dict(count=0, denominator_all=len(series), denominator_paired=0,
                    n_agree=0, n_missing_field=int(series.isna().sum()), n_missing_group=int(groups.isna().sum()))])
            tables.append(table.assign(field=field, group_field=groupby))
            continue

        selected = pd.DataFrame(dict(values=series, group=groups.astype(object) if groups is not None else 'Overall'))
        for group, rows in selected.groupby('group', sort=False, dropna=False):
            values = rows['values']
            common = dict(field=field, group=group, n_total=len(values), n_missing=int(values.isna().sum()),
                          n_unique=int(values.nunique(dropna=True)))
            if analysis == 'counts':
                table = category_table(values)
                if table.empty:
                    table = pd.DataFrame([dict(count=0, denominator_all=len(values), denominator_labeled=0)])
                tables.append(table.assign(**common))
            elif analysis == 'numerical':
                if not is_continuous(values):
                    raise ValueError(f'{field} is not a real numerical field.')
                valid = finite(values)
                numerical = describe(values)
                numerical.update({stat: scalar(valid.agg(stat)) if valid.count() else None
                                  for stat in statistics if stat not in numerical})
                tables.append(pd.DataFrame([dict(common, n_valid=int(valid.count()), **{
                    stat: numerical[stat] for stat in statistics or NUMERICAL})]))
            else:
                tables.append(pd.DataFrame([common]))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def exploration_figure(frame, table, fields, analysis, groupby, path, *, proportion=False):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, max(3.8, len(fields) * 3.4)), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(fields), 1, squeeze=False)[:, 0]
    for field, ax in zip(fields, axes):
        rows = table[table.field == field]
        ax.set_title(field)
        if analysis == 'numerical':
            if groupby is None:
                ax.hist(finite(frame[field]).dropna(), bins='auto', color='#397580')
                ax.set(xlabel=field, ylabel='Observations')
            else:
                data = [(str(group), finite(rows[field]).dropna()) for group, rows in
                        frame.groupby(groupby, sort=False, observed=True, dropna=False)]
                data = [(group, values) for group, values in data if len(values)]
                if data:
                    ax.boxplot([values for _, values in data], tick_labels=[group for group, _ in data])
                ax.set(xlabel=groupby, ylabel=field)
        elif analysis == 'comparison' and 'category' in rows:
            matrix = rows.pivot(index='group', columns='category', values='count').fillna(0)
            image = ax.imshow(matrix, aspect='auto', cmap='Blues')
            ax.set(xticks=range(len(matrix.columns)), xticklabels=matrix.columns,
                   yticks=range(len(matrix.index)), yticklabels=matrix.index, xlabel=field, ylabel=groupby)
            fig.colorbar(image, ax=ax, label='Paired observations')
        elif analysis == 'counts' and 'category' in rows:
            measure = 'proportion_all' if proportion else 'count'
            if groupby is None:
                ax.barh(rows.category.astype(str), rows[measure], color='#397580')
            else:
                composition = rows.assign(group=rows.group.map(lambda v: scalar(v) if pd.notna(v) else 'Missing group'))
                matrix = composition.pivot(index='group', columns='category', values=measure).reindex(
                    index=composition.group.drop_duplicates()).fillna(0)
                matrix.plot.barh(stacked=True, ax=ax, ylabel=groupby)
                ax.invert_yaxis()
                ax.legend(title=field, loc='center left', bbox_to_anchor=(1.02, .5))
            ax.set_xlabel('Proportion of all observations in group' if proportion else 'Observations')
        else:
            ax.text(.5, .5, 'No observed values for this figure', ha='center', va='center', transform=ax.transAxes)
        if analysis == 'comparison' or analysis == 'numerical':
            ax.tick_params(axis='x', labelrotation=35)
    save_figure(fig, path, dpi=140)



def relationships(columns):
    """Bounded cell-aligned comparisons for low-cardinality inspection fields."""
    from itertools import combinations

    result = []
    for (left, first), (right, second) in combinations(columns.items(), 2):
        available = first.notna() & second.notna()
        if not available.any():
            continue
        paired = pd.DataFrame(dict(left=first[available], right=second[available]))
        matched = int(paired.left.astype(object).eq(paired.right.astype(object)).sum())
        pairs = paired.groupby(['left', 'right'], observed=True, sort=False).size().reset_index(name='count')
        n_paired = len(paired)
        left_to_right = bool(pairs.groupby('left', observed=True).size().le(1).all())
        right_to_left = bool(pairs.groupby('right', observed=True).size().le(1).all())
        relation = dict(left=left, right=right, n_paired=n_paired, n_agree=matched,
                        left_to_right_unique=left_to_right, right_to_left_unique=right_to_left)
        if matched != n_paired and (left_to_right or right_to_left):
            relation['correspondence'] = records(pairs)
        result.append(relation)
    return result
