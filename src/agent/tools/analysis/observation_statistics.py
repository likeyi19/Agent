"""Descriptive statistics of AnnData observation and feature metadata."""

from importlib.metadata import version
from pathlib import Path

from agent.schemas.verification_authority import AuthorityError, digest
from agent.tools.data.authority_context import current

from agent.tools.analysis.figure_fonts import save_figure

from .native_matrix import _pins, arguments
from .native_publication import NativePublication
from .sequence_prediction import write

TOOL = 'summarize_cell_observations'
KIND = 'observation_statistics'
CONTRACT = 'observation-statistics.v1'
POLICY = 'observation-statistics-v1'
VERIFIER = dict(id='agent.observation_statistics', compatibility_version='1')
STATISTICS = ('mean', 'median', 'min', 'max', 'sum', 'std', 'var')
ANALYSES = ('summary', 'counts', 'numerical', 'comparison')
DELIVERY_FILES = {
    'statistics.tsv': ('Metadata statistics and counts', 'text/tab-separated-values; charset=utf-8'),
    'statistics.png': ('Metadata statistics figure', 'image/png'),
    'metadata.json': ('Fields, statistics and source provenance', 'application/json'),
    'sankey.png': ('Aligned categorical label flows', 'image/png'),
    'sankey.tsv': ('Exact categorical flow counts', 'text/tab-separated-values; charset=utf-8'),
    'sankey.json': ('Ordered stages and categorical flow evidence', 'application/json'),
}
RESULT_FIELDS = dict(status=(str,), contract_version=(str,), manifest_path=(str,), manifest_sha256=(str,),
                     n_cells=(int,), n_groups=(int,), parameters=(dict,), source_identity=(dict,),
                     software_versions=(dict,), statistics=(list,), limitations=(str,))


FACT_FIELDS = ('n_cells', 'n_groups', 'parameters', 'source_identity', 'software_versions',
               'statistics', 'limitations')


def files(manifest):
    figure = manifest['arguments'].get('figure')
    if figure == 'sankey':
        return ('statistics.tsv', 'metadata.json', 'sankey.png', 'sankey.tsv', 'sankey.json')
    return ('statistics.tsv', 'metadata.json', *(('statistics.png',) if figure in ('plot', 'proportion') else ()))


publication = NativePublication(tool=TOOL, kind=KIND, contract=CONTRACT,
    profile=digest(dict(contract=CONTRACT, method='pandas observed groups of finite numeric observations')),
    verifier=VERIFIER, files=files, arguments=arguments, outputs={})
load, result = publication.load, publication.result


def aggregate(obs, groupby, value_field, statistic):
    import numpy as np
    from pandas import DataFrame
    from .categorical import _labels, is_continuous

    if statistic not in STATISTICS or not is_continuous(obs[value_field]):
        raise ValueError('Select a supported statistic and a numerical observation field.')
    _labels(obs[groupby])
    values = obs[value_field].to_numpy(dtype=float, na_value=np.nan)
    work = DataFrame(dict(group=obs[groupby].astype(object).to_numpy(), value=np.where(np.isfinite(values), values, np.nan)))
    grouped = work.groupby('group', sort=False, dropna=False).value
    table = grouped.agg(total_count='size', valid_count='count', value=statistic).reset_index()
    table.loc[(table.valid_count == 0) | ~np.isfinite(table.value), 'value'] = np.nan
    return table


def _figure(table, path, groupby, field, statistic):
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(8, max(3, .34 * len(table) + 1.8)), layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    rows = np.arange(len(table))
    valid = table.value.notna().to_numpy()
    ax.barh(rows[valid], table.loc[valid, 'value'], color='#397580')
    from pandas import isna
    ax.set(yticks=rows, yticklabels=[str(v) if not isna(v) else 'Missing group' for v in table.group],
           xlabel=f'{statistic.capitalize()} of {field}', ylabel=groupby)
    ax.invert_yaxis()
    for row in rows[~valid]:
        ax.text(.02, row, 'Unavailable', transform=ax.get_yaxis_transform(), va='center', color='#555')
    save_figure(fig, path, dpi=140)


def execute(values, execution_identity=None):
    from agent.tools._native_process import call

    return call(TOOL, dict(values=arguments(values), execution_identity=execution_identity), lambda: _execute(values, execution_identity))


def _execute(values, execution_identity):
    import h5py
    from .categorical import selected_observations

    args = arguments(values)
    root = Path(args['output_dir'])
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError('Grouped statistics destination must be empty.')
    paths = [args['input_path']]
    sources = _pins(paths)
    source, = sources
    if args.get('input_sha256', source['sha256']) != source['sha256']:
        raise AuthorityError('Selected observation file changed.')
    from .metadata_statistics import exploration, exploration_figure, records

    groupby = args.get('groupby')
    analysis = args.get('analysis')
    axis = args.get('axis', 'obs')
    legacy = analysis is None and axis == 'obs' and groupby is not None and args.get('value_field') is not None and args.get('statistic') is not None
    fields = args.get('fields', args.get('value_field'))
    statistics = args.get('metrics', args.get('statistic', ()))
    fields = [fields] if isinstance(fields, str) else list(fields or ())
    statistics = [statistics] if isinstance(statistics, str) else list(statistics)
    analysis = analysis or ('numerical' if statistics else 'summary')
    if (analysis not in ANALYSES or axis not in ('obs', 'var')
            or analysis == 'comparison' and not groupby or any(stat not in STATISTICS + ('count', '25%', '50%', '75%') for stat in statistics)):
        raise ValueError('Select applicable metadata analysis, axis, fields and statistics.')
    figure = args.get('figure')
    if figure and (figure not in ('plot', 'proportion') or analysis == 'summary'
                   or figure == 'proportion' and analysis != 'counts'):
        raise ValueError('Select a figure compatible with the requested metadata analysis.')
    with h5py.File(source['path'], 'r') as handle:
        if not fields:
            fields = [str(name) for name in handle[axis].attrs['column-order'] if name != groupby]
        selected = tuple(dict.fromkeys([*fields, *([groupby] if groupby else [])]))
        obs = selected_observations(handle, selected, axis=axis)
        n_cells = len(handle['obs'][handle['obs'].attrs['_index']])
    if legacy:
        value_field, statistic = args['value_field'], args['statistic']
        table = aggregate(obs, groupby, value_field, statistic)
        parameters = {k: args[k] for k in ('groupby', 'value_field', 'statistic')}
        if figure:
            _figure(table, root / 'statistics.png', groupby, value_field, statistic)
        n_groups = len(table)
    else:
        table = exploration(obs, fields, analysis, groupby=groupby, statistics=statistics)
        parameters = dict(axis=axis, analysis=analysis, fields=fields, groupby=groupby,
                          metrics=statistics, n_entities=len(obs), n_records=len(table))
        if figure:
            exploration_figure(obs, table, fields, analysis, groupby, root / 'statistics.png',
                               proportion=figure == 'proportion')
        n_groups = int(obs[groupby].nunique(dropna=False)) if groupby else 1
    table.to_csv(root / 'statistics.tsv', sep='\t', index=False, na_rep='')
    rows = records(table.iloc[:48])
    summary = dict(status='success', contract_version=CONTRACT, n_cells=n_cells,
        n_groups=n_groups,
        parameters=parameters,
        source_identity=dict(sha256=source['sha256'], size_bytes=source['size_bytes']),
        software_versions=dict(pandas=version('pandas')), statistics=rows,
        limitations='Descriptive statistics use finite values only. Total counts include unavailable values. Empty or undefined statistics are unavailable. Standard deviation and variance use sample degrees of freedom.')
    write(root / 'metadata.json', dict(summary=summary))
    if _pins(paths) != sources:
        raise AuthorityError('Selected observation file changed during aggregation.')
    manifest = root / 'manifest.json'
    value = dict(contract=CONTRACT, profile=publication.profile, arguments=args, execution_identity=execution_identity,
                 native_completion='succeeded', result=summary, sources=sources)
    sha = write(manifest, dict(value, files=_pins(root / name for name in files(value))))
    if current() is not None:
        current().register_execution(KIND, root, execution_identity)
    return publication.verify_publication(manifest, expected_sha256=sha)


def summarize_cell_observations(input_path, output_dir, groupby=None, value_field=None,
                                statistic=None, figure=None, input_sha256=None, *,
                                axis=None, analysis=None, fields=None, metrics=None):
    input_path, output_dir = str(input_path), str(output_dir)
    return execute({name: value for name, value in locals().items() if value is not None})
