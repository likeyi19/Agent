"""Categorical flow figure from the same observed counts used in DE-1."""
from collections import Counter
from html import escape

import pandas as pd

from .categorical import _labels, label_token, matching_positions, selected_observations
from .figure_fonts import SANKEY_FONT_FAMILY, optional_plot
from .sequence_prediction import write


def sankey(ids, fields, vectors, sources, root, *, plot=True, classification=False):

    ids = tuple(ids)
    if len(fields) < 2 or not len(fields) == len(vectors) == len(sources) or not ids:
        raise ValueError('Select at least two ordered categorical stages and a nonempty cell population.')
    nodes, links, stages = [], [], []
    previous = None
    for stage, (field, vector, source) in enumerate(zip(fields, vectors, sources)):
        vector = vector.astype(object)
        missing = vector.isna() | vector.map(lambda x: isinstance(x, str) and not x.strip())
        observed = set(map(str, vector[~missing]))
        marker = '[Missing observation]'
        while marker in observed:
            marker += '*'
        vector[missing] = marker
        stages.append(dict(stage=stage + 1, field=field, source_sha256=source['sha256'],
                           missing_cells=int(missing.sum())))
        # Vectors already share the selected axis. Only the adjacent link counts are needed.
        tokens, labels, _ = _labels(vector)
        frequencies = Counter(tokens)
        lookup = {}
        for token, value in labels.items():
            lookup[token] = len(nodes)
            nodes.append(dict(stage=stage + 1, label=value, count=frequencies[token]))
        current = [lookup[token] for token in tokens]
        if previous is not None:
            pairs = Counter(zip(previous, current, strict=True))
            links.extend(dict(source=a, target=b, count=n) for (a, b), n in sorted(pairs.items()))
        previous = current
    data = dict(n_cells=len(ids), stages=stages, nodes=nodes, links=links)
    write(root / 'sankey.json', data)
    pd.DataFrame([dict(from_stage=nodes[row['source']]['stage'], from_label=nodes[row['source']]['label'],
                       to_stage=nodes[row['target']]['stage'], to_label=nodes[row['target']]['label'],
                       cells=row['count']) for row in links]).to_csv(root / 'sankey.tsv', sep='\t', index=False)
    if plot:
        with optional_plot(root):
            figure = sankey_figure(data, classification=classification)
            figure.write_image(root / 'sankey.png', scale=2)
            figure.write_image(root / 'sankey.svg')
    return data


def sankey_figure(data, *, classification=False):
    headings = ('Reference labels', 'Predicted labels') if classification else [s['field'] for s in data['stages']]
    from matplotlib.colors import to_rgba
    from plotly.graph_objects import Figure, Sankey
    from agent.report.visualization import _categorical_palette

    nodes, links = data['nodes'], data['links']
    category = [label_token(node['label'], source='Sankey', allow_boolean=True) for node in nodes]
    labels = {key: str(node['label']).casefold() for key, node in zip(category, nodes)}
    kinds = sorted(labels, key=lambda key: (labels[key], key))
    # Use the distinct hues before the paired lighter shades from the shared palette.
    base = _categorical_palette(max(20, len(kinds)))
    palette = dict(zip(kinds, (*base[:20:2], *base[1:20:2], *base[20:])))
    rank = {key: i for i, key in enumerate(kinds)}
    colors = [palette[key] for key in category]
    stages = [[] for _ in headings]
    for index, node in enumerate(nodes):
        stages[node['stage'] - 1].append(index)
    max_nodes = max(map(len, stages))
    height, gap = max(520, 170 + 28 * max_nodes), 14
    plot_height = height - 124
    units = (plot_height - (max_nodes - 1) * gap) / data['n_cells']
    stage_x = [0.02 + .96 * i / (len(stages) - 1) for i in range(len(stages))]
    x, y = [0.] * len(nodes), [0.] * len(nodes)
    for column, stage in zip(stage_x, stages):
        top = (max_nodes - len(stage)) * gap / 2
        for i in sorted(stage, key=lambda i: rank[category[i]]):
            size = nodes[i]['count'] * units
            x[i], y[i] = column, (top + size / 2) / plot_height
            top += size + gap

    link_colors = []
    for row in links:
        red, green, blue, alpha = to_rgba(colors[row['source']], .32)
        link_colors.append(f'rgba({red * 255:.0f},{green * 255:.0f},{blue * 255:.0f},{alpha})')
    figure = Figure(Sankey(arrangement='fixed', node=dict(
        x=x, y=y, label=[escape(str(node['label'])) for node in nodes], pad=gap, thickness=11,
        line=dict(width=0), color=colors, hovertemplate='%{label}<br>%{value:,} cells<extra></extra>'),
        link=dict(source=[row['source'] for row in links], target=[row['target'] for row in links],
                  value=[row['count'] for row in links], color=link_colors,
                  line=dict(color='rgba(255,255,255,.6)', width=.35),
                  hovertemplate='%{source.label} → %{target.label}<br>%{value:,} cells<extra></extra>')))
    longest = max(len(str(node['label'])) for node in nodes)
    figure.update_layout(
        title=dict(text=f"Categorical correspondence · {data['n_cells']:,} cells", x=.04, y=1,
                   font=dict(size=19), pad=dict(t=22)),
        width=max(780, (len(stages) - 1) * max(255, min(440, longest * 10)) + 380),
        height=height, margin=dict(l=60, r=60, t=100, b=24),
        font=dict(family=SANKEY_FONT_FAMILY, color='#243547', size=13), paper_bgcolor='white')
    repetitions = Counter(headings)
    for i, (column, heading) in enumerate(zip(stage_x, headings)):
        anchor = 'left' if i == 0 else 'right' if i == len(stages) - 1 else 'center'
        if repetitions[heading] > 1:
            heading = f'{i + 1}. {heading}'
        figure.add_annotation(x=column, y=1.04, xref='paper', yref='paper', xanchor=anchor,
                              yanchor='bottom', text=f'<b>{escape(heading)}</b>',
                              showarrow=False, font=dict(size=14))
    return figure


FLOW_SOURCES = dict(dataset='input_path', reference='reference_path')


def flow_stages(args):
    import json

    stages = args.get('label_stages', ())
    if isinstance(stages, str):
        stages = stages.strip()
        stages = json.loads(stages) if stages.startswith('[') else [field.strip() for field in stages.split(',')]
    if not isinstance(stages, (list, tuple)) or any(not isinstance(stage, str) for stage in stages):
        raise ValueError('Select an ordered list of categorical fields.')
    result = []
    for stage in stages:
        source, sep, field = stage.partition(':')
        index = source.removeprefix('source.')
        if sep and source.startswith('source.') and index.isascii() and index.isdecimal():
            result.append((source, field))
            continue
        role, dot, name = stage.partition('.')
        if not dot or role not in FLOW_SOURCES:
            role, name = 'dataset', stage
        result.append((role, name))
    if len(result) < 2 or any(not field for _, field in result):
        raise ValueError('Select at least two ordered categorical fields.')
    return result


def prepare_stages(arguments, context):
    from agent.orchestration.scientific_inputs import (
        ScientificDiagnostic, ScientificInputRequired, parameter_requirements)
    from .categorical import has_field
    missing = []
    try:
        stages = flow_stages(arguments)
    except ValueError as error:
        raise ScientificDiagnostic('METADATA_FIELD_UNAVAILABLE', str(error)) from error
    captured = {role for role, _ in stages if role not in FLOW_SOURCES}
    if captured:
        from agent.application.dialogue_execution import captured_input_group
        from agent.tools._file_identity import checked_file
        group = captured_input_group(context.interaction)
        sources = {}
        for role in sorted(captured):
            index = int(role.removeprefix('source.'))
            if group is None or index >= len(group.members) or group.members[index]['input_type'] != 'h5ad':
                raise ScientificDiagnostic('METADATA_FIELD_UNAVAILABLE',
                    f'Select a captured H5AD for categorical stage source {role}.')
            source = group.members[index]
            sources[role] = dict(path=source['source_path'], sha256=source['source_sha256'])
            checked_file(source['source_path'], source['source_sha256'])
        arguments = dict(arguments, stage_sources=sources)
    for role, field in stages:
        if role in captured:
            if not has_field(sources[role]['path'], field):
                raise ScientificDiagnostic('METADATA_FIELD_UNAVAILABLE', f'{role} has no observation field {field}.')
            continue
        key = FLOW_SOURCES[role]
        if key not in arguments:
            missing.append(key)
            continue
        observed = context.existing(arguments[key])
        if observed is not None:
            if not has_field(observed.path, field):
                raise ScientificDiagnostic('METADATA_FIELD_UNAVAILABLE', f'{role} has no observation field {field}.')
    if missing:
        raise ScientificInputRequired(*parameter_requirements(context.tool, tuple(dict.fromkeys(missing))), bindings=arguments)
    return arguments


def aligned_sankey(args, sources, root):
    import h5py

    by_path = {pin['path']: pin for pin in sources}
    primary = args['input_path']
    columns = {primary: []}
    labels, pins = [], []
    for role, field in flow_stages(args):
        path = (args[FLOW_SOURCES[role]] if role in FLOW_SOURCES
                else args.get('stage_sources', {}).get(role, {}).get('path'))
        if path is None:
            raise ValueError(f'Select an exact file for categorical stage source {role}.')
        columns.setdefault(path, []).append(field)
        labels.append(field)
        pins.append(by_path[path])
    frames = {}
    for path, fields in columns.items():
        with h5py.File(path, 'r') as handle:
            frame = selected_observations(handle, fields)
        if path == primary:
            ids = frame.index
        else:
            frame = frame.iloc[matching_positions(ids, frame.index, source='Sankey')]
        frames[path] = frame
    vectors = [frames[pin['path']][field] for pin, field in zip(pins, labels)]
    return sankey(ids, labels, vectors, pins, root, plot=args.get("plot", True))
