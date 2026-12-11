"""Categorical flow figure from the same observed counts used in DE-1."""
from itertools import pairwise
from html import escape

import pandas as pd

from .categorical import association, counts, label_token
from .sequence_prediction import write


def sankey(ids, fields, vectors, sources, root):
    from plotly.graph_objects import Figure, Sankey

    ids = tuple(ids)
    if len(fields) < 2 or not len(fields) == len(vectors) == len(sources) or not ids:
        raise ValueError('Select at least two ordered categorical stages and a nonempty cell population.')
    nodes, links, stages = [], [], []
    lookups = []
    for stage, (field, vector, source) in enumerate(zip(fields, vectors, sources)):
        vector = vector.astype(object).reset_index(drop=True)
        missing = vector.isna() | vector.map(lambda x: isinstance(x, str) and not x.strip())
        observed = set(map(str, vector[~missing]))
        marker = '[Missing observation]'
        while marker in observed:
            marker += '*'
        vector[missing] = marker
        vectors[stage] = vector
        stages.append(dict(stage=stage + 1, field=field, source_sha256=source['sha256'],
                           missing_cells=int(missing.sum())))
        lookup = {}
        for record in counts(vector, limit=len(vector))['records']:
            value = record['category']
            token = label_token(value, source='Sankey', allow_boolean=True)
            lookup[token] = len(nodes)
            nodes.append(dict(stage=stage + 1, label=value, count=record['count']))
        lookups.append(lookup)
    for stage, (left, right) in enumerate(pairwise(vectors)):
        result = association(ids, left, ids, right, limit=len(ids))
        for row in result['records']:
            a = lookups[stage][label_token(row['left'], source='Sankey', allow_boolean=True)]
            b = lookups[stage + 1][label_token(row['right'], source='Sankey', allow_boolean=True)]
            links.append(dict(source=a, target=b, count=row['count']))
    data = dict(n_cells=len(ids), stages=stages, nodes=nodes, links=links)
    write(root / 'sankey.json', data)
    pd.DataFrame([dict(from_stage=nodes[row['source']]['stage'], from_label=nodes[row['source']]['label'],
                       to_stage=nodes[row['target']]['stage'], to_label=nodes[row['target']]['label'],
                       cells=row['count']) for row in links]).to_csv(root / 'sankey.tsv', sep='\t', index=False)
    labels = [f"{node['stage']} · {escape(str(node['label']))}" for node in nodes]
    colors = ['#397580', '#bd7449', '#626296', '#759751']
    figure = Figure(Sankey(node=dict(label=labels, pad=12, thickness=15,
        color=[colors[(node['stage'] - 1) % len(colors)] for node in nodes]),
        link=dict(source=[row['source'] for row in links], target=[row['target'] for row in links],
                  value=[row['count'] for row in links])))
    stage_names = ' → '.join(f'{i + 1}. {escape(field)}' for i, field in enumerate(fields))
    figure.update_layout(title=dict(text=f'Categorical correspondence · {len(ids):,} cells<br><sup>{stage_names}</sup>'),
        width=max(740, 230 * len(fields)), height=max(460, 100 + 34 * max(map(len, lookups))),
        margin=dict(l=35, r=35, t=85, b=30), font=dict(size=12), paper_bgcolor='white')
    figure.write_image(root / 'sankey.png')
    return data
