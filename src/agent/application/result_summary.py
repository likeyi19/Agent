"""Select concise display facts from accepted evidence for a Revision."""

from collections.abc import Mapping

from .dialogue_evidence import EXECUTION_DURATION_FIELDS, METHOD_FIELDS, _unsafe_fact_field, _unsafe_fact_value

# These are scientific roles shared by result contracts. A path under a
# structured fact refers to the existing accepted value, including zero.
_OUTCOMES = {
    'parameter_selection.actual_count': 0,
    'grouping_summary.n_groups': 1,
    'effective_native_parameters.resolution': 2,
    'parameter_selection.status': 3,
    'population.input_barcodes': 4,
    'population.output_barcodes': 5,
    'embedding_dim': 6,
    'embedding_dimensions': 6,
    'model_state': 7,
    'n_cells': 8,
    'n_features': 9,
}
_STRUCTURED = ('metrics', 'evaluation', 'evaluation_metrics', 'study_metrics',
               'grouping_summary', 'parameters')
_PROPORTIONS = {'assignment_rate', 'mapped_fraction'}


def candidates(evidence):
    facts = {f['field']: f['value'] for f in evidence['facts'] if f['status'] == 'available'}
    parameters = facts.get('parameters') or {}
    slots = facts.get('result_slots') or ()
    compact = facts.get('n_features') == 0 and facts.get('x_storage_type') in (None, 'absent', 'none') and (
        any(str(slot).startswith(('obsm.', 'obsp.', 'obs.')) for slot in slots)
        or 'embedding_dim' in facts or 'grouping_summary' in facts)
    labels = evidence.get('field_labels', {})
    from agent.report.analysis_report import _FIELD_LABELS

    def collect(path, value, *, depth=0):
        key = path.removeprefix('parameters.')
        last = key.rsplit('.', 1)[-1]
        priority = _OUTCOMES.get(key)
        if priority is None and key.startswith(('metrics.', 'evaluation.', 'evaluation_metrics.', 'study_metrics.')):
            priority = 6
        if isinstance(value, Mapping):
            if depth < 3 and (path.split('.')[0] in _STRUCTURED or 'metric' in path):
                for part, item in value.items():
                    yield from collect(path + '.' + part, item, depth=depth + 1)
            return
        if (not isinstance(value, (str, int, float, bool)) or isinstance(value, str) and len(value) > 100
                or _unsafe_fact_value(value) or priority is None and
                   (depth or not (path.startswith('n_') or path in _FIELD_LABELS))):
            return
        if priority is None:
            priority = 12 if path.startswith('n_') else 20
        name = {'actual_count': 'n_groups', 'resolution': 'resolution',
                'input_barcodes': 'input_barcodes', 'output_barcodes': 'retained_barcodes'}.get(last, last)
        if key == 'parameter_selection.status':
            name = 'match_status'
        label = labels.get(path) or _FIELD_LABELS.get(name, name.replace('_', ' ').capitalize())
        row = dict(field=path, key=name, label=label, value=value)
        if key in EXECUTION_DURATION_FIELDS:
            row['format'] = 'duration'
        elif key in _PROPORTIONS:
            row['format'] = 'percentage'
        yield row, priority

    rows = []
    for key, value in facts.items():
        if key == 'measurement' and value == 'unspecified_retained_measurement':
            continue
        if key == 'n_features' and compact:
            continue
        if key == 'parameters' and isinstance(parameters, Mapping):
            for member in ('parameter_selection', 'effective_native_parameters', 'population', 'grouping_summary'):
                for row, rank in collect('parameters.' + member, parameters.get(member), depth=1):
                    if row['field'] == 'parameters.effective_native_parameters.resolution' and (
                            (parameters.get('parameter_selection') or {}).get('status') == 'unmatched'):
                        continue
                    rows.append((row, rank))
            continue
        if ((key in _OUTCOMES or key not in METHOD_FIELDS) and key not in ('status', 'function_name', 'method', 'software_versions',
                'x_storage_type', 'x_is_sparse', 'x_dtype', 'basis') and not _unsafe_fact_field(key)):
            rows.extend(collect(key, value))
    return sorted(rows, key=lambda pair: pair[1])


def revision_summary(groups, retained, selected):
    """Use ordered response references with a bounded, role-based fallback."""
    visible = [g for g in groups if g['evidence'] and not g.get('factual_report')
               and any(o['name'] not in retained for o in g['outputs'])]
    offered = {g['canonical_output']: candidates(g['evidence']) for g in visible}
    rank = {g['canonical_output']: i for i, g in enumerate(visible)}
    requested = []
    for ref in selected:
        for row, _ in offered.get(ref['output'], ()):
            if row['field'] == ref['field']:
                requested.append((ref['output'], row))
                break
    rows = requested or [(name, row) for _, _, name, row in sorted(
        ((score, -rank[name], name, row) for name, options in offered.items() for row, score in options),
        key=lambda item: item[:2])]
    by_key = {}
    labels = {g['canonical_output']: g['label'] for g in visible}
    by_handle = {g['handle']: g for g in visible}

    def ancestry(group):
        parents, seen = list(group['derived_from']), set()
        while parents:
            handle = parents.pop()
            if handle not in seen and handle in by_handle:
                seen.add(handle)
                parents.extend(by_handle[handle]['derived_from'])
        return seen

    related = {g['canonical_output']: (g['handle'], ancestry(g)) for g in visible}
    qc = {name: {row['value'] for row, _ in options
                 if row['key'] in ('input_barcodes', 'retained_barcodes')} for name, options in offered.items()}
    for name, row in rows:
        key = row['key'], row['value']
        if row['key'] == 'n_cells' and not requested:
            handle, ancestors = related[name]
            if any(row['value'] in population and (handle == other or handle in roots or other in ancestors)
                   for result, population in qc.items() for other, roots in (related[result],)):
                continue
        if key in by_key:
            if labels[name] not in by_key[key]['sources']:
                by_key[key]['sources'].append(labels[name])
        elif len(by_key) < 6:
            by_key[key] = dict(row, sources=[labels[name]])
    return list(by_key.values())
