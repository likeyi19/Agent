"""Select concise display facts from accepted evidence for a Revision."""

from collections.abc import Mapping

from agent.tools.analysis.prediction_evaluation import RESPONSE_FIT_TITLES

from .dialogue_evidence import (EXECUTION_DURATION_FIELDS, METHOD_FIELDS, _unsafe_fact_field,
                                _unsafe_fact_value, metric_dimension_label)

# These are scientific roles shared by result contracts. A path under a
# structured fact refers to the existing accepted value, including zero.
# Primary outcomes precede requested supporting facts in compound results.
_PRIMARY = -10
_OUTCOMES = {
    **{f'{root}.{key}': _PRIMARY + rank
       for root in ('metrics', 'evaluation')
       for rank, key in enumerate(RESPONSE_FIT_TITLES, -len(RESPONSE_FIT_TITLES))},
    **{f'{root}.{key}': rank for root in ('metrics', 'evaluation')
       for rank, key in enumerate(('predicted_cells', 'truth_cells', 'resting_cells'), -5)},
    'mapping_metrics.agreement': -4,
    'mapping_metrics.transfer_status': -3,
    'metrics.macro_pearson_top1000': -16,
    'metrics.defined_top1000_comparisons': -15,
    'metrics.macro_direction_accuracy': -14,
    'query_controls': -5,
    'decoder_features': -3,
    'condition_count': -2,
    'predicted_cells': -4,
    'observed_stimulated_cells': -3,
    'parameter_selection.actual_count': 0,
    'grouping_summary.n_groups': 1,
    'effective_native_parameters.resolution': 2,
    'parameter_selection.status': 3,
    'population.input_barcodes': 4,
    'population.output_barcodes': 5,
    'embedding_dim': 6,
    'embedding_dimensions': 6,
    'model_state': 7,
    'model_source': -3,
    'n_original_cells': 7,
    'retained_proportion': 8,
    'n_cells': 8,
    'n_features': 9,
    'parameter_selection.target_count': 0,
    'parameter_selection.target_source.observed_categories': 0,
    'parameter_selection.matched': 2,
    'parameter_selection.selected_value': 2,
}
_STRUCTURED = ('metrics', 'evaluation', 'evaluation_metrics', 'study_metrics',
               'grouping_summary', 'parameters')
_PROPORTIONS = {'assignment_rate', 'mapped_fraction', 'retained_proportion'}
_STATISTIC_ORDER = {'median': 0, 'mean': 1, 'q1': 3, 'q3': 3, 'min': 4, 'max': 4}


_CLASSIFICATION_SUMMARY = ('accuracy', 'macro_f1', 'n_cells', 'n_correct', 'balanced_accuracy', 'cohen_kappa')
_CLASSIFICATION_LABELS = {
    'accuracy': 'Accuracy', 'macro_f1': 'Macro-F1', 'n_cells': 'Evaluated cells',
    'n_correct': 'Correct predictions', 'balanced_accuracy': 'Balanced accuracy', 'cohen_kappa': "Cohen’s kappa",
}


def _metric_root(path):
    root = path.split('.', 1)[0]
    return root in ('metrics', 'evaluation') or root.endswith('_metrics')


def _label(name, labels):
    return labels.get(name, name.replace('_', ' ').capitalize())


def reference_title(tool, facts):
    if tool == 'evaluate_reference_integration':
        return 'task.evaluateReferenceIntegration'
    if tool == 'infer_reference_embeddings' and facts.get('representations'):
        if any(role.get('representation') == 'X_epiagent_zero_shot' and role.get('model') == 'EpiAgent'
               for role in facts.get('representation_models', ())):
            return 'results.referenceBoth'
        return 'results.referenceIntegrated'


def candidates(evidence):
    facts = {f['field']: f['value'] for f in evidence['facts'] if f['status'] == 'available'}
    parameters = facts.get('parameters') or {}
    classification = facts.get('evaluation') == 'classification'
    operands = facts.get('metrics', {}).get('evaluation_fields', {}) if classification else {}
    prediction = operands.get('prediction', {}).get('source_role')
    reference = operands.get('reference', {}).get('source_role')
    slots = facts.get('result_slots') or ()
    compact = facts.get('n_features') == 0 and facts.get('x_storage_type') in (None, 'absent', 'none') and (
        any(str(slot).startswith(('obsm.', 'obsp.', 'obs.')) for slot in slots)
        or 'embedding_dim' in facts or 'grouping_summary' in facts)
    labels = evidence.get('field_labels', {})
    source = evidence.get('source') or {}
    tool = source.get('tool_name')
    from agent.report.analysis_report import _FIELD_LABELS

    # Collection locators share the accepted step envelope. Only the matching
    # member row describes this dataset. Never fall back to the input size
    # when the bounded evidence view omitted the collection.
    collection = any(f['field'] == 'subsets' for f in evidence['facts'])
    subsets = facts.get('subsets')
    output = source.get('output_locator', {}).get('output_key', '')
    if collection and output.startswith('dataset_') and output.endswith('_path'):
        rows = []
        for index, member in enumerate(subsets or ()):
            if output != f'dataset_{member["ordinal"]}_path':
                continue
            name = member['name']
            if _unsafe_fact_value(name):
                return []
            for key in ('n_cells', 'n_features'):
                if key in member:
                    field = f'subsets.{index}.{key}'
                    rows.append((dict(field=field, key=key, value=member[key], population=name,
                                      label=f'{name} · {_FIELD_LABELS[key]}'), _OUTCOMES[key]))
        return rows

    def collect(path, value, *, depth=0):
        key = path.removeprefix('parameters.')
        last = key.rsplit('.', 1)[-1]
        priority = _OUTCOMES.get(key)
        metric = '.' in key and _metric_root(key)
        if tool == 'evaluate_reference_integration' and path.startswith('integration_metrics.') and last in (
                'ari', 'nmi', 'ami', 'homogeneity', 'iLISI', 'kBET', 'unavailable'):
            priority = -4
        if priority is None and metric:
            priority = 6
        if key == 'metrics.macro_direction_accuracy':
            for side in ('up','down','combined'):
                entry = value.get('1000', {}).get(side)
                if isinstance(entry, Mapping) and entry.get('mean') is not None:
                    yield dict(field=f'{path}.1000.{side}.mean', key='direction_'+side,
                               label=side.title(), format='percentage', value=entry['mean']), priority
            return
        if isinstance(value, Mapping):
            if depth < 4 and (path.split('.')[0] in _STRUCTURED or _metric_root(path)):
                # A declared metric summary excludes its provenance and raw sub-tables.
                declared = _metric_root(path) and any(
                    _OUTCOMES.get(path + '.' + part, 0) < _PRIMARY for part in value)
                for part, item in value.items():
                    if not declared or path + '.' + part in _OUTCOMES:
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
        if key == 'parameter_selection.target_source.observed_categories':
            name = 'reference_category_count'
        if key == 'parameter_selection.selected_value':
            selection = parameters['parameter_selection']
            if selection.get('target_count') is None:
                return
            name = selection['parameter']
        if key == 'parameter_selection.matched':
            name = 'target_matched'
        if key == 'parameter_selection.status':
            if type(parameters.get('parameter_selection', {}).get('matched')) is bool:
                return
            name = 'match_status'
        label = labels.get(path) or RESPONSE_FIT_TITLES.get(name) or _label(name, _FIELD_LABELS)
        if path == 'mapping_metrics.agreement':
            label = 'L2 and cosine prediction agreement'
        if metric and depth > 1:
            parent = path.rsplit('.', 1)[0]
            context = labels.get(parent) or metric_dimension_label(tool, parent) or ' / '.join(
                _label(part, _FIELD_LABELS) for part in path.split('.')[1:-1])
            if tool == 'evaluate_reference_integration' and last in ('kBET', 'iLISI', 'ari', 'nmi', 'ami'):
                label = last if last in ('kBET', 'iLISI') else last.upper()
            label = labels.get(path) or f'{context} · {label}'
            name = path
        summary = classification and depth == 1 and path.startswith('metrics.') and last in _CLASSIFICATION_SUMMARY
        if summary:
            priority = _CLASSIFICATION_SUMMARY.index(last) - len(_CLASSIFICATION_SUMMARY)
            label = _CLASSIFICATION_LABELS[last]
            if last == 'n_cells':
                name = 'n_evaluated_cells'
            if reference:
                if last in ('n_correct', 'balanced_accuracy'):
                    return
                if last == 'accuracy':
                    name, label = 'label_agreement', 'Label agreement'
        row = dict(field=path, key=name, label=label, value=value)
        if summary and prediction:
            row['population'] = f'{prediction} / {reference}' if reference else prediction
        if key in EXECUTION_DURATION_FIELDS:
            row['format'] = 'duration'
        elif key in _PROPORTIONS:
            row['format'] = 'percentage'
        yield row, priority

    rows = []
    if subsets:
        rows.append((dict(field='subsets.count', key='n_subsets', label=_FIELD_LABELS['subsets'],
                          value=len(subsets)), 10))
    for key, value in facts.items():
        if key == 'representation_models':
            for role in value:
                slot = role['representation']
                rows.append((dict(field=key + '.' + slot, key=slot, label=slot, value=role['model']), -4))
            continue
        if key == 'n_cells' and collection:
            rows.append((dict(field=key, key='n_input_cells', label='Input cells', value=value), 7))
            continue
        if key == 'n_cells' and value == facts.get('predicted_cells'):
            continue
        if key == 'measurement' and facts.get('decoder_features') and facts.get('query_controls'):
            rows.append((dict(field=key, key=key, label='Measurement', value=value), -1))
            continue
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
    counts = {}
    ranked = []
    for row, priority in sorted(rows, key=lambda pair: _STATISTIC_ORDER.get(
            pair[0]['field'].rsplit('.', 1)[-1], 2)):
        field = row['field']
        dimension = field.rsplit('.', 1)[0] if _metric_root(field) and field.count('.') > 1 else field
        turn = counts.get((priority, dimension), 0)
        counts[priority, dimension] = turn + 1
        ranked.append((row, priority, turn))
    return [(row, priority) for row, priority, _ in sorted(ranked, key=lambda item: item[1:])]


def contributing_outcomes(sessions, state, revision, outputs, contributing_runs):
    """Supplement the compact summary with outcomes owned by exact dependencies."""
    from .dialogue_evidence import completion_views
    if not outputs:
        return []
    selected = {o.name: o for o in revision.outputs}
    targets = [dict(revision_id=revision.revision_id, output_name=name,
        accepted_step_sha256=selected[name].accepted_step_sha256, subject=None) for name in outputs]
    try:
        _, views, _, _ = completion_views(sessions, state, targets, revision.run_id, None)
    except (ValueError, RuntimeError, OSError):
        return []
    dependencies = []
    for evidence in views[len(targets):]:
        source = evidence.source
        locator = source.output_locator
        if locator['run_id'] not in contributing_runs:
            continue
        available = {f.field: f.value for f in evidence.facts if f.status == 'available'}
        parameters = available.get('parameters') or {}
        if not isinstance(parameters, Mapping) or (parameters.get('parameter_selection') or {}).get('target_count') is None:
            continue
        identity = locator['run_id'], locator['step_id'], locator.get('operation_index')
        dependencies.append(dict(handle=identity, dependency=True, canonical_output=identity,
            outputs=(), derived_from=(), label=available.get('function_name', source.tool_name),
            evidence=evidence.to_dict()))
    return dependencies


def revision_summary(groups, retained, selected):
    """Use ordered response references with a bounded, role-based fallback."""
    visible = [g for g in groups if g['evidence'] and not g.get('factual_report')
               and (g.get('dependency') or any(o['name'] not in retained for o in g['outputs']))]
    offered = {g['canonical_output']: candidates(g['evidence']) for g in visible}
    # Keep declared member order within collections and prefer later
    # workflow results for independent outcomes of the same rank.
    rank = {name: i if any('population' in row for row, _ in options) else -i
            for i, (name, options) in enumerate(offered.items())}
    requested = []
    for ref in selected:
        for row, _ in offered.get(ref['output'], ()):
            if row['field'] == ref['field']:
                requested.append((ref['output'], row))
                break
    ordered = sorted(
        ((score, index, rank[name], name, row) for name, options in offered.items()
         for index, (row, score) in enumerate(options)), key=lambda item: item[:3])
    fallback = [(name, row) for _, _, _, name, row in ordered]
    # An execution's final dataset may carry coordinates while its accepted
    # dependency owns the fitted scientific outcome.
    dependencies = {g['canonical_output'] for g in visible if g.get('dependency')}
    inherited = [(name, row) for name, row in fallback if name in dependencies
                 and (row['field'].startswith('parameters.parameter_selection.')
                      or row['field'] == 'parameters.effective_native_parameters.resolution')]
    fallback = [(name, row) for name, row in fallback if name not in dependencies]
    essential = [(name, row) for score, _, _, name, row in ordered if score < -2]
    rows = essential + inherited + fallback
    if requested:
        primary = sum(score < _PRIMARY for score, *_ in ordered)
        rows = (essential + inherited)[:max(primary, 6 - len(requested))] + requested
        # Saved references may select only the old step dimensions. Complete
        # the collection with the newly scoped facts, within the same card cap.
        collections = {name for name, row in fallback if row['key'] == 'n_subsets' or 'population' in row}
        rows.extend((name, row) for name, row in fallback if name in collections)
    by_key = {}
    labels = {g['canonical_output']: g['label'] for g in visible}
    tools = {g['canonical_output']: g.get('tool') for g in visible}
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
        # Scope aliases to one accepted result. Equal measurements from other
        # outputs do not identify the same scientific fact or population.
        metric = row['field'] if _metric_root(row['field']) and '.' in row['field'] else row['key']
        key = related[name][0], metric, type(row['value']), row['value']
        if row['field'] == 'n_cells' and not requested:
            handle, ancestors = related[name]
            if any(row['value'] in population and (handle == other or handle in roots or other in ancestors)
                   for result, population in qc.items() for other, roots in (related[result],)):
                continue
        if key in by_key:
            if labels[name] not in by_key[key]['sources']:
                by_key[key]['sources'].append(labels[name])
                by_key[key]['source_tools'].append(tools[name])
        elif len(by_key) < 6:
            by_key[key] = dict(row, sources=[labels[name]], source_tools=[tools[name]])
    # Independent datasets can have the same dimensions and tool title.
    # Disambiguate only the dimensions that actually made the compact view.
    for field in ('n_cells', 'n_features'):
        dimensions = [(by_handle[key[0]]['canonical_output'], row) for key, row in by_key.items()
                      if row['key'] == field and 'population' not in row]
        if len(dimensions) > 1:
            for name, row in dimensions:
                row['population'] = name
    return list(by_key.values())
