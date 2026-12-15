"""Bind cell predicates to observations on the exact resolved dataset."""

import json
import re
from itertools import groupby

from agent.orchestration.scientific_inputs import (ScientificDiagnostic, ScientificInputRequired,
                                                   ScientificInputRequirement)
from agent.tools.analysis.cell_subsetting import (COMPARISONS, MISSINGNESS, finite_number, numeric,
                                                 observed_values, typed)

_INDEX = r'[1-9][0-9]*'
CRITERION_MEMBER_PATTERN = (
    rf'(?:(?:field|out|{"|".join((*COMPARISONS, *MISSINGNESS))})_{_INDEX}|(?:in|out)_{_INDEX}_{_INDEX})'
)


def _category_value(value):
    return type(value) in (str, bool) or finite_number(value)


def conditions(criteria):
    grouped = []
    for key, value in criteria.items():
        if not re.fullmatch(CRITERION_MEMBER_PATTERN, key):
            raise ScientificDiagnostic('CELL_SUBSET_INVALID_FILTER', 'Use registered typed cell filter conditions.')
        kind, index, *_ = key.split('_')
        grouped.append((index, kind, key, value))
    grouped.sort(key=lambda row: (len(row[0]), row[0], row[1], row[2]))
    if not grouped:
        grouped = [('1', 'in', None, None)]
    for index, entries in groupby(grouped, key=lambda row: row[0]):
        rows = list(entries)
        field = next((value for _, kind, _, value in rows if kind == 'field'), None)
        if field is not None and not isinstance(field, str):
            raise ScientificDiagnostic('CELL_SUBSET_INVALID_FILTER', 'An observation field must be its exact column name.')
        modes = dict.fromkeys(kind for _, kind, _, _ in rows if kind != 'field')
        for mode in modes or ('in',):
            if mode in MISSINGNESS:
                directive = next(value for _, kind, _, value in rows if kind == mode)
                if directive is not True and not (isinstance(directive, str) and directive.strip()):
                    raise ScientificDiagnostic('CELL_SUBSET_INVALID_FILTER', 'Supply a missingness directive or true.')
                yield index, field, mode, None
            elif mode in ('in', 'out'):
                values = [value for _, kind, key, value in rows if kind == mode and key and key.count('_') == 2]
                if any(not _category_value(value) for value in values):
                    raise ScientificDiagnostic('CELL_SUBSET_INVALID_FILTER', 'Category values must be exact scalar labels.')
                yield index, field, mode, values
            else:
                yield index, field, mode, next(value for _, kind, _, value in rows if kind == mode)


def _token(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _ask(member, purpose, *, field=None, missing=None, choices=(), **applicability):
    raise ScientificInputRequired(ScientificInputRequirement('selections', 'selections', 'scalar',
        member=member, choices=tuple(choices), dependencies=('source:bytes',),
        applicability=dict(observed_selection=True, subset_question=purpose, subset_field=field,
                           subset_missing=missing, **applicability)))


def prepare_operation(arguments, context):
    from agent.schemas import StepOutputRef
    source = arguments.get('input_path')
    if source is None:
        return arguments
    criteria = list(conditions(arguments.get('criteria', {})))
    answers = arguments.get('selections', {})
    existing = context.existing(source)
    if existing is None:
        # Exact declarations can be checked once a same-plan producer publishes.
        if isinstance(source, StepOutputRef) and all(field and (
                finite_number(value) if mode in COMPARISONS else mode in MISSINGNESS or value)
                for _, field, mode, value in criteria):
            return dict(arguments, filters=[_filter(field, mode, value) for _, field, mode, value in criteria])
        raise ScientificDiagnostic('CELL_SUBSET_OBSERVATIONS_REQUIRED',
            'Produce the dataset first so its actual observation fields and values can be inspected.')
    import h5py
    from agent.tools._file_identity import checked_file
    from agent.tools.analysis.categorical import fields, selected_observations
    from .dialogue_evidence import _unsafe_fact_field, _unsafe_fact_value

    available = fields(existing.path, axis='obs', include_numeric=True)
    offerable = [name for name in available if not _unsafe_fact_field(name) and not _unsafe_fact_value(name)]
    filters = []
    with h5py.File(checked_file(existing.path, existing.sha256), 'r') as handle:
        observed = {}

        def read(name):
            if name not in observed:
                observed[name] = selected_observations(handle, (name,))[name]
            return observed[name]

        for index, declared, mode, value in criteria:
            key = f'field_{index}'
            field = answers.get(key, declared)
            comparison = mode in COMPARISONS
            if field is not None and (field not in available or comparison and not numeric(read(field))):
                missing, field = field, None
            else:
                missing = None
            if field is None:
                candidates = [name for name in offerable if not comparison or numeric(read(name))]
                matching = []
                if not comparison and value and missing is None:
                    wanted = {typed(label) for label in value}
                    matching = [name for name in candidates
                                if wanted <= {typed(label) for label, _ in observed_values(read(name))}]
                if not candidates:
                    raise ScientificDiagnostic('CELL_SUBSET_OBSERVATIONS_REQUIRED',
                        'The selected dataset has no applicable observation fields.')
                offers = matching or candidates
                # Duplicate metadata columns encode the same population. Use the
                # shortest exact column name when all applicable vectors agree.
                from .observation_preparation import equivalent_field
                first = equivalent_field(offers, read) if len(offers) == 1 or matching else None
                if missing is None and first is not None:
                    field = first
                else:
                    _ask(key, 'field_missing' if missing else 'field', missing=missing, choices=offers)
            if comparison:
                value = answers.get(f'{mode}_{index}', value)
                if not finite_number(value):
                    symbol = {'gt': '>', 'ge': '≥', 'lt': '<', 'le': '≤', 'eq': '=', 'ne': '≠'}[mode]
                    _ask(f'{mode}_{index}', 'threshold', field=f'{field} {symbol}', value_types=('int', 'float'))
            elif mode in ('in', 'out'):
                counts = observed_values(read(field))
                by_token = {_token(label): label for label, _ in counts}
                chosen = answers.get(f'{mode}_{index}')
                if chosen is not None:
                    value = [by_token[token] for token in chosen if token in by_token]
                unmatched = [label for label in value if _token(label) not in by_token]
                if unmatched or not value:
                    options = tuple(dict(value=_token(label), label=f'{label} ({count:,})', confirmation_label=str(label))
                                    for label, count in counts if not _unsafe_fact_value(label))
                    if not options:
                        raise ScientificDiagnostic('CELL_SUBSET_VALUES_REQUIRED',
                            f'The selected observation field {field} has no selectable observed values.')
                    _ask(f'{mode}_{index}', 'exclude' if mode == 'out' else 'include', field=field,
                         missing=', '.join(map(str, unmatched)) or None, multiple_selection=options, select_all=False)
            filters.append(_filter(field, mode, value))
    checked_file(existing.path, existing.sha256)
    return dict(arguments, filters=filters, input_sha256=existing.sha256)


def _filter(field, mode, value):
    if mode in MISSINGNESS:
        return dict(field=field, mode=mode)
    return dict(field=field, mode=mode, **({'threshold': value} if mode in COMPARISONS else {'values': value}))


def scientific_contract(arguments):
    from agent.orchestration.scientific_inputs import ScientificContract, population_dependent

    def inherited(port, context, *, seen, names):
        invalidated = {name: False for name in names if population_dependent(name) or name == 'uns.iroot'}
        return context.properties(arguments.get('input_path'),
            tuple(name for name in names if name != 'n_obs' and name not in invalidated), seen=seen) | invalidated

    return ScientificContract(inputs={'dataset': {'format': 'h5ad'}}, outputs={'dataset': {'format': 'h5ad'}},
        effects={'cell_axis': 'subset'}, resolve_output=inherited)
