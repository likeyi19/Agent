"""Resolve grouping and numerical operands against the selected AnnData observations."""

import h5py

from agent.orchestration.scientific_inputs import (ScientificDiagnostic, ScientificInputRequired,
                                                   ScientificInputRequirement)
from agent.tools._file_identity import checked_file
from agent.tools.analysis.categorical import fields, selected_observations
from agent.tools.analysis.cell_subsetting import numeric, observed_values
from .dialogue_evidence import _unsafe_fact_field, _unsafe_fact_value


def equivalent_field(fields, read):
    """Use the shortest actual name only when all candidate columns agree."""
    if not fields:
        return None
    first = min(fields, key=lambda name: (len(name), name))
    values = read(first).astype(object)
    return first if all(values.equals(read(name).astype(object)) for name in fields if name != first) else None


def observation_source(source, context):
    """A future count-preserving handoff may retain observations exactly."""
    from .source_observations import count_preserving_sources

    for candidate in count_preserving_sources(source, context.selected, context.registry):
        if observed := context.existing(candidate):
            return observed
    return None


def field_question(argument, fields, arguments, *, member=None, numerical=False):
    return ScientificInputRequired(ScientificInputRequirement(argument, argument, 'scalar',
        member=member, choices=tuple(fields), dependencies=('source:bytes',),
        applicability=dict(observed_selection=True, field_selection=not numerical),
        messages=('Select an observed numerical field.' if numerical else 'Select an observed grouping field.',)),
        bindings=arguments)


def grouping_field(observed, *, requested=None, value=None, include_numeric=False):
    """Pick a compatible actual grouping field or return the plausible choices."""
    checked_file(observed.path, observed.sha256)
    names = fields(observed.path, include_numeric=include_numeric)
    if requested in names:
        return requested, ()
    names = [name for name in names if not (_unsafe_fact_field(name) or _unsafe_fact_value(name))]
    with h5py.File(observed.path, 'r') as handle:
        def read(name):
            return selected_observations(handle, (name,))[name]

        if value is not None:
            matching = [name for name in names if any(str(label).casefold() == value.casefold()
                        for label, _ in observed_values(read(name)))]
            names = matching or names
        if requested is None and (selected := equivalent_field(names, read)) is not None:
            return selected, ()
        return None, names


def numerical_field(observed, requested):
    checked_file(observed.path, observed.sha256)
    names = [name for name in fields(observed.path, include_numeric=True)
             if name == requested or not (_unsafe_fact_field(name) or _unsafe_fact_value(name))]
    with h5py.File(observed.path, 'r') as handle:
        def read(name):
            return selected_observations(handle, (name,))[name]

        if requested in names and numeric(read(requested)):
            return requested, ()
        candidates = [name for name in names if numeric(read(name))]
        if requested is None and (selected := equivalent_field(candidates, read)) is not None:
            return selected, ()
        return None, candidates


def prepare_grouping_field(arguments, context, *, member=None, field_argument=None, root=False):
    """Bind the same observed grouping operand for graph analysis and summaries."""
    source = arguments['input_path']
    observed = observation_source(source, context)
    if observed is None:
        return arguments
    kwargs = arguments.get('kwargs', {})
    requested = kwargs.get(member, arguments.get(field_argument)) if member else arguments.get(field_argument)
    group = arguments.get('root_group')
    field, options = grouping_field(observed, requested=requested, value=group)
    if field is None:
        if options:
            raise field_question('kwargs' if member else field_argument, options, arguments, member=member)
        if not root:
            raise ScientificDiagnostic('OBSERVATION_GROUPING_UNAVAILABLE',
                                       'The selected input has no eligible categorical observation field.')
        return arguments
    if member:
        return dict(arguments, kwargs=dict(kwargs, **{member: field}))
    if not root:
        return dict(arguments, **{field_argument: field})

    with h5py.File(observed.path, 'r') as handle:
        values = selected_observations(handle, (field,))[field]
    counts = {str(label): count for label, count in observed_values(values)
              if isinstance(label, str) and not _unsafe_fact_value(label)}
    if not counts:
        return arguments

    if group is not None:
        matches = [label for label in counts if label.casefold() == group.casefold()]
        if len(matches) == 1:
            return dict(arguments, root_group=matches[0], root_group_field=field)
    # The annotation database qualifies names only. Its is_a edges do not
    # provide temporal or developmental evidence.
    from agent.tools.analysis.sequence_prediction import library
    from agent.tools.analysis.unified_annotation import observed_cell_names
    from agent.tools.data.scatac_reference import identity_text
    import sqlite3
    try:
        identities = observed_cell_names(library(), counts)
    except (OSError, ValueError, KeyError, sqlite3.Error):
        identities = {}
    if group is not None:
        matches = [label for label in counts if identity_text(label) == identity_text(group)
                   or identity_text(identities.get(label, {}).get('name', '')) == identity_text(group)]
        if len(matches) == 1:
            return dict(arguments, root_group=matches[0], root_group_field=field)
    selections = dict(arguments, root_group_field=field)
    if group is not None:
        selections.pop('root_group', None)
    labels = {label: identities.get(label, {}) for label in counts}
    raise ScientificInputRequired(ScientificInputRequirement('root_group', 'root_group', 'scalar',
        choices=tuple(counts), dependencies=('source:bytes',),
        applicability=dict(observed_selection=True, starting_population=True, counts=counts, cell_names=labels),
        messages=('Choose the starting population for pseudotime analysis.',)), bindings=selections)
