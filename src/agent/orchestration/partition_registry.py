"""Register a complete AnnData cell partition and its reusable datasets."""

from pathlib import Path

from agent.application.observation_preparation import grouping_field
from agent.application.subset_preparation import scientific_contract
from agent.tools.analysis import cell_partition as owner

from .native_delivery import delivery_spec
from .native_matrix_registry import classify
from .registry import (ArtifactSemanticKind as A, DurableToolHooks, PlanningSourceEligibility as S,
    PlanningToolRole, ResultContract, ScientificAuthorityHooks, SemanticConsumerPortSpec as Consumer,
    SemanticProducerPortSpec as Producer, SemanticToolSpec, ToolSpec, _planning_argument as arg,
    _planning_result, _semantic_argument_port as scalar, _semantic_member as member,
    _semantic_request as request, _semantic_request_member as rm, _tool_planning)
from .scientific_inputs import ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement


def prepare_operation(args, context):
    if 'input_path' not in args:
        return args
    method = args.get('method', 'random')
    selected = args
    observed = context.existing(args['input_path'])
    if observed is not None:
        selected = dict(args, input_sha256=observed.sha256)
    if method != 'random' and observed is not None:
        requested = selected.get('field')
        proposed = any(row.get('tool') == owner.TOOL and row.get('argument') == 'field'
            and row.get('mode') == 'offered' and row.get('value') == requested and row.get('literal') != requested
            for row in context.admitted.get('arguments', ()))
        if proposed and 'field' not in context.answers:
            requested = None
        field, choices = grouping_field(observed, requested=requested, include_numeric=True)
        if field is None and choices:
            raise ScientificInputRequired(ScientificInputRequirement('field', 'field', 'scalar',
                choices=tuple(choices), dependencies=('source:bytes',),
                applicability=dict(field_selection=True),
                messages=('Select the actual observation field for partitioning.',)), bindings=selected)
        if field is not None:
            selected['field'] = field
    if method != 'random' and 'field' not in selected:
        raise ScientificInputRequired(ScientificInputRequirement('field', 'field', 'scalar',
            messages=('Select the exact observation field for partitioning.',)), bindings=selected)
    if not any(key in selected for key in ('proportions', 'counts', 'groups')):
        raise ScientificInputRequired(ScientificInputRequirement('proportions', 'proportions', 'scalar',
            messages=('Enter relative subset sizes, for example 2:1.',)), bindings=selected)

    groups = selected.get('groups')
    try:
        declared = owner._explicit_groups(selected)
        if declared is not None:
            named_groups = all(isinstance(value, (list, tuple)) for value in groups.values())
            names = owner.names_for(selected.get('names', list(groups) if named_groups else None), len(declared))
        elif 'names' in selected:
            sizes = selected.get('proportions', selected.get('counts'))
            owner.names_for(selected['names'], len(owner._items(sizes)))
    except ValueError as exc:
        raise ScientificDiagnostic('CELL_PARTITION_INVALID_ASSIGNMENT', str(exc)) from exc

    if method == 'groupwise' and declared is not None and observed is not None:
        import h5py
        from agent.application.dialogue_evidence import _unsafe_fact_value
        from agent.application.subset_preparation import _token
        from agent.tools._file_identity import checked_file
        from agent.tools.analysis.categorical import selected_observations
        from agent.tools.analysis.cell_subsetting import observed_values

        field = selected['field']
        with h5py.File(checked_file(observed.path, observed.sha256), 'r') as handle:
            counts = observed_values(selected_observations(handle, (field,))[field])
        options = {_token(label): (label, count) for label, count in counts}
        has_complement = None in declared
        taken = set()
        selections = selected.get('selections', {})
        for ordinal, name in enumerate(names, 1):
            values = declared[ordinal-1]
            if values is None:
                continue  # Resolve the complement after all explicit assignments.
            if str(ordinal) in selections:
                values = [options[token][0] for token in selections[str(ordinal)] if token in options]
            tokens = {_token(value) for value in values}
            remaining = options.keys() - taken
            if not tokens or len(tokens) != len(values) or not tokens <= remaining or (
                    ordinal == len(names) and not has_complement and tokens != remaining):
                choices = tuple(dict(value=token, label=f'{label} ({count:,})') for token, (label, count) in
                                options.items() if token in remaining and not _unsafe_fact_value(label))
                raise ScientificInputRequired(ScientificInputRequirement('selections', 'selections', 'scalar',
                    member=str(ordinal), dependencies=('source:bytes',),
                    applicability=dict(observed_selection=True, multiple_selection=choices, select_all=False),
                    messages=(f'Select observed {field} groups for {name}. Assign each group once.',)), bindings=selected)
            declared[ordinal-1] = values
            taken.update(tokens)
        if has_complement and taken == options.keys():
            raise ScientificDiagnostic('CELL_PARTITION_INVALID_ASSIGNMENT',
                'The complement must contain at least one observed group.')
        if selections:
            if named_groups:
                keys = names if set(names) == groups.keys() else groups
                groups = dict(groups, **dict(zip(keys, declared)))
            else:
                groups = {key: value for key, value in groups.items() if key.startswith('remainder_')}
                groups.update({f'group_{i}_{j}': value for i, row in enumerate(declared, 1)
                               if row is not None for j, value in enumerate(row, 1)})
            selected = dict(selected, groups=groups)
    return selected


def tool_spec():
    pub = owner.publication
    sizes = (str, list, tuple)
    return ToolSpec(name=owner.TOOL, function=owner.split_cells, implementation_package='scikit-learn',
        required_arguments=dict(input_path=arg((str, Path), 'Exact source H5AD to partition.',
            artifacts=(A.RAW_SCATAC, A.EPIZOO_EMBEDDING), source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT),
            output_dir=arg((str, Path), 'Managed scientific publication destination.')),
        optional_arguments=dict(
            method=arg((str,), 'Random cells (default), stratified cells, or whole observed groups.',
                choices=owner.METHODS, scientific_parameter=True, conversational_choice=True, planner_choice=True),
            field=arg((str,), 'Exact observation field for stratification or whole groups. Omit for random cells.',
                scientific_parameter=True, conversational_exact_string=True, observation_source='dataset'),
            proportions=arg(sizes, 'Relative subset sizes, such as 2:1, 2/3,1/3, or 67%,33%. For groupwise, sizes count groups.',
                scientific_parameter=True, conversational_exact_string=True),
            counts=arg(sizes, 'Absolute sizes, as a list or comma-separated integers with optional remainder. For groupwise, counts are groups.',
                scientific_parameter=True, conversational_exact_string=True),
            names=arg((dict, *sizes), 'Optional ordered subset names: one string per member name_1, name_2, and so on. Omit to use Subset 1, Subset 2, and so on.',
                scientific_parameter=True, conversational_json_object=True,
                conversational_member_pattern=owner.NAME_MEMBER_PATTERN),
            seed=arg((int,), 'Random seed, default 42; omit when assigning groups explicitly.', scientific_parameter=True, minimum=0),
            groups=arg((dict,), 'Use group_I_J for label J of subset I (one-based) and remainder_I for a requested complement subset I containing all unassigned groups, with the verbatim complement phrase as its string value. Omit sizes and seed. Native calls also accept subset names mapped to complete lists of labels.',
                scientific_parameter=True, conversational_json_object=True,
                conversational_member_pattern=owner.GROUP_MEMBER_PATTERN),
            selections=arg((dict,), 'Exact results of the observed group selection controls.',
                scientific_parameter=True, conversational_json_object=True),
            input_sha256=arg((str,), 'Exact source digest.')),
        application_inputs=frozenset(('input_sha256', 'groups')),
        source_encodings={'dataset': ('h5ad',)}, source_input_types={'dataset': ('h5ad',)},
        preparation_owner=prepare_operation, scientific_contract=scientific_contract,
        collection_port=Producer('dataset', 'native_matrix_h5ad.v1',
            (member('dataset', 'path'), member('sha256', 'sha256')), lineage_from_port='dataset'),
        exception_classifier=classify, durable_hooks=DurableToolHooks(owner.execute, pub.recover),
        recovery_policy_version=owner.POLICY,
        scientific_delivery=delivery_spec(owner, 'scientific_native_result', dynamic_h5ad=True,
            figures=(('composition.png', 'partition_composition'),), complete_output=('manifest_path', 'Cell partition')),
        scientific_authority=ScientificAuthorityHooks(kind=owner.KIND, producer_ports=('partition',),
            describe=pub.describe, publication_record=pub.publication_record, reuse_result=pub.reuse_result,
            proof_metadata=pub.proof_metadata, independent_active_publications=True),
        result_contract=ResultContract('CellPartitionResult', owner.RESULT_FIELDS, planning_fields={
            'manifest_path': _planning_result('Complete partition and ordered dataset collection.', bindable=True),
            'manifest_sha256': _planning_result('Exact partition manifest digest.', bindable=True),
            'subsets': _planning_result('Names, order, actual sizes and observed composition.', bindable=False)}),
        planning=_tool_planning(PlanningToolRole.OPERATION,
            'Partition AnnData into disjoint, exhaustive cell datasets, declaring every explicit subset in groups including any requested complement (remainder_I).',
            'Use method=stratified for stratified random cell splitting. Use method=groupwise to keep whole groups together. Select proportions or counts, or explicit observed groups for groupwise.',
            'For explicit groups declare every subset in groups, including a requested complement as remainder_I. For example group_1_1 and remainder_2 partition one label versus all others. Keep names in matching order. Never enumerate inferred labels.',
            'Leave the exact field unresolved when the researcher identified a general grouping concept and several observed fields could materially change the result. Preparation offers observed fields.',
            'The resulting named datasets retain the source feature order. Select a published subset in a subsequent request to use it independently.'),
        semantic_planning=SemanticToolSpec(consumer_ports=(
            Consumer('dataset', (member('dataset', 'input_path'),), True,
                request_sources=(request('input_path', rm('dataset', 'input_path')),),
                accepted_upstream_types=('raw_scatac_dataset.v1', 'scatac_matrix_h5ad.v1', 'native_matrix_h5ad.v1',
                                         'cell_embedding_h5ad.v1', 'hierarchical_annotation_h5ad.v1')),
            scalar('output_dir', required=True),
            *(scalar(key, required=False) for key in ('method', 'field', 'proportions', 'counts', 'names', 'seed', 'groups', 'selections'))),
            producer_ports=(Producer('partition', owner.CONTRACT,
                (member('path', 'manifest_path'), member('sha256', 'manifest_sha256'))),)))
