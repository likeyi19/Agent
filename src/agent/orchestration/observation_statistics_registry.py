"""AI Research registration for grouped numerical observation summaries."""

from collections.abc import Mapping
from pathlib import Path

from agent.application.observation_preparation import field_question, numerical_field, prepare_grouping_field
from agent.tools.analysis import observation_statistics as owner

from .native_delivery import delivery_spec
from .native_matrix_registry import classify
from .registry import (ArtifactSemanticKind as A, DurableToolHooks, PlanningSourceEligibility as S,
    PlanningToolRole, ResultContract, ScientificAuthorityHooks, SemanticConsumerPortSpec as Consumer,
    SemanticProducerPortSpec as Producer, SemanticToolSpec, ToolSpec, _planning_argument as arg,
    _planning_result, _semantic_argument_port as scalar, _semantic_member as member,
    _semantic_request as request, _semantic_request_member as rm, _tool_planning)
from .scientific_inputs import ScientificContract, ScientificDiagnostic, ScientificInputRequired, parameter_requirements


def prepare_operation(arguments, context):
    if 'input_path' not in arguments:
        return arguments
    if arguments.get('figure') == 'sankey':
        from agent.tools.analysis.categorical import has_field
        missing = []
        try:
            stages = owner.flow_stages(arguments)
        except ValueError as error:
            raise ScientificDiagnostic('METADATA_FIELD_UNAVAILABLE', str(error)) from error
        captured = {role for role, _ in stages if role not in owner.FLOW_SOURCES}
        if captured:
            from agent.application.dialogue_execution import captured_input_group
            from agent.tools._file_identity import checked_file
            group = captured_input_group(context.interaction)
            sources = {}
            for role in sorted(captured):
                index = int(role.removeprefix('source.'))
                if group is None or index >= len(group.members) or group.members[index]['input_type'] != 'h5ad':
                    raise ScientificDiagnostic('METADATA_FIELD_UNAVAILABLE',
                        f'Select a captured H5AD for Sankey stage source {role}.')
                source = group.members[index]
                sources[role] = dict(path=source['source_path'], sha256=source['source_sha256'])
                checked_file(source['source_path'], source['source_sha256'])
            arguments = dict(arguments, sankey_sources=sources)
        for role, field in stages:
            if role in captured:
                if not has_field(sources[role]['path'], field):
                    raise ScientificDiagnostic('METADATA_FIELD_UNAVAILABLE', f'{role} has no observation field {field}.')
                continue
            key = owner.FLOW_SOURCES[role]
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
    if any(key in arguments for key in ('analysis', 'axis', 'fields', 'metrics')):
        observed = context.existing(arguments['input_path'])
        if observed is not None:
            from agent.tools.analysis.categorical import fields
            axis = arguments.get('axis', 'obs')
            available = fields(observed.path, axis=axis, include_numeric=True)
            declared = arguments.get('fields', arguments.get('value_field', ()))
            declared = (declared,) if isinstance(declared, str) else declared
            missing = [name for name in (*declared, arguments.get('groupby'))
                       if name is not None and name not in available]
            if missing:
                raise ScientificDiagnostic('METADATA_FIELD_UNAVAILABLE',
                    f'Select exact {axis} fields. Unavailable: {", ".join(missing)}. Available: {", ".join(available)}.')
            return dict(arguments, input_sha256=observed.sha256)
        return arguments
    bound = prepare_grouping_field(arguments, context, field_argument='groupby')
    observed = context.existing(bound['input_path'])
    if observed is not None:
        field, choices = numerical_field(observed, bound.get('value_field'))
        if field is None:
            if choices:
                raise field_question('value_field', choices, bound, numerical=True)
            raise ScientificDiagnostic('OBSERVATION_NUMERIC_UNAVAILABLE',
                                       'The selected input has no eligible numerical observation field.')
        bound = dict(bound, value_field=field, input_sha256=observed.sha256)
    missing = tuple(k for k in ('groupby', 'value_field', 'statistic') if not bound.get(k))
    if missing:
        raise ScientificInputRequired(*parameter_requirements(context.tool, missing), bindings=bound)
    return bound


def tool_spec():
    pub = owner.publication
    file_ports = dict(dataset='input_path', comparison='comparison_path', additional='additional_path')
    upstream = ('raw_scatac_dataset.v1', 'scatac_matrix_h5ad.v1', 'native_matrix_h5ad.v1',
                'cell_embedding_h5ad.v1', 'hierarchical_annotation_h5ad.v1', 'cell_annotation.v1')
    return ToolSpec(name=owner.TOOL, function=owner.summarize_cell_observations, implementation_package='pandas',
        required_arguments=dict(input_path=arg((str, Path), 'Exact H5AD containing observation fields.',
            artifacts=(A.RAW_SCATAC,), source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT),
            output_dir=arg((str, Path), 'Managed scientific publication destination.')),
        optional_arguments=dict(
            groupby=arg((str,), 'Exact existing categorical observation field for grouping.',
                        scientific_parameter=True, conversational_exact_string=True, observation_source='dataset'),
            value_field=arg((str,), 'Exact existing real numerical observation field to summarize.',
                            scientific_parameter=True, conversational_exact_string=True, observation_source='dataset'),
            statistic=arg((str,), 'Requested descriptive statistic, calculated on finite values.',
                          scientific_parameter=True, choices=owner.STATISTICS, conversational_choice=True, planner_choice=True),
            axis=arg((str,), 'Metadata axis. obs for cells (default), var for features.', choices=('obs', 'var'),
                     scientific_parameter=True, conversational_choice=True, planner_choice=True),
            analysis=arg((str,), 'Summary for missing and unique counts, counts for actual categories and proportions, numerical for descriptive statistics, comparison for paired category correspondence and agreement.',
                         choices=owner.ANALYSES, scientific_parameter=True, conversational_choice=True, planner_choice=True),
            fields=arg((str, list, tuple), 'Exact field name or list of field names to explore.',
                       scientific_parameter=True, conversational_exact_string=True),
            metrics=arg((str, list, tuple), 'One or several statistics. Omit for the default numerical distribution summary.',
                        scientific_parameter=True, conversational_exact_string=True),
            figure=arg((str,), 'Draw the requested analysis. Use sankey for ordered categorical correspondence or proportion for a category proportion plot.', choices=('plot', 'proportion', 'sankey'),
                       scientific_parameter=True, planner_choice=True),
            sankey_stages=arg((str,list,tuple), 'Ordered exact observation fields for Sankey. Use source.N:field for a file in the captured attachment list, or an unqualified field on the selected primary dataset.',
                              scientific_parameter=True, conversational_exact_string=True),
            sankey_sources=arg((Mapping,), 'Exact path and digest of each selected captured stage source.'),
            **{key: arg((str,Path), 'Selected additional H5AD containing categorical stages.',
                        artifacts=(A.RAW_SCATAC,), source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT)
               for role, key in file_ports.items() if role != 'dataset'},
            input_sha256=arg((str,), 'Exact source checksum.')),
        application_inputs=frozenset(('input_sha256', 'value_field', 'sankey_sources')),
        source_encodings={role: ('h5ad',) for role in file_ports}, source_input_types={role: ('h5ad',) for role in file_ports},
        scientific_contract=lambda _: ScientificContract(inputs={role: {'format': 'h5ad'} for role in file_ports},
                                                          effects={'dataset_focus': 'preserve'}),
        preparation_owner=prepare_operation, recovery_policy_version=owner.POLICY,
        durable_hooks=DurableToolHooks(owner.execute, pub.recover), exception_classifier=classify,
        scientific_delivery=delivery_spec(owner, 'scientific_native_result', figures=(('statistics.png', 'grouped_observation_statistics'), ('sankey.png', 'categorical_sankey')),
            complete_output=('manifest_path', 'Metadata statistics')),
        scientific_authority=ScientificAuthorityHooks(kind=owner.KIND, producer_ports=('statistics',),
            describe=pub.describe, publication_record=pub.publication_record,
            reuse_result=pub.reuse_result, proof_metadata=pub.proof_metadata, independent_active_publications=True),
        result_contract=ResultContract('ObservationStatisticsResult', owner.RESULT_FIELDS,
            planning_fields={'manifest_path': _planning_result('Grouped table, counts and optional figure publication.', bindable=True),
                'manifest_sha256': _planning_result('Exact publication checksum.', bindable=True),
                'statistics': _planning_result('Per-group statistic and total and finite counts.', bindable=False)}),
        planning=_tool_planning(PlanningToolRole.OPERATION, 'Explore actual AnnData obs or var values using descriptive statistics, category counts, grouped composition and paired field comparisons.',
            'For counts or summary, provide one or several exact fields if known. For donor-by-cell-type composition use counts with groupby. For label correspondence and literal agreement use comparison with one or several fields and the comparison field as groupby.',
            'Use numerical for overall or grouped distributions. The existing groupby, value_field and statistic interface also supports single grouped numerical summaries. Request a figure only when wanted.',
            'For Sankey, set figure=sankey and supply ordered sankey_stages. Captured attachments can supply stages via exact source.N:field values, aligned to the primary dataset by cell IDs.',
            'Read the actual dataset to answer metadata questions. The complete statistics table records counts and denominators.'),
        semantic_planning=SemanticToolSpec(consumer_ports=(
            *(Consumer(role, (member('dataset', key),), role == 'dataset',
                request_sources=(request(key, rm('dataset', key)),), accepted_upstream_types=upstream,
                upstream_member_names=(('cell_annotation.v1', 'dataset', 'annotation'),)) for role, key in file_ports.items()),
            scalar('output_dir', required=True), *(scalar(k, required=False) for k in ('groupby', 'value_field', 'statistic', 'axis', 'analysis', 'fields', 'metrics', 'figure', 'sankey_stages'))),
            producer_ports=(Producer('statistics', owner.CONTRACT,
                (member('path', 'manifest_path'), member('sha256', 'manifest_sha256'))),)))
