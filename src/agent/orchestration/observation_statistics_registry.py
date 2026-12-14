"""AI Research registration for AnnData metadata statistics."""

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
    pending = []
    try:
        bound = prepare_grouping_field(arguments, context, field_argument='groupby')
    except ScientificInputRequired as exc:
        pending.extend(exc.requirements)
        bound = exc.bindings
    observed = context.existing(bound['input_path'])
    if observed is not None:
        field, choices = numerical_field(observed, bound.get('value_field'))
        if field is not None:
            bound = dict(bound, value_field=field, input_sha256=observed.sha256)
        elif choices:
            pending.extend(field_question('value_field', choices, bound, numerical=True).requirements)
        elif pending:
            raise ScientificInputRequired(*pending, bindings=bound)
        else:
            raise ScientificDiagnostic('OBSERVATION_NUMERIC_UNAVAILABLE',
                                       'The selected input has no eligible numerical observation field.')
    missing = tuple(k for k in ('groupby', 'value_field', 'statistic')
                    if not bound.get(k) and not any(r.argument == k for r in pending))
    if pending or missing:
        raise ScientificInputRequired(*pending, *parameter_requirements(context.tool, missing), bindings=bound)
    return bound


def tool_spec():
    pub = owner.publication
    upstream = ('raw_scatac_dataset.v1', 'scatac_matrix_h5ad.v1', 'native_matrix_h5ad.v1',
                'cell_embedding_h5ad.v1', 'hierarchical_annotation_h5ad.v1', 'cell_annotation.v1')
    return ToolSpec(name=owner.TOOL, function=owner.summarize_cell_observations, implementation_package='pandas',
        required_arguments=dict(input_path=arg((str, Path), 'Exact H5AD containing observation fields.',
            artifacts=(A.RAW_SCATAC,), source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT),
            output_dir=arg((str, Path), 'Managed scientific publication destination.')),
        optional_arguments=dict(
            groupby=arg((str,), 'For grouped counts bind the grouping dimension here, even when described by its levels. Omitting groupby yields only marginal counts.',
                        scientific_parameter=True, conversational_exact_string=True, observation_source='dataset'),
            value_field=arg((str,), 'Exact existing real numerical observation field to summarize.',
                            operand_message='preparation.numericField',
                            scientific_parameter=True, conversational_exact_string=True, observation_source='dataset'),
            statistic=arg((str,), 'Requested descriptive statistic, calculated on finite values.',
                          scientific_parameter=True, choices=owner.STATISTICS, conversational_choice=True, planner_choice=True),
            axis=arg((str,), 'Metadata axis. obs for cells (default), var for features.', choices=('obs', 'var'),
                     scientific_parameter=True, conversational_choice=True, planner_choice=True),
            analysis=arg((str,), 'Use counts for category frequencies and proportions, with fields and groupby for joint counts. Use summary for missing and unique counts, numerical for descriptive statistics, comparison for paired correspondence and agreement.',
                         choices=owner.ANALYSES, scientific_parameter=True, conversational_choice=True, planner_choice=True),
            fields=arg((str, list, tuple), 'Bind the column whose categories to count within each group or whose values to summarize. Multiple fields are analyzed separately. Omit for all fields other than groupby.',
                       operand_message='preparation.summaryField',
                       scientific_parameter=True, conversational_exact_string=True, observation_source='dataset'),
            metrics=arg((str, list, tuple), 'One or several statistics. Omit for the default numerical distribution summary.',
                        scientific_parameter=True, conversational_exact_string=True),
            figure=arg((str,), 'Draw a statistical plot or a category proportion plot.', choices=('plot', 'proportion'),
                       scientific_parameter=True, planner_choice=True),
            input_sha256=arg((str,), 'Exact source checksum.')),
        application_inputs=frozenset(('input_sha256', 'value_field')),
        source_encodings={'dataset': ('h5ad',)}, source_input_types={'dataset': ('h5ad',)},
        scientific_contract=lambda _: ScientificContract(inputs={'dataset': {'format': 'h5ad'}},
                                                          effects={'dataset_focus': 'preserve'}),
        preparation_owner=prepare_operation, recovery_policy_version=owner.POLICY,
        durable_hooks=DurableToolHooks(owner.execute, pub.recover), exception_classifier=classify,
        scientific_delivery=delivery_spec(owner, 'scientific_native_result', figures=(('statistics.png', 'grouped_observation_statistics'), ('sankey.png', 'categorical_sankey')),
            tables=(('statistics.tsv', 'tsv'), ('sankey.tsv', 'tsv')),
            complete_output=('manifest_path', 'Metadata statistics')),
        scientific_authority=ScientificAuthorityHooks(kind=owner.KIND, producer_ports=('statistics',),
            describe=pub.describe, publication_record=pub.publication_record,
            reuse_result=pub.reuse_result, proof_metadata=pub.proof_metadata, independent_active_publications=True),
        result_contract=ResultContract('ObservationStatisticsResult', owner.RESULT_FIELDS,
            planning_fields={'manifest_path': _planning_result('Grouped table, counts and optional figure publication.', bindable=True),
                'manifest_sha256': _planning_result('Exact publication checksum.', bindable=True),
                'statistics': _planning_result('Per-group statistic and total and finite counts.', bindable=False)}),
        planning=_tool_planning(PlanningToolRole.OPERATION,
            'Summarize AnnData obs or var values, using analysis=counts for categories within groups even alongside inspection '
            'and capturing both dimensions (fields for categories, groupby for groups) by binding each to the selected source '
            'or listing it in missing_parameters if ambiguous.',
            'Omitting groupby gives only marginal counts. For label correspondence and literal agreement use comparison with the comparison field as groupby.',
            'Use numerical for overall or grouped distributions. The existing groupby, value_field and statistic interface also supports single grouped numerical summaries. Request a figure only when wanted.',
            'Read the actual dataset to answer metadata questions. The complete statistics table records counts and denominators.'),
        semantic_planning=SemanticToolSpec(consumer_ports=(
            Consumer('dataset', (member('dataset', 'input_path'),), True,
                request_sources=(request('input_path', rm('dataset', 'input_path')),),
                accepted_upstream_types=upstream,
                upstream_member_names=(('cell_annotation.v1', 'dataset', 'annotation'),)),
            scalar('output_dir', required=True), *(scalar(k, required=False) for k in ('groupby', 'value_field', 'statistic', 'axis', 'analysis', 'fields', 'metrics', 'figure'))),
            producer_ports=(Producer('statistics', owner.CONTRACT,
                (member('path', 'manifest_path'), member('sha256', 'manifest_sha256'))),)))
