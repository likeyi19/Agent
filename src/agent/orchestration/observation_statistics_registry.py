"""AI Research registration for grouped numerical observation summaries."""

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
            figure=arg((str,), 'Draw the grouped statistics only when requested.', choices=('plot',),
                       scientific_parameter=True, planner_choice=True),
            input_sha256=arg((str,), 'Exact source checksum.')),
        application_inputs=frozenset(('input_sha256', 'value_field')),
        source_encodings={'dataset': ('h5ad',)}, source_input_types={'dataset': ('h5ad',)},
        scientific_contract=lambda _: ScientificContract(inputs={'dataset': {'format': 'h5ad'}},
                                                          effects={'dataset_focus': 'preserve'}),
        preparation_owner=prepare_operation, recovery_policy_version=owner.POLICY,
        durable_hooks=DurableToolHooks(owner.execute, pub.recover), exception_classifier=classify,
        scientific_delivery=delivery_spec(owner, 'scientific_native_result', figures=(('statistics.png', 'grouped_observation_statistics'),)),
        scientific_authority=ScientificAuthorityHooks(kind=owner.KIND, producer_ports=('statistics',),
            describe=pub.describe, publication_record=pub.publication_record,
            reuse_result=pub.reuse_result, proof_metadata=pub.proof_metadata, independent_active_publications=True),
        result_contract=ResultContract('ObservationStatisticsResult', owner.RESULT_FIELDS,
            planning_fields={'manifest_path': _planning_result('Grouped table, counts and optional figure publication.', bindable=True),
                'manifest_sha256': _planning_result('Exact publication checksum.', bindable=True),
                'statistics': _planning_result('Per-group statistic and total and finite counts.', bindable=False)}),
        planning=_tool_planning(PlanningToolRole.OPERATION, 'Calculate grouped descriptive statistics of a numerical AnnData obs field.',
            'Use the H5AD containing both selected observation fields.',
            'Select the requested statistic. Mean is used for an explicit request for the average. Set figure=plot when asked to draw the statistics.',
            'Leave implicit fields to Canonical Preparation when their exact names are unresolved. Publish a table and report total and finite counts.'),
        semantic_planning=SemanticToolSpec(consumer_ports=(
            Consumer('dataset', (member('dataset', 'input_path'),), True,
                request_sources=(request('input_path', rm('dataset', 'input_path')),),
                accepted_upstream_types=('raw_scatac_dataset.v1', 'scatac_matrix_h5ad.v1', 'native_matrix_h5ad.v1',
                                         'cell_embedding_h5ad.v1', 'hierarchical_annotation_h5ad.v1')),
            scalar('output_dir', required=True), *(scalar(k, required=False) for k in ('groupby', 'value_field', 'statistic', 'figure'))),
            producer_ports=(Producer('statistics', owner.CONTRACT,
                (member('path', 'manifest_path'), member('sha256', 'manifest_sha256'))),)))
