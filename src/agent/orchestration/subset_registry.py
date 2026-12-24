"""AI Research registration for exact observation-based AnnData subsetting."""

from pathlib import Path


def tool_spec():
    from agent.application.subset_preparation import CRITERION_MEMBER_PATTERN, prepare_operation, scientific_contract
    from agent.tools.analysis import cell_subsetting as owner
    from .native_delivery import delivery_spec
    from .native_matrix_registry import classify
    from .registry import (ArtifactSemanticKind as A, DurableToolHooks, PlanningSourceEligibility as S,
        PlanningToolRole, ResultContract, ScientificAuthorityHooks, SemanticConsumerPortSpec as Consumer,
        SemanticProducerPortSpec as Producer, SemanticToolSpec, ToolSpec, _planning_argument as arg,
        _planning_result, _semantic_argument_port as scalar, _semantic_member as member,
        _tool_planning)

    publication = owner.publication
    return ToolSpec(name=owner.TOOL, function=owner.subset_cells, implementation_package='AnnData',
        required_arguments=dict(
            input_path=arg((str, Path), 'Single-cell or embedding H5AD with observation metadata.',
                           artifacts=(A.RAW_SCATAC, A.EPIZOO_EMBEDDING), source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT),
            output_dir=arg((str, Path), 'Managed scientific publication destination.')),
        optional_arguments=dict(
            criteria=arg((dict,), 'Use one criteria object of quoted members. For condition i use field_i, '
                         'in_i_j or out_i_j for each category j, gt/ge/lt/le/eq/ne_i for a threshold, '
                         'isna_i or notna_i for missing or present. Index from 1. Quote missing operands '
                         'as directives for preparation. Use in_i or out_i for unresolved lists.',
                         scientific_parameter=True, conversational_json_object=True,
                         conversational_member_pattern=CRITERION_MEMBER_PATTERN),
            selections=arg((dict,), 'Exact answers to observed filter questions.',
                           scientific_parameter=True, conversational_json_object=True),
            filters=arg((list, tuple), 'Exact observation filters resolved by Preparation.'),
            input_sha256=arg((str,), 'Exact source checksum.')),
        application_inputs=frozenset(('filters', 'input_sha256')),
        source_input_types={'dataset': ('h5ad',)},
        preparation_owner=prepare_operation, scientific_contract=scientific_contract,
        exception_classifier=classify, durable_hooks=DurableToolHooks(owner.execute, publication.recover),
        recovery_policy_version=owner.POLICY,
        scientific_delivery=delivery_spec(owner, 'scientific_native_result', h5ad_roles=('subset.h5ad',)),
        scientific_authority=ScientificAuthorityHooks(kind=owner.KIND, producer_ports=('dataset',),
            describe=publication.describe, publication_record=publication.publication_record,
            reuse_result=publication.reuse_result, proof_metadata=publication.proof_metadata,
            independent_active_publications=True),
        result_contract=ResultContract('CellSubsetResult', owner.RESULT_FIELDS, planning_fields={
            'matrix_path': _planning_result('H5AD with selected observations in source order.', bindable=True, artifact=A.RAW_SCATAC),
            'matrix_sha256': _planning_result('Exact subset H5AD digest.', bindable=True, artifact=A.RAW_SCATAC),
            'n_original_cells': _planning_result('Cells in the immediate input before filtering.', bindable=False),
            'n_cells': _planning_result('Cells retained by the applied observation predicates.', bindable=False),
            'retained_proportion': _planning_result('Retained cells divided by immediate input cells (zero for an empty input).', bindable=False)}),
        planning=_tool_planning(PlanningToolRole.OPERATION,
            'Select or exclude cells by observed H5AD metadata, including missing or present values, categorical groups and numerical thresholds.',
            'Use the exact selected dataset and grounded criteria; Preparation can inspect observation fields and values.',
            'Output preserves inherited embeddings. Recompute neighbors on the subset for a new UMAP.',
            'No species, assembly, count matrix, train step or embedding extraction is required.'),
        semantic_planning=SemanticToolSpec(consumer_ports=(
            Consumer.supplied('dataset', (member('dataset', 'input_path'),), True,
                accepted_upstream_types=('raw_scatac_dataset.v1', 'scatac_matrix_h5ad.v1',
                    'native_matrix_h5ad.v1', 'cell_embedding_h5ad.v1', 'hierarchical_annotation_h5ad.v1')),
            scalar('output_dir', required=True), scalar('criteria', required=False), scalar('selections', required=False)),
            producer_ports=(Producer('dataset', 'native_matrix_h5ad.v1',
                (member('dataset', 'matrix_path'), member('sha256', 'matrix_sha256')), lineage_from_port='dataset'),)))
