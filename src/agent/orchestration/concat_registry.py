"""Expose ordered H5AD operands through the planner's existing atomic ports."""
from inspect import Parameter, Signature
from pathlib import Path

from agent.tools.analysis import cell_concatenation as owner
from .scientific_inputs import ScientificContract, ScientificInputRequired, ScientificInputRequirement


def prepare_operation(arguments, context):
    from agent.tools.analysis.peak_h5ad import _axis_names, inspect, metadata_item
    import h5py

    check_join = 'join' not in arguments
    proposed = arguments.get('source_label') if 'label' not in arguments else None
    if not context.observe_existing or not (check_join or proposed):
        return arguments
    baseline = None
    for source in owner.sources(arguments):
        if isinstance(source, (str, Path)):
            path = source
        else:
            existing = context.existing(source)
            if existing is None:
                break
            path = existing.path
        with h5py.File(path, 'r') as handle:
            if proposed and proposed in metadata_item(handle, 'obs').attrs.get('column-order', ()):
                raise ScientificInputRequired(ScientificInputRequirement('label', 'label', 'scalar',
                    dependencies=('source:bytes',), messages=('Choose a new column to preserve existing annotations.',)))
            if check_join:
                index = metadata_item(handle, 'var').attrs['_index']
                inspect(handle, metadata_paths=('var/' + index,), storage_only=True, max_logical_bytes=None)
                names = set(_axis_names(handle, 'var'))
                if baseline is not None and names != baseline:
                    break
                baseline = names
    else:
        return arguments
    if not check_join:
        return arguments
    raise ScientificInputRequired(ScientificInputRequirement('join', 'join', 'scalar',
        choices=('inner', 'outer'), dependencies=('source:bytes',),
        messages=('Choose inner to retain shared features only or outer to retain the union and fill absent values.',)))


def scientific_contract(arguments):
    fields = {'format': 'h5ad'}
    if label := arguments.get('label', arguments.get('source_label')):
        fields['obs.' + label] = True
    return ScientificContract(outputs={'dataset': fields}, effects={'cell_axis': 'concatenate'})


def tool_spec():
    from .semantic_wire_v4 import SEMANTIC_WIRE_MAX_SOURCES_PER_STEP
    from .native_delivery import delivery_spec
    from .native_matrix_registry import classify
    from .registry import (ArtifactSemanticKind as A, DurableToolHooks, PlanningSourceEligibility as S,
        PlanningToolRole, ResultContract, ScientificAuthorityHooks, SemanticConsumerPortSpec as Consumer,
        SemanticProducerPortSpec as Producer, SemanticToolSpec, ToolSpec, _planning_argument as arg,
        _planning_result, _semantic_argument_port as scalar, _semantic_member as member,
        _semantic_request as request, _semantic_request_member as rm, _tool_planning)

    required = dict(output_dir=arg((str, Path), 'Managed publication destination.'))
    exact = dict(scientific_parameter=True, conversational_exact_string=True)
    strategy = dict(scientific_parameter=True, conversational_choice=True, choices=('same', 'unique', 'first', 'only'))
    optional = dict(
        join=arg((str,), 'Shared features (inner) or union (outer).', choices=('inner', 'outer'),
                 operand_message='preparation.featureJoin', scientific_parameter=True, conversational_choice=True),
        merge=arg((str,), 'Merge non-observation annotations.', **strategy),
        uns_merge=arg((str,), 'Recursively merge uns.', **strategy),
        label=arg((str,), 'Write source keys to this obs column.', operand_message='preparation.newSourceColumn', **exact),
        source_label=arg((str,), 'For per-file batches without an explicit label, add a dataset column.',
                         choices=('dataset',), scientific_parameter=True, planner_choice=True),
        keys=arg((str, list, tuple), 'Ordered source keys, one per input.', **exact),
        index_unique=arg((str,), 'Delimiter between original cell index and source key.', **exact),
        fill_value=arg((int, float), 'Value for absent entries.', scientific_parameter=True),
        pairwise=arg((bool,), 'Include pairwise observation arrays.', scientific_parameter=True))
    ports = [scalar(k, required=k in required) for k in (*required, *optional)]
    types = {}
    # Every input on the wire can be a request, a prior result or a step output.
    for i in range(1, SEMANTIC_WIRE_MAX_SOURCES_PER_STEP + 1):
        port, field = f'dataset_{i}', f'input_{i}_path'
        types[port] = ('h5ad',)
        (required if i <= 2 else optional)[field] = arg((str, Path), 'Ordered H5AD input.',
            artifacts=(A.RAW_SCATAC, A.EPIZOO_EMBEDDING), source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT)
        ports.append(Consumer(port, (member('dataset', field),), i <= 2,
            request_sources=(request(field, rm('dataset', field)),),
            accepted_upstream_types=('raw_scatac_dataset.v1', 'scatac_matrix_h5ad.v1',
                'native_matrix_h5ad.v1', 'cell_embedding_h5ad.v1', 'hierarchical_annotation_h5ad.v1')))

    def invoke(**values):
        return owner.execute(values)

    defaults = {'join': 'inner', 'pairwise': False}
    invoke.__signature__ = Signature(Parameter(k, Parameter.KEYWORD_ONLY,
        default=Parameter.empty if k in required else defaults.get(k)) for k in (*required, *optional))
    publication = owner.publication
    return ToolSpec(name=owner.TOOL, function=invoke, implementation_package='AnnData',
        required_arguments=required, optional_arguments=optional,
        source_encodings=types, source_input_types=types,
        preparation_owner=prepare_operation, scientific_contract=scientific_contract,
        exception_classifier=classify, durable_hooks=DurableToolHooks(owner.execute, publication.recover),
        recovery_policy_version=owner.POLICY,
        scientific_delivery=delivery_spec(owner, 'scientific_native_result', h5ad_roles=('combined.h5ad',)),
        scientific_authority=ScientificAuthorityHooks(kind=owner.KIND, producer_ports=('dataset',),
            describe=publication.describe, publication_record=publication.publication_record,
            reuse_result=publication.reuse_result, proof_metadata=publication.proof_metadata,
            independent_active_publications=True),
        result_contract=ResultContract('CellConcatenationResult', owner.RESULT_FIELDS, planning_fields={
            'matrix_path': _planning_result('Combined H5AD.', bindable=True, artifact=A.RAW_SCATAC),
            'matrix_sha256': _planning_result('Combined H5AD digest.', bindable=True, artifact=A.RAW_SCATAC)}),
        planning=_tool_planning(PlanningToolRole.OPERATION,
            'Concatenate selected H5ADs by observations in dataset_1, dataset_2, ... order using anndata.concat.',
            'Use only for joint populations. For separate reference batches feed dataset to integration, excluding queries. Skip for an already merged reference.',
            'Use existing batch annotations or registered_choice source_label=dataset for per-file batches. Omit unspecified join for preparation.'),
        semantic_planning=SemanticToolSpec(consumer_ports=tuple(ports),
            producer_ports=(Producer('dataset', 'native_matrix_h5ad.v1',
                (member('dataset', 'matrix_path'), member('sha256', 'matrix_sha256')), multiple_sources=True),)))
