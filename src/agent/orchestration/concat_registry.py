"""Expose ordered H5AD operands through the planner's existing atomic ports."""
from inspect import Parameter, Signature
from pathlib import Path

from agent.tools.analysis import cell_concatenation as owner
from .scientific_inputs import ScientificContract, ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement


def prepare_operation(arguments, context):
    from agent.tools.analysis.peak_h5ad import _axis_names, inspect, metadata_item
    import h5py

    from agent.schemas import StepOutputRef
    from agent.tools.analysis.cell_representation import RDI_REFERENCES
    from agent.tools.analysis.categorical import selected_observations

    check_join = 'join' not in arguments
    references = [args for name, args in context.selected.values() if name in RDI_REFERENCES
                  and isinstance(source := args.get('input_path'), StepOutputRef)
                  and source.step_id == context.step_id]
    automatic = bool(references) and not any(ref.get('batch_label') for ref in references)
    proposed = arguments.get('source_label') if 'label' not in arguments else None
    if not context.observe_existing or not (check_join or proposed or references):
        return arguments
    baseline = None
    columns, batches, common = set(), [], None
    paths = owner.sources(arguments)
    for source in paths:
        if isinstance(source, (str, Path)):
            path = source
        else:
            existing = context.existing(source)
            if existing is None:
                break
            path = existing.path
        with h5py.File(path, 'r') as handle:
            if references or proposed:
                fields = metadata_item(handle, 'obs').attrs.get('column-order', ())
                columns.update(fields)
            if automatic:
                common = set(fields) if common is None else common.intersection(fields)
            if automatic and 'dataset' in fields:
                values = selected_observations(handle, ('dataset',), include_index=False)['dataset']
                labels = set(values.dropna())
                batches.append(labels if not values.isna().any() and all(str(v).strip() for v in labels) else set())
            if check_join:
                index = metadata_item(handle, 'var').attrs['_index']
                inspect(handle, metadata_paths=('var/' + index,), storage_only=True, max_logical_bytes=None)
                names = set(_axis_names(handle, 'var'))
                if baseline is not None and names != baseline:
                    break
                baseline = names
    else:
        result = dict(arguments)
        if references and proposed:
            result.pop('source_label', None)
        label = result.get('label')
        if (label if references else proposed) in columns:
            raise ScientificInputRequired(ScientificInputRequirement('label', 'label', 'scalar',
                dependencies=('source:bytes',), messages=('Choose a new column to preserve existing annotations.',)))
        if not automatic:
            return result
        # A supplied batch column that survives the join already resolves
        # how to group the reference, even when files contain several batches.
        from agent.tools.analysis.model_inputs import configuration
        if any(ref.get('weights_path') and ref.get('model_config_path')
               and configuration(ref).get('batch_label') in common for ref in references):
            return result
        if not batches:
            return result if label else dict(result, source_label='dataset')
        separate = all(len(v) == 1 for v in batches) and len(set.union(*batches)) == len(batches)
        if separate and len(batches) == len(paths):
            return result
        if not separate:
            # File provenance alone cannot decide how to group multi-batch references.
            from agent.application.dialogue_evidence import _unsafe_fact_field, _unsafe_fact_value
            fields = sorted(f for f in common if not _unsafe_fact_field(f) and not _unsafe_fact_value(f))
            offers = [dict(handle=f'batch.column.{i}', label=f, batch_label=f) for i, f in enumerate(fields)]
            offers.append(dict(handle='batch.files', label='One batch per input file'))
            answer = context.answers.get('source_label')
            if answer not in offers:
                raise ScientificInputRequired(ScientificInputRequirement('source_label', 'source_label',
                    dependencies=('source:bytes',), offers=tuple(offers),
                    applicability=dict(operand_message='preparation.referenceBatches')), bindings=result)
            if 'batch_label' in answer:
                return result
        if not label:
            label = 'source_file'
            while label in columns:
                label += '_'
            result['label'] = label
        return result
    if not check_join:
        return arguments
    raise ScientificInputRequired(ScientificInputRequirement('join', 'join', 'scalar',
        choices=('inner', 'outer'), dependencies=('source:bytes',),
        messages=('Choose inner to retain shared features only or outer to retain the union and fill absent values.',)))


def _output_properties(port, context, *, seen, names):
    """Concatenation retains values, but AnnData need not retain uns metadata."""
    if 'measurement.X' not in names:
        return {}
    import h5py
    from agent.tools.analysis.peak_h5ad import matrix_measurement, metadata_item
    from agent.tools.data.model_ccre_matrix import prepared_count_like
    from agent.tools._file_identity import snapshot, unchanged

    scope = context.admitted.get('scientific_context')
    known, unchecked = set(), []
    unknown = False
    checks = []
    arguments = context.selected[context.step_id][1]
    has_dataset = True
    for source in owner.sources(arguments):
        prior = scope.source_facts(source, context.selected).get('matrix_semantics') if scope else None
        path = source if context.observe_existing and isinstance(source, (str, Path)) else None
        if path is None and (existing := context.existing(source)) is not None:
            path = existing.path
        if path is None:
            properties = context.planned(source, seen=seen, names=names)
            has_dataset = has_dataset and bool(properties.get('obs.dataset'))
            observed = properties.get('measurement.X')
            partial = properties.get('partial_measurement.X')
            if partial:
                known.add(partial)
            checks.append(properties.get('count_like.X', properties.get('count_values.X')))
        else:
            before = snapshot(path)
            with h5py.File(path, 'r') as handle:
                observed = matrix_measurement(handle, 'X')
                if arguments.get('label'):
                    has_dataset = has_dataset and 'dataset' in metadata_item(handle, 'obs').attrs.get('column-order', ())
            unchanged({str(path): before})
            unchecked.append((path, before))
        if observed == 'unspecified_retained_measurement':
            observed = None
        known.update(value for value in (observed, prior) if value)
        unknown |= not (observed or prior)
    if len(known) > 1:
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED',
            'The input matrices have conflicting measurements. Select compatible inputs.')
    result = {}
    if known:
        result['partial_measurement.X' if unknown else 'measurement.X'] = known.pop()
    elif 'count_like.X' in names:
        for row in unchecked:
            if False in checks:
                break
            checks.append(prepared_count_like(*row))
        if False in checks or all(checks):
            result['count_like.X'] = all(checks)
    if 'reference_batch' in names:
        choice = context.admitted.get('operation_answers', {}).get(context.step_id, {}).get('source_label', {})
        if 'batch_label' in choice:
            result['reference_batch'] = choice['batch_label']
        elif arguments.get('source_label') or not has_dataset or choice.get('handle') == 'batch.files':
            result['reference_batch'] = arguments.get('label') or arguments.get('source_label')
    return result


def scientific_contract(arguments):
    fields = {'format': 'h5ad'}
    if label := arguments.get('label', arguments.get('source_label')):
        fields['obs.' + label] = True

    return ScientificContract(outputs={'dataset': fields}, resolve_output=_output_properties, effects={'cell_axis': 'concatenate'})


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
        application_inputs=frozenset(('source_label', 'label')),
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
            'Leave reference batch labeling to preparation unless explicitly requested. Omit unspecified join for preparation.'),
        semantic_planning=SemanticToolSpec(consumer_ports=tuple(ports),
            producer_ports=(Producer('dataset', 'native_matrix_h5ad.v1',
                (member('dataset', 'matrix_path'), member('sha256', 'matrix_sha256')), multiple_sources=True),)))
