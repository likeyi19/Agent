"""Single production iterative annotation operation and its native authority."""
from pathlib import Path
from agent.tools.analysis import iterative_annotation as coordinator, hierarchical_annotation as owner
from .native_matrix_registry import classify as native_classify


def classify(exception):
    from .annotation_runs import AnnotationChildError
    from .registry import ErrorClassification
    if isinstance(exception, AnnotationChildError):
        error = exception.error
        return ErrorClassification(error.category, error.code, error.details.get('public_diagnostic'))
    return native_classify(exception)


def annotation_tool_spec():
    from .registry import (ToolSpec, ResultContract, DurableToolHooks, ScientificAuthorityHooks,
        ArtifactSemanticKind as A, PlanningToolRole, PlanningSourceEligibility as S, SemanticToolSpec,
        SemanticConsumerPortSpec as Consumer, SemanticProducerPortSpec as Producer,
        _planning_argument as arg, _planning_result, _tool_planning, _semantic_member as member,
        _semantic_argument_port as scalar)
    required = dict(
        input_path=arg((str, Path), 'Original scATAC H5AD with the intended ordered cells; retain all scientific slots.',
            artifacts=(A.RAW_SCATAC,), source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT),
        marker_reference_id=arg((str,), 'Exact managed unified marker reference selected during preparation.'),
        output_dir=arg((str, Path), 'Managed hierarchical publication destination.'))
    optional = dict(grouping_path=arg((str, Path), 'Optional distinct accepted native initial clustering. Omit groups when reusing an original obs group_column; inspection is not a clustering result.',
            artifacts=(A.RAW_SCATAC,), source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT),
        group_column=arg((str,), 'Explicit original source obs column to reuse at level 1; user-supplied grouping, without validation of biological identity or derivation.',
            scientific_parameter=True, observation_source='source'),
        input_sha256=arg((str,), 'Exact original file identity.'),
        activity_path=arg((str, Path), 'Optional exact accepted suitable Gene Activity H5AD. Omit to let annotation construct SnapATAC2 Gene Activity.', source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT),
        activity_source_path=arg((str, Path), 'Optional separate, aligned accepted source for SnapATAC2 Gene Activity. Preparation can bind the exact fragment-backed ancestor of a peak matrix.', source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT),
        gene_anno_path=arg((str, Path), 'Native gene annotation reference.', source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT),
        gene_anno_sha256=arg((str,), 'Exact gene annotation reference identity.'))
    parameters = dict(
        activity_kwargs=((dict,), 'Exact native Gene Activity kwargs.'),
        maximum_levels=((int,), f'Maximum hierarchy depth, including initial level 1; default {coordinator.DEFAULT_MAXIMUM_LEVELS}.'),
        local_kwargs=((dict,), 'Exact local SnapATAC2 parameters by native function.'),
        parameter_selection=((str,), 'Bounded ASW for unspecified local resolution, or explicitly requested native_defaults.'),
        tissue=((str,), 'Explicit marker-reference tissue scope name or ID. ALL leaves the query unrestricted.'),
        assembly=((str,), 'Genome assembly of the selected source coordinates.'),
        species=((str,), 'Declared specimen species name or canonical ID.'),
        operation_overrides=((dict,), 'Result-scoped branch/operation edits captured by the existing parameter editor.'))
    for name, (types, description) in parameters.items():
        options = dict(scientific_parameter=True)
        if types == (dict,): options['conversational_json_object'] = True
        elif types == (str,): options['conversational_exact_string'] = True
        optional[name] = arg(types, description, **options)
    optional['tissue_context'] = arg((str,), 'Original optional specimen anatomy, separate from the marker scope.', scientific_parameter=True, conversational_exact_string=True)
    optional['previous_annotation_path'] = arg((str, Path), 'Exact selected accepted annotation for dependency-checked result editing.', source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT)
    ports = [Consumer.supplied('source', (member('dataset','input_path'),), True,
        accepted_upstream_types=('raw_scatac_dataset.v1','scatac_matrix_h5ad.v1','hierarchical_annotation_h5ad.v1','native_matrix_h5ad.v1'))]
    for name in ('grouping', 'activity', 'activity_source'):
        ports.append(Consumer.supplied('groups' if name=='grouping' else name, (member('dataset',name+'_path'),), False,
            accepted_upstream_types=('native_matrix_h5ad.v1',)))
    ports.append(Consumer.supplied('gene_anno', (member('path','gene_anno_path'),member('sha256','gene_anno_sha256')), False))
    ports.append(Consumer('previous_annotation', (member('manifest_path','previous_annotation_path'),), False, accepted_upstream_types=('hierarchical_annotation.v1',)))
    excluded = {'previous_annotation_path','input_path','grouping_path','activity_path','activity_source_path','gene_anno_path','gene_anno_sha256'}
    ports.extend(scalar(k, required=k in required) for k in (*required,*optional) if k not in excluded)
    from .native_delivery import delivery_spec
    pub = owner.publication
    from agent.application.annotation_preparation import prepare_operation
    return ToolSpec(owner.TOOL, coordinator.annotate_scATAC_cell_types, required, optional,
        ResultContract('HierarchicalAnnotation', owner.RESULT_FIELDS,
            planning_fields={k:_planning_result('Accepted hierarchical annotation and complete evidence.',
                bindable=True,artifact=A.RAW_SCATAC if k=='annotated_h5ad_path' else A.SCATAC_CELL_TYPE_ANNOTATION)
                for k in owner.RESULT_FIELDS if k.endswith(('_path','_sha256'))}),
        classify, additional_products={'annotations': 'annotations_path', 'hierarchy': 'hierarchy_path', 'subdivisions': 'subdivisions_path'},
        scientific_contract=owner.scientific_contract, child_operations=owner.annotation_operations, child_arguments=owner.child_arguments,
        result_parameters=owner.parameter_fields, edit_arguments=owner.edit_arguments, preparation_owner=prepare_operation, source_encodings={'source':('h5ad',),'groups':('tsv',),'gene_anno':('gtf','gff')}, source_input_types={'source':('h5ad',), 'groups':('groups',),'gene_anno':('attachment',)}, recovery_policy_version='hierarchical-annotation-v1',
        durable_hooks=DurableToolHooks(coordinator.coordinate, owner.recover),
        scientific_authority=ScientificAuthorityHooks(owner.KIND, ('dataset','annotation'), pub.describe,
            pub.publication_record, pub.reuse_result, pub.proof_metadata),
        planning=_tool_planning(PlanningToolRole.OPERATION, 'Automatically annotate scATAC cell types hierarchically.',
            'Select the original scATAC dataset and exact accepted initial grouping. An explicit source group_column uses its obs field directly at level 1. '
            'If grouping is missing, plan only the necessary registered native prerequisites.',
            'Use activity or activity_source only for a distinct Gene Activity result or source explicitly selected by the researcher. '
            'Preparation binds any default Gene Activity source and method. Preserve explicit native kwargs. '
            'Capture declared species and optional specimen anatomy. The managed database and marker query scope are bound deterministically during preparation.',
            'The frozen method uses whole-dataset S0-M4, D3 Top-5 with a 5% gap and B-Q3-70 sibling support. '
            'Local feature selection, Spectral, KNN and Leiden run in peak space with bounded ASW. '
            'A valid level-1 result can be produced when local peak space is unavailable.',
            'UMAP is optional: reuse accepted coordinates without refitting. '
            'Labels are computational candidates, not biological validation.'),
        application_inputs=frozenset({'input_path','activity_path','activity_source_path','activity_kwargs','marker_reference_id','operation_overrides','previous_annotation_path',
            'species','assembly','tissue','tissue_context','grouping_path','gene_anno_path','gene_anno_sha256'}),
        semantic_planning=SemanticToolSpec(consumer_ports=tuple(ports),producer_ports=(
            Producer('annotation','hierarchical_annotation.v1',(member('manifest_path'),member('manifest_sha256')), lineage_from_port='source'),
            Producer('dataset','hierarchical_annotation_h5ad.v1',(member('dataset','annotated_h5ad_path'),member('sha256','annotated_h5ad_sha256')), lineage_from_port='source'))),
        scientific_delivery=delivery_spec(owner, 'scientific_annotation', h5ad_roles=('annotated.h5ad',),
            complete_output=('annotated_h5ad_path', 'Cell type annotations')),
        annotation_children=coordinator.CHILDREN)
