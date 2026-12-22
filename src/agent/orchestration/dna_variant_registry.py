"""Semantic entry point for native EpiZoo DNA variant effects."""
from pathlib import Path

from agent.tools.analysis import cell_representation as rep, dna_variants as owner, species_model
from .native_callable_registry import classify
from .native_delivery import delivery_spec
from .registry import (
    ArtifactSemanticKind as A, DurableToolHooks, PlanningSourceEligibility as S, PlanningToolRole,
    ResultContract, ScientificAuthorityHooks, SemanticConsumerPortSpec as Consumer,
    SemanticProducerPortSpec as Producer, SemanticToolSpec, ToolSpec, _planning_argument as arg,
    _planning_result, _semantic_argument_port as scalar, _semantic_member as member,
    _semantic_request as request, _semantic_request_member as rm, _tool_planning,
)


def tool_spec():
    exact = dict(scientific_parameter=True, conversational_exact_string=True)
    scientific = dict(scientific_parameter=True)
    required = dict(input_path=arg((str, Path), 'Selected reference scATAC H5AD.',
        source=S.REQUEST_INPUT_OR_UPSTREAM_RESULT, artifacts=(A.RAW_SCATAC,)),
        output_dir=arg((str, Path), 'Managed scientific output directory.'))
    options = dict(
        variants=arg((dict,), 'Exact inline variant records. Use chrom, 1-based pos, ref and alt, '
            'or a zero-based start/end SNV interval, or exact ccre, ref_sequence and alt_sequence. Optional id. For a batch use an object with a variants list.',
            conversational_json_object=True, conversational_members=(
                ('chrom','string'), ('pos','number'), ('start','number'), ('end','number'), ('ref','string'), ('alt','string'), ('id','string'),
                ('ccre','string'), ('ref_sequence','string'), ('alt_sequence','string')), **scientific),
        population_scope=arg((str,), 'Use all for complete reference, groups for separate observed values, '
            'combined only when explicitly requesting one pooled analysis.', choices=('all','groups','combined'),
            conversational_choice=True, **scientific),
        group_column=arg((str,), 'Exact observation grouping field.', scientific_parameter=True,
                         observation_source='dataset'),
        groups=arg((str, list, tuple), 'Exact selected observation values. Leave unspecified to offer observed groups.', **exact),
        cancer_column=arg((str,), 'Exact observation field with trained cancer model labels. Independent of analysis groups.',
                          observation_source='dataset', **exact),
        cancer_label=arg((str,), 'Explicit common cancer model label for all selected reference cells.', **exact),
        species=arg((str,), 'Reference cellular and model species.', **exact),
        assembly=arg((str,), 'Assembly shared by model vocabulary, reference data and genomic SNVs.', **exact),
        model_resource_id=arg((str,), 'Explicit compatible installed EpiZoo resource.', **exact),
        genome_resource_id=arg((str,), 'Exact qualified indexed genome for genomic SNVs.', **exact),
        seam_resource_id=arg((str,), 'Compatible pretrained SEAM resource.', **exact),
        matrix_semantics=arg((str,), 'Observed reference accessibility measurement.', choices=rep.MEASUREMENTS,
                             conversational_choice=True, **scientific),
        maf_cancer_type=arg((str,), 'Explicit cancer or GDC project for a MAF without an observed project field.', **exact),
        maf_deduplication=arg((bool,), 'Apply the original research MAF noncoding classes and deduplicate exact observations within cancer and classification.', operand_message='preparation.mafDeduplication', **scientific),
        device=arg((str,), 'Native execution device.', **exact),
        eps=arg((float, int), 'Native log fold change pseudocount, default 1e-6.', **scientific),
        use_amp=arg((bool,), 'Native automatic mixed precision, default enabled on CUDA.', operand_message='preparation.useAmp', **scientific),
        return_predictions=arg((bool,), 'Request complete reference and alternative decoder matrices. Default false.', operand_message='preparation.returnPredictions', **scientific),
    )
    for key, description, minimum in (
        ('batch_size','Reference inference DataLoader batch size.',1), ('cell_max_length','Maximum cell tokens including special tokens.',2),
        ('max_length','Native SEAM max_length, default 512.',2), ('top_k','Cells selected by global impact, default 200.',1),
        ('window_size','Decoder features on each side of the affected cCRE, default 10.',0),
        ('seed','Native inference sampling random seed.',0), ('figure_limit','Maximum plotted variants or ranking rows.',1),
        ('figure_match','One-based variant–cCRE match to display in sequence and cell figures.',1),
    ):
        options[key] = arg((int,), description, minimum=minimum, **scientific)
    ports = [Consumer('dataset', (member('dataset', 'input_path'),), True,
        request_sources=(request('input_path', rm('dataset', 'input_path')), request('reference_path', rm('dataset', 'reference_path'))),
        accepted_upstream_types=('raw_scatac_dataset.v1','native_matrix_h5ad.v1','scatac_matrix_h5ad.v1',
                                 'hierarchical_annotation_h5ad.v1'))]
    path_fields = {'input_path'}
    for role, prefix, artifact, upstream in (
        ('variant_table','variant',A.DNA_VARIANTS,()),
        ('model','trained_model',A.EPIZOO_CHECKPOINT,
         (rep.OWNERS[rep.TRAIN].CONTRACT, rep.OWNERS[species_model.POSTTRAIN].CONTRACT)),
        ('plot_source','plot_source',A.DNA_VARIANT_EFFECTS,(owner.CONTRACT,)),
    ):
        path, sha = prefix+'_path', prefix+'_sha256'
        eligibility = S.UPSTREAM_RESULT_ONLY if role == 'plot_source' else S.REQUEST_INPUT_OR_UPSTREAM_RESULT
        options[path] = arg((str, Path), 'Exact selected ' + role + ' source.', artifacts=(artifact,), source=eligibility)
        options[sha] = arg((str,), 'Exact source checksum.', source=eligibility)
        sources = () if role == 'plot_source' else (request(path, rm('path', path), rm('sha256',sha)),)
        ports.append(Consumer(role,(member('path',path),member('sha256',sha)),False,
                              request_sources=sources,accepted_upstream_types=upstream))
        path_fields.update((path, sha))
    from .model_inputs import model_inputs
    from agent.tools.analysis.species_model import FORMATS, SINGLE_FILES
    uploads = model_inputs(options,ports,labels='Cancer labels in model index order.',
                           seam_weights=('pt','pth','bin'), **{k:FORMATS[k] for k in SINGLE_FILES})
    path_fields.update(k+'_'+suffix for k in uploads for suffix in ('path','sha256'))
    path_fields.add('model_labels')
    options['df_corpus_cells'] = arg((int,), 'Number of cells underlying document frequencies.',minimum=1,scientific_parameter=True)
    pub = owner.publication
    return ToolSpec(name=owner.TOOL, function=owner.score_dna_variants, required_arguments=required,
        optional_arguments=options, preparation_owner=owner.prepare_operation,
        scientific_contract=owner.scientific_contract,
        application_inputs=frozenset(('variant_sha256', 'species', 'assembly', 'model_resource_id',
            'genome_resource_id', 'seam_resource_id', 'matrix_semantics', *owner.PLOT_SOURCE)),
        source_input_types={**dict.fromkeys(uploads,('attachment',)),'dataset': ('h5ad',), 'variant_table': ('attachment',)},
        source_encodings={**uploads,'variant_table': ('vcf','tsv','csv','maf')},
        result_contract=ResultContract(owner.TOOL, owner.RESULT_FIELDS, planning_fields={
            'manifest_path': _planning_result('Exact native variant-effect publication.', bindable=True, artifact=A.DNA_VARIANT_EFFECTS),
            'manifest_sha256': _planning_result('Exact variant-effect publication checksum.', bindable=True),
        }),
        planning=_tool_planning(PlanningToolRole.OPERATION,
            'Score DNA variants in individual scATAC reference cells using native EpiZoo mutation inference.',
            'Use supplied genomic SNVs (MAF, VCF, TSV, CSV or exact inline CHROM/POS/REF/ALT) or exact paired DNA with model cCRE identity. '
            'Use compatible pretrained EpiZoo, accepted fine-tuned EpiZoo or EpiZooCancer, or post-trained single-species EpiZooX. '
            'For EpiZooCancer bind its trained cancer context independently of population grouping. '
            'If both zero-shot and cancer scoring are requested, use two calls with the same cells, variants, resources and sampling settings.',
            'Bind the selected reference dataset, observed groups and matching resources. Evaluate each selected group independently '
            'unless explicitly combined. Leave unknown values for deterministic selection. Native score is magnitude; signed local '
            'effect distinguishes increases and decreases. Rank by descending directional LoA within each population. '
            'Report effective SEAM encoding coverage. Full matrices are optional.',
            capability_ids=('dna_variant_effects',)),
        semantic_planning=SemanticToolSpec(consumer_ports=(*ports, *(scalar(key, required=key in required)
            for key in (*required, *options) if key not in path_fields)),
            producer_ports=(Producer('effects', owner.CONTRACT,
                (member('path','manifest_path'), member('sha256','manifest_sha256'))),)),
        scientific_delivery=delivery_spec(owner, 'scientific_native_result', figures=owner.FIGURES,
                                          complete_output=('manifest_path','DNA variant effects')),
        durable_hooks=DurableToolHooks(owner.execute, pub.recover), recovery_policy_version=owner.CONTRACT,
        exception_classifier=classify, scientific_authority=ScientificAuthorityHooks(kind=owner.KIND,
            producer_ports=('effects',), describe=pub.describe, publication_record=pub.publication_record,
            reuse_result=pub.reuse_result, proof_metadata=pub.proof_metadata, independent_active_publications=True))
