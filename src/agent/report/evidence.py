"""Deterministic, verified evidence projection for completed Agent runs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Literal, Mapping, TypedDict

import numpy as np

from agent.tools.analysis.sequence_optimization import RESULT_FIELDS as _DESIGN_FIELDS
from agent.tools.analysis.sequence_generation import RESULT_FIELDS as _GENERATION_FIELDS
from agent.tools.analysis import cell_concatenation, cell_subsetting, regulatory_motifs, sequence_attribution
from agent.tools.analysis import macs3 as _MACS3
from agent.tools.analysis import archr as _ARCHR
from agent.tools.analysis import monalisa as _MONALISA
from agent.tools.analysis import cicero_cds as _CICERO_CDS
from agent.tools.analysis.native_tables import PACKAGES as _NATIVE_TABLE_PACKAGES
from agent.tools.analysis.native_matrix import PACKAGES as _NATIVE_MATRIX_PACKAGES
from agent.tools.data import chromap_native as _CHROMAP_NATIVE
from agent.tools.analysis.chromvar_native import RESULT_FIELDS as _CHROMVAR_NATIVE_FIELDS, FACT_FIELDS as _CHROMVAR_NATIVE_FACTS
from agent.tools.analysis.motifmatchr import RESULT_FIELDS as _MATCH_FIELDS, FACT_FIELDS as _MATCH_FACTS
from agent.tools.analysis.chromvar import RESULT_FIELDS as _MOTIF_FIELDS, FACT_FIELDS as _MOTIF_FACTS
from agent.tools.analysis.scatac_regulatory_sequences import RESULT_FIELDS as _REGION_SEQUENCE_FIELDS
from agent.tools.analysis.sequence_prediction import RESULT_FIELDS as _SEQUENCE_FIELDS, EVAL_FIELDS as _SEQUENCE_EVAL_FIELDS
from agent.tools.analysis.epizoo_sequence import (PREDICT_FACTS as _EPI_SEQUENCE_FACTS,
    PREDICT_FIELDS as _SEQUENCE_SHARED_FIELDS, TRACK_FACTS as _EPI_TRACK_FACTS)
from agent.tools.data.fragment_inspection import RESULT_FIELDS as _FRAGMENT_INSPECTION_FIELDS
from .fragments import CONTRACT_FIELDS as _FRAGMENTS_FIELDS, FACT_FIELDS as _FRAGMENTS_FACT_FIELDS
from .bam_fragments import CONTRACT_FIELDS as _BAM_FRAGMENTS_FIELDS, FACT_FIELDS as _BAM_FRAGMENTS_FACT_FIELDS
from .annotation import CONTRACT_FIELDS as _ANNOTATION_FIELDS, FACT_FIELDS as _ANNOTATION_FACT_FIELDS
from .matrix_adoption import CONTRACT_FIELDS as _ADOPTED_MATRIX_FIELDS, FACT_FIELDS as _ADOPTED_MATRIX_FACT_FIELDS
from .matrix import CONTRACT_FIELDS as _MATRIX_FIELDS, FACT_FIELDS as _MATRIX_FACT_FIELDS
from .cell_selection import CONTRACT_FIELDS as _CELL_SELECTION_FIELDS, FACT_FIELDS as _CELL_SELECTION_FACT_FIELDS
from .barcode_qc import CONTRACT_FIELDS as _BARCODE_QC_FIELDS, FACT_FIELDS as _BARCODE_QC_FACT_FIELDS
from .external_fragments import CONTRACT_FIELDS as _EXTERNAL_FRAGMENTS_FIELDS, FACT_FIELDS as _EXTERNAL_FRAGMENTS_FACT_FIELDS

from agent.orchestration.registry import ToolRegistry
from agent.orchestration.verifier import verify_run, verify_step
from agent.schemas import (
    AgentError,
    AgentRunResult,
    ErrorCategory,
    JsonValue,
    RunStatus,
    StepOutputRef,
    VerificationCheck,
    VerificationResult,
)


RDI_REPRESENTATION_MEANINGS = {
    'X_epiagent_zero_shot': 'Zero-shot embeddings from pretrained EpiAgent before RDI fine-tuning.',
    'X_epiagent_rdi': 'RDI-integrated reference embeddings from the fine-tuned EpiAgent_BC.',
    'X_epiagent_rdi_pca': 'Independent PCA baseline computed directly from the reference cCRE matrix.',
}

ANALYSIS_EVIDENCE_SCHEMA_VERSION = 1
ANALYSIS_EVIDENCE_ARTIFACT_TYPE = "agent.analysis-evidence"
ANALYSIS_EVIDENCE_FILENAME = "analysis_evidence.json"


class AnalysisEvidenceResult(TypedDict):
    """Lightweight result for a persisted verified evidence artifact."""

    status: Literal["success"]
    evidence_path: str
    evidence_sha256: str
    schema_version: int
    artifact_type: str
    run_id: str
    request_id: str
    plan_id: str
    n_steps: int
    tool_names: list[str]
    all_steps_verified: bool


class AnalysisEvidenceError(ValueError):
    """Fail-closed evidence construction error with a stable public code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class _ArtifactProjection:
    result_field: str
    kind: str
    verification_basis: tuple[str, ...]
    digest_field: str | None = None


@dataclass(frozen=True)
class _ToolProjection:
    contract_fields: frozenset[str]
    fact_fields: tuple[str, ...]
    recovery_identity: str
    artifacts: tuple[_ArtifactProjection, ...] = ()


_INSPECTION_FIELDS = frozenset(
    {
        "input_path",
        "n_cells",
        "n_features",
        "x_storage_type",
        "x_is_sparse",
        "x_dtype",
        "nnz",
        "density",
        "obs_columns",
        "var_columns",
        "obs_names_sample",
        "var_names_sample",
    }
)
_EMBEDDING_FIELDS = frozenset(
    {
        "analysis_path",
        "analysis_sha256",
        "status",
        "input_path",
        "embedding_path",
        "cell_ids_path",
        "n_cells",
        "embedding_dim",
        "embedding_dtype",
        "finite",
        "cell_order_preserved",
        "backend",
        "species",
        "checkpoint_path",
        "device",
    }
)
_CLUSTERING_EVALUATION_FIELDS = frozenset(
    {
        "status",
        "analysis_path",
        "reference_h5ad_path",
        "report_path",
        "label_key",
        "cluster_key",
        "n_cells",
        "n_reference_classes",
        "n_predicted_clusters",
        "nmi",
        "ari",
        "ami",
        "homogeneity",
        "finite",
        "cell_order_preserved",
        "metric_backend",
        "average_method",
        "report_schema_version",
        "software_versions",
    }
)
_LABEL_TRANSFER_FIELDS = frozenset(
    {
        "status",
        "annotation_path",
        "annotation_sha256",
        "reference_embedding_path",
        "reference_cell_ids_path",
        "reference_h5ad_path",
        "query_embedding_path",
        "query_cell_ids_path",
        "query_h5ad_path",
        "checkpoint_path",
        "reference_label_key",
        "n_reference_cells",
        "n_query_cells",
        "n_reference_classes",
        "assigned_count",
        "unassigned_count",
        "assignment_rate",
        "embedding_dim",
        "embedding_dtype",
        "n_neighbors",
        "metric",
        "voting_method",
        "min_confidence",
        "backend",
        "species",
        "species_compatible",
        "checkpoint_compatible",
        "cell_order_preserved",
        "finite",
        "reference_embedding_sha256",
        "query_embedding_sha256",
        "reference_cell_ids_sha256",
        "query_cell_ids_sha256",
        "reference_labels_sha256",
        "model_config_sha256",
        "artifact_schema_version",
        "software_versions",
    }
)
_FEATURE_SPACE_FIELDS = frozenset(
    {
        "status",
        "feature_space_path",
        "feature_space_sha256",
        "feature_space_identity_sha256",
        "input_path",
        "source_h5ad_sha256",
        "matrix_source",
        "layer_key",
        "matrix_semantics",
        "semantics_assertion_source",
        "pseudobulk_eligible",
        "species",
        "genome_assembly",
        "coordinate_source",
        "coordinate_system",
        "n_cells",
        "n_features",
        "nnz",
        "source_dtype",
        "source_sparse_format",
        "cell_ids_sha256",
        "feature_ids_sha256",
        "matrix_sha256",
        "coordinates_sha256",
        "artifact_schema_version",
        "software_versions",
    }
)
_PSEUDOBULK_FIELDS = frozenset(
    {
        "status",
        "pseudobulk_path",
        "pseudobulk_sha256",
        "feature_space_path",
        "feature_space_sha256",
        "feature_space_identity_sha256",
        "source_h5ad_path",
        "source_h5ad_sha256",
        "matrix_semantics",
        "output_value_semantics",
        "aggregation_method",
        "output_dtype",
        "group_source",
        "group_key",
        "replicate_key",
        "condition_key",
        "covariate_keys",
        "n_cells",
        "n_features",
        "n_pseudobulks",
        "n_groups",
        "n_replicates",
        "n_conditions",
        "minimum_cells_per_pseudobulk",
        "maximum_cells_per_pseudobulk",
        "matrix_nnz",
        "total_sum",
        "all_cells_accounted_for",
        "feature_order_preserved",
        "artifact_schema_version",
        "software_versions",
    }
)
DA_VERIFICATION_BASIS = (
    "authoritative_whole_file_sha256",
    "differential_accessibility_native_completion",
    "pseudobulk_input_and_design_validation",
    "normalization_and_statistical_value_validation",
    "result_digests_and_provenance_validation",
)
_DIFFERENTIAL_ACCESSIBILITY_FIELDS = frozenset(
    {
        "status",
        "da_path",
        "da_sha256",
        "artifact_type",
        "artifact_schema_version",
        "pseudobulk_path",
        "pseudobulk_sha256",
        "preparation_sha256",
        "analysis_sha256",
        "group_value",
        "condition_key",
        "numerator_condition",
        "denominator_condition",
        "design_type",
        "n_samples",
        "n_numerator_replicates",
        "n_denominator_replicates",
        "design_rank",
        "residual_degrees_of_freedom",
        "warning_codes",
        "n_warnings",
        "n_input_features",
        "n_tested_features",
        "n_filtered_features",
        "filtering_method",
        "normalization_method",
        "backend_pipeline",
        "production_r_script_sha256",
        "r_version",
        "bioconductor_version",
        "edger_version",
        "package_versions",
    }
)







from agent.tools.analysis import ccre_evolution, cell_representation as representation, dna_variants, go_enrichment, gwas_enrichment, motif_enrichment, integration_evaluation, prediction_evaluation, tf_target_enrichment, variant_prioritization

from agent.tools.analysis import cell_partition, observation_statistics

_TOOL_PROJECTIONS: Mapping[str, _ToolProjection] = {
    cell_partition.TOOL: _ToolProjection(frozenset(cell_partition.RESULT_FIELDS),
        cell_partition.FACT_FIELDS, cell_partition.POLICY, (
        _ArtifactProjection('manifest_path', 'cell_partition_manifest', ('native_completion', 'artifact_integrity'),
                            digest_field='manifest_sha256'),)),
    observation_statistics.TOOL: _ToolProjection(frozenset(observation_statistics.RESULT_FIELDS),
        observation_statistics.FACT_FIELDS, observation_statistics.POLICY, (
        _ArtifactProjection('manifest_path', 'observation_statistics_manifest', ('native_completion', 'artifact_integrity'),
                            digest_field='manifest_sha256'),)),
    cell_concatenation.TOOL: _ToolProjection(frozenset(cell_concatenation.RESULT_FIELDS),
        cell_concatenation.FACT_FIELDS, cell_concatenation.POLICY, (
        _ArtifactProjection('manifest_path', 'cell_concatenation_manifest', ('native_completion', 'artifact_integrity'),
                            digest_field='manifest_sha256'),
        _ArtifactProjection('matrix_path', 'native_matrix_h5ad', ('native_concatenation', 'ordered_input_identity'),
                            digest_field='matrix_sha256'))),
    cell_subsetting.TOOL: _ToolProjection(frozenset(cell_subsetting.RESULT_FIELDS),
        cell_subsetting.FACT_FIELDS, cell_subsetting.POLICY, (
        _ArtifactProjection('manifest_path', 'cell_subset_manifest', ('native_completion', 'artifact_integrity'),
                            digest_field='manifest_sha256'),
        _ArtifactProjection('matrix_path', 'native_matrix_h5ad', ('native_row_selection', 'ordered_input_identity'),
                            digest_field='matrix_sha256'))),
    **{owner.TOOL: _ToolProjection(frozenset(owner.RESULT_FIELDS), owner.FACT_FIELDS, owner.CONTRACT, (
        _ArtifactProjection('manifest_path', owner.KIND + '_manifest',
                            ('native_completion', 'artifact_integrity'), digest_field='manifest_sha256'),
        _ArtifactProjection('table_path', owner.KIND + '_table', ('artifact_integrity',), digest_field='table_sha256'),
    )) for owner in (*variant_prioritization.OWNERS.values(), tf_target_enrichment)},
    dna_variants.TOOL: _ToolProjection(frozenset(dna_variants.RESULT_FIELDS), dna_variants.FACT_FIELDS,
        dna_variants.CONTRACT, (
            _ArtifactProjection('manifest_path', 'dna_variant_effects_manifest',
                ('native_completion', 'artifact_integrity'), digest_field='manifest_sha256'),
            _ArtifactProjection('table_path', 'dna_variant_effects_table', ('artifact_integrity',), digest_field='table_sha256'),
        )),
    gwas_enrichment.TOOL: _ToolProjection(frozenset(gwas_enrichment.RESULT_FIELDS), gwas_enrichment.FACT_FIELDS,
        gwas_enrichment.CONTRACT, (
            _ArtifactProjection('manifest_path', 'gwas_enrichment_manifest',
                ('native_completion', 'artifact_integrity'), digest_field='manifest_sha256'),
            _ArtifactProjection('table_path', 'gwas_enrichment_tests', ('artifact_integrity',), digest_field='table_sha256'),
        )),
    motif_enrichment.TOOL: _ToolProjection(frozenset(motif_enrichment.RESULT_FIELDS), motif_enrichment.FACT_FIELDS,
        motif_enrichment.CONTRACT, (
            _ArtifactProjection('manifest_path', 'motif_enrichment_manifest',
                ('native_completion', 'artifact_integrity'), digest_field='manifest_sha256'),
            _ArtifactProjection('table_path', 'motif_enrichment_terms', ('artifact_integrity',), digest_field='table_sha256'),
            _ArtifactProjection('archive_path', 'motif_native_reports', ('artifact_integrity',), digest_field='archive_sha256'),
        )),
    go_enrichment.TOOL: _ToolProjection(frozenset(go_enrichment.RESULT_FIELDS), go_enrichment.FACT_FIELDS,
        go_enrichment.CONTRACT, (
            _ArtifactProjection('manifest_path', 'go_enrichment_manifest',
                ('native_completion', 'artifact_integrity'), digest_field='manifest_sha256'),
            _ArtifactProjection('table_path', 'go_enrichment_terms', ('artifact_integrity',), digest_field='table_sha256'),
        )),
    **{tool: _ToolProjection(frozenset(owner.RESULT_FIELDS), ('species', 'n_tokens'), owner.CONTRACT, (
        _ArtifactProjection('manifest_path', owner.CONTRACT + '_manifest',
                            ('native_completion', 'artifact_integrity'), digest_field='manifest_sha256'),
        _ArtifactProjection('metrics_path', owner.CONTRACT + '_metrics',
                            ('artifact_integrity',), digest_field='metrics_sha256')))
       for tool, owner in ccre_evolution.OWNERS.items()},
    **{tool: _ToolProjection(frozenset(owner.RESULT_FIELDS), representation.FACT_FIELDS, owner.CONTRACT, (
        _ArtifactProjection('manifest_path', owner.KIND+'_manifest', ('native_completion','artifact_integrity'), digest_field='manifest_sha256'),
        *(_ArtifactProjection(prefix+'_path', owner.KIND if len(owner.OUTPUTS) == 1 else owner.KIND+'_'+prefix,
            ('exact_source_identity',), digest_field=prefix+'_sha256') for prefix in owner.OUTPUTS)))
       for tool,owner in representation.OWNERS.items()},
    integration_evaluation.TOOL: _ToolProjection(frozenset(integration_evaluation.RESULT_FIELDS), ('n_cells',),
        integration_evaluation.CONTRACT, (
            _ArtifactProjection('metrics_path', 'integration_metrics', ('artifact_integrity',), digest_field='metrics_sha256'),
            _ArtifactProjection('analysis_path', 'integration_comparison', ('artifact_integrity',), digest_field='analysis_sha256'))),
    prediction_evaluation.TOOL: _ToolProjection(frozenset(prediction_evaluation.RESULT_FIELDS),prediction_evaluation.FACT_FIELDS,
        prediction_evaluation.CONTRACT,(_ArtifactProjection('metrics_path','prediction_metrics',('artifact_integrity',),digest_field='metrics_sha256'),)),
    _CHROMAP_NATIVE.TOOL: _ToolProjection(frozenset(_CHROMAP_NATIVE.RESULT_FIELDS), _CHROMAP_NATIVE.FACT_FIELDS, _CHROMAP_NATIVE.POLICY, (
        _ArtifactProjection('manifest_path', 'native_chromap_manifest', ('native_completion', 'artifact_integrity'), digest_field='manifest_sha256'),
        _ArtifactProjection('fragments_path', 'native_fragments_file', ('native_output_semantics',), digest_field='fragments_sha256'),
        _ArtifactProjection('index_path', 'native_chromap_index', ('native_reference_index',), digest_field='index_sha256'))),
    _CICERO_CDS.TOOL: _ToolProjection(frozenset(_CICERO_CDS.RESULT_FIELDS), _CICERO_CDS.FACT_FIELDS, _CICERO_CDS.POLICY, (
        _ArtifactProjection('manifest_path', 'native_scientific_publication', ('native_completion',), digest_field='manifest_sha256'),
        _ArtifactProjection('cds_path', 'cicero_cds_exchange', ('native_object_axes',), digest_field='cds_sha256'),
        _ArtifactProjection('table_path', 'native_genomic_table', ('native_result',), digest_field='table_sha256'))),
    **{p.TOOL: _ToolProjection(frozenset(p.RESULT_FIELDS), p.FACT_FIELDS, p.POLICY, (
        _ArtifactProjection('manifest_path', p.KIND + '_manifest', ('native_completion', 'artifact_integrity'), digest_field='manifest_sha256'),
        _ArtifactProjection('table_path', 'native_genomic_table', ('native_result_semantics', 'exact_source_identity'), digest_field='table_sha256')))
        for p in (*_NATIVE_TABLE_PACKAGES, _MONALISA, _ARCHR)},
    **{p.TOOL: _ToolProjection(frozenset(p.RESULT_FIELDS), p.FACT_FIELDS, p.POLICY, (
        _ArtifactProjection('manifest_path', p.KIND + '_manifest', ('native_completion', 'exact_ordered_axes', 'artifact_integrity'), digest_field='manifest_sha256'),
        _ArtifactProjection('matrix_path', 'native_matrix_h5ad', ('native_result_slots', 'ordered_input_identity'), digest_field='matrix_sha256'),
        *((_ArtifactProjection('fragments_path', 'native_fragments_file', ('native_output_semantics', 'ordered_input_identity'),
                               digest_field='fragments_sha256'),) if p.package == 'snapatac2' else ())))
        for p in _NATIVE_MATRIX_PACKAGES},
    'run_chromvar': _ToolProjection(frozenset(_CHROMVAR_NATIVE_FIELDS), _CHROMVAR_NATIVE_FACTS, 'chromvar-native-statistics-v1', (
        _ArtifactProjection('manifest_path','native_chromvar_manifest',('native_completion','exact_ordered_axes','artifact_integrity'),digest_field='manifest_sha256'),
        _ArtifactProjection('table_path','native_chromvar_table',('native_statistics','ordered_input_identity'),digest_field='table_sha256'))),
    'run_motifmatchr': _ToolProjection(frozenset(_MATCH_FIELDS), _MATCH_FACTS, 'motifmatchr-native-v1', (
        _ArtifactProjection('manifest_path','native_motif_matches_manifest',('native_completion','exact_ordered_peaks_and_motifs','resource_and_artifact_integrity'),digest_field='manifest_sha256'),
        _ArtifactProjection('matches_path','native_motif_matches_sparse',('native_boolean_matches','all_source_peaks'),digest_field='matches_sha256'))),
    _MACS3.TOOL: _ToolProjection(frozenset(_MACS3.RESULT_FIELDS), _MACS3.FACT_FIELDS, _MACS3.POLICY, (
        _ArtifactProjection('manifest_path','scatac_peaks_manifest',('native_completion','exact_population','resource_and_artifact_integrity'),digest_field='manifest_sha256'),)),
    'compute_motif_accessibility': _ToolProjection(frozenset(_MOTIF_FIELDS), _MOTIF_FACTS, 'chromvar-native-v1', (
        _ArtifactProjection('manifest_path','motif_accessibility_manifest',('native_completion','exact_ordered_axes','resource_and_artifact_integrity'),digest_field='manifest_sha256'),
        _ArtifactProjection('scores_path','cell_motif_deviations_h5ad',('distinct_deviations_and_z_scores','original_cell_order'),digest_field='scores_sha256'))),
    'prepare_scatac_regulatory_sequences': _ToolProjection(
        frozenset(_REGION_SEQUENCE_FIELDS), tuple(k for k in _REGION_SEQUENCE_FIELDS if not k.endswith('_path')),
        'scatac-regulatory-sequences-v1', (
            _ArtifactProjection('manifest_path', 'scatac_region_selection_manifest', ('exact_feature_lineage', 'reference_extraction', 'full_artifact_sha256'), digest_field='manifest_sha256'),
            _ArtifactProjection('sequences_path', 'dna_sequences_fasta', ('exact_ordered_reference_sequences', 'full_artifact_sha256'), digest_field='sequences_sha256'),
            _ArtifactProjection('selection_path', 'scatac_observed_region_evidence', ('descriptive_or_accepted_DA', 'full_artifact_sha256'), digest_field='selection_sha256'))),
    'inspect_scATAC_fragments': _ToolProjection(
        frozenset(_FRAGMENT_INSPECTION_FIELDS), _FRAGMENT_INSPECTION_FIELDS,
        'inspect-fragment-structure-v1'),

    "build_scATAC_cell_by_features": _ToolProjection(
        _MATRIX_FIELDS, _MATRIX_FACT_FIELDS, "build-scatac-cell-by-features-v1",
        (_ArtifactProjection("manifest_path", "fragment_feature_matrix_manifest_json",
            ("independent_fragment_overlap_reconstruction", "exact_execution_receipt"), digest_field="manifest_sha256"),
         _ArtifactProjection("matrix_path", "fragment_feature_matrix_h5ad",
            ("exact_sparse_logical_identity", "full_artifact_sha256"), digest_field="matrix_sha256"))),
    "adopt_scATAC_cell_by_features": _ToolProjection(
        _ADOPTED_MATRIX_FIELDS, _ADOPTED_MATRIX_FACT_FIELDS, "adopt-scatac-cell-by-features-v1",
        (_ArtifactProjection("manifest_path", "neutral_matrix_manifest_json",
            ("independent_source_output_conservation", "exact_execution_receipt"), digest_field="manifest_sha256"),
         _ArtifactProjection("matrix_path", "neutral_matrix_h5ad",
            ("exact_sparse_logical_identity", "full_artifact_sha256"), digest_field="matrix_sha256"))),
    "generate_regulatory_sequences": _ToolProjection(
        frozenset(_GENERATION_FIELDS), tuple(k for k in _GENERATION_FIELDS if not k.endswith('_path')),
        "regulatory-sequence-generation-native-v1", (
            _ArtifactProjection("manifest_path", "regulatory_sequence_generation_manifest", ("native_pretrained_completion", "full_artifact_sha256"), digest_field="manifest_sha256"),
            _ArtifactProjection("sequences_path", "dna_sequences_fasta", ("exact_count_length_alphabet", "full_artifact_sha256"), digest_field="sequences_sha256"),
            _ArtifactProjection("characteristics_path", "synthetic_candidate_characteristics", ("sequence_composition_duplicates_diversity", "full_artifact_sha256"), digest_field="characteristics_sha256"))),
    "optimize_regulatory_sequences": _ToolProjection(
        frozenset(_DESIGN_FIELDS), tuple(k for k in _DESIGN_FIELDS if not k.endswith('_path')),
        "regulatory-sequence-optimization-native-v1", (
            _ArtifactProjection("manifest_path", "regulatory_sequence_design_manifest", ("native_completion", "returned_sequence_constraints", "full_artifact_sha256"), digest_field="manifest_sha256"),
            _ArtifactProjection("sequences_path", "dna_sequences_fasta", ("exact_ordered_candidates", "full_artifact_sha256"), digest_field="sequences_sha256"),
            _ArtifactProjection("scores_path", "accessibility_design_scores", ("same_model_original_candidate", "full_artifact_sha256"), digest_field="scores_sha256"),
            _ArtifactProjection("mutations_path", "actual_sequence_substitutions", ("actual_final_edit_distance", "protected_positions", "full_artifact_sha256"), digest_field="mutations_sha256"))),
    sequence_attribution.TOOL: _ToolProjection(
        frozenset(sequence_attribution.FIELDS), sequence_attribution.FACTS, "regulatory-sequence-native-v1",
        (_ArtifactProjection("manifest_path", "sequence_attribution_manifest", ("native_signed_integrated_gradients",
            "exact_oriented_dna_and_fixed_group", "full_artifact_sha256"), digest_field="manifest_sha256"),
         _ArtifactProjection("scores_path", "nucleotide_attribution_tsv", ("tokenizer_coverage_and_crop",
            "full_artifact_sha256"), digest_field="scores_sha256"))),
    regulatory_motifs.TOOL: _ToolProjection(
        frozenset(regulatory_motifs.FIELDS), regulatory_motifs.FACTS, "regulatory-sequence-native-v1",
        (_ArtifactProjection("manifest_path", "motif_annotation_manifest", ("native_motif_query_and_reference_identity",
            "full_artifact_sha256"), digest_field="manifest_sha256"),
         _ArtifactProjection("matches_path", "native_tomtom_annotation_tsv", ("similarity_significance_and_alignment",
            "full_artifact_sha256"), digest_field="matches_sha256"))),
    "train_regulatory_sequence_model": _ToolProjection(
        frozenset(("status", "contract_version", "manifest_path", "manifest_sha256", "model_path", "model_sha256",
                   "groups", "measurement", "n_sequences", "phases", "runtime_seconds")),
        ("groups", "measurement", "n_sequences", "phases", "runtime_seconds"),
        "regulatory-sequence-native-v1", (
            _ArtifactProjection("manifest_path", "sequence_model_training_manifest", ("native_training_completion", "full_artifact_sha256"), digest_field="manifest_sha256"),
            _ArtifactProjection("model_path", "epizoo_sequence_model_bundle", ("native_weights_and_ordered_group_embeddings", "full_artifact_sha256"), digest_field="model_sha256"))),
    "predict_regulatory_sequences": _ToolProjection(
        frozenset(_SEQUENCE_SHARED_FIELDS), tuple(k for k in _SEQUENCE_FIELDS if not k.endswith('_path')),
        "regulatory-sequence-native-v1", (
            _ArtifactProjection("manifest_path", "regulatory_sequence_manifest_json", ("native_completion", "full_artifact_sha256"), digest_field="manifest_sha256"),
            _ArtifactProjection("sequences_path", "dna_sequences_fasta", ("exact_ordered_sequences", "full_artifact_sha256"), digest_field="sequences_sha256"),
            _ArtifactProjection("scores_path", "dnase_prediction_scores_tsv", ("exact_conditions_heads_folds", "full_artifact_sha256"), digest_field="scores_sha256"))),
    "evaluate_regulatory_predictions": _ToolProjection(
        frozenset(_SEQUENCE_EVAL_FIELDS), tuple(k for k in _SEQUENCE_EVAL_FIELDS if not k.endswith('_path')),
        "regulatory-sequence-native-v1", (
            _ArtifactProjection("manifest_path", "sequence_evaluation_manifest_json", ("matched_observation_identity", "full_artifact_sha256"), digest_field="manifest_sha256"),
            _ArtifactProjection("metrics_path", "sequence_evaluation_metrics_json", ("compatible_measurement_metrics", "full_artifact_sha256"), digest_field="metrics_sha256"))),
    "annotate_scATAC_cell_types": _ToolProjection(
        _ANNOTATION_FIELDS, _ANNOTATION_FACT_FIELDS, "hierarchical-annotation-v1",
        (_ArtifactProjection("manifest_path", "scatac_cell_type_annotation_manifest_json",
            ("native_child_completion", "accepted_source_authority_lineage", "exact_hierarchical_publication"), digest_field="manifest_sha256"),
         _ArtifactProjection("annotated_h5ad_path", "scatac_annotated_h5ad",
            ("exact_canonical_matrix_preservation", "exact_hierarchical_annotation_propagation", "full_artifact_sha256"), digest_field="annotated_h5ad_sha256")),
    ),
    "adopt_scATAC_cell_by_ccre": _ToolProjection(
        _ADOPTED_MATRIX_FIELDS, _ADOPTED_MATRIX_FACT_FIELDS, "adopt-scatac-cell-by-ccre-v1",
        (_ArtifactProjection("manifest_path", "scatac_external_cell_by_ccre_manifest_json",
            ("independent_source_output_conservation", "strict_manifest_loading", "authoritative_manifest_sha256", "exact_execution_receipt"), digest_field="manifest_sha256"),
         _ArtifactProjection("matrix_path", "scatac_cell_by_ccre_h5ad",
            ("independent_source_output_conservation", "full_artifact_sha256", "exact_sparse_logical_identity"), digest_field="matrix_sha256")),
    ),
    "build_scATAC_cell_by_ccre": _ToolProjection(
        _MATRIX_FIELDS, _MATRIX_FACT_FIELDS, "build-scatac-cell-by-ccre-v1",
        (_ArtifactProjection("manifest_path", "scatac_cell_by_ccre_manifest_json",
            # Scientific bases describe the independent proof, whether freshly
            # reconstructed or reused through validated accepted authority.
            ("independent_matrix_reconstruction", "strict_manifest_loading",
             "authoritative_manifest_sha256", "exact_execution_receipt"), digest_field="manifest_sha256"),
         _ArtifactProjection("matrix_path", "scatac_cell_by_ccre_h5ad",
            ("independent_matrix_reconstruction", "full_artifact_sha256", "exact_sparse_logical_identity"),
            digest_field="matrix_sha256")),
    ),
    "select_scATAC_cells": _ToolProjection(
        _CELL_SELECTION_FIELDS, _CELL_SELECTION_FACT_FIELDS, "select-scatac-cells-v1",
        (_ArtifactProjection("manifest_path", "scatac_cell_selection_manifest_json",
            ("independent_cell_selection_reconstruction", "strict_manifest_loading",
             "authoritative_manifest_sha256", "exact_execution_receipt"),
            digest_field="manifest_sha256"),),
    ),
    "compute_scATAC_qc": _ToolProjection(
        _BARCODE_QC_FIELDS, _BARCODE_QC_FACT_FIELDS, "compute-scatac-qc-v1",
        (_ArtifactProjection("manifest_path", "scatac_barcode_qc_manifest_json",
            ("independent_barcode_qc_reconstruction", "strict_manifest_loading",
             "authoritative_manifest_sha256", "exact_execution_receipt"),
            digest_field="manifest_sha256"),),
    ),
    "prepare_scATAC_bam_fragments": _ToolProjection(
        _BAM_FRAGMENTS_FIELDS, _BAM_FRAGMENTS_FACT_FIELDS, "prepare-scatac-fragments-bam-v1",
        (_ArtifactProjection("manifest_path", "scatac_fragments_manifest_json",
            ("independent_bam_transformation_verification", "strict_manifest_loading",
             "exact_bam_transformation", "authoritative_manifest_sha256", "exact_execution_receipt"),
            digest_field="manifest_sha256"),),
    ),
    "import_scATAC_fragments": _ToolProjection(
        _EXTERNAL_FRAGMENTS_FIELDS, _EXTERNAL_FRAGMENTS_FACT_FIELDS, "import-scatac-fragments-external-v1",
        (_ArtifactProjection("manifest_path", "scatac_fragments_manifest_json",
            ("independent_external_adoption_verification", "strict_manifest_loading",
             "exact_source_conservation", "authoritative_manifest_sha256", "exact_execution_receipt"),
            digest_field="manifest_sha256"),),
    ),
    "prepare_scATAC_fragments": _ToolProjection(
        _FRAGMENTS_FIELDS, _FRAGMENTS_FACT_FIELDS, "prepare-scatac-fragments-fastq-v2",
        (_ArtifactProjection("manifest_path", "scatac_fragments_manifest_json",
            ("independent_fragments_verification", "strict_manifest_loading",
             "authoritative_manifest_sha256", "exact_public_lineage_and_execution_receipt"),
            digest_field="manifest_sha256"),),
    ),
    "inspect_scATAC": _ToolProjection(
        _INSPECTION_FIELDS,
        tuple(sorted(_INSPECTION_FIELDS)),
        "inspect-scatac-v2",
    ),
    "evaluate_cell_clustering": _ToolProjection(
        _CLUSTERING_EVALUATION_FIELDS,
        (
            "label_key",
            "cluster_key",
            "n_cells",
            "n_reference_classes",
            "n_predicted_clusters",
            "nmi",
            "ari",
            "ami",
            "homogeneity",
            "finite",
            "cell_order_preserved",
            "metric_backend",
            "average_method",
            "report_schema_version",
            "software_versions",
        ),
        "evaluate-cell-clustering-v1",
        (
            _ArtifactProjection(
                "report_path",
                "clustering_evaluation_json",
                (
                    "fresh_existing_verifier",
                    "strict_json_schema",
                    "independent_metric_recomputation",
                    "source_and_label_digests",
                ),
            ),
        ),
    ),
    "transfer_cell_labels": _ToolProjection(
        _LABEL_TRANSFER_FIELDS,
        (
            "checkpoint_path",
            "reference_label_key",
            "n_reference_cells",
            "n_query_cells",
            "n_reference_classes",
            "assigned_count",
            "unassigned_count",
            "assignment_rate",
            "embedding_dim",
            "embedding_dtype",
            "n_neighbors",
            "metric",
            "voting_method",
            "min_confidence",
            "backend",
            "species",
            "species_compatible",
            "checkpoint_compatible",
            "cell_order_preserved",
            "finite",
            "reference_embedding_sha256",
            "query_embedding_sha256",
            "reference_cell_ids_sha256",
            "query_cell_ids_sha256",
            "reference_labels_sha256",
            "model_config_sha256",
            "artifact_schema_version",
            "software_versions",
        ),
        "transfer-cell-labels-v1",
        (
            _ArtifactProjection(
                "annotation_path",
                "cell_label_transfer_h5ad",
                (
                    "authoritative_whole_file_sha256",
                    "fresh_existing_verifier",
                    "compact_h5ad_structure",
                    "cell_order_and_source_digest_validation",
                ),
                digest_field="annotation_sha256",
            ),
        ),
    ),
    "validate_scATAC_feature_space": _ToolProjection(
        _FEATURE_SPACE_FIELDS,
        (
            "input_path",
            "source_h5ad_sha256",
            "feature_space_identity_sha256",
            "matrix_source",
            "layer_key",
            "matrix_semantics",
            "semantics_assertion_source",
            "pseudobulk_eligible",
            "species",
            "genome_assembly",
            "coordinate_source",
            "coordinate_system",
            "n_cells",
            "n_features",
            "nnz",
            "source_dtype",
            "source_sparse_format",
            "cell_ids_sha256",
            "feature_ids_sha256",
            "matrix_sha256",
            "coordinates_sha256",
            "artifact_schema_version",
            "software_versions",
        ),
        "validate-scatac-feature-space-v1",
        (
            _ArtifactProjection(
                "feature_space_path",
                "regulatory_feature_space_json",
                (
                    "authoritative_whole_file_sha256",
                    "fresh_existing_verifier",
                    "source_matrix_and_identity_recomputation",
                ),
                digest_field="feature_space_sha256",
            ),
        ),
    ),
    "build_replicate_pseudobulk": _ToolProjection(
        _PSEUDOBULK_FIELDS,
        (
            "pseudobulk_sha256",
            "feature_space_sha256",
            "feature_space_identity_sha256",
            "source_h5ad_sha256",
            "matrix_semantics",
            "output_value_semantics",
            "aggregation_method",
            "output_dtype",
            "group_source",
            "group_key",
            "replicate_key",
            "condition_key",
            "covariate_keys",
            "n_cells",
            "n_features",
            "n_pseudobulks",
            "n_groups",
            "n_replicates",
            "n_conditions",
            "minimum_cells_per_pseudobulk",
            "maximum_cells_per_pseudobulk",
            "matrix_nnz",
            "total_sum",
            "all_cells_accounted_for",
            "feature_order_preserved",
            "artifact_schema_version",
            "software_versions",
        ),
        "build-replicate-pseudobulk-v1",
        (
            _ArtifactProjection(
                "pseudobulk_path",
                "replicate_pseudobulk_h5ad",
                (
                    "authoritative_whole_file_sha256",
                    "fresh_existing_verifier",
                    "exact_independent_sparse_sum_recomputation",
                    "source_feature_metadata_and_order_validation",
                ),
                digest_field="pseudobulk_sha256",
            ),
        ),
    ),
    "run_replicate_differential_accessibility": _ToolProjection(
        _DIFFERENTIAL_ACCESSIBILITY_FIELDS,
        (
            "da_sha256",
            "pseudobulk_sha256",
            "preparation_sha256",
            "analysis_sha256",
            "group_value",
            "condition_key",
            "numerator_condition",
            "denominator_condition",
            "design_type",
            "n_samples",
            "n_numerator_replicates",
            "n_denominator_replicates",
            "design_rank",
            "residual_degrees_of_freedom",
            "warning_codes",
            "n_warnings",
            "n_input_features",
            "n_tested_features",
            "n_filtered_features",
            "filtering_method",
            "normalization_method",
            "backend_pipeline",
            "production_r_script_sha256",
            "r_version",
            "bioconductor_version",
            "edger_version",
            "package_versions",
            "artifact_schema_version",
        ),
        "run-replicate-differential-accessibility-edger-ql-v1",
        (
            _ArtifactProjection(
                "da_path",
                "replicate_differential_accessibility_h5ad",
                DA_VERIFICATION_BASIS,
                digest_field="da_sha256",
            ),
        ),
    ),
}


def tool_projection(tool_name, result):
    projection = _TOOL_PROJECTIONS.get(tool_name)
    if tool_name == representation.RDI_TRAIN and 'analysis_path' not in result:
        manifest, model, _ = projection.artifacts
        return replace(projection, artifacts=(manifest, replace(model, kind=representation.OWNERS[tool_name].KIND)))
    if tool_name == 'inspect_scATAC' and projection is not None:
        return replace(projection, fact_fields=(*projection.fact_fields, *(field for field in
            ('structures', 'obs_metadata', 'var_metadata', 'obs_relationships') if field in result)))
    if tool_name == 'predict_regulatory_sequences':
        version = result.get('contract_version')
        if version in ('epizoo-sequence-prediction.v1', 'epizoo-genomic-track.v1'):
            fields = tuple(key for key in (*_SEQUENCE_SHARED_FIELDS, *_EPI_SEQUENCE_FACTS)
                           if not key.endswith('_path'))
            artifacts = (*projection.artifacts[:2], _ArtifactProjection(
                'scores_path', 'epizoo_sequence_accessibility_tsv',
                ('exact_sequence_and_group_axes', 'full_artifact_sha256'), digest_field='scores_sha256'))
            if version == 'epizoo-genomic-track.v1':
                fields += _EPI_TRACK_FACTS
                artifacts += (_ArtifactProjection('track_path', 'epizoo_genomic_track_tsv',
                    ('native_aggregated_genomic_positions', 'full_artifact_sha256'), digest_field='track_sha256'),)
            return replace(projection, fact_fields=fields, artifacts=artifacts)
    if tool_name == 'evaluate_regulatory_predictions' and result.get('evaluation_level') == 'genomic_position':
        return replace(projection, fact_fields=(*projection.fact_fields, 'evaluation_level'))
    return projection


def _plain_json(value: object, path: str = "value") -> JsonValue:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not (float("-inf") < value < float("inf")):
            raise AnalysisEvidenceError(
                "EVIDENCE_VALUE_INVALID",
                "Analysis evidence cannot contain non-finite values.",
            )
        return value
    if isinstance(value, np.generic):
        return _plain_json(value.item(), path)
    if isinstance(value, np.ndarray):
        return tuple(
            _plain_json(nested, f"{path}[{index}]")
            for index, nested in enumerate(value.tolist())
        )
    if isinstance(value, Mapping):
        copied: dict[str, JsonValue] = {}
        for key, nested in value.items():
            if not isinstance(key, str):
                raise AnalysisEvidenceError(
                    "EVIDENCE_VALUE_INVALID",
                    "Analysis evidence mappings require string keys.",
                )
            copied[key] = _plain_json(nested, f"{path}.{key}")
        return copied
    if isinstance(value, (list, tuple)):
        return tuple(
            _plain_json(nested, f"{path}[{index}]")
            for index, nested in enumerate(value)
        )
    raise AnalysisEvidenceError(
        "EVIDENCE_VALUE_INVALID",
        "Analysis evidence contains an unsupported value type.",
    )


def _canonical_json_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise AnalysisEvidenceError(
            "EVIDENCE_NOT_JSON_SAFE",
            "Analysis evidence is not strict JSON-safe data.",
        ) from exc


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_json(value: object) -> str:
    return _sha256_bytes(_canonical_json_bytes(value))


def _resolved_arguments_match(
    step: object,
    resolved_arguments: Mapping[str, object],
    verified_results: Mapping[str, Mapping[str, object]],
) -> bool:
    arguments = getattr(step, "arguments", None)
    if not isinstance(arguments, Mapping) or set(arguments) != set(resolved_arguments):
        return False
    for name, planned in arguments.items():
        from agent.schemas.prior_output import PriorOutputRef
        if isinstance(planned, PriorOutputRef):
            from agent.orchestration.prior_outputs import resolve
            expected = resolve(planned)
        elif isinstance(planned, StepOutputRef):
            producer = verified_results.get(planned.step_id)
            if producer is None or planned.output_key not in producer:
                return False
            expected = producer[planned.output_key]
        else:
            expected = planned
        if _plain_json(resolved_arguments[name]) != _plain_json(expected):
            return False
    return True


def _project_artifacts(
    step_id: str,
    tool: object,
    arguments: Mapping[str, object],
    result: Mapping[str, object],
    projection: _ToolProjection,
) -> list[dict[str, JsonValue]]:
    artifacts: list[dict[str, JsonValue]] = []
    for artifact in projection.artifacts:
        if tool.native_functions is not None and tool.native_functions.output_available is not None:
            if not tool.native_functions.output_available(arguments, artifact.result_field):
                continue
        if (tool.name == 'run_motifmatchr' and artifact.result_field == 'matches_path'
                and result.get('parameters', {}).get('kwargs', {}).get('out') == 'positions'):
            continue
        path = result.get(artifact.result_field)
        if not isinstance(path, str) or not path:
            raise AnalysisEvidenceError(
                "EVIDENCE_SOURCE_RESULT_INVALID",
                "A verified source result lacks required artifact metadata.",
            )
        authoritative_digest: dict[str, JsonValue] | None = None
        if artifact.digest_field is not None:
            digest = result.get(artifact.digest_field)
            if not isinstance(digest, str) or len(digest) != 64:
                raise AnalysisEvidenceError(
                    "EVIDENCE_SOURCE_RESULT_INVALID",
                    "A verified source result lacks its authoritative artifact digest.",
                )
            try:
                int(digest, 16)
            except ValueError as exc:
                raise AnalysisEvidenceError(
                    "EVIDENCE_SOURCE_RESULT_INVALID",
                    "A verified source result has an invalid artifact digest.",
                ) from exc
            authoritative_digest = {
                "algorithm": "sha256",
                "value": digest,
                "source_result_field": artifact.digest_field,
            }
        artifacts.append(
            {
                "producing_step_id": step_id,
                "tool_name": tool.name,
                "result_field": artifact.result_field,
                "artifact_kind": artifact.kind,
                "artifact_path": path,
                "integrity": {
                    "authoritative_digest": authoritative_digest,
                    "verification_basis": artifact.verification_basis,
                },
            }
        )
    return artifacts


def reference_models(manifest):
    record = manifest['reference']
    if not record.get('checkpoint_sha256'):
        return []
    source = ('retained reference' if record.get('reused_reference_sha256') else
              'uploaded checkpoint' if record.get('model_source') == 'external' else 'trained model publication')
    roles = [dict(representation='X_epiagent_rdi', model='EpiAgent_BC', source=source)]
    if baseline := record.get('zero_shot_source'):
        source = {'matching':'reused matching embedding', 'retained':'retained baseline'}.get(
            baseline, 'installed pretrained checkpoint')
        model = 'initial encoder' if baseline == 'matching' and not record.get('zero_shot_sha256') else 'EpiAgent'
        roles.append(dict(representation='X_epiagent_zero_shot', model=model, source=source))
    return roles


def _checkpoint_training_state(training):
    updates = training.get('optimizer_updates')
    if updates is None:
        return 'training_completed_updates_unrecorded'
    if updates == 0:
        return 'training_completed_without_optimizer_updates'
    return 'fine_tuned'


def _prepare_evidence(run_result, registry, *, completed=None):
    from agent.tools.data.authority_context import VerificationContext, authority_operation, current
    with authority_operation(current() or VerificationContext()):
        return _project_evidence(run_result, registry, completed=completed)


def _project_evidence(
    run_result: AgentRunResult,
    registry: ToolRegistry,
    *,
    completed=None,
) -> tuple[dict[str, object], tuple[str, ...]]:
    if not isinstance(run_result, AgentRunResult):
        raise TypeError("`run_result` must be an AgentRunResult.")
    if not isinstance(registry, ToolRegistry):
        raise TypeError("`registry` must be a ToolRegistry.")
    if run_result.status is not RunStatus.SUCCEEDED or run_result.planning_only:
        raise AnalysisEvidenceError(
            "EVIDENCE_SOURCE_RUN_NOT_SUCCEEDED",
            "Analysis evidence requires a successful executed Agent run.",
        )
    plan = run_result.plan
    if plan is None or not plan.steps:
        raise AnalysisEvidenceError(
            "EVIDENCE_SOURCE_PLAN_MISSING",
            "Analysis evidence requires a non-empty validated Agent plan.",
        )
    if (
        plan.request_id != run_result.request_id
        or run_result.run_id != f"{run_result.request_id}:run"
        or run_result.errors
    ):
        raise AnalysisEvidenceError(
            "EVIDENCE_SOURCE_RUN_IDENTITY_INVALID",
            "Analysis evidence requires a consistent successful source-run identity.",
        )
    if (
        run_result.verification is None
        or not run_result.verification.passed
        or run_result.verification.target_type != "run"
        or run_result.verification.target_id != plan.plan_id
    ):
        raise AnalysisEvidenceError(
            "EVIDENCE_SOURCE_RUN_NOT_VERIFIED",
            "Analysis evidence requires matching successful stored run verification.",
        )

    # The run verifier already checks the complete step set, tool, status,
    # verification targets, dependencies and legitimate deferred grouping.
    if completed is None:
        try:
            fresh_run_verification = verify_run(plan, run_result.steps)
        except Exception as exc:
            raise AnalysisEvidenceError(
                "EVIDENCE_SOURCE_RUN_REVALIDATION_FAILED",
                "Fresh source-run verification could not be completed.",
            ) from exc
        if not fresh_run_verification.passed:
            code = fresh_run_verification.error.code
            if code in {"MISSING_STEP_RESULT", "DUPLICATE_STEP_RESULT", "UNEXPECTED_STEP_RESULT"}:
                raise AnalysisEvidenceError("EVIDENCE_SOURCE_STEP_SET_INVALID", "Invalid source step set.")
            raise AnalysisEvidenceError("EVIDENCE_SOURCE_STEP_NOT_VERIFIED", "Fresh source-run verification failed.")

    from agent.orchestration.clustering_dependencies import deferred_source
    by_id = {result.step_id: result for result in run_result.steps}
    deferred = {step.step_id: source for step in run_result.steps if (source := deferred_source(step))}

    verified_results: dict[str, Mapping[str, object]] = {}
    evidence_steps: list[dict[str, object]] = []
    evidence_artifacts: list[dict[str, JsonValue]] = []
    registry_identities: list[dict[str, JsonValue]] = []
    ordered = plan.stable_topological_steps()
    from agent.orchestration.executor import PlanExecutor, _TraceRecorder
    if any(step.tool_name not in _TOOL_PROJECTIONS for step in ordered):
        raise AnalysisEvidenceError("EVIDENCE_TOOL_UNSUPPORTED", "Unsupported evidence tool.")
    executor = PlanExecutor(registry)
    published = {s.step_id for s in run_result.steps
                 if 'continuous_operations' not in (s.resolved_arguments or {}) and 'execution_unit' not in (s.result or {})}
    for unit in executor.execution_units(plan, already_published=published):
        step = unit[-1]
        step_result = by_id[step.step_id]
        if step.step_id in deferred:
            continue
        projection = _TOOL_PROJECTIONS[step.tool_name]
        try:
            spec = registry.get(step.tool_name)
        except Exception as exc:
            raise AnalysisEvidenceError(
                "EVIDENCE_TOOL_UNSUPPORTED",
                "Analysis evidence requires every source tool in the supplied registry.",
            ) from exc
        if (
            frozenset(spec.result_contract.required_fields)
            != projection.contract_fields
            or spec.recovery_policy_version != projection.recovery_identity
        ):
            raise AnalysisEvidenceError(
                "EVIDENCE_TOOL_SCHEMA_INCOMPATIBLE",
                "A source tool contract is incompatible with AnalysisEvidence schema v1.",
            )
        # Only this invocation can supply executor results. Public entry points
        # and recovery always re-establish scientific verification.
        receipt = completed.get(step.step_id) if completed is not None else None
        if receipt is not None and receipt[0] == step_result:
            fresh_step_verification = step_result.verification
            metadata = receipt[2]
        else:
            metadata = {}
            arguments_match = (_resolved_arguments_match(step, step_result.resolved_arguments, verified_results)
                if len(unit) == 1 else _plain_json(executor.resolve_unit(unit, verified_results, _TraceRecorder()))
                    == _plain_json(step_result.resolved_arguments))
            if not arguments_match:
                raise AnalysisEvidenceError(
                    "EVIDENCE_SOURCE_ARGUMENTS_INVALID",
                    "Source resolved arguments do not match verified plan bindings.",
                )
            try:
                registry.validate_arguments(step.tool_name, step_result.resolved_arguments)
            except Exception as exc:
                raise AnalysisEvidenceError(
                    "EVIDENCE_SOURCE_ARGUMENTS_INVALID",
                    "Source resolved arguments violate the supplied registry contract.",
                ) from exc
            dependencies = {
                dependency: verified_results[dependency]
                for dependency in unit[0].depends_on
                if dependency in verified_results
            }
            if len(dependencies) != len(unit[0].depends_on):
                raise AnalysisEvidenceError(
                    "EVIDENCE_SOURCE_DEPENDENCY_INVALID",
                    "A source step dependency was not freshly verified.",
                )
            try:
                fresh_step_verification = verify_step(
                    step,
                    step_result.resolved_arguments,
                    step_result.result,
                    registry,
                    dependency_results=dependencies,
                    verified_metadata=metadata,
                )
            except Exception as exc:
                raise AnalysisEvidenceError(
                    "EVIDENCE_SOURCE_STEP_REVALIDATION_FAILED",
                    "Fresh source-step verification could not be completed.",
                ) from exc
            if not fresh_step_verification.passed:
                raise AnalysisEvidenceError(
                    "EVIDENCE_SOURCE_STEP_REVALIDATION_FAILED",
                    "Fresh source-step verification failed.",
                )

        projection = tool_projection(step.tool_name, step_result.result)

        for member in executor.unit_members(unit, step_result):
            if member != by_id[member.step_id]:
                raise AnalysisEvidenceError('EVIDENCE_SOURCE_STEP_REVALIDATION_FAILED',
                    'Native operation evidence differs from the verified execution unit.')
            evidence_steps.append(dict(step_id=member.step_id, tool_name=member.tool_name,
                attempt_count=member.attempt_count,
                facts={field: _plain_json(member.result[field]) for field in projection.fact_fields},
                verification=dict(freshly_verified=True, passed=True, check_names=('verified_unit',)),
                recovery_identity=projection.recovery_identity))
            registry_identities.append(dict(tool_name=member.tool_name, result_contract=spec.result_contract.name,
                recovery_identity=projection.recovery_identity))

        facts = {
            field: _plain_json(step_result.result[field], f"{step.step_id}.{field}")
            for field in projection.fact_fields
        }
        if step.tool_name == "evaluate_cell_clustering":
            if not step_result.resolved_arguments.get("plot", True):
                facts["plot"] = False
            if "layout_path" in step_result.result:
                projection = replace(projection, artifacts=(*projection.artifacts,
                    _ArtifactProjection("layout_path", "clustering_layout", ("verified_layout",), "layout_sha256")))
        if step.tool_name in ccre_evolution.OWNERS:
            facts.update(_plain_json(ccre_evolution.facts(step.tool_name, step_result.result)))
        if step.tool_name == integration_evaluation.TOOL:
            from agent.tools.analysis.sequence_prediction import read
            summary = read(step_result.result['metrics_path'], step_result.result['metrics_sha256'])
            facts['integration_metrics'] = summary.pop('representations')
            facts['integration_settings'] = summary
        if step.tool_name == prediction_evaluation.TOOL:
            from agent.tools.analysis.sequence_prediction import read
            metrics = read(step_result.result['metrics_path'],step_result.result['metrics_sha256'])
            facts['metrics'] = _plain_json(metrics,'prediction_metrics')
        if step.tool_name in representation.OWNERS:
            manifest, _ = representation.OWNERS[step.tool_name].load(
                step_result.result['manifest_path'], step_result.result['manifest_sha256'])
            if manifest.get('species_model_evidence_version') == 1:
                measured = {**manifest.get('training', {}), **manifest['provenance']}
                if measured.get('vocabulary_kind') == 'joint' and 'anchor' in measured:
                    facts['model_species'] = {r:{k:measured[r][k] for k in ('species','assembly','n_features','df_corpus_cells') if k in measured[r]} for r in ('anchor','partner')}
                if step.tool_name in representation.species_models.INITIALIZERS:
                    overlap = measured.get('mapping_overlap') or {}
                    facts.update({k: overlap[k] for k in ('lifted_targets','selected_overlap_bp_median')
                                  if overlap.get(k) is not None})
                facts.update({k: measured[k] for k in ('assembly','model_source','model_state','strategy','n_features','embedding_dim','mapped_features','mapped_fraction','unique_reference_features','vocabulary_origin','requested_iterations','optimizer_updates','executed_iterations','amp_skipped_updates','df_source','df_corpus_cells','token_selection','cells_without_informative_tokens','preparation') if measured.get(k) is not None})
            if step.tool_name in representation.cross.KINDS:
                info = manifest['provenance']
                if step.tool_name == representation.cross.COMPARE:
                    facts['representations'] = info['representations']
                else:
                    facts['transfer_results'] = {d:{k:v for k,v in row.items() if k != 'per_class'}
                                                 for d,row in info['directions'].items()}
            if manifest.get('representation_evidence_version') == 1:
                arguments = manifest['arguments']
                assembly = manifest['provenance']['assembly'] if step.tool_name in representation.ko.TOOLS else arguments.get('assembly', manifest['provenance'].get('assembly'))
                facts.update(assembly=assembly, preparation=manifest['provenance']['preparation'])
                if step.tool_name == representation.RDI and manifest['profile'] == representation.OWNERS[representation.RDI].publication.profile:
                    initial = 'X_epiagent_initial' if manifest['training'].get('matching', {}).get('embedding') and 'checkpoint' not in manifest['training']['resources'] else 'X_epiagent_zero_shot'
                    facts.update(embedding_dim=manifest['training']['architecture'].get('embedding_dim', 512), representations=[initial, 'X_epiagent_rdi'],
                                 batch_label=manifest['training']['batch_label'], label_column=manifest['training']['label_column'])
                elif step.tool_name == representation.RDI:
                    from agent.tools.analysis.sequence_prediction import read
                    pin = next(row for row in manifest['files'] if Path(row['path']).name == 'metrics.json')
                    metrics = read(pin['path'], pin['sha256'])
                    facts['integration_metrics'] = {
                        key: {'representation': RDI_REPRESENTATION_MEANINGS[key],
                              **{k: v for k, v in values.items() if k != 'batch_metrics'},
                              **{k: v.get('value', v.get('unavailable')) for k, v in values['batch_metrics'].items()}}
                        for key, values in metrics['representations'].items()}
                if step.tool_name in representation.TRAINERS:
                    training = manifest['training']
                    facts.update(model_state=_checkpoint_training_state(training),
                                 requested_iterations=training.get('requested_iterations', arguments.get('steps')))
                    facts.update({k: training[k] for k in ('executed_iterations', 'optimizer_updates', 'amp_skipped_updates', 'classifier_optimizer_updates', 'classifier_amp_skipped_updates') if k in training})
                    if step.tool_name == representation.RDI_TRAIN and 'analysis_path' in step_result.result:
                        facts.update(matching=training['matching'], representations=[training['matching']['embedding']],
                                     batch_label=training['batch_label'])
                    if step.tool_name == representation.PT_TRAIN:
                        facts['graph_gene_count'] = len(training['graph']['genes'])
                        if 'training_cells' in training:
                            facts['training_cells'] = training['training_cells']
                        facts.update({k:training[k] for k in ('supervised','held_out','training_rows','conditioned_rows','decoder_features','supervised_neighbors')})
                    if step.tool_name == representation.OSP_TRAIN:
                        facts.update(matching=training['matching'], reference_cell_types=training['reference_cell_types'],
                                     training_rows=training['training_rows'], resting_label=training['resting_label'],
                                     stimulated_label=training['stimulated_label'], training_signal=training['training_signal'])
                    if 'lora' in training:
                        flags = training['lora']
                        facts['strategy'] = '/'.join('LoRA' if flags['use_'+key] else 'FFT'
                                                     for key in ('embedding', 'transformer', 'decoder'))
                elif step.tool_name in representation.ko.TOOLS:
                    from agent.tools.analysis.sequence_prediction import read
                    pin = next(r for r in manifest['files'] if Path(r['path']).name=='metrics.json')
                    metrics = read(pin['path'],pin['sha256'])
                    facts['study_metrics'] = {k:v for k,v in metrics.items() if k!='provenance'}
                    if 'provenance' in metrics:
                        facts['study_metrics']['inference'] = {k:metrics['provenance'][k] for k in
                            ('checkpoint_sha256','trained_model_sha256','frequency_sha256','tfidf_mode',
                             'max_length','seed','setting_sources') if k in metrics['provenance']}
                elif step.tool_name == representation.PT_PREDICT:
                    if manifest['provenance'].get('baseline_unavailable'):
                        facts['baseline_unavailable'] = manifest['provenance']['baseline_unavailable']
                    facts['condition_count'] = len(manifest['provenance']['target_genes'])
                    facts.update({k:manifest['provenance'][k] for k in ('target_genes','predicted_cells','query_controls','decoder_features','query_contexts','training_contexts','measurement')})
                elif step.tool_name == representation.OSP_PREDICT:
                    if manifest['provenance'].get('baseline_unavailable'):
                        facts['baseline_unavailable'] = manifest['provenance']['baseline_unavailable']
                    facts['condition_count'] = 1
                    facts.update({k:manifest['provenance'][k] for k in ('predicted_cells', 'query_controls', 'decoder_features', 'truth_cells', 'observed_stimulated_cells',
                                 'measurement', 'reference_type_relationship', 'evaluation_scope', 'representation',
                                 'parent_optimizer_updates', 'query_population', 'query_resting_label', 'query_stimulated_label',
                                 'resting_label', 'stimulated_label', 'evaluation', 'held_out_type') if k in manifest['provenance']})
                elif step.tool_name == representation.QDM and arguments.get('query_task', 'map') != 'map':
                    facts.update(embedding_dim=manifest['provenance']['embedding_dim'], representations=['X_epiagent_qdm'])
                elif step.tool_name == representation.QDM:
                    from agent.tools.analysis.sequence_prediction import read
                    pin = next(row for row in manifest['files'] if Path(row['path']).name == 'metrics.json')
                    scores = read(pin['path'], pin['sha256'])
                    facts['mapping_metrics'] = {k:v for k,v in scores.items() if k not in ('provenance','versions')}
                    facts['embedding_dim'] = manifest['provenance'].get('embedding_dim',512)
                elif step.tool_name == representation.RDI_INFER:
                    reference = manifest['reference']
                    facts.update({k:reference[k] for k in ('batch_label','label_column','embedding_dim')})
                    facts['representation_models'] = reference_models(manifest)
                    facts['representations'] = ['X_epiagent_rdi']
                    if 'zero_shot_source' in reference:
                        facts['representations'].append('X_epiagent_zero_shot')
                else:
                    import h5py
                    with h5py.File(step_result.result['analysis_path'], 'r') as handle:
                        if step.tool_name == representation.EMBED:
                            facts['embedding_dim'] = handle['obsm']['X_'+arguments['method']].shape[1]
                        elif step.tool_name == representation.IMPUTE:
                            facts['n_features'] = handle['X'].shape[1]
                        else:
                            facts['n_classes'] = handle['obsm'][arguments['method']+'_class_probabilities'].shape[1]
                    if arguments.get('trained_model_path'):
                        checkpoint, _ = representation.OWNERS[representation.MODEL_SOURCE[step.tool_name]].load(
                            arguments['trained_model_path'], arguments['trained_model_sha256'])
                        training = checkpoint['training']
                        facts['model_state'] = _checkpoint_training_state(training)
                        if 'optimizer_updates' in training:
                            facts['checkpoint_optimizer_updates'] = training['optimizer_updates']
                    elif not arguments.get('weights_path'):
                        facts['model_state'] = ('training_completed_updates_unrecorded' if manifest['provenance'].get('classifier') == 'external_classifier' else 'pretrained')
                if manifest['provenance'].get('model_source') == 'external':
                    facts.update(model_source='external',checkpoint_sha256=manifest['provenance']['checkpoint_sha256'])
                if representation.cancer.is_cancer(manifest['provenance']):
                    facts.update({key: manifest['provenance'][key] for key in
                        ('model_type', 'cancer_column', 'cancer_label', 'cancer_label_mapping', 'cancer_label_counts',
                         'parent_model_sha256') if key in manifest['provenance']})
        if step.tool_name == 'annotate_scATAC_cell_types':
            from .annotation import method_facts
            facts.update(_plain_json(method_facts(step_result.result), 'annotation_methods'))
        if step.tool_name == 'run_macs3' and 'result_files' in step_result.result:
            facts['result_files'] = _plain_json(step_result.result['result_files'], f'{step.step_id}.result_files')
        if step.tool_name == 'run_motifmatchr' and 'n_positions' in step_result.result:
            facts['n_positions'] = step_result.result['n_positions']

        if step.tool_name == "run_replicate_differential_accessibility":
            facts.update(
                positive_logfc_meaning=metadata["comparison"]["positive_logfc_meaning"],
                covariates=_plain_json(step_result.resolved_arguments.get("covariates", ())),
                filter_configuration=metadata["filter"],
                normalization_configuration=metadata["normalization"],
                ql_configuration=metadata["statistical_test"],
                result_sha256=metadata["statistical_test"]["result_sha256"],
            )

        evidence_steps.append(
            {
                "step_id": step.step_id,
                "tool_name": step.tool_name,
                "attempt_count": step_result.attempt_count,
                "facts": facts,
                "verification": {
                    "freshly_verified": True,
                    "passed": True,
                    "check_names": tuple(
                        check.name for check in fresh_step_verification.checks
                    ),
                },
                "recovery_identity": projection.recovery_identity,
            }
        )
        evidence_artifacts.extend(
            _project_artifacts(
                step.step_id, spec, step_result.resolved_arguments, step_result.result, projection
            )
        )
        registry_identities.append(
            {
                "tool_name": step.tool_name,
                "result_contract": spec.result_contract.name,
                "recovery_identity": projection.recovery_identity,
            }
        )
        verified_results[step.step_id] = step_result.result

    run_payload = run_result.to_dict()
    content: dict[str, object] = {
        "schema_version": ANALYSIS_EVIDENCE_SCHEMA_VERSION,
        "artifact_type": ANALYSIS_EVIDENCE_ARTIFACT_TYPE,
        "status": "success",
        "run": {
            "run_id": run_result.run_id,
            "request_id": run_result.request_id,
            "plan_id": plan.plan_id,
            "planner_name": plan.planner_name,
            "source_run_status": run_result.status.value,
            "plan_sha256": _sha256_json(run_payload["plan"]),
            "source_run_result_sha256": _sha256_json(run_payload),
        },
        "workflow": {
            "ordered_steps": tuple(
                {
                    "step_id": step.step_id,
                    "tool_name": step.tool_name,
                    "depends_on": step.depends_on,
                }
                for step in ordered if step.step_id not in deferred
            ),
            **({'deferred_steps': tuple(dict(step_id=step.step_id, tool_name=step.tool_name,
                    search_step_id=deferred[step.step_id]) for step in ordered if step.step_id in deferred)}
               if deferred else {}),
        },
        "steps": tuple(evidence_steps),
        "artifacts": tuple(evidence_artifacts),
        "provenance": {
            "trace_sha256": _sha256_json(run_payload["trace"]),
            "trace_event_count": len(run_result.trace),
            "registry_tool_identities": tuple(registry_identities),
            "evidence_projection_version": ANALYSIS_EVIDENCE_SCHEMA_VERSION,
        },
        "validation": {
            "fresh_run_verification_passed": True,
            "all_steps_freshly_verified": True,
            "all_dependencies_resolved_from_verified_results": True,
            "prohibited_large_scientific_payloads_included": False,
            "scientific_tools_invoked_during_evidence_processing": False,
        },
    }
    from agent.orchestration.prior_outputs import references
    prior = tuple(dict.fromkeys(references(plan)))
    if prior:
        content['provenance']['prior_outputs'] = tuple(ref.to_dict() for ref in prior)
    return content, tuple(step.tool_name for step in ordered if step.step_id not in deferred)


class _DuplicateJsonKey(ValueError):
    pass


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateJsonKey(f"Duplicate JSON key {key!r}.")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"Non-finite JSON constant {value!r} is not permitted.")


def _load_and_validate_evidence(
    path: Path,
    expected: Mapping[str, object],
    *,
    allow_legacy_da: bool = False,
) -> tuple[dict, bool, str]:
    try:
        payload = path.read_bytes()
        parsed = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except Exception as exc:
        raise AnalysisEvidenceError(
            "EVIDENCE_ARTIFACT_MALFORMED",
            "Analysis evidence is not strict valid JSON.",
        ) from exc
    if not isinstance(parsed, dict):
        raise AnalysisEvidenceError(
            "EVIDENCE_ARTIFACT_MALFORMED",
            "Analysis evidence must contain one JSON object.",
        )
    if parsed.get("schema_version") != ANALYSIS_EVIDENCE_SCHEMA_VERSION:
        raise AnalysisEvidenceError(
            "EVIDENCE_SCHEMA_UNSUPPORTED",
            "Analysis evidence uses an unsupported schema version.",
        )
    if parsed.get("artifact_type") != ANALYSIS_EVIDENCE_ARTIFACT_TYPE:
        raise AnalysisEvidenceError(
            "EVIDENCE_ARTIFACT_TYPE_INVALID",
            "Analysis evidence has an invalid artifact type.",
        )
    if parsed.get("status") != "success":
        raise AnalysisEvidenceError(
            "EVIDENCE_ARTIFACT_STATUS_INVALID",
            "Analysis evidence status is invalid.",
        )
    expected_payload = _canonical_json_bytes(expected)
    legacy_da = allow_legacy_da and payload != expected_payload
    if legacy_da:
        # Reproduce the exact old projection for comparison only. Its pinned
        # script digest identified source code, never proof of oracle execution.
        legacy = json.loads(expected_payload)
        for step in legacy["steps"]:
            if step["tool_name"] == "run_replicate_differential_accessibility":
                step["facts"]["verifier_r_script_sha256"] = (
                    "b07d52873d4ef2fb3d8cd521d689019cd3d73053b6f436c7de41ea89e8db8697"
                )
        for artifact in legacy["artifacts"]:
            if artifact["artifact_kind"] == "replicate_differential_accessibility_h5ad":
                artifact["integrity"]["verification_basis"] = [
                    "authoritative_whole_file_sha256",
                    "fresh_independent_python_reconstruction",
                    "fresh_independent_edger_recomputation",
                    "exact_result_and_provenance_digest_validation",
                ]
        expected_payload = _canonical_json_bytes(legacy)
    if payload != expected_payload:
        raise AnalysisEvidenceError(
            "EVIDENCE_CONTENT_MISMATCH",
            "Analysis evidence differs from freshly verified source results.",
        )
    return parsed, legacy_da, _sha256_bytes(payload)


def _resolve_output_dir(value: str | Path) -> Path:
    if not isinstance(value, (str, Path)):
        raise TypeError("`output_dir` must be a string or pathlib.Path.")
    path = Path(value).expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise ValueError(f"Analysis evidence output path is not a directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _evidence_reference(
    evidence: str | Path | AnalysisEvidenceResult,
) -> tuple[Path, str | None]:
    if isinstance(evidence, Mapping):
        required = {
            "status",
            "evidence_path",
            "evidence_sha256",
            "schema_version",
            "artifact_type",
            "run_id",
            "request_id",
            "plan_id",
            "n_steps",
            "tool_names",
            "all_steps_verified",
        }
        if set(evidence) != required:
            raise AnalysisEvidenceError(
                "EVIDENCE_RESULT_INVALID",
                "AnalysisEvidenceResult has an invalid schema.",
            )
        path_value = evidence.get("evidence_path")
        digest = evidence.get("evidence_sha256")
        if (
            evidence.get("status") != "success"
            or evidence.get("schema_version") != ANALYSIS_EVIDENCE_SCHEMA_VERSION
            or evidence.get("artifact_type") != ANALYSIS_EVIDENCE_ARTIFACT_TYPE
            or evidence.get("all_steps_verified") is not True
            or not isinstance(path_value, str)
            or not path_value
            or not isinstance(digest, str)
            or len(digest) != 64
        ):
            raise AnalysisEvidenceError(
                "EVIDENCE_RESULT_INVALID",
                "AnalysisEvidenceResult contains invalid identity or digest fields.",
            )
        try:
            int(digest, 16)
        except ValueError as exc:
            raise AnalysisEvidenceError(
                "EVIDENCE_RESULT_INVALID",
                "AnalysisEvidenceResult contains an invalid SHA-256 digest.",
            ) from exc
        return Path(path_value).expanduser().resolve(), digest
    if not isinstance(evidence, (str, Path)):
        raise TypeError(
            "`evidence_path` must be a path or AnalysisEvidenceResult mapping."
        )
    return Path(evidence).expanduser().resolve(), None


def build_analysis_evidence(
    run_result: AgentRunResult,
    output_dir: str | Path,
    *,
    registry: ToolRegistry,
    overwrite: bool = False,
) -> AnalysisEvidenceResult:
    """Freshly verify a successful run and persist compact analysis evidence."""

    if not isinstance(overwrite, bool):
        raise TypeError("`overwrite` must be a boolean.")
    return _publish_evidence(run_result, output_dir, registry, overwrite=overwrite)[0]


def _publish_evidence(run_result, output_dir, registry, *, overwrite=False, completed=None):
    content, tool_names = _prepare_evidence(run_result, registry, completed=completed)
    directory = _resolve_output_dir(output_dir)
    output_path = directory / ANALYSIS_EVIDENCE_FILENAME
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Analysis evidence already exists: {output_path}. "
            "Use overwrite=True to replace it."
        )
    payload = _canonical_json_bytes(content)
    digest = _sha256_bytes(payload)
    temporary: Path | None = None
    published = False
    try:
        descriptor, name = tempfile.mkstemp(
            dir=directory,
            prefix=".analysis_evidence.",
            suffix=".tmp",
        )
        temporary = Path(name)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"Analysis evidence already exists: {output_path}. "
                "Use overwrite=True to replace it."
            )
        directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.replace(temporary, output_path)
            temporary = None
            published = True
            if output_path.read_bytes() != payload:
                raise OSError("Evidence bytes changed during publication.")
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except (FileExistsError, AnalysisEvidenceError):
        raise
    except OSError as exc:
        if published:
            try:
                output_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise AnalysisEvidenceError(
            "EVIDENCE_WRITE_FAILED",
            "Analysis evidence could not be written safely.",
        ) from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    result = {
        "status": "success",
        "evidence_path": str(output_path),
        "evidence_sha256": digest,
        "schema_version": ANALYSIS_EVIDENCE_SCHEMA_VERSION,
        "artifact_type": ANALYSIS_EVIDENCE_ARTIFACT_TYPE,
        "run_id": run_result.run_id,
        "request_id": run_result.request_id,
        "plan_id": run_result.plan.plan_id,
        "n_steps": len(tool_names),
        "tool_names": list(tool_names),
        "all_steps_verified": True,
    }


    return result, _EvidenceSnapshot(output_path, digest, json.loads(payload),
                                     run_result.run_id, run_result.request_id, run_result.plan.plan_id)


@dataclass(frozen=True)
class _EvidenceSnapshot:
    path: Path
    sha256: str
    payload: Mapping[str, object]
    run_id: str
    request_id: str
    plan_id: str
    cell_results: Mapping = field(default_factory=dict)
    qc_inputs: tuple = ()
    legacy_da: bool = False
    sources: Mapping = field(default_factory=dict)


def _read_evidence(run_result, evidence_path, registry):
    from agent.tools._file_identity import snapshots
    reference = _evidence_reference(evidence_path)
    sources = snapshots([reference[0]])
    sources.update(_source_files(run_result))
    return _validated_evidence(run_result, evidence_path, reference, *_prepare_evidence(run_result, registry),
                               sources=sources)


def _source_files(run_result, completed=None):
    from agent.tools._file_identity import snapshots, unchanged
    from agent.orchestration.verifier import verification_files
    sources = {}
    for step in run_result.steps:
        record = step.verification and step.verification.artifact_authority
        if record and record['schema_version'] == 2:
            sources.update(snapshots(entry['path'] for entry in record['files']))
        elif completed is not None and step.step_id in completed:
            _, files, _ = completed[step.step_id]
            if files is not None:
                unchanged(files)
                sources.update(files)
        elif step.result is not None and (projection := _TOOL_PROJECTIONS.get(step.tool_name)):
            sources.update(verification_files(step.tool_name, step.resolved_arguments, step.result,
                                              projection.contract_fields) or {})
    return sources


def _validated_evidence(run_result, evidence_path, reference, expected, tool_names, *, sources=None):
    if isinstance(evidence_path, Mapping):
        if (
            evidence_path.get("run_id") != run_result.run_id
            or evidence_path.get("request_id") != run_result.request_id
            or evidence_path.get("plan_id") != run_result.plan.plan_id
            or evidence_path.get("n_steps") != len(tool_names)
            or evidence_path.get("tool_names") != list(tool_names)
        ):
            raise AnalysisEvidenceError(
                "EVIDENCE_RESULT_INVALID",
                "AnalysisEvidenceResult does not match the freshly verified run.",
            )
    path, expected_digest = reference
    parsed, legacy_da, actual_digest = _load_and_validate_evidence(
        path, expected, allow_legacy_da="run_replicate_differential_accessibility" in tool_names
    )
    if expected_digest is not None and actual_digest != expected_digest:
        raise AnalysisEvidenceError(
            "EVIDENCE_SHA256_MISMATCH",
            "Analysis evidence SHA-256 does not match its result metadata.",
        )
    return _EvidenceSnapshot(path, actual_digest, parsed, run_result.run_id, run_result.request_id,
                             run_result.plan.plan_id, legacy_da=legacy_da, sources=sources or {})


def verify_analysis_evidence(
    run_result: AgentRunResult,
    evidence_path: str | Path | AnalysisEvidenceResult,
    *,
    registry: ToolRegistry,
) -> VerificationResult:
    """Freshly revalidate source steps and compare strict persisted evidence."""

    target_id = (
        run_result.run_id
        if isinstance(run_result, AgentRunResult)
        else "analysis-evidence"
    )
    checks: list[VerificationCheck] = []
    try:
        expected, tool_names = _prepare_evidence(run_result, registry)
    except (AnalysisEvidenceError, TypeError) as exc:
        code = getattr(exc, "code", "EVIDENCE_SOURCE_INVALID")
        checks.append(
            VerificationCheck(
                "source_run_freshly_verified",
                False,
                "Source run failed fresh evidence-boundary verification.",
            )
        )
        return VerificationResult(
            passed=False,
            target_type="analysis_evidence",
            target_id=target_id,
            checks=tuple(checks),
            error=AgentError(
                ErrorCategory.VERIFICATION_ERROR,
                code,
                "Analysis evidence source verification failed.",
            ),
        )
    checks.append(
        VerificationCheck(
            "source_run_freshly_verified",
            True,
            "Source run and every source step passed fresh verification.",
        )
    )

    try:
        snapshot = _validated_evidence(run_result, evidence_path, _evidence_reference(evidence_path),
                                       expected, tool_names)
    except (AnalysisEvidenceError, OSError, TypeError) as exc:
        code = getattr(exc, "code", "EVIDENCE_ARTIFACT_UNAVAILABLE")
        checks.append(
            VerificationCheck(
                "evidence_artifact_valid",
                False,
                "Persisted analysis evidence failed strict validation.",
            )
        )
        return VerificationResult(
            passed=False,
            target_type="analysis_evidence",
            target_id=target_id,
            checks=tuple(checks),
            error=AgentError(
                ErrorCategory.VERIFICATION_ERROR,
                code,
                "Persisted analysis evidence failed verification.",
            ),
        )
    checks.append(
        VerificationCheck(
            "evidence_artifact_valid",
            True,
            "Historical DA evidence matches its original projection. Current verification "
            "checked native completion without independent reconstruction or an edgeR refit."
            if snapshot.legacy_da else "Persisted analysis evidence exactly matches fresh deterministic projection.",
        )
    )
    if isinstance(evidence_path, Mapping):
        checks.append(
            VerificationCheck(
                "evidence_sha256_matches",
                True,
                "Persisted analysis evidence matches its authoritative result digest.",
            )
        )
    return VerificationResult(
        passed=True,
        target_type="analysis_evidence",
        target_id=target_id,
        checks=tuple(checks),
    )


__all__ = [
    "ANALYSIS_EVIDENCE_ARTIFACT_TYPE",
    "ANALYSIS_EVIDENCE_FILENAME",
    "ANALYSIS_EVIDENCE_SCHEMA_VERSION",
    "AnalysisEvidenceError",
    "AnalysisEvidenceResult",
    "build_analysis_evidence",
    "verify_analysis_evidence",
]
