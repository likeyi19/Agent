"""Deterministic scientific reports downstream of verified evidence and figures."""

from __future__ import annotations

from agent.tools.analysis import cell_partition, cell_subsetting, observation_statistics
from agent.tools.analysis.macs3 import FACT_FIELDS as _PEAK_FACTS
from agent.tools.analysis import regulatory_motifs, sequence_attribution
from agent.tools.analysis import archr as _ARCHR
from agent.tools.analysis import monalisa as _MONALISA
from agent.tools.analysis import cicero_cds as _CICERO_CDS
from agent.tools.analysis import ccre_evolution, cell_representation as representation, dna_variants, go_enrichment, gwas_enrichment, motif_enrichment, tf_target_enrichment, variant_prioritization
from agent.tools.analysis.native_tables import PACKAGES as _NATIVE_TABLE_PACKAGES
from agent.tools.analysis.native_matrix import PACKAGES as _NATIVE_MATRIX_PACKAGES
from agent.tools.analysis.chromvar_native import FACT_FIELDS as _CHROMVAR_NATIVE_FACTS
from agent.tools.analysis.motifmatchr import FACT_FIELDS as _MATCH_FACTS
from agent.tools.analysis.chromvar import FACT_FIELDS as _MOTIF_FACTS

from agent.tools.analysis.scatac_regulatory_sequences import FACT_FIELDS as _REGION_SEQUENCE_FACTS
from agent.tools.analysis.epizoo_sequence import PREDICT_FACTS as _EPI_SEQUENCE_FACTS, TRACK_FACTS as _EPI_TRACK_FACTS

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from typing import Literal, Mapping, Sequence, TypedDict

from agent.orchestration.registry import ToolRegistry
from agent.tools.data.fragment_inspection import RESULT_FIELDS as _FRAGMENT_INSPECTION_FIELDS
from agent.schemas import (
    AgentError,
    AgentRunResult,
    ErrorCategory,
    JsonValue,
    VerificationCheck,
    VerificationResult,
)

from .evidence import (
    ANALYSIS_EVIDENCE_ARTIFACT_TYPE,
    ANALYSIS_EVIDENCE_SCHEMA_VERSION,
    AnalysisEvidenceResult,
    verify_analysis_evidence,
)
from .visualization import (
    ANALYSIS_VISUALIZATION_ARTIFACT_TYPE,
    ANALYSIS_VISUALIZATION_MANIFEST_FILENAME,
    ANALYSIS_VISUALIZATION_SCHEMA_VERSION,
    AnalysisVisualizationResult,
    verify_analysis_visualizations,
)


ANALYSIS_REPORT_SCHEMA_VERSION = 1
ANALYSIS_REPORT_ARTIFACT_TYPE = "agent.analysis-report"
ANALYSIS_REPORT_BUNDLE_DIRNAME = "analysis_report"
ANALYSIS_REPORT_FILENAME = "analysis_report.md"
ANALYSIS_REPORT_MANIFEST_FILENAME = "report_manifest.json"
REPORT_SPEC_VERSION = 1

_GENERATOR_IDENTITY = "agent.deterministic-analysis-report"
_FACT_DIGEST_DOMAIN = "agent.analysis-report.facts.v1"
_LF = "\n"


class ReportFactRecord(TypedDict):
    """One stable report fact attributed to verified evidence."""

    fact_id: str
    source_step_id: str
    tool_name: str
    field: str
    value: JsonValue


class ReportFigureResult(TypedDict):
    """Compact identity for one copied verified figure."""

    figure_id: str
    figure_kind: str
    figure_path: str
    png_sha256: str


class AnalysisReportResult(TypedDict):
    """Lightweight result for a completed deterministic report bundle."""

    status: Literal["success"]
    manifest_path: str
    manifest_sha256: str
    bundle_path: str
    report_path: str
    report_sha256: str
    schema_version: int
    artifact_type: str
    report_spec_version: int
    evidence_path: str
    evidence_sha256: str
    visualization_manifest_path: str | None
    visualization_manifest_sha256: str | None
    run_id: str
    request_id: str
    plan_id: str
    n_sections: int
    section_ids: list[str]
    n_figures: int
    figures: list[ReportFigureResult]


class AnalysisReportError(ValueError):
    """Fail-closed report error with a stable public code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class _EvidenceSnapshot:
    path: Path
    sha256: str
    payload: Mapping[str, object]
    run_id: str
    request_id: str
    plan_id: str


@dataclass(frozen=True)
class _SourceFigure:
    figure_id: str
    figure_kind: str
    source_step_ids: tuple[str, ...]
    relative_path: str
    source_path: Path
    png_sha256: str
    width_px: int
    height_px: int
    dpi: int
    caption: str


@dataclass(frozen=True)
class _VisualizationSnapshot:
    manifest_path: Path
    manifest_sha256: str
    payload: Mapping[str, object]
    figures: tuple[_SourceFigure, ...]


@dataclass(frozen=True)
class _Fact:
    fact_id: str
    source_step_id: str
    tool_name: str
    field: str
    value: JsonValue

    def to_dict(self) -> ReportFactRecord:
        return {
            "fact_id": self.fact_id,
            "source_step_id": self.source_step_id,
            "tool_name": self.tool_name,
            "field": self.field,
            "value": self.value,
        }


@dataclass(frozen=True)
class _StepFacts:
    step_id: str
    tool_name: str
    facts: tuple[_Fact, ...]


@dataclass(frozen=True)
class _Section:
    section_id: str
    title: str
    source_step_ids: tuple[str, ...]
    fact_ids: tuple[str, ...]
    figure_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class _ArtifactIntegrity:
    producing_step_id: str
    tool_name: str
    artifact_kind: str
    authoritative_digest: Mapping[str, JsonValue] | None
    verification_basis: tuple[str, ...]
    raw_manifest_path: str | None = None


@dataclass(frozen=True)
class _ReportProjection:
    steps: tuple[_StepFacts, ...]
    facts: tuple[_Fact, ...]
    sections: tuple[_Section, ...]
    artifact_integrity: tuple[_ArtifactIntegrity, ...]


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


def _plain_json(value: object) -> JsonValue:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AnalysisReportError(
                "REPORT_VALUE_INVALID",
                "Report facts cannot contain non-finite values.",
            )
        return value
    if isinstance(value, Mapping):
        copied: dict[str, JsonValue] = {}
        for key, nested in value.items():
            if not isinstance(key, str):
                raise AnalysisReportError(
                    "REPORT_VALUE_INVALID",
                    "Report metadata requires string mapping keys.",
                )
            copied[key] = _plain_json(nested)
        return copied
    if isinstance(value, (list, tuple)):
        return tuple(_plain_json(nested) for nested in value)
    raise AnalysisReportError(
        "REPORT_VALUE_INVALID",
        "Report metadata contains an unsupported value type.",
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
        raise AnalysisReportError(
            "REPORT_NOT_JSON_SAFE",
            "Report metadata is not strict JSON-safe data.",
        ) from exc


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(chunk_size):
                digest.update(chunk)
    except OSError as exc:
        raise AnalysisReportError(
            "REPORT_ARTIFACT_UNAVAILABLE",
            "A report source or artifact could not be read.",
        ) from exc
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _strict_json(path: Path, *, code: str, description: str) -> tuple[dict[str, object], bytes]:
    try:
        payload = path.read_bytes()
        parsed = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except Exception as exc:
        raise AnalysisReportError(code, description) from exc
    if not isinstance(parsed, dict):
        raise AnalysisReportError(code, description)
    return parsed, payload


def _evidence_path(value: str | Path | AnalysisEvidenceResult) -> Path:
    if isinstance(value, Mapping):
        path = value.get("evidence_path")
        if not isinstance(path, str) or not path:
            raise AnalysisReportError(
                "REPORT_SOURCE_EVIDENCE_INVALID",
                "AnalysisEvidenceResult lacks a valid evidence path.",
            )
        return Path(path).expanduser().resolve()
    if not isinstance(value, (str, Path)):
        raise TypeError("`evidence` must be a path or AnalysisEvidenceResult mapping.")
    return Path(value).expanduser().resolve()


def _verified_evidence_snapshot(
    run_result: AgentRunResult,
    evidence: str | Path | AnalysisEvidenceResult,
    registry: ToolRegistry,
) -> _EvidenceSnapshot:
    try:
        verification = verify_analysis_evidence(run_result, evidence, registry=registry)
    except Exception as exc:
        raise AnalysisReportError(
            "REPORT_SOURCE_EVIDENCE_INVALID",
            "Report generation requires freshly verified AnalysisEvidence.",
        ) from exc
    if not isinstance(verification, VerificationResult) or not verification.passed:
        raise AnalysisReportError(
            "REPORT_SOURCE_EVIDENCE_INVALID",
            "Report generation requires freshly verified AnalysisEvidence.",
        )
    path = _evidence_path(evidence)
    parsed, payload = _strict_json(
        path,
        code="REPORT_SOURCE_EVIDENCE_INVALID",
        description="Verified analysis evidence could not be strictly loaded.",
    )
    source_run = parsed.get("run")
    if (
        parsed.get("schema_version") != ANALYSIS_EVIDENCE_SCHEMA_VERSION
        or parsed.get("artifact_type") != ANALYSIS_EVIDENCE_ARTIFACT_TYPE
        or parsed.get("status") != "success"
        or not isinstance(source_run, Mapping)
        or source_run.get("run_id") != run_result.run_id
        or source_run.get("request_id") != run_result.request_id
        or run_result.plan is None
        or source_run.get("plan_id") != run_result.plan.plan_id
    ):
        raise AnalysisReportError(
            "REPORT_SOURCE_EVIDENCE_INVALID",
            "Verified analysis evidence has inconsistent source identity.",
        )
    digest = _sha256_bytes(payload)
    if isinstance(evidence, Mapping) and evidence.get("evidence_sha256") != digest:
        raise AnalysisReportError(
            "REPORT_SOURCE_EVIDENCE_INVALID",
            "Analysis evidence differs from its authoritative digest.",
        )
    return _EvidenceSnapshot(
        path=path,
        sha256=digest,
        payload=parsed,
        run_id=run_result.run_id,
        request_id=run_result.request_id,
        plan_id=run_result.plan.plan_id,
    )


def _visualization_manifest_path(
    value: str | Path | AnalysisVisualizationResult,
) -> Path:
    if isinstance(value, Mapping):
        path = value.get("manifest_path")
        if not isinstance(path, str) or not path:
            raise AnalysisReportError(
                "REPORT_SOURCE_VISUALIZATION_INVALID",
                "AnalysisVisualizationResult lacks a valid manifest path.",
            )
        return Path(path).expanduser().resolve()
    if not isinstance(value, (str, Path)):
        raise TypeError(
            "`visualization` must be a manifest path or AnalysisVisualizationResult."
        )
    return Path(value).expanduser().resolve()


from .annotation_visualization import CAPTIONS as _ANNOTATION_CAPTIONS

_FIGURE_CAPTIONS: Mapping[str, str] = {
    'qc_metrics': 'Saved native numeric QC values and actual producer populations. Display transformations and missing measurements are explicit. No QC recomputation or refiltering.',
    **_ANNOTATION_CAPTIONS,
    "umap_leiden": "Verified UMAP coordinates colored by accepted native cluster labels.",
    "umap_coordinates": "Verified UMAP coordinates without an accepted clustering for this result.",
    "clustering_metrics": (
        "Verified NMI, ARI, AMI, and Homogeneity values in fixed metric order."
    ),
}


def _safe_figure_relative_path(value: object) -> PurePosixPath:
    if not isinstance(value, str):
        raise AnalysisReportError(
            "REPORT_SOURCE_VISUALIZATION_INVALID",
            "Visualization figure path metadata is invalid.",
        )
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or len(relative.parts) != 2
        or relative.parts[0] != "figures"
        or relative.parts[1] in {"", ".", ".."}
        or not relative.parts[1].endswith(".png")
        or re.fullmatch(r"[A-Za-z0-9._-]+\.png", relative.parts[1]) is None
    ):
        raise AnalysisReportError(
            "REPORT_SOURCE_VISUALIZATION_INVALID",
            "Visualization figure path metadata is unsafe.",
        )
    return relative


def _verified_visualization_snapshot(
    run_result: AgentRunResult,
    evidence: str | Path | AnalysisEvidenceResult,
    evidence_snapshot: _EvidenceSnapshot,
    visualization: str | Path | AnalysisVisualizationResult,
    registry: ToolRegistry,
) -> _VisualizationSnapshot:
    try:
        verification = verify_analysis_visualizations(
            run_result,
            evidence,
            visualization,
            registry=registry,
        )
    except Exception as exc:
        raise AnalysisReportError(
            "REPORT_SOURCE_VISUALIZATION_INVALID",
            "Report generation requires freshly verified AnalysisVisualizations.",
        ) from exc
    if not isinstance(verification, VerificationResult) or not verification.passed:
        raise AnalysisReportError(
            "REPORT_SOURCE_VISUALIZATION_INVALID",
            "Report generation requires freshly verified AnalysisVisualizations.",
        )
    manifest_path = _visualization_manifest_path(visualization)
    if manifest_path.name != ANALYSIS_VISUALIZATION_MANIFEST_FILENAME:
        raise AnalysisReportError(
            "REPORT_SOURCE_VISUALIZATION_INVALID",
            "Visualization manifest has an unexpected filename.",
        )
    parsed, payload = _strict_json(
        manifest_path,
        code="REPORT_SOURCE_VISUALIZATION_INVALID",
        description="Verified visualization manifest could not be strictly loaded.",
    )
    source = parsed.get("source")
    if (
        parsed.get("schema_version") != ANALYSIS_VISUALIZATION_SCHEMA_VERSION
        or parsed.get("artifact_type") != ANALYSIS_VISUALIZATION_ARTIFACT_TYPE
        or parsed.get("status") != "success"
        or not isinstance(source, Mapping)
        or source.get("run_id") != evidence_snapshot.run_id
        or source.get("request_id") != evidence_snapshot.request_id
        or source.get("plan_id") != evidence_snapshot.plan_id
        or source.get("evidence_path") != str(evidence_snapshot.path)
        or source.get("evidence_sha256") != evidence_snapshot.sha256
    ):
        raise AnalysisReportError(
            "REPORT_SOURCE_BINDING_MISMATCH",
            "Visualization does not bind to the supplied run and evidence.",
        )
    manifest_digest = _sha256_bytes(payload)
    if (
        isinstance(visualization, Mapping)
        and visualization.get("manifest_sha256") != manifest_digest
    ):
        raise AnalysisReportError(
            "REPORT_SOURCE_VISUALIZATION_INVALID",
            "Visualization manifest differs from its authoritative digest.",
        )
    raw_figures = parsed.get("figures")
    if not isinstance(raw_figures, list) or not raw_figures:
        raise AnalysisReportError(
            "REPORT_SOURCE_VISUALIZATION_INVALID",
            "Visualization manifest contains no verified figures.",
        )
    figures: list[_SourceFigure] = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    for raw in raw_figures:
        if not isinstance(raw, Mapping):
            raise AnalysisReportError(
                "REPORT_SOURCE_VISUALIZATION_INVALID",
                "Visualization manifest has an invalid figure record.",
            )
        figure_id = raw.get("figure_id")
        figure_kind = raw.get("figure_kind")
        source_steps = raw.get("source_step_ids")
        relative = _safe_figure_relative_path(raw.get("relative_path"))
        digest = raw.get("png_sha256")
        width = raw.get("width_px")
        height = raw.get("height_px")
        dpi = raw.get("dpi")
        if (
            not isinstance(figure_id, str)
            or not figure_id
            or figure_id in seen_ids
            or figure_kind not in _FIGURE_CAPTIONS
            or not isinstance(source_steps, list)
            or not source_steps
            or not all(isinstance(value, str) and value for value in source_steps)
            or not _is_sha256(digest)
            or isinstance(width, bool)
            or not isinstance(width, int)
            or width <= 0
            or isinstance(height, bool)
            or not isinstance(height, int)
            or height <= 0
            or isinstance(dpi, bool)
            or not isinstance(dpi, int)
            or dpi <= 0
            or relative.name in seen_names
        ):
            raise AnalysisReportError(
                "REPORT_SOURCE_VISUALIZATION_INVALID",
                "Visualization manifest has invalid figure identity metadata.",
            )
        source_path = manifest_path.parent / Path(*relative.parts)
        if not source_path.is_file() or source_path.is_symlink():
            raise AnalysisReportError(
                "REPORT_SOURCE_VISUALIZATION_INVALID",
                "A verified source figure is missing or unsafe.",
            )
        if _sha256_file(source_path) != digest:
            raise AnalysisReportError(
                "REPORT_SOURCE_VISUALIZATION_INVALID",
                "A verified source figure differs from its manifest digest.",
            )
        seen_ids.add(figure_id)
        seen_names.add(relative.name)
        figures.append(
            _SourceFigure(
                figure_id=figure_id,
                figure_kind=str(figure_kind),
                source_step_ids=tuple(source_steps),
                relative_path=str(relative),
                source_path=source_path,
                png_sha256=str(digest),
                width_px=width,
                height_px=height,
                dpi=dpi,
                caption=_FIGURE_CAPTIONS[str(figure_kind)],
            )
        )
    return _VisualizationSnapshot(
        manifest_path=manifest_path,
        manifest_sha256=manifest_digest,
        payload=parsed,
        figures=tuple(figures),
    )


from .bam_fragments import REPORT_FIELDS as _BAM_FRAGMENT_REPORT_FIELDS
from .barcode_qc import REPORT_FIELDS as _BARCODE_QC_REPORT_FIELDS
from .cell_selection import REPORT_FIELDS as _CELL_SELECTION_REPORT_FIELDS
from .matrix import REPORT_FIELDS as _MATRIX_REPORT_FIELDS
from .annotation import REPORT_FIELDS as _ANNOTATION_REPORT_FIELDS
from .matrix_adoption import REPORT_FIELDS as _ADOPTED_MATRIX_REPORT_FIELDS
from .external_fragments import REPORT_FIELDS as _EXTERNAL_FRAGMENT_REPORT_FIELDS

from .fragment_features import REPORT_FIELDS as _FRAGMENT_FEATURE_REPORT_FIELDS

_REPORT_FIELDS: Mapping[str, tuple[str, ...]] = {
    **ccre_evolution.FACT_FIELDS,
    motif_enrichment.TOOL: motif_enrichment.FACT_FIELDS,
    go_enrichment.TOOL: go_enrichment.FACT_FIELDS,
    **{owner.TOOL: owner.FACT_FIELDS for owner in variant_prioritization.OWNERS.values()},
    tf_target_enrichment.TOOL: tf_target_enrichment.FACT_FIELDS,
    gwas_enrichment.TOOL: gwas_enrichment.FACT_FIELDS,
    dna_variants.TOOL: dna_variants.FACT_FIELDS,
    'inspect_scATAC_fragments': _FRAGMENT_INSPECTION_FIELDS,

    "build_scATAC_cell_by_features": _FRAGMENT_FEATURE_REPORT_FIELDS,
    "adopt_scATAC_cell_by_features": _ADOPTED_MATRIX_REPORT_FIELDS,
    cell_subsetting.TOOL: cell_subsetting.FACT_FIELDS,
    cell_partition.TOOL: cell_partition.FACT_FIELDS,
    observation_statistics.TOOL: observation_statistics.FACT_FIELDS,
    "call_scATAC_peaks": _PEAK_FACTS,
    "run_motifmatchr": _MATCH_FACTS,
    "evaluate_cell_predictions": ("evaluation","n_cells","metrics"),
    **{tool: representation.FACT_FIELDS for tool in representation.OWNERS},
    **{p.TOOL: p.FACT_FIELDS for p in (*_NATIVE_MATRIX_PACKAGES, *_NATIVE_TABLE_PACKAGES, _CICERO_CDS, _MONALISA, _ARCHR)},
    "run_chromvar": _CHROMVAR_NATIVE_FACTS,
    "compute_motif_accessibility": _MOTIF_FACTS,
    "prepare_scatac_regulatory_sequences": _REGION_SEQUENCE_FACTS,
    sequence_attribution.TOOL: sequence_attribution.FACTS,
    regulatory_motifs.TOOL: regulatory_motifs.FACTS,
    "generate_regulatory_sequences": ("n_sequences", "requested_sequences", "condition", "checkpoint_label", "condition_index", "sequence_length", "valid_alphabet", "unique_sequences", "duplicate_sequences", "gc_fraction", "entropy_bits", "longest_homopolymer", "pairwise_hamming", "seed", "guidance_scale", "sampling_schedule", "candidate_examples", "examples_omitted", "model_release", "limitations"),
    "optimize_regulatory_sequences": ("n_sequences", "target_condition", "comparison_conditions", "measurement", "iterations", "max_changes", "edit_region", "protected_ranges", "comparison_weight", "candidate_examples", "examples_omitted", "improved_candidates", "constraints_satisfied", "model_release", "limitations"),
    "train_regulatory_sequence_model": ("groups", "measurement", "n_sequences", "phases", "runtime_seconds"),
    "predict_regulatory_sequences": ("n_sequences", "n_conditions", "conditions", "head", "measurement", "folds", "score_min", "score_max", "score_examples", "examples_omitted", "model_release", "normalization", "limitations"),
    "evaluate_regulatory_predictions": ("n_observations", "measurement", "metrics", "limitations"),
    "annotate_scATAC_cell_types": _ANNOTATION_REPORT_FIELDS,
    "compute_scATAC_qc": _BARCODE_QC_REPORT_FIELDS,
    "build_scATAC_cell_by_ccre": _MATRIX_REPORT_FIELDS,
    "adopt_scATAC_cell_by_ccre": _ADOPTED_MATRIX_REPORT_FIELDS,
    "select_scATAC_cells": _CELL_SELECTION_REPORT_FIELDS,
    "import_scATAC_fragments": _EXTERNAL_FRAGMENT_REPORT_FIELDS,
    "prepare_scATAC_bam_fragments": _BAM_FRAGMENT_REPORT_FIELDS,
    "prepare_scATAC_fragments": (
        "input_kind", "species", "assembly", "n_libraries", "n_fragment_records",
        "total_support", "backend_policy", "upstream_version", "upstream_commit",
        "contract_version", "support_definition", "library_summary", "n_libraries_omitted_from_summary",
    ),
    "inspect_scATAC": (
        "input_path",
        "n_cells",
        "n_features",
        "x_storage_type",
        "x_is_sparse",
        "x_dtype",
        "nnz",
        "density",
    ),



    "evaluate_cell_clustering": (
        "n_cells",
        "n_reference_classes",
        "n_predicted_clusters",
        "nmi",
        "ari",
        "ami",
        "homogeneity",
        "average_method",
        "metric_backend",
    ),
    "transfer_cell_labels": (
        "checkpoint_path",
        "reference_label_key",
        "n_reference_cells",
        "n_query_cells",
        "n_reference_classes",
        "assigned_count",
        "unassigned_count",
        "assignment_rate",
        "embedding_dim",
        "n_neighbors",
        "metric",
        "voting_method",
        "min_confidence",
        "species",
        "species_compatible",
        "checkpoint_compatible",
        "backend",
    ),
    "validate_scATAC_feature_space": (
        "input_path",
        "n_cells",
        "n_features",
        "matrix_source",
        "layer_key",
        "matrix_semantics",
        "semantics_assertion_source",
        "pseudobulk_eligible",
        "species",
        "genome_assembly",
        "coordinate_source",
        "coordinate_system",
        "nnz",
        "source_dtype",
        "source_sparse_format",
        "feature_space_identity_sha256",
    ),
    "build_replicate_pseudobulk": (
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
        "matrix_semantics",
        "output_value_semantics",
        "aggregation_method",
        "output_dtype",
        "group_source",
        "group_key",
        "replicate_key",
        "condition_key",
        "covariate_keys",
        "all_cells_accounted_for",
        "feature_order_preserved",
        "pseudobulk_sha256",
    ),
    "run_replicate_differential_accessibility": (
        "group_value",
        "condition_key",
        "numerator_condition",
        "denominator_condition",
        "positive_logfc_meaning",
        "design_type",
        "covariates",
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
        "filter_configuration",
        "normalization_method",
        "normalization_configuration",
        "ql_configuration",
        "backend_pipeline",
        "r_version",
        "bioconductor_version",
        "edger_version",
        "package_versions",
        "pseudobulk_sha256",
        "preparation_sha256",
        "result_sha256",
        "analysis_sha256",
        "da_sha256",
        "production_r_script_sha256",
        "verifier_r_script_sha256",
    ),
}

_TOOL_TITLES: Mapping[str, str] = {
    motif_enrichment.TOOL: "Motif discovery and enrichment",
    go_enrichment.TOOL: "Gene Ontology enrichment",
    variant_prioritization.PRIORITIZATION: "Directional LoA variant prioritization",
    variant_prioritization.ENRICHMENT: "COSMIC driver-gene enrichment",
    tf_target_enrichment.TOOL: "Transcription factor target enrichment",
    gwas_enrichment.TOOL: "GWAS association-locus enrichment",
    dna_variants.TOOL: "Native EpiZoo DNA variant effects",
    ccre_evolution.EXTRACT: "Joint cCRE identity embeddings",
    ccre_evolution.LANDSCAPE: "Cross-species cCRE regulatory landscape",
    ccre_evolution.MERGE: "Refined cCRE regulatory landscape",
    ccre_evolution.MACRO: "Macro-cCRE candidates",
    "call_scATAC_peaks": "Experimental accessible peaks",
    "run_motifmatchr": "Native sequence motif matches",
    representation.PROJECT: "Joint response UMAP",
    "evaluate_cell_predictions": "Cell prediction evaluation",
    representation.species_models.JOINT: "Initialized two-species EpiZooX model",
    representation.cross.COMPARE: "Cross-species cell embedding comparison",
    representation.cross.TRANSFER: "Cross-species cell label transfer",
    representation.species_models.INITIALIZE: "Initialized target-species EpiZooX model",
    representation.species_models.POSTTRAIN: "Target-species EpiZooX post-training result",
    representation.CLASSIFIER: "Supervised classifier checkpoint",
    representation.PREDICT: "Supervised cell type predictions",
    representation.DI: "Continuous reconstruction model",
    representation.IMPUTE: "Imputed accessibility",
    representation.EMBED: "Cell embeddings",
    representation.ko.SIMULATE: "Paired cCRE knockout effects",
    representation.ko.REFERENCE: "Continuous synthetic cell-state reference",
    representation.ko.SHIFT: "Reference-relative state changes",
    representation.ko.EVALUATE: "Experimental knockout comparison",
    representation.PT_TRAIN: "Genetic perturbation model",
    representation.PT_PREDICT: "Predicted genetic perturbation responses",
    representation.OSP_TRAIN: "OSP stimulation model",
    representation.OSP_PREDICT: "Predicted stimulated TF-IDF",
    representation.QDM: "Query mapped to the integrated RDI reference",
    representation.RDI: "Integrated reference and RDI model",
    representation.TRAIN: "Model training checkpoint",
    **{p.TOOL: "Native " + p.package + " function results" for p in (*_NATIVE_MATRIX_PACKAGES, *_NATIVE_TABLE_PACKAGES, _CICERO_CDS, _MONALISA, _ARCHR)},
    "subset_cells": "Selected cells",
    "summarize_cell_observations": "Metadata statistics",
    "split_cells": "Cell partition",
    "run_chromvar": "Native chromVAR function results",
    "compute_motif_accessibility": "Native motif-associated accessibility",
    "prepare_scatac_regulatory_sequences": "scATAC regions and exact genomic DNA",
    "generate_regulatory_sequences": "De novo synthetic regulatory DNA generation",
    "optimize_regulatory_sequences": "Constrained PBMC accessibility sequence optimization",
    "train_regulatory_sequence_model": "EpiZooSeq sequence model training",
    "predict_regulatory_sequences": "Regulatory DNA accessibility predictions",
    "evaluate_regulatory_predictions": "Matched accessibility prediction evaluation",
    sequence_attribution.TOOL: "Signed regulatory DNA attribution",
    regulatory_motifs.TOOL: "Regulatory motif similarity annotation",
    'inspect_scATAC_fragments': 'Bounded fragment structure inspection',

    "compute_scATAC_qc": "Observed-barcode scATAC QC",
    "build_scATAC_cell_by_ccre": "Cell-by-cCRE matrix",
    "adopt_scATAC_cell_by_ccre": "External cell-by-cCRE adoption",
    "build_scATAC_cell_by_features": "Fragment-derived regulatory-feature matrix",
    "adopt_scATAC_cell_by_features": "Neutral regulatory-feature matrix adoption",
    "annotate_scATAC_cell_types": "Hierarchical cell-type annotation",
    "select_scATAC_cells": "Explicit QC selection",
    "import_scATAC_fragments": "External fragment adoption",
    "prepare_scATAC_bam_fragments": "BAM fragment preparation",
    "prepare_scATAC_fragments": "Canonical FASTQ fragments",
    "inspect_scATAC": "Dataset inspection",



    "evaluate_cell_clustering": "Clustering evaluation",
    "transfer_cell_labels": "Cell-label transfer",
    "validate_scATAC_feature_space": "Regulatory feature space",
    "build_replicate_pseudobulk": "Replicate-aware pseudobulk",
    "run_replicate_differential_accessibility": (
        "Replicate-aware Differential Accessibility"
    ),
}

_FIELD_LABELS: Mapping[str, str] = {
    'structures': 'Stored AnnData structures',
    'obs_metadata': 'Observation metadata',
    'var_metadata': 'Feature metadata',
    'obs_relationships': 'Cell-aligned metadata comparisons',
    'subsets': 'Published subsets',
    **{key: key.replace("_", " ").capitalize() for key in observation_statistics.FACT_FIELDS},
    'n_lists': 'Submitted gene lists',
    'n_reported': 'Reported Metascape term-list records',
    "n_tests": "Requested comparisons",
    "n_valid_tests": "Valid comparisons in the BH family",
    "correction_scope": "Multiple-testing correction scope",
    "token_offset": "Embedding row offset",
    "embedding_dimensions": "Identity embedding dimensions",
    "n_original_cells": "Cells before filtering",
    "retained_proportion": "Retained proportion",
    "landscape_method": "Native clustering method",
    "pairing_method": "Native cosine pairing method",
    "evaluation": "Evaluation method",
    "runtime_seconds": "Execution time (seconds)",
    "preparation": "Model input preparation",
    "requested_iterations": "Requested training iterations",
    "executed_iterations": "Executed training iterations",
    "optimizer_updates": "Successful optimizer updates",
    "checkpoint_optimizer_updates": "Successful optimizer updates during checkpoint training",
    "model_type": "Model architecture",
    "cancer_column": "Observed cancer label field",
    "cancer_label": "Shared cancer context",
    "cancer_label_mapping": "Cancer label to embedding index",
    "cancer_label_counts": "Cells by cancer context",
    "parent_model_sha256": "Parent model publication SHA-256",
    "amp_skipped_updates": "Updates skipped by AMP",
    "method": "Scientific method",
    "function_name": "Native function",
    "population": "Selected fragment population",
    "window_policy": "Genomic extraction window policy",
    "n_sequences": "Sequence records",
    "motif_reference": "Motif reference collection",
    "n_conditions": "Model conditions",
    "score_examples": "Sequence scores (bounded preview)",
    "measurement": "Scientific measurement",
    "folds": "Released folds",
    "model_release": "Model release",
    "normalization": "Sequence normalization and padding",
    "model_state": "Model training state",
    "transfer_assessment": "Native mapping assessment and transfer decision",
    "parent_model_manifest_sha256": "Initialized parent model manifest",
    "parent_initialized_manifest_sha256": "Initialized parent model manifest",
    "annotation_manifest_sha256": "Native annotation SHA-256",
    **{k: k.replace('_', ' ').capitalize() for k in _FRAGMENT_INSPECTION_FIELDS},
    'software_versions': 'Scientific software versions',
    'method': 'Embedding method', 'representation': 'Embedding representation',
    'parameters': 'Applied method parameters', 'embedding_method': 'Embedding method',
    'embedding_parameters': 'Applied embedding parameters',
    "strategy": "Adaptation strategy",
    "profile_sha256": "Scientific profile SHA-256",
    "source_model_identity_sha256": "Source model bundle identity",
    "seam_bundle_identity_sha256": "SEAM bundle identity",
    "source_matrix_identity_sha256": "Training matrix identity",
    "optimizer_steps": "Applied optimizer steps",
    "amp_skipped_steps": "AMP-skipped attempts",
    "completed_step": "Completed trainer attempts",
    "purpose": "Execution purpose",
    "mapping_identity_sha256": "Mapping resources identity",
    **{k:k.replace("_", " ").capitalize() for k in _ANNOTATION_REPORT_FIELDS},
    **{k:k.replace("_", " ").capitalize() for k in _CELL_SELECTION_REPORT_FIELDS},
    **{k:k.replace("_", " ").capitalize() for k in (*_MATRIX_REPORT_FIELDS, *_ADOPTED_MATRIX_REPORT_FIELDS)},
    "n_observed_barcodes": "Observed namespace/barcode identities",
    "n_qc_fragment_records": "Primary nuclear QC fragment records",
    "tss_defined": "Barcodes with defined TSS enrichment",
    "tss_undefined": "Barcodes with zero TSS background",
    "science_profile_sha256": "Frozen QC science SHA-256",
    "qc_resource_identity_sha256": "QC reference identity SHA-256",
    "resource_qualification": "QC resource qualification",
    "tss_method": "Agent TSS incidence method",
    "producer_authority": "Fresh fragment producer verification basis",
    "qc_summary": "Exact bounded QC summaries",
    "source_bam_sha256": "Full source BAM SHA-256",
    "n_templates": "Complete source templates",
    "eligible_pairs": "Eligible source read pairs",
    "n_decoded_records": "Decoded BAM records",
    "exclusion_accounting": "Excluded templates by first failure",
    "mapq_policy": "Agent BAM MAPQ policy",
    "tn5_policy": "Agent BAM Tn5 policy",
    "bam_transformation_verification": "BAM transformation verification",
    "output_verification": "Output integrity",
    "source_history": "Explicit source-history declarations",
    "route": "Source route",
    "source_profile": "Declared source semantic profile",
    "source_encoding": "Source physical encoding",
    "reference_identity_sha256": "Reference identity SHA-256",
    "namespace": "Processing namespace",
    "source_record_count": "Source fragment records",
    "n_distinct_fragment_barcodes": "Distinct observed fragment barcodes",
    "strand_mode": "Strand presence",
    "source_selection": "Declared source export coverage",
    "source_index_supplied": "Explicit source TBI supplied",
    "transformation_policy": "Adoption transformation policy",
    "source_content_verification": "Source content verification",
    "conservation_verification": "Exact record conservation",
    "producer_history": "Historical processing verification",
    "assembly": "Target assembly",
    "n_libraries": "Processing libraries",
    "n_fragment_records": "Canonical fragment records",
    "total_support": "Total exact support",
    "backend_policy": "Backend policy",
    "upstream_version": "Chromap upstream version",
    "upstream_commit": "Chromap upstream commit",
    "contract_version": "Fragment contract",
    "support_definition": "Support definition",
    "library_summary": "Library summary",
    "n_libraries_omitted_from_summary": "Libraries omitted from summary",
    "input_kind": "Raw input kind",
    "readiness": "Preprocessing readiness",
    "input_path": "Input path",
    "n_cells": "Cells",
    "n_variants": "Input variants",
    "n_matches": "Variant–cCRE matches",
    "n_evaluated": "Evaluated mutation–cCRE effects",
    "n_high_impact": "High-impact mutation–cCRE effects",
    "n_unscored": "Unscored variants",
    "n_features": "Features",
    "n_classes": "Classifier classes",
    "x_storage_type": "Matrix storage type",
    "x_is_sparse": "Sparse matrix",
    "x_dtype": "Matrix dtype",
    "nnz": "Nonzero entries",
    "density": "Matrix density",
    "embedding_dim": "Embedding dimensions",
    "embedding_dtype": "Embedding dtype",
    "species": "Species",
    "backend": "Backend",
    "checkpoint_path": "Checkpoint path",
    "device": "Device",
    "finite": "Finite values verified",
    "cell_order_preserved": "Cell order preserved",
    "n_neighbors": "Neighbors",
    "metric": "Distance metric",
    "neighbors_method": "Neighbor-connectivity method",
    "transformer": "Neighbor transformer",
    "random_seed": "Random seed",
    "connectivities_nnz": "Connectivity nonzero entries",
    "distances_nnz": "Distance nonzero entries",
    "n_clusters": "Clusters",
    "cluster_key": "Cluster key",
    "algorithm": "Algorithm",
    "resolution": "Resolution",
    "n_components": "UMAP dimensions",
    "umap_key": "UMAP key",
    "clustering_present": "Native clustering present",
    "coordinate_dtype": "Coordinate dtype",
    "min_dist": "UMAP min_dist",
    "spread": "UMAP spread",
    "n_reference_classes": "Reference classes",
    "n_predicted_clusters": "Predicted clusters",
    "nmi": "NMI",
    "ari": "ARI",
    "ami": "AMI",
    "homogeneity": "Homogeneity",
    "average_method": "Metric averaging",
    "metric_backend": "Metric backend",
    "reference_label_key": "Reference label key",
    "n_reference_cells": "Reference cells",
    "n_query_cells": "Query cells",
    "assigned_count": "Assigned cells",
    "unassigned_count": "Unassigned cells",
    "assignment_rate": "Assignment rate",
    "voting_method": "Voting method",
    "min_confidence": "Minimum confidence",
    "species_compatible": "Species compatibility verified",
    "checkpoint_compatible": "Checkpoint compatibility verified",
    "annotation_sha256": "Annotation SHA-256",
    "matrix_source": "Regulatory matrix source",
    "layer_key": "Regulatory matrix layer",
    "matrix_semantics": "Regulatory matrix semantics",
    "semantics_assertion_source": "Matrix-semantics assertion source",
    "pseudobulk_eligible": "Pseudobulk eligible",
    "genome_assembly": "Genome assembly",
    "coordinate_source": "Coordinate source",
    "coordinate_system": "Coordinate system",
    "source_dtype": "Source matrix dtype",
    "source_sparse_format": "Source sparse format",
    "feature_space_identity_sha256": "Feature-space identity SHA-256",
    "n_pseudobulks": "Pseudobulk units",
    "n_groups": "Groups",
    "n_replicates": "Biological replicates",
    "n_conditions": "Conditions",
    "minimum_cells_per_pseudobulk": "Minimum cells per pseudobulk",
    "maximum_cells_per_pseudobulk": "Maximum cells per pseudobulk",
    "matrix_nnz": "Pseudobulk nonzero entries",
    "total_sum": "Total pseudobulk sum",
    "output_value_semantics": "Pseudobulk value semantics",
    "aggregation_method": "Aggregation method",
    "output_dtype": "Output matrix dtype",
    "group_source": "Group source",
    "group_key": "Group metadata key",
    "replicate_key": "Replicate metadata key",
    "condition_key": "Condition metadata key",
    "covariate_keys": "Covariate metadata keys",
    "all_cells_accounted_for": "All cells accounted for",
    "feature_order_preserved": "Feature order preserved",
    "pseudobulk_sha256": "Pseudobulk SHA-256",
    "group_value": "Selected biological group",
    "numerator_condition": "Numerator condition",
    "denominator_condition": "Denominator condition",
    "positive_logfc_meaning": "Positive logFC direction",
    "design_type": "Replicate design",
    "covariates": "Additive covariates",
    "n_samples": "Included pseudobulk samples",
    "n_numerator_replicates": "Numerator replicates",
    "n_denominator_replicates": "Denominator replicates",
    "design_rank": "Design rank",
    "residual_degrees_of_freedom": "Residual degrees of freedom",
    "warning_codes": "Scientific warning codes",
    "n_warnings": "Scientific warning count",
    "n_input_features": "Input features",
    "n_tested_features": "Tested features",
    "n_filtered_features": "Filtered features",
    "filtering_method": "Filtering method",
    "filter_configuration": "Filtering configuration",
    "normalization_method": "Normalization method",
    "normalization_configuration": "Normalization configuration",
    "ql_configuration": "Quasi-likelihood configuration",
    "backend_pipeline": "Statistical backend pipeline",
    "r_version": "R version",
    "bioconductor_version": "Bioconductor version",
    "edger_version": "edgeR version",
    "package_versions": "Pinned package versions",
    "preparation_sha256": "Preparation SHA-256",
    "result_sha256": "Statistical result SHA-256",
    "analysis_sha256": "Analysis identity SHA-256",
    "da_sha256": "DA artifact SHA-256",
    "production_r_script_sha256": "Production R script SHA-256",
    "verifier_r_script_sha256": "Independent verifier R script SHA-256",
}

_SECTION_SPECS: tuple[tuple[str, str, frozenset[str]], ...] = (
    ("ccre_evolution", "Regulatory element evolution", frozenset(ccre_evolution.OWNERS)),
    ("motif_enrichment", "Motif discovery and enrichment", frozenset((motif_enrichment.TOOL,))),
    ("gene_ontology", "Gene Ontology enrichment", frozenset((go_enrichment.TOOL,))),
    ("variant_prioritization", "Directional LoA variant prioritization", frozenset((variant_prioritization.PRIORITIZATION,))),
    ("driver_gene_enrichment", "COSMIC driver-gene enrichment", frozenset((variant_prioritization.ENRICHMENT,))),
    ("dna_variant_effects", "Native EpiZoo DNA variant effects", frozenset((dna_variants.TOOL,))),
    ("tf_target_enrichment", "Transcription factor target enrichment", frozenset((tf_target_enrichment.TOOL,))),
    ("gwas_enrichment", "GWAS association-locus enrichment", frozenset((gwas_enrichment.TOOL,))),
    ("cell_representation", "Cell representation learning", frozenset((*representation.OWNERS, "evaluate_cell_predictions"))),
    ("native_functions", "Native function results", frozenset(p.TOOL for p in (*_NATIVE_MATRIX_PACKAGES, *_NATIVE_TABLE_PACKAGES, _CICERO_CDS, _MONALISA, _ARCHR))),
    ("scatac_peaks", "Experimental accessible peaks", frozenset({"call_scATAC_peaks"})),
    ("native_chromvar_statistics", "Native chromVAR function results", frozenset({"run_chromvar"})),
    ("native_motif_matches", "Native sequence motif matches", frozenset({"run_motifmatchr"})),
    ("motif_accessibility", "Motif-associated accessibility", frozenset({"compute_motif_accessibility"})),
    ("regulatory_sequence", "Regulatory sequence analysis and design", frozenset({"predict_regulatory_sequences", "evaluate_regulatory_predictions", "train_regulatory_sequence_model", "optimize_regulatory_sequences", "generate_regulatory_sequences", "prepare_scatac_regulatory_sequences", sequence_attribution.TOOL, regulatory_motifs.TOOL})),
    ("fragment_features", "Fragment-derived regulatory-feature matrix", frozenset({"build_scATAC_cell_by_features"})),
    ("primary_cell_type_annotation", "Hierarchical cell-type annotation", frozenset({"annotate_scATAC_cell_types"})),
    ("bam_fragments", "BAM Fragment Preparation", frozenset({"prepare_scATAC_bam_fragments"})),
    ("cell_subsetting", "Cell subsetting", frozenset({cell_subsetting.TOOL})),
    ("cell_partition", "Cell partition", frozenset({cell_partition.TOOL})),
    ("observation_statistics", "Metadata statistics", frozenset({observation_statistics.TOOL})),
    ("cell_selection", "Explicit QC selection", frozenset({"select_scATAC_cells"})),
    ("neutral_adoption", "External regulatory-feature matrix", frozenset({"adopt_scATAC_cell_by_features"})),
    ("external_cell_by_ccre", "External cell-by-cCRE adoption", frozenset({"adopt_scATAC_cell_by_ccre"})),
    ("cell_by_ccre", "Cell-by-cCRE matrix", frozenset({"build_scATAC_cell_by_ccre"})),
    ("barcode_qc", "Observed-barcode QC", frozenset({"compute_scATAC_qc"})),
    ("external_fragments", "External Fragment Adoption", frozenset({"import_scATAC_fragments"})),
    ("scatac_fragments", "Raw scATAC Preprocessing", frozenset({"prepare_scATAC_fragments"})),
    ('fragment_structure', 'Bounded fragment structure', frozenset({'inspect_scATAC_fragments'})),
    ("dataset", "Dataset", frozenset({"inspect_scATAC"})),
    (
        "clustering_evaluation",
        "Clustering Evaluation",
        frozenset({"evaluate_cell_clustering"}),
    ),
    (
        "cell_annotation",
        "Cell Annotation",
        frozenset({"transfer_cell_labels"}),
    ),
    (
        "regulatory_feature_space",
        "Regulatory Feature Space",
        frozenset({"validate_scATAC_feature_space"}),
    ),
    (
        "replicate_pseudobulk",
        "Replicate-aware Pseudobulk",
        frozenset({"build_replicate_pseudobulk"}),
    ),
    (
        "replicate_differential_accessibility",
        "Replicate-aware Differential Accessibility",
        frozenset({"run_replicate_differential_accessibility"}),
    ),
)

_METHOD_FIELDS: Mapping[str, tuple[str, ...]] = {
    ccre_evolution.EXTRACT: ('token_offset', 'embedding_dimensions'),
    ccre_evolution.LANDSCAPE: ('landscape_method',),
    ccre_evolution.MERGE: ('landscape_method',),
    ccre_evolution.MACRO: ('pairing_method',),
    motif_enrichment.TOOL: (),
    go_enrichment.TOOL: ('correction_scope',),
    tf_target_enrichment.TOOL: ('n_lists', 'n_reported'),
    gwas_enrichment.TOOL: ('n_tests', 'n_valid_tests'),
    **{name: ('n_evaluated', 'n_high_impact', 'n_tests') for name in variant_prioritization.OWNERS},
    dna_variants.TOOL: ('n_variants', 'n_matches', 'n_unscored', 'n_cells'),
    "evaluate_cell_predictions": ("evaluation",),
    "call_scATAC_peaks": ("population", "limitations"),
    **{tool: ('method','species') for tool in representation.OWNERS},
    "subset_cells": ("function_name", "parameters", "limitations"),
    "summarize_cell_observations": ("parameters", "n_groups", "statistics", "limitations"),
    "split_cells": ("n_cells", "n_features", "subsets", "parameters", "limitations"),
    **{p.TOOL: ("function_name", "measurement", "limitations") for p in (*_NATIVE_MATRIX_PACKAGES, *_NATIVE_TABLE_PACKAGES, _CICERO_CDS, _MONALISA, _ARCHR)},
    "run_chromvar": ("function_name", "measurement", "limitations"),
    "run_motifmatchr": ("function_name", "measurement", "limitations"),
    "compute_motif_accessibility": ("method", "measurement", "limitations"),
    "prepare_scatac_regulatory_sequences": ("selection_method", "window_policy", "limitations"),
    "generate_regulatory_sequences": ("model_release", "limitations"),
    "optimize_regulatory_sequences": ("measurement", "model_release", "limitations"),
    "train_regulatory_sequence_model": ("measurement",),
    "predict_regulatory_sequences": ("measurement", "folds", "model_release", "normalization"),
    "evaluate_regulatory_predictions": ("measurement", "limitations"),
    sequence_attribution.TOOL: ("measurement",),
    regulatory_motifs.TOOL: ("motif_reference",),
    'inspect_scATAC_fragments': ('record_limit', 'reached_eof', 'index_status', 'limitations'),

    "annotate_scATAC_cell_types": ("maximum_levels",),
    "adopt_scATAC_cell_by_features": ("matrix_semantics", "reference_identity_sha256"),
    "adopt_scATAC_cell_by_ccre": ("matrix_semantics","matrix_profile_id","matrix_profile_sha256","source_sha256","reference_identity_sha256"),
    "build_scATAC_cell_by_features": ("matrix_semantics","matrix_profile_id","matrix_profile_sha256","upstream_identities"),
    "build_scATAC_cell_by_ccre": ("matrix_semantics","matrix_profile_id","matrix_profile_sha256","upstream_identities"),
    "select_scATAC_cells": ("selection_method","cell_call_method","cell_call_state","resource_qualification","qc_identity_sha256","selection_profile_sha256"),
    "compute_scATAC_qc": ("tss_method","science_profile_sha256","qc_resource_identity_sha256","resource_qualification","contract_version"),
    "prepare_scATAC_bam_fragments": ("source_profile", "mapq_policy", "tn5_policy", "source_history", "contract_version"),
    "import_scATAC_fragments": ("source_profile", "source_encoding", "source_selection", "transformation_policy", "contract_version"),
    "prepare_scATAC_fragments": ("input_kind", "backend_policy", "upstream_version", "upstream_commit", "contract_version"),
    "inspect_scATAC": ("x_storage_type", "x_is_sparse", "x_dtype", "structures", "obs_metadata", "var_metadata"),



    "evaluate_cell_clustering": ("average_method", "metric_backend"),
    "transfer_cell_labels": (
        "n_neighbors",
        "metric",
        "voting_method",
        "min_confidence",
    ),
    "validate_scATAC_feature_space": (
        "matrix_source",
        "layer_key",
        "matrix_semantics",
        "semantics_assertion_source",
        "species",
        "genome_assembly",
        "coordinate_source",
        "coordinate_system",
        "source_sparse_format",
    ),
    "build_replicate_pseudobulk": (
        "aggregation_method",
        "output_dtype",
        "output_value_semantics",
        "group_source",
        "group_key",
        "replicate_key",
        "condition_key",
        "covariate_keys",
    ),
    "run_replicate_differential_accessibility": (
        "group_value",
        "condition_key",
        "numerator_condition",
        "denominator_condition",
        "positive_logfc_meaning",
        "design_type",
        "covariates",
        "filtering_method",
        "filter_configuration",
        "normalization_method",
        "normalization_configuration",
        "ql_configuration",
        "backend_pipeline",
        "r_version",
        "bioconductor_version",
        "edger_version",
        "package_versions",
    ),
}


def report_fact_fields(tool_name, raw_facts):
    """Reviewed, version-aware fact order shared by reports and bounded answers.

    Missing required facts still fail at the report consumer. Historical facts
    gain no new meaning; optional extensions are selected by their recorded keys.
    """
    fields = _REPORT_FIELDS.get(tool_name, ())
    if tool_name == 'inspect_scATAC':
        fields += tuple(field for field in ('structures', 'obs_metadata', 'var_metadata', 'obs_relationships')
                        if field in raw_facts)
    if tool_name == 'predict_regulatory_sequences' and raw_facts.get('model_family') == 'EpiZooSeq':
        fields = ('n_sequences', 'n_conditions', 'conditions', 'measurement', 'score_min', 'score_max',
                  *_EPI_SEQUENCE_FACTS, *(key for key in _EPI_TRACK_FACTS if key in raw_facts), 'limitations')
    if tool_name == 'evaluate_regulatory_predictions' and 'evaluation_level' in raw_facts:
        fields = (*fields, 'evaluation_level')
    if tool_name in representation.OWNERS:
        fields = (*fields, *(k for k in ('assembly', 'preparation', 'model_state', 'checkpoint_optimizer_updates', 'embedding_dim',
                                         'requested_iterations', 'executed_iterations', 'optimizer_updates', 'amp_skipped_updates', 'classifier_optimizer_updates', 'classifier_amp_skipped_updates', 'integration_metrics', 'mapping_metrics','model_species','transfer_results','representations', 'study_metrics', 'strategy','n_features','n_classes','mapped_features','mapped_fraction','unique_reference_features','lifted_targets','selected_overlap_bp_median','vocabulary_origin','df_source','df_corpus_cells','token_selection','cells_without_informative_tokens') if k in raw_facts))
        fields += tuple(key for key in ('model_type', 'cancer_column', 'cancer_label', 'cancer_label_mapping',
                                        'cancer_label_counts', 'parent_model_sha256') if key in raw_facts)
    if tool_name in (representation.PT_TRAIN, representation.PT_PREDICT):
        fields += tuple(key for key in ('graph_gene_count', 'supervised', 'held_out', 'training_cells', 'training_rows', 'conditioned_rows',
            'supervised_neighbors', 'target_genes', 'query_controls', 'predicted_cells', 'decoder_features',
            'training_contexts', 'query_contexts', 'measurement') if key in raw_facts and key not in fields)
    if tool_name == 'annotate_scATAC_cell_types' and 'native_methods' in raw_facts:
        from .annotation import METHOD_FIELDS
        fields = (*fields, *(key for key in METHOD_FIELDS if key in raw_facts))
    if tool_name == 'run_macs3' and 'result_files' in raw_facts:
        fields = (*fields, 'result_files')
    if tool_name == 'run_motifmatchr' and 'n_positions' in raw_facts:
        fields = (*fields, 'n_positions')
    return fields


def _project_artifact_integrity(payload: Mapping[str, object]) -> tuple[_ArtifactIntegrity, ...]:
    raw_artifacts = payload.get("artifacts")
    if not isinstance(raw_artifacts, list):
        raise AnalysisReportError(
            "REPORT_SOURCE_EVIDENCE_INVALID",
            "Verified evidence lacks artifact provenance.",
        )
    projected: list[_ArtifactIntegrity] = []
    for raw in raw_artifacts:
        if not isinstance(raw, Mapping):
            raise AnalysisReportError(
                "REPORT_SOURCE_EVIDENCE_INVALID",
                "Verified evidence has invalid artifact provenance.",
            )
        integrity = raw.get("integrity")
        if not isinstance(integrity, Mapping):
            raise AnalysisReportError(
                "REPORT_SOURCE_EVIDENCE_INVALID",
                "Verified evidence has invalid artifact integrity metadata.",
            )
        authoritative = integrity.get("authoritative_digest")
        basis = integrity.get("verification_basis")
        if (
            not isinstance(raw.get("producing_step_id"), str)
            or not isinstance(raw.get("tool_name"), str)
            or not isinstance(raw.get("artifact_kind"), str)
            or (authoritative is not None and not isinstance(authoritative, Mapping))
            or not isinstance(basis, list)
            or not all(isinstance(value, str) and value for value in basis)
        ):
            raise AnalysisReportError(
                "REPORT_SOURCE_EVIDENCE_INVALID",
                "Verified evidence has invalid artifact integrity metadata.",
            )
        plain_authoritative = (
            None if authoritative is None else _plain_json(authoritative)
        )
        if plain_authoritative is not None and not isinstance(
            plain_authoritative, Mapping
        ):
            raise AnalysisReportError(
                "REPORT_SOURCE_EVIDENCE_INVALID",
                "Verified evidence has invalid authoritative digest metadata.",
            )
        projected.append(
            _ArtifactIntegrity(
                producing_step_id=str(raw["producing_step_id"]),
                tool_name=str(raw["tool_name"]),
                artifact_kind=str(raw["artifact_kind"]),
                authoritative_digest=plain_authoritative,
                verification_basis=tuple(basis),
                raw_manifest_path=(
                    str(raw["artifact_path"])
                    if raw["artifact_kind"] == "scatac_fragments_manifest_json" else None
                ),
            )
        )
    return tuple(projected)


def _project_report(
    evidence: _EvidenceSnapshot,
    visualization: _VisualizationSnapshot | None,
) -> _ReportProjection:
    workflow = evidence.payload.get("workflow")
    raw_steps = evidence.payload.get("steps")
    if (
        not isinstance(workflow, Mapping)
        or not isinstance(workflow.get("ordered_steps"), list)
        or not isinstance(raw_steps, list)
    ):
        raise AnalysisReportError(
            "REPORT_SOURCE_EVIDENCE_INVALID",
            "Verified evidence lacks its ordered workflow projection.",
        )
    by_id: dict[str, Mapping[str, object]] = {}
    for raw in raw_steps:
        if not isinstance(raw, Mapping) or not isinstance(raw.get("step_id"), str):
            raise AnalysisReportError(
                "REPORT_SOURCE_EVIDENCE_INVALID",
                "Verified evidence has invalid step facts.",
            )
        step_id = str(raw["step_id"])
        if step_id in by_id:
            raise AnalysisReportError(
                "REPORT_SOURCE_EVIDENCE_INVALID",
                "Verified evidence has duplicate step facts.",
            )
        by_id[step_id] = raw

    facts: list[_Fact] = []
    steps: list[_StepFacts] = []
    for ordered in workflow["ordered_steps"]:
        if not isinstance(ordered, Mapping):
            raise AnalysisReportError(
                "REPORT_SOURCE_EVIDENCE_INVALID",
                "Verified evidence has invalid workflow metadata.",
            )
        step_id = ordered.get("step_id")
        tool_name = ordered.get("tool_name")
        if not isinstance(step_id, str) or not isinstance(tool_name, str):
            raise AnalysisReportError(
                "REPORT_SOURCE_EVIDENCE_INVALID",
                "Verified evidence has invalid workflow identity.",
            )
        fields = _REPORT_FIELDS.get(tool_name)
        if fields is None:
            raise AnalysisReportError(
                "REPORT_NO_REPORTABLE_CONTENT",
                "Report schema v1 does not support a source scientific tool.",
            )
        raw_step = by_id.get(step_id)
        if raw_step is None or raw_step.get("tool_name") != tool_name:
            raise AnalysisReportError(
                "REPORT_SOURCE_EVIDENCE_INVALID",
                "Verified workflow and step facts disagree.",
            )
        raw_facts = raw_step.get("facts")
        if not isinstance(raw_facts, Mapping):
            raise AnalysisReportError(
                "REPORT_SOURCE_EVIDENCE_INVALID",
                "Verified evidence lacks reportable step facts.",
            )
        step_facts: list[_Fact] = []
        fields = report_fact_fields(tool_name, raw_facts)
        for field in fields:
            if field not in raw_facts:
                raise AnalysisReportError(
                    "REPORT_SOURCE_EVIDENCE_INVALID",
                    "Verified evidence lacks a required report fact.",
                )
            fact = _Fact(
                fact_id=f"F{len(facts) + 1:04d}",
                source_step_id=step_id,
                tool_name=tool_name,
                field=field,
                value=_plain_json(raw_facts[field]),
            )
            facts.append(fact)
            step_facts.append(fact)
        steps.append(_StepFacts(step_id, tool_name, tuple(step_facts)))
    if not steps:
        raise AnalysisReportError(
            "REPORT_NO_REPORTABLE_CONTENT",
            "Verified evidence contains no reportable workflow steps.",
        )

    sections: list[_Section] = [
        _Section(
            "analysis_summary",
            "Analysis Summary",
            tuple(step.step_id for step in steps),
            tuple(fact.fact_id for fact in facts),
            tuple(
                figure.figure_id for figure in visualization.figures
            ) if visualization is not None else (),
        )
    ]
    for section_id, title, tools in _SECTION_SPECS:
        included = tuple(step for step in steps if step.tool_name in tools)
        if included:
            sections.append(
                _Section(
                    section_id,
                    title,
                    tuple(step.step_id for step in included),
                    tuple(fact.fact_id for step in included for fact in step.facts),
                )
            )
    if visualization is not None:
        sections.append(
            _Section(
                "figures",
                "Figures",
                tuple(
                    step_id
                    for figure in visualization.figures
                    for step_id in figure.source_step_ids
                ),
                tuple(
                    fact.fact_id
                    for fact in facts
                    if any(
                        fact.source_step_id in figure.source_step_ids
                        for figure in visualization.figures
                    )
                ),
                tuple(figure.figure_id for figure in visualization.figures),
            )
        )
    method_ids = tuple(
        fact.fact_id
        for step in steps
        for fact in step.facts
        if fact.field in _METHOD_FIELDS[step.tool_name]
    )
    sections.append(
        _Section(
            "methods",
            "Methods / Analysis Parameters",
            tuple(step.step_id for step in steps),
            method_ids,
        )
    )
    sections.append(
        _Section(
            "provenance",
            "Provenance and Reproducibility",
            tuple(step.step_id for step in steps),
            tuple(fact.fact_id for fact in facts),
            tuple(
                figure.figure_id for figure in visualization.figures
            ) if visualization is not None else (),
        )
    )
    return _ReportProjection(
        steps=tuple(steps),
        facts=tuple(facts),
        sections=tuple(sections),
        artifact_integrity=_project_artifact_integrity(evidence.payload),
    )


def _inline_code(value: object) -> str:
    serialized = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    maximum = 0
    current = 0
    for character in serialized:
        if character == "`":
            current += 1
            maximum = max(maximum, current)
        else:
            current = 0
    fence = "`" * (maximum + 1)
    return f"{fence} {serialized} {fence}"


def _fact_ids_line(facts: Sequence[_Fact]) -> str:
    return "Evidence facts: " + ", ".join(_inline_code(fact.fact_id) for fact in facts) + "."


def _annotation_table(headers, rows, *, unavailable='Undefined / unavailable'):
    def cell(value):
        if value is None:
            return unavailable
        if isinstance(value, float):
            return f'{value:.6g}'
        return str(value).replace('|', '\\|').replace('\n', ' ')
    return [' | '.join(headers), ' | '.join('---' for _ in headers),
        *[' | '.join(cell(v) for v in row) for row in rows], '']


def annotation_display_label(value, language):
    """Readable labels for the Web projection of recorded annotation categories."""
    labels = {
        'Fine': ('Fine identity', '细粒度身份'),
        'Broad': ('Broad identity', '上位身份'),
        'Unknown': ('Unresolved identity', '身份未决'),
        'assigned': ('Assigned', '已注释'),
        'ambiguous': ('Ambiguous', '存在歧义'),
        'unresolved': ('Unresolved', '未决'),
        'insufficient_evidence': ('Insufficient evidence', '证据不足'),
        'unassigned': ('Unassigned', '未分配'),
        'no_scoreable_candidate': ('No scoreable candidate', '无可评分候选'),
        'non_positive_maximum': ('Maximum score was non-positive', '最高分未超过零'),
        'unresolved_leading_tie': ('Unresolved tie at the highest score', '最高分并列，身份未决'),
        'no_qualifying_competitor': ('No qualifying competitor', '无符合条件的竞争候选'),
        'incomparable_tied_proposals': ('Incomparable tied parent candidates', '并列的上位身份候选不可比较'),
        'broadened': ('Broader identity assigned', '采用上位身份'),
        'native_unassigned': ('No native group assigned', '原生聚类未分配'),
        'maximum_levels': ('Maximum depth reached', '已达最大层级'),
        'peak_space_unavailable': ('Peak matrix unavailable', '峰矩阵不可用'),
        'no_candidate_subdivision': ('No candidate subdivision', '无候选细分'),
        'no_supported_subdivision': ('No supported subdivision', '细分证据不足'),
        'partial_supported_subdivision': ('Partially supported subdivision', '部分细分获得支持'),
        'supported_subdivision': ('Supported subdivision', '细分获得支持'),
        'observed': ('Observed in this group', '本群观测'),
        'same_identity': ('Same identity as parent', '与父级一致'),
        'inherited': ('Inherited from parent', '继承父级'),
        'supported_refinement': ('Supported refinement', '已支持的细化'),
        'parent_child_conflict': ('Parent–child conflict; parent retained for review', '父子身份冲突，保留父级供复核'),
    }
    label = labels.get(value)
    return label[language == 'zh'] if language and label else value


def render_annotation_facts(facts, *, technical=False, language=None):
    """Recorded hierarchy facts; no scientific work or biological certainty."""
    from agent.schemas.orchestration import _serialize
    facts = _serialize(facts)
    def words(en, zh, *, legacy=None):
        return zh if language == 'zh' else legacy if language is None and legacy is not None else en

    def table(headers, rows):
        return _annotation_table(headers, rows, unavailable=words('Undefined / unavailable', '未定义或不可用'))

    def label(value):
        return annotation_display_label(value, language)

    lines = ['### ' + words('Hierarchical cell-type annotation', '层级细胞类型注释'), '',
        words('Group identities and their evidence are recorded in annotations.json. ',
              '各群身份及其证据记录在 annotations.json 中。',
              legacy='当前群的身份及其证据记录在 annotations.json。 ') +
        words('`cell_type_final` may be inherited from an ancestor; `annotation_status` records current-round evidence. '
        'Inherited labels are not independent confident subtype assignments. Branch and cluster IDs identify '
        'computational populations, not biological truth.',
        '`cell_type_final` 可继承自祖先分支，`annotation_status` 记录本轮证据。'
        '继承的标签缺少独立的亚型判定证据。分支与聚类编号标识计算所得群体。'), '']
    lines += table(words(['Population', 'Count'], ['统计项', '数量']), [
        (words('Analyzed cells', '分析细胞'), facts.get('n_cells')),
        (words('Levels reached', '达到层级'), facts.get('levels_reached')),
        (words('Branches', '分支'), facts.get('n_branches')),
        (words('Terminal populations', '终末群体'), facts.get('terminal_populations'))])
    rows = facts.get('population_summary', [])
    if any(row['status'] in ('Fine','Broad','Unknown') for row in rows):
        historical = '本次采用 ScType 三库 V2。Fine 表示在已测对手中获得鉴别证据，Broad 表示证据支持的上位身份，Unknown 表示本群身份未决。子群独立观测、继承及冲突分别保留。'
        lines += [words('This analysis used ScType three-database V2. Fine identities have discriminating evidence against tested alternatives. '
                        'Broad identities have evidence for a higher-level identity. Unknown means the identity remains unresolved. '
                        'Independent child observations, inheritance and conflicts are recorded.',
                        '本次采用 ScType 三库 V2。细粒度身份在已测对手中获得鉴别证据，上位身份获得相应层级的证据，身份未决表示本群尚不能判定。子群独立观测、继承及冲突均有记录。',
                        legacy=historical), '']
    lines += table(words(['Status', 'Terminal populations', 'Cells'], ['状态', '终末群体数', '细胞数']),
        [(label(r['status']), r['populations'], r['cells']) for r in rows])
    lines += ['', words('Gene Activity describes accessibility at gene regions.', 'Gene Activity 表征基因区域的可及性。'),
        (words('S0-M4 and D3 produce computational identities. Q3 is within-data sibling support.',
               'S0-M4 与 D3 给出计算推断的身份。Q3 衡量同一数据内同父分支的支持度。')
         if facts.get('marker_reference_sha256') else
         words('The accepted historical method used marker and differential peak evidence.',
               '已验收的历史方法使用标志基因与差异峰证据。')),
        words('The complete hierarchical H5AD and evidence are available in Downloads & reports. '
              'Figures reuse qualified accepted UMAP coordinates when available; no global UMAP is refitted.',
              '下载区提供完整的层级注释 H5AD 和证据。如有符合条件且已验收的 UMAP 坐标，图中沿用这些坐标。')]
    reference = facts.get('identity_reference', {})
    if reference.get('tissue'):
        tissue = _inline_code(reference['tissue'])
        lines.append(words(f'Marker tissue scope {tissue}.', f'Marker 组织范围 {tissue}。'))
    construction = facts.get('interpretation_parameters', {}).get('measurement', {})
    if isinstance(construction, Mapping) and construction.get('method') == 'snapatac2.pp.make_gene_matrix':
        use_x = construction.get('effective_parameters', {}).get('use_x')
        if type(use_x) is bool:
            lines.append(words('Gene Activity used peak counts (GA-X, `use_x=True`).',
                               'Gene Activity 使用峰计数（GA-X，`use_x=True`）。') if use_x else
                         words('Gene Activity used native fragments (GA-F, `use_x=False`).',
                               'Gene Activity 使用原生片段（GA-F，`use_x=False`）。'))
            if technical and construction.get('source_sha256'):
                lines.append('Gene Activity source SHA-256 ' + _inline_code(construction['source_sha256']) + '.')
    residual = facts.get('residual_inheritance')
    if residual is not None:
        lines += ['', words(f"After partial subdivision, {residual['cells']} cells kept their parent identity. "
                  f"The residual population count was {residual['populations']}. "
                  'Retained children have independently scored identities.',
                  f"部分细分后，{residual['cells']} 个细胞保留父级身份，涉及 {residual['populations']} 个剩余群体。保留子群的身份分别评分。"), '']
    else:
        inherited = facts.get('inherited_label_cells', 0)
        lines += ['', words(f'Final annotation view. Inherited ancestor labels: {inherited} cells.',
                            f'最终注释中，{inherited} 个细胞继承了祖先标签。'), '']
    if facts.get('branch_summary'):
        branches = facts['branch_summary'][:10]
        if all('reportable' in r for r in branches):
            relations = dict(observed='本群观测', same_identity='与父级一致', inherited='继承父级',
                supported_refinement='已支持的细化', parent_child_conflict='父子冲突，保留父级供复核', unresolved='身份未决')
            headers = ['分支', '层级', '细胞数', '本群观测', '观测状态', '可报告身份', '父子关系', '停止原因']
            unassigned = words('(unassigned)', '未定', legacy='未定')
            lines += table(words(['Branch prefix', 'Level', 'Cells', 'Current observation', 'Evidence status',
                                  'Reportable identity', 'Parent–child relation', 'Stopping reason'],
                                 headers, legacy=headers),
                [(r['branch_id'][:16], r['level'], r['n_cells'], r.get('label') or unassigned,
                  label(r['observed_resolution']), r['reportable']['label'] or unassigned,
                  (label(r['reportable']['relation']) if language else relations[r['reportable']['relation']]),
                  label(r['stopping_reason'])) for r in branches])
        else:
            lines += table(words(['Branch prefix', 'Level', 'Cells', 'Current-round label', 'Evidence status', 'Stopping outcome'],
                                 ['分支前缀', '层级', '细胞数', '本轮标签', '证据状态', '停止原因']),
                [(r['branch_id'][:16],r['level'],r['n_cells'],r.get('label') or words('(unassigned)', '未分配'),
                  label(r['status']), label(r['stopping_reason']))
                 for r in branches])
        omitted = max(0, facts.get('n_branches',0)-len(branches))
        lines += [words(f'{omitted} additional branch records omitted from this summary; see the complete hierarchy.',
                        f'摘要省略 {omitted} 条分支记录，详见完整层级文件。'), '']
    if not technical:
        return '\n'.join(lines)
    lines += ['', '#### Recorded methods and provenance', '',
        'Maximum level budget: ' + _inline_code(facts.get('maximum_levels')) + '.',
        'Initial grouping: ' + _inline_code(facts.get('initial_grouping')) + '.',
        'Interpretation parameters: ' + _inline_code(facts.get('interpretation_parameters')) + '.',
        'Identity reference: ' + _inline_code(facts.get('identity_reference', facts.get('cellmarker_identity'))) + '.', '']
    if facts.get('marker_reference_sha256'):
        lines.append('Marker database SHA-256 ' + _inline_code(facts['marker_reference_sha256']) + '.')
    for operation in facts.get('native_methods', ()):
        lines += ['- ' + _inline_code(operation['branch_id']) + ' / ' + _inline_code(operation['operation_id'])
            + ': ' + _inline_code(operation['function']),
            '  Recorded parameters: ' + _inline_code(operation['parameters']),
            '  Software versions: ' + _inline_code(operation['software_versions']),
            '  Producing Run: ' + _inline_code(operation['producing_run_id'])
            + '; accepted step: ' + _inline_code(operation['accepted_step_sha256'])
            + '; manifest: ' + _inline_code(operation['manifest_sha256'])]
        if operation.get('privacy_omitted_parameter_fields'):
            lines.append('  Private source/provenance fields omitted: '
                + _inline_code(operation['privacy_omitted_parameter_fields']))
        if operation.get('report_omitted_parameter_fields'):
            lines.append('  Large parameter fields omitted from this report only '
                '(exact hashes and complete sidecar locations): '
                + _inline_code(operation['report_omitted_parameter_fields']))
    lines += ['', str(facts.get('native_methods_omitted', 0)) + ' additional native method records omitted here; full evidence is in hierarchy.json.']
    return '\n'.join(lines)


def _render_step_block(step: _StepFacts, occurrence: int) -> list[str]:
    if step.tool_name in (tf_target_enrichment.TOOL, go_enrichment.TOOL, gwas_enrichment.TOOL, motif_enrichment.TOOL, dna_variants.TOOL, *variant_prioritization.OWNERS, *ccre_evolution.OWNERS, *representation.OWNERS) + ("evaluate_cell_predictions",) + tuple(p.TOOL for p in (*_NATIVE_MATRIX_PACKAGES, *_NATIVE_TABLE_PACKAGES, _CICERO_CDS, _MONALISA, _ARCHR)) + ('subset_cells', 'split_cells', 'summarize_cell_observations', 'run_chromvar', 'run_motifmatchr', 'call_scATAC_peaks', 'compute_motif_accessibility', 'predict_regulatory_sequences', 'evaluate_regulatory_predictions', 'train_regulatory_sequence_model', 'optimize_regulatory_sequences', 'generate_regulatory_sequences', 'prepare_scatac_regulatory_sequences', sequence_attribution.TOOL, regulatory_motifs.TOOL):
        lines = [f'### {_TOOL_TITLES[step.tool_name]} {occurrence}', '']
        for fact in step.facts:
            label = fact.field.replace('_', ' ').capitalize()
            rendered = _inline_code(fact.value)
            if fact.field == 'checkpoint_optimizer_updates':
                label = _FIELD_LABELS[fact.field]
            if fact.field == 'model_state' and step.tool_name in representation.OWNERS:
                rendered = {
                    'fine_tuned': 'Fine-tuned',
                    'training_completed_without_optimizer_updates': 'Training completed with zero successful optimizer updates',
                    'training_completed_updates_unrecorded': 'Training completed. Successful optimizer update count was not recorded',
                }.get(fact.value, rendered)
            lines.append(f'- {label}: {rendered}')
        lines.extend(('', _fact_ids_line(step.facts), ''))
        return lines
    if step.tool_name == 'build_scATAC_cell_by_features':
        selected = any(f.field == 'contract_version' and f.value == 'scatac-cell-by-features.qc-selected.v1'
                       for f in step.facts)
        lines = [f"### Fragment-derived regulatory-feature matrix {occurrence}", "",
            "Independent matrix-owner reconstruction verified canonical fragment-record overlap counts. "
            + ("QC-selected candidates and the full declared feature vocabulary retain their exact order."
               if selected else "Caller-declared cells and the full declared feature vocabulary retain their exact order."), ""]
        for fact in step.facts:
            label = 'Artifact contract' if fact.field == 'contract_version' else fact.field.replace('_',' ').capitalize()
            lines.append(f"- {label}: {_inline_code(fact.value)}")
        lines.extend(("", ("Explicit QC thresholds retain candidate cells; statistical cell calling remains not assessed. "
            if selected else "Explicit cells establish no QC, statistical cell calling or biological validity. ") +
            "A declared peak set is not a curated cCRE set. Matrix availability does not establish downstream model readiness.",
            "", _fact_ids_line(step.facts), ""))
        return lines
    if step.tool_name == 'adopt_scATAC_cell_by_features':
        lines=[f"### Neutral matrix adoption {occurrence}", "",
            "Exact external values and cell/feature order were conserved; value semantics are externally declared.", ""]
        for fact in step.facts:
            label = 'Artifact contract' if fact.field == 'contract_version' else _FIELD_LABELS.get(fact.field, fact.field.replace('_',' ').capitalize())
            lines.append(f"- {label}: {_inline_code(fact.value)}")
        lines.extend(("", "No inferred raw/QC lineage, curated-cCRE designation or model readiness follows from adoption.",
            "", _fact_ids_line(step.facts), ""))
        return lines
    if step.tool_name == "annotate_scATAC_cell_types":
        return [render_annotation_facts({f.field:f.value for f in step.facts}, technical=True), '', _fact_ids_line(step.facts), '']
    if step.tool_name == "adopt_scATAC_cell_by_ccre":
        lines=[f"### External cell-by-cCRE adoption {occurrence}", "",
            "Adopted an external matrix with the exact complete canonical cCRE vocabulary. "
            "Independent verification established exact source value and cell/feature order conservation.", ""]
        for fact in step.facts:
            lines.append(f"- {_FIELD_LABELS[fact.field]}: {_inline_code(fact.value)}")
        lines.extend(("", "Value semantics are externally declared. Fragment counting history, QC, selection, "
            "statistical cell calling and model readiness are not established.", "", _fact_ids_line(step.facts), ""))
        return lines
    if step.tool_name == "build_scATAC_cell_by_ccre":
        lines=[f"### Cell-by-cCRE matrix {occurrence}", "",
            "Generated a full ordered cell-by-cCRE matrix of canonical fragment-record counts. "
            "Rows retain the exact QC-selected candidates, including zero rows; columns retain the full reference vocabulary.", ""]
        for fact in step.facts:
            lines.append(f"- {_FIELD_LABELS[fact.field]}: {_inline_code(fact.value)}")
        lines.extend(("", "The overlap diagnostic is the fraction of selected canonical fragment records overlapping any cCRE. "
            "It does not establish model readiness or statistical cell calling.", "", _fact_ids_line(step.facts), ""))
        return lines
    if step.tool_name == "select_scATAC_cells":
        lines=[f"### Explicit QC selection {occurrence}", "",
            "Selected barcodes are QC-selected candidate cells. Selection is QC-threshold based; statistical background-versus-cell calling was not assessed. The effective thresholds below can be adjusted. Owner defaults, when used, are pragmatic starting values, not universal biological optima or ArchR-equivalent scores. An empty selection means no barcode met these criteria; thresholds are not automatically lowered.", ""]
        for fact in step.facts:
            lines.append(f"- {_FIELD_LABELS[fact.field]}: {_inline_code(fact.value)}")
        lines.extend(("", "Failure reasons may overlap; their counts do not form a partition. No doublet detection, FRiP, cCRE matrix or EpiZoo inference was performed by this step.",
            "", _fact_ids_line(step.facts), ""))
        return lines
    if step.tool_name == "compute_scATAC_qc":
        lines=[f"### Observed-barcode QC {occurrence}", "",
            "Complete per-observed-barcode QC metrics were independently verified against fragments and QC resources.", ""]
        for fact in step.facts:
            lines.append(f"- {_FIELD_LABELS[fact.field]}: {_inline_code(fact.value)}")
        lines.extend(("", "Observed barcodes are not automatically called cells. Background-versus-cell calling was not performed. "
            "No QC selection was applied. Record depth is retained artifact content, not molecules or raw sequencing depth. "
            "Support did not weight QC. No FRiP, cCRE matrix or EpiZoo inference was performed by this QC step.",
            "",_fact_ids_line(step.facts),""))
        return lines
    if step.tool_name == "prepare_scATAC_bam_fragments":
        lines = [f"### BAM fragment preparation {occurrence}", "",
            "BAM fragment preparation succeeded. Complete source bytes, the exact Agent BAM transformation "
            "and output integrity were independently verified.", ""]
        for fact in step.facts:
            lines.append(f"- {_FIELD_LABELS[fact.field]}: {_inline_code(fact.value)}")
        lines.extend(("", "Original sequencing completeness, historical aligner correctness and barcode correction "
            "were not independently established. Unshifted source coordinates and retained duplicate pairs are "
            "explicit accepted source-history declarations; BAM coordinates cannot prove that no previous "
            "transformation or duplicate removal occurred.", "",
            "This is an Agent-defined policy, not Cell Ranger reproduction. Support counts individually passing "
            "pairs present in this BAM, including duplicate-marked pairs; it is not a molecule count. "
            "Strand is absent. Observed fragment barcodes are not called or QC-passed cells. "
            "No cell calling, TSS/FRiP, QC, cCRE matrix or EpiZoo inference was performed.", "",
            _fact_ids_line(step.facts), ""))
        return lines
    if step.tool_name == "import_scATAC_fragments":
        lines = [f"### External fragment adoption {occurrence}", "",
            "External fragment adoption succeeded. Source contents, structural validity, reference compatibility, "
            "exact record conservation and output integrity were verified.", ""]
        for fact in step.facts:
            lines.append(f"- {_FIELD_LABELS[fact.field]}: {_inline_code(fact.value)}")
        lines.extend(("", "Historical alignment, MAPQ filtering, Tn5 processing, duplicate determination, "
            "barcode correction and cell selection were not independently reconstructed. "
            "The selected source profile declares their applicable semantics; source headers are opaque provenance.", "",
            "Adoption performed validation, sorting, serialization, compression and indexing only. "
            "No additional Tn5 shift, support summation, barcode correction or filtering was applied.", "",
            "Observed fragment barcodes are not called or QC-passed cells. No cell calling, TSS/FRiP, QC, "
            "cCRE matrix construction or foundation-model inference was performed.", "", _fact_ids_line(step.facts), ""))
        return lines
    if step.tool_name == "prepare_scATAC_fragments":
        return _render_fragments(step, occurrence)
    lines = [f"### {_TOOL_TITLES[step.tool_name]} {occurrence}", ""]
    lines.append(f"- Source step: {_inline_code(step.step_id)}")
    for fact in step.facts:
        label = _FIELD_LABELS[fact.field]
        rendered = _inline_code(fact.value)
        if fact.value is None:
            rendered += " (undefined)"
        lines.append(f"- {label}: {rendered}")
    lines.extend(("", _fact_ids_line(step.facts), ""))
    return lines


def _render_fragments(step: _StepFacts, occurrence: int) -> list[str]:
    values = {fact.field: fact.value for fact in step.facts}
    lines = [f"### Canonical FASTQ fragments {occurrence}", "",
        "Preprocessing succeeded. Canonical fragments were produced and independent verification passed.", "",
        f"- Source step: {_inline_code(step.step_id)}"]
    for field in ('input_kind', 'species', 'assembly', 'n_libraries', 'n_fragment_records', 'total_support'):
        lines.append(f"- {_FIELD_LABELS[field]}: {_inline_code(values[field])}")
    lines.extend(("", "#### Library summary", ""))
    for entry in values['library_summary']:
        lines.append(f"- Namespace {_inline_code(entry['namespace'])}: "
            f"canonical fragment records {_inline_code(entry['n_fragment_records'])}; "
            f"total exact support {_inline_code(entry['total_support'])}; "
            f"distinct barcodes represented in canonical fragments {_inline_code(entry['n_distinct_fragment_barcodes'])}; "
            f"maximum support {_inline_code(entry['max_support'])}.")
    if values['n_libraries_omitted_from_summary']:
        lines.append(f"- Additional libraries omitted from this summary: {_inline_code(values['n_libraries_omitted_from_summary'])}. "
            "All library identities and artifacts remain in the verified manifest and evidence.")
    lines.extend(("", "#### Processing provenance and interpretation", "",
        f"Backend policy: {_inline_code(values['backend_policy'])}.", "",
        values['support_definition'], "",
        "Support is not a molecule count, an individually MAPQ-passing read count, or a count of canonical fragment records.", "",
        "Observed accepted fragment barcodes are not called cells or QC-passed cells. "
        "Identity remains (namespace, barcode); the same barcode in independent libraries stays separate.", "",
        "No cell calling, QC, or cCRE matrix construction was performed. "
        "Cell calling/QC and cCRE matrix construction are later stages; this result does not establish biological library quality.", "",
        _fact_ids_line(step.facts), ""))
    return lines








def _render_summary(
    projection: _ReportProjection,
    visualization: _VisualizationSnapshot | None,
) -> list[str]:
    present_tools = {step.tool_name for step in projection.steps}
    labels = {
        'inspect_scATAC_fragments': 'Bounded fragment structure inspected; no preprocessing or QC qualification',
        "call_scATAC_peaks": "Native experimental peaks called; peak enrichment is not differential accessibility",
        **{p.TOOL: "Native " + p.package + " function completed on the exact selected input" for p in (*_NATIVE_MATRIX_PACKAGES, *_NATIVE_TABLE_PACKAGES, _CICERO_CDS, _MONALISA, _ARCHR)},
        "run_chromvar": "Native chromVAR function completed on the exact selected input",
        "run_motifmatchr": "Native sequence motif matches computed; not TF binding or accessibility deviations",
        "compute_motif_accessibility": "Native motif deviations and z-scores computed; descriptive accessibility, not TF binding or causality",
        "prepare_scatac_regulatory_sequences": "Observed regions and actual reference DNA prepared; no model inference or functional validation",
        "generate_regulatory_sequences": "Native pretrained generation completed; synthetic candidate composition is not biological validation",
        "optimize_regulatory_sequences": "Native constrained DeepPBMC editing completed; inspect actual objective improvement and constraints",
        "train_regulatory_sequence_model": "Native EpiZooSeq training and complete model publication succeeded",
        "predict_regulatory_sequences": "Native regulatory sequence prediction completed",
        "evaluate_regulatory_predictions": "Matched observed accessibility evaluation completed",
        sequence_attribution.TOOL: "Signed native attribution profiles and tokenizer coverage published",
        regulatory_motifs.TOOL: "Native Tomtom query, reference and reported similarities published",
        "annotate_scATAC_cell_types": "Primary marker-based cell-type annotation and annotated H5AD published",
        "prepare_scATAC_bam_fragments": "BAM fragment preparation succeeded; source, Agent transformation and output were independently verified",
        "compute_scATAC_qc": "Observed-barcode QC succeeded; no calling or selection was applied",
        "build_scATAC_cell_by_ccre": "Full ordered canonical fragment-record matrix generated",
        "adopt_scATAC_cell_by_ccre": "External canonical matrix adopted with exact conservation",
        "build_scATAC_cell_by_features": "Fragment-derived neutral matrix independently verified",
        "adopt_scATAC_cell_by_features": "Neutral matrix adopted with exact conservation",
        cell_subsetting.TOOL: "Selected cells published with their original observations and inherited slots",
        cell_partition.TOOL: "Complete disjoint cell datasets and assignment table published",
        observation_statistics.TOOL: "Requested metadata statistics and counts published",
        "select_scATAC_cells": "Explicit QC selection succeeded; statistical cell calling was not assessed",
        "import_scATAC_fragments": "External fragment adoption succeeded; source contents and exact conservation were independently verified",
        "prepare_scATAC_fragments": "FASTQ preprocessing succeeded; canonical fragments were produced and independently verified",
        "inspect_scATAC": "Dataset inspection completed",
        "evaluate_cell_predictions": "Fixed predictions evaluated against the selected reference",
        representation.ko.SIMULATE: "Paired CLS displacement and actual target deletions saved",
        representation.ko.REFERENCE: "Synthetic state coordinates and matched source cells saved",
        representation.ko.SHIFT: "Paired state scores and reference neighbors saved",
        representation.ko.EVALUATE: "Population Wasserstein comparisons saved",
        representation.PT_TRAIN: "Perturbation model, decoder axis and transport matches saved",
        representation.PT_PREDICT: "Conditioned query predictions and changes saved",
        representation.PROJECT: "Measured and predicted cell states projected together in a shared UMAP",
        representation.OSP_TRAIN: "Stimulation model and reference matches saved",
        representation.OSP_PREDICT: "Predicted stimulated TF-IDF saved",
        representation.QDM: "Ordered query mapping and neighbor evidence saved",
        representation.RDI: "Integrated reference and batch-correction model saved",
        ccre_evolution.EXTRACT: "Complete cCRE identity parameters and genomic membership saved",
        ccre_evolution.LANDSCAPE: "Louvain assignments, UMAP and joint token composition saved",
        ccre_evolution.MERGE: "Confirmed grouping, original Louvain assignments and updated summaries saved",
        motif_enrichment.TOOL: "Native motif reports and sequence populations saved",
        go_enrichment.TOOL: "Complete GO results and effective gene sets saved",
        dna_variants.TOOL: "Native variant effects and sensitive-cell evidence saved",
    variant_prioritization.PRIORITIZATION: "Evaluated scores, thresholds and memberships saved",
    variant_prioritization.ENRICHMENT: "Tier 1 assignments and Fisher contingency tests saved",
    tf_target_enrichment.TOOL: "Exact gene lists and available Metascape reports saved",
    gwas_enrichment.TOOL: "Original intervals, associated locus overlaps and random counts saved",
        ccre_evolution.MACRO: "Directed candidate pairs and count-matched random background saved",
        representation.species_models.JOINT: "Joint vocabulary and initialized EpiZooX checkpoint saved",
        representation.cross.COMPARE: "Cross-species cell embedding comparison saved",
        representation.cross.TRANSFER: "Predicted cell labels and neighbor votes saved",
        representation.species_models.INITIALIZE: "Target species model initialized with zero optimizer updates",
        representation.species_models.POSTTRAIN: "Native post-training completed",
        representation.CLASSIFIER: "Supervised classifier saved",
        representation.PREDICT: "Ordered cell type predictions published",
        representation.DI: "Continuous signal reconstruction model saved",
        representation.IMPUTE: "Reconstructed accessibility signals published",
        representation.EMBED: "Cell embeddings extracted",
        representation.TRAIN: "Training completed and the model checkpoint was saved",




        "evaluate_cell_clustering": "Clustering evaluation available",
        "transfer_cell_labels": "Cell-label transfer performed",
        "validate_scATAC_feature_space": "Regulatory feature space validated",
        "build_replicate_pseudobulk": "Replicate-aware pseudobulk produced",
        "run_replicate_differential_accessibility": (
            "Replicate-aware differential accessibility completed"
        ),
    }
    lines = ["## Analysis Summary", ""]
    for tool_name in _REPORT_FIELDS:
        if tool_name in present_tools:
            lines.append(f"- {labels[tool_name]}.")
    if visualization is not None:
        lines.append(f"- {len(visualization.figures)} verified figure(s) included.")
    lines.extend(("", _fact_ids_line(projection.facts), ""))
    return lines


def _steps_for_section(
    projection: _ReportProjection, section: _Section
) -> tuple[_StepFacts, ...]:
    allowed = set(section.source_step_ids)
    return tuple(step for step in projection.steps if step.step_id in allowed)


def _render_main_section(
    projection: _ReportProjection, section: _Section
) -> list[str]:
    lines = [f"## {section.title}", ""]
    occurrences: dict[str, int] = {}
    for step in _steps_for_section(projection, section):
        occurrences[step.tool_name] = occurrences.get(step.tool_name, 0) + 1
        lines.extend(_render_step_block(step, occurrences[step.tool_name]))
    return lines


def _render_figures(visualization: _VisualizationSnapshot) -> list[str]:
    lines = ["## Figures", ""]
    for index, figure in enumerate(visualization.figures, start=1):
        report_path = f"figures/{PurePosixPath(figure.relative_path).name}"
        lines.extend(
            (
                f"### Figure {index}: {figure.figure_kind}",
                "",
                figure.caption,
                "",
                f"![{figure.caption}]({report_path})",
                "",
                "Source figure: " + _inline_code(figure.figure_id) + ".",
                "",
            )
        )
    return lines


def _render_methods(projection: _ReportProjection) -> list[str]:
    lines = ["## Methods / Analysis Parameters", ""]
    occurrences: dict[str, int] = {}
    for step in projection.steps:
        selected = tuple(
            fact for fact in step.facts if fact.field in _METHOD_FIELDS[step.tool_name]
        )
        occurrences[step.tool_name] = occurrences.get(step.tool_name, 0) + 1
        lines.extend(
            (
                f"### {_TOOL_TITLES[step.tool_name]} {occurrences[step.tool_name]}",
                "",
                f"- Source step: {_inline_code(step.step_id)}",
            )
        )
        for fact in selected:
            rendered = _inline_code(fact.value)
            if fact.value is None:
                rendered += " (undefined)"
            lines.append(f"- {_FIELD_LABELS[fact.field]}: {rendered}")
        lines.extend(("", _fact_ids_line(selected), ""))
    return lines


def _render_provenance(
    evidence: _EvidenceSnapshot,
    visualization: _VisualizationSnapshot | None,
    projection: _ReportProjection,
) -> list[str]:
    lines = [
        "## Provenance and Reproducibility",
        "",
        f"- Run ID: {_inline_code(evidence.run_id)}",
        f"- Request ID: {_inline_code(evidence.request_id)}",
        f"- Plan ID: {_inline_code(evidence.plan_id)}",
        f"- Evidence SHA-256: {_inline_code(evidence.sha256)}",
        f"- Report specification version: {_inline_code(REPORT_SPEC_VERSION)}",
        "- Ordered scientific tools: "
        + ", ".join(_inline_code(step.tool_name) for step in projection.steps),
    ]
    if visualization is not None:
        lines.append(
            "- Visualization manifest SHA-256: "
            + _inline_code(visualization.manifest_sha256)
        )
    else:
        lines.append("- Visualization provenance: none supplied.")
    lines.extend(
        (
            "- Source validation: the run, evidence, and supplied visualizations "
            "were freshly verified without invoking scientific tools.",
            "",
            "### Source artifact integrity",
            "",
        )
    )
    if not projection.artifact_integrity:
        lines.append("- No persisted scientific artifact was projected by evidence.")
    for artifact in projection.artifact_integrity:
        prefix = (
            f"- {_inline_code(artifact.artifact_kind)} from step "
            f"{_inline_code(artifact.producing_step_id)}: "
        )
        if artifact.authoritative_digest is not None:
            lines.append(prefix + "authoritative digest recorded by evidence.")
            if artifact.raw_manifest_path is not None:
                lines.extend((
                    "  - Manifest path: " + _inline_code(artifact.raw_manifest_path),
                    "  - Manifest SHA-256: " + _inline_code(artifact.authoritative_digest["value"]),
                    "  - Verification basis: " + ", ".join(_inline_code(value) for value in artifact.verification_basis),
                ))
        else:
            basis = ", ".join(_inline_code(value) for value in artifact.verification_basis)
            lines.append(prefix + "verifier-based integrity (" + basis + ").")
    lines.extend(
        (
            "",
            "Verifier-based integrity is not presented as universal whole-file "
            "cryptographic hashing.",
            "",
        )
    )
    return lines


def _render_markdown(
    evidence: _EvidenceSnapshot,
    visualization: _VisualizationSnapshot | None,
    projection: _ReportProjection,
) -> bytes:
    lines = ["# Single-cell Epigenomic Analysis Report", ""]
    lines.extend(_render_summary(projection, visualization))
    for section in projection.sections:
        if section.section_id in {"analysis_summary", "figures", "methods", "provenance"}:
            continue
        lines.extend(_render_main_section(projection, section))
    if visualization is not None:
        lines.extend(_render_figures(visualization))
    lines.extend(_render_methods(projection))
    lines.extend(_render_provenance(evidence, visualization, projection))
    return (_LF.join(lines).rstrip() + _LF).encode("utf-8")


def _artifact_integrity_payload(
    values: Sequence[_ArtifactIntegrity],
) -> tuple[Mapping[str, object], ...]:
    return tuple(
        {
            "producing_step_id": value.producing_step_id,
            "tool_name": value.tool_name,
            "artifact_kind": value.artifact_kind,
            "authoritative_digest": value.authoritative_digest,
            "verification_basis": value.verification_basis,
        }
        for value in values
    )


def _figure_manifest_records(
    visualization: _VisualizationSnapshot | None,
    projection: _ReportProjection,
) -> tuple[Mapping[str, object], ...]:
    if visualization is None:
        return ()
    return tuple(
        {
            "figure_id": figure.figure_id,
            "figure_kind": figure.figure_kind,
            "source_step_ids": figure.source_step_ids,
            "associated_fact_ids": tuple(
                fact.fact_id
                for fact in projection.facts
                if fact.source_step_id in figure.source_step_ids
            ),
            "source_visualization_relative_path": figure.relative_path,
            "source_png_sha256": figure.png_sha256,
            "report_relative_path": (
                f"figures/{PurePosixPath(figure.relative_path).name}"
            ),
            "copied_png_sha256": figure.png_sha256,
            "source_and_copy_bytes_equal": True,
            "width_px": figure.width_px,
            "height_px": figure.height_px,
            "dpi": figure.dpi,
            "caption": figure.caption,
        }
        for figure in visualization.figures
    )


def _manifest_payload(
    evidence: _EvidenceSnapshot,
    visualization: _VisualizationSnapshot | None,
    projection: _ReportProjection,
    report_sha256: str,
) -> Mapping[str, object]:
    facts_payload = tuple(fact.to_dict() for fact in projection.facts)
    source_visualization: Mapping[str, object] | None = None
    if visualization is not None:
        source_visualization = {
            "manifest_path": str(visualization.manifest_path),
            "manifest_sha256": visualization.manifest_sha256,
            "schema_version": ANALYSIS_VISUALIZATION_SCHEMA_VERSION,
            "artifact_type": ANALYSIS_VISUALIZATION_ARTIFACT_TYPE,
            "evidence_path": str(evidence.path),
            "evidence_sha256": evidence.sha256,
        }
    return {
        "schema_version": ANALYSIS_REPORT_SCHEMA_VERSION,
        "artifact_type": ANALYSIS_REPORT_ARTIFACT_TYPE,
        "status": "success",
        "report_spec_version": REPORT_SPEC_VERSION,
        "source": {
            "run_id": evidence.run_id,
            "request_id": evidence.request_id,
            "plan_id": evidence.plan_id,
            "evidence_path": str(evidence.path),
            "evidence_sha256": evidence.sha256,
            "evidence_schema_version": ANALYSIS_EVIDENCE_SCHEMA_VERSION,
            "evidence_artifact_type": ANALYSIS_EVIDENCE_ARTIFACT_TYPE,
            "visualization": source_visualization,
        },
        "report": {
            "relative_path": ANALYSIS_REPORT_FILENAME,
            "sha256": report_sha256,
            "format": "markdown",
            "encoding": "utf-8",
            "line_endings": "LF",
        },
        "content": {
            "ordered_sections": tuple(section.section_id for section in projection.sections),
            "facts": facts_payload,
            "facts_sha256": _sha256_bytes(
                _canonical_json_bytes(
                    {"domain": _FACT_DIGEST_DOMAIN, "facts": facts_payload}
                )
            ),
            "section_bindings": tuple(
                {
                    "section_id": section.section_id,
                    "title": section.title,
                    "source_step_ids": section.source_step_ids,
                    "fact_ids": section.fact_ids,
                    "figure_ids": section.figure_ids,
                }
                for section in projection.sections
            ),
            "source_artifact_integrity": _artifact_integrity_payload(
                projection.artifact_integrity
            ),
        },
        "figures": _figure_manifest_records(visualization, projection),
        "generator": {
            "identity": _GENERATOR_IDENTITY,
            "report_spec_version": REPORT_SPEC_VERSION,
            "deterministic_templates": True,
            "llm_narrative_used": False,
        },
        "publication": {
            "bundle_directory": ANALYSIS_REPORT_BUNDLE_DIRNAME,
            "completion_marker": ANALYSIS_REPORT_MANIFEST_FILENAME,
            "strategy": "staged_directory_with_backup_rollback",
            "nonempty_directory_exchange_universally_atomic": False,
        },
        "validation": {
            "fresh_evidence_verified": True,
            "fresh_visualization_verified_when_supplied": visualization is not None,
            "scientific_tools_invoked": False,
            "arbitrary_scientific_files_opened": False,
            "scientific_metrics_recomputed": False,
            "images_interpreted": False,
            "markdown_exactly_regenerable": True,
            "copied_figures_byte_identical": visualization is not None,
            "large_scientific_payloads_in_manifest": False,
        },
    }


def _resolve_output_dir(value: str | Path) -> Path:
    if not isinstance(value, (str, Path)):
        raise TypeError("`output_dir` must be a string or pathlib.Path.")
    path = Path(value).expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise ValueError(f"Report output path is not a directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_bytes(path: Path, payload: bytes) -> None:
    try:
        with path.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise AnalysisReportError(
            "REPORT_WRITE_FAILED",
            "A report artifact could not be written safely.",
        ) from exc


def _copy_figure(source: Path, destination: Path, expected_sha256: str) -> None:
    try:
        with source.open("rb") as input_handle, destination.open("wb") as output_handle:
            while chunk := input_handle.read(1024 * 1024):
                output_handle.write(chunk)
            output_handle.flush()
            os.fsync(output_handle.fileno())
    except OSError as exc:
        raise AnalysisReportError(
            "REPORT_FIGURE_MISMATCH",
            "A verified figure could not be copied safely.",
        ) from exc
    if _sha256_file(destination) != expected_sha256:
        raise AnalysisReportError(
            "REPORT_FIGURE_MISMATCH",
            "A copied report figure differs from its verified source.",
        )


def _files_equal(first: Path, second: Path) -> bool:
    try:
        if first.stat().st_size != second.stat().st_size:
            return False
        with first.open("rb") as first_handle, second.open("rb") as second_handle:
            while True:
                left = first_handle.read(1024 * 1024)
                right = second_handle.read(1024 * 1024)
                if left != right:
                    return False
                if not left:
                    return True
    except OSError as exc:
        raise AnalysisReportError(
            "REPORT_FIGURE_MISMATCH",
            "A report figure could not be compared with its verified source.",
        ) from exc


def _load_report_manifest(path: Path) -> tuple[dict[str, object], bytes]:
    parsed, payload = _strict_json(
        path,
        code="REPORT_MANIFEST_MALFORMED",
        description="Report manifest is not strict valid JSON.",
    )
    if (
        parsed.get("schema_version") != ANALYSIS_REPORT_SCHEMA_VERSION
        or parsed.get("artifact_type") != ANALYSIS_REPORT_ARTIFACT_TYPE
        or parsed.get("status") != "success"
        or parsed.get("report_spec_version") != REPORT_SPEC_VERSION
    ):
        raise AnalysisReportError(
            "REPORT_MANIFEST_MALFORMED",
            "Report manifest identity is invalid.",
        )
    return parsed, payload


def _verify_bundle_contents(
    bundle: Path,
    manifest: Mapping[str, object],
    manifest_bytes: bytes,
    expected_manifest: Mapping[str, object],
    expected_markdown: bytes,
    visualization: _VisualizationSnapshot | None,
) -> None:
    expected_manifest_bytes = _canonical_json_bytes(expected_manifest)
    if (
        manifest_bytes != expected_manifest_bytes
        or manifest != json.loads(expected_manifest_bytes)
    ):
        raise AnalysisReportError(
            "REPORT_MANIFEST_CONTENT_MISMATCH",
            "Report manifest differs from freshly regenerated content.",
        )
    try:
        expected_root = {ANALYSIS_REPORT_FILENAME, ANALYSIS_REPORT_MANIFEST_FILENAME}
        if visualization is not None:
            expected_root.add("figures")
        if {value.name for value in bundle.iterdir()} != expected_root:
            raise ValueError("Unexpected report bundle entries.")
        report_path = bundle / ANALYSIS_REPORT_FILENAME
        if not report_path.is_file() or report_path.is_symlink():
            raise ValueError("Missing or unsafe Markdown report.")
        actual_markdown = report_path.read_bytes()
        if actual_markdown != expected_markdown:
            raise AnalysisReportError(
                "REPORT_MARKDOWN_MISMATCH",
                "Persisted Markdown differs from deterministic regeneration.",
            )
        if _sha256_bytes(actual_markdown) != expected_manifest["report"]["sha256"]:  # type: ignore[index]
            raise AnalysisReportError(
                "REPORT_MARKDOWN_MISMATCH",
                "Persisted Markdown differs from its manifest digest.",
            )
        if visualization is None:
            return
        figures_dir = bundle / "figures"
        if not figures_dir.is_dir() or figures_dir.is_symlink():
            raise ValueError("Missing or unsafe report figures directory.")
        expected_names = {
            PurePosixPath(figure.relative_path).name for figure in visualization.figures
        }
        if {value.name for value in figures_dir.iterdir()} != expected_names:
            raise ValueError("Unexpected report figure entries.")
        for figure in visualization.figures:
            copied = figures_dir / PurePosixPath(figure.relative_path).name
            if not copied.is_file() or copied.is_symlink():
                raise ValueError("Missing or unsafe copied figure.")
            if _sha256_file(copied) != figure.png_sha256 or not _files_equal(
                copied, figure.source_path
            ):
                raise AnalysisReportError(
                    "REPORT_FIGURE_MISMATCH",
                    "A copied report figure differs from its verified source.",
                )
    except AnalysisReportError:
        raise
    except Exception as exc:
        raise AnalysisReportError(
            "REPORT_BUNDLE_INVALID",
            "Report bundle contains missing, unsafe, or unexpected artifacts.",
        ) from exc


def _publish_bundle(staging: Path, destination: Path, *, overwrite: bool) -> None:
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Analysis report already exists: {destination}. "
            "Use overwrite=True to replace it."
        )
    backup: Path | None = None
    staged_installed = False
    parent = destination.parent
    try:
        if destination.exists():
            backup = Path(
                tempfile.mkdtemp(
                    dir=parent,
                    prefix=".analysis_report.",
                    suffix=".backup",
                )
            )
            backup.rmdir()
            os.replace(destination, backup)
        try:
            os.replace(staging, destination)
            staged_installed = True
            _fsync_directory(parent)
        except Exception as publication_error:
            try:
                if backup is not None:
                    if destination.exists():
                        shutil.rmtree(destination)
                    os.replace(backup, destination)
                    backup = None
                    _fsync_directory(parent)
                elif staged_installed and destination.exists():
                    shutil.rmtree(destination)
                    _fsync_directory(parent)
            except Exception as rollback_error:
                raise AnalysisReportError(
                    "REPORT_ROLLBACK_FAILED",
                    "Report publication failed and rollback requires manual recovery.",
                ) from rollback_error
            raise publication_error
        if backup is not None:
            shutil.rmtree(backup)
            backup = None
            _fsync_directory(parent)
    except FileExistsError:
        raise
    except AnalysisReportError:
        raise
    except Exception as exc:
        raise AnalysisReportError(
            "REPORT_PUBLISH_FAILED",
            "Report bundle could not be published safely.",
        ) from exc


def _report_reference(
    report: str | Path | AnalysisReportResult,
) -> tuple[Path, str | None]:
    if isinstance(report, Mapping):
        required = {
            "status",
            "manifest_path",
            "manifest_sha256",
            "bundle_path",
            "report_path",
            "report_sha256",
            "schema_version",
            "artifact_type",
            "report_spec_version",
            "evidence_path",
            "evidence_sha256",
            "visualization_manifest_path",
            "visualization_manifest_sha256",
            "run_id",
            "request_id",
            "plan_id",
            "n_sections",
            "section_ids",
            "n_figures",
            "figures",
        }
        if set(report) != required:
            raise AnalysisReportError(
                "REPORT_RESULT_INVALID",
                "AnalysisReportResult has an invalid schema.",
            )
        manifest_path = report.get("manifest_path")
        manifest_sha256 = report.get("manifest_sha256")
        if (
            report.get("status") != "success"
            or report.get("schema_version") != ANALYSIS_REPORT_SCHEMA_VERSION
            or report.get("artifact_type") != ANALYSIS_REPORT_ARTIFACT_TYPE
            or report.get("report_spec_version") != REPORT_SPEC_VERSION
            or not isinstance(manifest_path, str)
            or not manifest_path
            or not _is_sha256(manifest_sha256)
        ):
            raise AnalysisReportError(
                "REPORT_RESULT_INVALID",
                "AnalysisReportResult contains invalid identity metadata.",
            )
        return Path(manifest_path).expanduser().resolve(), str(manifest_sha256)
    if not isinstance(report, (str, Path)):
        raise TypeError("`report` must be a manifest path or AnalysisReportResult.")
    return Path(report).expanduser().resolve(), None


def _source_snapshots(
    run_result: AgentRunResult,
    evidence: str | Path | AnalysisEvidenceResult,
    visualization: str | Path | AnalysisVisualizationResult | None,
    registry: ToolRegistry,
) -> tuple[_EvidenceSnapshot, _VisualizationSnapshot | None]:
    evidence_snapshot = _verified_evidence_snapshot(run_result, evidence, registry)
    visualization_snapshot = (
        None
        if visualization is None
        else _verified_visualization_snapshot(
            run_result,
            evidence,
            evidence_snapshot,
            visualization,
            registry,
        )
    )
    return evidence_snapshot, visualization_snapshot


def build_analysis_report(
    run_result: AgentRunResult,
    evidence: str | Path | AnalysisEvidenceResult,
    output_dir: str | Path,
    *,
    registry: ToolRegistry,
    visualization: str | Path | AnalysisVisualizationResult | None = None,
    overwrite: bool = False,
) -> AnalysisReportResult:
    """Build a deterministic Markdown report from freshly verified sources."""

    if not isinstance(run_result, AgentRunResult):
        raise TypeError("`run_result` must be an AgentRunResult.")
    if not isinstance(registry, ToolRegistry):
        raise TypeError("`registry` must be a ToolRegistry.")
    if not isinstance(overwrite, bool):
        raise TypeError("`overwrite` must be a boolean.")
    output = _resolve_output_dir(output_dir)
    destination = output / ANALYSIS_REPORT_BUNDLE_DIRNAME
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Analysis report already exists: {destination}. "
            "Use overwrite=True to replace it."
        )

    first_evidence, first_visualization = _source_snapshots(
        run_result, evidence, visualization, registry
    )
    first_projection = _project_report(first_evidence, first_visualization)
    markdown = _render_markdown(
        first_evidence, first_visualization, first_projection
    )
    report_sha256 = _sha256_bytes(markdown)

    staging = Path(
        tempfile.mkdtemp(dir=output, prefix=".analysis_report.", suffix=".tmp")
    )
    published = False
    try:
        _write_bytes(staging / ANALYSIS_REPORT_FILENAME, markdown)
        if first_visualization is not None:
            figures_dir = staging / "figures"
            figures_dir.mkdir()
            for figure in first_visualization.figures:
                _copy_figure(
                    figure.source_path,
                    figures_dir / PurePosixPath(figure.relative_path).name,
                    figure.png_sha256,
                )
            _fsync_directory(figures_dir)

        second_evidence, second_visualization = _source_snapshots(
            run_result, evidence, visualization, registry
        )
        second_projection = _project_report(second_evidence, second_visualization)
        second_markdown = _render_markdown(
            second_evidence, second_visualization, second_projection
        )
        if (
            first_evidence.path != second_evidence.path
            or first_evidence.sha256 != second_evidence.sha256
            or first_evidence.payload != second_evidence.payload
            or (first_visualization is None) != (second_visualization is None)
            or _canonical_json_bytes(
                _manifest_payload(
                    first_evidence,
                    first_visualization,
                    first_projection,
                    report_sha256,
                )
            )
            != _canonical_json_bytes(
                _manifest_payload(
                    second_evidence,
                    second_visualization,
                    second_projection,
                    _sha256_bytes(second_markdown),
                )
            )
            or markdown != second_markdown
        ):
            raise AnalysisReportError(
                "REPORT_SOURCE_CHANGED",
                "A verified report source changed during report preparation.",
            )
        if first_visualization is not None:
            assert second_visualization is not None
            for first_figure, second_figure in zip(
                first_visualization.figures,
                second_visualization.figures,
                strict=True,
            ):
                copied = staging / "figures" / PurePosixPath(first_figure.relative_path).name
                if (
                    first_figure != second_figure
                    or not _files_equal(copied, second_figure.source_path)
                ):
                    raise AnalysisReportError(
                        "REPORT_SOURCE_CHANGED",
                        "A verified source figure changed during report preparation.",
                    )

        manifest = _manifest_payload(
            first_evidence,
            first_visualization,
            first_projection,
            report_sha256,
        )
        manifest_path = staging / ANALYSIS_REPORT_MANIFEST_FILENAME
        _write_bytes(manifest_path, _canonical_json_bytes(manifest))
        loaded, loaded_bytes = _load_report_manifest(manifest_path)
        _verify_bundle_contents(
            staging,
            loaded,
            loaded_bytes,
            manifest,
            markdown,
            first_visualization,
        )
        _fsync_directory(staging)
        _publish_bundle(staging, destination, overwrite=overwrite)
        published = True
    finally:
        if not published and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    final_manifest = destination / ANALYSIS_REPORT_MANIFEST_FILENAME
    final_report = destination / ANALYSIS_REPORT_FILENAME
    figure_results: list[ReportFigureResult] = []
    if first_visualization is not None:
        for figure in first_visualization.figures:
            path = destination / "figures" / PurePosixPath(figure.relative_path).name
            figure_results.append(
                {
                    "figure_id": figure.figure_id,
                    "figure_kind": figure.figure_kind,
                    "figure_path": str(path),
                    "png_sha256": _sha256_file(path),
                }
            )
    return {
        "status": "success",
        "manifest_path": str(final_manifest),
        "manifest_sha256": _sha256_file(final_manifest),
        "bundle_path": str(destination),
        "report_path": str(final_report),
        "report_sha256": _sha256_file(final_report),
        "schema_version": ANALYSIS_REPORT_SCHEMA_VERSION,
        "artifact_type": ANALYSIS_REPORT_ARTIFACT_TYPE,
        "report_spec_version": REPORT_SPEC_VERSION,
        "evidence_path": str(first_evidence.path),
        "evidence_sha256": first_evidence.sha256,
        "visualization_manifest_path": (
            None
            if first_visualization is None
            else str(first_visualization.manifest_path)
        ),
        "visualization_manifest_sha256": (
            None
            if first_visualization is None
            else first_visualization.manifest_sha256
        ),
        "run_id": first_evidence.run_id,
        "request_id": first_evidence.request_id,
        "plan_id": first_evidence.plan_id,
        "n_sections": len(first_projection.sections),
        "section_ids": [section.section_id for section in first_projection.sections],
        "n_figures": len(figure_results),
        "figures": figure_results,
    }


def verify_analysis_report(
    run_result: AgentRunResult,
    evidence: str | Path | AnalysisEvidenceResult,
    report: str | Path | AnalysisReportResult,
    *,
    registry: ToolRegistry,
    visualization: str | Path | AnalysisVisualizationResult | None = None,
) -> VerificationResult:
    """Freshly verify report sources and exact deterministic report artifacts."""

    target_id = (
        run_result.run_id if isinstance(run_result, AgentRunResult) else "analysis-report"
    )
    checks: list[VerificationCheck] = []
    try:
        if not isinstance(run_result, AgentRunResult):
            raise TypeError("`run_result` must be an AgentRunResult.")
        if not isinstance(registry, ToolRegistry):
            raise TypeError("`registry` must be a ToolRegistry.")
        evidence_snapshot, visualization_snapshot = _source_snapshots(
            run_result, evidence, visualization, registry
        )
        projection = _project_report(evidence_snapshot, visualization_snapshot)
        markdown = _render_markdown(
            evidence_snapshot, visualization_snapshot, projection
        )
    except (AnalysisReportError, TypeError) as exc:
        code = getattr(exc, "code", "REPORT_SOURCE_EVIDENCE_INVALID")
        checks.append(
            VerificationCheck(
                "report_sources_freshly_verified",
                False,
                "Report sources failed fresh verification.",
            )
        )
        return VerificationResult(
            passed=False,
            target_type="analysis_report",
            target_id=target_id,
            checks=tuple(checks),
            error=AgentError(
                ErrorCategory.VERIFICATION_ERROR,
                code,
                "Analysis report source verification failed.",
            ),
        )
    checks.append(
        VerificationCheck(
            "report_sources_freshly_verified",
            True,
            "Evidence and supplied visualizations passed fresh verification.",
        )
    )

    try:
        manifest_path, expected_result_digest = _report_reference(report)
        if manifest_path.name != ANALYSIS_REPORT_MANIFEST_FILENAME:
            raise AnalysisReportError(
                "REPORT_RESULT_INVALID",
                "Report manifest has an unexpected filename.",
            )
        bundle = manifest_path.parent
        manifest, manifest_bytes = _load_report_manifest(manifest_path)
        manifest_digest = _sha256_bytes(manifest_bytes)
        if expected_result_digest is not None and manifest_digest != expected_result_digest:
            raise AnalysisReportError(
                "REPORT_RESULT_INVALID",
                "Report manifest differs from its authoritative result digest.",
            )
        source = manifest.get("source")
        if not isinstance(source, Mapping):
            raise AnalysisReportError(
                "REPORT_MANIFEST_MALFORMED",
                "Report manifest lacks source metadata.",
            )
        declares_visualization = source.get("visualization") is not None
        if declares_visualization != (visualization_snapshot is not None):
            raise AnalysisReportError(
                "REPORT_SOURCE_VISUALIZATION_INVALID",
                "Report visualization provenance and caller input disagree.",
            )
        expected_manifest = _manifest_payload(
            evidence_snapshot,
            visualization_snapshot,
            projection,
            _sha256_bytes(markdown),
        )
        _verify_bundle_contents(
            bundle,
            manifest,
            manifest_bytes,
            expected_manifest,
            markdown,
            visualization_snapshot,
        )
        if isinstance(report, Mapping):
            figure_results: list[ReportFigureResult] = []
            if visualization_snapshot is not None:
                for figure in visualization_snapshot.figures:
                    path = bundle / "figures" / PurePosixPath(figure.relative_path).name
                    figure_results.append(
                        {
                            "figure_id": figure.figure_id,
                            "figure_kind": figure.figure_kind,
                            "figure_path": str(path),
                            "png_sha256": figure.png_sha256,
                        }
                    )
            expected_result_fields = {
                "bundle_path": str(bundle),
                "report_path": str(bundle / ANALYSIS_REPORT_FILENAME),
                "report_sha256": _sha256_bytes(markdown),
                "evidence_path": str(evidence_snapshot.path),
                "evidence_sha256": evidence_snapshot.sha256,
                "visualization_manifest_path": (
                    None
                    if visualization_snapshot is None
                    else str(visualization_snapshot.manifest_path)
                ),
                "visualization_manifest_sha256": (
                    None
                    if visualization_snapshot is None
                    else visualization_snapshot.manifest_sha256
                ),
                "run_id": evidence_snapshot.run_id,
                "request_id": evidence_snapshot.request_id,
                "plan_id": evidence_snapshot.plan_id,
                "n_sections": len(projection.sections),
                "section_ids": [section.section_id for section in projection.sections],
                "n_figures": len(figure_results),
                "figures": figure_results,
            }
            if any(report.get(key) != value for key, value in expected_result_fields.items()):
                raise AnalysisReportError(
                    "REPORT_RESULT_INVALID",
                    "AnalysisReportResult does not match verified report artifacts.",
                )
    except (AnalysisReportError, OSError, TypeError) as exc:
        code = getattr(exc, "code", "REPORT_BUNDLE_INVALID")
        checks.append(
            VerificationCheck(
                "report_bundle_valid",
                False,
                "Report bundle failed deterministic verification.",
            )
        )
        return VerificationResult(
            passed=False,
            target_type="analysis_report",
            target_id=target_id,
            checks=tuple(checks),
            error=AgentError(
                ErrorCategory.VERIFICATION_ERROR,
                code,
                "Analysis report bundle failed verification.",
            ),
        )
    checks.append(
        VerificationCheck(
            "report_bundle_valid",
            True,
            "Manifest, Markdown, attribution, and copied figures passed verification.",
        )
    )
    if expected_result_digest is not None:
        checks.append(
            VerificationCheck(
                "report_manifest_sha256_matches",
                True,
                "Report manifest matches its authoritative result digest.",
            )
        )
    return VerificationResult(
        passed=True,
        target_type="analysis_report",
        target_id=target_id,
        checks=tuple(checks),
    )


__all__ = [
    "ANALYSIS_REPORT_ARTIFACT_TYPE",
    "ANALYSIS_REPORT_BUNDLE_DIRNAME",
    "ANALYSIS_REPORT_FILENAME",
    "ANALYSIS_REPORT_MANIFEST_FILENAME",
    "ANALYSIS_REPORT_SCHEMA_VERSION",
    "REPORT_SPEC_VERSION",
    "AnalysisReportError",
    "AnalysisReportResult",
    "ReportFactRecord",
    "ReportFigureResult",
    "build_analysis_report",
    "verify_analysis_report",
]
