"""Deterministic scientific visualization downstream of verified evidence."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import colorsys
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Literal, Mapping, Sequence, TypedDict

import anndata as ad
from matplotlib import ft2font, font_manager, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np

from agent.orchestration.registry import ToolRegistry
from agent.schemas import (
    AgentError,
    AgentRunResult,
    ErrorCategory,
    JsonValue,
    VerificationCheck,
    VerificationResult,
)
from agent.tools.analysis.figure_fonts import PRIMARY_MATPLOTLIB_FONT, matplotlib_fallback, matplotlib_fonts
from agent.tools.models.scientific_figures import umap_point_size

from .evidence import (
    ANALYSIS_EVIDENCE_ARTIFACT_TYPE,
    ANALYSIS_EVIDENCE_SCHEMA_VERSION,
    AnalysisEvidenceResult,
    verify_analysis_evidence,
)


ANALYSIS_VISUALIZATION_SCHEMA_VERSION = 1
INTERACTION_VISUALIZATION_SCHEMA_VERSION = 2
ANALYSIS_VISUALIZATION_ARTIFACT_TYPE = "agent.analysis-visualizations"
ANALYSIS_VISUALIZATION_BUNDLE_DIRNAME = "analysis_visualizations"
ANALYSIS_VISUALIZATION_MANIFEST_FILENAME = "visualization_manifest.json"
PLOTTING_SPEC_VERSION = 1

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_DPI = 200
_FONT_FAMILY = PRIMARY_MATPLOTLIB_FONT
_UMAP_ALPHA = 0.8
_MAX_FIGURE_PIXELS = 40_000_000
_MAX_PNG_BYTES = 16 * 1024 * 1024
_PRIMARY_PALETTE = (
    "#1f77b4",
    "#aec7e8",
    "#ff7f0e",
    "#ffbb78",
    "#2ca02c",
    "#98df8a",
    "#d62728",
    "#ff9896",
    "#9467bd",
    "#c5b0d5",
    "#8c564b",
    "#c49c94",
    "#e377c2",
    "#f7b6d2",
    "#7f7f7f",
    "#c7c7c7",
    "#bcbd22",
    "#dbdb8d",
    "#17becf",
    "#9edae5",
)
_METRIC_ORDER = ("NMI", "ARI", "AMI", "Homogeneity")
_METRIC_FACT_KEYS = ("nmi", "ari", "ami", "homogeneity")
_METRIC_COLORS = ("#4c78a8", "#f58518", "#54a24b", "#b279a2")
_FIGURE_KIND_BY_TOOL: Mapping[str, str] = {

    "evaluate_cell_clustering": "clustering_metrics",
    "annotate_scATAC_cell_types": "annotation_composition",
}
_RC_PARAMS: Mapping[str, object] = {
    "font.family": _FONT_FAMILY,
    "font.size": 9.0,
    "axes.titlesize": 11.0,
    "axes.labelsize": 10.0,
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.transparent": False,
    "path.simplify": False,
    "agg.path.chunksize": 0,
}


class VisualizationFigureResult(TypedDict):
    """Compact identity for one rendered visualization figure."""

    figure_id: str
    figure_kind: str
    figure_path: str
    png_sha256: str


class AnalysisVisualizationResult(TypedDict):
    """Lightweight result for a completed visualization bundle."""

    status: Literal["success"]
    manifest_path: str
    manifest_sha256: str
    bundle_path: str
    schema_version: int
    artifact_type: str
    evidence_path: str
    evidence_sha256: str
    run_id: str
    request_id: str
    plan_id: str
    n_figures: int
    figures: list[VisualizationFigureResult]


class AnalysisVisualizationError(ValueError):
    """Fail-closed visualization error with a stable public code."""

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
    cell_results: Mapping = field(default_factory=dict)
    qc_inputs: tuple = ()


@dataclass(frozen=True)
class _UmapData:
    cell_ids: tuple[str, ...]
    coordinates: np.ndarray
    labels: tuple[str, ...]
    categories: tuple[str, ...]
    palette: tuple[str, ...]
    point_size: float
    label_title: str | None = None
    category_labels: tuple[str, ...] | None = None
    coordinate_method: str = 'UMAP'
    continuous_values: np.ndarray | None = None


@dataclass(frozen=True)
class _MetricData:
    names: tuple[str, ...]
    values: tuple[float, ...]




@dataclass(frozen=True)
class _ScientificPanelData:
    kind: str
    value: object


@dataclass(frozen=True)
class _FigureProjection:
    figure_id: str
    figure_kind: str
    filename: str
    source_step_ids: tuple[str, ...]
    source_artifacts: tuple[Mapping[str, JsonValue], ...]
    plotting_data_sha256: str
    width_px: int
    height_px: int
    dpi: int
    presentation: Mapping[str, JsonValue]
    data: _UmapData | _MetricData | _ScientificPanelData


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
            raise AnalysisVisualizationError(
                "VISUALIZATION_VALUE_INVALID",
                "Visualization metadata cannot contain non-finite values.",
            )
        return value
    if isinstance(value, Mapping):
        copied: dict[str, JsonValue] = {}
        for key, nested in value.items():
            if not isinstance(key, str):
                raise AnalysisVisualizationError(
                    "VISUALIZATION_VALUE_INVALID",
                    "Visualization metadata requires string mapping keys.",
                )
            copied[key] = _plain_json(nested)
        return copied
    if isinstance(value, (list, tuple)):
        return tuple(_plain_json(nested) for nested in value)
    raise AnalysisVisualizationError(
        "VISUALIZATION_VALUE_INVALID",
        "Visualization metadata contains an unsupported value type.",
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
        raise AnalysisVisualizationError(
            "VISUALIZATION_NOT_JSON_SAFE",
            "Visualization metadata is not strict JSON-safe data.",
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
        raise AnalysisVisualizationError(
            "VISUALIZATION_ARTIFACT_UNAVAILABLE",
            "A visualization artifact could not be read.",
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


def _domain_digest(domain: str, value: object) -> str:
    return _sha256_bytes(
        _canonical_json_bytes({"domain": domain, "value": _plain_json(value)})
    )


def _ordered_strings_digest(values: Sequence[str], *, domain: str) -> str:
    digest = hashlib.sha256()
    prefix = _canonical_json_bytes({"domain": domain, "count": len(values)})
    digest.update(len(prefix).to_bytes(8, "big"))
    digest.update(prefix)
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def _umap_plot_digest(
    cell_ids: tuple[str, ...], coordinates: np.ndarray, labels: tuple[str, ...]
) -> str:
    contiguous = np.ascontiguousarray(coordinates)
    digest = hashlib.sha256()
    header = _canonical_json_bytes(
        {
            "domain": ("agent.visualization.umap-leiden-data.v1" if labels
                       else "agent.visualization.umap-coordinate-data.v1"),
            "shape": tuple(int(value) for value in contiguous.shape),
            "dtype": contiguous.dtype.str,
            "cell_ids_sha256": _ordered_strings_digest(
                cell_ids, domain="agent.visualization.umap-cell-ids.v1"
            ),
            "labels_sha256": _ordered_strings_digest(
                labels, domain="agent.visualization.umap-leiden-labels.v1"
            ),
        }
    )
    digest.update(len(header).to_bytes(8, "big"))
    digest.update(header)
    digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def _evidence_path(value: str | Path | AnalysisEvidenceResult) -> Path:
    if isinstance(value, Mapping):
        path = value.get("evidence_path")
        if not isinstance(path, str) or not path:
            raise AnalysisVisualizationError(
                "VISUALIZATION_EVIDENCE_INVALID",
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
    verification = verify_analysis_evidence(run_result, evidence, registry=registry)
    if not verification.passed:
        code = (
            verification.error.code
            if verification.error is not None
            else "VISUALIZATION_EVIDENCE_INVALID"
        )
        raise AnalysisVisualizationError(
            code,
            "Visualization requires valid freshly verified AnalysisEvidence.",
        )
    path = _evidence_path(evidence)
    try:
        payload_bytes = path.read_bytes()
        parsed = json.loads(
            payload_bytes.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except Exception as exc:
        raise AnalysisVisualizationError(
            "VISUALIZATION_EVIDENCE_INVALID",
            "Verified analysis evidence could not be strictly loaded.",
        ) from exc
    if not isinstance(parsed, dict):
        raise AnalysisVisualizationError(
            "VISUALIZATION_EVIDENCE_INVALID",
            "Verified analysis evidence must contain one JSON object.",
        )
    run = parsed.get("run")
    if (
        parsed.get("schema_version") != ANALYSIS_EVIDENCE_SCHEMA_VERSION
        or parsed.get("artifact_type") != ANALYSIS_EVIDENCE_ARTIFACT_TYPE
        or parsed.get("status") != "success"
        or not isinstance(run, dict)
        or run.get("run_id") != run_result.run_id
        or run.get("request_id") != run_result.request_id
        or run_result.plan is None
        or run.get("plan_id") != run_result.plan.plan_id
    ):
        raise AnalysisVisualizationError(
            "VISUALIZATION_EVIDENCE_INVALID",
            "Verified analysis evidence has inconsistent source identity.",
        )
    digest = _sha256_bytes(payload_bytes)
    if isinstance(evidence, Mapping) and digest != evidence.get("evidence_sha256"):
        raise AnalysisVisualizationError(
            "EVIDENCE_SHA256_MISMATCH",
            "Verified analysis evidence differs from its authoritative digest.",
        )
    return _EvidenceSnapshot(
        path=path,
        sha256=digest,
        payload=parsed,
        run_id=run_result.run_id,
        request_id=run_result.request_id,
        plan_id=run_result.plan.plan_id,
        cell_results=_cell_results(run_result),
        qc_inputs=_run_qc_inputs(run_result),
    )


def _cell_results(run_result):
    """Use the common capability contract on freshly verified execution records."""
    from agent.tools.analysis.cell_result import describe, file, unit_input_step, unresolved_grouping
    from agent.schemas import StepOutputRef
    rows = {s.step_id: s for s in run_result.steps}
    planned = {s.step_id: s for s in run_result.plan.steps}
    views, visiting = {}, set()
    def view(sid):
        if sid in views:
            return views[sid]
        if sid in visiting:
            raise ValueError('Cyclic scientific figure ancestry')
        visiting.add(sid)
        step = rows[sid]
        desc = describe(step.tool_name, step.result) if step.result is not None else None
        if desc is None:
            visiting.remove(sid)
            return None
        artifact = file(step.tool_name, step.result)
        origin, grouping = artifact['sha256'], None
        identity = step.result.get('source_identity', {}).get('sha256')
        cell_origin = (identity or artifact['sha256']) if desc['preserves_cell_identity'] else artifact['sha256']
        if desc['grouping']:
            grouping = dict(**artifact, field=desc['grouping'], step_id=sid, tool_name=step.tool_name)
        if desc['preserves_counts']:
            origin = identity or step.resolved_arguments.get('source_sha256')
        argument = desc['input_argument']
        first = unit_input_step(sid, argument, planned, rows)
        ref = first.arguments.get(argument)
        if isinstance(ref, StepOutputRef):
            parent = rows[ref.step_id]
            if (ref.step_id not in first.depends_on
                    or parent.result[ref.output_key] != step.resolved_arguments[argument]):
                raise ValueError('Figure source ancestry changed')
            parent_view = view(ref.step_id)
            if parent_view is not None:
                if identity and identity != parent_view['file']['sha256']:
                    raise ValueError('Figure source digest changed')
                # Cell ancestry survives representation transforms; original
                # count authority does not. Coordinate consumers still check
                # the actual exact ordered cell axis before joining labels.
                if desc['preserves_cell_identity']:
                    cell_origin = parent_view['cell_source_sha256']
                if desc['preserves_counts']:
                    origin = parent_view['source_sha256']
                    if not unresolved_grouping(step.tool_name, step.result):
                        grouping = grouping or parent_view['groups']
        result = dict(**desc, file=artifact, source_sha256=origin,
                      cell_source_sha256=cell_origin, groups=grouping)
        views[sid] = result
        visiting.remove(sid)
        return result
    for sid in rows:
        view(sid)
    return views


def _first_occurrence(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


def _rgb_hex(red: float, green: float, blue: float) -> str:
    channels = tuple(
        min(255, max(0, int(round(component * 255.0))))
        for component in (red, green, blue)
    )
    return "#" + "".join(f"{value:02x}" for value in channels)


def _categorical_palette(count: int) -> tuple[str, ...]:
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("Palette size must be a positive integer.")
    colors = list(_PRIMARY_PALETTE[:count])
    golden_ratio = 0.6180339887498949
    for extension_index in range(max(0, count - len(_PRIMARY_PALETTE))):
        hue = (0.08333333333333333 + extension_index * golden_ratio) % 1.0
        saturation = (0.68, 0.82, 0.58)[extension_index % 3]
        value = (0.88, 0.76)[(extension_index // 3) % 2]
        colors.append(_rgb_hex(*colorsys.hsv_to_rgb(hue, saturation, value)))
    return tuple(colors)


def _original_point_size(n_cells: int) -> float:
    """Retained for t-SNE and verification of existing version 3 UMAPs."""
    return max(1.0, min(12.0, 12000.0 / n_cells))


def _source_artifact(
    artifacts: Sequence[object], *, step_id: str, kind: str, tool_name: str
) -> Mapping[str, JsonValue]:
    matches = [
        value
        for value in artifacts
        if isinstance(value, Mapping)
        and value.get("producing_step_id") == step_id
        and value.get("artifact_kind") == kind
    ]
    if len(matches) != 1:
        raise AnalysisVisualizationError(
            "VISUALIZATION_SOURCE_BINDING_INVALID",
            "A supported figure requires exactly one explicit evidence artifact.",
        )
    artifact = matches[0]
    required = {
        "producing_step_id",
        "tool_name",
        "result_field",
        "artifact_kind",
        "artifact_path",
        "integrity",
    }
    if (
        set(artifact) != required
        or artifact.get("tool_name") != tool_name
        or not isinstance(artifact.get("artifact_path"), str)
        or not artifact.get("artifact_path")
        or not isinstance(artifact.get("integrity"), Mapping)
    ):
        raise AnalysisVisualizationError(
            "VISUALIZATION_SOURCE_BINDING_INVALID",
            "A supported figure has invalid evidence artifact metadata.",
        )
    copied = _plain_json(artifact)
    assert isinstance(copied, Mapping)
    return copied




def _metric_data(facts: Mapping[str, object]) -> _MetricData:
    values: list[float] = []
    for name, key in zip(_METRIC_ORDER, _METRIC_FACT_KEYS, strict=True):
        value = facts.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AnalysisVisualizationError(
                "VISUALIZATION_SOURCE_INVALID",
                "Clustering evaluation evidence lacks a required metric.",
            )
        score = float(value)
        lower = -1.0 if name in {"ARI", "AMI"} else 0.0
        if not math.isfinite(score) or not lower <= score <= 1.0:
            raise AnalysisVisualizationError(
                "VISUALIZATION_SOURCE_INVALID",
                "Clustering evaluation evidence contains an invalid metric.",
            )
        values.append(score)
    return _MetricData(_METRIC_ORDER, tuple(values))




def _figure_identity(ordinal: int, kind: str, step_id: str) -> tuple[str, str]:
    step_hash = hashlib.sha256(step_id.encode("utf-8")).hexdigest()[:12]
    figure_id = f"{ordinal:03d}_{kind}_{step_hash}"
    return figure_id, f"{figure_id}.png"


def _supported_figure_sources(
    snapshot: _EvidenceSnapshot, *, automatic_coordinates=True,
) -> tuple[tuple[str, str, str, Mapping[str, object]], ...]:
    workflow = snapshot.payload.get("workflow")
    steps = snapshot.payload.get("steps")
    if (
        not isinstance(workflow, Mapping)
        or not isinstance(workflow.get("ordered_steps"), list)
        or not isinstance(steps, list)
    ):
        raise AnalysisVisualizationError(
            "VISUALIZATION_EVIDENCE_INVALID",
            "Verified evidence lacks its workflow projection.",
        )
    step_records: dict[str, Mapping[str, object]] = {}
    for value in steps:
        if not isinstance(value, Mapping) or not isinstance(value.get("step_id"), str):
            raise AnalysisVisualizationError(
                "VISUALIZATION_EVIDENCE_INVALID",
                "Verified evidence has invalid step metadata.",
            )
        step_id = str(value["step_id"])
        if step_id in step_records:
            raise AnalysisVisualizationError(
                "VISUALIZATION_EVIDENCE_INVALID",
                "Verified evidence has duplicate step metadata.",
            )
        step_records[step_id] = value

    supported: list[tuple[str, str, str, Mapping[str, object]]] = []
    for ordered_step in workflow["ordered_steps"]:
        if not isinstance(ordered_step, Mapping):
            raise AnalysisVisualizationError(
                "VISUALIZATION_EVIDENCE_INVALID",
                "Verified evidence has invalid workflow metadata.",
            )
        step_id = ordered_step.get("step_id")
        tool_name = ordered_step.get("tool_name")
        if not isinstance(step_id, str) or not isinstance(tool_name, str):
            raise AnalysisVisualizationError(
                "VISUALIZATION_EVIDENCE_INVALID",
                "Verified evidence has invalid workflow identity.",
            )
        kind = _FIGURE_KIND_BY_TOOL.get(tool_name)
        capability = snapshot.cell_results.get(step_id)
        if (automatic_coordinates and capability is not None and capability['coordinates']
                and capability.get('coordinate_method') != 'tl.tsne'):
            kind = 'umap_leiden' if capability['groups'] else 'umap_coordinates'
        if kind is None:
            continue
        step = step_records.get(step_id)
        if step is None or step.get("tool_name") != tool_name:
            raise AnalysisVisualizationError(
                "VISUALIZATION_EVIDENCE_INVALID",
                "Verified evidence workflow and step metadata disagree.",
            )
        facts = step.get("facts")
        if not isinstance(facts, Mapping):
            raise AnalysisVisualizationError(
                "VISUALIZATION_EVIDENCE_INVALID",
                "Verified evidence lacks supported step facts.",
            )
        supported.append((step_id, tool_name, kind, step))
    return tuple(supported)


def _derive_figure_projections(
    snapshot: _EvidenceSnapshot, *, annotation_figures=True, qc_figures=True,
    marker_activity_figures=True, automatic_coordinates=True, umap_version=4,
) -> tuple[_FigureProjection, ...]:
    artifacts = snapshot.payload.get("artifacts")
    if not isinstance(artifacts, list):
        raise AnalysisVisualizationError(
            "VISUALIZATION_EVIDENCE_INVALID",
            "Verified evidence lacks its artifact projection.",
        )

    projections: list[_FigureProjection] = []
    for step_id, tool_name, kind, step in _supported_figure_sources(snapshot, automatic_coordinates=automatic_coordinates):
        if tool_name == "annotate_scATAC_cell_types":
            continue
        facts = step["facts"]
        assert isinstance(facts, Mapping)
        ordinal = len(projections) + 1
        additional_sources = ()
        capability = snapshot.cell_results.get(step_id)
        if (automatic_coordinates and capability is not None and capability['coordinates']
                and capability.get('coordinate_method') != 'tl.tsne'):
            source = _source_artifact(
                artifacts,
                step_id=step_id,
                kind="native_matrix_h5ad",
                tool_name=tool_name,
            )
            path = Path(str(source["artifact_path"])).expanduser().resolve()
            from agent.tools.analysis.categorical import coordinates, observations, require_same_cells
            try:
                ids, xy = coordinates(path, capability['file']['sha256'], capability['coordinates'])
                grouping, labels = capability['groups'], ()
                if grouping is not None:
                    other, values = observations(grouping['path'], grouping['sha256'], grouping['field'])
                    require_same_cells(ids, other)
                    if values.isna().any():
                        raise ValueError('Accepted clustering contains missing labels')
                    labels = tuple(map(str, values))
                    additional_sources = (_source_artifact(artifacts, step_id=grouping['step_id'],
                        kind='native_matrix_h5ad', tool_name=grouping['tool_name']),)
            except AnalysisVisualizationError:
                raise
            except (ValueError, OSError, TypeError) as exc:
                raise AnalysisVisualizationError('VISUALIZATION_SOURCE_INVALID',
                    'Pinned native coordinates or categories are unavailable or invalid.') from exc
            categories = _first_occurrence(labels)
            size = _original_point_size if umap_version == 3 else umap_point_size
            data = _UmapData(ids, xy, labels, categories, _categorical_palette(len(categories)) if categories else (),
                             size(len(ids)), label_title=grouping['field'] if grouping else None)
            digest = _umap_plot_digest(data.cell_ids, data.coordinates, data.labels)
            legend_columns = max(1, math.ceil(len(data.categories) / 20))
            width_px = int((8.0 + 1.5 * (legend_columns - 1)) * _DPI)
            height_px = 6 * _DPI
            presentation: Mapping[str, JsonValue] = {
                "n_cells": len(data.cell_ids),
                "coordinate_shape": tuple(int(v) for v in data.coordinates.shape),
                "coordinate_dtype": str(data.coordinates.dtype),
                "cell_order_sha256": _ordered_strings_digest(
                    data.cell_ids, domain="agent.visualization.umap-cell-ids.v1"
                ),
                "leiden_labels_sha256": _ordered_strings_digest(
                    data.labels, domain="agent.visualization.umap-leiden-labels.v1"
                ),
                "category_order": data.categories,
                "palette": tuple(
                    {"category": category, "color": color}
                    for category, color in zip(
                        data.categories, data.palette, strict=True
                    )
                ),
                "palette_version": 1,
                "point_size": data.point_size,
                "alpha": _UMAP_ALPHA,
                "jitter": False,
                "subsampling": False,
                "coordinate_transform": False,
                "legend_columns": legend_columns,
            }
            if not data.labels:
                presentation = dict(presentation)
                for name in ("leiden_labels_sha256", "category_order", "palette", "palette_version"):
                    presentation.pop(name)
                presentation.update(clustering_present=False, point_color="#4477AA")
            presentation = dict(presentation, coordinate_slot=capability['coordinates'],
                grouping_slot=None if grouping is None else grouping['field'],
                source_sha256=capability['source_sha256'], projection_version=umap_version)
        elif tool_name == "evaluate_cell_clustering":
            source = _source_artifact(
                artifacts,
                step_id=step_id,
                kind="clustering_evaluation_json",
                tool_name=tool_name,
            )
            data = _metric_data(facts)
            digest = _domain_digest(
                "agent.visualization.clustering-metrics-data.v1",
                tuple(
                    {"name": name, "value": value}
                    for name, value in zip(data.names, data.values, strict=True)
                ),
            )
            width_px = 7 * _DPI
            height_px = int(4.5 * _DPI)
            presentation = {
                "metric_order": data.names,
                "metric_values": data.values,
                "y_axis": (-1.0, 1.0),
                "zero_line": True,
                "ranking": False,
                "selection": False,
            }
        figure_id, filename = _figure_identity(ordinal, kind, step_id)
        projections.append(
            _FigureProjection(
                figure_id=figure_id,
                figure_kind=kind,
                filename=filename,
                source_step_ids=(step_id,),
                source_artifacts=(source, *additional_sources),
                plotting_data_sha256=digest,
                width_px=width_px,
                height_px=height_px,
                dpi=_DPI,
                presentation=presentation,
                data=data,
            )
        )
    if annotation_figures:
        from .annotation_visualization import projections as annotation_projections
        try:
            projections.extend(annotation_projections(snapshot, marker_activity=marker_activity_figures))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise AnalysisVisualizationError("VISUALIZATION_SOURCE_INVALID", "Pinned annotation/comparison figure data are invalid.") from exc
        order = {s["step_id"]:i for i,s in enumerate(snapshot.payload["workflow"]["ordered_steps"])}
        projections.sort(key=lambda p:order[p.source_step_ids[0]])
    if qc_figures:
        for value in snapshot.qc_inputs:
            projections.extend(_qc_projection(lambda value=value: value))
        order = {s['step_id']: i for i, s in enumerate(snapshot.payload['workflow']['ordered_steps'])}
        projections.sort(key=lambda p: order[p.source_step_ids[0]])
    if not projections:
        raise AnalysisVisualizationError(
            "VISUALIZATION_NO_SUPPORTED_FIGURES",
            "Verified evidence contains no supported Milestone 7.2 figure source.",
        )
    return tuple(projections)


def _qc_input(rows):
    """Describe already accepted native measurements and their actual populations."""
    measurements = [(rid, s) for rid, s in rows if 'obs.tsse' in s.result.get('result_slots', ())]
    if not measurements:
        measurements = [(rid, s) for rid, s in rows if 'obs.n_fragment' in s.result.get('result_slots', ())]
    if not measurements:
        raise ValueError('Selected ancestry has no recorded native depth or TSSe measurements.')
    rid, main = measurements[0]
    sources = []
    def source(run_id, step, role):
        r = step.result
        item = dict(run_id=run_id, producing_step_id=step.step_id, tool_name=step.tool_name,
            artifact_kind='native_matrix_h5ad', artifact_path=r['matrix_path'],
            integrity=dict(sha256=r['matrix_sha256']), role=role)
        sources.append(item)
        return dict(path=r['matrix_path'], sha256=r['matrix_sha256'], n_cells=r['n_cells'],
                    function_name=r['function_name'])
    primary = source(rid, main, 'qc_measurements')
    profiles = []
    for run_id, step in rows:
        for slot in step.result.get('result_slots', ()):
            if slot in ('uns.TSS_profile', 'uns.frag_size_distr'):
                profiles.append(dict(source(run_id, step, 'qc_profile'), slot=slot[4:]))
    selection = next((s for _, s in rows if
        s.result.get('parameters', {}).get('population', {}).get('stage') == 'native_cell_filter'), None)
    thresholds = {} if selection is None else dict(selection.result['parameters']['effective_native_parameters'])
    return dict(primary=primary, profiles=profiles, sources=sources, thresholds=thresholds,
        selected_cells=None if selection is None else selection.result['n_cells'])


def _run_qc_inputs(run):
    from agent.schemas import StepOutputRef
    steps = {s.step_id: s for s in run.steps}; planned = {s.step_id: s for s in run.plan.steps}
    native = [s for s in run.steps if s.tool_name == 'run_snapatac2' and s.result.get('matrix_path')]
    candidates = [s for s in native if 'obs.tsse' in s.result.get('result_slots', ())]
    if not candidates:
        candidates = [s for s in native if 'obs.n_fragment' in s.result.get('result_slots', ())]
    def ancestry(step):
        rows = []
        while step.tool_name == 'run_snapatac2' and step.result.get('matrix_path'):
            rows.append((run.run_id, step))
            ref = planned[step.step_id].arguments.get('input_path')
            if not isinstance(ref, StepOutputRef): break
            parent = steps[ref.step_id]
            if parent.result[ref.output_key] != step.resolved_arguments['input_path']:
                raise ValueError('QC input differs from recorded dependency.')
            step = parent
        return rows
    result = []
    measured = [s for s in native if s.result.get('parameters', {}).get('population', {}).get('stage') == 'native_cell_filter'
                or any(slot in s.result.get('result_slots', ()) for slot in ('uns.frag_size_distr', 'uns.TSS_profile'))]
    for step in candidates:
        downstream = [ancestry(s) for s in measured if any(p.step_id == step.step_id for _, p in ancestry(s))]
        leaves = [rows for rows in downstream if not any(
            rows[0][1].step_id in {p.step_id for _, p in other[1:]} for other in downstream)]
        result.extend(_qc_input(rows) for rows in leaves or [ancestry(step)])
    return tuple(result)


def _qc_projection(read_sources):
    """Descriptive plots from pinned obs/uns only; X and fragment arrays stay unread."""
    import h5py
    from anndata.io import read_elem
    from agent.tools._file_identity import checked_file
    from agent.tools.analysis import peak_h5ad  # optional native HDF5 filters
    inputs = read_sources(); primary = inputs['primary']
    with h5py.File(checked_file(primary['path'], primary['sha256']), 'r') as handle:
        obs = read_elem(handle['obs'])
    if len(obs) != primary['n_cells'] or not obs.index.is_unique:
        raise ValueError('QC observation population differs from accepted result.')
    def numeric(name):
        if name not in obs: return None
        values = np.asarray(obs[name], dtype=float)
        return [float(v) if np.isfinite(v) else None for v in values]
    depth, tsse = numeric('n_fragment'), numeric('tsse')
    if depth is None and tsse is None:
        raise ValueError('No native QC observations are available.')
    profiles = []
    for p in inputs['profiles']:
        with h5py.File(checked_file(p['path'], p['sha256']), 'r') as handle:
            values = np.asarray(read_elem(handle['uns'][p['slot']]))
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError('Invalid saved native QC profile.')
        profiles.append(dict(slot=p['slot'], n_cells=p['n_cells'], values=values.tolist()))
    value = dict(n_cells=len(obs), cell_ids=list(map(str, obs.index)), depth=depth, tsse=tsse,
        profiles=profiles, thresholds=inputs['thresholds'], selected_cells=inputs['selected_cells'])
    digest = _domain_digest('agent.numeric-native-qc.v1', value)
    caption = ('Saved native QC observations; all finite values are plotted without refitting or filtering. '
        'Depth is displayed as log1p(unique fragments). Missing measurements are counted explicitly. '
        'Global profiles retain their own recorded producer populations; thresholds describe the selected filtering step.')
    return (_FigureProjection('qc-'+digest[:16], 'qc_metrics', 'qc-'+digest[:16]+'.png',
        tuple(dict.fromkeys(s['producing_step_id'] for s in inputs['sources'])), tuple(inputs['sources']),
        digest, 12*_DPI, 10*_DPI, _DPI,
        dict(caption=caption, n_cells=len(obs), selected_cells=inputs['selected_cells'], thresholds=inputs['thresholds'],
             delivery='accepted_native_qc', projection_version=1), _ScientificPanelData('qc_metrics', value)),)


def _render_qc(figure, value):
    axes = figure.subplots(2, 3); figure.subplots_adjust(left=.08, right=.97, bottom=.08, top=.88, hspace=.55, wspace=.45)
    figure.suptitle(f"Saved native QC — measurement population: {value['n_cells']:,} barcodes", fontsize=12)
    depth = np.asarray(value['depth'], dtype=float) if value['depth'] is not None else None
    tsse = np.asarray(value['tsse'], dtype=float) if value['tsse'] is not None else None
    for ax, values, label, threshold in [(axes[0,0],depth,'log1p(unique fragments)','min_counts'), (axes[0,1],tsse,'TSS enrichment','min_tsse')]:
        if values is None: ax.text(.1,.5,'Measurement unavailable'); ax.set_axis_off(); continue
        finite = np.isfinite(values); shown = np.log1p(values[finite]) if threshold == 'min_counts' else values[finite]
        ax.hist(shown, bins=50, color='#337d9e'); ax.set(xlabel=label, ylabel='Barcodes', title=f"Finite {finite.sum():,}; missing {(~finite).sum():,}")
        for key, style in [(threshold,'--'), (threshold.replace('min_', 'max_'), ':')]:
            number = value['thresholds'].get(key)
            if number is not None:
                ax.axvline(np.log1p(number) if threshold=='min_counts' else number, color='#b43b3b', ls=style, label=f'{key}={number}')
        if ax.lines: ax.legend(fontsize=7)
    ax=axes[0,2]
    if depth is not None and tsse is not None:
        paired=np.isfinite(depth)&np.isfinite(tsse)
        ax.scatter(np.log1p(depth[paired]),tsse[paired],s=2,alpha=.4,linewidths=0)
        ax.set(xlabel='log1p(unique fragments)',ylabel='TSS enrichment',title=f'Paired measurements: {paired.sum():,}')
        for key in ('min_counts','max_counts'):
            if value['thresholds'].get(key) is not None:ax.axvline(np.log1p(value['thresholds'][key]),color='#b43b3b',ls='--')
        for key in ('min_tsse','max_tsse'):
            if value['thresholds'].get(key) is not None:ax.axhline(value['thresholds'][key],color='#b43b3b',ls='--')
    else:ax.text(.1,.5,'Paired measurements unavailable');ax.set_axis_off()
    for ax,slot in [(axes[1,0],'frag_size_distr'),(axes[1,1],'TSS_profile')]:
        profiles=[p for p in value['profiles'] if p['slot']==slot]
        if not profiles:ax.text(.1,.5,'Saved profile unavailable');ax.set_axis_off();continue
        for p in profiles:
            values=p['values'];start=1 if slot=='frag_size_distr' else 0
            ax.plot(range(start,len(values)),values[start:],label=f"Native producer population n={p['n_cells']:,}")
        ax.set(xlabel='Fragment length (bp)' if slot=='frag_size_distr' else 'Native TSS profile array index',ylabel='Native count',title='Fragment-size profile' if slot=='frag_size_distr' else 'TSS profile');ax.legend(fontsize=6)
        if slot=='frag_size_distr':ax.text(.02,.95,'Overflow > recorded maximum: '+', '.join(str(p['values'][0]) for p in profiles),transform=ax.transAxes,va='top',fontsize=6)
    axes[1,2].set_axis_off()
    axes[1,2].text(0,.95, f"Measurement barcodes: {value['n_cells']:,}\nSelected filter output: {value['selected_cells'] if value['selected_cells'] is not None else 'not selected'}\n\nProfiles retain producer populations.\nNo QC recomputation, refiltering or\nscientific rerun.\n\nThresholds:\n"+'\n'.join(f'{k}: {v}' for k,v in value['thresholds'].items() if k in ('min_counts','max_counts','min_tsse','max_tsse')),va='top',fontsize=8)


def _cell_overlay_projection(read_sources, *, umap_version=4) -> tuple[_FigureProjection, ...]:
    """Categorical presentation of explicitly qualified, unchanged coordinates.

    The application reader binds accepted sources; the existing categorical
    owner supplies typed labels. This composer performs no scientific join.
    """
    return (_cell_plot(read_sources(), umap_version=umap_version),)


def _cell_plot(value, *, umap_version=4):
    from agent.tools.analysis.categorical import _labels, is_continuous
    xy, ids = value['coordinates'], value['cell_ids']
    method = value['sources'][0].get('coordinate_method', 'UMAP')
    kind = 'tsne' if method == 't-SNE' else 'umap'
    size = _original_point_size if kind == 'tsne' or umap_version == 3 else umap_point_size
    point_size = size(len(ids))
    request_index = value.get('request_index')
    requested = {} if request_index is None else dict(requested_plot_indices=[request_index])
    if value['labels'] is None:
        digest = _umap_plot_digest(ids, xy, ())
        figure_id = kind + '-coordinates-' + digest[:16]
        return _FigureProjection(figure_id, kind + '_coordinates', figure_id + '.png',
            (value['sources'][0]['producing_step_id'],), tuple(value['sources']), digest, 8*_DPI, 6*_DPI, _DPI,
            dict(n_cells=len(ids), coordinate_shape=tuple(xy.shape), coordinate_dtype=str(xy.dtype),
                 legend_columns=1, correspondence=value['correspondence'], delivery='accepted_cell_overlay', **requested),
            _UmapData(ids, xy, (), (), (), point_size, coordinate_method=method))
    if is_continuous(value['labels']):
        values = value['labels'].to_numpy(dtype=float, na_value=np.nan)
        finite = np.isfinite(values)
        encoded = [float(v) if np.isfinite(v) else
                   '+inf' if np.isposinf(v) else '-inf' if np.isneginf(v) else None for v in values]
        digest = _umap_plot_digest(ids, xy, tuple(json.dumps(item) for item in encoded))
        identity = _sha256_bytes(_canonical_json_bytes([digest, value['sources'], request_index]))
        figure_id = kind + '-continuous-' + identity[:16]
        data = _UmapData(ids, xy, (), (), (), point_size,
                         value['field'].split(':', 1)[-1], coordinate_method=method, continuous_values=values)
        return _FigureProjection(figure_id, kind + '_continuous', figure_id + '.png',
            tuple(s['producing_step_id'] for s in value['sources'] if 'producing_step_id' in s),
            tuple(value['sources']), digest, 8*_DPI, 6*_DPI, _DPI,
            dict(n_cells=len(ids), continuous_field=value['field'], finite_count=int(finite.sum()),
                 nonfinite_count=int((~finite).sum()), correspondence=value['correspondence'],
                 coordinate_reused=True, legend_columns=1, delivery='accepted_cell_overlay', **requested), data)
    tokens, labels, ordered = _labels(value['labels'])
    missing = '{"missing":true}'
    values = tuple(missing if t is None else t for t in tokens)
    observed = set(tokens)
    categories = tuple(t for t in labels if t in observed)
    display = [str(labels[t]) for t in categories]
    if len(set(display)) != len(display):
        display = [json.dumps(labels[t], ensure_ascii=False) for t in categories]
    if None in tokens:
        categories += (missing,)
        display.append('Missing label (not an assigned category)')
    palette = _categorical_palette(len(categories))
    data = _UmapData(ids, xy, values, categories, palette, point_size,
                     (value['field'] if request_index is None else value['field'].split(':', 1)[-1]),
                     tuple(display), method)
    columns = max(1, math.ceil(len(categories) / 20))
    presentation = dict(n_cells=len(ids), coordinate_shape=tuple(xy.shape), coordinate_dtype=str(xy.dtype),
        coordinate_transform=False, coordinate_reused=True, jitter=False, subsampling=False,
        category_order=[dict(value=None if t == missing else labels[t], missing=t == missing)
                        for t in categories], category_display=display,
        categorical_field=value['field'], ordered_categories=ordered,
        correspondence=value['correspondence'], palette=[dict(category=t, color=c)
            for t,c in zip(categories,palette)], point_size=data.point_size,
        alpha=_UMAP_ALPHA, legend_columns=columns,
        delivery='accepted_cell_overlay', **requested)
    if kind == 'umap' and umap_version == 4:
        presentation['projection_version'] = umap_version
    digest = _umap_plot_digest(ids, xy, values)
    # Single-overlay publications predate the indexed request identity.
    identity = digest if request_index is None else _sha256_bytes(
        _canonical_json_bytes([digest, value['sources'], request_index]))
    figure_id = 'cell-overlay-' + identity[:16]
    return _FigureProjection(figure_id, kind + '_categorical', figure_id + '.png',
        tuple(s['producing_step_id'] for s in value['sources']
              if s['role'] == 'categories' and 'producing_step_id' in s),
        tuple(value['sources']), digest, int((8 + 1.5*(columns-1))*_DPI), 6*_DPI, _DPI, presentation, data)


def _coordinate_plot_projections(read_sources):
    layout, values = read_sources()
    plots = tuple(_cell_plot(value) for value in values)
    if layout == 'separate':
        return tuple({p.figure_id: p for p in plots}.values())
    sources = [plots[0].source_artifacts[0], *(p.source_artifacts[1] for p in plots)]
    digest = _sha256_bytes(_canonical_json_bytes([p.plotting_data_sha256 for p in plots]))
    identity = 'cell-panels-' + _sha256_bytes(_canonical_json_bytes([digest, sources]))[:16]
    columns = min(2, len(plots))
    return (_FigureProjection(identity, plots[0].figure_kind, identity + '.png',
        tuple(dict.fromkeys(s['producing_step_id'] for s in sources if 'producing_step_id' in s)),
        tuple(sources), digest, max(p.width_px for p in plots)*columns,
        plots[0].height_px*math.ceil(len(plots)/columns), _DPI,
        dict(delivery='accepted_cell_overlay', layout='panels', panels=[p.presentation for p in plots],
             requested_plot_indices=[i for p in plots for i in p.presentation['requested_plot_indices']],
             correspondence=plots[0].presentation['correspondence']),
        _ScientificPanelData('coordinate_panels', plots)),)


def get_supported_visualization_kinds(
    run_result: AgentRunResult,
    evidence: str | Path | AnalysisEvidenceResult,
    *,
    registry: ToolRegistry,
    automatic_coordinates: bool = True,
) -> tuple[str, ...]:
    """Return ordered M7.2 figure kinds supported by freshly verified evidence.

    This capability query reads only the verified evidence projection after the
    accepted M7.1 verification boundary.  It does not render figures, inspect
    visualization output directories, or invoke scientific tool callables.
    """

    if not isinstance(run_result, AgentRunResult):
        raise TypeError("`run_result` must be an AgentRunResult.")
    if not isinstance(registry, ToolRegistry):
        raise TypeError("`registry` must be a ToolRegistry.")
    snapshot = _verified_evidence_snapshot(run_result, evidence, registry)
    return (('qc_metrics',) if snapshot.qc_inputs else ()) + tuple(
        kind for _, _, kind, _ in _supported_figure_sources(snapshot, automatic_coordinates=automatic_coordinates)
    )


def _renderer_contract(*, include_fallback: bool = True) -> Mapping[str, JsonValue]:
    try:
        font_path = Path(
            font_manager.findfont(
                font_manager.FontProperties(family=[_FONT_FAMILY]),
                fallback_to_default=False,
            )
        ).resolve()
        font_sha256 = _sha256_file(font_path)
        matplotlib_version = importlib.metadata.version("matplotlib")
        fallback = matplotlib_fallback() if include_fallback else None
        fallback_fonts = []
        if fallback:
            for weight in ("normal", "bold"):
                path = Path(font_manager.findfont(
                    font_manager.FontProperties(family=[fallback], weight=weight),
                    fallback_to_default=False,
                )).resolve()
                fallback_fonts.append({"family": fallback, "weight": weight,
                                       "path": str(path), "sha256": _sha256_file(path)})
    except Exception as exc:
        raise AnalysisVisualizationError(
            "VISUALIZATION_RENDERER_UNAVAILABLE",
            "The fixed Matplotlib renderer/font contract is unavailable.",
        ) from exc
    return {
        "backend": "Agg",
        "matplotlib_version": matplotlib_version,
        "numpy_version": np.__version__,
        "freetype_version": str(ft2font.__freetype_version__),
        "font_family": _FONT_FAMILY,
        "font_path": str(font_path),
        "font_sha256": font_sha256,
        **({"fallback_fonts": fallback_fonts} if fallback_fonts else {}),
        "png_metadata": {"Software": f"Agent plotting spec v{PLOTTING_SPEC_VERSION}"},
        "reproducibility_scope": "recorded_renderer_font_software_contract",
    }


def _render_umap(figure: Figure, data: _UmapData, *, legend_columns: int, box=(0, 0, 1, 1)) -> None:
    x, y, width, height = box
    axes = figure.add_axes((x + .08*width, y + .12*height, .62*width, .78*height))
    if data.continuous_values is not None:
        values = data.continuous_values
        finite = np.isfinite(values)
        xy = data.coordinates
        if (~finite).any():
            axes.scatter(*xy[~finite].T, color='#aaaaaa', s=data.point_size, linewidths=0,
                         label=f'Unavailable ({(~finite).sum():,})')
            axes.legend(loc='best', frameon=False)
        if finite.any():
            plot = axes.scatter(*xy[finite].T, c=values[finite], cmap='viridis',
                                s=data.point_size, linewidths=0)
            scale = figure.add_axes((x + .75*width, y + .20*height, .026*width, .60*height))
            figure.colorbar(plot, cax=scale, label=data.label_title)
        axes.set(xlabel=data.coordinate_method + ' 1', ylabel=data.coordinate_method + ' 2',
                 title=f'{data.coordinate_method} by {data.label_title}', xticks=(), yticks=())
        return
    color_by_category = dict(zip(data.categories, data.palette, strict=True))
    colors = [color_by_category[label] for label in data.labels] if data.labels else "#4477AA"
    axes.scatter(
        data.coordinates[:, 0],
        data.coordinates[:, 1],
        c=colors,
        s=data.point_size,
        alpha=_UMAP_ALPHA,
        linewidths=0.0,
        edgecolors="none",
    )
    axes.set_xlabel(data.coordinate_method + " 1")
    axes.set_ylabel(data.coordinate_method + " 2")
    axes.set_xticks(())
    axes.set_yticks(())
    axes.set_title(data.coordinate_method + (" by " + (data.label_title or "Leiden cluster")
                   if data.labels else " coordinates"))
    if not data.labels:
        return
    legend_labels = data.category_labels or data.categories
    handles = [
        Line2D(
            (),
            (),
            marker="o",
            linestyle="none",
            markerfacecolor=color,
            markeredgewidth=0.0,
            markersize=5.0,
            label=category,
        )
        for category, color in zip(legend_labels, data.palette, strict=True)
    ]
    figure.legend(
        handles=handles,
        labels=list(legend_labels),
        loc="center left",
        bbox_to_anchor=(x + .72*width, y + .5*height),
        frameon=False,
        ncol=legend_columns,
        fontsize=7.0,
        title=data.label_title or "Leiden",
    )


def _render_metrics(figure: Figure, data: _MetricData) -> None:
    axes = figure.add_axes((0.1, 0.16, 0.86, 0.74))
    positions = np.arange(len(data.names))
    bars = axes.bar(positions, data.values, color=_METRIC_COLORS, width=0.68)
    axes.axhline(0.0, color="#333333", linewidth=0.8)
    axes.set_ylim(-1.0, 1.0)
    axes.set_xticks(positions, data.names)
    axes.set_ylabel("Score")
    axes.set_title("Clustering evaluation metrics")
    axes.grid(axis="y", color="#dddddd", linewidth=0.6)
    axes.set_axisbelow(True)
    for bar, value in zip(bars, data.values, strict=True):
        offset = 0.035 if value >= 0 else -0.035
        vertical = "bottom" if value >= 0 else "top"
        axes.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + offset,
            f"{value:.3f}",
            ha="center",
            va=vertical,
            fontsize=8.0,
        )




def _render_figure(projection: _FigureProjection, path: Path) -> None:
    figure = Figure(
        figsize=(projection.width_px / projection.dpi, projection.height_px / projection.dpi),
        dpi=projection.dpi,
    )
    FigureCanvasAgg(figure)
    with rc_context(_RC_PARAMS), matplotlib_fonts():
        if isinstance(projection.data, _UmapData):
            legend_columns = projection.presentation.get("legend_columns")
            if not isinstance(legend_columns, int):  # pragma: no cover - internal invariant
                raise RuntimeError("Invalid UMAP legend specification.")
            _render_umap(figure, projection.data, legend_columns=legend_columns)
        elif isinstance(projection.data, _MetricData):
            _render_metrics(figure, projection.data)
        elif isinstance(projection.data, _ScientificPanelData):
            if projection.data.kind == 'qc_metrics':
                _render_qc(figure, projection.data.value)
            elif projection.data.kind == 'coordinate_panels':
                plots = projection.data.value
                columns = min(2, len(plots))
                rows = math.ceil(len(plots)/columns)
                for index, plot in enumerate(plots):
                    _render_umap(figure, plot.data, legend_columns=plot.presentation['legend_columns'],
                                 box=(index % columns / columns, 1-(index//columns+1)/rows, 1/columns, 1/rows))
            else:
                from .annotation_visualization import render
                render(figure, projection.data)
        else:
            raise ValueError("Unknown scientific figure data")
        try:
            figure.savefig(
                path,
                format="png",
                dpi=projection.dpi,
                metadata={"Software": f"Agent plotting spec v{PLOTTING_SPEC_VERSION}"},
            )
        finally:
            figure.clear()
    try:
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
    except OSError as exc:
        raise AnalysisVisualizationError(
            "VISUALIZATION_RENDER_FAILED",
            "A visualization figure could not be safely persisted.",
        ) from exc


def _png_dimensions(path: Path) -> tuple[int, int]:
    try:
        with path.open("rb") as handle:
            header = handle.read(24)
    except OSError as exc:
        raise AnalysisVisualizationError(
            "VISUALIZATION_FIGURE_INVALID",
            "A visualization figure could not be read.",
        ) from exc
    if (
        len(header) != 24
        or header[:8] != _PNG_SIGNATURE
        or header[12:16] != b"IHDR"
        or struct.unpack(">I", header[8:12])[0] != 13
    ):
        raise AnalysisVisualizationError(
            "VISUALIZATION_FIGURE_INVALID",
            "A visualization figure is not a valid PNG artifact.",
        )
    return struct.unpack(">II", header[16:24])


def _figure_manifest_record(
    projection: _FigureProjection, png_sha256: str
) -> Mapping[str, object]:
    return {
        "figure_id": projection.figure_id,
        "figure_kind": projection.figure_kind,
        "relative_path": f"figures/{projection.filename}",
        "source_step_ids": projection.source_step_ids,
        "source_artifacts": projection.source_artifacts,
        "plotting_data_sha256": projection.plotting_data_sha256,
        "plotting_spec_version": PLOTTING_SPEC_VERSION,
        "png_sha256": png_sha256,
        "format": "png",
        "width_px": projection.width_px,
        "height_px": projection.height_px,
        "dpi": projection.dpi,
        "presentation": projection.presentation,
    }


def _bundle_payload(
    projections: Sequence[_FigureProjection],
    png_digests: Mapping[str, str],
    renderer: Mapping[str, JsonValue],
) -> Mapping[str, object]:
    overlay = any(value.presentation.get('delivery') == 'accepted_cell_overlay' for value in projections)
    return {
        "artifact_type": ANALYSIS_VISUALIZATION_ARTIFACT_TYPE,
        "status": "success",
        "figure_set": {
            "n_figures": len(projections),
            **({"annotation_projection_version": 2} if any(isinstance(p.data, _ScientificPanelData) and p.data.kind not in ('qc_metrics', 'coordinate_panels') for p in projections) else {}),
            **({"numeric_qc_projection_version": 1} if any(p.figure_kind == 'qc_metrics' for p in projections) else {}),
            **({"marker_activity_projection_version": 1} if any(p.figure_kind == 'marker_activity_umap' for p in projections) else {}),
            "expected_figure_ids": tuple(value.figure_id for value in projections),
            "figure_order": "explicit_accepted_sources" if overlay else "verified_workflow_topological_order",
        },
        "figures": tuple(
            _figure_manifest_record(value, png_digests[value.figure_id])
            for value in projections
        ),
        "plotting": {
            "spec_version": PLOTTING_SPEC_VERSION,
            "renderer": renderer,
        },
        "publication": {
            "bundle_directory": ANALYSIS_VISUALIZATION_BUNDLE_DIRNAME,
            "completion_marker": ANALYSIS_VISUALIZATION_MANIFEST_FILENAME,
            "strategy": "staged_directory_with_backup_rollback",
            "nonempty_directory_exchange_universally_atomic": False,
        },
    }


def _manifest_payload(snapshot, projections, png_digests, renderer, *, automatic_coordinates=True):
    """Describe the current Run-owned figure bundle."""
    overlay = any(value.presentation.get('delivery') == 'accepted_cell_overlay' for value in projections)
    payload = _bundle_payload(projections, png_digests, renderer)
    if not automatic_coordinates:
        payload['figure_set']['automatic_coordinates'] = False
    return dict(payload, schema_version=ANALYSIS_VISUALIZATION_SCHEMA_VERSION,
        source=dict(run_id=snapshot.run_id, request_id=snapshot.request_id, plan_id=snapshot.plan_id,
            evidence_path=str(snapshot.path), evidence_sha256=snapshot.sha256,
            evidence_schema_version=ANALYSIS_EVIDENCE_SCHEMA_VERSION,
            evidence_artifact_type=ANALYSIS_EVIDENCE_ARTIFACT_TYPE),
        validation={
            "fresh_evidence_verified_before_extraction": True,
            "fresh_evidence_verified_before_publication": True,
            "explicit_evidence_artifacts_only": not overlay,
            **({'explicit_accepted_sources_and_ordered_cells': True} if overlay else {}),
            "scientific_tools_invoked": False,
            "raw_scatac_matrix_accessed": False,
            "transferred_label_umap_included": False,
            "large_scientific_payloads_in_manifest": False,
        })


def _interaction_manifest_payload(publisher, projections, png_digests, renderer):
    return dict(_bundle_payload(projections, png_digests, renderer),
        schema_version=INTERACTION_VISUALIZATION_SCHEMA_VERSION,
        publisher=dict(kind='interaction', **publisher),
        validation=dict(explicit_accepted_sources_and_ordered_cells=True,
            scientific_sources_verified_before_extraction=True,
            scientific_sources_verified_before_publication=True,
            scientific_tools_invoked=False, raw_scatac_matrix_accessed=False,
            large_scientific_payloads_in_manifest=False))


def _load_strict_manifest(path: Path) -> tuple[Mapping[str, object], bytes]:
    try:
        payload = path.read_bytes()
        parsed = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except Exception as exc:
        raise AnalysisVisualizationError(
            "VISUALIZATION_MANIFEST_MALFORMED",
            "Visualization manifest is not strict valid JSON.",
        ) from exc
    if not isinstance(parsed, dict):
        raise AnalysisVisualizationError(
            "VISUALIZATION_MANIFEST_MALFORMED",
            "Visualization manifest must contain one JSON object.",
        )
    if (
        parsed.get("schema_version") not in (
            ANALYSIS_VISUALIZATION_SCHEMA_VERSION, INTERACTION_VISUALIZATION_SCHEMA_VERSION)
        or parsed.get("artifact_type") != ANALYSIS_VISUALIZATION_ARTIFACT_TYPE
        or parsed.get("status") != "success"
    ):
        raise AnalysisVisualizationError(
            "VISUALIZATION_MANIFEST_IDENTITY_INVALID",
            "Visualization manifest identity is invalid.",
        )
    return parsed, payload


def _manifest_png_digests(
    manifest: Mapping[str, object], projections: Sequence[_FigureProjection]
) -> Mapping[str, str]:
    figures = manifest.get("figures")
    if not isinstance(figures, list) or len(figures) != len(projections):
        raise AnalysisVisualizationError(
            "VISUALIZATION_MANIFEST_SCHEMA_INVALID",
            "Visualization manifest has an invalid figure set.",
        )
    digests: dict[str, str] = {}
    for record, projection in zip(figures, projections, strict=True):
        if not isinstance(record, Mapping):
            raise AnalysisVisualizationError(
                "VISUALIZATION_MANIFEST_SCHEMA_INVALID",
                "Visualization manifest has an invalid figure record.",
            )
        figure_id = record.get("figure_id")
        digest = record.get("png_sha256")
        if figure_id != projection.figure_id or not _is_sha256(digest):
            raise AnalysisVisualizationError(
                "VISUALIZATION_MANIFEST_SCHEMA_INVALID",
                "Visualization manifest has invalid figure identity or digest metadata.",
            )
        digests[projection.figure_id] = str(digest)
    return digests


def _verify_bundle_contents(
    bundle: Path,
    manifest: Mapping[str, object],
    projections: Sequence[_FigureProjection],
    expected_manifest: Mapping[str, object],
    manifest_bytes: bytes,
) -> None:
    expected_bytes = _canonical_json_bytes(expected_manifest)
    if manifest_bytes != expected_bytes or manifest != json.loads(expected_bytes):
        raise AnalysisVisualizationError(
            "VISUALIZATION_MANIFEST_CONTENT_MISMATCH",
            "Visualization manifest differs from freshly derived plotting metadata.",
        )
    try:
        root_entries = {value.name for value in bundle.iterdir()}
        figures_dir = bundle / "figures"
        if (
            root_entries
            != {"figures", ANALYSIS_VISUALIZATION_MANIFEST_FILENAME}
            or not figures_dir.is_dir()
            or figures_dir.is_symlink()
        ):
            raise ValueError("Invalid bundle entries.")
        expected_names = {projection.filename for projection in projections}
        actual_names = {value.name for value in figures_dir.iterdir()}
        if actual_names != expected_names:
            raise ValueError("Invalid figure entries.")
        records = manifest["figures"]
        assert isinstance(records, list)
        by_id = {
            str(record["figure_id"]): record
            for record in records
            if isinstance(record, Mapping)
        }
        for projection in projections:
            path = figures_dir / projection.filename
            if not path.is_file() or path.is_symlink():
                raise ValueError("Invalid figure file.")
            record = by_id[projection.figure_id]
            if _sha256_file(path) != record["png_sha256"]:
                raise AnalysisVisualizationError(
                    "VISUALIZATION_FIGURE_SHA256_MISMATCH",
                    "A visualization PNG differs from its manifest digest.",
                )
            if _png_dimensions(path) != (projection.width_px, projection.height_px):
                raise AnalysisVisualizationError(
                    "VISUALIZATION_FIGURE_DIMENSIONS_INVALID",
                    "A visualization PNG has unexpected dimensions.",
                )
    except AnalysisVisualizationError:
        raise
    except Exception as exc:
        raise AnalysisVisualizationError(
            "VISUALIZATION_BUNDLE_INVALID",
            "Visualization bundle contains missing, renamed, or unexpected artifacts.",
        ) from exc


def _resolve_output_dir(value: str | Path) -> Path:
    if not isinstance(value, (str, Path)):
        raise TypeError("`output_dir` must be a string or pathlib.Path.")
    path = Path(value).expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise ValueError(f"Visualization output path is not a directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_bundle(
    staging: Path, destination: Path, *, overwrite: bool
) -> None:
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Visualization bundle already exists: {destination}. "
            "Use overwrite=True to replace it."
        )
    backup: Path | None = None
    parent = destination.parent
    staged_installed = False
    try:
        if destination.exists():
            backup = Path(
                tempfile.mkdtemp(
                    dir=parent,
                    prefix=".analysis_visualizations.",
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
                raise AnalysisVisualizationError(
                    "VISUALIZATION_ROLLBACK_FAILED",
                    "Visualization publication failed and rollback requires manual recovery.",
                ) from rollback_error
            raise publication_error
        if backup is not None:
            shutil.rmtree(backup)
            backup = None
            _fsync_directory(parent)
    except FileExistsError:
        raise
    except AnalysisVisualizationError:
        raise
    except Exception as exc:
        raise AnalysisVisualizationError(
            "VISUALIZATION_PUBLISH_FAILED",
            "Visualization bundle could not be published safely.",
        ) from exc


def _visualization_reference(
    visualization: str | Path | AnalysisVisualizationResult,
) -> tuple[Path, str | None]:
    if isinstance(visualization, Mapping):
        required = {
            "status",
            "manifest_path",
            "manifest_sha256",
            "bundle_path",
            "schema_version",
            "artifact_type",
            "evidence_path",
            "evidence_sha256",
            "run_id",
            "request_id",
            "plan_id",
            "n_figures",
            "figures",
        }
        if set(visualization) != required:
            raise AnalysisVisualizationError(
                "VISUALIZATION_RESULT_INVALID",
                "AnalysisVisualizationResult has an invalid schema.",
            )
        path = visualization.get("manifest_path")
        digest = visualization.get("manifest_sha256")
        if (
            visualization.get("status") != "success"
            or visualization.get("schema_version")
            != ANALYSIS_VISUALIZATION_SCHEMA_VERSION
            or visualization.get("artifact_type")
            != ANALYSIS_VISUALIZATION_ARTIFACT_TYPE
            or not isinstance(path, str)
            or not path
            or not _is_sha256(digest)
        ):
            raise AnalysisVisualizationError(
                "VISUALIZATION_RESULT_INVALID",
                "AnalysisVisualizationResult contains invalid identity metadata.",
            )
        return Path(path).expanduser().resolve(), str(digest)
    if not isinstance(visualization, (str, Path)):
        raise TypeError(
            "`visualization` must be a manifest path or AnalysisVisualizationResult."
        )
    return Path(visualization).expanduser().resolve(), None


def _build_bundle(output_dir, projections, recheck, manifest_builder, *, overwrite=False):
    """Render and atomically install either publisher's qualified projections."""
    if not isinstance(overwrite, bool):
        raise TypeError("`overwrite` must be a boolean.")
    output = _resolve_output_dir(output_dir)
    destination = output / ANALYSIS_VISUALIZATION_BUNDLE_DIRNAME
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Visualization bundle already exists: {destination}. "
            "Use overwrite=True to replace it."
        )

    if any(p.width_px * p.height_px > _MAX_FIGURE_PIXELS for p in projections):
        raise AnalysisVisualizationError('VISUALIZATION_DELIVERY_LIMIT',
            'The requested figure exceeds the supported image dimensions; no cells or labels were omitted.')
    renderer = _renderer_contract()

    staging = Path(
        tempfile.mkdtemp(
            dir=output,
            prefix=".analysis_visualizations.",
            suffix=".tmp",
        )
    )
    published = False
    try:
        figures_dir = staging / "figures"
        figures_dir.mkdir()
        png_digests: dict[str, str] = {}
        for projection in projections:
            figure_path = figures_dir / projection.filename
            _render_figure(projection, figure_path)
            if _png_dimensions(figure_path) != (
                projection.width_px,
                projection.height_px,
            ):
                raise AnalysisVisualizationError(
                    "VISUALIZATION_RENDER_FAILED",
                    "A rendered PNG has unexpected dimensions.",
                )
            if figure_path.stat().st_size > _MAX_PNG_BYTES:
                raise AnalysisVisualizationError('VISUALIZATION_DELIVERY_LIMIT',
                    'The requested PNG exceeds the supported delivery size.')
            png_digests[projection.figure_id] = _sha256_file(figure_path)
        _fsync_directory(figures_dir)
        second_projections = recheck()
        placeholder_digests = {
            projection.figure_id: "0" * 64 for projection in projections
        }
        second_placeholder_digests = {
            projection.figure_id: "0" * 64 for projection in second_projections
        }
        if _canonical_json_bytes(
            tuple(
                _figure_manifest_record(
                    projection, placeholder_digests[projection.figure_id]
                )
                for projection in projections
            )
        ) != _canonical_json_bytes(
            tuple(
                _figure_manifest_record(
                    projection,
                    second_placeholder_digests[projection.figure_id],
                )
                for projection in second_projections
            )
        ):
            raise AnalysisVisualizationError(
                "VISUALIZATION_SOURCE_CHANGED",
                "A visualization source changed during visualization preparation.",
            )
        manifest = manifest_builder(projections, png_digests, renderer)
        manifest_bytes = _canonical_json_bytes(manifest)
        manifest_path = staging / ANALYSIS_VISUALIZATION_MANIFEST_FILENAME
        with manifest_path.open("wb") as handle:
            handle.write(manifest_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        loaded, loaded_bytes = _load_strict_manifest(manifest_path)
        _verify_bundle_contents(
            staging, loaded, projections, manifest, loaded_bytes
        )
        _fsync_directory(staging)
        _publish_bundle(staging, destination, overwrite=overwrite)
        published = True
    finally:
        if not published and staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    final_manifest = destination / ANALYSIS_VISUALIZATION_MANIFEST_FILENAME
    final_bytes = final_manifest.read_bytes()
    figure_results: list[VisualizationFigureResult] = []
    for projection in projections:
        path = destination / "figures" / projection.filename
        figure_results.append(
            {
                "figure_id": projection.figure_id,
                "figure_kind": projection.figure_kind,
                "figure_path": str(path),
                "png_sha256": _sha256_file(path),
            }
        )
    return {
        "status": "success",
        "manifest_path": str(final_manifest),
        "manifest_sha256": _sha256_bytes(final_bytes),
        "bundle_path": str(destination),
        "schema_version": manifest['schema_version'],
        "artifact_type": ANALYSIS_VISUALIZATION_ARTIFACT_TYPE,
        "n_figures": len(projections),
        "figures": figure_results,
    }


def build_analysis_visualizations(
    run_result: AgentRunResult,
    evidence: str | Path | AnalysisEvidenceResult,
    output_dir: str | Path,
    *,
    registry: ToolRegistry,
    overwrite: bool = False,
    automatic_coordinates: bool = True,
) -> AnalysisVisualizationResult:
    """Publish the native Run's figures from its actual verified evidence."""
    if not isinstance(run_result, AgentRunResult):
        raise TypeError('`run_result` must be an AgentRunResult.')
    if not isinstance(registry, ToolRegistry):
        raise TypeError('`registry` must be a ToolRegistry.')
    first = _verified_evidence_snapshot(run_result, evidence, registry)
    def recheck():
        second = _verified_evidence_snapshot(run_result, evidence, registry)
        if (first.path, first.sha256, first.payload) != (second.path, second.sha256, second.payload):
            raise AnalysisVisualizationError('VISUALIZATION_EVIDENCE_CHANGED',
                'Analysis evidence changed during visualization preparation.')
        return _derive_figure_projections(second, automatic_coordinates=automatic_coordinates)
    result = _build_bundle(output_dir, _derive_figure_projections(first, automatic_coordinates=automatic_coordinates), recheck,
        lambda projections, pngs, renderer: _manifest_payload(first, projections, pngs, renderer,
                                                               automatic_coordinates=automatic_coordinates),
        overwrite=overwrite)
    return dict(result, evidence_path=str(first.path), evidence_sha256=first.sha256,
                run_id=first.run_id, request_id=first.request_id, plan_id=first.plan_id)


def build_cell_overlay_visualizations(read_sources, output_dir, *, publisher, kind='cell_overlay'):
    """Publish an Interaction's figure from existing qualified scientific inputs.

    The application reader owns source selection and correspondence. This uses
    the native figure renderer and bundle writer without any scientific Run,
    plan, evidence file or new scientific verification authority.
    """
    if (not isinstance(publisher, Mapping) or set(publisher) != {'session_id', 'turn_id'}
            or any(type(value) is not str or not value or len(value) > 256
                   or any(not character.isprintable() for character in value)
                   for value in publisher.values())):
        raise ValueError('An exact Interaction publisher is required.')
    publisher = dict(publisher)
    from .annotation_visualization import marker_activity_projection
    project = {'qc': _qc_projection, 'cell_overlay': _cell_overlay_projection,
               'marker_activity_umap': marker_activity_projection,
               'coordinate_plot': _coordinate_plot_projections}[kind]
    result = _build_bundle(output_dir, project(read_sources),
        lambda: project(read_sources),
        lambda projections, pngs, renderer: _interaction_manifest_payload(publisher, projections, pngs, renderer))
    return dict(result, publisher=dict(kind='interaction', **publisher))


def verify_analysis_visualizations(
    run_result: AgentRunResult,
    evidence: str | Path | AnalysisEvidenceResult,
    visualization: str | Path | AnalysisVisualizationResult,
    *,
    registry: ToolRegistry,
    cell_overlay=None,
) -> VerificationResult:
    """Freshly verify source evidence, plotting metadata, and persisted PNGs."""

    target_id = (
        run_result.run_id
        if isinstance(run_result, AgentRunResult)
        else "analysis-visualizations"
    )
    checks: list[VerificationCheck] = []
    try:
        if not isinstance(run_result, AgentRunResult):
            raise TypeError("`run_result` must be an AgentRunResult.")
        if not isinstance(registry, ToolRegistry):
            raise TypeError("`registry` must be a ToolRegistry.")
        snapshot = _verified_evidence_snapshot(run_result, evidence, registry)
        manifest_path, _ = _visualization_reference(visualization)
        source_manifest, _ = _load_strict_manifest(manifest_path)
        figure_set = source_manifest.get("figure_set")
        if not isinstance(figure_set, Mapping):
            raise AnalysisVisualizationError("VISUALIZATION_MANIFEST_MALFORMED", "Figure set must be an object.")
        version = figure_set.get("annotation_projection_version", 1)
        if type(version) is not int or version not in (1, 2):
            raise AnalysisVisualizationError("VISUALIZATION_SOURCE_INVALID", "Unsupported annotation projection version.")
        automatic_coordinates = figure_set.get('automatic_coordinates', True)
        if type(automatic_coordinates) is not bool:
            raise AnalysisVisualizationError("VISUALIZATION_SOURCE_INVALID", "Invalid figure selection.")
        # Reconstruct historical sizes from cell counts, never from the stored marker area.
        versions = {record['presentation'].get('projection_version', 3)
                    for record in source_manifest.get('figures', ())
                    if isinstance(record, Mapping) and isinstance(record.get('presentation'), Mapping)
                    and record.get('figure_kind') in ('umap_coordinates', 'umap_leiden', 'umap_categorical')}
        if versions not in (set(), {3}, {4}):
            raise AnalysisVisualizationError("VISUALIZATION_SOURCE_INVALID", "Invalid UMAP projection version.")
        umap_version = 3 if 3 in versions else 4
        if cell_overlay is None:
            projections = _derive_figure_projections(snapshot, annotation_figures=version == 2,
                automatic_coordinates=automatic_coordinates, umap_version=umap_version,
                qc_figures=figure_set.get('numeric_qc_projection_version') == 1,
                marker_activity_figures=figure_set.get('marker_activity_projection_version') == 1)
        else:
            projections = _cell_overlay_projection(cell_overlay, umap_version=umap_version)
        plotting = source_manifest.get('plotting')
        recorded_renderer = plotting.get('renderer') if isinstance(plotting, Mapping) else None
        renderer = _renderer_contract(include_fallback=(
            isinstance(recorded_renderer, Mapping) and 'fallback_fonts' in recorded_renderer
        ))
    except (AnalysisVisualizationError, TypeError) as exc:
        code = getattr(exc, "code", "VISUALIZATION_SOURCE_INVALID")
        checks.append(
            VerificationCheck(
                "source_evidence_freshly_verified",
                False,
                "Visualization source evidence failed fresh verification.",
            )
        )
        return VerificationResult(
            passed=False,
            target_type="analysis_visualizations",
            target_id=target_id,
            checks=tuple(checks),
            error=AgentError(
                ErrorCategory.VERIFICATION_ERROR,
                code,
                "Visualization source evidence failed verification.",
            ),
        )
    checks.append(
        VerificationCheck(
            "source_evidence_freshly_verified",
            True,
            "Source evidence and scientific artifacts passed fresh verification.",
        )
    )

    try:
        manifest_path, expected_manifest_digest = _visualization_reference(
            visualization
        )
        bundle = manifest_path.parent
        if manifest_path.name != ANALYSIS_VISUALIZATION_MANIFEST_FILENAME:
            raise AnalysisVisualizationError(
                "VISUALIZATION_RESULT_INVALID",
                "Visualization manifest has an unexpected filename.",
            )
        manifest, manifest_bytes = _load_strict_manifest(manifest_path)
        actual_manifest_digest = _sha256_bytes(manifest_bytes)
        if (
            expected_manifest_digest is not None
            and actual_manifest_digest != expected_manifest_digest
        ):
            raise AnalysisVisualizationError(
                "VISUALIZATION_MANIFEST_SHA256_MISMATCH",
                "Visualization manifest differs from its authoritative digest.",
            )
        if isinstance(visualization, Mapping):
            figures = visualization.get("figures")
            if (
                visualization.get("bundle_path") != str(bundle)
                or visualization.get("evidence_path") != str(snapshot.path)
                or visualization.get("evidence_sha256") != snapshot.sha256
                or visualization.get("run_id") != snapshot.run_id
                or visualization.get("request_id") != snapshot.request_id
                or visualization.get("plan_id") != snapshot.plan_id
                or visualization.get("n_figures") != len(projections)
                or not isinstance(figures, list)
                or len(figures) != len(projections)
            ):
                raise AnalysisVisualizationError(
                    "VISUALIZATION_RESULT_INVALID",
                    "AnalysisVisualizationResult does not match verified sources.",
                )
        png_digests = _manifest_png_digests(manifest, projections)
        if isinstance(visualization, Mapping):
            expected_figures = [
                {
                    "figure_id": projection.figure_id,
                    "figure_kind": projection.figure_kind,
                    "figure_path": str(bundle / "figures" / projection.filename),
                    "png_sha256": png_digests[projection.figure_id],
                }
                for projection in projections
            ]
            if visualization.get("figures") != expected_figures:
                raise AnalysisVisualizationError(
                    "VISUALIZATION_RESULT_INVALID",
                    "AnalysisVisualizationResult figure metadata is invalid.",
                )
        expected_manifest = _manifest_payload(
            snapshot, projections, png_digests, renderer, automatic_coordinates=automatic_coordinates
        )
        _verify_bundle_contents(
            bundle, manifest, projections, expected_manifest, manifest_bytes
        )
    except (AnalysisVisualizationError, OSError, TypeError) as exc:
        code = getattr(exc, "code", "VISUALIZATION_BUNDLE_INVALID")
        checks.append(
            VerificationCheck(
                "visualization_bundle_valid",
                False,
                "Visualization bundle failed strict verification.",
            )
        )
        return VerificationResult(
            passed=False,
            target_type="analysis_visualizations",
            target_id=target_id,
            checks=tuple(checks),
            error=AgentError(
                ErrorCategory.VERIFICATION_ERROR,
                code,
                "Visualization bundle failed verification.",
            ),
        )
    checks.append(
        VerificationCheck(
            "visualization_bundle_valid",
            True,
            "Manifest, plotting metadata, and all expected PNGs passed verification.",
        )
    )
    if expected_manifest_digest is not None:
        checks.append(
            VerificationCheck(
                "visualization_manifest_sha256_matches",
                True,
                "Visualization manifest matches its authoritative result digest.",
            )
        )
    return VerificationResult(
        passed=True,
        target_type="analysis_visualizations",
        target_id=target_id,
        checks=tuple(checks),
    )


__all__ = [
    "ANALYSIS_VISUALIZATION_ARTIFACT_TYPE",
    "ANALYSIS_VISUALIZATION_BUNDLE_DIRNAME",
    "ANALYSIS_VISUALIZATION_MANIFEST_FILENAME",
    "ANALYSIS_VISUALIZATION_SCHEMA_VERSION",
    "INTERACTION_VISUALIZATION_SCHEMA_VERSION",
    "PLOTTING_SPEC_VERSION",
    "AnalysisVisualizationError",
    "AnalysisVisualizationResult",
    "VisualizationFigureResult",
    "build_analysis_visualizations",
    "build_cell_overlay_visualizations",
    "get_supported_visualization_kinds",
    "verify_analysis_visualizations",
]
