"""Structured scientific tools."""

from .analysis import (
    CellClusteringEvaluationToolResult,
    CellLabelTransferToolResult,
    ReplicatePseudobulkToolResult,
    ReplicateDifferentialAccessibilityToolResult,
    ScATACFeatureSpaceToolResult,
    evaluate_cell_clustering,
    transfer_cell_labels,
    build_replicate_pseudobulk,
    run_replicate_differential_accessibility,
    validate_scATAC_feature_space,
)
from .data import ScATACInspection, inspect_scATAC

__all__ = [
    "CellClusteringEvaluationToolResult",
    "CellLabelTransferToolResult",
    "ReplicatePseudobulkToolResult",
    "ReplicateDifferentialAccessibilityToolResult",
    "ScATACFeatureSpaceToolResult",
    "ScATACInspection",
    "evaluate_cell_clustering",
    "inspect_scATAC",
    "transfer_cell_labels",
    "build_replicate_pseudobulk",
    "run_replicate_differential_accessibility",
    "validate_scATAC_feature_space",
]
