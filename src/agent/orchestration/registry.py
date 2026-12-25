"""Explicit allowlist and contracts for executable scientific tools."""

from __future__ import annotations

from dataclasses import dataclass, field, replace as dataclass_replace
from collections.abc import Mapping as MappingABC
import errno
from enum import Enum
from functools import cache, cached_property
import inspect
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Callable, Mapping

from agent.schemas import AgentError, ErrorCategory, StepOutputRef
from agent.tools import (
    build_replicate_pseudobulk,
    evaluate_cell_clustering,
    inspect_scATAC,
    run_replicate_differential_accessibility,
    transfer_cell_labels,
    validate_scATAC_feature_space,
)
from agent.tools.analysis.replicate_pseudobulk import M81ScientificError
from agent.tools.analysis import clustering_evaluation as evaluation_owner, label_transfer as transfer_owner
from agent.tools.analysis.differential_accessibility_backend import scientific_contract as da_scientific_contract
from agent.tools.data.scatac import scientific_contract as inspection_scientific_contract
from agent.tools.analysis.differential_accessibility import M82ScientificError
from agent.tools.analysis.differential_accessibility_backend import (
    DA_ARTIFACT_SCHEMA_VERSION,
    DA_ARTIFACT_TYPE,
    EDGER_PIPELINE_ID,
)

from .error_policy import classified_agent_error


ToolCallable = Callable[..., object]
ResultValidator = Callable[[Mapping[str, object]], None]


class UnknownToolError(LookupError):
    """Raised when a plan names a tool outside the explicit allowlist."""


class ToolArgumentError(ValueError):
    """Raised when tool arguments do not satisfy a registered contract."""


class ToolResultContractError(ValueError):
    """Raised when a tool result does not satisfy its registered contract."""


@dataclass(frozen=True)
class ErrorClassification:
    """Registry-owned classification before execution context is attached."""

    category: ErrorCategory
    code: str
    public_diagnostic: str | None = None


ExceptionClassifier = Callable[[Exception], ErrorClassification]




class PlanningToolRole(str, Enum):
    """Small descriptive vocabulary for a tool's planning-facing role."""

    OPERATION = "operation"
    INSPECTION = "inspection"
    VALIDATION = "validation"
    EVALUATION = "evaluation"


class PlanningSourceEligibility(str, Enum):
    """Non-authoritative guidance for where an argument should be bound."""

    REQUEST_INPUT_ONLY = "request_input_only"
    UPSTREAM_RESULT_ONLY = "upstream_result_only"
    REQUEST_INPUT_OR_UPSTREAM_RESULT = "request_input_or_upstream_result"


class ArtifactSemanticKind(str, Enum):
    """Bounded planning vocabulary for composable scientific artifacts."""

    MOTIF_ACCESSIBILITY = "motif_accessibility"
    MOTIF_MATCHES = "motif_matches"
    SCATAC_PEAKS = "scatac_peaks"
    DNA_SEQUENCES = "dna_sequences"
    DNA_MOTIFS = "dna_motifs"
    SCATAC_REGULATORY_REGIONS = "scatac_regulatory_regions"
    SEQUENCE_PREDICTIONS = "sequence_predictions"
    SEQUENCE_ATTRIBUTION = "sequence_attribution"
    REGULATORY_MOTIF_ANNOTATION = "regulatory_motif_annotation"
    SEQUENCE_GENERATION = "sequence_generation"
    SEQUENCE_OBSERVATIONS = "sequence_observations"
    RAW_SCATAC = "raw_scatac"
    RAW_SCATAC_SEQUENCING = "raw_scatac_sequencing"
    SCATAC_FRAGMENTS = "scatac_fragments"
    SCATAC_QC_REFERENCE = "scatac_qc_reference"
    SCATAC_BARCODE_QC = "scatac_barcode_qc"
    SCATAC_CELL_SELECTION = "scatac_cell_selection"
    SCATAC_CELL_BY_FEATURES = "scatac_cell_by_features"
    SCATAC_CELL_BY_CCRE = "scatac_cell_by_ccre"
    SCATAC_CELL_TYPE_ANNOTATION = "scatac_cell_type_annotation"
    SCATAC_LIBRARY_CONTEXT = "scatac_library_context"
    SCATAC_REFERENCE_BUNDLE = "scatac_reference_bundle"
    EPIZOO_CHECKPOINT = "epizoo_checkpoint"
    EPIZOO_EMBEDDING = "epizoo_embedding"
    CELL_EMBEDDING = "cell_embedding"
    CCRE_IDENTITY_EMBEDDINGS = "ccre_identity_embeddings"
    CCRE_REGULATORY_LANDSCAPE = "ccre_regulatory_landscape"
    MACRO_CCRE_CANDIDATES = "macro_ccre_candidates"
    GENE_SET = "gene_set"
    GO_ENRICHMENT = "go_enrichment"
    MOTIF_ENRICHMENT = "motif_enrichment"
    GWAS_ENRICHMENT = "gwas_enrichment"
    DNA_VARIANTS = "dna_variants"
    METASCAPE_REPORT = "metascape_report"
    TF_TARGET_ENRICHMENT = "tf_target_enrichment"
    VARIANT_PRIORITIZATION = "variant_prioritization"
    DNA_VARIANT_EFFECTS = "dna_variant_effects"
    ORDERED_CELL_IDS = "ordered_cell_ids"
    CLUSTERING_EVALUATION_REPORT = "clustering_evaluation_report"
    CELL_ANNOTATION = "cell_annotation"
    FEATURE_SPACE_MANIFEST = "feature_space_manifest"
    REPLICATE_PSEUDOBULK = "replicate_pseudobulk"
    DIFFERENTIAL_ACCESSIBILITY_RESULT = "differential_accessibility_result"


class PlanningProvenanceRole(str, Enum):
    """Planning-only branch identity carried by arguments or results."""

    REFERENCE = "reference"
    QUERY = "query"
    GROUND_TRUTH = "ground_truth"
    BRANCH_PRESERVING = "branch_preserving"


class SemanticLineage(str, Enum):
    """Authoritative branch identity for semantic compilation."""

    REFERENCE = "reference"
    QUERY = "query"
    GROUND_TRUTH = "ground_truth"


def _planning_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"`{name}` must be a non-empty string.")
    return value


@dataclass(frozen=True)
class ArgumentPlanningSemantics:
    """Immutable generation guidance for one registered argument."""

    description: str
    source_eligibility: PlanningSourceEligibility
    accepted_artifact_kinds: tuple[ArtifactSemanticKind, ...] = ()
    scientific_parameter: bool = False
    provenance_role: PlanningProvenanceRole | None = None
    conditional_note: str | None = None
    default_when_omitted: object = inspect.Parameter.empty
    model_value: bool = False
    conversational_choice: bool = False
    selection_options: tuple[str, ...] = ()
    planner_choice: bool = False
    conversational_exact_string: bool = False
    conversational_count: bool = False
    conversational_percentage: bool = False
    conversational_json_object: bool = False
    conversational_members: tuple[tuple[str, str], ...] = ()
    conversational_member_pattern: str | None = None
    observation_source: str | None = None
    observation_axis: str = 'obs'
    operand_message: str | None = None
    category_field: str | None = None
    waiting_on: tuple[str, ...] = ()

    @property
    def is_direct_scientific_parameter(self) -> bool:
        """Whether a parameter takes a supplied value rather than an artifact binding."""
        return (self.scientific_parameter and not self.accepted_artifact_kinds
                and self.source_eligibility is PlanningSourceEligibility.REQUEST_INPUT_ONLY)

    def __post_init__(self) -> None:
        if self.observation_axis not in ('obs', 'var', 'uns', 'obsm') or self.observation_source is None and self.observation_axis != 'obs':
            raise ValueError('Source field axes require a registered observation source.')
        _planning_text(
            self.description,
            "description",
        )
        if not isinstance(self.source_eligibility, PlanningSourceEligibility):
            raise TypeError(
                "`source_eligibility` must be a PlanningSourceEligibility."
            )
        if not isinstance(self.accepted_artifact_kinds, tuple) or not all(
            isinstance(kind, ArtifactSemanticKind)
            for kind in self.accepted_artifact_kinds
        ):
            raise TypeError(
                "`accepted_artifact_kinds` must be a tuple of "
                "ArtifactSemanticKind values."
            )
        if len(set(self.accepted_artifact_kinds)) != len(
            self.accepted_artifact_kinds
        ):
            raise ValueError("`accepted_artifact_kinds` must not contain duplicates.")
        if not isinstance(self.scientific_parameter, bool):
            raise TypeError("`scientific_parameter` must be a boolean.")
        if type(self.conversational_choice) is not bool:
            raise TypeError("`conversational_choice` must be a boolean.")
        if type(self.planner_choice) is not bool or self.planner_choice and (
                not self.scientific_parameter or self.accepted_artifact_kinds or self.observation_source):
            raise ValueError('Planner choices require a registered scientific scalar.')
        if type(self.conversational_exact_string) is not bool:
            raise TypeError("`conversational_exact_string` must be a boolean.")
        if type(self.conversational_percentage) is not bool:
            raise TypeError("`conversational_percentage` must be a boolean.")
        if type(self.conversational_json_object) is not bool or self.conversational_json_object and (
                not self.scientific_parameter or self.accepted_artifact_kinds
                or self.conversational_choice or self.conversational_exact_string or self.planner_choice
                or self.observation_source or self.source_eligibility != PlanningSourceEligibility.REQUEST_INPUT_ONLY):
            raise ValueError('JSON objects require a direct scientific declaration.')
        # Catalog members are the union across a package's functions, not the
        # number of assignments authorized in one conversational declaration.
        if (type(self.conversational_members) is not tuple
                or self.conversational_members and not self.conversational_json_object):
            raise ValueError('Structured members require a reviewed JSON argument.')
        for member in self.conversational_members:
            if type(member) is not tuple or len(member) != 2:
                raise ValueError('Invalid structured member metadata.')
            _planning_text(member[0], 'native member name')
            _planning_text(member[1], 'native member description')
        if len({name for name, _ in self.conversational_members}) != len(self.conversational_members):
            raise ValueError('Duplicate structured member metadata.')
        if self.conversational_member_pattern is not None:
            if (not isinstance(self.conversational_member_pattern, str)
                    or not self.conversational_json_object or self.conversational_members):
                raise ValueError('A structured member pattern requires a JSON argument with no fixed members.')
            re.compile(self.conversational_member_pattern)
        if self.conversational_exact_string and (self.conversational_choice
                or not self.scientific_parameter or self.accepted_artifact_kinds
                or self.source_eligibility != PlanningSourceEligibility.REQUEST_INPUT_ONLY):
            raise ValueError("Exact strings require a direct scientific declaration.")
        if self.conversational_choice and (
            not self.scientific_parameter or self.accepted_artifact_kinds
            or self.source_eligibility != PlanningSourceEligibility.REQUEST_INPUT_ONLY
        ):
            raise ValueError("Conversational choices require a direct scientific declaration.")
        if self.observation_source is not None and (
            type(self.observation_source) is not str
            or not self.observation_source.isidentifier()
            or not self.scientific_parameter or self.accepted_artifact_kinds
            or self.source_eligibility != PlanningSourceEligibility.REQUEST_INPUT_ONLY
        ):
            raise ValueError("Observation fields require a direct scientific source parameter.")
        if self.provenance_role is not None and not isinstance(
            self.provenance_role, PlanningProvenanceRole
        ):
            raise TypeError(
                "`provenance_role` must be a PlanningProvenanceRole or None."
            )
        if self.conditional_note is not None:
            _planning_text(
                self.conditional_note,
                "conditional_note",
            )


@dataclass(frozen=True)
class ResultFieldPlanningSemantics:
    """Immutable generation guidance for one lightweight result field."""

    description: str
    downstream_bindable: bool = False
    artifact_kind: ArtifactSemanticKind | None = None
    provenance_role: PlanningProvenanceRole | None = None

    def __post_init__(self) -> None:
        _planning_text(
            self.description,
            "description",
        )
        if not isinstance(self.downstream_bindable, bool):
            raise TypeError("`downstream_bindable` must be a boolean.")
        if self.artifact_kind is not None and not isinstance(
            self.artifact_kind, ArtifactSemanticKind
        ):
            raise TypeError(
                "`artifact_kind` must be an ArtifactSemanticKind or None."
            )
        if self.provenance_role is not None and not isinstance(
            self.provenance_role, PlanningProvenanceRole
        ):
            raise TypeError(
                "`provenance_role` must be a PlanningProvenanceRole or None."
            )


@dataclass(frozen=True)
class ToolPlanningSemantics:
    """Descriptive, non-authoritative planning semantics for one tool."""

    role: PlanningToolRole
    description: str
    conditional_notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.role, PlanningToolRole):
            raise TypeError("`role` must be a PlanningToolRole.")
        _planning_text(
            self.description,
            "description",
        )
        if not isinstance(self.conditional_notes, tuple):
            raise TypeError("`conditional_notes` must be a tuple.")
        for note in self.conditional_notes:
            _planning_text(note, "conditional_note")


@dataclass(frozen=True)
class SemanticPortMember:
    """Map one logical semantic member to an execution-contract field."""

    name: str
    field_name: str

    def __post_init__(self) -> None:
        _planning_text(self.name, "semantic member name")
        _planning_text(self.field_name, "semantic member field_name")


@dataclass(frozen=True)
class SemanticRequestMember:
    """Supply one logical semantic member from one structured request input."""

    name: str
    input_name: str

    def __post_init__(self) -> None:
        _planning_text(self.name, "request member name")
        _planning_text(self.input_name, "request member input_name")


@dataclass(frozen=True)
class SemanticRequestSourceSpec:
    """Authorize one selectable, possibly grouped, structured request source."""

    selector: str
    members: tuple[SemanticRequestMember, ...]
    lineage: SemanticLineage | None = None

    def __post_init__(self) -> None:
        _planning_text(self.selector, "request source selector")
        if not isinstance(self.members, tuple) or not self.members or not all(
            isinstance(member, SemanticRequestMember) for member in self.members
        ):
            raise TypeError(
                "Semantic request sources require SemanticRequestMember values."
            )
        if self.lineage is not None and not isinstance(
            self.lineage, SemanticLineage
        ):
            raise TypeError("Semantic request-source lineage is invalid.")


@dataclass(frozen=True)
class SemanticConsumerPortSpec:
    """Authoritative semantic input mapped onto exact tool arguments."""

    name: str
    members: tuple[SemanticPortMember, ...]
    required: bool
    request_sources: tuple[SemanticRequestSourceSpec, ...] = ()
    accepted_upstream_types: tuple[str, ...] = ()
    required_lineage: SemanticLineage | None = None
    upstream_member_names: tuple[tuple[str, str, str], ...] = ()
    minimum_items: int | None = None
    primary_selector: str | None = None

    @staticmethod
    def is_handle(key):
        return isinstance(key, str) and re.fullmatch(r'source\.(?:0|[1-9][0-9]*)', key) is not None

    def ordered_value(self, inputs, handle):
        supplied = inputs.get(self.members[0].field_name)
        if handle == self.members[0].field_name and not isinstance(supplied, Mapping):
            return supplied
        if self.is_handle(handle) and isinstance(supplied, Mapping):
            return supplied.get(handle)
        return None

    def offers(self, inputs):
        if self.minimum_items:
            values = inputs.get(self.members[0].field_name, {})
            if not isinstance(values, Mapping):
                return {s.selector: s for s in self.request_sources if s.selector in inputs}
            return {key: value for key, value in values.items() if self.is_handle(key)}
        return {s.selector: s for s in self.request_sources
                if all(m.input_name in inputs for m in s.members)}

    @classmethod
    def supplied(cls, name, members, required, **constraints):
        """The request uses the adapter fields directly, as one atomic source."""
        source = SemanticRequestSourceSpec(members[0].field_name, tuple(
            SemanticRequestMember(m.name, m.field_name) for m in members))
        return cls(name, members, required, request_sources=(source,), **constraints)

    def accepts_output(self, output):
        return output.semantic_type in self.accepted_upstream_types and not (
            output.multiple_sources and self.required_lineage is not None)

    def output_fields(self, output):
        """Resolve just this operand, including companion files and digests."""
        if not self.accepts_output(output):
            raise ValueError('The result does not provide the requested object type.')
        fields = {m.name: m.field_name for m in output.members}
        aliases = {local: upstream for kind, local, upstream in self.upstream_member_names
                   if kind == output.semantic_type}
        try:
            return {m.field_name: fields[aliases.get(m.name, m.name)] for m in self.members}
        except KeyError as exc:
            raise ValueError('Missing member of the requested object.') from exc

    def __post_init__(self) -> None:
        _planning_text(self.name, "consumer port name")
        if not isinstance(self.members, tuple) or not self.members or not all(
            isinstance(member, SemanticPortMember) for member in self.members
        ):
            raise TypeError(
                "Semantic consumer ports require SemanticPortMember values."
            )
        if not isinstance(self.required, bool):
            raise TypeError("Semantic consumer-port `required` must be boolean.")
        if not isinstance(self.request_sources, tuple) or not all(
            isinstance(source, SemanticRequestSourceSpec)
            for source in self.request_sources
        ):
            raise TypeError(
                "Semantic consumer request sources have invalid types."
            )
        if not isinstance(self.accepted_upstream_types, tuple):
            raise TypeError("Accepted upstream semantic types must be a tuple.")
        for semantic_type in self.accepted_upstream_types:
            _planning_text(semantic_type, "accepted upstream type")
        if (type(self.upstream_member_names) is not tuple
                or any(type(row) is not tuple or len(row) != 3 for row in self.upstream_member_names)):
            raise TypeError('Upstream member mappings must be triples in a tuple.')
        keys = []
        for semantic_type, local, upstream in self.upstream_member_names:
            if semantic_type not in self.accepted_upstream_types or local not in {m.name for m in self.members}:
                raise ValueError('Upstream member mapping must belong to the declared port.')
            _planning_text(upstream, 'upstream member')
            keys.append((semantic_type, local))
        if len(keys) != len(set(keys)):
            raise ValueError('Repeated upstream member mapping.')
        if self.required_lineage is not None and not isinstance(
            self.required_lineage, SemanticLineage
        ):
            raise TypeError("Semantic consumer-port lineage is invalid.")


@dataclass(frozen=True)
class SemanticProducerPortSpec:
    """Authoritative semantic output mapped onto exact result fields."""

    name: str
    semantic_type: str
    members: tuple[SemanticPortMember, ...]
    lineage_from_port: str | None = None
    accepted_file_sha256_field: str | None = None
    identity_from_port: str | None = None
    observation_sha256_field: str | None = None
    publication_output_field: str | None = None
    multiple_sources: bool = False
    # Ports carrying only verification evidence have no researcher-facing result.
    selectable: bool = True
    companion: str | None = None
    independent_companion: bool = False

    @property
    def product_field(self):
        return self.publication_output_field or self.members[0].field_name

    def __post_init__(self) -> None:
        _planning_text(self.name, "producer port name")
        _planning_text(self.semantic_type, "producer semantic_type")
        if not isinstance(self.members, tuple) or not self.members or not all(
            isinstance(member, SemanticPortMember) for member in self.members
        ):
            raise TypeError(
                "Semantic producer ports require SemanticPortMember values."
            )
        if self.observation_sha256_field is not None:
            _planning_text(self.observation_sha256_field,'observation digest field')
        if self.accepted_file_sha256_field is not None:
            _planning_text(self.accepted_file_sha256_field, 'accepted file digest field')
            if len(self.members) != 1:
                raise ValueError('Accepted-file reuse requires one exact file output.')
        if self.lineage_from_port is not None:
            _planning_text(
                self.lineage_from_port, "producer lineage_from_port"
            )


@dataclass(frozen=True)
class SemanticToolSpec:
    """Authoritative semantic compiler interface for one registered tool."""

    consumer_ports: tuple[SemanticConsumerPortSpec, ...] = ()
    producer_ports: tuple[SemanticProducerPortSpec, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.consumer_ports, tuple) or not all(
            isinstance(port, SemanticConsumerPortSpec)
            for port in self.consumer_ports
        ):
            raise TypeError("Semantic consumer ports have invalid types.")
        if not isinstance(self.producer_ports, tuple) or not all(
            isinstance(port, SemanticProducerPortSpec)
            for port in self.producer_ports
        ):
            raise TypeError("Semantic producer ports have invalid types.")


@dataclass(frozen=True)
class ArgumentSpec:
    """Runtime contract for one public tool argument."""

    accepted_types: tuple[type, ...]
    choices: tuple[object, ...] = ()
    allow_step_output_ref: bool = True
    planning: ArgumentPlanningSemantics | None = None
    minimum: int | float | None = None

    def __post_init__(self) -> None:
        if not self.accepted_types or not all(
            isinstance(value, type) for value in self.accepted_types
        ):
            raise TypeError("`accepted_types` must be a non-empty tuple of types.")
        if not isinstance(self.choices, tuple):
            raise TypeError("`choices` must be a tuple.")
        if not isinstance(self.allow_step_output_ref, bool):
            raise TypeError("`allow_step_output_ref` must be a boolean.")
        if self.planning is not None and not isinstance(
            self.planning, ArgumentPlanningSemantics
        ):
            raise TypeError(
                "`planning` must be ArgumentPlanningSemantics or None."
            )
        if self.planning is not None and self.planning.conversational_json_object and dict not in self.accepted_types:
            raise ValueError('Conversational JSON object arguments must accept dict values.')
        if self.planning is not None and self.planning.conversational_count and (
                not self.planning.scientific_parameter or self.accepted_types != (int,)):
            raise ValueError('Interpreted counts require an integer scientific argument.')
        if self.planning is not None and self.planning.conversational_percentage and (
                not self.planning.scientific_parameter or float not in self.accepted_types):
            raise ValueError('Conversational percentages require a numeric scientific argument accepting fractions.')
        if self.minimum is not None and not set(self.accepted_types) <= {int, float}:
            raise ValueError('Numeric lower bounds require a numeric argument.')

    def validate(self, name: str, value: object) -> None:
        from agent.schemas.prior_output import PriorOutputRef
        if isinstance(value, (StepOutputRef, PriorOutputRef)):
            if self.allow_step_output_ref:
                return
            raise ToolArgumentError(
                f"Argument {name!r} does not accept an unresolved StepOutputRef."
            )
        if self.planning is not None and self.planning.conversational_json_object and isinstance(value, MappingABC):
            # AgentRequest/PlanStep retain immutable JSON mappings. Validate their
            # ordinary serialized value without changing the captured argument.
            from agent.schemas.orchestration import _serialize, freeze_json_mapping
            freeze_json_mapping(value, name)
            pattern = self.planning.conversational_member_pattern
            if pattern is not None and any(not re.fullmatch(pattern, key) for key in value):
                raise ToolArgumentError(f'Argument {name!r} contains an unregistered structured member.')
            value = _serialize(value)
        if isinstance(value, bool) and bool not in self.accepted_types:
            valid_type = False
        else:
            valid_type = isinstance(value, self.accepted_types)
        if not valid_type:
            expected = ", ".join(value_type.__name__ for value_type in self.accepted_types)
            raise ToolArgumentError(
                f"Argument {name!r} must have type {expected}; "
                f"received {type(value).__name__}."
            )
        if self.minimum is not None:
            from math import isfinite
            if value < self.minimum or isinstance(value, float) and not isfinite(value):
                raise ToolArgumentError(f'Argument {name!r} must be finite and at least {self.minimum}.')
        if self.choices and value not in self.choices:
            raise ToolArgumentError(
                f"Argument {name!r} must be one of {self.choices!r}; "
                f"received {value!r}."
            )


class ExactFileArgument(ArgumentSpec):
    """Exact file/checksum metadata for the existing scientific resource ports."""
    def validate(self, name, value):
        super().validate(name, value)
        from agent.schemas.prior_output import PriorOutputRef
        if isinstance(value, (StepOutputRef, PriorOutputRef)):
            return
        from agent.tools.data import scatac_matrix_contract as metadata
        try:
            if name.endswith('_sha256'): metadata.sha(value)
            else: metadata.absolute_path(str(value))
        except ValueError:
            raise ToolArgumentError('Invalid exact scientific file binding: ' + name) from None


@dataclass(frozen=True)
class ResultContract:
    """Authoritative lightweight result shape for a registered tool."""

    name: str
    required_fields: Mapping[str, tuple[type, ...]]
    validator: ResultValidator | None = None
    planning_fields: Mapping[str, ResultFieldPlanningSemantics] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Result contract `name` must be a non-empty string.")
        copied: dict[str, tuple[type, ...]] = {}
        for key, expected_types in self.required_fields.items():
            if not isinstance(key, str) or not key:
                raise TypeError("Result field names must be non-empty strings.")
            if not isinstance(expected_types, tuple) or not expected_types or not all(
                isinstance(value, type) for value in expected_types
            ):
                raise TypeError(
                    f"Result field {key!r} must define a non-empty tuple of types."
                )
            copied[key] = expected_types
        object.__setattr__(self, "required_fields", MappingProxyType(copied))
        planning_fields = dict(self.planning_fields)
        unknown_planning_fields = sorted(set(planning_fields).difference(copied))
        if unknown_planning_fields:
            raise ValueError(
                "Result planning semantics name unknown fields: "
                f"{unknown_planning_fields}."
            )
        if not all(
            isinstance(value, ResultFieldPlanningSemantics)
            for value in planning_fields.values()
        ):
            raise TypeError(
                "Result planning fields must be ResultFieldPlanningSemantics values."
            )
        object.__setattr__(
            self,
            "planning_fields",
            MappingProxyType(planning_fields),
        )

    def validate(self, result: object) -> None:
        if not isinstance(result, Mapping):
            raise ToolResultContractError(
                f"{self.name} must be a lightweight mapping; "
                f"received {type(result).__name__}."
            )
        missing = [key for key in self.required_fields if key not in result]
        if missing:
            raise ToolResultContractError(
                f"{self.name} is missing required fields: {missing}."
            )
        for key, expected_types in self.required_fields.items():
            value = result[key]
            if isinstance(value, bool) and bool not in expected_types:
                valid_type = False
            else:
                valid_type = isinstance(value, expected_types)
            if not valid_type:
                expected = ", ".join(
                    value_type.__name__ for value_type in expected_types
                )
                raise ToolResultContractError(
                    f"{self.name} field {key!r} must have type {expected}; "
                    f"received {type(value).__name__}."
                )
        try:
            json.dumps(result, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ToolResultContractError(
                f"{self.name} must be JSON serializable: {exc}"
            ) from exc
        if self.validator is not None:
            self.validator(result)


@dataclass(frozen=True)
class DurableToolHooks:
    """Repository-owned execution/receipt recovery; never planning parameters.

    Recovery must verify an exact previously published outcome, never execute or
    retry scientific work. Both callbacks accept (resolved_arguments, identity).
    """
    execute: Callable
    recover: Callable

    def __post_init__(self):
        if not callable(self.execute) or not callable(self.recover):
            raise TypeError('Durable tool hooks must be callable.')


@dataclass(frozen=True)
class ScientificAuthorityHooks:
    """Repository-owned scientific publication contract, never provider inputs.

    The owner describes its publication, captures completed verifier metadata,
    and reconstructs lightweight results from accepted proofs. Generic binding
    and RunStore admission remain in orchestration.
    """
    kind: str
    producer_ports: tuple[str, ...]
    describe: Callable
    publication_record: Callable
    reuse_result: Callable
    proof_metadata: Callable
    runtime_compatibility: Callable | None = None
    verify_sources: bool = True

    @property
    def native_publication(self):
        """Shared native contract registered through its bound description."""
        from agent.tools.analysis import sequence_prediction
        from agent.tools.analysis.native_publication import NativePublication
        if self.describe is sequence_prediction.describe:
            return sequence_prediction
        owner = getattr(self.describe, '__self__', None)
        return owner if isinstance(owner, NativePublication) else None

    def __post_init__(self):
        if type(self.kind) is not str or not self.kind.strip():
            raise ValueError('Scientific authority kind must be a non-empty string.')
        if (type(self.producer_ports) is not tuple or not self.producer_ports
                or any(type(port) is not str or not port.strip() for port in self.producer_ports)
                or len(set(self.producer_ports)) != len(self.producer_ports)):
            raise ValueError('Scientific authority producer ports must be a unique non-empty tuple.')
        for name in ('describe', 'publication_record', 'reuse_result', 'proof_metadata'):
            if not callable(getattr(self, name)):
                raise TypeError('Scientific authority owner callbacks must be callable.')
        if self.runtime_compatibility is not None and not callable(self.runtime_compatibility):
            raise TypeError('Scientific authority runtime callback must be callable or None.')
        if type(self.verify_sources) is not bool:
            raise TypeError('Scientific authority source verification policy must be boolean.')


@dataclass(frozen=True)
class ScientificDeliverySpec:
    """Reviewed publication files; execution authority remains in ToolRegistry."""
    contract: str
    artifact_type: str
    files: Mapping[str, tuple[str, str]]
    publication: Callable
    prepare: Callable
    projected_roles: tuple[str, ...] = ()
    h5ad_roles: tuple[str, ...] = ()
    figures: tuple[tuple[str, str], ...] = ()
    produced_files: Callable | None = None
    complete_output: tuple[str, str] | None = None
    produced_file_definition: Callable | None = None
    dynamic_h5ad: bool = False
    tables: tuple[tuple[str, str], ...] = ()

    def is_h5ad(self, role):
        return role in self.h5ad_roles or (self.dynamic_h5ad and isinstance(role, str)
            and role.endswith('.h5ad') and self.produced_file_definition(role) is not None)

    def file_definitions(self, manifest=None):
        return dict(self.files) if self.produced_files is None or manifest is None else {
            **self.files, **self.produced_files(manifest)}

    def __post_init__(self):
        if not self.contract or not self.artifact_type or not self.files:
            raise ValueError('Scientific delivery requires a contract and reviewed files.')
        for name, value in self.files.items():
            if Path(name).name != name or name in ('.', '..') or len(value) != 2:
                raise ValueError('Invalid scientific delivery file declaration.')
        if not callable(self.publication) or not callable(self.prepare):
            raise TypeError('Scientific delivery callbacks must be callable.')
        if self.produced_files is not None and not callable(self.produced_files):
            raise TypeError('Produced file descriptions must be publication-owned.')
        if self.produced_file_definition is not None and not callable(self.produced_file_definition):
            raise TypeError('Produced file descriptor definitions must be publication-owned.')
        if self.complete_output is not None and (len(self.complete_output) != 2
                or any(not isinstance(v, str) or not v.strip() for v in self.complete_output)):
            raise ValueError('Complete delivery needs its exact result field and display label.')
        if (not isinstance(self.figures, tuple) or any(not isinstance(pair, tuple) or len(pair) != 2
                or not all(isinstance(item, str) and item for item in pair) for pair in self.figures)):
            raise ValueError('Scientific figures require file and kind pairs.')
        names = [name for name, _ in self.figures]
        if len(names) != len(set(names)) or any(self.files.get(name, (None, None))[1] != 'image/png' for name in names):
            raise ValueError('Scientific figures require distinct reviewed PNG members.')
        if len(dict(self.tables)) != len(self.tables):
            raise ValueError('Ambiguous scientific table role.')
        for role, encoding in self.tables:
            if role not in self.files or encoding not in ('tsv', 'csv', 'tsv.gz'):
                raise ValueError('Scientific tables require a reviewed file role and format.')
        if set(self.h5ad_roles + self.projected_roles) - set(self.files):
            raise ValueError('Scientific delivery roles must name reviewed files.')
        object.__setattr__(self, 'files', MappingProxyType(dict(self.files)))


@dataclass(frozen=True)
class NativeFunctionCatalog:
    """Registered public names and kwargs, projected from the native owner."""

    package: str
    functions: Mapping[str, tuple[str, ...]]
    parameter_metadata: Callable | None = field(default=None, compare=False, repr=False)
    output_available: Callable | None = field(default=None, compare=False, repr=False)

    def parameters(self, function):
        if self.parameter_metadata:
            return self.parameter_metadata(function)
        from agent.tools.analysis.native_callable import parameter_metadata
        return parameter_metadata(self.package, function)

    def function_argument(self, description):
        return _planning_argument((str,), description, choices=tuple(self.functions),
                                  scientific_parameter=True, conversational_choice=True, planner_choice=True)

    def __post_init__(self):
        _planning_text(self.package, 'native package')
        if not self.functions:
            raise ValueError('A native package requires registered functions.')
        object.__setattr__(self, 'functions', MappingProxyType(
            {name: tuple(members) for name, members in self.functions.items()}))
        for name, members in self.functions.items():
            _planning_text(name, 'native function')
            if len(set(members)) != len(members):
                raise ValueError('Native kwargs must have unique registered names.')
            for member in members:
                _planning_text(member, 'native kwarg')


@dataclass(frozen=True)
class ToolSpec:
    """Immutable executable-tool specification owned by the registry."""

    name: str
    function: ToolCallable
    required_arguments: Mapping[str, ArgumentSpec]
    optional_arguments: Mapping[str, ArgumentSpec]
    result_contract: ResultContract
    exception_classifier: ExceptionClassifier
    retryable_error_codes: frozenset[str] = field(default_factory=frozenset)
    recovery_policy_version: str = "1"
    planning: ToolPlanningSemantics | None = None
    semantic_planning: SemanticToolSpec | None = None
    durable_hooks: DurableToolHooks | None = None
    scientific_authority: ScientificAuthorityHooks | None = None
    scientific_delivery: ScientificDeliverySpec | None = None
    # Optional native-owner projection of unresolved parameters from bound
    # request inputs. This supplies questions, never execution/validity authority.
    parameter_prerequisites: Callable[[Mapping[str, object]], tuple[str, ...]] | None = None
    preparation_owner: Callable | None = None
    confirm_parameters: Callable | None = None
    confirmed_default: Callable | None = None
    edit_arguments: Callable | None = None
    result_parameters: Callable | None = None
    child_operations: Callable | None = None
    child_arguments: Callable | None = None
    scientific_contract: Callable | None = field(default=None, compare=False, repr=False)
    source_input_types: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    source_encodings: Mapping[str, tuple[str, ...]] | None = None
    native_functions: NativeFunctionCatalog | None = None
    application_inputs: frozenset[str] = field(default_factory=frozenset)
    # These edits can reuse the accepted publication through the plot_source port.
    plot_parameters: frozenset[str] = field(default_factory=frozenset)
    # Reviewed, internal annotation orchestration only. No production tool opts
    # in until its coordinator/publication contract is implemented.
    annotation_children: frozenset[str] = field(default_factory=frozenset)
    # Package used by a composed operation without a selected native callable.
    implementation_package: str | None = None
    # An accepted publication may contain an ordered collection of outputs of
    # one semantic type. Members become selectable only after execution.
    collection_port: SemanticProducerPortSpec | None = None

    # Named readings or deliverables without a downstream binding port.
    additional_products: Mapping[str, str] = field(default_factory=dict)
    # Read-only or pure functions that can share a process with other such calls.
    concurrent: bool = False
    scalar_calculation: bool = False

    @classmethod
    def from_callable(cls, function, *, results, arguments=None, purpose=None):
        """Register a trusted scalar calculation returning named values.

        Parameters are data, never paths, commands or execution controls. Tools
        needing those use explicit source bindings and publication hooks.
        """
        from types import UnionType
        from typing import Union, get_args, get_origin, get_type_hints
        hints = get_type_hints(function)
        required, optional, inputs, outputs = {}, {}, [], []
        arguments = arguments or {}
        scalar = (int, float, bool, str, type(None))
        for name, parameter in inspect.signature(function).parameters.items():
            if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                raise TypeError('Calculations need named keyword arguments.')
            hint = hints.get(name)
            types = get_args(hint) if get_origin(hint) in (Union, UnionType) else (hint,)
            if not all(t in scalar for t in types):
                raise TypeError('Declare scalar parameter types.')
            mandatory = parameter.default is parameter.empty
            (required if mandatory else optional)[name] = ArgumentSpec(types,
                planning=ArgumentPlanningSemantics(description=arguments.get(name, name),
                    source_eligibility=PlanningSourceEligibility.REQUEST_INPUT_ONLY,
                    scientific_parameter=True, model_value=True))
            inputs.append(SemanticConsumerPortSpec.supplied(name, (_semantic_member('value', name),),
                mandatory, accepted_upstream_types=tuple(t.__name__ for t in types)))
        for name, (kind, _) in results.items():
            if kind not in scalar:
                raise TypeError('Declare scalar result types.')
            outputs.append(SemanticProducerPortSpec(name, kind.__name__, (_semantic_member('value', name),)))
        contract = ResultContract(function.__name__, {k: (t,) for k, (t, _) in results.items()},
            planning_fields={k: _planning_result(text, bindable=True) for k, (_, text) in results.items()})
        return cls(function.__name__, function, required, optional, contract, _classify_tool_exception, scalar_calculation=True, concurrent=True,
            planning=_tool_planning(PlanningToolRole.OPERATION, purpose or inspect.getdoc(function)),
            semantic_planning=SemanticToolSpec(tuple(inputs), tuple(outputs)))

    @cached_property
    def input_ports(self):
        return MappingProxyType({port.name: port for port in self.semantic_planning.consumer_ports} if self.semantic_planning else {})

    def reference_component(self, port):
        """The named file this port accepts from a multi-file reference."""
        if port not in self.source_input_types:
            return None
        if self.source_encodings.get(port) == ('fasta',):
            return 'reference'
        return port

    def accepts_value(self, field):
        """Model-selected settings cannot supply files, identities or managed arguments."""
        spec = self.required_arguments.get(field) or self.optional_arguments[field]
        planning = spec.planning
        return bool(planning and (planning.model_value or
            planning.scientific_parameter and not planning.accepted_artifact_kinds
            and (field not in self.application_inputs or self.parameter_bindings.get(field) is not None)
            and not field.endswith(('_path', '_paths', '_sha256'))))


    @cached_property
    def ordered_arguments(self):
        return MappingProxyType({p.members[0].field_name: p for p in self.input_ports.values() if p.minimum_items})

    @cached_property
    def parameter_bindings(self):
        from .native_parameters import parameter_bindings
        return MappingProxyType(parameter_bindings(self))

    @cached_property
    def function_inputs(self):
        from .native_parameters import function_choices, input_name
        return MappingProxyType({input_name(self.name, fn, field): (fn, field)
            for fn in function_choices(self) for field in (*self.required_arguments, *self.optional_arguments)})

    def source_label(self, port, selector):
        scope = self.function_inputs.get(selector)
        return scope[0] if scope else selector

    @cached_property
    def source_offers(self):
        # The enclosing tool and target already give the scope. A qualified
        # source can be chosen by its reviewed function name alone.
        offers = {}
        for name, port in self.input_ports.items():
            by_label = {self.source_label(name, s.selector): s for s in port.request_sources}
            if len(by_label) != len(port.request_sources):
                raise ValueError('Ambiguous input selectors for a scientific role.')
            offers[name] = MappingProxyType(by_label)
        return MappingProxyType(offers)

    @cached_property
    def planning_detail(self):
        from .semantic_prompt import _planning_detail
        return _planning_detail(self)

    def native_parameters(self, function):
        """Keyword definitions for exactly one registered function in its installed runtime."""
        native = self.native_functions
        if not native or function not in native.functions:
            raise ValueError('Choose a registered native function.')
        descriptions = dict(self.optional_arguments['kwargs'].planning.conversational_members)
        installed = native.parameters(function)
        return {key: {'description': descriptions.get(key, 'Native ' + key), **installed.get(key, {'signature_unavailable': True})}
                for key in native.functions[function]}

    def publishes(self, arguments, fields):
        predicate = self.native_functions and self.native_functions.output_available
        return not predicate or all(predicate(arguments, key) for key in fields)

    def available_ports(self, arguments):
        return tuple(p for p in self.semantic_planning.producer_ports
                     if self.publishes(arguments, (m.field_name for m in p.members)))

    @cached_property
    def products(self):
        ports = self.semantic_planning.producer_ports if self.semantic_planning else ()
        fields = {port.name: port.product_field for port in ports if port.selectable}
        fields.update(self.additional_products)
        if self.scientific_delivery and self.scientific_delivery.complete_output:
            key, _ = self.scientific_delivery.complete_output
            if key not in fields.values():
                fields['complete'] = key
        return MappingProxyType(fields)

    def is_collection_member(self, name, result=None):
        if self.collection_port is None:
            return False
        prefix, _, ordinal = name.rpartition('_')
        return (prefix == self.collection_port.name and ordinal.isascii() and ordinal.isdecimal()
                and not ordinal.startswith('0')
                and (result is None or int(ordinal) <= len(result['output_collection'])))

    def collection_member(self, name, result=None):
        if not self.is_collection_member(name, result):
            return None
        template = self.collection_port
        from dataclasses import replace
        return replace(template, name=name, members=tuple(
            replace(member, field_name=f'{name}_{member.field_name}') for member in template.members))

    def collection_members(self, result):
        if self.collection_port is None:
            return ()
        return tuple((label, self.collection_member(f'{self.collection_port.name}_{index}'))
                     for index, label in enumerate(result['output_collection'], 1))

    def selected_scientific_contract(self, arguments):
        from .scientific_inputs import ScientificContract
        owner = self.scientific_contract
        contract = owner(arguments) if owner else ScientificContract()
        if not isinstance(contract, ScientificContract):
            raise TypeError('Scientific owner must return a ScientificContract.')
        return contract

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ToolSpec `name` must be a non-empty string.")
        if not callable(self.function):
            raise TypeError("ToolSpec `function` must be callable.")
        if (not isinstance(self.annotation_children, frozenset)
                or any(not isinstance(name, str) or not name.strip() or name == self.name
                       for name in self.annotation_children)):
            raise ValueError('Annotation children must be distinct registered tool names.')
        if self.annotation_children and (self.durable_hooks is None or self.retryable_error_codes):
            raise ValueError('Annotation orchestration requires durable hooks and no automatic retries.')
        if self.scientific_contract is not None and not callable(self.scientific_contract):
            raise TypeError('Selected scientific contract owner must be callable.')
        if self.preparation_owner is not None and not callable(self.preparation_owner):
            raise TypeError('Selected-operation preparation owner must be callable.')
        ports = {p.name: p for p in (() if self.semantic_planning is None else self.semantic_planning.consumer_ports)}
        if (set(self.source_input_types) - ports.keys()
                or any(not isinstance(types, tuple) or not types for types in self.source_input_types.values())):
            raise ValueError('Source admission must describe registered consumer ports and physical types.')
        if self.source_encodings is None:
            object.__setattr__(self, 'source_encodings', self.source_input_types)
        if set(self.source_encodings) - self.source_input_types.keys():
            raise ValueError('Physical encoding metadata requires an authorized source port.')
        object.__setattr__(self, 'source_encodings', MappingProxyType(dict(self.source_encodings)))
        object.__setattr__(self, 'source_input_types', MappingProxyType(dict(self.source_input_types)))
        producers = {p.name: p for p in self.semantic_planning.producer_ports} if self.semantic_planning else {}
        if (producers.keys() & self.additional_products.keys()
                or set(self.additional_products.values()) - self.result_contract.required_fields.keys()):
            raise ValueError('Additional products must identify distinct registered results.')
        for port in producers.values():
            if port.companion is not None and port.companion not in producers:
                raise ValueError('Unknown companion product.')
        object.__setattr__(self, 'additional_products', MappingProxyType(dict(self.additional_products)))
        if self.parameter_prerequisites is not None and not callable(self.parameter_prerequisites):
            raise TypeError('Tool parameter prerequisites must be callable.')
        if self.durable_hooks is not None and not isinstance(self.durable_hooks, DurableToolHooks):
            raise TypeError('Invalid durable tool hooks.')
        if self.scientific_authority is not None and not isinstance(self.scientific_authority, ScientificAuthorityHooks):
            raise TypeError('Invalid scientific authority hooks.')
        if self.scientific_delivery is not None and (not isinstance(self.scientific_delivery, ScientificDeliverySpec)
                or self.scientific_authority is None):
            raise TypeError('Scientific delivery requires reviewed metadata and scientific authority.')
        if (self.scientific_delivery and self.scientific_delivery.complete_output
                and self.scientific_delivery.complete_output[0] not in self.result_contract.required_fields):
            raise ValueError('Complete delivery refers to an undeclared scientific result.')
        required = dict(self.required_arguments)
        optional = dict(self.optional_arguments)
        if not isinstance(self.application_inputs, frozenset) or not self.application_inputs <= required.keys() | optional.keys():
            raise ValueError('Application inputs must be registered execution arguments.')
        overlap = set(required).intersection(optional)
        if overlap:
            raise ValueError(f"Tool arguments cannot be both required and optional: {overlap}.")
        for argument_name, argument_spec in (*required.items(), *optional.items()):
            if not isinstance(argument_name, str) or not argument_name:
                raise TypeError("Tool argument names must be non-empty strings.")
            if not isinstance(argument_spec, ArgumentSpec):
                raise TypeError("Tool argument contracts must be ArgumentSpec values.")
            if argument_spec.planning and argument_spec.planning.planner_choice:
                choices = argument_spec.choices
                if (not choices or str not in argument_spec.accepted_types
                        or any(type(item) is not str or not item.strip() for item in choices)
                        or len(set(choices)) != len(choices)):
                    raise ValueError(
                        f'{self.name}.{argument_name}: planner_choice requires a string argument and a nonempty '
                        'domain of unique, nonblank strings.')
        if self.native_functions is not None:
            catalog = self.native_functions
            function = required.get('function_name')
            kwargs = optional.get('kwargs')
            if (not isinstance(catalog, NativeFunctionCatalog) or function is None
                    or tuple(catalog.functions) != tuple(function.choices)
                    or kwargs is None or kwargs.planning is None
                    or set(n for names in catalog.functions.values() for n in names)
                       - set(dict(kwargs.planning.conversational_members))):
                raise ValueError('Native catalog must agree with registered function and kwarg declarations.')
        if not isinstance(self.result_contract, ResultContract):
            raise TypeError("`result_contract` must be a ResultContract.")
        if not callable(self.exception_classifier):
            raise TypeError("`exception_classifier` must be callable.")
        if (
            not isinstance(self.recovery_policy_version, str)
            or not self.recovery_policy_version.strip()
        ):
            raise ValueError(
                "`recovery_policy_version` must be a non-empty string."
            )
        if self.planning is not None and not isinstance(
            self.planning, ToolPlanningSemantics
        ):
            raise TypeError("`planning` must be ToolPlanningSemantics or None.")
        if self.semantic_planning is not None and not isinstance(
            self.semantic_planning, SemanticToolSpec
        ):
            raise TypeError(
                "`semantic_planning` must be SemanticToolSpec or None."
            )
        if self.planning is not None:
            missing_planning = sorted(
                name
                for name, spec in (*required.items(), *optional.items())
                if spec.planning is None
            )
            if missing_planning:
                raise ValueError(
                    f"Tool {self.name!r} lacks planning semantics for arguments: "
                    f"{missing_planning}."
                )
        if any(arg.planning is not None for arg in optional.values()):
            signature = inspect.signature(self.function)
            for argument_name, argument_spec in tuple(optional.items()):
                argument_planning = argument_spec.planning
                if (
                    argument_planning is not None
                    and argument_planning.default_when_omitted
                    is inspect.Parameter.empty
                ):
                    parameter = signature.parameters.get(argument_name)
                    if (
                        parameter is None
                        or parameter.default is inspect.Parameter.empty
                    ):
                        raise ValueError(
                            f"Tool {self.name!r} optional argument {argument_name!r} "
                            "has no registered default."
                        )
                    optional[argument_name] = dataclass_replace(
                        argument_spec,
                        planning=dataclass_replace(
                            argument_planning,
                            default_when_omitted=(
                                "registered_tool_default"
                                if parameter.default is not None
                                and any(
                                    issubclass(value_type, Path)
                                    for value_type in argument_spec.accepted_types
                                )
                                else parameter.default
                            ),
                        ),
                    )
        object.__setattr__(self, "required_arguments", MappingProxyType(required))
        object.__setattr__(self, "optional_arguments", MappingProxyType(optional))
        object.__setattr__(
            self, "retryable_error_codes", frozenset(self.retryable_error_codes)
        )
        if self.semantic_planning is not None:
            _validate_semantic_tool_spec(self)
        for name, argument in (*required.items(), *optional.items()):
            if argument.planning and argument.planning.category_field:
                parent = required.get(argument.planning.category_field) or optional.get(argument.planning.category_field)
                if not parent or not parent.planning or not parent.planning.observation_source:
                    raise ValueError('Category choices require an observation field parameter.')
            source = None if argument.planning is None else argument.planning.observation_source
            if source is None:
                continue
            ports = (() if self.semantic_planning is None else
                     tuple(port for port in self.semantic_planning.consumer_ports if port.name == source))
            if (argument.accepted_types not in ((str,), (str, list, tuple)) or argument.choices
                    or len(ports) != 1 or len(ports[0].members) not in (1,2)
                    or len(ports[0].members)==2 and tuple(m.name for m in ports[0].members) not in (("path","sha256"),("dataset","sha256"))):
                raise ValueError(f"Tool {self.name!r} observation parameter {name!r} requires one dataset port.")
            if len(ports[0].members) == 2:
                checksum_field = ports[0].members[1].field_name
                checksum = required.get(checksum_field, optional.get(checksum_field))
                if checksum is None or checksum.accepted_types != (str,):
                    raise ValueError(f"Tool {self.name!r} observation source requires a string checksum member.")
            member = ports[0].members[0]
            dataset = required.get(member.field_name, optional.get(member.field_name))
            if (dataset is None or dataset.planning is None
                    or not {ArtifactSemanticKind.RAW_SCATAC, ArtifactSemanticKind.CELL_EMBEDDING}.intersection(dataset.planning.accepted_artifact_kinds)
                    or not set(dataset.accepted_types) <= {str, Path}):
                raise ValueError(f"Tool {self.name!r} observation source {source!r} is not a dataset path.")
        if self.scientific_authority is not None:
            declared = set() if self.semantic_planning is None else {
                port.name for port in self.semantic_planning.producer_ports}
            if not set(self.scientific_authority.producer_ports) <= declared:
                raise ValueError('Scientific authority requires explicitly declared producer ports.')


def _unique_semantic_members(
    members: tuple[SemanticPortMember, ...], context: str
) -> dict[str, str]:
    logical = [member.name for member in members]
    fields = [member.field_name for member in members]
    if len(set(logical)) != len(logical):
        raise ValueError(f"{context} repeats a logical member name.")
    if len(set(fields)) != len(fields):
        raise ValueError(f"{context} maps overlapping execution fields.")
    return {member.name: member.field_name for member in members}


def _validate_semantic_tool_spec(spec: ToolSpec) -> None:
    semantic = spec.semantic_planning
    assert semantic is not None
    consumer_names = [port.name for port in semantic.consumer_ports]
    producer_names = [port.name for port in semantic.producer_ports]
    if len(set(consumer_names)) != len(consumer_names):
        raise ValueError(f"Tool {spec.name!r} repeats a semantic consumer port.")
    if len(set(producer_names)) != len(producer_names):
        raise ValueError(f"Tool {spec.name!r} repeats a semantic producer port.")

    consumer_fields: set[str] = set()
    for port in semantic.consumer_ports:
        members = _unique_semantic_members(
            port.members, f"Tool {spec.name!r} consumer port {port.name!r}"
        )
        overlap = consumer_fields.intersection(members.values())
        if overlap:
            raise ValueError(
                f"Tool {spec.name!r} maps execution arguments {sorted(overlap)} "
                "through multiple semantic consumer ports."
            )
        consumer_fields.update(members.values())
        for argument_name in members.values():
            argument = spec.required_arguments.get(
                argument_name, spec.optional_arguments.get(argument_name)
            )
            if argument is None:
                raise ValueError(
                    f"Semantic consumer port {spec.name}.{port.name} names "
                    f"unknown argument {argument_name!r}."
                )
            is_required = argument_name in spec.required_arguments
            if is_required is not port.required:
                raise ValueError(
                    f"Semantic consumer port {spec.name}.{port.name} has "
                    "inconsistent required/optional execution members."
                )
            if port.accepted_upstream_types and not argument.allow_step_output_ref:
                raise ValueError(
                    f"Semantic consumer port {spec.name}.{port.name} authorizes "
                    "an upstream source for a non-reference argument."
                )
        if not port.request_sources and not port.accepted_upstream_types:
            raise ValueError(
                f"Semantic consumer port {spec.name}.{port.name} has no source."
            )
        if len(set(port.accepted_upstream_types)) != len(
            port.accepted_upstream_types
        ):
            raise ValueError(
                f"Semantic consumer port {spec.name}.{port.name} repeats an "
                "accepted upstream type."
            )
        selectors = [source.selector for source in port.request_sources]
        if len(set(selectors)) != len(selectors):
            raise ValueError(
                f"Semantic consumer port {spec.name}.{port.name} repeats a "
                "request-source selector."
            )
        for source in port.request_sources:
            logical = [member.name for member in source.members]
            inputs = [member.input_name for member in source.members]
            if len(set(logical)) != len(logical):
                raise ValueError("A semantic request source repeats a member.")
            if len(set(inputs)) != len(inputs):
                raise ValueError("A semantic request source repeats an input.")
            if set(logical) != set(members):
                raise ValueError(
                    f"Semantic request source {source.selector!r} does not "
                    f"completely populate {spec.name}.{port.name}."
                )
            if source.selector not in inputs:
                raise ValueError(
                    "A semantic request-source selector must name one member input."
                )
            if (
                port.required_lineage is not None
                and source.lineage is not port.required_lineage
            ):
                raise ValueError(
                    f"Semantic request source {source.selector!r} has invalid "
                    f"lineage for {spec.name}.{port.name}."
                )

    consumer_set = set(consumer_names)
    for port in semantic.producer_ports:
        if port.observation_sha256_field is not None:
            digest_types=spec.result_contract.required_fields.get(port.observation_sha256_field)
            conditional=(spec.native_functions is not None and spec.native_functions.output_available is not None
                and digest_types==(str,type(None)) and len(port.members)==1
                and spec.result_contract.required_fields.get(port.members[0].field_name)==digest_types)
            if len(port.members)!=1 or digest_types!=(str,) and not conditional:
                raise ValueError('Observable publication files require one result member and its exact digest.')
        if port.publication_output_field is not None and port.publication_output_field not in spec.result_contract.required_fields:
            raise ValueError('Selected publication output must be a registered result field.')
        if port.accepted_file_sha256_field is not None:
            field = port.members[0].field_name
            metadata = spec.result_contract.planning_fields.get(field)
            if (spec.result_contract.required_fields.get(port.accepted_file_sha256_field) != (str,)
                    or spec.result_contract.required_fields.get(field) != (str,)
                    or field == port.accepted_file_sha256_field or metadata is None
                    or not metadata.downstream_bindable or metadata.artifact_kind is None):
                raise ValueError('Accepted-file reuse requires a registered artifact and exact digest result.')
        members = _unique_semantic_members(
            port.members, f"Tool {spec.name!r} producer port {port.name!r}"
        )
        for result_field in members.values():
            if result_field not in spec.result_contract.required_fields:
                raise ValueError(
                    f"Semantic producer port {spec.name}.{port.name} names "
                    f"unknown result field {result_field!r}."
                )
        if port.identity_from_port is not None:
            inputs = [p for p in semantic.consumer_ports if p.name==port.identity_from_port]
            if len(inputs)!=1 or len(inputs[0].members)!=1 or len(port.members)!=1:
                raise ValueError('Byte-transparent output requires one exact registered source member.')
        if (
            port.lineage_from_port is not None
            and port.lineage_from_port not in consumer_set
        ):
            raise ValueError(
                f"Semantic producer port {spec.name}.{port.name} names invalid "
                "lineage source port."
            )


class ToolRegistry:
    """Process-local immutable allowlist of executable scientific tools."""

    @cached_property
    def planning_names(self):
        return tuple(sorted(name for name in self.names() if self.get(name).planning is not None))

    @cached_property
    def request_names(self):
        return frozenset(m.input_name for name in self.planning_names
                         for port in self.get(name).input_ports.values()
                         for source in port.request_sources for m in source.members)

    @cached_property
    def catalog_digest(self):
        from .planning_scope import fingerprint
        return fingerprint(dict(self.planning_fingerprints))

    @cached_property
    def planning_fingerprints(self):
        from .planning_scope import _tool_fingerprint
        return MappingProxyType({name: _tool_fingerprint(self.get(name)) for name in self.planning_names})

    @cached_property
    def execution_fields(self):
        from .llm_planner import _execution_fields
        from agent.schemas.orchestration import freeze_json_mapping
        return freeze_json_mapping({name: _execution_fields(self.get(name)) for name in self.planning_names},
                                   'wire-v3 metadata')

    @cached_property
    def execution_fingerprint(self):
        from agent.schemas.orchestration import _serialize
        from .planning_scope import fingerprint
        return fingerprint(_serialize(self.execution_fields))

    def __init__(self, specs: tuple[ToolSpec, ...]) -> None:
        if not isinstance(specs, tuple):
            raise TypeError("`specs` must be a tuple of ToolSpec values.")
        if not all(isinstance(spec, ToolSpec) for spec in specs):
            raise TypeError("Every registry entry must be a ToolSpec.")
        names = tuple(spec.name for spec in specs)
        if len(set(names)) != len(names):
            raise ValueError("Tool registry names must be unique.")
        by_name = {spec.name: spec for spec in specs}
        for spec in specs:
            if spec.annotation_children and ('output_dir' not in spec.required_arguments
                    or any(name not in by_name or by_name[name].annotation_children
                           or 'output_dir' not in by_name[name].required_arguments
                           for name in spec.annotation_children)):
                raise ValueError('Annotation requires registered non-coordinator children with managed outputs.')
        object.__setattr__(
            self, "_specs", MappingProxyType({spec.name: spec for spec in specs})
        )
        object.__setattr__(self, "_names", names)
        from agent.tools.scientific_authority import validate_registry_hooks
        object.__setattr__(self, "authority_kinds", MappingProxyType(validate_registry_hooks(self)))

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("ToolRegistry is immutable after construction.")

    def contains(self, name: str) -> bool:
        return name in self._specs

    def names(self) -> tuple[str, ...]:
        return self._names

    def get(self, name: str) -> ToolSpec:
        try:
            return self._specs[name]
        except KeyError as exc:
            raise UnknownToolError(
                f"Tool {name!r} is not in the executable allowlist."
            ) from exc

    def validate_arguments(
        self, name: str, arguments: Mapping[str, object], *, require_complete: bool = True
    ) -> Mapping[str, object]:
        spec = self.get(name)
        if not isinstance(arguments, Mapping):
            raise ToolArgumentError("Tool arguments must be a mapping.")
        supplied = set(arguments)
        required = set(spec.required_arguments)
        known = required.union(spec.optional_arguments)
        missing = sorted(required.difference(supplied))
        unknown = sorted(supplied.difference(known))
        if missing and require_complete:
            raise ToolArgumentError(
                f"Tool {name!r} is missing required arguments: {missing}."
            )
        if unknown:
            raise ToolArgumentError(
                f"Tool {name!r} received unknown arguments: {unknown}."
            )
        for argument_name, value in arguments.items():
            argument_spec = spec.required_arguments.get(
                argument_name, spec.optional_arguments.get(argument_name)
            )
            if argument_spec is None:  # pragma: no cover - checked above
                raise ToolArgumentError(f"Unknown argument {argument_name!r}.")
            from agent.schemas.prior_output import PriorOutputRef
            if spec.semantic_planning and argument_name in spec.ordered_arguments:
                port = spec.ordered_arguments[argument_name]
                if port.minimum_items == 1 and isinstance(value, (str, Path)):
                    argument_spec.validate(argument_name, value)
                    continue
                if not isinstance(value, (tuple, list)) or len(value) < port.minimum_items:
                    raise ToolArgumentError(f"{port.name} requires at least {port.minimum_items} inputs.")
                for item in value:
                    argument_spec.validate(argument_name, item)
                continue
            if isinstance(value, (list,tuple)) and any(isinstance(v, (PriorOutputRef, StepOutputRef)) for v in value):
                raise ToolArgumentError("Nested references require an ordered operand.")
            if isinstance(value, PriorOutputRef):
                semantic = spec.semantic_planning
                allowed = semantic is not None and any(
                    port.accepted_upstream_types and any(
                        member.field_name == argument_name for member in port.members
                    ) for port in semantic.consumer_ports
                )
                if not allowed:
                    raise ToolArgumentError("Historical reference requires an artifact input port.")
                # Literal validators run after exact reference resolution. Full
                # publication/member compatibility is checked during preflight.
                ArgumentSpec.validate(argument_spec, argument_name, value)
            else:
                argument_spec.validate(argument_name, value)
        # function_name has already passed the registered ArgumentSpec choices.
        # A keyword is scoped to that function, not to the union of the package.
        function = arguments.get('function_name')
        if spec.native_functions and isinstance(function, str) and isinstance(arguments.get('kwargs'), Mapping):
            unexpected = set(arguments['kwargs']) - set(spec.native_functions.functions[function])
            if unexpected:
                raise ToolArgumentError(f'Unknown keyword for {name}.{function}: {sorted(unexpected)}')
        return MappingProxyType(dict(arguments))

    def validate_result(self, name: str, result: object) -> None:
        self.get(name).result_contract.validate(result)

    def classify_exception(
        self,
        name: str,
        exception: Exception,
        *,
        step_id: str | None = None,
        attempt: int | None = None,
    ) -> AgentError:
        spec = self.get(name)
        from agent.tools._native_process import NativeExecutionError
        if isinstance(exception, NativeExecutionError):
            classification = _classify_tool_exception(exception)
        else:
            classification = spec.exception_classifier(exception)
        retryable = classification.code in spec.retryable_error_codes
        error = classified_agent_error(
            category=classification.category,
            code=classification.code,
            step_id=step_id,
            tool_name=name,
            exception_type=type(exception).__name__,
            same_step_retry_eligible=retryable,
            attempt=attempt,
            details=({} if classification.public_diagnostic is None else
                     {'public_diagnostic': classification.public_diagnostic}),
        )
        from .error_policy import public_error_message
        return dataclass_replace(error, message=public_error_message(error))


def _classify_tool_exception(exception: Exception) -> ErrorClassification:
    from agent.tools._native_process import NativeExecutionError
    if isinstance(exception, NativeExecutionError):
        if exception.code == 'NATIVE_SCIENTIFIC_RUNTIME_UNAVAILABLE':
            return ErrorClassification(ErrorCategory.ENVIRONMENT_ERROR, exception.code,
                                       exception.public_diagnostic)
        return ErrorClassification(
            ErrorCategory.ENVIRONMENT_ERROR if exception.code == 'NATIVE_EXECUTION_UNAVAILABLE'
            else ErrorCategory.TOOL_EXECUTION_ERROR if exception.code in ('NATIVE_EXECUTION_FAILED', 'EXACT_OT_FAILED')
            else ErrorCategory.RESOURCE_ERROR, exception.code)
    if isinstance(exception, FileNotFoundError):
        return ErrorClassification(ErrorCategory.RESOURCE_ERROR, "RESOURCE_NOT_FOUND")
    if isinstance(exception, FileExistsError):
        return ErrorClassification(ErrorCategory.USER_INPUT_ERROR, "OUTPUT_CONFLICT")
    if isinstance(exception, (ModuleNotFoundError, ImportError)):
        return ErrorClassification(
            ErrorCategory.ENVIRONMENT_ERROR, "DEPENDENCY_UNAVAILABLE"
        )
    if isinstance(exception, MemoryError):
        return ErrorClassification(
            ErrorCategory.RESOURCE_ERROR, "HOST_MEMORY_EXHAUSTED"
        )
    if _is_cuda_out_of_memory(exception):
        return ErrorClassification(ErrorCategory.RESOURCE_ERROR, "CUDA_OUT_OF_MEMORY")
    if isinstance(exception, OSError) and exception.errno == errno.ENOSPC:
        return ErrorClassification(ErrorCategory.RESOURCE_ERROR, "DISK_FULL")
    if isinstance(exception, RuntimeError):
        message = str(exception)
        if message.startswith("CUDA device ") and message.endswith(
            " was requested but CUDA is not available in this runtime."
        ):
            return ErrorClassification(
                ErrorCategory.ENVIRONMENT_ERROR, "CUDA_UNAVAILABLE"
            )
        return ErrorClassification(
            ErrorCategory.TOOL_EXECUTION_ERROR, "TOOL_RUNTIME_ERROR"
        )
    return ErrorClassification(ErrorCategory.TOOL_EXECUTION_ERROR, "TOOL_EXCEPTION")






def _classify_embedding_exception(exception: Exception) -> ErrorClassification:
    classification = _classify_tool_exception(exception)
    if (
        classification.code == "TOOL_EXCEPTION"
        and isinstance(exception, OSError)
    ):
        return ErrorClassification(
            ErrorCategory.RESOURCE_ERROR, "ARTIFACT_WRITE_FAILED"
        )
    return classification


def _classify_analysis_exception(exception: Exception) -> ErrorClassification:
    if isinstance(exception, (TypeError, ValueError)):
        return ErrorClassification(ErrorCategory.USER_INPUT_ERROR, "INVALID_ARGUMENT")
    return _classify_embedding_exception(exception)


def _classify_m81_exception(exception: Exception) -> ErrorClassification:
    if isinstance(exception, M81ScientificError):
        category = (
            ErrorCategory.RESOURCE_ERROR
            if exception.code == "INTEGER_SUM_OVERFLOW"
            else ErrorCategory.VERIFICATION_ERROR
            if exception.code == "SOURCE_CHANGED_DURING_READ"
            else ErrorCategory.USER_INPUT_ERROR
        )
        return ErrorClassification(category, exception.code)
    return _classify_analysis_exception(exception)


def _classify_m82_exception(exception: Exception) -> ErrorClassification:
    if isinstance(exception, M82ScientificError):
        if exception.code in {"HOST_MEMORY_EXHAUSTED", "DISK_FULL"}:
            category = ErrorCategory.RESOURCE_ERROR
        elif exception.code in {
            "RSCRIPT_UNAVAILABLE",
            "EDGER_PACKAGE_UNAVAILABLE",
            "EDGER_VERSION_UNSUPPORTED",
            "R_PACKAGE_VERSION_INCOMPATIBLE",
        }:
            category = ErrorCategory.ENVIRONMENT_ERROR
        elif exception.code == "SOURCE_CHANGED_DURING_READ":
            category = ErrorCategory.VERIFICATION_ERROR
        elif exception.code in {
            "DA_NO_FEATURES_AFTER_FILTER",
            "DA_FILTERED_LIBRARY_ZERO",
            "R_BACKEND_EXECUTION_FAILED",
            "R_BACKEND_PROTOCOL_INVALID",
            "DA_NUMERICAL_RESULT_INVALID",
            "ARTIFACT_WRITE_FAILED",
        }:
            category = ErrorCategory.TOOL_EXECUTION_ERROR
        else:
            category = ErrorCategory.USER_INPUT_ERROR
        return ErrorClassification(category, exception.code)
    return _classify_analysis_exception(exception)


def _is_cuda_out_of_memory(exception: Exception) -> bool:
    exception_type = type(exception)
    return (
        exception_type.__name__ == "OutOfMemoryError"
        and exception_type.__module__.startswith("torch")
    )


def _validate_inspection_result(result: Mapping[str, object]) -> None:
    if result["nnz"] is not None and not isinstance(result["nnz"], int):
        raise ToolResultContractError("inspect_scATAC field 'nnz' must be int or None.")
    if result["density"] is not None and not isinstance(result["density"], float):
        raise ToolResultContractError(
            "inspect_scATAC field 'density' must be float or None."
        )


def _validate_evaluation_result(result: Mapping[str, object]) -> None:
    if result["status"] != "success":
        raise ToolResultContractError(
            "evaluate_cell_clustering field 'status' must equal 'success'."
        )
    if result["finite"] is not True or result["cell_order_preserved"] is not True:
        raise ToolResultContractError(
            "evaluate_cell_clustering must report finite metrics and preserved order."
        )
    if (
        result["metric_backend"] != "scikit-learn"
        or result["average_method"] != "arithmetic"
        or result["report_schema_version"] != 1
    ):
        raise ToolResultContractError(
            "evaluate_cell_clustering has invalid metric or schema identity."
        )
    if (
        result["n_cells"] <= 0
        or result["n_reference_classes"] < 2
        or result["n_predicted_clusters"] < 1
    ):
        raise ToolResultContractError(
            "evaluate_cell_clustering has invalid scientific counts."
        )
    for name, lower in (
        ("nmi", 0.0),
        ("ari", -1.0),
        ("ami", -1.0),
        ("homogeneity", 0.0),
    ):
        value = result[name]
        if not math.isfinite(value) or not lower - 1e-12 <= value <= 1.0 + 1e-12:
            raise ToolResultContractError(
                f"evaluate_cell_clustering field {name!r} is outside its valid range."
            )
    forbidden = {"reference_labels", "predicted_labels", "cell_ids", "embeddings"}
    if forbidden.intersection(result):
        raise ToolResultContractError(
            "evaluate_cell_clustering must not return large scientific arrays."
        )


def _validate_label_transfer_result(result: Mapping[str, object]) -> None:
    if result["status"] != "success":
        raise ToolResultContractError(
            "transfer_cell_labels field 'status' must equal 'success'."
        )
    if (
        result["finite"] is not True
        or result["cell_order_preserved"] is not True
        or result["species_compatible"] is not True
        or result["checkpoint_compatible"] is not True
    ):
        raise ToolResultContractError(
            "transfer_cell_labels must report valid compatibility and output invariants."
        )
    if (
        result["embedding_dim"] != 512
        or result["embedding_dtype"] != "float32"
        or result["voting_method"] != "uniform_plurality"
        or result["artifact_schema_version"] != 1
    ):
        raise ToolResultContractError(
            "transfer_cell_labels has invalid scientific or schema identity."
        )
    n_query = result["n_query_cells"]
    assigned = result["assigned_count"]
    unassigned = result["unassigned_count"]
    if (
        result["n_reference_cells"] <= 0
        or n_query <= 0
        or result["n_reference_classes"] < 2
        or assigned < 0
        or unassigned < 0
        or assigned + unassigned != n_query
        or not math.isclose(
            result["assignment_rate"], assigned / n_query, rel_tol=0.0, abs_tol=1e-15
        )
    ):
        raise ToolResultContractError(
            "transfer_cell_labels has inconsistent scientific counts."
        )
    for name in (
        "annotation_sha256",
        "reference_embedding_sha256",
        "query_embedding_sha256",
        "reference_cell_ids_sha256",
        "query_cell_ids_sha256",
        "reference_labels_sha256",
        "model_config_sha256",
    ):
        digest = result[name]
        if not isinstance(digest, str) or len(digest) != 64:
            raise ToolResultContractError(
                f"transfer_cell_labels field {name!r} is not a SHA-256 digest."
            )
        try:
            int(digest, 16)
        except ValueError as exc:
            raise ToolResultContractError(
                f"transfer_cell_labels field {name!r} is not a SHA-256 digest."
            ) from exc
    forbidden = {
        "predictions",
        "confidences",
        "cell_ids",
        "reference_labels",
        "neighbor_indices",
        "distances",
        "embeddings",
    }
    if forbidden.intersection(result):
        raise ToolResultContractError(
            "transfer_cell_labels must not return per-cell or large scientific arrays."
        )




def _valid_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _validate_feature_space_result(result: Mapping[str, object]) -> None:
    if (
        result["status"] != "success"
        or result["artifact_schema_version"] not in (1, 2)
        or result["pseudobulk_eligible"] is not True
        or result["matrix_semantics"]
        not in {"fragment_counts", "insertion_counts", "binary_accessibility"}
        or result["matrix_source"] not in {"X", "layer"}
        or result["coordinate_source"] not in {"none", "var_columns", "feature_names"}
        or result["semantics_assertion_source"]
        not in {"structured_request", "structured_request_and_raw_uns"}
    ):
        raise ToolResultContractError("Feature-space result has invalid scientific identity.")
    if min(result["n_cells"], result["n_features"]) <= 0 or result["nnz"] < 0:
        raise ToolResultContractError("Feature-space result has invalid dimensions.")
    for name in (
        "feature_space_sha256",
        "feature_space_identity_sha256",
        "source_h5ad_sha256",
        "cell_ids_sha256",
        "feature_ids_sha256",
        "matrix_sha256",
    ):
        if not _valid_sha256(result[name]):
            raise ToolResultContractError(f"Feature-space field {name!r} is not SHA-256.")
    coordinate_digest = result["coordinates_sha256"]
    if (result["coordinate_source"] == "none") != (coordinate_digest is None):
        raise ToolResultContractError("Feature-space coordinate digest is inconsistent.")
    if coordinate_digest is not None and not _valid_sha256(coordinate_digest):
        raise ToolResultContractError("Feature-space coordinate digest is invalid.")
    forbidden = {"matrix", "cell_ids", "feature_ids", "coordinates"}
    if forbidden.intersection(result):
        raise ToolResultContractError("Feature-space result contains a large payload.")


def _validate_pseudobulk_result(result: Mapping[str, object]) -> None:
    if (
        result["status"] != "success"
        or result["artifact_schema_version"] != 1
        or result["aggregation_method"] != "sum"
        or result["output_dtype"] != "int64"
        or result["group_source"] not in {"raw_obs", "verified_annotation"}
        or result["all_cells_accounted_for"] is not True
        or result["feature_order_preserved"] is not True
    ):
        raise ToolResultContractError("Pseudobulk result has invalid scientific identity.")
    positive = (
        "n_cells", "n_features", "n_pseudobulks", "n_groups", "n_replicates",
        "n_conditions", "minimum_cells_per_pseudobulk", "maximum_cells_per_pseudobulk",
    )
    if any(result[name] <= 0 for name in positive) or result["matrix_nnz"] < 0 or result["total_sum"] < 0:
        raise ToolResultContractError("Pseudobulk result has invalid counts.")
    if result["minimum_cells_per_pseudobulk"] > result["maximum_cells_per_pseudobulk"]:
        raise ToolResultContractError("Pseudobulk cell-count range is invalid.")
    if not isinstance(result["covariate_keys"], list) or not all(
        isinstance(value, str) and value for value in result["covariate_keys"]
    ):
        raise ToolResultContractError("Pseudobulk covariate keys are invalid.")
    for name in (
        "pseudobulk_sha256", "feature_space_sha256",
        "feature_space_identity_sha256", "source_h5ad_sha256",
    ):
        if not _valid_sha256(result[name]):
            raise ToolResultContractError(f"Pseudobulk field {name!r} is not SHA-256.")
    forbidden = {"matrix", "cell_ids", "feature_ids", "unit_assignments", "metadata_vectors"}
    if forbidden.intersection(result):
        raise ToolResultContractError("Pseudobulk result contains a large payload.")


def _validate_differential_accessibility_result(
    result: Mapping[str, object],
) -> None:
    if (
        result["status"] != "success"
        or result["artifact_type"] != DA_ARTIFACT_TYPE
        or result["artifact_schema_version"] not in (1, DA_ARTIFACT_SCHEMA_VERSION)
        or result["backend_pipeline"] != EDGER_PIPELINE_ID
        or result["filtering_method"] != "edgeR::filterByExpr"
        or result["normalization_method"] != "TMM"
        or result["design_type"] not in {"independent", "paired"}
    ):
        raise ToolResultContractError(
            "Differential-accessibility result has invalid scientific identity."
        )
    positive = (
        "n_samples",
        "n_numerator_replicates",
        "n_denominator_replicates",
        "design_rank",
        "residual_degrees_of_freedom",
        "n_input_features",
        "n_tested_features",
    )
    if any(result[name] <= 0 for name in positive):
        raise ToolResultContractError(
            "Differential-accessibility result has invalid positive counts."
        )
    if result["n_filtered_features"] < 0 or (
        result["n_tested_features"] + result["n_filtered_features"]
        != result["n_input_features"]
    ):
        raise ToolResultContractError(
            "Differential-accessibility feature counts are inconsistent."
        )
    if (
        not isinstance(result["warning_codes"], list)
        or not all(
            isinstance(value, str) and value for value in result["warning_codes"]
        )
        or result["n_warnings"] != len(result["warning_codes"])
    ):
        raise ToolResultContractError(
            "Differential-accessibility warning metadata is invalid."
        )
    for name in (
        "da_sha256",
        "pseudobulk_sha256",
        "preparation_sha256",
        "analysis_sha256",
        "production_r_script_sha256",
    ):
        if not _valid_sha256(result[name]):
            raise ToolResultContractError(
                f"Differential-accessibility field {name!r} is not SHA-256."
            )
    if not isinstance(result["package_versions"], dict) or not all(
        isinstance(key, str)
        and key
        and isinstance(value, str)
        and value
        for key, value in result["package_versions"].items()
    ):
        raise ToolResultContractError(
            "Differential-accessibility package versions are invalid."
        )
    forbidden = {
        "matrix",
        "feature_ids",
        "row_eligibility",
        "design_matrix",
        "contrast",
        "statistics",
    }
    if forbidden.intersection(result):
        raise ToolResultContractError(
            "Differential-accessibility result contains a large payload."
        )


def _assert_signature_matches(spec: ToolSpec) -> None:
    signature = inspect.signature(spec.function)
    parameters = signature.parameters
    registered = set(spec.required_arguments).union(spec.optional_arguments)
    if set(parameters) != registered:
        raise RuntimeError(
            f"Registry contract for {spec.name!r} does not match its public signature."
        )
    signature_required = {
        name
        for name, parameter in parameters.items()
        if parameter.default is inspect.Parameter.empty
    }
    if signature_required != set(spec.required_arguments):
        raise RuntimeError(
            f"Registry required arguments for {spec.name!r} do not match its "
            "public signature."
        )


def _planning_argument(
    accepted_types: tuple[type, ...],
    description: str,
    *,
    choices: tuple[object, ...] = (),
    source: PlanningSourceEligibility = (
        PlanningSourceEligibility.REQUEST_INPUT_ONLY
    ),
    artifacts: tuple[ArtifactSemanticKind, ...] = (),
    scientific_parameter: bool = False,
    conversational_choice: bool = False,
    selection_options: tuple[str, ...] = (),
    planner_choice: bool = False,
    conversational_exact_string: bool = False,
    conversational_count: bool = False,
    conversational_percentage: bool = False,
    conversational_json_object: bool = False,
    conversational_members: tuple[tuple[str, str], ...] = (),
    conversational_member_pattern: str | None = None,
    observation_source: str | None = None,
    observation_axis: str = 'obs',
    operand_message: str | None = None,
    category_field: str | None = None,
    waiting_on: tuple[str, ...] = (),
    provenance: PlanningProvenanceRole | None = None,
    conditional_note: str | None = None,
    minimum: int | float | None = None,
) -> ArgumentSpec:
    return ArgumentSpec(
        accepted_types,
        choices=choices,
        minimum=minimum,
        planning=ArgumentPlanningSemantics(
            description=description,
            source_eligibility=source,
            accepted_artifact_kinds=artifacts,
            scientific_parameter=scientific_parameter,
            conversational_choice=conversational_choice,
            selection_options=selection_options,
            planner_choice=planner_choice,
            conversational_exact_string=conversational_exact_string,
            conversational_count=conversational_count,
            conversational_percentage=conversational_percentage,
            conversational_json_object=conversational_json_object,
            conversational_members=conversational_members,
            conversational_member_pattern=conversational_member_pattern,
            observation_source=observation_source,
            observation_axis=observation_axis,
            operand_message=operand_message, category_field=category_field, waiting_on=waiting_on,
            provenance_role=provenance,
            conditional_note=conditional_note,
        ),
    )


def _planning_result(
    description: str,
    *,
    bindable: bool,
    artifact: ArtifactSemanticKind | None = None,
    provenance: PlanningProvenanceRole | None = None,
) -> ResultFieldPlanningSemantics:
    return ResultFieldPlanningSemantics(
        description=description,
        downstream_bindable=bindable,
        artifact_kind=artifact,
        provenance_role=provenance,
    )


def _tool_planning(
    role: PlanningToolRole,
    description: str,
    *conditional_notes: str,
) -> ToolPlanningSemantics:
    return ToolPlanningSemantics(role, description, tuple(conditional_notes))


def _semantic_member(name: str, field_name: str | None = None) -> SemanticPortMember:
    return SemanticPortMember(name, field_name or name)


def _semantic_request_member(
    name: str, input_name: str | None = None
) -> SemanticRequestMember:
    return SemanticRequestMember(name, input_name or name)


def _semantic_request(
    selector: str,
    *members: SemanticRequestMember,
    lineage: SemanticLineage | None = None,
) -> SemanticRequestSourceSpec:
    return SemanticRequestSourceSpec(selector, tuple(members), lineage)


def _semantic_argument_port(
    argument_name: str,
    *,
    required: bool,
    port_name: str | None = None,
    input_name: str | None = None,
) -> SemanticConsumerPortSpec:
    selected_input = input_name or argument_name
    return SemanticConsumerPortSpec(
        port_name or argument_name,
        (_semantic_member("value", argument_name),),
        required,
        request_sources=(
            _semantic_request(
                selected_input,
                _semantic_request_member("value", selected_input),
            ),
        ),
    )


@cache
def build_default_tool_registry() -> ToolRegistry:
    """Share fixed capability definitions. Installed APIs and request offers stay live."""

    path_types = (str, Path)
    direct = PlanningSourceEligibility.REQUEST_INPUT_ONLY
    composable = PlanningSourceEligibility.REQUEST_INPUT_OR_UPSTREAM_RESULT
    branch = PlanningProvenanceRole.BRANCH_PRESERVING
    inspect_spec = ToolSpec(
        source_input_types={'dataset': ('h5ad',)}, additional_products={key: key for key in (
            'density', 'n_cells', 'n_features', 'nnz', 'obs_columns', 'obs_names_sample',
            'var_columns', 'var_names_sample', 'x_dtype', 'x_is_sparse', 'x_storage_type')},
        name="inspect_scATAC",
        scientific_contract=inspection_scientific_contract,
        function=inspect_scATAC, concurrent=True,
        required_arguments={
            "path": _planning_argument(
                path_types,
                "Raw scATAC-seq H5AD dataset to inspect.",
                source=composable,
                artifacts=(ArtifactSemanticKind.RAW_SCATAC,),
            )
        },
        optional_arguments={},
        result_contract=ResultContract(
            name="ScATACInspection",
            required_fields={
                "input_path": (str,),
                "n_cells": (int,),
                "n_features": (int,),
                "x_storage_type": (str,),
                "x_is_sparse": (bool,),
                "x_dtype": (str,),
                "nnz": (int, type(None)),
                "density": (float, type(None)),
                "obs_columns": (list,),
                "var_columns": (list,),
                "obs_names_sample": (list,),
                "var_names_sample": (list,),
            },
            validator=_validate_inspection_result,
            planning_fields={
                "input_path": _planning_result(
                    "Validated raw scATAC dataset path, preserving its branch identity.",
                    bindable=True,
                    artifact=ArtifactSemanticKind.RAW_SCATAC,
                    provenance=branch,
                )
            },
        ),
        exception_classifier=_classify_tool_exception,
        recovery_policy_version="inspect-scatac-v2",
        planning=_tool_planning(
            PlanningToolRole.INSPECTION,
            "Explore one AnnData dataset, including stored slots, actual low-cardinality labels and counts, missingness, unique counts and numerical metadata summaries. Supports compact embeddings without X.",
        ),
        semantic_planning=SemanticToolSpec(
            consumer_ports=(
                SemanticConsumerPortSpec(
                    "dataset",
                    (_semantic_member("dataset", "path"),),
                    True, primary_selector="input_path",
                    accepted_upstream_types=(
                        "raw_scatac_dataset.v1", "scatac_matrix_h5ad.v1", "hierarchical_annotation_h5ad.v1", "native_matrix_h5ad.v1", "cell_embedding_h5ad.v1"
                    ),
                    request_sources=(
                        _semantic_request(
                            "input_path",
                            _semantic_request_member("dataset", "input_path"),
                        ),
                        _semantic_request('source_path', _semantic_request_member('dataset', 'source_path')),
                        _semantic_request(
                            "reference_input_path",
                            _semantic_request_member(
                                "dataset", "reference_input_path"
                            ),
                            lineage=SemanticLineage.REFERENCE,
                        ),
                        _semantic_request(
                            "query_input_path",
                            _semantic_request_member("dataset", "query_input_path"),
                            lineage=SemanticLineage.QUERY,
                        ),
                    ),
                ),
            ),
            producer_ports=(
                SemanticProducerPortSpec(
                    "dataset",
                    "raw_scatac_dataset.v1",
                    (_semantic_member("dataset", "input_path"),),
                    lineage_from_port="dataset", identity_from_port="dataset",
                ),
            ),
        ),
    )
    evaluation_spec = ToolSpec(
        scientific_contract=evaluation_owner.scientific_contract,
        preparation_owner=evaluation_owner.prepare_operation,
        source_input_types={'analysis': ('h5ad',), 'ground_truth_dataset': ('h5ad',)},
        name="evaluate_cell_clustering",
        function=evaluate_cell_clustering,
        required_arguments={
            "analysis_path": _planning_argument(
                path_types,
                "H5AD carrying the selected predicted clustering labels.",
                source=composable,
                artifacts=(
                    ArtifactSemanticKind.RAW_SCATAC,
                ),
                provenance=branch,
            ),
            "reference_h5ad_path": _planning_argument(
                path_types,
                "H5AD carrying the reference labels on the same ordered cells. "
                "One H5AD can carry the distinct columns for both ports.",
                source=composable,
                artifacts=(ArtifactSemanticKind.RAW_SCATAC,),
                provenance=PlanningProvenanceRole.GROUND_TRUTH,
            ),
            "label_key": _planning_argument(
                (str,),
                "Exact observation column containing the requested reference annotations for comparison "
                "with the fixed clustering.",
                source=direct,
                scientific_parameter=True,
                observation_source="ground_truth_dataset",
                provenance=PlanningProvenanceRole.GROUND_TRUTH,
            ),
            "output_dir": _planning_argument(
                path_types,
                "Destination directory for the clustering-evaluation report.",
                source=direct,
            ),
        },
        optional_arguments={
            "plot": _planning_argument((bool,), "Draw evaluation figures (default true).", source=direct, scientific_parameter=True),
            "plot_umap": _planning_argument((bool,), "Show clusters and reference on a shared UMAP when available (default true).", source=direct, scientific_parameter=True),
            **{key: _planning_argument((str,), title, source=direct, scientific_parameter=True)
               for key, title in (("umap_slot", "Existing UMAP slot"), ("neighbors_key", "Scanpy neighborhood"),
                                  ("use_rep", "Embedding for UMAP"))},
            "umap_seed": _planning_argument((int,), "Random seed for new layouts only.", source=direct, scientific_parameter=True),
            "cluster_key": _planning_argument(
                (str,),
                "Explicit observation key containing fixed predicted clusters.",
                source=direct,
                scientific_parameter=True,
                observation_source="analysis",
            ),
            "overwrite": _planning_argument(
                (bool,),
                "Whether an existing identical report may be replaced.",
                source=direct,
            ),
        },
        result_contract=ResultContract(
            name="CellClusteringEvaluationToolResult",
            required_fields={
                "status": (str,),
                "analysis_path": (str,),
                "reference_h5ad_path": (str,),
                "report_path": (str,),
                "label_key": (str,),
                "cluster_key": (str,),
                "n_cells": (int,),
                "n_reference_classes": (int,),
                "n_predicted_clusters": (int,),
                "nmi": (float,),
                "ari": (float,),
                "ami": (float,),
                "homogeneity": (float,),
                "finite": (bool,),
                "cell_order_preserved": (bool,),
                "metric_backend": (str,),
                "average_method": (str,),
                "report_schema_version": (int,),
                "software_versions": (dict,),
            },
            validator=_validate_evaluation_result,
            planning_fields={
                "report_path": _planning_result(
                    "Persisted clustering-evaluation metrics report.",
                    bindable=True,
                    artifact=ArtifactSemanticKind.CLUSTERING_EVALUATION_REPORT,
                )
            },
        ),
        exception_classifier=_classify_analysis_exception,
        recovery_policy_version="evaluate-cell-clustering-v1",
        planning=_tool_planning(
            PlanningToolRole.EVALUATION,
            "Evaluate already-fixed clusters against ordered ground-truth labels.",
            "Keep both operands fixed. A prior search that used the number of reference categories "
            "conditions the interpretation of the agreement scores.",
        ),
        semantic_planning=SemanticToolSpec(
            consumer_ports=(
                SemanticConsumerPortSpec.supplied(
                    "analysis",
                    (_semantic_member("analysis", "analysis_path"),),
                    True,
                    accepted_upstream_types=(
                        "native_matrix_h5ad.v1",
                        "raw_scatac_dataset.v1",
                    ),
                    upstream_member_names=(("native_matrix_h5ad.v1", "analysis", "dataset"),
                                           ("raw_scatac_dataset.v1", "analysis", "dataset")),
                ),
                SemanticConsumerPortSpec(
                    "ground_truth_dataset",
                    (_semantic_member("dataset", "reference_h5ad_path"),),
                    True,
                    request_sources=(
                        _semantic_request(
                            "reference_h5ad_path",
                            _semantic_request_member(
                                "dataset", "reference_h5ad_path"
                            ),
                            lineage=SemanticLineage.GROUND_TRUTH,
                        ),
                        _semantic_request(
                            "input_path",
                            _semantic_request_member("dataset", "input_path"),
                            lineage=SemanticLineage.GROUND_TRUTH,
                        ),
                    ),
                    accepted_upstream_types=("raw_scatac_dataset.v1", "native_matrix_h5ad.v1"),
                ),
                _semantic_argument_port("label_key", required=True),
                _semantic_argument_port("output_dir", required=True),
                *(_semantic_argument_port(key, required=False) for key in ("cluster_key", "plot", "plot_umap", "umap_seed", "umap_slot", "neighbors_key", "use_rep")),
                _semantic_argument_port("overwrite", required=False),
            ),
            producer_ports=(
                SemanticProducerPortSpec(
                    "clustering_evaluation",
                    "clustering_evaluation.v1",
                    (_semantic_member("report", "report_path"),),
                ),
            ),
        ),
    )
    label_transfer_spec = ToolSpec(
        scientific_contract=transfer_owner.scientific_contract,
        source_input_types={'reference_dataset': ('h5ad',), 'query_dataset': ('h5ad',)},
        name="transfer_cell_labels",
        function=transfer_cell_labels,
        required_arguments={
            "reference_embedding_path": _planning_argument(
                path_types,
                "EpiZoo embedding for the annotated reference cells.",
                source=composable,
                artifacts=(ArtifactSemanticKind.EPIZOO_EMBEDDING,),
                provenance=PlanningProvenanceRole.REFERENCE,
            ),
            "reference_cell_ids_path": _planning_argument(
                path_types,
                "Ordered cell IDs aligned with the reference embedding.",
                source=composable,
                artifacts=(ArtifactSemanticKind.ORDERED_CELL_IDS,),
                provenance=PlanningProvenanceRole.REFERENCE,
            ),
            "reference_h5ad_path": _planning_argument(
                path_types,
                "Annotated raw scATAC dataset for the reference branch.",
                source=composable,
                artifacts=(ArtifactSemanticKind.RAW_SCATAC,),
                provenance=PlanningProvenanceRole.REFERENCE,
            ),
            "reference_label_key": _planning_argument(
                (str,),
                "Biological label column in the reference dataset.",
                source=direct,
                scientific_parameter=True,
                observation_source="reference_dataset",
                provenance=PlanningProvenanceRole.REFERENCE,
            ),
            "query_embedding_path": _planning_argument(
                path_types,
                "EpiZoo embedding for the unlabeled query cells.",
                source=composable,
                artifacts=(ArtifactSemanticKind.EPIZOO_EMBEDDING,),
                provenance=PlanningProvenanceRole.QUERY,
            ),
            "query_cell_ids_path": _planning_argument(
                path_types,
                "Ordered cell IDs aligned with the query embedding.",
                source=composable,
                artifacts=(ArtifactSemanticKind.ORDERED_CELL_IDS,),
                provenance=PlanningProvenanceRole.QUERY,
            ),
            "query_h5ad_path": _planning_argument(
                path_types,
                "Raw scATAC dataset for the query branch.",
                source=composable,
                artifacts=(ArtifactSemanticKind.RAW_SCATAC,),
                provenance=PlanningProvenanceRole.QUERY,
            ),
            "output_dir": _planning_argument(
                path_types,
                "Destination directory for the cell-annotation artifact.",
                source=direct,
            ),
            "reference_species": _planning_argument(
                (str,),
                "Species provenance for the reference embedding.",
                choices=("human", "mouse"),
                source=composable,
                scientific_parameter=True,
                provenance=PlanningProvenanceRole.REFERENCE,
            ),
            "query_species": _planning_argument(
                (str,),
                "Species provenance for the query embedding.",
                choices=("human", "mouse"),
                source=composable,
                scientific_parameter=True,
                provenance=PlanningProvenanceRole.QUERY,
            ),
            "reference_checkpoint_path": _planning_argument(
                path_types,
                "Checkpoint provenance for the reference embedding.",
                source=composable,
                artifacts=(ArtifactSemanticKind.EPIZOO_CHECKPOINT,),
                scientific_parameter=True,
                provenance=PlanningProvenanceRole.REFERENCE,
            ),
            "query_checkpoint_path": _planning_argument(
                path_types,
                "Checkpoint provenance for the query embedding.",
                source=composable,
                artifacts=(ArtifactSemanticKind.EPIZOO_CHECKPOINT,),
                scientific_parameter=True,
                provenance=PlanningProvenanceRole.QUERY,
            ),
        },
        optional_arguments={
            "n_neighbors": _planning_argument(
                (int,),
                "Explicit number of reference neighbors used for transfer.",
                source=direct,
                scientific_parameter=True,
            ),
            "metric": _planning_argument(
                (str,),
                "Explicit reference-to-query distance metric.",
                choices=("euclidean", "cosine"),
                source=direct,
                scientific_parameter=True,
            ),
            "min_confidence": _planning_argument(
                (int, float),
                "Explicit minimum uniform-vote assignment confidence.",
                source=direct,
                scientific_parameter=True,
            ),
            "overwrite": _planning_argument(
                (bool,),
                "Whether an existing identical annotation may be replaced.",
                source=direct,
            ),
        },
        result_contract=ResultContract(
            name="CellLabelTransferToolResult",
            required_fields={
                "status": (str,),
                "annotation_path": (str,),
                "annotation_sha256": (str,),
                "reference_embedding_path": (str,),
                "reference_cell_ids_path": (str,),
                "reference_h5ad_path": (str,),
                "query_embedding_path": (str,),
                "query_cell_ids_path": (str,),
                "query_h5ad_path": (str,),
                "checkpoint_path": (str,),
                "reference_label_key": (str,),
                "n_reference_cells": (int,),
                "n_query_cells": (int,),
                "n_reference_classes": (int,),
                "assigned_count": (int,),
                "unassigned_count": (int,),
                "assignment_rate": (float,),
                "embedding_dim": (int,),
                "embedding_dtype": (str,),
                "n_neighbors": (int,),
                "metric": (str,),
                "voting_method": (str,),
                "min_confidence": (float,),
                "backend": (str,),
                "species": (str,),
                "species_compatible": (bool,),
                "checkpoint_compatible": (bool,),
                "cell_order_preserved": (bool,),
                "finite": (bool,),
                "reference_embedding_sha256": (str,),
                "query_embedding_sha256": (str,),
                "reference_cell_ids_sha256": (str,),
                "query_cell_ids_sha256": (str,),
                "reference_labels_sha256": (str,),
                "model_config_sha256": (str,),
                "artifact_schema_version": (int,),
                "software_versions": (dict,),
            },
            validator=_validate_label_transfer_result,
            planning_fields={
                "annotation_path": _planning_result(
                    "Compact query cell-annotation artifact produced by label transfer.",
                    bindable=True,
                    artifact=ArtifactSemanticKind.CELL_ANNOTATION,
                    provenance=PlanningProvenanceRole.QUERY,
                )
            },
        ),
        exception_classifier=_classify_analysis_exception,
        recovery_policy_version="transfer-cell-labels-v1",
        planning=_tool_planning(
            PlanningToolRole.OPERATION,
            "Transfer reference biological labels to query cells in EpiZoo space.",
            "Reference and query embeddings must retain their own aligned cell IDs, "
            "species, and checkpoint provenance; branch order is irrelevant.",
            "Reference and query species must match and checkpoint paths must resolve "
            "to the same checkpoint.",
        ),
        semantic_planning=SemanticToolSpec(
            consumer_ports=(
                SemanticConsumerPortSpec(
                    "reference_dataset",
                    (_semantic_member("dataset", "reference_h5ad_path"),),
                    True,
                    request_sources=(
                        _semantic_request(
                            "reference_input_path",
                            _semantic_request_member(
                                "dataset", "reference_input_path"
                            ),
                            lineage=SemanticLineage.REFERENCE,
                        ),
                    ),
                    accepted_upstream_types=("raw_scatac_dataset.v1", "native_matrix_h5ad.v1"),
                    required_lineage=SemanticLineage.REFERENCE,
                ),
                SemanticConsumerPortSpec(
                    "query_dataset",
                    (_semantic_member("dataset", "query_h5ad_path"),),
                    True,
                    request_sources=(
                        _semantic_request(
                            "query_input_path",
                            _semantic_request_member("dataset", "query_input_path"),
                            lineage=SemanticLineage.QUERY,
                        ),
                    ),
                    accepted_upstream_types=("raw_scatac_dataset.v1", "native_matrix_h5ad.v1"),
                    required_lineage=SemanticLineage.QUERY,
                ),
                SemanticConsumerPortSpec(
                    "reference_embedding",
                    (
                        _semantic_member(
                            "embedding", "reference_embedding_path"
                        ),
                        _semantic_member("cell_ids", "reference_cell_ids_path"),
                        _semantic_member("species", "reference_species"),
                        _semantic_member(
                            "checkpoint", "reference_checkpoint_path"
                        ),
                    ),
                    True,
                    request_sources=(
                        _semantic_request(
                            "reference_embedding_path",
                            _semantic_request_member(
                                "embedding", "reference_embedding_path"
                            ),
                            _semantic_request_member(
                                "cell_ids", "reference_cell_ids_path"
                            ),
                            _semantic_request_member(
                                "species", "reference_species"
                            ),
                            _semantic_request_member(
                                "checkpoint", "reference_checkpoint_path"
                            ),
                            lineage=SemanticLineage.REFERENCE,
                        ),
                    ),
                    accepted_upstream_types=("epizoo_embedding_bundle.v1",),
                    required_lineage=SemanticLineage.REFERENCE,
                ),
                SemanticConsumerPortSpec(
                    "query_embedding",
                    (
                        _semantic_member("embedding", "query_embedding_path"),
                        _semantic_member("cell_ids", "query_cell_ids_path"),
                        _semantic_member("species", "query_species"),
                        _semantic_member(
                            "checkpoint", "query_checkpoint_path"
                        ),
                    ),
                    True,
                    request_sources=(
                        _semantic_request(
                            "query_embedding_path",
                            _semantic_request_member(
                                "embedding", "query_embedding_path"
                            ),
                            _semantic_request_member(
                                "cell_ids", "query_cell_ids_path"
                            ),
                            _semantic_request_member("species", "query_species"),
                            _semantic_request_member(
                                "checkpoint", "query_checkpoint_path"
                            ),
                            lineage=SemanticLineage.QUERY,
                        ),
                    ),
                    accepted_upstream_types=("epizoo_embedding_bundle.v1",),
                    required_lineage=SemanticLineage.QUERY,
                ),
                _semantic_argument_port("reference_label_key", required=True),
                _semantic_argument_port("output_dir", required=True),
                _semantic_argument_port("n_neighbors", required=False),
                _semantic_argument_port("metric", required=False),
                _semantic_argument_port("min_confidence", required=False),
                _semantic_argument_port(
                    "overwrite",
                    required=False,
                    input_name="transfer_overwrite",
                ),
            ),
            producer_ports=(
                SemanticProducerPortSpec(
                    "annotation",
                    "cell_annotation.v1",
                    (_semantic_member("annotation", "annotation_path"),),
                    lineage_from_port="query_dataset",
                    accepted_file_sha256_field="annotation_sha256",
                ),
            ),
        ),
    )
    from agent.tools.analysis import replicate_pseudobulk as feature_owner
    feature_space_spec = ToolSpec(
        scientific_contract=feature_owner.feature_space_contract,
        preparation_owner=feature_owner.prepare_feature_space,
        source_input_types={'input_path': ('h5ad',)},
        name="validate_scATAC_feature_space",
        function=validate_scATAC_feature_space,
        required_arguments={
            "input_path": _planning_argument(
                path_types,
                "scATAC regulatory count matrix to validate; dense X and sparse CSR/CSC storage are supported.",
                source=composable,
                artifacts=(ArtifactSemanticKind.RAW_SCATAC,),
            ),
            "output_dir": _planning_argument(
                path_types,
                "Destination directory for the feature-space manifest.",
                source=direct,
            ),
            "matrix_source": _planning_argument(
                (str,),
                "Exact matrix source in the raw dataset.",
                choices=("X", "layer"),
                source=direct,
                scientific_parameter=True,
                conversational_choice=True,
            ),
            "matrix_semantics": _planning_argument(
                (str,),
                "Declared scientific semantics of the regulatory matrix values.",
                choices=(
                    "fragment_counts",
                    "insertion_counts",
                    "binary_accessibility",
                    "normalized_continuous",
                ),
                source=direct,
                scientific_parameter=True,
                conversational_choice=True,
            ),
            "species": _planning_argument(
                (str,),
                "Species of the raw scATAC feature space.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
            ),
            "genome_assembly": _planning_argument(
                (str,),
                "Genome assembly matching the declared species.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
            ),
            "coordinate_source": _planning_argument(
                (str,),
                "Whether coordinates are absent, supplied by var columns, or explicitly encoded in feature names; the coordinate convention remains required.",
                choices=("none", "var_columns", "feature_names"),
                source=direct,
                scientific_parameter=True,
                conversational_choice=True,
            ),
        },
        optional_arguments={
            "layer_key": _planning_argument(
                (str, type(None)),
                "Layer name when matrix_source is layer; otherwise null or omitted.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
                conditional_note=(
                    "Required when matrix_source is layer and incompatible with "
                    "matrix_source X."
                ),
            ),
            "feature_chrom_key": _planning_argument(
                (str, type(None)),
                "Chromosome var-column key when coordinates come from var columns.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
                conditional_note=(
                    "Required when coordinate_source is var_columns; otherwise null "
                    "or omitted."
                ),
            ),
            "feature_start_key": _planning_argument(
                (str, type(None)),
                "Start-coordinate var-column key when coordinates use var columns.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
                conditional_note=(
                    "Required when coordinate_source is var_columns; otherwise null "
                    "or omitted."
                ),
            ),
            "feature_end_key": _planning_argument(
                (str, type(None)),
                "End-coordinate var-column key when coordinates use var columns.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
                conditional_note=(
                    "Required when coordinate_source is var_columns; otherwise null "
                    "or omitted."
                ),
            ),
            "coordinate_system": _planning_argument(
                (str, type(None)),
                "Coordinate convention when coordinates use var columns.",
                choices=("zero_based_half_open", "one_based_closed", None),
                source=direct,
                scientific_parameter=True,
                conversational_choice=True,
                conditional_note=(
                    "Required when coordinate_source is var_columns; otherwise null "
                    "or omitted."
                ),
            ),
            "semantics_metadata_key": _planning_argument(
                (str, type(None)),
                "Optional raw uns key corroborating the declared matrix semantics.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
            ),
            "overwrite": _planning_argument(
                (bool,),
                "Whether an existing identical manifest may be replaced.",
                source=direct,
            ),
        },
        result_contract=ResultContract(
            name="ScATACFeatureSpaceToolResult",
            required_fields={
                "status": (str,), "feature_space_path": (str,),
                "feature_space_sha256": (str,), "feature_space_identity_sha256": (str,),
                "input_path": (str,), "source_h5ad_sha256": (str,),
                "matrix_source": (str,), "layer_key": (str, type(None)),
                "matrix_semantics": (str,), "semantics_assertion_source": (str,),
                "pseudobulk_eligible": (bool,), "species": (str,),
                "genome_assembly": (str,), "coordinate_source": (str,),
                "coordinate_system": (str, type(None)), "n_cells": (int,),
                "n_features": (int,), "nnz": (int,), "source_dtype": (str,),
                "source_sparse_format": (str,), "cell_ids_sha256": (str,),
                "feature_ids_sha256": (str,), "matrix_sha256": (str,),
                "coordinates_sha256": (str, type(None)),
                "artifact_schema_version": (int,), "software_versions": (dict,),
            },
            validator=_validate_feature_space_result,
            planning_fields={
                "feature_space_path": _planning_result(
                    "Verified feature-space provenance manifest.",
                    bindable=True,
                    artifact=ArtifactSemanticKind.FEATURE_SPACE_MANIFEST,
                )
            },
        ),
        exception_classifier=_classify_m81_exception,
        recovery_policy_version="validate-scatac-feature-space-v1",
        planning=_tool_planning(
            PlanningToolRole.VALIDATION,
            "Validate raw regulatory feature space and persist its provenance manifest.",
            "Species and assembly are retained declarations; count aggregation does not qualify genome-reference compatibility.",
            "Only fragment_counts, insertion_counts, or binary_accessibility are "
            "eligible for replicate pseudobulk.",
        ),
        semantic_planning=SemanticToolSpec(
            consumer_ports=tuple(
                (SemanticConsumerPortSpec.supplied('input_path',(_semantic_member('dataset','input_path'),),True,
                    accepted_upstream_types=('scatac_matrix_h5ad.v1','hierarchical_annotation_h5ad.v1','native_matrix_h5ad.v1')) if argument=='input_path'
                 else _semantic_argument_port(argument, required=required))
                for argument, required in (
                    ("input_path", True),
                    ("output_dir", True),
                    ("matrix_source", True),
                    ("matrix_semantics", True),
                    ("species", True),
                    ("genome_assembly", True),
                    ("coordinate_source", True),
                    ("layer_key", False),
                    ("feature_chrom_key", False),
                    ("feature_start_key", False),
                    ("feature_end_key", False),
                    ("coordinate_system", False),
                    ("semantics_metadata_key", False),
                    ("overwrite", False),
                )
            ),
            producer_ports=(
                SemanticProducerPortSpec(
                    "feature_space",
                    "validated_feature_space.v1",
                    (_semantic_member("artifact", "feature_space_path"),),
                    observation_sha256_field="feature_space_sha256",
                ),
            ),
        ),
    )
    pseudobulk_spec = ToolSpec(
        scientific_contract=feature_owner.pseudobulk_contract,
        preparation_owner=feature_owner.prepare_pseudobulk,
        application_inputs=frozenset({'group_annotation_path'}),
        name="build_replicate_pseudobulk",
        function=build_replicate_pseudobulk,
        required_arguments={
            "feature_space_path": _planning_argument(
                path_types,
                "Verified regulatory feature-space manifest.",
                source=composable,
                artifacts=(ArtifactSemanticKind.FEATURE_SPACE_MANIFEST,),
            ),
            "replicate_key": _planning_argument(
                (str,),
                "Raw observation column identifying biological replicates.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
            ),
            "group_key": _planning_argument(
                (str,),
                "Biological group column or fixed predicted-label key.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
            ),
            "condition_key": _planning_argument(
                (str,),
                "Raw observation column identifying comparison conditions.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
            ),
            "output_dir": _planning_argument(
                path_types,
                "Destination directory for the replicate-pseudobulk artifact.",
                source=direct,
            ),
            "group_source": _planning_argument(
                (str,),
                "Whether groups come from raw observations or a verified annotation.",
                choices=("raw_obs", "verified_annotation"),
                source=direct,
                scientific_parameter=True,
                conversational_choice=True,
            ),
        },
        optional_arguments={
            "group_annotation_path": _planning_argument(
                (str, Path, type(None)),
                "Verified cell annotation supplying groups when requested.",
                source=composable,
                artifacts=(ArtifactSemanticKind.CELL_ANNOTATION,),
                conditional_note=(
                    "Required when group_source is verified_annotation; otherwise "
                    "null or omitted."
                ),
            ),
            "covariate_keys": _planning_argument(
                (list, tuple),
                "Ordered raw observation columns retained as pseudobulk covariates.",
                source=direct,
                scientific_parameter=True,
            ),
            "overwrite": _planning_argument(
                (bool,),
                "Whether an existing identical pseudobulk may be replaced.",
                source=direct,
            ),
        },
        result_contract=ResultContract(
            name="ReplicatePseudobulkToolResult",
            required_fields={
                "status": (str,), "pseudobulk_path": (str,),
                "pseudobulk_sha256": (str,), "feature_space_path": (str,),
                "feature_space_sha256": (str,), "feature_space_identity_sha256": (str,),
                "source_h5ad_path": (str,), "source_h5ad_sha256": (str,),
                "matrix_semantics": (str,), "output_value_semantics": (str,),
                "aggregation_method": (str,), "output_dtype": (str,),
                "group_source": (str,), "group_key": (str,),
                "replicate_key": (str,), "condition_key": (str,),
                "covariate_keys": (list,), "n_cells": (int,),
                "n_features": (int,), "n_pseudobulks": (int,),
                "n_groups": (int,), "n_replicates": (int,),
                "n_conditions": (int,), "minimum_cells_per_pseudobulk": (int,),
                "maximum_cells_per_pseudobulk": (int,), "matrix_nnz": (int,),
                "total_sum": (int,), "all_cells_accounted_for": (bool,),
                "feature_order_preserved": (bool,), "artifact_schema_version": (int,),
                "software_versions": (dict,),
            },
            validator=_validate_pseudobulk_result,
            planning_fields={
                "pseudobulk_path": _planning_result(
                    "Replicate-aware sparse SUM pseudobulk artifact.",
                    bindable=True,
                    artifact=ArtifactSemanticKind.REPLICATE_PSEUDOBULK,
                )
            },
        ),
        exception_classifier=_classify_m81_exception,
        recovery_policy_version="build-replicate-pseudobulk-v1",
        planning=_tool_planning(
            PlanningToolRole.OPERATION,
            "Build replicate-aware sparse SUM pseudobulks from a verified feature space.",
            "group_annotation_path is used only with group_source verified_annotation.",
        ),
        semantic_planning=SemanticToolSpec(
            consumer_ports=(
                SemanticConsumerPortSpec(
                    "feature_space",
                    (_semantic_member("artifact", "feature_space_path"),),
                    True,
                    accepted_upstream_types=("validated_feature_space.v1",),
                ),
                SemanticConsumerPortSpec.supplied(
                    "group_annotation",
                    (
                        _semantic_member(
                            "annotation", "group_annotation_path"
                        ),
                    ),
                    False,
                    accepted_upstream_types=("cell_annotation.v1",),
                ),
                *(
                    _semantic_argument_port(argument, required=required)
                    for argument, required in (
                        ("replicate_key", True),
                        ("group_key", True),
                        ("condition_key", True),
                        ("output_dir", True),
                        ("group_source", True),
                        ("covariate_keys", False),
                        ("overwrite", False),
                    )
                ),
            ),
            producer_ports=(
                SemanticProducerPortSpec(
                    "pseudobulk",
                    "replicate_pseudobulk.v1",
                    (_semantic_member("artifact", "pseudobulk_path"),),
                    observation_sha256_field="pseudobulk_sha256",
                    accepted_file_sha256_field="pseudobulk_sha256",
                ),
            ),
        ),
    )
    from agent.tools.analysis import differential_accessibility as da_owner
    differential_accessibility_spec = ToolSpec(
        scientific_contract=da_scientific_contract,
        preparation_owner=da_owner.prepare_operation,
        name="run_replicate_differential_accessibility",
        function=run_replicate_differential_accessibility,
        required_arguments={
            "pseudobulk_path": _planning_argument(
                path_types,
                "Verified replicate-pseudobulk artifact to analyze.",
                source=composable,
                artifacts=(ArtifactSemanticKind.REPLICATE_PSEUDOBULK,),
            ),
            "group_value": _planning_argument(
                (str,),
                "Exact biological group selected for the contrast.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
            ),
            "condition_key": _planning_argument(
                (str,),
                "Condition key recorded in the pseudobulk artifact.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
            ),
            "numerator_condition": _planning_argument(
                (str,),
                "Exact numerator condition for the directional contrast.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
            ),
            "denominator_condition": _planning_argument(
                (str,),
                "Exact denominator condition for the directional contrast.",
                source=direct,
                scientific_parameter=True,
                conversational_exact_string=True,
            ),
            "design_type": _planning_argument(
                (str,),
                "Explicit independent or paired replicate design.",
                choices=("independent", "paired"),
                source=direct,
                scientific_parameter=True,
                conversational_choice=True,
            ),
            "output_dir": _planning_argument(
                path_types,
                "Destination directory for differential-accessibility results.",
                source=direct,
            ),
        },
        optional_arguments={
            "covariates": _planning_argument(
                (list, tuple),
                "Ordered additive covariate specifications for the design matrix.",
                source=direct,
                scientific_parameter=True,
            ),
            "overwrite": _planning_argument(
                (bool,),
                "Whether an existing identical result may be replaced.",
                source=direct,
            ),
        },
        result_contract=ResultContract(
            name="ReplicateDifferentialAccessibilityToolResult",
            required_fields={
                "status": (str,),
                "da_path": (str,),
                "da_sha256": (str,),
                "artifact_type": (str,),
                "artifact_schema_version": (int,),
                "pseudobulk_path": (str,),
                "pseudobulk_sha256": (str,),
                "preparation_sha256": (str,),
                "analysis_sha256": (str,),
                "group_value": (str,),
                "condition_key": (str,),
                "numerator_condition": (str,),
                "denominator_condition": (str,),
                "design_type": (str,),
                "n_samples": (int,),
                "n_numerator_replicates": (int,),
                "n_denominator_replicates": (int,),
                "design_rank": (int,),
                "residual_degrees_of_freedom": (int,),
                "warning_codes": (list,),
                "n_warnings": (int,),
                "n_input_features": (int,),
                "n_tested_features": (int,),
                "n_filtered_features": (int,),
                "filtering_method": (str,),
                "normalization_method": (str,),
                "backend_pipeline": (str,),
                "production_r_script_sha256": (str,),
                "r_version": (str,),
                "bioconductor_version": (str,),
                "edger_version": (str,),
                "package_versions": (dict,),
            },
            validator=_validate_differential_accessibility_result,
            planning_fields={
                "da_path": _planning_result(
                    "Compact differential-accessibility result artifact.",
                    bindable=True,
                    artifact=(
                        ArtifactSemanticKind.DIFFERENTIAL_ACCESSIBILITY_RESULT
                    ),
                )
            },
        ),
        exception_classifier=_classify_m82_exception,
        retryable_error_codes=frozenset(),
        recovery_policy_version=(
            "run-replicate-differential-accessibility-edger-ql-v1"
        ),
        planning=_tool_planning(
            PlanningToolRole.OPERATION,
            "Run fixed replicate-aware differential accessibility on pseudobulk.",
            "Numerator and denominator conditions must be distinct values present "
            "under condition_key for the selected group.",
            "A paired design requires compatible paired-replicate structure in the "
            "pseudobulk artifact.",
        ),
        semantic_planning=SemanticToolSpec(
            consumer_ports=(
                SemanticConsumerPortSpec.supplied(
                    "pseudobulk",
                    (_semantic_member("artifact", "pseudobulk_path"),),
                    True,
                    accepted_upstream_types=("replicate_pseudobulk.v1",),
                ),
                *(
                    _semantic_argument_port(argument, required=required)
                    for argument, required in (
                        ("group_value", True),
                        ("condition_key", True),
                        ("numerator_condition", True),
                        ("denominator_condition", True),
                        ("design_type", True),
                        ("output_dir", True),
                        ("covariates", False),
                        ("overwrite", False),
                    )
                ),
            ),
            producer_ports=(
                SemanticProducerPortSpec(
                    "differential_accessibility",
                    "differential_accessibility.v1",
                    (_semantic_member("artifact", "da_path"),),
                    accepted_file_sha256_field="da_sha256",
                ),
            ),
        ),
    )
    from .matrix_adoption_registry import matrix_adoption_tool_spec
    from .annotation_registry import annotation_tool_spec
    from .matrix_adoption_registry import neutral_adoption_tool_spec
    from .fragment_inspection_registry import tool_spec as fragment_inspection_tool_spec
    from .macs3_registry import tool_spec as macs3_tool_spec
    from .chromvar_registry import tool_spec as chromvar_tool_spec
    from .motifmatchr_registry import tool_spec as motifmatchr_tool_spec
    from .archr_registry import tool_spec as archr_tool_spec
    from .monalisa_registry import tool_spec as monalisa_tool_spec
    from .cicero_cds_registry import tool_spec as cicero_cds_tool_spec
    from .native_table_registry import tool_specs as native_table_tool_specs
    from .native_matrix_registry import tool_specs as native_matrix_tool_specs
    from .concat_registry import tool_spec as concat_tool_spec
    from .subset_registry import tool_spec as subset_tool_spec
    from .partition_registry import tool_spec as partition_tool_spec
    from .observation_statistics_registry import tool_spec as observation_statistics_spec
    from .chromap_registry import tool_spec as chromap_native_tool_spec
    from .chromvar_native_registry import tool_spec as chromvar_native_tool_spec
    from .sequence_registry import tool_specs as sequence_tool_specs
    from .native_callable_registry import tool_spec as native_callable_tool_spec
    from .cell_representation_registry import tool_specs as representation_tool_specs
    from .ccre_evolution_registry import tool_specs as ccre_evolution_tool_specs
    from .go_enrichment_registry import tool_spec as go_enrichment_tool_spec
    from .motif_enrichment_registry import tool_spec as motif_enrichment_tool_spec
    from .gwas_enrichment_registry import tool_spec as gwas_enrichment_tool_spec
    from .dna_variant_registry import tool_spec as dna_variant_tool_spec
    from .variant_prioritization_registry import tool_specs as downstream_variant_specs
    from .tf_target_registry import tool_spec as tf_target_tool_spec
    specs = (
        tf_target_tool_spec(),
        *downstream_variant_specs(),
        go_enrichment_tool_spec(),
        motif_enrichment_tool_spec(),
        gwas_enrichment_tool_spec(),
        dna_variant_tool_spec(),
        *representation_tool_specs(),
        *ccre_evolution_tool_specs(),
        native_callable_tool_spec(),
        inspect_spec,
        chromvar_tool_spec(),
        motifmatchr_tool_spec(),
        chromvar_native_tool_spec(),
        *native_matrix_tool_specs(),
        concat_tool_spec(),
        subset_tool_spec(),
        partition_tool_spec(),
        observation_statistics_spec(),
        chromap_native_tool_spec(),
        *native_table_tool_specs(),
        cicero_cds_tool_spec(),
        monalisa_tool_spec(),
        archr_tool_spec(),
        macs3_tool_spec(),
        evaluation_spec,
        label_transfer_spec,
        feature_space_spec,
        pseudobulk_spec,
        differential_accessibility_spec,
        fragment_inspection_tool_spec(),
        matrix_adoption_tool_spec(),
        annotation_tool_spec(),
        neutral_adoption_tool_spec(),
        *sequence_tool_specs(),
    )
    for spec in specs:
        _assert_signature_matches(spec)
    return ToolRegistry(specs)


__all__ = [
    "ArgumentSpec",
    "ErrorClassification",
    "ResultContract",
    "ScientificAuthorityHooks",
    "SemanticConsumerPortSpec",
    "SemanticLineage",
    "SemanticPortMember",
    "SemanticProducerPortSpec",
    "SemanticRequestMember",
    "SemanticRequestSourceSpec",
    "SemanticToolSpec",
    "ToolArgumentError",
    "ToolRegistry",
    "ToolResultContractError",
    "ToolSpec",
    "UnknownToolError",
    "build_default_tool_registry",
]


def scientific_products(tool, arguments=None):
    """Project scientific ports and other deliveries, narrowing conditional outputs at preparation."""
    if arguments is not None and tool.native_functions and tool.native_functions.output_available:
        ports = {p.name for p in tool.available_ports(arguments)}
        conditional = {p.name for p in tool.semantic_planning.producer_ports}
        return {name: key for name, key in tool.products.items()
                if (name in ports if name in conditional else tool.publishes(arguments, (key,)))}
    return dict(tool.products)
