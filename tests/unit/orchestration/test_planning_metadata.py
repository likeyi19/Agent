"""Offline tests for composable, registry-owned planning semantics."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
import re

import pytest

from agent.orchestration import (
    AgentRequest,
    ArgumentPlanningSemantics,
    ArtifactSemanticKind,
    PlanningProvenanceRole,
    PlanningSourceEligibility,
    PlanningToolRole,
    ToolPlanningSemantics,
    ToolRegistry,
    build_default_tool_registry,
)
from agent.orchestration.llm_planner import _build_prompt


@pytest.fixture(scope="module")
def registry() -> ToolRegistry:
    return build_default_tool_registry()


def _catalog_by_tool(registry):
    from agent.schemas.orchestration import _serialize
    return _serialize(registry.execution_fields)


def _argument(tool, name):
    return tool['arguments'][name]


def _result(tool, name):
    return tool['results'][name]


def test_all_tools_have_complete_immutable_registry_owned_semantics(registry) -> None:
    assert registry.names()
    for tool_name in registry.names():
        spec = registry.get(tool_name)
        if tool_name in ("invoke_native_function", "integrate_reference_data"):
            assert spec.planning is None
            continue
        assert spec.planning is not None
        assert isinstance(spec.planning.role, PlanningToolRole)
        assert 0 < len(spec.planning.description) <= 512
        arguments = {
            **spec.required_arguments,
            **spec.optional_arguments,
        }
        assert arguments
        assert all(argument.planning is not None for argument in arguments.values())
        with pytest.raises(FrozenInstanceError):
            spec.planning.role = PlanningToolRole.OPERATION  # type: ignore[misc]


def test_planning_catalog_is_derived_from_registry_metadata(registry) -> None:
    replacement_description = "Registry-derived inspection semantics."
    specs = tuple(
        replace(
            registry.get(name),
            planning=ToolPlanningSemantics(
                PlanningToolRole.INSPECTION,
                replacement_description,
            ),
        )
        if name == "inspect_scATAC"
        else registry.get(name)
        for name in registry.names()
    )

    changed = _catalog_by_tool(ToolRegistry(specs))

    assert changed["inspect_scATAC"]["purpose"] == replacement_description
    assert registry.get("inspect_scATAC").planning.role is PlanningToolRole.INSPECTION


def test_planning_vocabularies_keep_complete_scientific_descriptions() -> None:
    slug = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
    assert all(slug.fullmatch(role.value) for role in PlanningToolRole)
    assert all(slug.fullmatch(source.value) for source in PlanningSourceEligibility)
    assert all(slug.fullmatch(kind.value) for kind in ArtifactSemanticKind)
    assert all(slug.fullmatch(role.value) for role in PlanningProvenanceRole)
    description = "Scientific condition. " * 50
    assert ToolPlanningSemantics(PlanningToolRole.OPERATION, description).description == description
    with pytest.raises(TypeError, match="source_eligibility"):
        ArgumentPlanningSemantics("description", "input")  # type: ignore[arg-type]


def test_producer_and_consumer_artifact_kinds_compose(registry) -> None:
    tools = _catalog_by_tool(registry)
    relationships = (
        ("inspect_scATAC", "input_path", "extract_cell_embeddings", "input_path"),
        ('extract_cell_embeddings', 'analysis_path', 'run_snapatac2', 'input_path'),
        ('run_snapatac2', 'matrix_path', 'run_snapatac2', 'input_path'),
        ('run_snapatac2', 'matrix_path', 'evaluate_cell_clustering', 'analysis_path'),
        (
            "transfer_cell_labels",
            "annotation_path",
            "build_replicate_pseudobulk",
            "group_annotation_path",
        ),
        (
            "validate_scATAC_feature_space",
            "feature_space_path",
            "build_replicate_pseudobulk",
            "feature_space_path",
        ),
        (
            "build_replicate_pseudobulk",
            "pseudobulk_path",
            "run_replicate_differential_accessibility",
            "pseudobulk_path",
        ),
    )
    for producer, result_name, consumer, argument_name in relationships:
        kind = _result(tools[producer], result_name)["type"]
        assert kind in _argument(tools[consumer], argument_name)[
            "accepts"
        ]


def test_bindable_artifacts_and_non_bindable_diagnostics_are_distinct(registry) -> None:
    tools = _catalog_by_tool(registry)
    outputs = tools['extract_cell_embeddings']['results']
    assert 'analysis_path' in outputs
    assert 'n_cells' not in tools['inspect_scATAC']['results']
    assert 'n_cells' in registry.get('inspect_scATAC').products


def test_source_guidance_distinguishes_request_and_composable_arguments(registry) -> None:
    tools = _catalog_by_tool(registry)
    assert _argument(tools['extract_cell_embeddings'], 'output_dir')['source'] == 'request_input_only'
    assert _argument(tools['run_snapatac2'], 'input_path')['source'] == 'request_input_or_upstream_result'
    assert PlanningSourceEligibility.UPSTREAM_RESULT_ONLY.value == (
        "upstream_result_only"
    )


def test_reference_query_provenance_is_explicit_without_branch_order(registry) -> None:
    transfer = _catalog_by_tool(registry)["transfer_cell_labels"]
    reference_names = (
        "reference_embedding_path",
        "reference_cell_ids_path",
        "reference_h5ad_path",
        "reference_species",
        "reference_checkpoint_path",
    )
    query_names = (
        "query_embedding_path",
        "query_cell_ids_path",
        "query_h5ad_path",
        "query_species",
        "query_checkpoint_path",
    )

    assert all(
        _argument(transfer, name)["role"] == "reference"
        for name in reference_names
    )
    assert all(
        _argument(transfer, name)["role"] == "query"
        for name in query_names
    )
    assert not any(
        key in transfer for key in ("workflow", "step_order", "required_predecessors")
    )


def test_scientific_parameters_and_registered_defaults_are_exposed_safely(
    registry,
) -> None:
    tools = _catalog_by_tool(registry)
    assert _argument(tools['run_snapatac2'], 'kwargs')['scientific_parameter'] is True
    method = _argument(tools["extract_cell_embeddings"], "method")
    assert method["scientific_parameter"] is True


def test_conditional_m8_semantics_are_declarative_notes(registry) -> None:
    tools = _catalog_by_tool(registry)
    layer = _argument(tools["validate_scATAC_feature_space"], "layer_key")
    annotation = _argument(
        tools["build_replicate_pseudobulk"], "group_annotation_path"
    )

    assert "matrix_source is layer" in layer["condition"]
    assert "group_source is verified_annotation" in annotation["condition"]
    assert tools["run_replicate_differential_accessibility"]["conditions"]


def test_planning_semantics_do_not_become_runtime_argument_rejections(registry) -> None:
    validated = registry.validate_arguments(
        "run_snapatac2",
        {
            "input_path": "/synthetic/existing-neighbors.h5ad",
            "function_name": "tl.leiden",
            "output_dir": "/synthetic/output",
        },
    )

    assert validated["input_path"] == "/synthetic/existing-neighbors.h5ad"


def test_generic_instructions_cover_composition_and_rejection_without_recipes(
    registry,
) -> None:
    private_path = "/private/do-not-disclose/input.h5ad"
    payload = json.loads(
        _build_prompt(
            AgentRequest(
                "metadata-prompt",
                "Analyze the supplied data.",
                {"input_path": private_path, "n_neighbors": 23},
            ),
            registry,
        )
    )
    instructions = " ".join(payload["instructions"]).casefold()
    catalog = json.dumps(payload["tools"], sort_keys=True)

    assert payload["planning_catalog_semantic_version"] == 1
    assert len(payload["tools"]) == sum(registry.get(n).planning is not None for n in registry.names())
    assert "preserve every supplied scientific parameter" in instructions
    assert "never match by json type alone" in instructions
    assert "never invent paths" in instructions
    assert "upstream references" in instructions and "dependencies" in instructions
    assert "artifact, data, or provenance flow" in instructions
    assert "reference, query, and ground-truth" in instructions
    assert "required information or capability is absent" in instructions
    assert "unsupported, ambiguous, conflicting" in instructions
    assert private_path not in catalog
    for forbidden in (
        "module",
        "exception_classifier",
        "retryable_error_codes",
    ):
        assert forbidden not in catalog


def test_v3_offers_exact_bindable_fields_and_applicable_arguments(registry):
    inputs = {"input_path": "/private/a.h5ad", "seed": 3}
    payload = json.loads(_build_prompt(AgentRequest("cli", "Inspect", inputs), registry))
    for name, item in payload["tools"].items():
        tool = registry.get(name)
        assert item["purpose"] == tool.planning.description
        assert item["conditions"] == list(tool.planning.conditional_notes)
        assert set(item["results"]) == {k for k, r in tool.result_contract.planning_fields.items()
                                       if r.downstream_bindable}
        for key, spec in (*tool.required_arguments.items(), *tool.optional_arguments.items()):
            if key in tool.required_arguments or key in inputs or spec.allow_step_output_ref and spec.planning.source_eligibility is not PlanningSourceEligibility.REQUEST_INPUT_ONLY:
                assert item["arguments"][key]["description"] == spec.planning.description
