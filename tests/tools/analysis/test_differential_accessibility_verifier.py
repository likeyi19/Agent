"""Independent Milestone 8.2-C verification and tamper regressions."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
from unittest.mock import Mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from agent.orchestration import differential_accessibility_verifier as verifier
from agent.application import ApplicationStatus, ResearchAgentApplication
from agent.orchestration import (
    AgentPlan,
    AgentRequest,
    AgentRuntime,
    LLMPlanner,
    PlanningWireMode,
    ErrorCategory,
    FileRunStore,
    PlanStep,
    RecoveryDisposition,
    RecoveryPolicyIncompatibleError,
    RunLifecycleStatus,
    RunMode,
    RunStatus,
    StepStatus,
    ToolRegistry,
    build_default_tool_registry,
    verify_step,
)
from agent.report import build_analysis_report, verify_analysis_evidence, verify_analysis_report
from agent.tools.analysis import differential_accessibility_backend as production
from agent.tools.analysis.replicate_pseudobulk import (
    build_replicate_pseudobulk,
    validate_scATAC_feature_space,
)


R_SCRIPT = Path("/home/likeyi/anaconda3/envs/agent-edger/bin/Rscript")
GROUP = "T"
NUMERATOR = "treated"
DENOMINATOR = "control"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _selected_counts(n_samples: int = 6) -> np.ndarray:
    counts = np.zeros((n_samples, 40), dtype=np.int64)
    for sample in range(n_samples):
        counts[sample, :5] = 1
        counts[sample, 5:15] = 45 + sample + np.arange(10) % 3
        if sample % 2:
            counts[sample, 15:25] = 120 + sample + np.arange(10) % 5
            counts[sample, 25:35] = 25 + sample + np.arange(10) % 4
        else:
            counts[sample, 15:25] = 30 + sample + np.arange(10) % 5
            counts[sample, 25:35] = 100 + sample + np.arange(10) % 4
        counts[sample, 35:40] = 40 + sample + np.arange(5)
    return counts


def _source_and_pseudobulk(
    root: Path, *, design_type: str = "independent", low_replication: bool = False
) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    n_selected = 4 if low_replication else 6
    selected = _selected_counts(n_selected)
    units: list[tuple[str, str, str, np.ndarray, int]] = [
        ("B", "excluded-group", DENOMINATOR, np.full(40, 20), 2),
    ]
    for index, values in enumerate(selected):
        condition = DENOMINATOR if index % 2 == 0 else NUMERATOR
        if design_type == "paired":
            replicate = f"pair-{index // 2 + 1}"
        else:
            replicate = f"{condition}-{index // 2 + 1}"
        cells = 1 if low_replication and index == 0 else 2
        units.append((GROUP, replicate, condition, values, cells))
    units.insert(
        2,
        (GROUP, "excluded-condition", "other", np.full(40, 30), 2),
    )
    rows: list[np.ndarray] = []
    observations: list[dict[str, str]] = []
    cell_ids: list[str] = []
    for unit_index, (group, replicate, condition, values, n_cells) in enumerate(units):
        pieces = [values] if n_cells == 1 else [values // 2, values - values // 2]
        for cell_index, row in enumerate(pieces):
            rows.append(np.asarray(row, dtype=np.int64))
            observations.append(
                {"group": group, "replicate": replicate, "condition": condition}
            )
            cell_ids.append(f"cell-{unit_index:02d}-{cell_index}")
    raw_path = root / "raw.h5ad"
    var = pd.DataFrame(
        {
            "chromosome": ["chr1"] * 20 + ["chr2"] * 20,
            "start": np.arange(40, dtype=np.int64) * 100,
            "end": np.arange(40, dtype=np.int64) * 100 + 50,
        },
        index=[f"peak-{index:03d}" for index in range(40)],
    )
    ad.AnnData(
        X=sparse.csr_matrix(np.asarray(rows, dtype=np.int64)),
        obs=pd.DataFrame(observations, index=cell_ids),
        var=var,
    ).write_h5ad(raw_path)
    feature = validate_scATAC_feature_space(
        raw_path,
        root / "feature",
        matrix_source="X",
        matrix_semantics="fragment_counts",
        species="human",
        genome_assembly="hg38",
        coordinate_source="var_columns",
        feature_chrom_key="chromosome",
        feature_start_key="start",
        feature_end_key="end",
        coordinate_system="zero_based_half_open",
    )
    pseudobulk = build_replicate_pseudobulk(
        feature["feature_space_path"],
        "replicate",
        "group",
        "condition",
        root / "pseudobulk",
        group_source="raw_obs",
    )
    return raw_path, Path(pseudobulk["pseudobulk_path"])


def _arguments(pseudobulk: Path, output: Path, design_type: str) -> dict[str, object]:
    return {
        "pseudobulk_path": str(pseudobulk),
        "group_value": GROUP,
        "condition_key": "condition",
        "numerator_condition": NUMERATOR,
        "denominator_condition": DENOMINATOR,
        "design_type": design_type,
        "output_dir": str(output),
    }


def _produce(
    root: Path, *, design_type: str = "independent", low_replication: bool = False
) -> tuple[Path, Path, dict[str, object], dict[str, object]]:
    raw, pseudobulk = _source_and_pseudobulk(
        root, design_type=design_type, low_replication=low_replication
    )
    arguments = _arguments(pseudobulk, root / "da", design_type)
    result = dict(production.run_replicate_differential_accessibility(**arguments))
    return raw, pseudobulk, arguments, result


@pytest.fixture(autouse=True)
def _pinned_r(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.environ.get("RUN_EDGER_INTEGRATION") != "1":
        pytest.skip("set RUN_EDGER_INTEGRATION=1 for M8.2-C verifier tests")
    if not R_SCRIPT.is_file():
        pytest.skip("the isolated agent-edger Rscript is unavailable")
    monkeypatch.setenv(production.EDGER_RSCRIPT_ENVIRONMENT_VARIABLE, str(R_SCRIPT))


@pytest.mark.parametrize("design_type", ["independent", "paired"])
def test_independent_verifier_reconstructs_and_recomputes_valid_artifact(
    tmp_path: Path, design_type: str
) -> None:
    _, pseudobulk, arguments, result = _produce(
        tmp_path, design_type=design_type
    )
    before = _sha(pseudobulk)

    metadata = verifier.verify_replicate_differential_accessibility(
        arguments, result
    )

    assert metadata.preparation_sha256 == result["preparation_sha256"]
    assert metadata.analysis_sha256 == result["analysis_sha256"]
    assert len(metadata.result_sha256) == 64
    assert metadata.verifier_r_script_sha256 == _sha(verifier.VERIFICATION_R_SCRIPT)
    assert metadata.verifier_r_script_sha256 != result["production_r_script_sha256"]
    assert _sha(pseudobulk) == before


def test_low_replication_and_one_cell_warnings_are_reconstructed(
    tmp_path: Path,
) -> None:
    _, _, arguments, result = _produce(tmp_path, low_replication=True)
    assert result["warning_codes"] == [
        "DA_LOW_REPLICATION",
        "DA_ONE_CELL_PSEUDOBULK",
    ]
    verifier.verify_replicate_differential_accessibility(arguments, result)


def _mutate_da(path: Path, mutation: str) -> None:
    artifact = ad.read_h5ad(path)
    provenance = artifact.uns[production.DA_PROVENANCE_KEY]
    if mutation == "coordinate":
        artifact.var.iloc[0, artifact.var.columns.get_loc("start")] += 1
    elif mutation == "inclusion":
        artifact.obs.iloc[0, artifact.obs.columns.get_loc("da_analysis_included")] = True
    elif mutation == "warning":
        provenance["comparison"]["warnings"] = []
    elif mutation == "design_digest":
        provenance["preparation"]["design_sha256"] = "0" * 64
    elif mutation == "contrast_digest":
        provenance["preparation"]["contrast_sha256"] = "0" * 64
    elif mutation == "filter_mask":
        artifact.var.iloc[0, artifact.var.columns.get_loc("da_status")] = "tested"
    elif mutation == "postfilter_library":
        artifact.obs.iloc[1, artifact.obs.columns.get_loc("da_postfilter_library_size")] += 1
    elif mutation == "tmm_factor":
        artifact.obs.iloc[1, artifact.obs.columns.get_loc("da_tmm_normalization_factor")] += 0.01
    elif mutation == "effective_library":
        artifact.obs.iloc[1, artifact.obs.columns.get_loc("da_effective_library_size")] += 1
    elif mutation in {"logFC", "logCPM", "F", "PValue", "FDR"}:
        tested = np.flatnonzero(artifact.var["da_status"].astype(str) == "tested")
        artifact.var.iloc[tested[0], artifact.var.columns.get_loc(mutation)] += 0.01
    elif mutation == "effect_direction":
        tested = np.flatnonzero(artifact.var["da_status"].astype(str) == "tested")
        artifact.var.iloc[
            tested[0], artifact.var.columns.get_loc("effect_direction")
        ] = "no_change"
    elif mutation == "production_script":
        provenance["backend"]["production_r_script_sha256"] = "0" * 64
    elif mutation == "backend_version":
        provenance["backend"]["versions"]["edger"] = "0.0.0"
    elif mutation == "unexpected_x":
        artifact.X = sparse.csr_matrix((artifact.n_obs, artifact.n_vars))
    elif mutation == "unexpected_layer":
        artifact.layers["counts"] = sparse.csr_matrix(
            (artifact.n_obs, artifact.n_vars)
        )
    elif mutation == "unexpected_slot":
        artifact.obsm["unexpected"] = np.zeros((artifact.n_obs, 1))
    else:  # pragma: no cover - parameter list is fixed
        raise AssertionError(mutation)
    artifact.uns[production.DA_PROVENANCE_KEY] = provenance
    artifact.write_h5ad(path)


@pytest.mark.parametrize(
    "mutation",
    [
        "coordinate",
        "inclusion",
        "warning",
        "design_digest",
        "contrast_digest",
        "filter_mask",
        "postfilter_library",
        "tmm_factor",
        "effective_library",
        "logFC",
        "logCPM",
        "F",
        "PValue",
        "FDR",
        "effect_direction",
        "production_script",
        "backend_version",
        "unexpected_x",
        "unexpected_layer",
        "unexpected_slot",
    ],
)
def test_da_semantic_and_statistical_tampering_fails_closed(
    tmp_path: Path, mutation: str
) -> None:
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    _, _, arguments, result = _produce(fixture)
    output = tmp_path / "tampered"
    output.mkdir()
    copied = output / Path(str(result["da_path"])).name
    shutil.copyfile(str(result["da_path"]), copied)
    _mutate_da(copied, mutation)
    changed_arguments = dict(arguments)
    changed_arguments["output_dir"] = str(output)
    changed_result = deepcopy(result)
    changed_result["da_path"] = str(copied)
    changed_result["da_sha256"] = _sha(copied)

    step = PlanStep("da", "run_replicate_differential_accessibility", changed_arguments)
    completion = verify_step(step, changed_arguments, changed_result, build_default_tool_registry())
    assert not completion.passed
    assert any(not check.passed and check.name == "differential_accessibility_native_completion"
               for check in completion.checks)
    with pytest.raises(verifier.DAVerificationError):
        verifier.verify_replicate_differential_accessibility(
            changed_arguments, changed_result
        )


def test_whole_file_tampering_fails_against_authoritative_result_digest(
    tmp_path: Path,
) -> None:
    _, _, arguments, result = _produce(tmp_path)
    Path(str(result["da_path"])).write_bytes(
        Path(str(result["da_path"])).read_bytes() + b"tamper"
    )
    with pytest.raises(verifier.DAVerificationError) as caught:
        verifier.verify_replicate_differential_accessibility(arguments, result)
    assert caught.value.code == "ARTIFACT_SHA256_MISMATCH"


@pytest.mark.parametrize("mutation", ["raw", "manifest", "row_order", "feature_order"])
def test_authoritative_m81_source_drift_fails_closed(
    tmp_path: Path, mutation: str
) -> None:
    raw, pseudobulk, arguments, result = _produce(tmp_path)
    if mutation == "raw":
        source = ad.read_h5ad(raw)
        source.uns["tampered"] = True
        source.write_h5ad(raw)
    elif mutation == "manifest":
        pseudobulk_artifact = ad.read_h5ad(pseudobulk)
        feature_path = Path(
            pseudobulk_artifact.uns["agent_milestone8_pseudobulk"][
                "source"
            ]["feature_space_path"]
        )
        feature_path.write_bytes(feature_path.read_bytes() + b" ")
    else:
        source = ad.read_h5ad(pseudobulk)
        if mutation == "row_order":
            source = source[list(reversed(range(source.n_obs))), :].copy()
        else:
            source = source[:, list(reversed(range(source.n_vars)))].copy()
        source.write_h5ad(pseudobulk)
    with pytest.raises(verifier.DAVerificationError):
        verifier.verify_replicate_differential_accessibility(arguments, result)


def test_source_mutation_during_verification_is_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, pseudobulk, arguments, result = _produce(tmp_path)
    original = verifier._invoke_verifier_r

    def mutate_after_r(directory, preparation):
        recomputed = original(directory, preparation)
        pseudobulk.write_bytes(pseudobulk.read_bytes() + b"concurrent-change")
        return recomputed

    monkeypatch.setattr(verifier, "_invoke_verifier_r", mutate_after_r)
    with pytest.raises(verifier.DAVerificationError) as caught:
        verifier.verify_replicate_differential_accessibility(arguments, result)
    assert caught.value.code == "SOURCE_CHANGED_DURING_READ"


def test_verifier_never_invokes_production_callable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, arguments, result = _produce(tmp_path)
    monkeypatch.setattr(
        production,
        "run_replicate_differential_accessibility",
        lambda **_: pytest.fail("independent verifier invoked production DA"),
    )
    verifier.verify_replicate_differential_accessibility(arguments, result)


def test_verifier_script_identity_mismatch_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, arguments, result = _produce(tmp_path)
    monkeypatch.setattr(
        verifier, "EXPECTED_VERIFICATION_R_SCRIPT_SHA256", "0" * 64
    )
    with pytest.raises(verifier.DAVerificationError) as caught:
        verifier.verify_replicate_differential_accessibility(arguments, result)
    assert caught.value.code == "R_PACKAGE_VERSION_INCOMPATIBLE"


class _FixedPlanner:
    def __init__(self, plan: AgentPlan) -> None:
        self.plan_value = plan
        self.calls = 0

    def plan(self, request, registry):
        self.calls += 1
        return self.plan_value


class _InterruptedAfterDASuccess(BaseException):
    pass


class _InterruptAfterDASuccessStore:
    def __init__(self, delegate: FileRunStore) -> None:
        self.delegate = delegate
        self.triggered = False

    def __getattr__(self, name: str):
        return getattr(self.delegate, name)

    def update(self, state, *, expected_revision):
        saved = self.delegate.update(state, expected_revision=expected_revision)
        if (
            not self.triggered
            and saved.lifecycle_status is RunLifecycleStatus.RUNNING
            and len(saved.steps) == 1
            and saved.steps[0].status is StepStatus.SUCCEEDED
        ):
            self.triggered = True
            raise _InterruptedAfterDASuccess()
        return saved


class _InterruptWhileDARunningStore:
    def __init__(self, delegate: FileRunStore) -> None:
        self.delegate = delegate
        self.triggered = False

    def __getattr__(self, name: str):
        return getattr(self.delegate, name)

    def update(self, state, *, expected_revision):
        saved = self.delegate.update(state, expected_revision=expected_revision)
        if (
            not self.triggered
            and saved.lifecycle_status is RunLifecycleStatus.RUNNING
            and len(saved.steps) == 1
            and saved.steps[0].status is StepStatus.RUNNING
        ):
            self.triggered = True
            raise _InterruptedAfterDASuccess()
        return saved


def _da_plan(request_id: str, arguments: dict[str, object]) -> AgentPlan:
    return AgentPlan(
        f"{request_id}:da-plan",
        request_id,
        "fixed-da",
        (
            PlanStep(
                "da",
                "run_replicate_differential_accessibility",
                arguments,
            ),
        ),
    )


def _counting_da_registry(call: Mock) -> ToolRegistry:
    default = build_default_tool_registry()
    return ToolRegistry(
        tuple(
            replace(default.get(name), function=call)
            if name == "run_replicate_differential_accessibility"
            else default.get(name)
            for name in default.names()
        )
    )


def test_verified_da_checkpoint_is_reused_on_nonterminal_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, pseudobulk = _source_and_pseudobulk(tmp_path / "fixture")
    arguments = _arguments(pseudobulk, tmp_path / "output", "independent")
    request_id = "m82-resume"
    plan = _da_plan(request_id, arguments)
    default = build_default_tool_registry()
    call = Mock(
        wraps=default.get("run_replicate_differential_accessibility").function
    )
    registry = _counting_da_registry(call)
    store = FileRunStore(tmp_path / "store")
    with pytest.raises(_InterruptedAfterDASuccess):
        AgentRuntime(
            planner=_FixedPlanner(plan),
            registry=registry,
            run_store=_InterruptAfterDASuccessStore(store),
        ).run(AgentRequest(request_id, "fixed", {}))

    # Accepted checkpoint validation needs no native backend installation.
    forbidden = Mock(side_effect=AssertionError("Native science replay during recovery"))
    monkeypatch.setattr(verifier, "_invoke_verifier_r", forbidden)
    monkeypatch.setattr(production, "_invoke_fixed_script", forbidden)
    planner = _FixedPlanner(plan)
    result = AgentRuntime(
        planner=planner, registry=registry, run_store=store
    ).resume(f"{request_id}:run")

    assert result.status is RunStatus.SUCCEEDED
    assert result.steps[0].attempt_count == 1
    assert planner.calls == 0
    call.assert_called_once()
    forbidden.assert_not_called()


@pytest.mark.parametrize("mutation", ["source", "artifact"])
def test_nonterminal_resume_blocks_drift_without_reinvoking_production(
    tmp_path: Path, mutation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, pseudobulk = _source_and_pseudobulk(tmp_path / "fixture")
    arguments = _arguments(pseudobulk, tmp_path / "output", "independent")
    request_id = f"m82-drift-{mutation}"
    plan = _da_plan(request_id, arguments)
    default = build_default_tool_registry()
    call = Mock(
        wraps=default.get("run_replicate_differential_accessibility").function
    )
    registry = _counting_da_registry(call)
    store = FileRunStore(tmp_path / "store")
    with pytest.raises(_InterruptedAfterDASuccess):
        AgentRuntime(
            planner=_FixedPlanner(plan),
            registry=registry,
            run_store=_InterruptAfterDASuccessStore(store),
        ).run(AgentRequest(request_id, "fixed", {}))
    state = store.load(f"{request_id}:run")
    if mutation == "source":
        pseudobulk.write_bytes(pseudobulk.read_bytes() + b"drift")
    elif mutation == "artifact":
        da_path = Path(state.steps[0].result["da_path"])
        da_path.write_bytes(da_path.read_bytes() + b"drift")

    result = AgentRuntime(
        planner=_FixedPlanner(plan), registry=registry, run_store=store
    ).resume(f"{request_id}:run")

    assert result.status is RunStatus.FAILED
    assert any(
        error.code == "PERSISTED_STEP_REVALIDATION_FAILED"
        for error in result.errors
    )
    call.assert_called_once()


def test_stale_running_da_requires_manual_reconciliation(
    tmp_path: Path,
) -> None:
    _, pseudobulk = _source_and_pseudobulk(tmp_path / "fixture")
    arguments = _arguments(pseudobulk, tmp_path / "output", "independent")
    request_id = "m82-stale-running"
    plan = _da_plan(request_id, arguments)
    call = Mock(side_effect=AssertionError("stale DA was reinvoked"))
    registry = _counting_da_registry(call)
    store = FileRunStore(tmp_path / "store")
    with pytest.raises(_InterruptedAfterDASuccess):
        AgentRuntime(
            planner=_FixedPlanner(plan),
            registry=registry,
            run_store=_InterruptWhileDARunningStore(store),
        ).run(AgentRequest(request_id, "fixed", {}))

    result = AgentRuntime(
        planner=_FixedPlanner(plan), registry=registry, run_store=store
    ).resume(f"{request_id}:run")

    assert result.status is RunStatus.FAILED
    assert result.steps[0].status is StepStatus.FAILED
    assert any(
        error.recovery_disposition is RecoveryDisposition.MANUAL_RECONCILIATION
        for error in result.errors
    )
    call.assert_not_called()


def test_recovery_identity_drift_blocks_resume_before_execution(
    tmp_path: Path,
) -> None:
    _, pseudobulk = _source_and_pseudobulk(tmp_path / "fixture")
    arguments = _arguments(pseudobulk, tmp_path / "output", "independent")
    request_id = "m82-policy-drift"
    plan = _da_plan(request_id, arguments)
    default = build_default_tool_registry()
    call = Mock(
        wraps=default.get("run_replicate_differential_accessibility").function
    )
    registry = _counting_da_registry(call)
    store = FileRunStore(tmp_path / "store")
    with pytest.raises(_InterruptedAfterDASuccess):
        AgentRuntime(
            planner=_FixedPlanner(plan),
            registry=registry,
            run_store=_InterruptAfterDASuccessStore(store),
        ).run(AgentRequest(request_id, "fixed", {}))
    drifted = ToolRegistry(
        tuple(
            replace(
                registry.get(name),
                recovery_policy_version="run-replicate-da-v2",
            )
            if name == "run_replicate_differential_accessibility"
            else registry.get(name)
            for name in registry.names()
        )
    )
    with pytest.raises(RecoveryPolicyIncompatibleError):
        AgentRuntime(
            planner=_FixedPlanner(plan), registry=drifted, run_store=store
        ).resume(f"{request_id}:run")
    call.assert_called_once()


def test_plan_only_executes_no_python_or_r_da(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, pseudobulk = _source_and_pseudobulk(tmp_path / "fixture")
    arguments = _arguments(pseudobulk, tmp_path / "output", "independent")
    request_id = "m82-plan-only"
    call = Mock(side_effect=AssertionError("PLAN_ONLY invoked Python DA"))
    registry = _counting_da_registry(call)
    r_call = Mock(side_effect=AssertionError("PLAN_ONLY invoked verifier R"))
    monkeypatch.setattr(verifier, "_invoke_verifier_r", r_call)

    result = AgentRuntime(
        planner=_FixedPlanner(_da_plan(request_id, arguments)), registry=registry
    ).run(AgentRequest(request_id, "fixed", {}, RunMode.PLAN_ONLY))

    assert result.status is RunStatus.PLANNED
    call.assert_not_called()
    r_call.assert_not_called()


def test_cancellation_during_da_checkpoints_success_then_wins(
    tmp_path: Path,
) -> None:
    _, pseudobulk = _source_and_pseudobulk(tmp_path / "fixture")
    arguments = _arguments(pseudobulk, tmp_path / "output", "independent")
    request_id = "m82-cancel-during"
    plan = _da_plan(request_id, arguments)
    store = FileRunStore(tmp_path / "store")
    default = build_default_tool_registry()
    production_call = Mock(
        wraps=default.get("run_replicate_differential_accessibility").function
    )

    def run_then_cancel(**kwargs):
        result = production_call(**kwargs)
        store.request_cancellation(f"{request_id}:run")
        return result

    registry = _counting_da_registry(run_then_cancel)
    result = AgentRuntime(
        planner=_FixedPlanner(plan), registry=registry, run_store=store
    ).run(AgentRequest(request_id, "fixed", {}))

    assert result.status is RunStatus.CANCELLED
    assert result.steps[0].status is StepStatus.SUCCEEDED
    production_call.assert_called_once()
    assert AgentRuntime(
        planner=_FixedPlanner(plan), registry=registry, run_store=store
    ).resume(f"{request_id}:run").status is RunStatus.CANCELLED


def test_cancellation_after_verified_predecessor_prevents_da_and_r(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, pseudobulk = _source_and_pseudobulk(tmp_path / "fixture")
    arguments = _arguments(pseudobulk, tmp_path / "output", "independent")
    request_id = "m82-cancel-before-da"
    store = FileRunStore(tmp_path / "store")
    default = build_default_tool_registry()

    def inspect_then_cancel(**kwargs):
        result = default.get("inspect_scATAC").function(**kwargs)
        store.request_cancellation(f"{request_id}:run")
        return result

    da_call = Mock(side_effect=AssertionError("cancelled run invoked Python DA"))
    r_call = Mock(side_effect=AssertionError("cancelled run invoked verifier R"))
    monkeypatch.setattr(verifier, "_invoke_verifier_r", r_call)
    registry = ToolRegistry(
        tuple(
            replace(default.get(name), function=inspect_then_cancel)
            if name == "inspect_scATAC"
            else replace(default.get(name), function=da_call)
            if name == "run_replicate_differential_accessibility"
            else default.get(name)
            for name in default.names()
        )
    )
    plan = AgentPlan(
        f"{request_id}:plan",
        request_id,
        "fixed",
        (
            PlanStep("inspect", "inspect_scATAC", {"path": str(pseudobulk)}),
            PlanStep(
                "da",
                "run_replicate_differential_accessibility",
                arguments,
                ("inspect",),
            ),
        ),
    )
    runtime = AgentRuntime(
        planner=_FixedPlanner(plan), registry=registry, run_store=store
    )
    result = runtime.run(AgentRequest(request_id, "fixed", {}))

    assert result.status is RunStatus.CANCELLED
    assert tuple(step.status for step in result.steps) == (
        StepStatus.SUCCEEDED,
        StepStatus.SKIPPED,
    )
    da_call.assert_not_called()
    r_call.assert_not_called()
    first = runtime.cancel(result.run_id)
    second = runtime.cancel(result.run_id)
    assert first.disposition == second.disposition


def test_figureless_evidence_report_and_application_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The qualification script need not be installed for production or reporting.
    monkeypatch.setattr(verifier, "VERIFICATION_R_SCRIPT", tmp_path / "absent.R")
    invoke = Mock(wraps=production._invoke_fixed_script)
    monkeypatch.setattr(production, "_invoke_fixed_script", invoke)
    _, pseudobulk = _source_and_pseudobulk(
        tmp_path / "fixture", low_replication=True
    )
    application = ResearchAgentApplication(
        tmp_path / "workspace", planner=_application_planner()
    )
    request = AgentRequest(
        "m82-application",
        "Run replicate-aware differential accessibility and produce a report.",
        {
            "pseudobulk_path": str(pseudobulk),
            "group_value": GROUP,
            "condition_key": "condition",
            "numerator_condition": NUMERATOR,
            "denominator_condition": DENOMINATOR,
            "design_type": "independent",
        },
    )

    result = application.run(request)

    assert result.status is ApplicationStatus.SUCCEEDED
    assert result.evidence is not None
    assert result.visualization is None
    assert result.report is not None
    evidence = json.loads(Path(result.evidence.path).read_text(encoding="utf-8"))
    da_step = next(
        step
        for step in evidence["steps"]
        if step["tool_name"] == "run_replicate_differential_accessibility"
    )
    facts = da_step["facts"]
    assert "differential_accessibility_native_completion" in da_step["verification"]["check_names"]
    assert "verifier_r_script_sha256" not in facts
    assert facts["production_r_script_sha256"] == result.run_result.steps[0].result["production_r_script_sha256"]
    integrity = evidence["artifacts"][0]["integrity"]
    assert integrity["authoritative_digest"]["value"] == facts["da_sha256"]
    basis = integrity["verification_basis"]
    assert "differential_accessibility_native_completion" in basis
    assert not any("independent" in check for check in basis)
    assert facts["positive_logfc_meaning"] == "higher_in_numerator"
    assert len(facts["result_sha256"]) == 64
    assert not {"logFC", "logCPM", "F", "PValue", "FDR"}.intersection(facts)
    report = Path(result.report.path).read_text(encoding="utf-8")
    assert "Verification did not rerun edgeR" in report
    assert "Independent verifier" not in report
    manifest = json.loads(Path(result.report.path).with_name("report_manifest.json").read_bytes())
    assert manifest["content"]["source_artifact_integrity"][0]["verification_basis"] == basis
    assert all(fact["field"] != "verifier_r_script_sha256" for fact in manifest["content"]["facts"])
    assert "## Replicate-aware Differential Accessibility" in report
    assert '"DA_LOW_REPLICATION"' in report
    assert '"DA_ONE_CELL_PSEUDOBULK"' in report
    assert "significant peaks" not in report.casefold()
    assert verify_analysis_report(
        result.run_result,
        result.evidence.path,
        Path(result.report.path).parent / "report_manifest.json",
        registry=application.registry,
    ).passed

    report_bytes = Path(result.report.path).read_bytes()
    resumed = application.resume(result.run_id)
    assert resumed.status is ApplicationStatus.SUCCEEDED
    assert resumed.visualization is None
    assert Path(resumed.report.path).read_bytes() == report_bytes
    assert [call.args[1] for call in invoke.call_args_list].count("run") == 1


def test_historical_da_evidence_is_exact_and_new_reports_use_current_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, bulk = _source_and_pseudobulk(tmp_path / "fixture")
    app = ResearchAgentApplication(tmp_path / "workspace", planner=_application_planner())
    args = _arguments(bulk, tmp_path / "da", "independent")
    args.pop("output_dir")
    result = app.run(AgentRequest("historical-da", "Run differential accessibility.", args))
    assert result.status is ApplicationStatus.SUCCEEDED
    run = result.run_result
    monkeypatch.setattr(verifier, "VERIFICATION_R_SCRIPT", tmp_path / "absent.R")
    historical = tmp_path / "legacy.json"
    evidence = json.loads(Path(result.evidence.path).read_bytes())
    facts = evidence["steps"][0]["facts"]
    facts["verifier_r_script_sha256"] = verifier.EXPECTED_VERIFICATION_R_SCRIPT_SHA256
    evidence["artifacts"][0]["integrity"]["verification_basis"] = [
        "authoritative_whole_file_sha256", "fresh_independent_python_reconstruction",
        "fresh_independent_edger_recomputation", "exact_result_and_provenance_digest_validation",
    ]
    original = json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()
    historical.write_bytes(original)
    verification = verify_analysis_evidence(run, historical, registry=app.registry)
    assert verification.passed
    assert any("Historical DA evidence" in check.message for check in verification.checks)
    report = build_analysis_report(run, historical, tmp_path / "new", registry=app.registry)
    assert verify_analysis_report(run, historical, report, registry=app.registry).passed
    manifest = Path(report["manifest_path"]).read_text()
    assert "fresh_independent" not in manifest and "verifier_r_script_sha256" not in manifest
    assert historical.read_bytes() == original

    historical.write_bytes(original.replace(b"fresh_independent_edger_recomputation", b"unrecorded_check"))
    assert not verify_analysis_evidence(run, historical, registry=app.registry).passed
    facts["verifier_r_script_sha256"] = "0" * 64
    historical.write_text(json.dumps(evidence, sort_keys=True, separators=(",", ":")))
    assert not verify_analysis_evidence(run, historical, registry=app.registry).passed


def _raw_inputs(raw):
    return {
        "input_path": str(raw),
        "matrix_source": "X",
        "matrix_semantics": "fragment_counts",
        "species": "human",
        "genome_assembly": "hg38",
        "coordinate_source": "var_columns",
        "feature_chrom_key": "chromosome",
        "feature_start_key": "start",
        "feature_end_key": "end",
        "coordinate_system": "zero_based_half_open",
        "replicate_key": "replicate",
        "group_key": "group",
        "condition_key": "condition",
        "group_source": "raw_obs",
        "group_value": GROUP,
        "numerator_condition": NUMERATOR,
        "denominator_condition": DENOMINATOR,
        "design_type": "independent",
    }


def test_failed_contrast_keeps_only_verified_consumed_pseudobulk(tmp_path):
    from agent.application import InteractiveAgentApplication
    from agent.application.session_state import OutputSelection
    from agent.orchestration.prior_outputs import validate_binding

    raw, _ = _source_and_pseudobulk(tmp_path / "fixture")
    app = ResearchAgentApplication(tmp_path / "work", planner=_application_planner(raw=True))
    app.sessions.create("science")
    request = AgentRequest("contrast", "Compare conditions", dict(_raw_inputs(raw), group_value="absent"))
    state = app.sessions.run("science", "first", request, [OutputSelection("da", "da", "da_path")],
                             expected_generation=0)
    turn = state.turn("first")
    assert turn.status == "failed" and state.results == (turn,)
    from agent.orchestration.prior_outputs import bindings_for_outputs
    binding, = {b for _, ports in bindings_for_outputs(turn.outputs, app.run_store, app.registry) for b in ports}
    step = validate_binding(binding, store=app.run_store, registry=app.registry)
    assert step.step_id == "bulk" and binding.verification_mode == "accepted-file.v1"
    reader = InteractiveAgentApplication(tmp_path / "work", model_profiles=(), default_profile_id=None)
    handle, = reader.scientific_artifacts_for_turn("science", "first")
    assert handle.source_step["step_id"] == "bulk"
    assert handle.source_step["run_status"] == "FAILED" and handle.source_step["step_status"] == "SUCCEEDED"
    with reader.prepare_turn_scientific_artifact("science", "first", handle.handle) as saved:
        target = tmp_path / "delivered.h5ad"
        target.write_bytes(b"".join(saved.iter_chunks()))
    assert handle.sha256 == step.result["pseudobulk_sha256"]
    # The download is a privacy-filtered export of the accepted H5AD.
    original, delivered = ad.read_h5ad(step.result["pseudobulk_path"]), ad.read_h5ad(target)
    assert delivered.obs_names.equals(original.obs_names)
    assert delivered.var_names.equals(original.var_names)
    assert (delivered.X != original.X).nnz == 0


def test_unavailable_da_does_not_hide_independent_bulk(tmp_path, monkeypatch):
    from agent.application import InteractiveAgentApplication, service
    from agent.application.session_state import OutputSelection
    from agent.application.interactive import InteractiveBoundaryError

    raw, _ = _source_and_pseudobulk(tmp_path / "fixture")
    app = ResearchAgentApplication(tmp_path / "work", planner=_application_planner(raw=True))
    app.sessions.create("science")
    monkeypatch.setattr(service, "_publish_report", Mock(side_effect=OSError("report failure")))
    state = app.sessions.run("science", "first", AgentRequest("contrast", "Compare", _raw_inputs(raw)),
        [OutputSelection("da", "da", "da_path"), OutputSelection("counts", "bulk", "pseudobulk_path")],
        expected_generation=0)
    turn = state.turn("first")
    assert turn.status == "run_succeeded" and not state.revisions
    reader = InteractiveAgentApplication(tmp_path / "work", model_profiles=(), default_profile_id=None)
    handles = {item.source_step["step_id"]: item for item in reader.scientific_artifacts_for_turn("science", "first")}
    assert set(handles) == {"bulk", "da"}
    _, bulk, da = app.run_store.load(turn.run_id).steps
    Path(da.result["da_path"]).unlink()
    assert reader.scientific_artifacts_for_turn("science", "first") == (handles["bulk"],)
    with pytest.raises(InteractiveBoundaryError):
        reader.prepare_turn_scientific_artifact("science", "first", handles["da"].handle)
    with reader.prepare_turn_scientific_artifact("science", "first", handles["bulk"].handle) as saved:
        target = tmp_path / "remaining.h5ad"
        target.write_bytes(b"".join(saved.iter_chunks()))
    assert ad.read_h5ad(target).shape == ad.read_h5ad(bulk.result["pseudobulk_path"]).shape


def test_complete_raw_to_da_application_chain_is_figureless(
    tmp_path: Path,
) -> None:
    raw, _ = _source_and_pseudobulk(tmp_path / "fixture")
    application = ResearchAgentApplication(
        tmp_path / "workspace", planner=_application_planner(raw=True)
    )
    result = application.run(AgentRequest("m82-chained-application",
        "Run differential accessibility from raw scATAC and report it.", _raw_inputs(raw)))

    assert result.status is ApplicationStatus.SUCCEEDED
    assert result.visualization is None
    assert tuple(
        step.tool_name for step in result.run_result.plan.steps
    ) == (
        "validate_scATAC_feature_space",
        "build_replicate_pseudobulk",
        "run_replicate_differential_accessibility",
    )


@pytest.mark.parametrize("mutation", ["source", "artifact"])
def test_terminal_application_composition_rejects_da_drift(
    tmp_path: Path, mutation: str
) -> None:
    _, pseudobulk = _source_and_pseudobulk(tmp_path / "fixture")
    application = ResearchAgentApplication(
        tmp_path / "workspace", planner=_application_planner()
    )
    result = application.run(
        AgentRequest(
            f"m82-composition-{mutation}",
            "Run differential accessibility and report it.",
            {
                "pseudobulk_path": str(pseudobulk),
                "group_value": GROUP,
                "condition_key": "condition",
                "numerator_condition": NUMERATOR,
                "denominator_condition": DENOMINATOR,
                "design_type": "independent",
            },
        )
    )
    assert result.status is ApplicationStatus.SUCCEEDED
    if mutation == "source":
        target = pseudobulk
    else:
        target = Path(result.run_result.steps[0].result["da_path"])
    target.write_bytes(target.read_bytes() + b"drift")

    resumed = application.resume(result.run_id)

    assert resumed.status is ApplicationStatus.FAILED
    assert resumed.error is not None
    assert resumed.error.code == "APP_EVIDENCE_FAILED"


def _application_planner(*, raw=False):
    # Fixed fixture responses exercise the real LLM compiler and lifecycle; no prompt rules.
    def inputs(*names):
        return {name: {'binding_type': 'input', 'input_name': name} for name in names}
    def ref(step, key):
        return {'binding_type': 'ref', 'ref_step_id': step, 'ref_output_key': key}
    steps = []
    if raw:
        steps = [dict(step_id='features', tool_name='validate_scATAC_feature_space',
            arguments=inputs('input_path', 'output_dir', 'matrix_source', 'matrix_semantics', 'species',
                'genome_assembly', 'coordinate_source', 'feature_chrom_key', 'feature_start_key', 'feature_end_key', 'coordinate_system'), depends_on=[], description=None),
            dict(step_id='bulk', tool_name='build_replicate_pseudobulk', arguments={
                **inputs('output_dir', 'replicate_key', 'group_key', 'condition_key', 'group_source'),
                'feature_space_path': ref('features', 'feature_space_path')}, depends_on=['features'], description=None)]
    steps.append(dict(step_id='da', tool_name='run_replicate_differential_accessibility', arguments={
        **inputs('output_dir', 'group_value', 'condition_key', 'numerator_condition', 'denominator_condition', 'design_type'),
        'pseudobulk_path': ref('bulk', 'pseudobulk_path') if raw else inputs('pseudobulk_path')['pseudobulk_path']},
        depends_on=['bulk'] if raw else [], description=None))
    for step in steps:
        spec = build_default_tool_registry().get(step['tool_name'])
        step['arguments'] = {**dict.fromkeys(spec.optional_arguments), **step['arguments']}
    class Model:
        model_id = 'scripted-da'
        def complete(self, **kwargs):
            return json.dumps(dict(schema_version=3, status='plan', steps=steps, reason=None))
    return LLMPlanner(Model(), wire_mode=PlanningWireMode.V3)
