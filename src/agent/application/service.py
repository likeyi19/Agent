"""Thin end-to-end composition of runtime and verified reporting APIs."""

from __future__ import annotations

import hashlib
import json
from functools import cached_property
from pathlib import Path

from agent.orchestration import (
    DEFAULT_PLANNING_WIRE_MODE,
    AgentRuntime,
    FileRunStore,
    LLMPlanner,
    PlanExecutor,
    Planner,
    PlannerError,
    PlanningModelError,
    PlanningModelProfile,
    PlanningRecoveryPolicy,
    PlanningWireMode,
    ToolRegistry,
)
from agent.orchestration.verification_authority import accepted_authorities
from agent.providers import (
    PlanningModelFactoryError,
    PlanningModelFactoryRegistry,
    build_default_planning_model_factory_registry,
)
from agent.report import (
    ANALYSIS_EVIDENCE_ARTIFACT_TYPE,
    ANALYSIS_EVIDENCE_FILENAME,
    ANALYSIS_REPORT_ARTIFACT_TYPE,
    ANALYSIS_REPORT_BUNDLE_DIRNAME,
    ANALYSIS_REPORT_FILENAME,
    ANALYSIS_REPORT_MANIFEST_FILENAME,
    ANALYSIS_VISUALIZATION_ARTIFACT_TYPE,
    ANALYSIS_VISUALIZATION_BUNDLE_DIRNAME,
    ANALYSIS_VISUALIZATION_MANIFEST_FILENAME,
)
from agent.report.evidence import _publish_evidence, _read_evidence, _source_files
from agent.report.visualization import _with_plot_inputs, _publish_visualizations, _validate_visualizations
from agent.report.analysis_report import _publish_report, _validate_report, _visualization_snapshot
from agent.tools._file_identity import snapshots, unchanged
from agent.schemas import (
    AgentPlan,
    AgentRequest,
    AgentRunResult,
    CancellationReceipt,
    ErrorCategory,
    RunStatus,
)

from .schemas import (
    ApplicationError,
    ApplicationResult,
    ApplicationStage,
    ApplicationStatus,
    ArtifactReference,
)
from .workspace import ApplicationWorkspaceError, ManagedWorkspace, RunWorkspace


RESERVED_APPLICATION_INPUTS = frozenset(
    {
        "output_dir",
        "workspace_root",
        "run_store_root",
        "run_state_dir",
        "scientific_output_dir",
        "evidence_output_dir",
        "visualization_output_dir",
        "report_output_dir",
        "composition_lock",
    }
)


_APPLICATION_MESSAGES = {
    "APP_REQUEST_INVALID": "Application request configuration is invalid.",
    "APP_WORKSPACE_INVALID": "Application workspace is invalid or unavailable.",
    "APP_OUTPUT_CONFLICT": "Application output conflicts with existing managed data.",
    "APP_COMPOSITION_ACTIVE": "Post-run composition is already active for this run.",
    "APP_EVIDENCE_FAILED": "Verified analysis evidence could not be completed.",
    "APP_VISUALIZATION_FAILED": "Verified analysis visualization could not be completed.",
    "APP_REPORT_FAILED": "Verified analysis report could not be completed.",
    "APP_PLANNING_CONFIGURATION_CONFLICT": (
        "Explicit Planner injection cannot be combined with application-owned "
        "planning-model configuration."
    ),
    "PLANNING_MODEL_PROFILE_REQUIRED": (
        "A primary planning-model profile is required for an LLM-planned new run."
    ),
    "PLANNING_MODEL_PROVIDER_UNKNOWN": (
        "The selected planning-model provider is not registered."
    ),
    "PLANNING_MODEL_PROFILE_DISABLED": (
        "The selected planning-model profile is disabled."
    ),
    "PLANNING_MODEL_CAPABILITY_UNSUPPORTED": (
        "The selected planning model lacks required structured output."
    ),
    "PLANNING_PROVIDER_DEPENDENCY_MISSING": (
        "A required planning-provider dependency is unavailable."
    ),
    "PLANNING_PROVIDER_CONFIGURATION_FAILED": (
        "The planning provider could not be initialized from its configuration."
    ),
}

_STABLE_PLANNING_CONFIGURATION_CODES = frozenset(
    {
        "PLANNING_MODEL_PROVIDER_UNKNOWN",
        "PLANNING_MODEL_PROFILE_DISABLED",
        "PLANNING_MODEL_CAPABILITY_UNSUPPORTED",
        "PLANNING_PROVIDER_DEPENDENCY_MISSING",
        "PLANNING_PROVIDER_CONFIGURATION_FAILED",
    }
)


class ApplicationServiceError(ValueError):
    """Pre-runtime application validation failure with sanitized details."""

    def __init__(self, error: ApplicationError) -> None:
        self.error = error
        super().__init__(error.message)


class _PlanningProfileRequiredPlanner:
    """Fail closed if callers bypass the application new-run configuration gate."""

    def plan(self, request: AgentRequest, registry: ToolRegistry) -> AgentPlan:
        del request, registry
        raise PlannerError(
            "PLANNING_MODEL_PROFILE_REQUIRED",
            _APPLICATION_MESSAGES["PLANNING_MODEL_PROFILE_REQUIRED"],
            category=ErrorCategory.ENVIRONMENT_ERROR,
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _app_error(code: str, stage: ApplicationStage) -> ApplicationError:
    message = _APPLICATION_MESSAGES.get(code, "Application processing failed safely.")
    return ApplicationError(code, message, stage)


def _planning_configuration_error(code: str) -> ApplicationServiceError:
    stable_code = (
        code
        if code in _STABLE_PLANNING_CONFIGURATION_CODES
        else "PLANNING_PROVIDER_CONFIGURATION_FAILED"
    )
    return ApplicationServiceError(_app_error(stable_code, ApplicationStage.RUNTIME))


def _validate_recovery_profile(
    profile: PlanningModelProfile,
    registry: PlanningModelFactoryRegistry,
) -> None:
    if not profile.enabled:
        raise _planning_configuration_error("PLANNING_MODEL_PROFILE_DISABLED")
    if not profile.supports_structured_output:
        raise _planning_configuration_error(
            "PLANNING_MODEL_CAPABILITY_UNSUPPORTED"
        )
    if profile.provider_id not in registry.provider_ids:
        raise _planning_configuration_error("PLANNING_MODEL_PROVIDER_UNKNOWN")


def _application_llm_planner(
    primary_profile: PlanningModelProfile,
    *,
    wire_mode: PlanningWireMode,
    recovery_profile: PlanningModelProfile | None,
    model_factory_registry: PlanningModelFactoryRegistry | None,
    recovery_policy: PlanningRecoveryPolicy | None,
) -> LLMPlanner:
    if not isinstance(primary_profile, PlanningModelProfile):
        raise _planning_configuration_error(
            "PLANNING_PROVIDER_CONFIGURATION_FAILED"
        )
    if recovery_profile is not None and not isinstance(
        recovery_profile, PlanningModelProfile
    ):
        raise _planning_configuration_error(
            "PLANNING_PROVIDER_CONFIGURATION_FAILED"
        )
    if model_factory_registry is not None and not isinstance(
        model_factory_registry, PlanningModelFactoryRegistry
    ):
        raise _planning_configuration_error(
            "PLANNING_PROVIDER_CONFIGURATION_FAILED"
        )
    if recovery_policy is not None and not isinstance(
        recovery_policy, PlanningRecoveryPolicy
    ):
        raise _planning_configuration_error(
            "PLANNING_PROVIDER_CONFIGURATION_FAILED"
        )
    if not isinstance(wire_mode, PlanningWireMode):
        raise _planning_configuration_error(
            "PLANNING_PROVIDER_CONFIGURATION_FAILED"
        )

    registry = (
        build_default_planning_model_factory_registry()
        if model_factory_registry is None
        else model_factory_registry
    )
    if recovery_profile is not None:
        _validate_recovery_profile(recovery_profile, registry)
    try:
        model = registry.create(primary_profile)
        return LLMPlanner(
            model,
            wire_mode=wire_mode,
            profile=primary_profile,
            recovery_policy=recovery_policy,
            recovery_profiles=(
                () if recovery_profile is None else (recovery_profile,)
            ),
            model_factory_registry=(
                None if recovery_profile is None else registry
            ),
        )
    except ApplicationServiceError:
        raise
    except (PlanningModelFactoryError, PlanningModelError) as exc:
        raise _planning_configuration_error(exc.code) from exc
    except Exception as exc:
        raise _planning_configuration_error(
            "PLANNING_PROVIDER_CONFIGURATION_FAILED"
        ) from exc


class ResearchAgentApplication:
    """Own one durable runtime and compose its verified post-run products."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        planner: Planner | None = None,
        primary_planning_profile: PlanningModelProfile | None = None,
        recovery_planning_profile: PlanningModelProfile | None = None,
        planning_model_factory_registry: PlanningModelFactoryRegistry | None = None,
        planning_recovery_policy: PlanningRecoveryPolicy | None = None,
        planning_wire_mode: PlanningWireMode | None = None,
        registry: ToolRegistry | None = None,
        executor: PlanExecutor | None = None,
        automatic_coordinates: bool = True,
    ) -> None:
        try:
            workspace = ManagedWorkspace(workspace_root)
        except ApplicationWorkspaceError as exc:
            raise ApplicationServiceError(
                _app_error(exc.code, ApplicationStage.RUNTIME)
            ) from exc
        application_planning_configured = any(
            value is not None
            for value in (
                primary_planning_profile,
                recovery_planning_profile,
                planning_model_factory_registry,
                planning_recovery_policy,
                planning_wire_mode,
            )
        )
        if planner is not None and application_planning_configured:
            raise ApplicationServiceError(
                _app_error(
                    "APP_PLANNING_CONFIGURATION_CONFLICT",
                    ApplicationStage.RUNTIME,
                )
            )
        missing_primary_profile = planner is None and primary_planning_profile is None
        if planner is None and primary_planning_profile is not None:
            planner = _application_llm_planner(
                primary_planning_profile,
                wire_mode=(
                    DEFAULT_PLANNING_WIRE_MODE
                    if planning_wire_mode is None
                    else planning_wire_mode
                ),
                recovery_profile=recovery_planning_profile,
                model_factory_registry=planning_model_factory_registry,
                recovery_policy=planning_recovery_policy,
            )
        elif missing_primary_profile:
            planner = _PlanningProfileRequiredPlanner()
        store = FileRunStore(workspace.run_state)
        runtime = AgentRuntime(
            planner=planner,
            registry=registry,
            executor=executor,
            run_store=store,
        )
        self._workspace = workspace
        self._automatic_coordinates = automatic_coordinates
        self._run_store = store
        self._runtime = runtime
        self._missing_primary_profile = missing_primary_profile

    @property
    def workspace_root(self) -> Path:
        return self._workspace.root

    @property
    def runtime(self) -> AgentRuntime:
        return self._runtime

    @property
    def registry(self) -> ToolRegistry:
        return self._runtime.registry

    @property
    def run_store(self) -> FileRunStore:
        return self._run_store

    @cached_property
    def sessions(self):
        """Explicit durable navigation API; one-shot calls create no session state."""
        from .sessions import AnalysisSessions
        root = self._workspace._ensure_directory(self.workspace_root / "sessions")
        return AnalysisSessions(self, root)

    def run(self, request: AgentRequest) -> ApplicationResult:
        """Plan, execute, and compose verified reporting for one request."""

        if self._missing_primary_profile:
            raise ApplicationServiceError(
                _app_error(
                    "PLANNING_MODEL_PROFILE_REQUIRED",
                    ApplicationStage.RUNTIME,
                )
            )
        effective, run = self._prepare_request(request)
        return self._execute(run, self._runtime.run, effective)

    def run_prepared(self, request, plan):
        """Structured invocation uses the same runtime with no model configuration."""
        effective, run = self._prepare_request(request)
        return self._execute(run, self._runtime.run_prepared, effective, plan)

    def continue_annotation(self, request, plan, *, previous):
        """Complete an explicitly selected exact continuation with shared delivery."""
        effective, run = self._prepare_request(request)
        return self._execute(run, self._runtime.continue_annotation, effective, plan, previous=previous)

    def _execute(self, run, execute, *args, automatic_coordinates=None, **kwargs):
        from agent.tools.data.authority_context import VerificationContext, authority_operation, current
        context = VerificationContext()
        if current() is not None:
            context._hashes = current()._hashes
            context._manifests = current()._manifests
        context.completed_steps = {}
        with authority_operation(context):
            result = execute(*args, **kwargs)
            return self._complete(result, run, completed=context.completed_steps, automatic_coordinates=automatic_coordinates)

    def resume(self, run_id: str) -> ApplicationResult:
        """Resume durable execution without planning, then compose reporting."""

        try:
            run = self._workspace.run_paths(run_id)
        except ApplicationWorkspaceError as exc:
            raise ApplicationServiceError(
                _app_error(exc.code, ApplicationStage.RUNTIME)
            ) from exc
        result = self._runtime.resume(run_id)
        return self._complete(result, run)

    def cancel(self, run_id: str) -> CancellationReceipt:
        """Delegate cooperative runtime cancellation without another state system."""

        return self._runtime.cancel(run_id)

    def _prepare_request(self, request: AgentRequest) -> tuple[AgentRequest, RunWorkspace]:
        if not isinstance(request, AgentRequest):
            raise ApplicationServiceError(
                _app_error("APP_REQUEST_INVALID", ApplicationStage.RUNTIME)
            )
        conflicting = RESERVED_APPLICATION_INPUTS.intersection(request.inputs)
        if conflicting or request.inputs.get("overwrite") is True:
            raise ApplicationServiceError(
                _app_error("APP_REQUEST_INVALID", ApplicationStage.RUNTIME)
            )
        run_id = f"{request.request_id}:run"
        try:
            run = self._workspace.run_paths(run_id)
        except ApplicationWorkspaceError as exc:
            raise ApplicationServiceError(
                _app_error(exc.code, ApplicationStage.RUNTIME)
            ) from exc
        inputs = dict(request.inputs)
        inputs["output_dir"] = str(run.scientific)
        return (
            AgentRequest(request.request_id, request.prompt, inputs, request.mode),
            run,
        )

    def _complete(
        self, run_result: AgentRunResult, run: RunWorkspace, *,
        automatic_coordinates: bool | None = None, completed=None
    ) -> ApplicationResult:
        if automatic_coordinates is None:
            automatic_coordinates = self._automatic_coordinates
        if run_result.status is RunStatus.PLANNED:
            return self._base_result(
                run_result, run, status=ApplicationStatus.PLANNED
            )
        if run_result.status is RunStatus.CANCELLED:
            return self._base_result(
                run_result, run, status=ApplicationStatus.CANCELLED
            )
        if run_result.status is not RunStatus.SUCCEEDED:
            return self._base_result(run_result, run, status=ApplicationStatus.FAILED)

        state = self.run_store.load(run_result.run_id)
        if state.request.prompt is None:
            # Native outputs already carry their accepted publication and preview.
            # No conversational report or model-generated completion is requested.
            from agent.tools.analysis.sequence_prediction import write
            from agent.schemas.orchestration import _serialize
            with self._workspace.composition_lease(run):
                path = run.evidence / 'native-preview.json'
                preview = _serialize(run_result.steps[0].result['preview'])
                if not path.exists():
                    write(path, preview)
                elif json.loads(path.read_text()) != preview:
                    raise ValueError('Saved native presentation differs from accepted output')
                evidence = ArtifactReference('native-preview.v1', str(path), _sha256_file(path))
            return self._base_result(run_result, run, status=ApplicationStatus.SUCCEEDED, evidence=evidence)

        evidence: ArtifactReference | None = None
        visualization: ArtifactReference | None = None
        report: ArtifactReference | None = None
        stage = ApplicationStage.EVIDENCE
        try:
            with self._workspace.composition_lease(run), accepted_authorities(self._run_store, run_result.run_id, registry=self.registry):
                if state.to_run_result() != run_result:
                    raise ValueError("Run differs from its durable completion.")
                path = run.evidence / ANALYSIS_EVIDENCE_FILENAME
                if self._existing(path, run.evidence):
                    snapshot = _read_evidence(run_result, path, self.registry)
                else:
                    from dataclasses import replace
                    sources = _source_files(run_result, completed)
                    _, snapshot = _publish_evidence(run_result, run.evidence, self.registry, completed=completed)
                    sources.update(snapshots([path]))
                    snapshot = replace(snapshot, sources=sources)
                evidence = ArtifactReference(ANALYSIS_EVIDENCE_ARTIFACT_TYPE, str(path), snapshot.sha256)

                stage = ApplicationStage.VISUALIZATION
                path = run.visualizations / ANALYSIS_VISUALIZATION_BUNDLE_DIRNAME / ANALYSIS_VISUALIZATION_MANIFEST_FILENAME
                plots = _with_plot_inputs(snapshot, run_result)
                figures = None
                if self._existing(path, run.visualizations):
                    figures = _visualization_snapshot(*_validate_visualizations(plots, path))
                elif built := _publish_visualizations(plots, run.visualizations, automatic_coordinates):
                    result, manifest = built
                    figures = _visualization_snapshot(path, result["manifest_sha256"], manifest)
                if figures:
                    visualization = ArtifactReference(ANALYSIS_VISUALIZATION_ARTIFACT_TYPE,
                                                      str(path), figures.manifest_sha256)

                stage = ApplicationStage.REPORT
                bundle = run.report / ANALYSIS_REPORT_BUNDLE_DIRNAME
                manifest = bundle / ANALYSIS_REPORT_MANIFEST_FILENAME
                if self._existing(manifest, run.report):
                    digest = _validate_report(snapshot, figures, manifest)
                else:
                    digest = _publish_report(snapshot, figures, run.report)["report_sha256"]
                document = bundle / ANALYSIS_REPORT_FILENAME
                self._workspace.require_regular_file(manifest)
                self._workspace.require_regular_file(document)
                stage = ApplicationStage.EVIDENCE
                unchanged(snapshot.sources)
            report = ArtifactReference(ANALYSIS_REPORT_ARTIFACT_TYPE, str(document), digest)
        except Exception as exc:
            code = exc.code if isinstance(exc, ApplicationWorkspaceError) else f"APP_{stage.name}_FAILED"
            return self._base_result(run_result, run, status=ApplicationStatus.FAILED,
                                     evidence=evidence, visualization=visualization, error=_app_error(code, stage))
        return self._base_result(
            run_result,
            run,
            status=ApplicationStatus.SUCCEEDED,
            evidence=evidence,
            visualization=visualization,
            report=report,
        )

    def _existing(self, path, directory):
        if path.exists() or path.is_symlink():
            self._workspace.require_regular_file(path)
            return True
        self._workspace.require_empty_directory(directory)
        return False

    @staticmethod
    def _base_result(
        run_result: AgentRunResult,
        run: RunWorkspace,
        *,
        status: ApplicationStatus,
        evidence: ArtifactReference | None = None,
        visualization: ArtifactReference | None = None,
        report: ArtifactReference | None = None,
        error: ApplicationError | None = None,
    ) -> ApplicationResult:
        return ApplicationResult(
            request_id=run_result.request_id,
            run_id=run_result.run_id,
            status=status,
            run_status=run_result.status,
            workspace_path=str(run.root),
            run_result=run_result,
            evidence=evidence,
            visualization=visualization,
            report=report,
            error=error,
        )


__all__ = [
    "ApplicationServiceError",
    "RESERVED_APPLICATION_INPUTS",
    "ResearchAgentApplication",
]
