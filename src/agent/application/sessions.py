"""Explicit session API above the unchanged one-request application API.

Recovery/navigation never invoke the runtime, scientific verification, or presentation.
Completing unfinished presentation is a separate explicit operation.
"""
from dataclasses import replace
import hashlib
from pathlib import Path
from types import MappingProxyType

from agent.orchestration.run_store import RunNotFoundError
from agent.schemas import AgentRequest, RunMode, StepStatus
from agent.schemas.run_state import RunLifecycleStatus
from .schemas import ApplicationStatus
from .session_state import (CompletionFile, OutputLocator,
                            OutputSelection, SessionConflictError, SessionError, SessionTurn,
                            digest, natural, text)
from .session_store import FileSessionStore


def _replace_turn(state, turn):
    return replace(state, turns=tuple(turn if t.turn_id == turn.turn_id else t for t in state.turns))


class AnalysisSessions:
    """Session request links, verified products and saved presentation."""

    def __init__(self, application, root):
        self._application = application
        self._store = FileSessionStore(root, legacy_results=self._legacy_results)

    def _legacy_results(self, state):
        # Old Sessions only linked products on report success. Read verified
        # products directly from terminal Run records for the remaining cases.
        for turn in state.turns:
            if not turn.run_id or turn.outputs or turn.status not in {'failed','cancelled','run_succeeded'}:
                continue
            try:
                run = self._run(turn)
            except RunNotFoundError:
                continue
            if turn.status == 'failed' and run.lifecycle_status is RunLifecycleStatus.SUCCEEDED:
                continue  # source integrity failure
            outputs = self._locators(turn, run)
            if outputs:
                state = _replace_turn(state, replace(turn, outputs=outputs,
                    revision_id=digest(dict(session_id=state.session_id, turn_id=turn.turn_id)),
                    run_result_sha256=digest(run.to_run_result().to_dict())))
        return state

    def create(self, session_id):
        return self._store.create(session_id)

    def load(self, session_id):
        return self._store.load(session_id)

    def processing_lease(self, session_id, turn_id):
        """Nonblocking per-turn presentation/submission coordination for clients."""
        return self._store.processing_lease(session_id, turn_id)

    def respond(self, session_id, turn_id, utterance, *, interpreter, expected_generation=None,
                answerer=None, predecessor_turn_id=None, execution_inputs=None, submission=None,
                input_sets=(), reference_resources=None, retry=None):
        """Interpret one bounded follow-up; existing one-shot/session APIs are unchanged."""
        from .turns import respond
        scoped = AnalysisSessions(self._application, self._store.root)
        scoped._store = self._store
        scoped._reference_resources = reference_resources
        outcome = respond(scoped, session_id, turn_id, utterance, interpreter=interpreter,
                       expected_generation=expected_generation, answerer=answerer,
                       predecessor_turn_id=predecessor_turn_id, execution_inputs=execution_inputs,
                       submission=submission, input_sets=input_sets, reference_resources=reference_resources, retry=retry)
        from .responses import summarize
        return summarize(scoped, session_id, turn_id, outcome, model=interpreter if answerer is None else answerer)

    def store_presentation(self, session_id, turn_id, presentation, *, recovery=False):
        """Store one displayed response exactly; prose grants no scientific authority."""
        text(turn_id)
        if presentation is None:
            raise SessionError('A displayed presentation is required.')
        if presentation.get('artifacts'):
            # Bytes precede the atomic Session publication below. An orphan
            # bundle alone never grants an ordinary read authority.
            self.presentation_figure_inventory(session_id, turn_id, artifacts=presentation['artifacts'])
        def change(state):
            interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
            if interaction is None:
                raise SessionError('Unknown interaction.')
            updated = replace(interaction, presentation=presentation)
            if recovery:
                updated = interaction.archive_failure(presentation=presentation)
            elif interaction.presentation is not None:
                if interaction.presentation != updated.presentation:
                    raise SessionConflictError('Displayed presentation already exists.')
                return state
            return replace(state, interactions=tuple(updated if i.turn_id == turn_id else i
                                                     for i in state.interactions))
        return self._store._update(session_id, change, recovery_turn_id=turn_id if recovery else None)

    @staticmethod
    def _presentation_artifact_id(session_id, turn_id, pin):
        return digest(dict(session_id=session_id, turn_id=turn_id,
            **{k: pin[k] for k in ('manifest_sha256', 'png_sha256', 'figure_id')}))

    def compose_visualization(self, session_id, interaction):
        """Render one exact request from accepted inputs, never scientific work.

        This is called only for a live interpreted response. Existing bundles
        without a committed response are conflicts, never recovery candidates.
        """
        from .result_reading import visualization_inputs, cell_overlay, qc_plot, marker_activity_overlay
        from agent.report.visualization import (build_cell_overlay_visualizations, _cell_plot,
            _qc_projection, _coordinate_plot_projections)
        from agent.report.annotation_visualization import marker_activity_projection
        current = next((i for i in self.load(session_id).interactions
                        if i.turn_id == interaction.turn_id), None)
        if (current is None or current.presentation is not None
                or replace(current, status=interaction.status) != interaction):
            raise SessionConflictError('Presentation is not a new captured interaction.')
        from .result_reading import coordinate_plot_request, coordinate_plot_inputs
        status = {}
        request = coordinate_plot_request(self, session_id, interaction)
        if request is not None:
            from .visualization_selection import plot_delivery
            coordinates, plots, outcomes = coordinate_plot_inputs(self, session_id, request)
            layout = request[3]['layout']
            status = plot_delivery(interaction, coordinates, outcomes, layout)
            if status.get('options'):
                return (), (), status
            if not plots or layout == 'panels' and len(plots) != len(outcomes):
                from .visualization_selection import match_published_plots
                return (), (), match_published_plots(status, ())
            before = {path: stamp for plot in plots for path, stamp in plot['before'].items()}
            projections = _coordinate_plot_projections(layout, plots)
        else:
            inputs = visualization_inputs(self, session_id, interaction)
            if inputs is None:
                return (), (), status
            if isinstance(inputs, dict):
                from .result_reading import evaluation_plots
                projections, before = evaluation_plots(self, **inputs)
            elif len(inputs) == 1:
                from agent.tools._file_identity import snapshots
                qc = qc_plot(self, *inputs)
                before = snapshots(s['artifact_path'] for s in qc['sources'])
                projections = _qc_projection(qc)
            elif len(inputs) == 2:
                markers = marker_activity_overlay(self, *inputs)
                before = markers['before']
                projections = marker_activity_projection(markers)
            else:
                overlay = cell_overlay(self, *inputs)
                before = overlay['before']
                projections = (_cell_plot(overlay),)

        root = self._application._workspace.interaction_presentation_root(
            session_id, interaction.turn_id, create=True)
        result = build_cell_overlay_visualizations(projections, root, before,
            publisher=dict(session_id=session_id, turn_id=interaction.turn_id))
        pins = []
        for figure in result['figures']:
            pin = dict(manifest_sha256=result['manifest_sha256'],
                png_sha256=figure['png_sha256'], figure_id=figure['figure_id'])
            pins.append(dict(artifact_id=self._presentation_artifact_id(
                session_id, interaction.turn_id, pin), **pin))
        pins = tuple(pins)
        figures = self.presentation_figure_inventory(session_id, interaction.turn_id, artifacts=pins)
        if status:
            from .visualization_selection import match_published_plots
            status = match_published_plots(status, figures)
        return pins, figures, status

    def presentation_figure_inventory(self, session_id, turn_id, *, artifacts=None):
        """Read only committed pins, or explicit pins during live publication.

        No directory discovery, source reconstruction or image regeneration occurs.
        The manifest separates the Interaction publisher from scientific sources.
        """
        import json
        from .interactive_schemas import PresentedResponse
        from .matrix_delivery import _open_matrix_source
        from .dialogue_evidence import figure_metadata
        from agent.report.visualization import (_reject_duplicate_keys, _reject_constant,
            ANALYSIS_VISUALIZATION_ARTIFACT_TYPE, ANALYSIS_VISUALIZATION_MANIFEST_FILENAME)
        state = self.load(session_id)
        interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
        if interaction is None:
            raise SessionError('Unknown interaction.')
        if artifacts is None:
            artifacts = () if interaction.presentation is None else interaction.presentation.get('artifacts', ())
        if not artifacts:
            return ()
        pins = PresentedResponse(kind='answer', status='answered', text='', version=3,
                                 artifacts=artifacts).artifacts
        workspace = self._application._workspace
        root = workspace.interaction_presentation_root(session_id, turn_id)
        bundle = root / 'analysis_visualizations'
        manifest_path = bundle / ANALYSIS_VISUALIZATION_MANIFEST_FILENAME
        with _open_matrix_source(manifest_path, root) as stream:
            raw = stream.read()
        manifest_sha256 = hashlib.sha256(raw).hexdigest()
        if any(p['manifest_sha256'] != manifest_sha256 for p in pins):
            raise SessionError('Changed presentation manifest.')
        manifest = json.loads(raw, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)
        publisher = dict(kind='interaction', session_id=session_id, turn_id=turn_id)
        if (type(manifest) is not dict or manifest.get('schema_version') != 2
                or manifest.get('artifact_type') != ANALYSIS_VISUALIZATION_ARTIFACT_TYPE
                or manifest.get('status') != 'success' or manifest.get('publisher') != publisher):
            raise SessionError('Changed presentation publisher.')
        records = manifest.get('figures', ())
        if (type(records) is not list or any(type(r) is not dict for r in records)
                or len(records) != len(pins) or len({r['figure_id'] for r in records}) != len(records)):
            raise SessionError('Changed presentation figure set.')
        inventory = []
        for pin in pins:
            if pin['artifact_id'] != self._presentation_artifact_id(session_id, turn_id, pin):
                raise SessionError('Changed presentation artifact identity.')
            matches = [r for r in records if r['figure_id'] == pin['figure_id']]
            if len(matches) != 1:
                raise SessionError('Missing presentation figure.')
            record = matches[0]
            relative = Path(record['relative_path'])
            if (relative.is_absolute() or len(relative.parts) != 2 or relative.parts[0] != 'figures'
                    or relative.suffix != '.png' or '..' in relative.parts
                    or record['png_sha256'] != pin['png_sha256']):
                raise SessionError('Invalid presentation figure location.')
            path = bundle / relative
            with _open_matrix_source(path, root) as stream:
                data = stream.read()
            if hashlib.sha256(data).hexdigest() != pin['png_sha256']:
                raise SessionError('Changed presentation figure bytes.')
            metadata = figure_metadata(record, manifest_sha256=manifest_sha256, publisher=publisher)
            inventory.append(dict(path=str(path), sha256=pin['png_sha256'], metadata=metadata,
                                  artifact_id=pin['artifact_id']))
        return tuple(inventory)

    def composed_export(self, session_id, interaction):
        """Resolve the immutable selected recipe without preparing file bytes.

        Accepted identities and the existing download owner qualify its inputs;
        this adds neither scientific state nor a persistent export record.
        """
        from .result_reading import export_inputs
        from .analysis_delivery import composed_analysis
        current = next((i for i in self.load(session_id).interactions
                        if i.turn_id == interaction.turn_id), None)
        if (current is None or current.admitted is None
                or current.admitted.get('export') != (interaction.admitted or {}).get('export')
                or any(getattr(current, key) != getattr(interaction, key) for key in (
                    'utterance', 'base_revision_id', 'base_generation', 'snapshot', 'submission'))):
            raise SessionConflictError('Export selection differs from its captured Interaction.')
        selection = export_inputs(self, session_id, current)
        if selection is None:
            return None
        return composed_analysis(self, session_id, selection, turn_id=current.turn_id)

    def evidence(self, session_id, revision_id, output_name, *, fields=None, detail=None):
        """Read bounded accepted evidence for an exact revision/output; no science."""
        from .dialogue_evidence import read_evidence
        return read_evidence(self, session_id, revision_id, output_name, fields=fields, detail=detail)

    def start_turn(self, session_id, turn_id, request, outputs, *, expected_generation):
        """Capture a base and explicit output selections before starting any work."""
        if not isinstance(request, AgentRequest):
            raise SessionError('Session turn requires an AgentRequest.')
        text(turn_id)
        natural(expected_generation)
        selections = tuple(outputs)
        if not selections or any(not isinstance(s, OutputSelection) for s in selections):
            raise SessionError('Explicit output selections are required.')
        # Apply precisely the existing managed request transformation. No planner runs.
        effective, _ = self._application._prepare_request(request)
        anchor = digest(effective.to_dict())
        def change(state):
            previous = next((t for t in state.turns if t.turn_id == turn_id), None)
            if previous is not None:
                if (previous.request_id != request.request_id or previous.request_sha256 != anchor
                        or previous.selections != selections or previous.base_generation != expected_generation):
                    raise SessionConflictError('Turn ID already belongs to a different request/base.')
                return state
            if state.generation != expected_generation:
                raise SessionConflictError('Session generation changed.')
            if any(t.request_id == request.request_id for t in state.turns):
                raise SessionConflictError('Request already belongs to another turn in this session.')
            turn = SessionTurn(turn_id, state.active_revision_id, state.generation,
                               request.request_id, anchor, None, 'started', selections)
            return replace(state, turns=state.turns + (turn,))
        return self._store._update(session_id, change)

    def link_run(self, session_id, turn_id):
        """Reserve the exact request-derived run ID, including before run creation."""
        def change(state):
            turn = state.turn(turn_id)
            if turn.status != 'started':
                return state
            return _replace_turn(state, replace(turn, run_id=turn.request_id + ':run', status='linked'))
        return self._store._update(session_id, change)

    def prepare_annotation_continuation(self, session_id, turn_id, previous_turn_id, *, expected_generation):
        """Reissue the saved one-step annotation plan without scientific replanning.

        Only request/plan identities and the managed output destination change.
        Runtime validates the exact captured arguments and terminal old anchor.
        Preparation grants no native execution and creates no SessionTurn.
        """
        from agent.orchestration.annotation_runs import continuation_anchor
        from .service import RESERVED_APPLICATION_INPUTS
        state = self.load(session_id)
        origin = state.turn(previous_turn_id)
        if (state.generation != expected_generation or state.active_revision_id != origin.base_revision_id
                or expected_generation != origin.base_generation):
            raise SessionConflictError('The interrupted annotation base changed.')
        old = self._run(origin)
        if old.plan is None or len(old.plan.steps) != 1 or old.request.prompt is None:
            raise SessionError('Exact annotation continuation requires one captured research operation.')
        step = old.plan.steps[0]
        if not self._application.registry.get(step.tool_name).annotation_children:
            raise SessionError('Selected operation has no annotation continuation contract.')
        previous = continuation_anchor(self._application.run_store, old.run_id, step.step_id)
        request_id = 'turn-' + digest(dict(session=session_id, turn=turn_id))
        request = replace(old.request, request_id=request_id,
            inputs={k:v for k,v in old.request.inputs.items() if k not in RESERVED_APPLICATION_INPUTS})
        _, destination = self._application._prepare_request(request)
        saved = next(s for s in old.steps if s.step_id == step.step_id)
        arguments = dict(saved.resolved_arguments or step.arguments)
        arguments['output_dir'] = str(destination.scientific)
        from .scientific_task import bound_operation
        op = bound_operation(step.step_id, step.tool_name, arguments, self._application.registry)
        return request, op, previous, origin.selections

    def continue_annotation(self, session_id, turn_id, previous_turn_id, *, expected_generation):
        """Explicit scientific continuation; ordinary recover remains storage-only."""
        request, operation, previous, outputs = self.prepare_annotation_continuation(
            session_id, turn_id, previous_turn_id, expected_generation=expected_generation)
        return self.run(session_id, turn_id, request, outputs, expected_generation=expected_generation,
            operations=[operation], annotation_continuation=previous)

    def run(self, session_id, turn_id, request, outputs, *, expected_generation,
            operations=None, annotation_continuation=None):
        """Explicit session-aware new run; duplicate calls never restart linked work.

        Returns session metadata. The ordinary run/result remains accessible through
        the associated run ID. For an interrupted linked run, use ordinary resume
        explicitly, then complete_presentation; recover itself never executes work.
        """
        plan = None
        if operations is not None:
            from agent.orchestration.semantic_compiler import ordered_operations, resolve_call, submission
            from .scientific_task import submit
            registry = self._application.registry
            task = dict(task_id=digest(dict(session=session_id, origin=turn_id)), version=1,
                        turn_id=turn_id, objective=request.prompt, operations=operations,
                        products=[dict(name=row.name, step_id=row.step_id, output_key=row.output_key) for row in outputs])
            calls, lineages = {}, {}
            for operation, parents in ordered_operations({op['step_id']:op for op in operations}):
                call, missing = resolve_call(request, operation, registry, calls, lineages, parents)
                if missing:
                    raise SessionError('Missing structured argument ' + missing[0].argument)
                calls[call.step_id] = call
            plan = submission(request, calls.values(), 'structured-native' if request.prompt is None else 'structured')
            if annotation_continuation is not None:
                from agent.orchestration.annotation_runs import checked_continuation
                checked_continuation(self._application.runtime, annotation_continuation, plan)
        self.start_turn(session_id, turn_id, request, outputs, expected_generation=expected_generation)
        # Claim submission under the metadata lock. A crash after this claim may
        # leave a linked but absent run; retry never silently issues another run.
        claimed = []
        def claim(state):
            turn = state.turn(turn_id)
            if turn.status != 'started':
                return state
            claimed.append(True)
            if operations is not None:
                state = submit(state, task, plan, turn.request_id + ':run')
            return _replace_turn(state, replace(turn, run_id=turn.request_id + ':run', status='linked'))
        state = self._store._update(session_id, claim)
        if not claimed:
            return self.recover(session_id, turn_id)
        turn = state.turn(turn_id)
        try:
            existing = self._application.run_store.load(turn.run_id)
        except RunNotFoundError:
            existing = None
        if existing is not None:
            self._check_request(turn, existing)
            return self.recover(session_id, turn_id)
        try:
            if annotation_continuation is not None:
                if plan is None:
                    raise SessionError('Annotation continuation requires its exact captured plan.')
                result = self._application.continue_annotation(request, plan, previous=annotation_continuation)
            else:
                if plan is not None:
                    from agent.orchestration.executor import retain_plan_outputs
                    plan = retain_plan_outputs(plan, turn.selections)
                result = (self._application.run(request) if plan is None else
                          self._application.run_prepared(request, plan))
        except Exception:
            # Configuration/submission can fail before a scientific run exists.
            # Preserve the outcome without claiming anything about a live run.
            def failed_submission(state):
                current = state.turn(turn_id)
                try:
                    self._run(current)
                except RunNotFoundError:
                    if current.status == 'linked':
                        return _replace_turn(state, replace(current, status='failed'))
                return state
            self._store._update(session_id, failed_submission)
            raise
        return self._record_result(session_id, turn_id, result)

    def _check_request(self, turn, run):
        if run.run_id != turn.run_id or digest(run.request.to_dict()) != turn.request_sha256:
            raise SessionConflictError('Associated scientific request changed.')

    def _run(self, turn):
        run = self._application.run_store.load(turn.run_id)
        self._check_request(turn, run)
        if turn.run_result_sha256 and digest(run.to_run_result().to_dict()) != turn.run_result_sha256:
            raise SessionError('Completed run anchor changed.')
        return run

    def _completion_files(self, result, *, native):
        """Pin only completed presentation bytes, never scientific artifacts."""
        run = self._application._workspace.run_paths(result.run_id)
        files = []
        for root in (run.evidence, run.visualizations, run.report):
            for path in sorted(root.rglob('*')):
                if path.is_symlink():
                    raise SessionError('Unsafe presentation path.')
                if path.is_dir():
                    continue
                self._application._workspace.require_regular_file(path)
                files.append(CompletionFile(str(path), hashlib.sha256(path.read_bytes()).hexdigest()))
        if not result.evidence or (not native and not result.report) or not files:
            raise SessionError('Missing completed application presentation.')
        for reference in (result.evidence, result.visualization, result.report):
            if reference is not None and CompletionFile(reference.path, reference.sha256) not in files:
                raise SessionError('Application artifact differs from completion result.')
        return tuple(files)

    def _record_result(self, session_id, turn_id, result, *, captured=None):
        captured = captured or self.load(session_id)
        turn = captured.turn(turn_id)
        run = self._run(turn)
        if run.to_run_result() != result.run_result:
            raise SessionError('Application result differs from persisted scientific run.')
        files = (self._completion_files(result, native=run.request.prompt is None)
                 if result.status is ApplicationStatus.SUCCEEDED else ())
        self._check_sources(captured, turn, run)
        return self._finish(session_id, turn, run, files)

    def _check_sources(self, captured, turn, run):
        session_id, turn_id = captured.session_id, turn.turn_id
        interaction = next((item for item in captured.interactions if item.turn_id == turn_id), None)
        from .dialogue_execution import execution_submission
        submission = None if interaction is None else execution_submission(interaction)
        if turn.run_result_sha256 or run.lifecycle_status not in {
                RunLifecycleStatus.SUCCEEDED, RunLifecycleStatus.FAILED, RunLifecycleStatus.CANCELLED,
                RunLifecycleStatus.INTERRUPTED}:
            return
        from .local_resources import ResourceAdmissionError
        from agent.tools._file_identity import checked_file
        rejected = set()
        inputs = (interaction.admitted or {}).get('file_inputs', {}) if interaction else {}
        try:
            if submission and 'registered_input' in submission and run.lifecycle_status is RunLifecycleStatus.SUCCEEDED:
                self._validate_registered_result(submission, run)
        except ResourceAdmissionError as exc:
            # Older submissions bound a whole request under a single proof.
            rejected.update(step.step_id for step in run.steps)
            refusal = exc
        else:
            # An inspection references the original bytes, even in a partially successful Run.
            for step in run.steps:
                if (step.tool_name != 'inspect_scATAC' or step.step_id not in inputs
                        or step.status is not StepStatus.SUCCEEDED):
                    continue
                pin, = inputs[step.step_id]['path']
                path, sha = pin['source_path'], pin['source_sha256']
                try:
                    if (step.resolved_arguments['path'] != path or step.result['input_path'] != path
                            or step.result['source_sha256'] != sha):
                        raise ValueError
                    checked_file(path, sha)
                except (OSError, ValueError):
                    rejected.add(step.step_id)
            if not rejected:
                return
            refusal = ResourceAdmissionError('LOCAL_RESOURCE_INTEGRITY_INVALID')
        from .interactive_schemas import PresentedResponse
        from .responses import conversation_language
        from .scientific_task import complete
        presentation = PresentedResponse.failure(refusal.error,
            conversation_language(captured.interactions, through_turn=turn_id)).to_dict()
        # Remove only the affected branch. Never publish results with rejected ancestry.
        if run.plan:
            from graphlib import TopologicalSorter
            graph = {s.step_id:s.depends_on for s in run.plan.steps}
            for step_id in TopologicalSorter(graph).static_order():
                if rejected.intersection(graph[step_id]):
                    rejected.add(step_id)
        outputs = self._locators(turn, run, excluded=rejected)

        def fail(state):
            current = state.turn(turn_id)
            if current.status not in {'linked', 'ready'}:
                return state
            failed = replace(current, status='failed', outputs=outputs,
                revision_id=digest(dict(session_id=session_id, turn_id=turn_id)) if outputs else None,
                run_result_sha256=digest(run.to_run_result().to_dict()) if outputs else None)
            state = complete(_replace_turn(state, failed), failed, run, rejection=(rejected, refusal.error.code))
            return replace(state, interactions=tuple(replace(item, status='failed',
                presentation=item.presentation if item.presentation is not None else presentation)
                if item.turn_id == turn_id else item for item in state.interactions))
        self._store._update(session_id, fail)
        raise refusal

    def _finish(self, session_id, turn, run, files=()):
        """Record the actual outcome once. Report availability never gates a product."""
        status = {RunLifecycleStatus.SUCCEEDED: 'run_succeeded',
                  RunLifecycleStatus.FAILED: 'failed', RunLifecycleStatus.INTERRUPTED: 'failed',
                  RunLifecycleStatus.CANCELLED: 'cancelled', RunLifecycleStatus.PLANNED: 'planned'}.get(run.lifecycle_status)
        if status is None:
            return self.load(session_id)
        outputs = turn.outputs or self._locators(turn, run)
        result_id = digest(dict(session_id=session_id, turn_id=turn.turn_id)) if outputs else None
        anchor = turn.run_result_sha256 or (digest(run.to_run_result().to_dict())
            if outputs or status == 'run_succeeded' else None)

        def change(state):
            current = state.turn(turn.turn_id)
            if current.status not in {'linked', 'ready', 'run_succeeded'}:
                return state
            # These two existing response codes distinguish a concurrent completion
            # from one which advances the conversation generation.
            outcome = status
            if files:
                outcome = 'activated' if state.generation == turn.base_generation else 'stale'
            updated = replace(current, status=outcome, run_result_sha256=anchor,
                              revision_id=result_id, outputs=outputs, completion_files=files)
            turns = tuple(updated if t == current else t for t in state.turns)
            state = replace(state, turns=turns, generation=state.generation + 1,
                            active_revision_id=result_id) if outcome == 'activated' else replace(state, turns=turns)
            from .scientific_task import complete
            return complete(state, updated, run)
        return self._store._update(session_id, change)

    def complete_presentation(self, session_id, turn_id):
        """Explicitly compose a terminal successful run's missing presentation.

        This is application presentation, NOT storage-only session recovery. Existing
        presentation APIs may independently verify science under their own contracts.
        No nonterminal runtime is resumed here and no production is rerun.
        """
        state = self.recover(session_id, turn_id)
        turn = state.turn(turn_id)
        if turn.status != 'run_succeeded':
            return state
        run = self._run(turn)
        from .dialogue_execution import automatic_coordinate_figures, delivery_source
        interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
        automatic = (None if interaction is None else
                     automatic_coordinate_figures(delivery_source(state, interaction)[1].admitted or {}))
        result = self._application._complete(run.to_run_result(),
            self._application._workspace.run_paths(turn.run_id), automatic_coordinates=automatic)
        self._record_result(session_id, turn_id, result)
        from .session_store import FINALIZATION_ERRORS, finalization_failed
        if (result.error and result.error.code in FINALIZATION_ERRORS and interaction
                and finalization_failed(interaction.presentation)):
            from .interactive_schemas import ClientError, PresentedResponse
            from agent.schemas.orchestration import _serialize
            previous = PresentedResponse.from_dict(_serialize(interaction.presentation))
            latest = replace(previous, text='', error=ClientError(result.error.code, result.error.message))
            self.store_presentation(session_id, turn_id, latest.to_dict(), recovery=True)
        return self.load(session_id)

    def _validate_registered_result(self, submission, run):
        from .local_resources import LocalResourceAdmission
        LocalResourceAdmission(self._application._workspace, registry=self._application.registry).validate_result(
            submission, run.steps, plan=run.plan)

    def _locators(self, turn, run, *, excluded=()):
        """Name actual products, including verified steps without a requested title."""
        from agent.orchestration.clustering_dependencies import deferred_source
        from agent.orchestration.prior_outputs import accepted_step_digest
        from agent.orchestration.verification_authority import _accepted_step
        if run.request.mode is not RunMode.EXECUTE or run.plan is None:
            return ()
        app = self._application
        complete = run.lifecycle_status is RunLifecycleStatus.SUCCEEDED
        steps = {s.step_id: s for s in run.steps if s.step_id not in excluded and s.status is StepStatus.SUCCEEDED
                 and s.verification and s.verification.passed and s.result and not s.result.get('execution_unit')}
        names = {s.name for s in turn.selections}
        requested = {}
        for selected in turn.selections:
            if selected.step_id in excluded:
                continue
            step = steps.get(selected.step_id)
            if step and deferred_source(step):
                continue
            if not step or selected.output_key not in step.result:
                if complete:
                    raise SessionError('Output selection does not locate a verified result.')
                continue
            requested.setdefault(step.step_id, []).append((selected.name, selected.output_key))
        outputs = []
        for step_id, step in steps.items():
            _accepted_step(app.run_store, run.run_id, step_id, state=run)
            spec = app.registry.get(step.tool_name)
            fields = requested.get(step_id, [])
            ports = spec.semantic_planning.producer_ports if spec.semantic_planning else ()
            members = tuple(spec.collection_members(step.result))
            extras = []
            for port in ports:
                if (fields and port.identity_from_port) or any(key == port.members[0].field_name for _, key in fields):
                    continue
                if any(step.result.get(m.field_name) is None for m in port.members):
                    continue
                extras.append((step_id + ' · ' + port.name, port.members[0].field_name))
            if not fields and not extras:
                extras.extend((step_id + ' · ' + name, field) for name, field in spec.products.items()
                              if step.result.get(field) is not None)
            extras.extend((label, p.members[0].field_name) for label, p in members)
            for name, field in extras:
                if any(existing == field for _, existing in fields):
                    continue
                while name in names:
                    name += ' · ' + step_id
                names.add(name)
                fields.append((name, field))
            anchor = accepted_step_digest(step)
            from uuid import uuid4
            identities = {}
            port_fields = {p.members[0].field_name: p.name for p in (*ports, *(p for _, p in members))}
            for name, field in fields:
                if step.result.get(field) is None:
                    continue
                if field not in identities:
                    identities[field] = 'g' + uuid4().hex
                outputs.append(OutputLocator(name, run.run_id, step_id, field, anchor,
                                             identities[field], port_fields.get(field)))
        order = {s.name: i for i, s in enumerate(turn.selections)}
        return tuple(sorted(outputs, key=lambda o: order.get(o.name, len(order))))

    def recover(self, session_id, turn_id):
        """Reconcile a crash between RunStore and Session writes without resubmission."""
        state = self.load(session_id)
        turn = state.turn(turn_id)
        if turn.status not in {'linked', 'ready'}:
            return state
        try:
            run = self._run(turn)
        except RunNotFoundError:
            return state
        self._check_sources(state, turn, run)
        return self._finish(session_id, turn, run, turn.completion_files)

    def switch(self, session_id, turn_id, revision_id, *, expected_generation):
        """Navigate existing history using metadata only; record previous-active state."""
        text(turn_id)
        text(revision_id)
        natural(expected_generation)
        def change(state):
            previous = next((t for t in state.turns if t.turn_id == turn_id), None)
            if previous is not None:
                if (previous.request_id is not None or previous.revision_id != revision_id
                        or previous.base_generation != expected_generation):
                    raise SessionConflictError('Navigation turn identity conflict.')
                return state
            if state.generation != expected_generation:
                raise SessionConflictError('Session generation changed.')
            revision = next((r for r in state.results if r.revision_id == revision_id), None)
            if revision is None:
                raise SessionError('Unknown revision.')
            turn = SessionTurn(turn_id, state.active_revision_id, state.generation,
                               None, None, None, 'activated', revision_id=revision_id)
            return replace(state, active_revision_id=revision_id, generation=state.generation + 1,
                           turns=state.turns + (turn,))
        return self._store._update(session_id, change)

    def _validate_revision(self, revision):
        run = self._application.run_store.load(revision.run_id)
        if digest(run.to_run_result().to_dict()) != revision.run_result_sha256:
            raise SessionError('Revision historical run anchor changed.')
        return self._validate_locators(revision.outputs, {revision.run_id: run})

    def _validate_locator(self, output):
        self._validate_locators((output,))

    def _validate_locators(self, outputs, runs=None):
        from agent.orchestration.prior_outputs import accepted_step_digest
        runs = {} if runs is None else runs
        producers = {}
        for output in outputs:
            key = output.run_id, output.step_id
            if key not in producers:
                if output.run_id not in runs:
                    runs[output.run_id] = self._application.run_store.load(output.run_id)
                run = runs[output.run_id]
                step = next((s for s in run.steps if s.step_id == output.step_id), None)
                if step is None or step.status is not StepStatus.SUCCEEDED or not step.verification or not step.verification.passed or step.result is None:
                    raise SessionError('Revision output anchor changed.')
                producers[key] = accepted_step_digest(step), step.result
            anchor, result = producers[key]
            if anchor != output.accepted_step_sha256 or output.output_key not in result:
                raise SessionError('Revision output anchor changed.')
        return runs

    def execution_context_for_interaction(self, session_id, turn_id, *, admitted=None, state=None, allow_unavailable=False):
        """One scientific input-selection policy for preparation and execution.

        Exact scientific operands override broad current-context visibility.
        Explanation/figure references never select inputs. The existing projector
        and PriorOutputBinding owner still authenticate every offered source.
        """
        from .dialogue_execution import planning_task
        from .turn_decisions import _validate_input_results
        state = state or self.load(session_id)
        interaction = self._captured_interaction(state, session_id, turn_id, admitted)
        value = interaction.admitted or {}
        task = planning_task(interaction, state, self._application.registry)
        selected = tuple(task.get('input_results', ()))
        _validate_input_results(selected)
        if selected:
            task = dict(task, input_results=list(selected))
        if value.get('tool'):
            task['tool'] = value['tool']
        references = list(task.get('references', ()))
        return self._planning_context(state, interaction, task, selected, references, allow_unavailable=allow_unavailable)

    @staticmethod
    def _captured_interaction(state, session_id, turn_id, admitted):
        matches = [item for item in state.interactions if item.turn_id == turn_id]
        if state.session_id != session_id or len(matches) != 1:
            raise SessionError('Unknown captured interaction for planning context.')
        item, = matches
        return item if admitted is None else replace(item, admitted=admitted)

    def _planning_context(self, state, interaction, task, selected, references, *, allow_unavailable=False):
        """Read only named objects. A citation alone grants no input authority."""
        from agent.orchestration.active_context import ActiveContextItem, ActivePlanningContext
        from agent.orchestration.prior_outputs import bindings_for_outputs
        from .turn_context import result_descriptions, offered_groups, result_steps
        from .turn_decisions import IntentError
        handles = dict.fromkeys((*selected, *references))
        items, locators, descriptions = {}, {}, []
        if handles:
            offered = {g['handle']: g for g in offered_groups(self, state, interaction)}
            if not handles.keys() <= offered.keys():
                raise IntentError('unavailable_context')
            groups = [offered[h] for h in handles]
            app = self._application
            try:
                steps = result_steps(self, [o for group in groups for o in group['outputs']])
                descriptions = result_descriptions(self, state, interaction.snapshot, groups=groups, accepted=steps,
                                                   offered=offered.values())
                bindings = list(bindings_for_outputs(
                    (o for g in groups if g['handle'] in selected for o in g['outputs']),
                    app.run_store, app.registry, accepted=steps))
            except (ValueError, RuntimeError, OSError, LookupError):
                if not allow_unavailable:
                    raise
                # Only a damaged publication needs isolation. Keep the shared read on the normal path.
                for handle in handles:
                    try:
                        partial, rows = self._planning_context(state, interaction, task,
                            (handle,) if handle in selected else (), (handle,))
                    except (ValueError, RuntimeError, OSError, LookupError):
                        descriptions.append(dict(handle=handle, reusable_inputs=[], outcome='unavailable'))
                    else:
                        items.update((item.binding, item) for item in partial.items)
                        locators.update(rows)
                        descriptions.extend(partial.results)
                return ActivePlanningContext(state.session_id, interaction.base_revision_id,
                    interaction.base_generation, tuple(items.values()), tuple(descriptions), task), MappingProxyType(locators)
            requested = [(group, row) for group, row in zip(groups, descriptions) if group['handle'] in selected]
            members = {}
            for group, row in requested:
                for output in group['outputs']:
                    members.setdefault(output, []).append(row.setdefault('reusable_inputs', []))
            producers = {o:g['handle'] for g, _ in requested for o in g['outputs']}
            for output, views in bindings:
                for view in views:
                    if view not in items:
                        handle = producers[output]
                        if not output.object_id and len(views) > 1:
                            handle += '.' + view.source_port
                        items[view] = ActiveContextItem(handle, view, output.name, True)
                    handle = items[view].handle
                    for reusable in members[output]:
                        if handle not in reusable:
                            reusable.append(handle)
                    locators.setdefault(handle, []).append(output)
        context = ActivePlanningContext(state.session_id, interaction.base_revision_id, interaction.base_generation,
                                        tuple(items.values()), tuple(descriptions), task)
        return context, MappingProxyType({h: tuple(rows) for h, rows in locators.items()})
