"""Explicit session API above the unchanged one-request application API.

Recovery/navigation never invoke the runtime, scientific verification, or presentation.
Completing unfinished presentation is a separate explicit operation.
"""
from dataclasses import replace
import hashlib
from pathlib import Path
from types import MappingProxyType

from agent.orchestration.run_store import RunNotFoundError
from agent.schemas import AgentRequest, RunMode, RunStatus, StepStatus
from agent.schemas.run_state import RunLifecycleStatus
from .schemas import ApplicationStatus
from .session_state import (AnalysisRevision, CompletionFile, Navigation, OutputLocator,
                            OutputSelection, SessionConflictError, SessionError, SessionTurn,
                            digest, natural, text)
from .session_store import FileSessionStore


def _replace_turn(state, turn):
    return replace(state, turns=tuple(turn if t.turn_id == turn.turn_id else t for t in state.turns))


class AnalysisSessions:
    """Application-owned navigation with an opt-in bounded planning projection.

    New selections and explicitly retained base outputs form a complete snapshot.
    Scientific authority and compatibility remain owned by orchestration/tools.
    Returned records describe historical acceptance, not current scientific validity.
    """

    def __init__(self, application, root):
        self._application = application
        self._store = FileSessionStore(root)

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
        from .dialogue_evidence import figure_metadata, MAX_EVIDENCE_BYTES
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
            raw = stream.read(MAX_EVIDENCE_BYTES + 1)
        manifest_sha256 = hashlib.sha256(raw).hexdigest()
        if len(raw) > MAX_EVIDENCE_BYTES or any(p['manifest_sha256'] != manifest_sha256 for p in pins):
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
                data = stream.read(16 * 1024 * 1024 + 1)
            if len(data) > 16 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != pin['png_sha256']:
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

    def start_turn(self, session_id, turn_id, request, outputs, *, expected_generation, retain=()):
        """Capture a base and explicit output selections before starting any work."""
        if not isinstance(request, AgentRequest):
            raise SessionError('Session turn requires an AgentRequest.')
        text(turn_id)
        natural(expected_generation)
        selections = tuple(outputs)
        retain = tuple(retain)
        if len(set(retain)) != len(retain) or any(type(n) is not str for n in retain):
            raise SessionError('Invalid explicit retained output names.')
        if not selections or any(not isinstance(s, OutputSelection) for s in selections):
            raise SessionError('Explicit output selections are required.')
        # Apply precisely the existing managed request transformation. No planner runs.
        effective, _ = self._application._prepare_request(request)
        anchor = digest(effective.to_dict())
        def change(state):
            previous = next((t for t in state.turns if t.turn_id == turn_id), None)
            if previous is not None:
                if (previous.request_id != request.request_id or previous.request_sha256 != anchor
                        or previous.selections != selections or previous.base_generation != expected_generation
                        or tuple(o.name for o in previous.retained_outputs) != retain):
                    raise SessionConflictError('Turn ID already belongs to a different request/base.')
                return state
            if state.generation != expected_generation:
                raise SessionConflictError('Session generation changed.')
            if any(t.request_id == request.request_id for t in state.turns):
                raise SessionConflictError('Request already belongs to another turn in this session.')
            base = next((r for r in state.revisions if r.revision_id == state.active_revision_id), None)
            available = {} if base is None else {o.name: o for o in base.outputs}
            if any(name not in available for name in retain):
                raise SessionError('Retained output is not in the captured active revision.')
            turn = SessionTurn(turn_id, state.active_revision_id, state.generation,
                               request.request_id, anchor, None, 'started', selections,
                               retained_outputs=tuple(available[name] for name in retain))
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
        from agent.orchestration.annotation_runs import continuation_anchor, checked_continuation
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
        plan = replace(old.plan, plan_id=request_id + ':annotation-continuation', request_id=request_id,
            steps=(replace(step, arguments=arguments),))
        checked_continuation(self._application.runtime, previous, plan)
        return request, plan, previous, origin.selections

    def continue_annotation(self, session_id, turn_id, previous_turn_id, *, expected_generation):
        """Explicit scientific continuation; ordinary recover remains storage-only."""
        request, plan, previous, outputs = self.prepare_annotation_continuation(
            session_id, turn_id, previous_turn_id, expected_generation=expected_generation)
        return self.run(session_id, turn_id, request, outputs, expected_generation=expected_generation,
            prepared_plan=plan, annotation_continuation=previous)

    def run(self, session_id, turn_id, request, outputs, *, expected_generation,
            use_active_context=False, retain=(), prepared_plan=None, annotation_continuation=None):
        """Explicit session-aware new run; duplicate calls never restart linked work.

        Returns session metadata. The ordinary run/result remains accessible through
        the associated run ID. For an interrupted linked run, use ordinary resume
        explicitly, then complete_presentation; recover itself never executes work.
        """
        self.start_turn(session_id, turn_id, request, outputs, expected_generation=expected_generation, retain=retain)
        # Claim submission under the metadata lock. A crash after this claim may
        # leave a linked but absent run; retry never silently issues another run.
        claimed = []
        def claim(state):
            turn = state.turn(turn_id)
            if turn.status != 'started':
                return state
            claimed.append(True)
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
        from contextlib import nullcontext
        from agent.orchestration.active_context import planning_context
        try:
            frozen = self.active_context(session_id, turn_id) if use_active_context else None
            with planning_context(frozen) if frozen is not None else nullcontext():
                if annotation_continuation is not None:
                    if prepared_plan is None:
                        raise SessionError('Annotation continuation requires its exact captured plan.')
                    result = self._application.continue_annotation(request, prepared_plan, previous=annotation_continuation)
                else:
                    if prepared_plan is not None:
                        from agent.orchestration.executor import retain_plan_outputs
                        prepared_plan = retain_plan_outputs(prepared_plan, turn.selections)
                    result = (self._application.run(request) if prepared_plan is None else
                              self._application.run_prepared(request, prepared_plan))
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
        state = self._record_result(session_id, turn_id, result)
        return self.recover(session_id, turn_id) if state.turn(turn_id).status == 'ready' else state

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

    def _record_result(self, session_id, turn_id, result):
        captured = self.load(session_id)
        turn = captured.turn(turn_id)
        run = self._run(turn)
        if run.to_run_result() != result.run_result:
            raise SessionError('Application result differs from persisted scientific run.')
        interaction = next((item for item in captured.interactions if item.turn_id == turn_id), None)
        from .dialogue_execution import execution_submission
        submission = None if interaction is None else execution_submission(interaction)
        # Anchor first scientific acceptance even when presentation failed.
        # Storage-only recovery has no such anchor until explicit completion.
        anchor = turn.run_result_sha256
        if not anchor and result.run_status is RunStatus.SUCCEEDED:
            anchor = digest(result.run_result.to_dict())
        published = ()
        if result.status is ApplicationStatus.SUCCEEDED:
            files = self._completion_files(result, native=run.request.prompt is None)
            locators = self._locators(turn, run)
            selected = {(s.name, s.step_id, s.output_key): s for s in turn.selections}
            delivery = tuple(selected.get((o.name, o.step_id, o.output_key), OutputSelection(o.name, o.step_id, o.output_key))
                             for o in locators if o.run_id == run.run_id)
            if delivery != turn.selections:
                published = delivery
            if turn.retained_outputs:
                from agent.orchestration.prior_outputs import validate_active_outputs
                validate_active_outputs(locators, self._application.run_store, self._application.registry)
            status = 'ready'
        else:
            files = ()
            status = ('run_succeeded' if result.run_status is RunStatus.SUCCEEDED else
                      'cancelled' if result.status is ApplicationStatus.CANCELLED else
                      'planned' if result.status is ApplicationStatus.PLANNED else 'failed')
        if (anchor and not turn.run_result_sha256 and turn.status in {'linked', 'run_succeeded'}
                and submission is not None and 'registered_input' in submission):
            from .local_resources import ResourceAdmissionError
            try:
                self._validate_registered_result(submission, run)
            except ResourceAdmissionError as exc:
                from .interactive_schemas import PresentedResponse
                from .responses import conversation_language
                presentation = PresentedResponse.failure(exc.error,
                    conversation_language(captured.interactions, through_turn=turn_id)).to_dict()
                def fail(state):
                    current = _replace_turn(state, replace(state.turn(turn_id), status='failed'))
                    return replace(current, interactions=tuple(replace(item, status='failed',
                        presentation=item.presentation if item.presentation is not None else presentation)
                        if item.turn_id == turn_id else item for item in current.interactions))
                self._store._update(session_id, fail)
                raise
        def change(state):
            current = state.turn(turn_id)
            if current.status in {'activated', 'stale', 'ready', 'failed', 'cancelled', 'planned'}:
                return state
            return _replace_turn(state, replace(current, status=status,
                                completion_files=files, run_result_sha256=anchor, published_selections=published))
        return self._store._update(session_id, change)

    def complete_presentation(self, session_id, turn_id):
        """Explicitly compose a terminal successful run, then record/activate it.

        This is application presentation, NOT storage-only session recovery. Existing
        presentation APIs may independently verify science under their own contracts.
        No nonterminal runtime is resumed here and no production is rerun.
        """
        state = self.recover(session_id, turn_id)
        turn = state.turn(turn_id)
        if turn.status != 'run_succeeded':
            return state
        run = self._run(turn)
        from .dialogue_execution import automatic_coordinate_figures, delivery_source, execution_submission
        interaction = next((i for i in state.interactions if i.turn_id == turn_id), None)
        if (interaction is not None and interaction.preparation
                and not (execution_submission(interaction) or {}).get('registered_input')):
            from .scientific_preparation import validate_direct_source
            validate_direct_source(state.interactions, interaction.preparation)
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
        return self.recover(session_id, turn_id)

    def _validate_registered_result(self, submission, run):
        from .local_resources import LocalResourceAdmission
        LocalResourceAdmission(self._application._workspace, registry=self._application.registry).validate_result(
            submission, run.steps, plan=run.plan)

    def _recoverable_publications(self, turn):
        from agent.orchestration.prior_outputs import recoverable_publications
        if not turn.run_id or turn.status not in {'failed', 'run_succeeded'}:
            return
        if turn.status == 'run_succeeded' and not turn.run_result_sha256:
            return  # Storage-only recovery still needs first Session acceptance.
        run = self._run(turn)
        expected = RunLifecycleStatus.FAILED if turn.status == 'failed' else RunLifecycleStatus.SUCCEEDED
        if run.lifecycle_status is expected and run.request.mode is RunMode.EXECUTE:
            yield from recoverable_publications(run, turn.selections, self._application.run_store,
                                               self._application.registry)

    def recoverable_outputs(self, state, turn_id):
        """Current-turn products only. Never create a Revision or resume a Run."""
        return tuple(binding for _, views, _ in self._recoverable_publications(state.turn(turn_id))
                     for binding in views)

    def _locators(self, turn, run):
        self._validate_locators(turn.retained_outputs)
        if run.lifecycle_status is not RunLifecycleStatus.SUCCEEDED or run.request.mode is not RunMode.EXECUTE:
            raise SessionError('Revision requires a successful executed run.')
        steps = {s.step_id: s for s in run.steps}
        from agent.orchestration.clustering_dependencies import deferred_source
        locators = []
        searches = set()
        for selection in turn.selections:
            step = steps.get(selection.step_id)
            if step is not None and (search := deferred_source(step)):
                searches.add(search)
                continue
            if (step is None or step.status is not StepStatus.SUCCEEDED or step.result is None
                    or step.verification is None or not step.verification.passed
                    or selection.output_key not in step.result):
                raise SessionError('Output selection does not locate an accepted step result.')
            locators.append(OutputLocator(selection.name, run.run_id, step.step_id,
                                           selection.output_key, digest(step.to_dict())))
        names = {selection.name for selection in turn.selections} | {output.name for output in turn.retained_outputs}
        for step_id, anchor in {o.step_id: o.accepted_step_sha256 for o in locators}.items():
            step = steps[step_id]
            spec = self._application.registry.get(step.tool_name)
            for label, port in spec.collection_members(step.result):
                name = label
                while name in names:
                    name += ' · ' + step_id
                names.add(name)
                field = port.members[0].field_name
                if field not in step.result:
                    raise SessionError('Collection output does not locate an accepted result member.')
                locators.append(OutputLocator(name, run.run_id, step.step_id, field, anchor))
        for search in sorted(searches):
            if any(output.step_id == search and output.output_key == 'matrix_path' for output in locators):
                continue
            step = steps[search]
            name = search + '_clustering_search'
            while name in names:
                name += '_'
            names.add(name)
            locators.append(OutputLocator(name, run.run_id, search, 'matrix_path', digest(step.to_dict())))
        return tuple(locators) + turn.retained_outputs

    def recover(self, session_id, turn_id):
        """Storage-only reconciliation and idempotent conditional activation.

        Without a persisted application completion, scientific success is exposed as
        run_succeeded, requiring explicit complete_presentation. Never infer success
        from artifact existence, replay science, or call application.resume here.
        """
        def change(state):
            turn = state.turn(turn_id)
            if turn.status not in {'linked', 'ready'}:
                return state
            try:
                run = self._run(turn)
            except RunNotFoundError:
                if turn.status != 'linked':
                    raise SessionError('Previously completed run is unavailable.') from None
                return state
            if turn.status == 'linked':
                status = {RunLifecycleStatus.SUCCEEDED: 'run_succeeded',
                          RunLifecycleStatus.CANCELLED: 'cancelled',
                          RunLifecycleStatus.PLANNED: 'planned',
                          RunLifecycleStatus.FAILED: 'failed',
                          RunLifecycleStatus.INTERRUPTED: 'failed'}.get(run.lifecycle_status)
                return _replace_turn(state, replace(turn, status=status)) if status else state
            for item in turn.completion_files:
                path = Path(item.path)
                # Completion records are metadata, not permission to read arbitrary paths.
                root = self._application._workspace.run_paths(turn.run_id)
                if not any(path.is_relative_to(p) for p in (root.evidence, root.visualizations, root.report)):
                    raise SessionError('Completion path escapes presentation directories.')
                self._application._workspace.require_regular_file(path)
                if path.resolve() != path or hashlib.sha256(path.read_bytes()).hexdigest() != item.sha256:
                    raise SessionError('Completed presentation changed.')
            outputs = self._locators(turn, run)
            revision_id = digest({'session_id': session_id, 'turn_id': turn_id})
            revision = AnalysisRevision(revision_id, turn.base_revision_id, turn.turn_id,
                                        turn.request_id, turn.run_id, turn.run_result_sha256, outputs)
            valid = state.generation == turn.base_generation and state.active_revision_id == turn.base_revision_id
            updated = replace(turn, revision_id=revision_id, status='activated' if valid else 'stale')
            turns = tuple(updated if t.turn_id == turn_id else t for t in state.turns)
            changes = dict(revisions=state.revisions + (revision,), turns=turns)
            if valid:
                from .scientific_context import revision_focus
                changes.update(scientific_focus=revision_focus(self, state, revision, run),
                    active_revision_id=revision_id, generation=state.generation + 1,
                    navigation=state.navigation + (Navigation(turn_id, state.active_revision_id,
                                                               revision_id, state.generation + 1),))
            return replace(state, **changes)
        return self._store._update(session_id, change)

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
            revision = next((r for r in state.revisions if r.revision_id == revision_id), None)
            if revision is None:
                raise SessionError('Unknown revision.')
            run = self._validate_revision(revision)[revision.run_id]
            turn = SessionTurn(turn_id, state.active_revision_id, state.generation,
                               None, None, None, 'activated', revision_id=revision_id)
            from .scientific_context import revision_focus
            return replace(state, active_revision_id=revision_id, generation=state.generation + 1,
                           scientific_focus=revision_focus(self, state, revision, run),
                           turns=state.turns + (turn,), navigation=state.navigation + (
                               Navigation(turn_id, state.active_revision_id, revision_id, state.generation + 1),))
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
                if run.lifecycle_status.value != 'SUCCEEDED':
                    raise SessionError('Historical locator run is not successful.')
                step = next((s for s in run.steps if s.step_id == output.step_id), None)
                if step is None or step.result is None:
                    raise SessionError('Revision output anchor changed.')
                producers[key] = accepted_step_digest(step), step.result
            anchor, result = producers[key]
            if anchor != output.accepted_step_sha256 or output.output_key not in result:
                raise SessionError('Revision output anchor changed.')
        return runs

    def active_context(self, session_id, turn_id):
        """Freeze the captured revision, never the mutable active pointer."""
        from agent.orchestration.active_context import ActivePlanningContext, ActiveContextItem
        from agent.orchestration.prior_outputs import binding_for_locator, validate_binding
        state = self.load(session_id)
        turn = state.turn(turn_id)
        revision = next((r for r in state.revisions if r.revision_id == turn.base_revision_id), None)
        if revision is None:
            raise SessionError('No captured analysis revision for active context.')
        items = []
        bindings = set()
        self._validate_locators(revision.outputs)
        for output in revision.outputs:
            binding = binding_for_locator(output, self._application.run_store, self._application.registry)
            validate_binding(binding, store=self._application.run_store,
                             registry=self._application.registry)
            if binding not in bindings:
                items.append(ActiveContextItem(f'ctx.{len(items)}', binding))
                bindings.add(binding)
        return ActivePlanningContext(session_id, revision.revision_id, turn.base_generation, tuple(items))

    def execution_context_for_interaction(self, session_id, turn_id, *, admitted=None):
        """One scientific input-selection policy for preparation and execution.

        Exact scientific operands override broad current-context visibility.
        Explanation/figure references never select inputs. The existing projector
        and PriorOutputBinding owner still authenticate every offered source.
        """
        from .dialogue_execution import planning_task
        from .turn_context import result_groups
        from .turn_decisions import IntentError, _validate_input_results
        state = self.load(session_id)
        matches = [i for i in state.interactions if i.turn_id == turn_id]
        if len(matches) != 1:
            raise SessionError('Unknown captured interaction for scientific input selection.')
        interaction = matches[0]
        if admitted is not None:
            interaction = replace(interaction, admitted=admitted)
        value = interaction.admitted or {}
        task = planning_task(interaction, state, self._application.registry)
        selected = tuple(task.get('input_results', ()))
        _validate_input_results(selected)
        # Typed scientific owners lower their existing explicit selections into
        # the same captured-result operands; no second binding protocol exists.
        if value.get('annotation', {}).get('groups_result') is not None:
            from .annotation_groups import selected_results
            selected = tuple(dict.fromkeys((*selected, *selected_results(
                self, interaction, value['annotation']['groups_result'], state=state))))
        groups = {g['handle']: g for g in result_groups(interaction.snapshot, state)}
        if any(handle not in groups for handle in selected):
            raise IntentError('unavailable_context')
        outputs = None
        if selected:
            identities = {(member['revision_id'], member['output_name'])
                          for handle in selected for member in groups[handle]['members']}
            outputs = tuple(o for revision in state.revisions for o in revision.outputs
                            if (revision.revision_id, o.name) in identities)
            if not outputs:
                raise IntentError('unavailable_context')
            task = dict(task, input_results=list(selected))
            if value.get('tool'):
                task['tool'] = value['tool']
        reuse = bool(selected) or value.get('context') == 'current'
        context, locators = self.planning_context_for_interaction(session_id, turn_id,
            reuse=reuse, selected_outputs=outputs, admitted=value)
        if selected and (context is None or not any(item.selected for item in context.items)):
            raise IntentError('unavailable_context')
        return (replace(context, task=task) if context is not None else None), locators

    def planning_context_for_interaction(self, session_id, turn_id, *, integrity=True, reuse=True,
                                         selected_outputs=None, admitted=None):
        """Project captured descriptions and, when requested, executable outputs.

        Metadata projection grants no scientific readiness. Execution requests
        additionally validate the existing publication closure, without rebuilding
        science. The captured base is never replaced by the mutable active pointer.
        """
        from agent.orchestration.active_context import ActivePlanningContext, ActiveContextItem
        from .scientific_context import accepted_objects
        from agent.schemas.orchestration import _serialize
        if type(integrity) is not bool or type(reuse) is not bool:
            raise TypeError('Planning context policies must be boolean.')
        if selected_outputs is not None and (not reuse or type(selected_outputs) is not tuple
                or not selected_outputs):
            raise SessionError('Scientific selection requires exact reusable outputs.')
        state = self.load(session_id)
        matches = [item for item in state.interactions if item.turn_id == turn_id]
        if len(matches) != 1:
            raise SessionError('Unknown captured interaction for planning context.')
        interaction = matches[0]
        if admitted is not None:
            interaction = replace(interaction, admitted=admitted)
        from .dialogue_execution import planning_task
        task = planning_task(interaction, state, self._application.registry)
        captured = _serialize(interaction.snapshot)
        revision_id = interaction.base_revision_id
        if revision_id is None:
            if selected_outputs is not None:
                raise SessionError('Scientific selection requires a captured accepted Revision.')
        else:
            from dataclasses import asdict
            revision = next((item for item in state.revisions if item.revision_id == revision_id), None)
            base = captured['bases'].get(revision_id)
            if (revision is None or captured['relations'].get('current') != revision_id
                    or base is None or base.get('revision_id') != revision_id
                    or base.get('outputs') != [asdict(output) for output in revision.outputs]):
                raise SessionError('Planning context differs from its captured Session revision.')
        # Distinct captured groups may retain the same accepted output.
        # The ordered inventory below already coalesces equal locators.
        if selected_outputs and any(not any(output in r.outputs for r in state.revisions)
                                    for output in selected_outputs):
            raise SessionError('Scientific inputs differ from captured accepted outputs.')
        bindings, sources, reusable, labels, selected_bindings = {}, {}, {}, {}, set()
        focused = ()
        # Scope failed-step operands to the previous scientific turn on
        # this captured base. They never become selected Revision outputs.
        if reuse and selected_outputs is None:
            preceding = {i.turn_id for i in state.interactions[:state.interactions.index(matches[0])]}
            previous = next((t for t in reversed(state.turns) if t.turn_id in preceding), None)
            if (previous and previous.status in {'failed', 'run_succeeded'} and previous.run_id
                    and previous.base_revision_id == revision_id
                    and previous.base_generation == interaction.base_generation):
                try:
                    products = self.recoverable_outputs(state, previous.turn_id)
                except RunNotFoundError:
                    products = ()
                for binding in products:
                    labels[binding] = f'Verified publication from the previous turn · {binding.tool_name} · {binding.source_port}'
                    bindings[binding] = []
        if reuse and revision_id is not None:
            count = captured.get('dialogue', {}).get('context', {}).get('revision_count', len(state.revisions))
            published = accepted_objects(self, state.revisions[:count])
            focus = interaction.snapshot.get('scientific_focus', state.scientific_focus)
            from agent.schemas.prior_output import PriorOutputBinding
            focused = [PriorOutputBinding(**ref['accepted']) for values in focus.values()
                       for ref in values if 'accepted' in ref]
            order = tuple(dict.fromkeys((*(selected_outputs or ()), *revision.outputs, *published)))
            inventory = {binding for _, values in published.values() for binding in values}
            # A focused scientific dependency need not have its own displayed output.
            for binding in focused:
                if binding.run_id in {r.run_id for r in state.revisions}:
                    inventory.add(binding)
            versions = {r.run_id: number for number, r in enumerate(state.revisions, 1)}
            for output in order:
                primary, related = published[output]
                sources[output] = related
                # A reusable result selects its own producer ports. Lineage
                # remains visible but does not select another consumer input.
                reusable[output] = related if primary is None else tuple(b for b in related
                    if (b.run_id, b.step_id) == (primary.run_id, primary.step_id))
                if output in (selected_outputs or ()):
                    selected_bindings.update(reusable[output])
                for binding in related:
                    version = versions.get(binding.run_id, versions.get(output.run_id))
                    labels.setdefault(binding, f'{output.name} · {binding.tool_name} · {version}')
            preferred = tuple(dict.fromkeys((
                *(b for output in selected_outputs or () for b in sources[output]),
                *(b for b in focused if b in inventory),
                *(b for output in revision.outputs for b in sources[output]),
                *(b for output in order for b in sources[output]))))
            for binding in preferred:
                bindings[binding] = []
            for output in revision.outputs:
                primary, _ = published[output]
                if primary is not None:
                    bindings[primary].append(output)
        from .turn_context import result_descriptions
        descriptions = captured.get('dialogue', {}).get('results')
        if descriptions is None:
            descriptions = result_descriptions(self, state, captured)
        else:
            # Read older W1 captures without rewriting their static metadata.
            for description in descriptions:
                description.pop('description', None)
                description.pop('ports', None)
            if reuse and integrity:
                legacy_lineage = {}
                live = result_descriptions(self, state, captured, legacy_lineage=legacy_lineage)
                for earlier, current in zip(descriptions, live):
                    if earlier.get('derived_from') == legacy_lineage[current['handle']]:
                        earlier['derived_from'] = current['derived_from']
                    if 'collections' not in earlier:
                        current.pop('collections', None)
                    if 'observation_choices' not in earlier:
                        current.pop('observation_choices', None)
                    elif 'observation_choices' in current:
                        # A newly registered observation parameter was not an
                        # offer when this interaction was captured.
                        arguments = {(row['tool'], row['argument']) for row in earlier['observation_choices']}
                        current['observation_choices'] = [row for row in current['observation_choices']
                            if (row['tool'], row['argument']) in arguments]
                    if (current.get('cell_capabilities', {}).get('coordinates_inherited')
                            and not earlier.get('cell_capabilities', {}).get('coordinates_inherited')):
                        current['cell_capabilities']['coordinates'] = None
                        current['cell_capabilities'].pop('coordinate_method', None)
                        current['cell_capabilities'].pop('coordinates_inherited', None)
                    for key in ('coordinate_initialization', 'neighbor_graphs', 'produced_slots', 'retained_slots', 'obs_fields',
                                'representations', 'batch_label', 'has_tfidf_slot'):
                        if key not in earlier.get('cell_capabilities', {}):
                            current.get('cell_capabilities', {}).pop(key, None)
                if live != descriptions:
                    raise SessionError('Accepted result descriptions differ from captured scientific metadata.')
        if not bindings and not descriptions and (revision_id is not None or not task):
            return None, MappingProxyType({})
        items = tuple(ActiveContextItem(f'ctx.{index}', binding, labels.get(binding),
                                      binding in selected_bindings, binding in focused)
                      for index, binding in enumerate(bindings))
        locators = MappingProxyType({item.handle: tuple(bindings[item.binding]) for item in items})
        from .turn_context import result_groups
        groups = result_groups(captured, state)
        for group, description in zip(groups, descriptions):
            selected = next(r for r in state.revisions if r.revision_id == group['canonical']['revision_id'])
            qualified = {source for output in selected.outputs
                if output.name in {member['output_name'] for member in group['members']}
                for source in reusable.get(output, ())}
            description['reusable_inputs'] = [item.handle for item in items
                if item.binding in qualified]
        return ActivePlanningContext(session_id, revision_id, interaction.base_generation,
                                     items, tuple(descriptions), task), locators
