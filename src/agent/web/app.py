"""Small same-origin HTTP surface; all domain operations use the facade."""
from __future__ import annotations

from collections import OrderedDict
import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
import logging
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator, model_validator
from starlette.exceptions import HTTPException

from agent.locales import message, localized_public_error, resolve_locale
from agent.application import InteractiveAgentApplication, InteractiveBoundaryError
from agent.application.interactive_schemas import ClientError, TurnView
from agent.application.local_resources import (RegisteredInput, RegisteredInputCollection, RegisteredInputGroup, ResourceAdmissionError)
from agent.application.matrix_delivery import MatrixDeliveryError
from agent.application.uploads import H5ADUploadAdmission, UploadError

from .config import ScientificInputSet


logger = logging.getLogger(__name__)
STATIC_ROOT = Path(__file__).with_name('static')


class _Body(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class ShareReference(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    shared_use: bool


class QualifyReference(BaseModel):
    taxonomy_id: int | None = Field(default=None, gt=0)
    model_config = ConfigDict(extra='forbid', strict=True)
    resource_id: str = Field(min_length=1, max_length=80)
    expected_generation: int = Field(ge=0)
    origin_turn_id: str = Field(min_length=1, max_length=128)


class CreateSession(_Body):
    session_id: StrictStr | None = Field(default=None, min_length=1, max_length=256, pattern=r'^[^/\\]+$')

    @field_validator('session_id')
    @classmethod
    def route_identity(cls, value):
        return _route_identity(value)


class NativeCall(_Body):
    call_id: StrictStr = Field(min_length=1, max_length=128, pattern=r'^[A-Za-z0-9_-]+$')
    expected_generation: int = Field(ge=0)
    package: StrictStr
    function: StrictStr
    inputs: dict = Field(default_factory=dict)
    parameters: dict = Field(default_factory=dict)
    outputs: dict = Field(default_factory=dict)
    save_inputs: list[StrictStr] = Field(default_factory=list)


class CompleteFastqCollection(_Body):
    collection_id: StrictStr = Field(min_length=1, max_length=64, pattern=r'^[A-Za-z0-9_-]+$')
    label: StrictStr = Field(min_length=1, max_length=160)
    member_ids: list[StrictStr] = Field(min_length=1, max_length=128)


class ClarificationChoice(_Body):
    question_turn_id: StrictStr = Field(min_length=1, max_length=256)
    handle: StrictStr = Field(min_length=1, max_length=256)


class ClarificationBatch(_Body):
    question_turn_id: StrictStr = Field(min_length=1, max_length=256)
    handles: list[StrictStr] = Field(min_length=2)


class SubmitTurn(_Body):
    turn_id: StrictStr = Field(min_length=1, max_length=256, pattern=r'^[^/\\]+$')
    expected_generation: StrictInt = Field(ge=0)
    utterance: StrictStr = Field(default="", max_length=4096)
    profile_id: StrictStr | None = Field(default=None, min_length=1, max_length=256)
    reasoning_effort: StrictStr | None = Field(default=None, min_length=1, max_length=16)
    input_set_id: StrictStr | None = Field(default=None, min_length=1, max_length=256)
    resource_id: StrictStr | None = Field(default=None, pattern=r'^local-[0-9a-f]{64}$')
    attachment_ids: list[StrictStr] = Field(default_factory=list, max_length=16)
    resource_ids: list[StrictStr] | None = Field(default=None, min_length=1, max_length=8)
    predecessor_turn_id: StrictStr | None = Field(default=None, min_length=1, max_length=256)
    clarification_choice: ClarificationChoice | ClarificationBatch | None = None
    rerun_revision_id: StrictStr | None = Field(default=None, min_length=1, max_length=256)
    resume_task_id: StrictStr | None = Field(default=None, min_length=1, max_length=256)
    parameter_overrides: list[dict] = Field(default_factory=list)
    candidate_selection: dict[str, str] | None = None
    selected_results: list[dict] = Field(default_factory=list, max_length=32)

    @field_validator('turn_id')
    @classmethod
    def route_identity(cls, value):
        return _route_identity(value)

    @field_validator('resource_ids', 'attachment_ids')
    @classmethod
    def selected_resources(cls, value):
        if value is not None:
            if (len(set(value)) != len(value)
                    or any(len(resource) != 70 or not resource.startswith('local-')
                           or any(character not in '0123456789abcdef' for character in resource[6:])
                           for resource in value)):
                raise ValueError('Select distinct registered resource identifiers.')
        return value

    @model_validator(mode='after')
    def source_selection(self):
        if self.resource_id is not None and self.resource_ids is not None:
            raise ValueError('Use one registered source selection.')
        return self


class RetryTurn(_Body):
    attempt: StrictInt = Field(ge=0)


class ActivateRevision(_Body):
    turn_id: StrictStr = Field(min_length=1, max_length=256, pattern=r'^[^/\\]+$')
    revision_id: StrictStr = Field(min_length=1, max_length=256)
    expected_generation: StrictInt = Field(ge=0)

    @field_validator('turn_id')
    @classmethod
    def route_identity(cls, value):
        return _route_identity(value)


def _route_identity(value):
    if value in {'.', '..'}:
        raise ValueError('URL dot segments cannot identify a session or turn.')
    return value


def _error(code, message, status):
    return JSONResponse({'error': ClientError(code, message).to_dict()}, status_code=status)


def _status_code(code):
    return {
        'INTERACTIVE_SESSION_INVALID': 404,
        'INTERACTIVE_SESSION_NOT_FOUND': 404,
        'INTERACTIVE_REFERENCE_INVALID': 404,
        'INTERACTIVE_ARTIFACT_UNAVAILABLE': 404,
        'INTERACTIVE_SCIENTIFIC_ARTIFACT_UNAVAILABLE': 404,
        'INTERACTIVE_TURN_CONFLICT': 409,
        'INTERACTIVE_GENERATION_CONFLICT': 409,
        'INTERACTIVE_OPERATION_ACTIVE': 409,
        'INTERACTIVE_MODEL_UNAVAILABLE': 400,
        'INTERACTIVE_APPLICATION_FAILED': 500,
    }.get(code, 400)


@dataclass
class _Receipt:
    fingerprint: str
    submitted: TurnView
    future: Future | None = None


class _LocalWorkers:
    """Bounded active calls, never a durable queue or source of run status.

    Receipts cover the short pre-capture interval and pre-capture failures only.
    A server restart loses receipts, but never replays a call. Captured turns and
    all scientific checkpoints remain exclusively application-owned.
    """

    def __init__(self, application, max_workers, input_sets=()):
        self.application = application
        self.max_workers = max_workers
        self.input_sets = input_sets
        self.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix='agent-turn')
        self.lock = Lock()
        self.receipts = OrderedDict()
        self.closed = False

    def _invoke(self, session_id, payload, inputs):
        try:
            return self.application.submit_turn(session_id, payload.turn_id, payload.utterance,
                expected_generation=payload.expected_generation, profile_id=payload.profile_id,
                reasoning_effort=payload.reasoning_effort,
                input_sets=self.input_sets,
                predecessor_turn_id=payload.predecessor_turn_id, attachment_ids=payload.attachment_ids,
                clarification_choice=None if payload.clarification_choice is None else payload.clarification_choice.model_dump(),
                rerun_revision_id=payload.rerun_revision_id, resume_task_id=payload.resume_task_id, parameter_overrides=payload.parameter_overrides, candidate_selection=payload.candidate_selection,
                selected_results=payload.selected_results,
                **self._input_arguments(inputs))
        except InteractiveBoundaryError as exc:
            logger.warning('Interactive turn failed: %s', exc.error.code, exc_info=True)
            return exc.error
        except ResourceAdmissionError as exc:
            logger.warning('Registered input admission failed: %s', exc.code)
            return exc.error
        except Exception:
            logger.exception('Unexpected interactive turn failure')
            return ClientError('INTERACTIVE_APPLICATION_FAILED',
                               message('en', 'error.applicationFailed'))

    def submit_native(self, session_id, payload):
        from agent.application.native_functions import bind, execute
        from agent.schemas.verification_authority import digest
        prepared = bind(self.application, session_id, payload)
        key = ('native:' + session_id, payload['call_id'])
        fingerprint = digest(payload)
        with self.lock:
            previous = self.receipts.get(key)
            if previous is not None:
                if previous.fingerprint != fingerprint:
                    raise ValueError('Call identity already belongs to different parameters')
                return
            state = self.application._application.sessions.load(session_id)
            existing = next((t for t in state.turns if t.turn_id == payload['call_id']), None)
            if existing is not None:
                saved = self.application._application.run_store.load(existing.run_id)
                if digest({k: saved.request.inputs[k] for k in prepared[0].inputs}) != digest(prepared[0].inputs):
                    raise ValueError('Call identity already belongs to different parameters')
                return
            self._reserve_capacity()
            receipt = _Receipt(fingerprint, None)
            self.receipts[key] = receipt
            try:
                receipt.future = self.pool.submit(execute, self.application, session_id, payload, prepared)
            except Exception:
                del self.receipts[key]
                raise

    def _reserve_capacity(self):
        """Shared worker/receipt bounds; caller holds the receipt lock."""
        active = sum(r.future is None or not r.future.done() for r in self.receipts.values())
        if self.closed or active >= self.max_workers:
            raise _WorkersBusy()
        while len(self.receipts) >= 128:
            oldest = next((k for k, r in self.receipts.items()
                           if r.future is not None and r.future.done()), None)
            if oldest is None:
                raise _WorkersBusy()
            del self.receipts[oldest]

    def native_status(self, session_id, selected=None):
        from agent.application.native_functions import history
        result = history(self.application, session_id, selected)
        with self.lock:
            for (scope, call_id), receipt in self.receipts.items():
                if selected is not None and call_id != selected: continue
                if scope != 'native:' + session_id or any(r['call_id'] == call_id for r in result['calls']):
                    continue
                error = receipt.future.exception() if receipt.future.done() else None
                result['calls'].append(dict(call_id=call_id, status='failed' if error else 'submitted',
                    error=str(error) if error else None))
        return result

    @staticmethod
    def _input_arguments(inputs):
        return ({'registered_input': inputs} if isinstance(inputs, (RegisteredInput, RegisteredInputCollection, RegisteredInputGroup))
                else {'execution_inputs': inputs})

    def submit(self, session_id, payload, inputs):
        # Domain validation and normalization belong to M18.2, not HTTP models.
        fingerprint = self.application.validate_submission(session_id, payload.turn_id, payload.utterance,
            expected_generation=payload.expected_generation, profile_id=payload.profile_id,
            reasoning_effort=payload.reasoning_effort,
            input_sets=self.input_sets,
            predecessor_turn_id=payload.predecessor_turn_id, attachment_ids=payload.attachment_ids,
            clarification_choice=None if payload.clarification_choice is None else payload.clarification_choice.model_dump(),
                rerun_revision_id=payload.rerun_revision_id, resume_task_id=payload.resume_task_id, parameter_overrides=payload.parameter_overrides, candidate_selection=payload.candidate_selection,
                selected_results=payload.selected_results,
            **self._input_arguments(inputs))
        key = (session_id, payload.turn_id)
        with self.lock:
            receipt = self.receipts.get(key)
            if receipt is not None:
                if receipt.fingerprint != fingerprint:
                    raise InteractiveBoundaryError('INTERACTIVE_TURN_CONFLICT')
                return
            # A completed/pending captured retry is an application read, never a
            # new worker. M18.2 validation already checked its full exact identity.
            try:
                self.application.turn(session_id, payload.turn_id)
            except InteractiveBoundaryError as exc:
                if exc.error.code != 'INTERACTIVE_REFERENCE_INVALID':
                    raise
            else:
                return
            self._reserve_capacity()
            receipt = _Receipt(fingerprint, TurnView(session_id, payload.turn_id,
                payload.utterance, payload.expected_generation, profile_id=payload.profile_id,
                status='submitted', reasoning_effort=payload.reasoning_effort))
            self.receipts[key] = receipt
            try:
                receipt.future = self.pool.submit(self._invoke, session_id, payload, inputs)
            except Exception:
                del self.receipts[key]
                raise

    def retry(self, session_id, turn_id, attempt):
        # A retry can proceed into native work. Use the same bounded pool
        # without replacing the original submission receipt.
        key = ('retry:' + session_id, turn_id)
        with self.lock:
            previous = self.receipts.get(key)
            if previous is not None and not previous.future.done():
                return self.application.status(session_id, turn_id)
            self._reserve_capacity()
            future = self.pool.submit(self.application.retry_turn, session_id, turn_id,
                                      attempt=attempt, input_sets=self.input_sets)
            self.receipts[key] = _Receipt(str(attempt), None, future)
        return future.result()

    def status(self, session_id, turn_id):
        with self.lock:
            receipt = self.receipts.get((session_id, turn_id))
        failure = (receipt.future.result() if receipt is not None and receipt.future is not None
                   and receipt.future.done() else None)
        try:
            view = self.application.status(session_id, turn_id)
        except InteractiveBoundaryError as exc:
            if exc.error.code != 'INTERACTIVE_REFERENCE_INVALID' or receipt is None:
                raise
            if isinstance(failure, ClientError):
                return replace(receipt.submitted, status='failed', error=failure)
            if isinstance(failure, TurnView):
                return failure
            return receipt.submitted
        # Retain a durable checkpoint even when transport processing failed.
        return replace(view, error=failure) if isinstance(failure, ClientError) and view.error is None else view

    def close(self):
        with self.lock:
            self.closed = True
        self.pool.shutdown(wait=True)


class _WorkersBusy(Exception):
    pass


class _ScientificFileResponse(StreamingResponse):
    """Own a prepared snapshot through the whole ASGI response lifecycle."""

    def __init__(self, snapshot):
        self.snapshot = snapshot
        try:
            super().__init__(snapshot.iter_chunks(), media_type=snapshot.content_type, headers={
                'Content-Disposition': f'attachment; filename="{snapshot.filename}"',
                'Content-Length': str(snapshot.size_bytes),
                'X-Artifact-Source-SHA256': snapshot.source_sha256,
                'X-Artifact-Content-SHA256': snapshot.sha256,
            })
        except BaseException:
            snapshot.close()
            raise

    async def __call__(self, scope, receive, send):
        # An iterator's finally does not run if cancellation precedes its first
        # iteration. Ownership therefore belongs to the response itself.
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.snapshot.close()


# Retain the accepted Web helper import while sharing the application policy.



def _input_set_choice(selected, input_sets):
    return None if selected is None else selected.resource_choice()


def create_app(application: InteractiveAgentApplication, *, input_sets=(), max_workers=2,
               uploads=None):
    """Compose a single lab-host server around one configured domain facade."""
    if not isinstance(application, InteractiveAgentApplication):
        raise TypeError('A configured InteractiveAgentApplication is required.')
    if type(max_workers) is not int or not 1 <= max_workers <= 8:
        raise ValueError('max_workers must be between 1 and 8.')
    if uploads is not None and not isinstance(uploads, H5ADUploadAdmission):
        raise TypeError('uploads must use the application H5AD upload boundary.')
    if uploads is not None and uploads.resources is not application.resources:
        raise ValueError('uploads must use this application resource owner.')
    if not isinstance(input_sets, tuple) or not all(isinstance(s, ScientificInputSet) for s in input_sets):
        raise TypeError('input_sets must be an operator-configured tuple.')
    inputs_by_id = {s.input_set_id: s for s in input_sets}
    if len(inputs_by_id) != len(input_sets):
        raise ValueError('Duplicate scientific input-set identifier.')
    workers = _LocalWorkers(application, max_workers, input_sets)

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            # Graceful shutdown drains calls; browser disconnect is unrelated.
            await asyncio.to_thread(workers.close)

    app = FastAPI(title='Agent interactive application', docs_url=None,
                  redoc_url=None, openapi_url=None, lifespan=lifespan)

    @app.middleware('http')
    async def same_origin(request, call_next):
        if request.method in {'POST', 'PUT', 'PATCH', 'DELETE'}:
            origin = request.headers.get('origin')
            if origin is not None and origin != str(request.base_url).rstrip('/'):
                return _error('WEB_ORIGIN_INVALID', message('en', 'error.sameOrigin'), 403)
            content_type = request.headers.get('content-type', '').split(';', 1)[0].strip().lower()
            if (request.url.path == '/api/v1/sessions'
                    or (request.url.path.startswith('/api/v1/sessions/')
                        and request.url.path.endswith(('/turns', '/activate')))):
                if content_type != 'application/json':
                    return _error('WEB_REQUEST_INVALID', message('en', 'error.sendJson'), 415)
                # Browser input contains text/identities only, never scientific data.
                if len(await request.body()) > 32768:
                    return _error('WEB_REQUEST_INVALID', message('en', 'error.requestSize'), 413)
        response = await call_next(request)
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        return response

    @app.exception_handler(InteractiveBoundaryError)
    async def boundary_error(request, exc):
        return JSONResponse({'error': exc.error.to_dict()}, status_code=_status_code(exc.error.code))

    @app.exception_handler(ResourceAdmissionError)
    async def resource_error(request, exc):
        status = 404 if exc.code == 'LOCAL_RESOURCE_UNAVAILABLE' else 400
        return JSONResponse({'error': exc.error.to_dict()}, status_code=status)

    from agent.application.reference_supplementation import ReferenceSupplementError
    from agent.tools.data.scatac_reference import ScATACReferenceError

    @app.exception_handler(ReferenceSupplementError)
    async def reference_error(request, exc):
        return _error(exc.code, exc.message, 400)

    @app.exception_handler(ScATACReferenceError)
    async def reference_science_error(request, exc):
        return _error(exc.code, message('en', 'error.referenceQualification'), 400)

    @app.exception_handler(UploadError)
    async def upload_error(request, exc):
        return _error(exc.code, exc.message, exc.status_code)

    @app.exception_handler(MatrixDeliveryError)
    async def scientific_file_error(request, exc):
        response = _error(exc.code, exc.message, {
            'MATRIX_DOWNLOAD_UNAVAILABLE': 404,
            'MATRIX_DOWNLOAD_LIMIT': 413,
            'MATRIX_DOWNLOAD_BUSY': 503,
            'SCIENTIFIC_DOWNLOAD_UNAVAILABLE': 404,
            'SCIENTIFIC_DOWNLOAD_FAILED': 422,
            'SCIENTIFIC_DOWNLOAD_LIMIT': 413,
            'MODEL_DOWNLOAD_LIMIT': 413,
            'SCIENTIFIC_DOWNLOAD_BUSY': 503,
        }.get(exc.code, 400))
        if exc.code in {'MATRIX_DOWNLOAD_BUSY', 'SCIENTIFIC_DOWNLOAD_BUSY'}:
            response.headers['Retry-After'] = '2'
        if 'text/html' in request.headers.get('accept', ''):
            from html import escape
            from fastapi.responses import HTMLResponse
            locale = resolve_locale(exc.session_language)
            description = localized_public_error(locale, exc.code, exc.message)
            paragraph = '<p>' if description is not None else '<p lang="">'
            body_text = exc.message if description is None else description
            response = HTMLResponse(
                f'<!doctype html><html lang="{escape(locale)}"><meta charset="utf-8"><title>'
                + escape(message(locale, 'downloadError.title')) + '</title><main><h1>'
                + escape(message(locale, 'downloadError.heading')) + '</h1>' + paragraph
                + escape(body_text) + '</p><p>' + escape(message(locale, 'downloadError.retry'))
                + '</p><p>' + escape(message(locale, 'downloadError.compact')) + '</p></main></html>',
                status_code=response.status_code, headers=dict(response.headers))
            response.headers['content-type'] = 'text/html; charset=utf-8'
            response.headers['content-length'] = str(len(response.body))
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return _error('WEB_REQUEST_INVALID', message('en', 'error.invalidHttp'), 422)

    @app.exception_handler(_WorkersBusy)
    async def busy(request, exc):
        response = _error('WEB_WORKERS_BUSY', message('en', 'error.workersBusy'), 503)
        response.headers['Retry-After'] = '2'
        return response

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return _error('WEB_REQUEST_INVALID', message('en', 'error.httpOperation'), exc.status_code)

    @app.exception_handler(Exception)
    async def unexpected_error(request, exc):
        logger.exception('Unexpected HTTP operation failure', exc_info=exc)
        return _error('INTERACTIVE_APPLICATION_FAILED', message('en', 'error.requestFailed'), 500)

    @app.get('/api/v1/health')
    def health():
        return {'status': 'ok'}

    @app.get('/api/v1/models')
    def models():
        return {'choices': [c.to_dict() for c in application.model_choices()]}

    @app.get('/api/v1/native/packages')
    def native_packages():
        from agent.application.native_functions import catalog
        return catalog(application.resources.library)

    @app.get('/api/v1/native/functions')
    def native_functions(package: str, function: str | None = None):
        from agent.tools.analysis.native_callable import discover
        from agent.application.shared_resources import scientific_resource_scope
        try:
            with scientific_resource_scope(application.resources.library):
                return discover(package, function)
        except (ValueError, KeyError, RuntimeError) as exc:
            return _error('NATIVE_METADATA_UNAVAILABLE', str(exc), 422)

    @app.post('/api/v1/native/sessions', status_code=201)
    def native_session(body: CreateSession):
        from uuid import uuid4
        session_id = body.session_id or str(uuid4())
        application._application.sessions.create(session_id)
        return workers.native_status(session_id)

    @app.get('/api/v1/native/sessions/{session_id}')
    def native_history(session_id: str, call_id: str | None = None):
        return workers.native_status(session_id, call_id)

    @app.post('/api/v1/native/sessions/{session_id}/calls', status_code=202)
    def native_call(session_id: str, body: NativeCall):
        try:
            workers.submit_native(session_id, body.model_dump())
            return dict(call_id=body.call_id, status='submitted')
        except (ValueError, KeyError) as exc:
            return _error('NATIVE_INPUT_INVALID', str(exc), 422)

    @app.post('/api/v1/native/sessions/{session_id}/calls/{turn_id}/finish-training')
    @app.post('/api/v1/sessions/{session_id}/turns/{turn_id}/finish-training')
    def finish_training(session_id: str, turn_id: str, token: str):
        from agent.tools.training_progress import request_finish
        service = application._application
        try:
            turn = service.sessions.load(session_id).turn(turn_id)
        except ValueError:
            raise HTTPException(status_code=404) from None
        if (not turn.run_id or not service.sessions._store.is_processing(session_id, turn_id)
                or service.run_store.load_cancellation(turn.run_id)
                or not request_finish(service.run_store.load(turn.run_id), token)):
            raise HTTPException(status_code=409)
        return dict(finishing=True)

    @app.post('/api/v1/native/sessions/{session_id}/calls/{call_id}/cancel')
    def native_cancel(session_id: str, call_id: str):
        state = application._application.sessions.load(session_id)
        turn = state.turn(call_id)
        return application._application.cancel(turn.run_id).to_dict()

    @app.post('/api/v1/native/sessions/{session_id}/calls/{call_id}/recover')
    def native_recover(session_id: str, call_id: str):
        application._application.sessions.complete_presentation(session_id, call_id)
        return workers.native_status(session_id)

    @app.get('/api/v1/sessions/{session_id}/training-checkpoints')
    def checkpoints(session_id: str):
        from agent.tools.models.training_checkpoint import session_checkpoints
        try:
            return [dict(record, checkpoint=pointer['checkpoint'],
                         training_complete=record['step'] == record['horizon'] or 'completion_reason' in record)
                    for pointer, record in session_checkpoints(application._application, session_id)]
        except (OSError, ValueError):
            raise HTTPException(status_code=404) from None

    @app.get('/api/v1/sessions/{session_id}/training-checkpoints/{checkpoint}/{member}')
    def checkpoint_member(session_id: str, checkpoint: str, member: str):
        from agent.tools.models.training_checkpoint import CheckpointDownload, session_checkpoints
        try:
            if checkpoint != 'latest':
                for pointer, record in session_checkpoints(application._application, session_id, checkpoint):
                    return _ScientificFileResponse(CheckpointDownload(pointer, record, member))
        except (OSError, ValueError):
            pass
        raise HTTPException(status_code=404)

    @app.get('/api/v1/sessions/{session_id}/revisions/{revision_id}/parameters')
    def result_parameters(session_id: str, revision_id: str):
        from agent.application.structured_parameters import result_parameters
        try:
            return result_parameters(application._application.sessions, session_id, revision_id)
        except (ValueError, KeyError, RuntimeError, OSError) as exc:
            raise InteractiveBoundaryError('INTERACTIVE_REFERENCE_INVALID') from exc

    @app.get('/api/v1/parameters')
    def parameter_catalog(tool: str, function: str | None = None):
        from agent.application.structured_parameters import catalog
        from agent.application.shared_resources import scientific_resource_scope
        try:
            with scientific_resource_scope(application.resources.library):
                return {'tools': catalog(application._application.registry, tool, function)}
        except (ValueError, KeyError) as exc:
            raise InteractiveBoundaryError('INTERACTIVE_INPUT_INVALID') from exc

    @app.get('/api/v1/input-sets')
    def scientific_inputs():
        return {'choices': [s.choice() for s in input_sets]}

    @app.get('/api/v1/resources')
    def uploaded_resources():
        result = {'enabled': uploads is not None,
                  'choices': [] if uploads is None else list(uploads.choices())}
        if uploads is not None:
            result['upload_max_bytes'] = uploads.max_bytes
            result['upload_max_concurrent'] = uploads.max_concurrent
        members = () if uploads is None else uploads.fastq_members()
        if members:
            result['fastq_members'] = list(members)
        return result

    @app.get('/api/v1/sessions/{session_id}/interaction-options')
    def interaction_options(session_id: str, resource_ids: list[str] = Query(default=[])):
        from agent.application.structured_parameters import interaction_options
        from agent.application.local_resources import group_choices, source_field_choices
        state = application._application.sessions.load(session_id)
        result = interaction_options(application._application.sessions, state)
        from agent.application.scientific_context import model_choices
        result['trained_models'] = [public for public, _ in model_choices(application._application.sessions, state).values()]
        result['sources'] = []
        if resource_ids:
            binding = application.resources.compose_group(tuple(resource_ids), attachment_candidates=True, verify_source=False)
            result.update(group_choices(binding, application._application.registry))
            for row, member in zip(result['sources'], binding.members):
                row['resource_id'] = member['resource_id']
            result['slots'] = []
            result['fields'] = source_field_choices(binding, slots=result['slots'])
        return result

    @app.get('/api/v1/sessions/{session_id}/turns/{turn_id}/indexed-options')
    def indexed_options(session_id: str, turn_id: str, handle: str, query: str = Query('', max_length=200),
                        offset: int = Query(0, ge=0), identity: str | None = Query(None, max_length=200),
                        scope: str = 'exact'):
        from agent.application.preparation_state import choices
        from agent.application.shared_resources import scientific_resource_scope
        from agent.tools.analysis.gwas_catalog import count_selection, search

        state = application._application.sessions.load(session_id)
        turn = next((item for item in state.interactions if item.turn_id == turn_id), None)
        option = next((item for item in choices(turn) if item['handle'] == handle), None) if turn else None
        if option is None or not option.get('indexed_selection'):
            raise HTTPException(status_code=404, detail='This indexed selection is not available.')
        with scientific_resource_scope(application.resources.library):
            selection = option['indexed_selection']
            try:
                if identity is not None:
                    return count_selection(selection['resource_id'], identity, scope, selection.get('association_p_max'))
                return search(selection['resource_id'], query, offset=offset)
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error

    @app.get('/api/v1/sessions/{session_id}/attachments')
    def session_attachments(session_id: str, available_only: bool = False):
        application._load(session_id)
        return {'choices': [] if uploads is None else list(uploads.session_attachments(session_id, available_only=available_only))}

    @app.post('/api/v1/uploads/fastq-collections', status_code=201)
    def complete_fastq_collection(body: CompleteFastqCollection):
        if uploads is None:
            return _error('WEB_UPLOAD_UNAVAILABLE', message('en', 'error.attachmentsDisabled'), 404)
        return uploads.complete_fastq_collection(body.collection_id, body.label, body.member_ids).public()

    @app.put('/api/v1/sessions/{session_id}/uploads/{upload_id}', status_code=201)
    @app.put('/api/v1/uploads/{upload_id}', status_code=201)
    async def upload_source(upload_id: str, request: Request, session_id: str | None = None,
                            filename: str = Query(min_length=1, max_length=160),
                            input_type: str = Query(default='h5ad', pattern=r'^(attachment|h5ad|external_fragments|bam|fastq|groups|fasta)$'),
                            index_filename: str | None = Query(default=None, min_length=1, max_length=160),
                            source_size: str | None = Query(default=None, min_length=1, max_length=20),
                            library_id: str | None = Query(default=None, min_length=1, max_length=64),
                            fastq_layout: str | None = Query(default=None, min_length=1, max_length=64),
                            role: str | None = Query(default=None, min_length=1, max_length=2),
                            lane: str | None = Query(default=None, min_length=3, max_length=3),
                            chunk: str | None = Query(default=None, min_length=3, max_length=3),
                            compression: str | None = Query(default=None, min_length=1, max_length=5)):
        if uploads is None:
            return _error('WEB_UPLOAD_UNAVAILABLE', message('en', 'error.attachmentsDisabled'), 404)
        if session_id is not None:
            application._load(session_id)
            if input_type not in ('h5ad', 'attachment'):
                raise InteractiveBoundaryError('INTERACTIVE_INPUT_INVALID')
        elif input_type == 'attachment':
            raise InteractiveBoundaryError('INTERACTIVE_INPUT_INVALID')
        fastq_member = dict(library_id=library_id, fastq_layout=fastq_layout, role=role,
                           lane=lane, chunk=chunk, compression=compression)
        if (set(request.query_params) - {'filename', 'input_type', 'index_filename', 'source_size',
                                         *fastq_member}
                or any(len(request.query_params.getlist(key)) != 1 for key in request.query_params)
                or (index_filename is None) != (source_size is None)
                or index_filename is not None and input_type not in ('external_fragments', 'fasta')
                or input_type == 'fastq' and any(value is None for value in fastq_member.values())
                or input_type != 'fastq' and any(value is not None for value in fastq_member.values())):
            return _error('WEB_UPLOAD_REQUEST_INVALID', message('en', 'error.uploadRequest'), 422)
        paired_source_size = None
        if source_size is not None:
            if not source_size.isascii() or not source_size.isdecimal() or int(source_size) < 1:
                return _error('WEB_UPLOAD_REQUEST_INVALID', message('en', 'error.uploadRequest'), 422)
            paired_source_size = int(source_size)
            if paired_source_size > uploads.max_bytes:
                raise UploadError('UPLOAD_TOO_LARGE', max_bytes=uploads.max_bytes)
        content_type = request.headers.get('content-type', '').split(';', 1)[0].strip().lower()
        if content_type != 'application/octet-stream':
            return _error('WEB_UPLOAD_REQUEST_INVALID', message('en', 'error.binaryStream'), 415)
        length = request.headers.get('content-length')
        expected_size = None
        if length is not None:
            if (len(request.headers.getlist('content-length')) != 1
                    or not length.isascii() or not length.isdecimal()):
                return _error('WEB_UPLOAD_REQUEST_INVALID', message('en', 'error.uploadRequest'), 422)
            normalized_length = length.lstrip('0') or '0'
            maximum_length = uploads.max_bytes * (2 if index_filename is not None else 1)
            if len(normalized_length) > 20 or int(normalized_length) > maximum_length:
                raise UploadError('UPLOAD_TOO_LARGE', max_bytes=uploads.max_bytes)
            expected_size = int(normalized_length)
            if paired_source_size is not None and expected_size <= paired_source_size:
                return _error('WEB_UPLOAD_REQUEST_INVALID', message('en', 'error.incompleteIndex'), 422)
        record = await uploads.receive(upload_id, filename, request.stream(),
            input_type=input_type, session_id=session_id, index_filename=index_filename, source_size=paired_source_size,
            expected_size=expected_size, **({'fastq_member': fastq_member} if input_type == 'fastq' else {}))
        return record.public()

    @app.get('/api/v1/sessions/{session_id}/reference-prerequisite')
    def reference_prerequisite(session_id: str):
        return {'pending': application.reference_prerequisite(session_id)}

    @app.post('/api/v1/sessions/{session_id}/reference-prerequisite')
    def qualify_reference(session_id: str, body: QualifyReference):
        if uploads is None:
            return _error('WEB_UPLOAD_UNAVAILABLE', message('en', 'error.attachmentsDisabled'), 404)
        return application.qualify_reference(uploads, session_id, **body.model_dump())

    @app.get('/api/v1/sessions/{session_id}/references')
    def private_references(session_id: str):
        return application.private_references(session_id)

    @app.post('/api/v1/sessions/{session_id}/references/{resource_id}/share')
    def share_reference(session_id: str, resource_id: str, body: ShareReference):
        return application.share_reference(session_id, resource_id, shared_use=body.shared_use)

    @app.post('/api/v1/sessions', status_code=201)
    def create_session(body: CreateSession):
        return application.create_session(body.session_id or str(uuid4())).to_dict()

    @app.get('/api/v1/sessions/{session_id}')
    def reopen_session(session_id: str, before_turn_id: str | None = None):
        return application.reopen_session(session_id, before_turn_id=before_turn_id).to_dict()

    @app.get('/api/v1/sessions/{session_id}/revisions/{revision_id}')
    def revision(session_id: str, revision_id: str):
        return application.revision(session_id, revision_id).to_dict()

    @app.post('/api/v1/sessions/{session_id}/activate')
    def activate_revision(session_id: str, body: ActivateRevision):
        return application.activate_revision(session_id, body.turn_id, body.revision_id,
            expected_generation=body.expected_generation).to_dict()

    @app.get('/api/v1/sessions/{session_id}/revisions/{revision_id}/evidence')
    def evidence(session_id: str, revision_id: str,
                 output_name: str = Query(min_length=1, max_length=256),
                 fields: list[str] | None = Query(default=None, max_length=128),
                 detail_section: str | None = Query(default=None, max_length=128),
                 subject: str | None = Query(default=None, max_length=128),
                 limit: int = Query(default=8, ge=1, le=32),
                 candidate: str | None = Query(default=None, max_length=128),
                 field: str | None = Query(default=None, max_length=256),
                 other_field: str | None = Query(default=None, max_length=256),
                 offset: int = Query(default=0, ge=0),
                 comparison_output_name: str | None = Query(default=None, max_length=256)):
        return application.evidence(session_id, revision_id, output_name,
            fields=None if fields is None else tuple(fields), detail_section=detail_section,
            subject=subject, limit=limit, candidate=candidate, field=field, other_field=other_field,
            offset=offset, comparison_output_name=comparison_output_name).to_dict()

    @app.get('/api/v1/sessions/{session_id}/revisions/{revision_id}/evidence-report')
    def evidence_report(session_id: str, revision_id: str):
        revision = application.revision(session_id, revision_id).to_dict()
        # Group summaries can omit an output to fit the reading-view byte limit.
        # Export every accepted output through its public evidence projection.
        evidence = {group['canonical_output']: group['evidence'] for group in revision['result_groups']
                    if group['evidence'] is not None}
        for output in revision['evidence_outputs']:
            if output not in evidence:
                evidence[output] = application.evidence(session_id, revision_id, output).to_dict()
        if any(record['generation'] is not None and record['generation'] != revision['session_generation']
               for record in evidence.values()):
            raise InteractiveBoundaryError('INTERACTIVE_GENERATION_CONFLICT')
        return JSONResponse({'session_id': session_id, 'revision': revision, 'evidence': evidence},
                            headers={'Content-Disposition': 'attachment; filename="evidence-report.json"',
                                     'Cache-Control': 'private, no-store'})

    @app.get('/api/v1/sessions/{session_id}/revisions/{revision_id}/artifacts')
    def artifacts(session_id: str, revision_id: str):
        return {'artifacts': [a.to_dict() for a in application.artifact_handles(session_id, revision_id)]}

    @app.get('/api/v1/sessions/{session_id}/revisions/{revision_id}/evidence/sequence-image')
    def sequence_image(session_id: str, revision_id: str,
                       output_name: str = Query(min_length=1, max_length=256),
                       view_id: str | None = Query(default=None, max_length=128),
                       alignment: int | None = Query(default=None, ge=1), download: bool = False):
        content = application.sequence_image(session_id, revision_id, output_name, view_id, alignment)
        disposition = 'attachment' if download else 'inline'
        filename = 'attribution-view.png' if alignment is None else f'tomtom-alignment-{alignment}.png'
        return Response(content, media_type='image/png', headers={
            'Content-Disposition': f'{disposition}; filename="{filename}"',
            'Cache-Control': 'private, no-store',
        })

    @app.get('/api/v1/sessions/{session_id}/revisions/{revision_id}/artifacts/{handle}')
    def artifact(session_id: str, revision_id: str, handle: str, download: bool = False):
        content = application.artifact_content(session_id, revision_id, handle)
        return artifact_response(content, download)

    def artifact_response(content, download):
        disposition = 'attachment' if download else 'inline'
        return Response(content=content.data, media_type=content.content_type, headers={
            'Content-Disposition': f'{disposition}; filename="{content.filename}"',
            'X-Artifact-Source-SHA256': content.reference.sha256,
            'X-Artifact-Content-SHA256': content.content_sha256,
            'X-Artifact-Presentation': content.presentation,
        })

    @app.get('/api/v1/sessions/{session_id}/turns/{turn_id}/artifacts')
    def presentation_artifacts(session_id: str, turn_id: str):
        return {'artifacts': [a.to_dict() for a in application.presentation_artifact_handles(session_id, turn_id)]}

    @app.get('/api/v1/sessions/{session_id}/turns/{turn_id}/artifacts/{handle}')
    def presentation_artifact(session_id: str, turn_id: str, handle: str, download: bool = False):
        return artifact_response(application.presentation_artifact_content(session_id, turn_id, handle), download)

    @app.get('/api/v1/sessions/{session_id}/turns/{turn_id}/scientific-artifacts')
    def turn_scientific_artifacts(session_id: str, turn_id: str):
        return {'artifacts': [a.to_dict() for a in
                application.scientific_artifacts_for_turn(session_id, turn_id)]}

    @app.get('/api/v1/sessions/{session_id}/turns/{turn_id}/scientific-artifacts/{handle}')
    def turn_scientific_artifact(session_id: str, turn_id: str, handle: str):
        return _ScientificFileResponse(application.prepare_turn_scientific_artifact(session_id, turn_id, handle))

    @app.get('/api/v1/sessions/{session_id}/revisions/{revision_id}/scientific-artifacts')
    def scientific_artifacts(session_id: str, revision_id: str):
        return {'artifacts': [a.to_dict() for a in
                application.scientific_artifact_handles(session_id, revision_id)]}

    @app.get('/api/v1/sessions/{session_id}/revisions/{revision_id}/scientific-artifacts/{handle}/table')
    def scientific_table(session_id: str, revision_id: str, handle: str,
                         page: int = Query(0, ge=0), column: int = Query(0, ge=0)):
        return application.scientific_table(session_id, revision_id, handle, page, column)

    @app.get('/api/v1/sessions/{session_id}/revisions/{revision_id}/scientific-artifacts/{handle}')
    def scientific_artifact(session_id: str, revision_id: str, handle: str):
        # Preparation completes integrity/privacy validation before HTTP sends
        # headers or bytes. The response never reopens a scientific source path.
        snapshot = application.prepare_scientific_artifact(session_id, revision_id, handle)
        return _ScientificFileResponse(snapshot)

    @app.post('/api/v1/sessions/{session_id}/turns', status_code=202)
    def submit_turn(session_id: str, body: SubmitTurn):
        inputs = {}
        input_set = None
        if body.input_set_id is not None:
            input_set = inputs_by_id.get(body.input_set_id)
            if input_set is None and body.input_set_id.startswith('session-model-'):
                from agent.application.scientific_context import model_choices
                sessions = application._application.sessions
                choice = model_choices(sessions, sessions.load(session_id)).get(body.input_set_id)
                if choice is None:
                    raise InteractiveBoundaryError('INTERACTIVE_INPUT_INVALID')
                _, selection = choice
                selections = body.selected_results
                if selection not in selections:
                    selections = [*selections, selection]
                body = body.model_copy(update=dict(input_set_id=None, selected_results=selections))
            elif input_set is None:
                raise InteractiveBoundaryError('INTERACTIVE_INPUT_INVALID')
        if body.resource_ids is not None:
            if (uploads is None
                    or input_set is not None and any((input_set.h5ad_companion,
                        input_set.fragments_companion, input_set.bam_companion, input_set.fastq_companion))):
                raise InteractiveBoundaryError('INTERACTIVE_INPUT_INVALID')
            inputs = uploads.resources.compose_group(body.resource_ids,
                scientific_inputs=None if input_set is None else input_set.inputs(),
                resource_choice=_input_set_choice(input_set, input_sets), verify_source=False)
        elif body.resource_id is not None:
            if uploads is None:
                raise InteractiveBoundaryError('INTERACTIVE_INPUT_INVALID')
            selected_source = uploads.resources.load(body.resource_id)
            if selected_source.input_type in ('fastq','bam','external_fragments'):
                from agent.application.native_raw_handoff import configured_inputs
                tool = 'run_chromap' if selected_source.input_type == 'fastq' else 'run_snapatac2'
                inputs = uploads.resolve(body.resource_id, scientific_inputs=configured_inputs(input_set,tool),
                    resource_choice=_input_set_choice(input_set,input_sets),verify_source=False)
                workers.submit(session_id,body,inputs)
                return {'session_id':session_id,'turn_id':body.turn_id}
            if (selected_source.input_type != 'h5ad'
                    or input_set is not None and not input_set.h5ad_companion):
                raise InteractiveBoundaryError('INTERACTIVE_INPUT_INVALID')
            companion_inputs = {} if input_set is None else input_set.inputs()
            # Completed retries remain readable even after source bytes disappear.
            # The facade validates bytes itself before each new consumption.
            # Changed operator inputs/pins retain the facade's exact retry
            # conflict behavior; captured scientific work is never replayed.
            inputs = uploads.resolve(body.resource_id, scientific_inputs=companion_inputs,
                resource_choice=_input_set_choice(input_set, input_sets), verify_source=False)
        else:
            if input_set is not None and input_set.fastq_companion:
                raise ResourceAdmissionError('FASTQ_SOURCE_REQUIRED')
            if input_set is not None and input_set.bam_companion:
                raise ResourceAdmissionError('BAM_SOURCE_REQUIRED')
            if input_set is not None and input_set.fragments_companion:
                raise ResourceAdmissionError('FRAGMENTS_SOURCE_REQUIRED')
            if input_set is not None and input_set.h5ad_companion:
                raise InteractiveBoundaryError('INTERACTIVE_INPUT_INVALID')
            if input_set is not None:
                inputs = input_set.inputs()
        workers.submit(session_id, body, inputs)
        return {'session_id': session_id, 'turn_id': body.turn_id}

    @app.get('/api/v1/sessions/{session_id}/turns/{turn_id}')
    @app.get('/api/v1/sessions/{session_id}/turns/{turn_id}/status')
    def turn(session_id: str, turn_id: str):
        return workers.status(session_id, turn_id).to_dict()

    @app.post('/api/v1/sessions/{session_id}/turns/{turn_id}/retry')
    def retry(session_id: str, turn_id: str, body: RetryTurn):
        return workers.retry(session_id, turn_id, body.attempt).to_dict()

    @app.post('/api/v1/sessions/{session_id}/turns/{turn_id}/recover')
    def recover(session_id: str, turn_id: str):
        return application.recover_turn(session_id, turn_id, complete_presentation=True).to_dict()

    @app.post('/api/v1/sessions/{session_id}/turns/{turn_id}/explanation')
    def regenerate_explanation(session_id: str, turn_id: str):
        return application.regenerate_explanation(session_id, turn_id).to_dict()

    @app.post('/api/v1/sessions/{session_id}/turns/{turn_id}/cancel')
    def cancel(session_id: str, turn_id: str):
        application.cancel_turn(session_id, turn_id)
        return application.status(session_id, turn_id).to_dict()

    @app.get('/')
    def index():
        return FileResponse(STATIC_ROOT / 'index.html')

    app.mount('/static', StaticFiles(directory=STATIC_ROOT), name='static')
    return app


__all__ = ['create_app']
