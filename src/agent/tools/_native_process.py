"""Bounded subprocess waiting for repository-controlled native scientific calls."""
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from ._cancellation import cancellation_checkpoint


def run(command, log_path, *, environment, timeout=7200, cwd=None, stdout_path=None):
    """No shell or user code; callers own fixed command construction and semantics."""
    options = dict(environment=environment, timeout=timeout,
                   cwd=None if cwd is None else str(cwd),
                   stdout_path=None if stdout_path is None else str(stdout_path))
    return call('command', dict(command=list(map(str, command)), log_path=str(log_path), **options),
        lambda: _run(command, log_path, **options))


def _run(command, log_path, *, environment, timeout, cwd=None, stdout_path=None):
    from contextlib import ExitStack
    start = time.monotonic()
    with ExitStack() as stack:
        log = stack.enter_context(open(log_path, 'wb'))
        stdout = stack.enter_context(open(stdout_path, 'wb')) if stdout_path is not None else log
        process = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
            stdout=stdout, stderr=log, cwd=cwd, start_new_session=True)
        try:
            while True:
                cancellation_checkpoint()
                if time.monotonic() - start > timeout:
                    raise TimeoutError('Native scientific call exceeded its execution time bound')
                try:
                    return process.wait(timeout=.2)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait()


def r_environment():
    environment = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
        R_ENVIRON_USER='/dev/null', R_PROFILE_USER='/dev/null')
    for key in ('R_LIBS_USER', 'R_LIBS', 'R_LIBS_SITE'):
        environment.pop(key, None)
    return environment


_CONTROLLED = ContextVar('controlled_native_worker', default=False)
MAX_RESPONSE_BYTES = 64 * 1024**2


class NativeExecutionError(RuntimeError):
    def __init__(self, code, message, *, public_diagnostic=None):
        self.code = code
        self.public_diagnostic = public_diagnostic
        super().__init__(message)


class NativeWorkerError(Exception):
    def __init__(self, error):
        self.error = error
        super().__init__(error['message'])


def worker_environment():
    """Carry the operation's configured library across the process boundary."""
    from agent.application.shared_resources import current_scientific_library
    environment = dict(os.environ)
    if "PYTORCH_ALLOC_CONF" not in environment:
        environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    library = current_scientific_library()
    if library is not None:
        environment['AGENT_SCIENTIFIC_RESOURCE_ROOT'] = str(library.root)
    return environment


def native_cpu_count(platform=None):
    if execution_backend() == 'managed':
        from ._native_managed import platform_limits
        if platform is None:
            platform = platform_limits()
        available = platform['cpu_capacity']
    else:
        available = _resource_limits()[2]
    try:
        count = int(os.environ.get('AGENT_NATIVE_CPU_COUNT', min(4, available)))
        if not 1 <= count <= available:
            raise ValueError()
        return count
    except ValueError:
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Invalid native CPU reservation.') from None


def bounded_environment(environment, cpus):
    return dict(environment, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                NUMBA_NUM_THREADS=str(cpus), RAYON_NUM_THREADS=str(cpus), POLARS_MAX_THREADS=str(cpus))


def execution_backend():
    name = os.environ.get('AGENT_NATIVE_EXECUTION_BACKEND', 'systemd')
    if name not in ('systemd', 'managed'):
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
            'AGENT_NATIVE_EXECUTION_BACKEND must be systemd or managed.')
    if sys.platform != 'linux':
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
            'The selected native execution backend requires Linux.')
    return name


def _resource_limits():
    from ._native_systemd import resource_limits
    return resource_limits()


def _memory_budget():
    try:
        memory = int(os.environ['AGENT_NATIVE_MEMORY_BYTES'])
        if memory > 0:
            return memory
    except (KeyError, ValueError):
        pass
    raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
        'A positive AGENT_NATIVE_MEMORY_BYTES is required.')


def resource_capacity():
    """Concurrency available to existing branch execution owners."""
    memory = _memory_budget()
    if execution_backend() == 'managed':
        from ._native_managed import memory_budget
        memory_budget()
        native_cpu_count()
        return 1
    budget, available, cpus = _resource_limits()
    return max(1, min(budget//memory, available//memory, cpus//native_cpu_count()))


_STAGE_PREFIXES = ('.matrix-attempt-', '.native-matrix-', '.native-snapatac2-',
                   '.chromvar-', '.chromvar-function-', '.cicero-cds-', '.msbio-',
                   '.invocation-', '.epizoo-seq-', '.go-enrichment-', '.gwas-enrichment-')


def _output_stage(arguments):
    root_value = arguments.get('values', arguments.get('arguments', {})).get('output_dir')
    if not root_value:
        return None, []
    root = Path(root_value).absolute()
    return str(root), [p.name for p in root.iterdir()] if root.exists() else []


def clean_stages(root, before):
    if root is None:
        return
    root = Path(root)
    if root.is_dir() and not root.is_symlink():
        for path in root.iterdir():
            if (path.name.startswith(_STAGE_PREFIXES) and path.name not in before
                    and path.is_dir() and not path.is_symlink()):
                shutil.rmtree(path)


def write_diagnostic(path, record):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(record, stream, indent=2)
            stream.write('\n')
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _output_diagnostic(root):
    path = Path(root).absolute()
    return path.with_name('.' + path.name + '-execution.json')


def require_recoverable_execution(root, identity):
    """An in-flight managed attempt must cross its operational cleanup boundary."""
    if root is None:
        return
    try:
        with _output_diagnostic(root).open() as stream:
            record = json.load(stream)
    except FileNotFoundError:
        return  # Historical publications and owners outside the managed worker.
    if (record.get('backend') == 'managed' and record.get('execution_identity') == identity
            and (record.get('response_completed') is not True or record.get('cleanup') != 'verified')):
        raise NativeExecutionError('NATIVE_EXECUTION_FAILED',
            'The managed native attempt has no confirmed completion and cleanup.')

def call(operation, arguments, local):
    """Run an existing scientific owner with the operator's selected backend."""
    if _CONTROLLED.get():
        return local()

    from agent.tools.data.authority_context import current, snapshot_worker_context, restore_worker_context
    from agent.orchestration.prior_outputs import merge_context, _STORE
    from ._cancellation import _files
    from .training_progress import current as training_attempt

    backend = execution_backend()
    memory = _memory_budget()
    try:
        timeout = float(os.environ.get('AGENT_NATIVE_TIMEOUT_SECONDS', '7200'))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError()
    except ValueError:
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
            'The operator must configure a positive finite native timeout.') from None
    platform = None
    if backend == 'managed':
        from . import _native_managed as supervisor
        platform = supervisor.platform_limits()
        cpus = native_cpu_count(platform)
        admission = supervisor.reserve(memory, cpus, platform)
    else:
        from . import _native_systemd as supervisor
        try:
            cpus = native_cpu_count()
        except (OSError, IndexError, ValueError) as exc:
            raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
                'The systemd backend could not read Linux cgroup v2 capacity.') from exc
        admission = supervisor.reserve(memory, cpus)

    context = current()
    queued = time.monotonic()
    with admission as (work, reservation):
        root, before = _output_stage(arguments)
        diagnostic = (str(_output_diagnostic(root)) if root is not None
                      else str(Path(arguments['log_path'] + '.execution.json').absolute()) if operation == 'command'
                      else None)
        request = work/'request.json'
        payload = dict(operation=operation, arguments=arguments, memory_bytes=memory, backend=backend,
            cpu_count=cpus, training_attempt=training_attempt(), context=snapshot_worker_context(context),
            environment=bounded_environment(worker_environment(), cpus),
            cancellation_files=_files.get(), store_root=None if _STORE.get() is None else str(_STORE.get().root))
        if operation == 'command':
            payload['arguments'] = dict(arguments, environment=bounded_environment(arguments['environment'], cpus))
        if backend == 'systemd':
            payload['unit'] = reservation['unit']
        record = dict(operation=operation, memory_bytes=memory, backend=backend, timeout_seconds=timeout,
            started=False, execution_identity=arguments.get('execution_identity'), reservation={key: value for key, value in reservation.items() if key != 'lock_fd'}, admission_seconds=time.monotonic()-queued)
        if backend == 'managed':
            supervisor.save_recovery(work, record, root, before, diagnostic)
            # Before launch, fence in-flight recovery of any manifest the worker
            # may write before the shared response and cleanup checks finish.
            write_diagnostic(diagnostic, record)
        try:
            descriptor = os.open(request, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, 'w') as stream:
                json.dump(payload, stream, allow_nan=False)
            worker = [sys.executable, '-B', '-I', str(Path(__file__).with_name('_native_worker.py')), str(request)]
            supervisor.supervise(worker, work, reservation, timeout, record)
            cancellation_checkpoint()
            result, worker_context = _read_response(work, record)
            if context is not None:
                context.validate_anchors()
                merge_context(context, restore_worker_context(worker_context))
            record.update(completed=True, finished_at=datetime.now(timezone.utc).isoformat())
            return result
        except BaseException as exc:
            if backend == 'managed' and isinstance(exc, Exception):
                record['response_completed'] = False
            record['supervisor_error'] = dict(type=type(exc).__name__, message=str(exc)[:4096])
            raise
        finally:
            membership = work/'membership.json'
            if membership.is_file():
                try:
                    record['membership'] = json.loads(membership.read_text())
                except (OSError, ValueError) as exc:
                    record['diagnostic_error'] = str(exc)[:4096]
            if record.get('cleanup') == 'verified':
                clean_stages(root, before)
            write_diagnostic(diagnostic, record)


def _read_response(work, record):
    path = work/'response.json'
    try:
        with path.open('rb') as stream:
            data = stream.read(MAX_RESPONSE_BYTES+1)
        if len(data) > MAX_RESPONSE_BYTES:
            raise ValueError()
        response = json.loads(data)
    except (OSError, ValueError) as exc:
        raise NativeExecutionError('NATIVE_EXECUTION_FAILED',
            'The native task returned no bounded execution response.') from exc
    record['worker_resource_usage'] = response.get('resource_usage')
    if 'error' not in response:
        return response['result'], response['context']
    error = record['worker_error'] = response['error']
    if error['type'] == 'MemoryError':
        raise NativeExecutionError('NATIVE_MEMORY_EXHAUSTED', 'The native worker reported allocation failure.')
    if error['type'] == 'TimeoutError':
        raise NativeExecutionError('NATIVE_EXECUTION_TIMEOUT', 'The native subprocess exceeded its configured execution time.')
    if error['type'] == 'OptimalTransportError':
        raise NativeExecutionError('EXACT_OT_FAILED', error['message'])
    if error['type'] == 'NativeExecutionError':
        raise NativeExecutionError(error['code'], error['message'],
                                   public_diagnostic=error.get('public_diagnostic'))
    if error['type'] == 'CalledProcessError':
        raise NativeExecutionError('NATIVE_EXECUTION_FAILED', 'The native subprocess failed; its diagnostic is retained.')
    if error['type'] == 'AuthorityError':
        from agent.schemas.verification_authority import AuthorityError
        raise AuthorityError(error['message'])
    if error['type'] == 'NativeInvocationError':
        from agent.tools.analysis.native_matrix import NativeInvocationError
        raise NativeInvocationError(error['message'], code=error['code'])
    safe = {'ValueError': ValueError, 'FileNotFoundError': FileNotFoundError,
            'FileExistsError': FileExistsError, 'ImportError': ImportError,
            'ModuleNotFoundError': ModuleNotFoundError, 'RuntimeError': RuntimeError}
    if error['type'] in safe:
        raise safe[error['type']](error['message'])
    raise NativeWorkerError(error)
