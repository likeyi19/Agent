"""Local Linux watchdog for an externally provisioned compute instance."""
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import select
import shutil
import signal
import subprocess
import sys
import time

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.tools._cancellation import cancellation_checkpoint
from agent.tools._native_process import (
    MAX_RESPONSE_BYTES, NativeExecutionError, clean_stages, write_diagnostic,
)

_MECHANISM = 'linux-child-subreaper/procfs'
_CLEANUP_SECONDS = 5
_CHILDREN = Path('/proc/thread-self/children')


def _unescape(path):
    return Path(re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), path))


def _controller_paths(groups):
    """Find mounts that expose this process's membership, including bind mounts."""
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        mount, fs = line.split(' - ', 1)
        kind, _, options = fs.split()
        if kind == 'cgroup2':
            controllers = {'': ('memory.max', 'cpu.max')}
        elif kind == 'cgroup':
            controllers = {'memory': ('memory.limit_in_bytes',),
                           'cpu': ('cpu.cfs_quota_us', 'cpu.cfs_period_us')}
        else:
            continue
        root, target = map(_unescape, mount.split()[3:5])
        for controller, files in controllers.items():
            membership = next((path for names, path in groups.items() if controller in names.split(',')), None)
            if membership is None or (controller and controller not in options.split(',')):
                continue
            group = Path(membership)
            if '..' in group.parts:
                continue
            # A cgroup namespace may report '/' while mountinfo exposes a subtree.
            relative = group.relative_to(root) if group.is_relative_to(root) else group.relative_to('/')
            leaf = target / relative
            try:
                if str(os.getpid()) not in (leaf/'cgroup.procs').read_text().split():
                    continue
            except OSError:
                continue
            for path in (leaf, *leaf.parents):
                if not path.is_relative_to(target):
                    break
                yield kind, path, files


def platform_limits():
    """Observe accessible limits without interpreting visible host RAM as allocation."""
    evidence = {}
    memory = {}
    cpu = {}
    affinity = len(os.sched_getaffinity(0))
    memberships = {}
    try:
        memberships = dict(line.split(':', 2)[1:] for line in Path('/proc/self/cgroup').read_text().splitlines())
        for kind, path, files in _controller_paths(memberships):
            values = {}
            for name in files:
                try:
                    values[name] = (path/name).read_text().strip()
                except OSError:
                    continue
            if not values:
                continue
            evidence.setdefault(str(path), {}).update(values)
            if kind == 'cgroup2':
                limit = values.get('memory.max', 'max')
                quota, period = values.get('cpu.max', 'max 1').split()
            else:
                limit = values.get('memory.limit_in_bytes', 'max')
                if limit.isdigit() and int(limit) >= 2**60:  # v1 unlimited sentinel
                    limit = 'max'
                quota = values.get('cpu.cfs_quota_us', 'max')
                period = values.get('cpu.cfs_period_us', '0')
            if limit.isdigit():
                memory[str(path)] = int(limit)
            if quota.isdigit() and int(period) > 0:
                cpu[str(path)] = int(quota) / int(period)
    except (OSError, ValueError):
        pass
    return dict(cpu_affinity_count=affinity, cpu_capacity=max(1, min(affinity, int(min(cpu.values(), default=affinity)))),
        observed_cgroup_memory_bytes=min(memory.values(), default=None),
        observed_cgroup_cpu_quota=min(cpu.values(), default=None), accessible_cgroup_controls=evidence,
        cgroup_memberships=memberships,
        limitation='Only visible cgroup controls are observed. Platform limits may be inaccessible.')


def memory_budget():
    value = os.environ.get('AGENT_NATIVE_TOTAL_MEMORY_BYTES')
    if value is None:
        return None
    try:
        budget = int(value)
        if budget > 0:
            return budget
    except ValueError:
        pass
    raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Invalid aggregate native memory budget.')


def _instance_root():
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    namespaces = [os.stat('/proc/self/ns/' + kind).st_ino for kind in ('pid', 'mnt')]
    root = Path('/tmp') / '-'.join(map(str, ('agent-native-managed', os.getuid(), boot, *namespaces)))
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o777 != 0o700:
        raise OSError('Unsafe managed execution directory')
    return root


@contextmanager
def reserve(memory, cpus, platform):
    budget = memory_budget()
    if budget is not None and memory > budget:
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
            'The native task memory declaration exceeds the operator aggregate budget.')
    try:
        root = _instance_root()
        fd = os.open(root/'lock', os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
            'The managed backend requires a private, writable instance runtime in /tmp and Linux procfs.') from exc
    with os.fdopen(fd, 'rb') as lock:
        while True:
            cancellation_checkpoint()
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(.1)
        cancellation_checkpoint()
        work = root/'active'
        _reclaim(work)
        work.mkdir(mode=0o700)
        try:
            yield work, dict(lock_fd=fd, max_active=1, memory_bytes=memory, aggregate_memory_bytes=budget,
                cpu_count=cpus, platform=platform, instance_runtime=str(root),
                memory_policy='operator declarations; external platform owns hard isolation')
        finally:
            # The watchdog holds the same flock until exit. If its status is
            # unknown, the durable ownership marker blocks the next admission.
            if not (work/'owned.json').exists() or _status(work).get('cleanup') == 'verified':
                shutil.rmtree(work)


def save_recovery(work, record, root, before, diagnostic):
    record.update(mechanism=_MECHANISM, task_memory_enforced=False, task_cpu_quota_enforced=False)
    write_diagnostic(work/'recovery.json', dict(record=record, root=root, before=before, diagnostic=diagnostic))


def _status(work):
    try:
        return json.loads((work/'watchdog.json').read_text())
    except (OSError, ValueError):
        return {}


def _reclaim(work):
    if not work.exists():
        return
    if (work/'owned.json').exists():
        status = _status(work)
        if status.get('cleanup') != 'verified':
            raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
                f'Managed native cleanup is unconfirmed. Inspect {work} and recycle the isolated instance.')
        saved = json.loads((work/'recovery.json').read_text())
        clean_stages(saved['root'], saved['before'])
        record = saved['record']
        diagnostic = saved['diagnostic']
        if diagnostic is not None:
            try:
                previous = json.loads(Path(diagnostic).read_text())
            except (OSError, ValueError):
                previous = {}
            if not (previous.get('completed') or 'supervisor_error' in previous):
                _observe(work, status, record)
                record['web_supervision'] = 'interrupted'
                write_diagnostic(diagnostic, record)
    shutil.rmtree(work)


def _observe(work, status, record):
    record.update(status)
    for name, key in (('owned.json', 'watchdog_identity'), ('membership.json', 'membership')):
        try:
            record[key] = json.loads((work/name).read_text())
        except (OSError, ValueError):
            pass
    try:
        with (work/'worker.log').open('rb') as log:
            log.seek(max(0, os.fstat(log.fileno()).st_size - 16384))
            record['log_tail'] = log.read(16384).decode(errors='replace')
    except OSError:
        pass


def supervise(worker, work, reservation, timeout, record):
    fd = reservation['lock_fd']
    deadline = time.monotonic()+timeout
    command = [sys.executable, '-B', '-I', str(Path(__file__).resolve()), str(os.getpid()),
               str(fd), str(deadline), *worker]
    try:
        with (work/'worker.log').open('wb') as log:
            monitor = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=log,
                                       start_new_session=True, pass_fds=(fd,))
    except OSError as exc:
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Could not launch the managed native watchdog.') from exc
    try:
        while monitor.poll() is None:
            cancellation_checkpoint()
            if time.monotonic() > deadline + _CLEANUP_SECONDS:
                raise NativeExecutionError('NATIVE_EXECUTION_TIMEOUT',
                    'The managed watchdog did not return within the native task time bound.')
            time.sleep(.05)
    finally:
        monitor.stdin.close()  # Explicit cancellation or exception interrupts the watchdog.
        try:
            monitor.wait(timeout=_CLEANUP_SECONDS+2)
        except subprocess.TimeoutExpired:
            # Killing the watchdog here would destroy its descendant ownership.
            record['cleanup'] = 'unconfirmed'
            raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
                f'Managed native watchdog termination is unconfirmed. Inspect {work}.') from None
        finally:
            status = _status(work)
            _observe(work, status, record)
        if status.get('cleanup') != 'verified':
            record['cleanup'] = 'unconfirmed' if (work/'owned.json').exists() else 'not_started'
            raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
                f'Managed native containment or cleanup could not be verified. Inspect {work}.')
    outcome = status['termination']
    if outcome == 'timeout':
        raise NativeExecutionError('NATIVE_EXECUTION_TIMEOUT', 'The native task exceeded its configured execution time.')
    if outcome == 'launch_failed':
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
            'The managed watchdog could not establish Linux descendant supervision or launch the worker.')
    if outcome == 'interrupted':
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Managed native execution was interrupted.')
    if outcome != 'exited' or status['worker_exit_code'] != 0 or monitor.returncode != 0:
        raise NativeExecutionError('NATIVE_EXECUTION_FAILED',
            'The managed native worker exited unexpectedly; see the operator execution diagnostic.')


def _prctl(option, value):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(option, value, 0, 0, 0):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _process_identity():
    stat = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=os.getpid(), start_ticks=int(stat[19]), session=os.getsid(0),
                pid_namespace=os.stat('/proc/self/ns/pid').st_ino)


def worker_boundary(watchdog):
    _prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    if os.getppid() != watchdog or os.getsid(0) != os.getpid():
        raise RuntimeError('Managed native worker has no verified watchdog or independent session')
    return dict(**_process_identity(), watchdog_pid=watchdog, mechanism=_MECHANISM,
                platform=platform_limits(), effective_task_memory_bytes=None, effective_task_cpu_quota=None)


def _reap(status, worker_pid):
    for _ in range(128):
        try:
            pid, state, usage = os.wait4(-1, os.WNOHANG)
        except ChildProcessError:
            return True  # Kernel confirms no children, including adopted descendants.
        if pid == 0:
            return False
        status['observed_max_reaped_process_rss_kib'] = max(
            usage.ru_maxrss, status.get('observed_max_reaped_process_rss_kib', 0))
        if pid == worker_pid:
            status['worker_exit_code'] = os.waitstatus_to_exitcode(state)
    return False


def _terminate(status, worker_pid):
    start = time.monotonic()
    signalled = set()
    while not _reap(status, worker_pid):
        elapsed = time.monotonic() - start
        if elapsed >= _CLEANUP_SECONDS:
            raise RuntimeError('Owned native descendants have not exited')
        sig = signal.SIGTERM if elapsed < .5 else signal.SIGKILL
        # The watchdog has one thread and never reaps between this snapshot and
        # signalling. A child that exits remains a zombie with the same PID.
        for text in _CHILDREN.read_text().split():
            pid = int(text)
            try:
                os.kill(pid, sig)
                signalled.add(pid)
            except ProcessLookupError:
                pass
        time.sleep(.05)
    status['signalled_processes'] = len(signalled)


def _watch(parent, lock_fd, deadline, worker):
    os.set_inheritable(lock_fd, False)
    work = Path(worker[-1]).parent
    started = time.monotonic()
    status = dict(started=False, termination='launch_failed')
    child = None
    stopping = False

    def interrupt(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)  # Preserve waitable exits and PID ownership.
    control = select.poll()
    control.register(0, select.POLLIN | select.POLLHUP)
    try:
        _prctl(36, 1)  # PR_SET_CHILD_SUBREAPER
        _CHILDREN.read_text()
        # Publish the ownership marker before any worker can be launched.
        write_diagnostic(work/'owned.json', _process_identity())
        if stopping or os.getppid() != parent or control.poll(0):
            status['termination'] = 'interrupted'
        elif time.monotonic() >= deadline:
            status['termination'] = 'timeout'
        else:
            child = subprocess.Popen([*worker, str(os.getpid())], stdin=subprocess.DEVNULL, start_new_session=True)
            status.update(started=True, started_at=datetime.now(timezone.utc).isoformat(), worker_pid=child.pid)
            while True:
                if stopping or os.getppid() != parent or control.poll(0):
                    status['termination'] = 'interrupted'
                    break
                if time.monotonic() >= deadline:
                    status['termination'] = 'timeout'
                    break
                _reap(status, child.pid)
                if 'worker_exit_code' in status:
                    status['termination'] = 'exited'
                    break
                control.poll(50)
    except Exception as exc:
        status['watchdog_error'] = str(exc)[:4096]
    finally:
        try:
            _terminate(status, None if child is None else child.pid)
            status['cleanup'] = 'verified'
        except Exception as exc:
            status.update(cleanup='unconfirmed', cleanup_error=str(exc)[:4096])
        if child is not None:
            child.returncode = status.get('worker_exit_code')
        status['supervised_seconds'] = time.monotonic()-started
        status['response_completed'] = (
            status['cleanup'] == 'verified' and status['termination'] == 'exited'
            and status.get('worker_exit_code') == 0 and (work/'response-complete').is_file()
            and 0 < (work/'response.json').stat().st_size <= MAX_RESPONSE_BYTES)
        write_diagnostic(work/'watchdog.json', status)
        if status['cleanup'] == 'verified':
            (work/'request.json').unlink(missing_ok=True)
        if status['response_completed']:
            # Preserve the existing exact-receipt recovery window even if Web
            # dies before collecting the already completed worker response.
            saved = json.loads((work/'recovery.json').read_text())
            record = saved['record']
            _observe(work, status, record)
            write_diagnostic(saved['diagnostic'], record)


if __name__ == '__main__':
    _watch(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4:])
