"""User systemd and cgroup v2 resource ownership."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from ._cancellation import cancellation_checkpoint
from ._native_process import NativeExecutionError


@contextmanager
def reserve(memory, cpus):
    runtime = Path('/run/user') / str(os.getuid())
    if not runtime.is_dir() or runtime.stat().st_uid != os.getuid() or not shutil.which('systemd-run'):
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
            'Native execution requires a user systemd manager with cgroup v2 memory control.')
    with tempfile.TemporaryDirectory(prefix='agent-native-', dir=runtime) as temp:
        with _native_reservation(runtime, memory, cpus, work_dir=temp) as reservation:
            yield Path(temp), reservation


def supervise(worker, work, reservation, timeout, record):
    unit = reservation['unit']
    memory, cpus = reservation['memory_bytes'], reservation['cpu_count']
    record.update(unit=unit, mechanism='systemd-user-service/cgroup-v2', swap_bytes=0)
    command = ['systemd-run', '--user', '--quiet', '--service-type=exec',
        '--unit='+unit, '--property=MemoryMax='+str(memory), '--property=MemorySwapMax=0',
        '--property=CPUQuota='+str(100*cpus)+'%', '--property=CPUAccounting=yes',
        '--property=MemoryAccounting=yes', '--property=OOMPolicy=kill',
        '--property=KillMode=control-group', '--property=Restart=no',
        '--property=RuntimeMaxSec='+str(timeout), '--property=TimeoutStopSec=5',
        '--property=RemainAfterExit=yes', *worker]
    started = time.monotonic()
    try:
        # A timed-out launcher may already have created our uniquely reserved unit.
        launch = subprocess.run(command, capture_output=True, text=True, timeout=15)
        if launch.returncode:
            record['launch_diagnostic'] = launch.stderr[-4096:]
            raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
                'The operating system could not establish the native memory boundary.')
        record.update(started=True, started_at=datetime.now(timezone.utc).isoformat())
        while True:
            cancellation_checkpoint()
            info = subprocess.run(['systemctl','--user','show',unit,
                '--property=ActiveState,SubState,Result,ExecMainStatus,ExecMainCode,ControlGroup,InvocationID,MemoryPeak,MemoryCurrent,CPUUsageNSec'],
                capture_output=True, text=True, timeout=10)
            state = dict(line.split('=',1) for line in info.stdout.splitlines() if '=' in line)
            record['systemd'] = state
            for key in ('MemoryCurrent', 'MemoryPeak'):
                if state.get(key, '').isdigit() and int(state[key]) < 2**63:
                    record['observed_memory_peak_bytes'] = max(record.get('observed_memory_peak_bytes', 0), int(state[key]))
            if info.returncode or state.get('ActiveState') in ('failed','inactive'):
                reason = state.get('Result')
                code = 'NATIVE_MEMORY_EXHAUSTED' if reason == 'oom-kill' else 'NATIVE_EXECUTION_TIMEOUT' if reason == 'timeout' else 'NATIVE_EXECUTION_FAILED'
                raise NativeExecutionError(code,
                    'The isolated native task did not complete; see the operator execution diagnostic.')
            if state.get('SubState') == 'exited':
                return
            if time.monotonic()-started > timeout+10:
                raise NativeExecutionError('NATIVE_EXECUTION_TIMEOUT',
                    'The native task exceeded its configured execution time.')
            time.sleep(.1)
    except subprocess.TimeoutExpired as exc:
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
            'The operating-system execution supervisor did not respond within its time bound.') from exc
    finally:
        record['supervised_seconds'] = time.monotonic()-started
        _stop(unit, record)


def _stop(unit, record):
    try:
        journal = subprocess.run(['journalctl','--user',
            '_SYSTEMD_INVOCATION_ID='+record.get('systemd',{}).get('InvocationID','missing'),
            '--no-pager','-n','80','--output=cat'], capture_output=True, text=True, timeout=10)
        record['log_tail'] = journal.stdout[-16384:]
    except Exception as exc:
        record['diagnostic_error'] = str(exc)[:4096]
    try:
        stopped = subprocess.run(['systemctl','--user','stop',unit], capture_output=True, timeout=15)
        if stopped.returncode:
            absent = subprocess.run(['systemctl','--user','show',unit,'--property=LoadState','--value'],
                capture_output=True, text=True, timeout=10)
            if absent.returncode or absent.stdout.strip() != 'not-found':
                raise RuntimeError('systemd could not confirm native task termination')
        record['cleanup'] = 'verified'
    except Exception as exc:
        record.update(cleanup='unconfirmed', cleanup_error=str(exc)[:4096])
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE',
            'The operator must inspect an unconfirmed native task cleanup before further execution.') from exc
    finally:
        try:
            subprocess.run(['systemctl','--user','reset-failed',unit], capture_output=True, timeout=10)
        except Exception as exc:
            record['reset_error'] = str(exc)[:4096]


def worker_boundary(job):
    group = cgroup()
    effective = {key: (group/key).read_text().strip() for key in
                 ('memory.max', 'memory.swap.max', 'memory.oom.group')}
    if (group.name != job['unit'] or effective != {
            'memory.max': str(job['memory_bytes']), 'memory.swap.max': '0', 'memory.oom.group': '1'}
            or str(os.getpid()) not in (group/'cgroup.procs').read_text().split()):
        raise RuntimeError('Kernel native execution boundary is not effective')
    return dict(pid=os.getpid(), cgroup=str(group), effective=effective,
                cpu_max=(group/'cpu.max').read_text().strip() if (group/'cpu.max').is_file() else None)


def cgroup():
    return Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1].lstrip('/')


def resource_limits():
    """Current host and ancestor-cgroup capacity; limits are not measured RSS."""
    info = {k: int(v.split()[0])*1024 for k, v in
            (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())}
    total, available = info['MemTotal'], info['MemAvailable']
    group = cgroup()
    cpu_capacity = len(os.sched_getaffinity(0))
    for path in (group, *group.parents):
        if not path.is_relative_to('/sys/fs/cgroup'):
            break
        if (path/'memory.max').is_file():
            limit = (path/'memory.max').read_text().strip()
            if limit != 'max':
                total = min(total, int(limit))
                available = min(available, max(0, int(limit)-int((path/'memory.current').read_text())))
        if (path/'cpu.max').is_file():
            quota, period = (path/'cpu.max').read_text().split()
            if quota != 'max':
                cpu_capacity = min(cpu_capacity, max(1, int(quota)//int(period)))
    headroom = max(2*1024**3, total//10)
    try:
        budget = min(int(os.environ.get('AGENT_NATIVE_TOTAL_MEMORY_BYTES', total-headroom)), total-headroom)
    except ValueError:
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Invalid aggregate native memory budget.') from None
    if budget <= 0:
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Insufficient host memory after native headroom.')
    return budget, max(0, available-headroom), cpu_capacity


@contextmanager
def _native_reservation(runtime, memory, cpus, *, work_dir):
    """Extend the existing OS slot with conservative cross-process reservations.

    Each live lease holds an OS lock until its cgroup is stopped. Sum of kernel
    MemoryMax limits never exceeds the common budget. A dead supervisor's lease
    is reclaimed only after its entire native cgroup is confirmed stopped.
    No workload queue, retry, or scientific lifecycle is introduced here.
    """
    import fcntl
    import uuid
    root = runtime/'agent-native-reservations'
    root.mkdir(mode=0o700, exist_ok=True)
    if root.is_symlink() or root.stat().st_uid != os.getuid():
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Unsafe native reservation directory.')
    lease = None
    unit = 'agent-native-task-' + uuid.uuid4().hex + '.service'
    path = root/(unit + '.json')
    try:
        while lease is None:
            cancellation_checkpoint()
            with (runtime/'agent-native-task.lock').open('a+b') as gate:
                try:
                    fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    time.sleep(.1)
                    continue
                legacy = subprocess.run(['systemctl','--user','show','agent-native-task.service',
                    '--property=LoadState','--value'], capture_output=True, text=True, timeout=10)
                if legacy.returncode:
                    raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'The user systemd execution manager is unavailable.')
                if legacy.stdout.strip() != 'not-found':
                    raise NativeExecutionError('NATIVE_EXECUTION_BUSY', 'Inspect the legacy native execution unit before further work.')
                budget, available, cpu_capacity = resource_limits()
                if memory > budget or cpus > cpu_capacity:
                    raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Native reservation exceeds safe host capacity.')
                reserved_memory = reserved_cpu = unused_memory = 0
                for old in sorted(root.glob('*.json')):
                    try:
                        stream = old.open('r+b')
                    except FileNotFoundError:
                        continue
                    with stream:
                        try:
                            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            entry = json.load(stream)
                            budget = min(budget, entry['aggregate_memory_bytes'])
                            reserved_memory += entry['memory_bytes']; reserved_cpu += entry['cpu_count']
                            current = subprocess.run(['systemctl','--user','show',entry['unit'],
                                '--property=MemoryCurrent','--value'], capture_output=True, text=True, timeout=10)
                            used = int(current.stdout.strip()) if current.returncode == 0 and current.stdout.strip().isdigit() else 0
                            if used >= 2**63: used = 0
                            unused_memory += max(0, entry['memory_bytes']-used)
                        else:
                            # Lost supervisor: stop the whole subtree, never resume science.
                            # The filename survives even a crash during the JSON write.
                            import re
                            orphan = old.name.removesuffix('.json')
                            if not re.fullmatch(r'agent-native-task-[0-9a-f]{32}\.service', orphan):
                                raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Unknown native reservation identity.')
                            subprocess.run(['systemctl','--user','stop',orphan], capture_output=True, timeout=15)
                            check = subprocess.run(['systemctl','--user','show',orphan,
                                '--property=ActiveState','--value'], capture_output=True, text=True, timeout=10)
                            if check.returncode or check.stdout.strip() not in ('inactive','failed',''):
                                raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Native orphan termination is unconfirmed; reservation retained.')
                            subprocess.run(['systemctl','--user','reset-failed',orphan], capture_output=True, timeout=10)
                            try:
                                stream.seek(0)
                                abandoned = json.load(stream).get('work_dir')
                            except (ValueError, AttributeError):
                                abandoned = None  # Crash during initial lease write, before request creation.
                            if abandoned is not None:
                                work = Path(abandoned)
                                if (work.parent != runtime or not re.fullmatch(r'agent-native-[a-z0-9_]+', work.name)
                                        or work.is_symlink() or work.exists() and work.stat().st_uid != os.getuid()):
                                    raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Unsafe abandoned native bootstrap directory.')
                                if work.is_dir():
                                    request = work/'request.json'
                                    if request.is_file():
                                        try:
                                            job = json.loads(request.read_text())
                                        except ValueError:
                                            job = {}  # Interrupted request write, before launch.
                                        if job and job.get('unit') != orphan:
                                            raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'Abandoned native bootstrap identity changed.')
                                    shutil.rmtree(work)
                            old.unlink(missing_ok=True)
                if reserved_memory+memory <= budget and reserved_cpu+cpus <= cpu_capacity and unused_memory+memory <= available:
                    lease = path.open('x+b')
                    os.chmod(path, 0o600)
                    fcntl.flock(lease, fcntl.LOCK_EX)
                    reservation = dict(unit=unit, memory_bytes=memory, cpu_count=cpus, work_dir=str(work_dir),
                        aggregate_memory_bytes=budget, reserved_memory_bytes=reserved_memory+memory,
                        reserved_cpu_count=reserved_cpu+cpus, host_headroom_policy='max(2 GiB, 10% effective memory)')
                    lease.write(json.dumps(reservation).encode()); lease.flush(); os.fsync(lease.fileno())
            if lease is None:
                time.sleep(.1)
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise NativeExecutionError('NATIVE_EXECUTION_UNAVAILABLE', 'The native resource manager did not respond.') from exc
    else:
        yield reservation
    finally:
        if lease is not None:
            # call() stops its unit before leaving. On unconfirmed cleanup leave
            # the unlocked record for the next admission's orphan-stop check.
            try:
                check = subprocess.run(['systemctl','--user','show',unit,'--property=ActiveState','--value'],
                                       capture_output=True, text=True, timeout=10)
                if check.returncode == 0 and check.stdout.strip() in ('inactive','failed',''):
                    path.unlink(missing_ok=True)
            finally:
                lease.close()
