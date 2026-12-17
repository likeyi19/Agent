"""Opt-in Linux qualification with real workers and descendants."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

from agent.tools import _native_managed as managed
from agent.tools import _native_process as native
from agent.tools._cancellation import cancellation_scope, ToolWorkCancelled


pytestmark = pytest.mark.skipif(os.environ.get('AGENT_TEST_MANAGED') != '1',
                               reason='Opt-in managed Linux process qualification')


@pytest.fixture(autouse=True)
def configuration(monkeypatch):
    monkeypatch.setenv('AGENT_NATIVE_EXECUTION_BACKEND', 'managed')
    monkeypatch.setenv('AGENT_NATIVE_MEMORY_BYTES', str(2 * 1024**3))
    monkeypatch.setenv('AGENT_NATIVE_TOTAL_MEMORY_BYTES', str(3 * 1024**3))
    monkeypatch.setenv('AGENT_NATIVE_TIMEOUT_SECONDS', '45')


def execute(path, code):
    return native.run([sys.executable, '-c', code], path, environment=dict(os.environ))


def diagnostic(log):
    return json.loads(log.with_suffix('.log.execution.json').read_text())


@pytest.mark.parametrize('interpreter', ['missing', 'not_executable', 'incompatible'])
def test_scientific_dependency_failure_keeps_verified_cleanup(tmp_path, monkeypatch, interpreter):
    import anndata as ad
    import numpy as np
    from agent.locales import localized_public_error
    from agent.orchestration import build_default_tool_registry
    from agent.tools.analysis.native_matrix import EPISCANPY

    source = tmp_path / 'input.h5ad'
    ad.AnnData(X=np.zeros((4, 2), dtype=np.float32)).write_h5ad(source)
    executable = tmp_path / 'isolated-python'
    if interpreter == 'not_executable':
        executable.touch(mode=0o600)
    elif interpreter == 'incompatible':
        import venv
        venv.create(tmp_path / 'empty-runtime', with_pip=False, symlinks=True)
        executable = tmp_path / 'empty-runtime/bin/python'
    monkeypatch.setenv('AGENT_EPISCANPY_PYTHON', str(executable))
    with pytest.raises(native.NativeExecutionError) as failure:
        EPISCANPY.invoke(str(source), str(tmp_path / 'neighbors'), 'pp.neighbors', use_rep='X')
    record = json.loads((tmp_path / '.neighbors-execution.json').read_text())
    assert record['started'] and record['cleanup'] == 'verified' and not record['response_completed']
    assert record['worker_error']['code'] == 'NATIVE_SCIENTIFIC_RUNTIME_UNAVAILABLE'
    error = build_default_tool_registry().classify_exception('run_episcanpy', failure.value)
    assert error.category.value == 'ENVIRONMENT_ERROR' and not error.recoverable
    assert 'episcanpy 0.4.0' in error.message and str(executable) not in error.message
    assert '隔离科学运行环境 episcanpy 0.4.0' in localized_public_error('zh-CN', error.code, error.message)


def await_condition(condition, seconds=30):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() >= deadline:
            pytest.fail('Expected condition was not reached')
        time.sleep(.05)


def launch(log, code, *, runtime=None, timeout=None):
    environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / 'src'))
    if timeout is not None:
        environment['AGENT_NATIVE_TIMEOUT_SECONDS'] = str(timeout)
    patch = (f'from agent.tools import _native_managed\n_native_managed._instance_root=lambda: Path({str(runtime)!r})\n'
             if runtime is not None else '')
    return subprocess.Popen([sys.executable, '-c',
        'import os, sys\nfrom pathlib import Path\nfrom agent.tools._native_process import run\n' + patch +
        f'assert run([sys.executable, "-c", {code!r}], Path({str(log)!r}), environment=dict(os.environ)) == 0'],
        env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def process_alive(pid):
    try:
        state = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0]
        return state != 'Z'
    except FileNotFoundError:
        return False


def descendant_tree(root):
    leaf = f"""import os, signal, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path({str(root/'leaf')!r}).write_text(str(os.getpid()))
time.sleep(120)
"""
    intermediary = f"""import subprocess, sys
subprocess.Popen([sys.executable, '-c', {leaf!r}], start_new_session=True)
"""
    return f"""import os, signal, subprocess, sys, time
from pathlib import Path
subprocess.run([sys.executable, '-c', {intermediary!r}], start_new_session=True, check=True)
Path({str(root/'command')!r}).write_text(str(os.getpid()))
while not Path({str(root/'leaf')!r}).exists():
    time.sleep(.02)
"""


def test_real_worker_and_platform_diagnostics(tmp_path, monkeypatch):
    log = tmp_path/'native.log'
    monkeypatch.setenv('AGENT_PNE_TEST_SECRET', 'pne-artificial-secret')
    assert native.resource_capacity() == 1
    assert execute(log, 'import os; assert os.environ["AGENT_PNE_TEST_SECRET"]; print("native work")') == 0
    record = diagnostic(log)
    assert record['backend'] == 'managed' and record['completed']
    assert record['mechanism'] == 'linux-child-subreaper/procfs'
    assert record['termination'] == 'exited' and record['cleanup'] == 'verified'
    assert record['membership']['pid'] == record['worker_pid']
    assert record['membership']['watchdog_pid'] == record['watchdog_identity']['pid']
    assert record['membership']['effective_task_memory_bytes'] is None
    assert record['reservation']['aggregate_memory_bytes'] == 3 * 1024**3
    assert record['worker_resource_usage']['worker']['max_rss_kib'] > 0
    assert 'pne-artificial-secret' not in json.dumps(record) + log.read_text()
    assert not (Path(record['reservation']['instance_runtime'])/'active').exists()
    if os.environ.get('AGENT_TEST_MANAGED_NO_CONTROLLERS') == '1':
        import shutil
        assert shutil.which('systemd-run') is None and shutil.which('systemctl') is None
        assert not any(Path('/sys/fs/cgroup').iterdir())
        assert not (Path('/run/user')/str(os.getuid())).exists()
        assert record['membership']['platform']['observed_cgroup_memory_bytes'] is None
        assert record['membership']['platform']['accessible_cgroup_controls'] == {}


def test_unavailable_selection_does_not_fall_back(tmp_path, monkeypatch):
    log = tmp_path/'native.log'
    monkeypatch.setenv('AGENT_NATIVE_EXECUTION_BACKEND', 'other')
    with pytest.raises(native.NativeExecutionError, match='systemd or managed'):
        execute(log, 'raise AssertionError')
    assert not log.exists()
    if os.environ.get('AGENT_TEST_MANAGED_NO_CONTROLLERS') == '1':
        monkeypatch.delenv('AGENT_NATIVE_EXECUTION_BACKEND')
        with pytest.raises(native.NativeExecutionError, match='systemd'):
            execute(log, 'raise AssertionError')
        assert not log.exists()


def test_worker_scientific_exception(tmp_path):
    with pytest.raises(FileNotFoundError):
        native.call('annotation_observe', dict(path=str(tmp_path/'missing.h5ad'), sha256='a'*64),
                    lambda: pytest.fail('Managed work ran in the caller'))


@pytest.mark.parametrize('outcome', ['exit', 'timeout', 'cancel', 'worker_killed'])
def test_real_descendant_cleanup(tmp_path, monkeypatch, outcome):
    log = tmp_path/'native.log'
    code = descendant_tree(tmp_path)
    if outcome == 'exit':
        assert execute(log, code) == 0
    else:
        if outcome == 'timeout':
            monkeypatch.setenv('AGENT_NATIVE_TIMEOUT_SECONDS', '10')
        if outcome == 'worker_killed':
            code += '\nos.kill(os.getppid(), signal.SIGKILL)\n'
        code += '\ntime.sleep(120)\n'
        with cancellation_scope(lambda: outcome == 'cancel' and (tmp_path/'leaf').exists()):
            with pytest.raises(ToolWorkCancelled if outcome == 'cancel' else native.NativeExecutionError) as exc:
                execute(log, code)
        if outcome != 'cancel':
            assert exc.value.code == ('NATIVE_EXECUTION_TIMEOUT' if outcome == 'timeout' else 'NATIVE_EXECUTION_FAILED')
    for name in ('command', 'leaf'):
        assert not process_alive(int((tmp_path/name).read_text()))
    record = diagnostic(log)
    assert record['cleanup'] == 'verified' and record['signalled_processes'] >= 1
    assert bool(record.get('completed')) == (outcome == 'exit')


@pytest.mark.parametrize('interrupt', ['kill', 'stop'])
def test_web_interruption_cleans_orphan_without_retry(tmp_path, interrupt):
    log = tmp_path/'abandoned.log'
    web = launch(log, descendant_tree(tmp_path) + '\ntime.sleep(120)\n', timeout=10)
    try:
        await_condition(lambda: (tmp_path/'leaf').exists() and (tmp_path/'command').exists())
        if interrupt == 'kill':
            web.kill()
            web.wait(timeout=10)
        else:
            web.send_signal(signal.SIGSTOP)
        # Check cleanup before a new Agent process can attempt orphan recovery.
        leaf = int((tmp_path/'leaf').read_text())
        command = int((tmp_path/'command').read_text())
        await_condition(lambda: not process_alive(leaf) and not process_alive(command), seconds=13)
    finally:
        if web.poll() is None:
            web.kill()
            web.wait(timeout=10)
    assert execute(tmp_path/'fresh.log', 'print("explicit fresh call")') == 0
    record = diagnostic(log)
    assert record['web_supervision'] == 'interrupted' and record['cleanup'] == 'verified'
    assert record['termination'] == ('interrupted' if interrupt == 'kill' else 'timeout')
    assert not record.get('completed')


def test_dead_watchdog_blocks_fresh_work_on_unconfirmed_cleanup(tmp_path, monkeypatch):
    runtime = tmp_path/'runtime'
    runtime.mkdir(mode=0o700)
    monkeypatch.setattr(managed, '_instance_root', lambda: runtime)
    log = tmp_path/'abandoned.log'
    web = launch(log, descendant_tree(tmp_path) + '\ntime.sleep(120)\n', runtime=runtime)
    try:
        await_condition(lambda: (tmp_path/'leaf').exists() and (tmp_path/'command').exists())
        watch = json.loads((runtime/'active'/'owned.json').read_text())['pid']
        os.kill(watch, signal.SIGKILL)
        assert web.wait(timeout=10) != 0
        assert diagnostic(log)['cleanup'] == 'unconfirmed'
        leaf = int((tmp_path/'leaf').read_text())
        assert process_alive(leaf)
        with pytest.raises(native.NativeExecutionError, match='cleanup is unconfirmed'):
            execute(tmp_path/'fresh.log', 'raise AssertionError')
        assert not (tmp_path/'fresh.log').exists()
    finally:
        # These are known live fixtures from this test. Production recovery
        # leaves the instance fenced if its subreaper can no longer prove ownership.
        if web.poll() is None:
            web.kill()
            web.wait(timeout=10)
        for name in ('leaf', 'command'):
            if (tmp_path/name).exists():
                pid = int((tmp_path/name).read_text())
                if process_alive(pid):
                    os.kill(pid, signal.SIGKILL)
                    await_condition(lambda: not process_alive(pid))


def test_reservation_serializes_agent_processes(tmp_path):
    release = tmp_path/'release'
    first_code = f"""from pathlib import Path
import time
Path({str(tmp_path/'first')!r}).touch()
while not Path({str(release)!r}).exists():
    time.sleep(.025)
"""
    first = launch(tmp_path/'first.log', first_code)
    second = launch(tmp_path/'second.log', f'from pathlib import Path; Path({str(tmp_path/"second")!r}).touch()')
    try:
        await_condition(lambda: (tmp_path/'first').exists() or (tmp_path/'second').exists())
        # If the second acquired first, start another real competing caller.
        if (tmp_path/'second').exists():
            assert second.wait(timeout=10) == 0
            (tmp_path/'second').unlink()
            await_condition(lambda: (tmp_path/'first').exists())
            second = launch(tmp_path/'second.log', f'from pathlib import Path; Path({str(tmp_path/"second")!r}).touch()')
        time.sleep(1)
        assert second.poll() is None and not (tmp_path/'second').exists()
        release.touch()
        assert first.wait(timeout=20) == second.wait(timeout=20) == 0
        assert diagnostic(tmp_path/'second.log')['admission_seconds'] > .5
        assert (tmp_path/'second').exists()
    finally:
        for process in (first, second):
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)


@pytest.fixture
def pca(tmp_path, monkeypatch):
    import anndata as ad
    import numpy as np
    from scipy import sparse

    executable = Path(os.environ.get('AGENT_SCANPY_PYTHON',
        '/home/likeyi/program/agent-data/resources/runtimes/episcanpy-0.4.0/env/bin/python'))
    if not executable.is_file():
        pytest.skip('Requires the qualified Scanpy runtime')
    monkeypatch.setenv('AGENT_SCANPY_PYTHON', str(executable))
    source = tmp_path/'counts.h5ad'
    ad.AnnData(sparse.csr_matrix(np.random.default_rng(9).poisson(2, (12, 31)).astype(float))).write_h5ad(source)
    return dict(input_path=str(source), output_dir=str(tmp_path/'pca'), function_name='pp.pca', kwargs={'n_comps': 3})


def test_accept_and_reuse_native_pca(tmp_path, pca):
    import anndata as ad
    from agent.orchestration import AgentPlan, AgentRequest, AgentRuntime, FileRunStore, PlanStep
    from agent.orchestration.prior_outputs import bind_output
    from agent.schemas.prior_output import PriorOutputRef

    class Planner:
        def plan(self, request, registry):
            arguments = pca
            if request.request_id == 'reuse':
                binding = bind_output(store, registry, 'pca:run', 'pca', 'dataset')
                arguments = dict(input_path=PriorOutputRef(binding, 'matrix_path'),
                    output_dir=str(tmp_path/'graph'), function_name='pp.neighbors', kwargs={'use_rep': 'X_pca', 'n_neighbors': 4})
            return AgentPlan(request.request_id, request.request_id, 'Managed Scanpy qualification',
                             (PlanStep('pca', 'run_scanpy', arguments),))

    store = FileRunStore(tmp_path/'state')
    runtime = AgentRuntime(planner=Planner(), run_store=store)
    first = runtime.run(AgentRequest('pca', 'Run PCA.', {}))
    assert first.status.value == 'SUCCEEDED', first.errors
    step = first.steps[0]
    assert step.verification.artifact_authority is not None
    source = Path(step.result['matrix_path'])
    assert ad.read_h5ad(source).obsm['X_pca'].shape == (12, 3)
    before = source.read_bytes()
    record = (tmp_path/'.pca-execution.json').read_bytes()
    second = runtime.run(AgentRequest('reuse', 'Compute neighbors from the accepted PCA.', {}))
    assert second.status.value == 'SUCCEEDED', second.errors
    assert ad.read_h5ad(second.steps[0].result['matrix_path']).obsp['connectivities'].shape == (12, 12)
    assert source.read_bytes() == before and (tmp_path/'.pca-execution.json').read_bytes() == record


@pytest.mark.parametrize('outcome', ['timeout', 'cancel'])
def test_failed_native_run_has_no_accepted_publication(tmp_path, monkeypatch, pca, outcome):
    from agent.orchestration import AgentPlan, AgentRequest, AgentRuntime, FileRunStore, PlanStep

    class Planner:
        def plan(self, request, registry):
            return AgentPlan('pca', request.request_id, 'Controlled interruption',
                             (PlanStep('pca', 'run_scanpy', pca),))

    # Suspend the actual native command after it starts, with its stage present.
    launcher = tmp_path/'fixture-env'/'bin'/'python'
    launcher.parent.mkdir(parents=True)
    (launcher.parent.parent/'pyvenv.cfg').write_text('controlled timeout fixture\n')
    launcher.write_text(f'#!/bin/sh\ntouch "{tmp_path/"started"}"\nsleep 120\n')
    launcher.chmod(0o700)
    monkeypatch.setenv('AGENT_SCANPY_PYTHON', str(launcher))
    if outcome == 'timeout':
        monkeypatch.setenv('AGENT_NATIVE_TIMEOUT_SECONDS', '10')
    store = FileRunStore(tmp_path/'state')
    runtime = AgentRuntime(planner=Planner(), run_store=store)
    if outcome == 'cancel':
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(runtime.run, AgentRequest('pca', 'Run PCA.', {}))
            await_condition(lambda: (tmp_path/'started').exists())
            runtime.cancel('pca:run')
            run = future.result(timeout=20)
    else:
        run = runtime.run(AgentRequest('pca', 'Run PCA.', {}))
    assert (tmp_path/'started').exists()
    assert run.status.value == ('CANCELLED' if outcome == 'cancel' else 'FAILED')
    assert all(s.result is None and s.verification is None for s in run.steps)
    assert not (tmp_path/'pca'/'manifest.json').exists()
    assert not list((tmp_path/'pca').glob('.native-matrix-*'))
    assert runtime.resume(run.run_id).status == run.status


@pytest.mark.parametrize('confirmed', [False, True])
def test_interrupted_web_recovers_only_confirmed_native_response(tmp_path, monkeypatch, pca, confirmed):
    from agent.orchestration import AgentPlan, AgentRequest, AgentRuntime, FileRunStore, PlanStep

    class Planner:
        def plan(self, request, registry):
            return AgentPlan('pca', request.request_id, 'Controlled response interruption',
                             (PlanStep('pca', 'run_scanpy', pca),))

    supervise = managed.supervise

    def interrupt_after_worker(*args):
        supervise(*args)
        record = args[-1]
        # Inject loss of cleanup evidence after the real scientific publication
        # to test the fence independently of the native scientific verifier.
        if not confirmed:
            record['cleanup'] = 'unconfirmed'
        raise SystemExit(101)

    store = FileRunStore(tmp_path/'state')
    runtime = AgentRuntime(planner=Planner(), run_store=store)
    monkeypatch.setattr(managed, 'supervise', interrupt_after_worker)
    with pytest.raises(SystemExit):
        runtime.run(AgentRequest('pca', 'Run PCA.', {}))
    manifest = tmp_path/'pca'/'manifest.json'
    assert manifest.is_file()
    before = manifest.read_bytes()
    assert store.load('pca:run').steps[0].status.value == 'RUNNING'
    recovered = runtime.resume('pca:run')
    assert recovered.status.value == ('SUCCEEDED' if confirmed else 'FAILED'), recovered.errors
    assert bool(recovered.steps[0].result) == confirmed
    assert bool(recovered.steps[0].verification) == confirmed
    assert recovered.steps[0].attempt_count == 1 and manifest.read_bytes() == before


def test_small_native_training_progress(tmp_path):
    import anndata as ad
    import pandas as pd
    import torch
    if not torch.cuda.is_available():
        pytest.skip('This FlashAttention build requires a visible CUDA device during EpiZoo import')
    from epizoo.models.epizoo_cancer import EpiZooCancer, EpiZooCancerConfig
    from agent.tools import training_progress
    from agent.tools._file_identity import file_closure
    from agent.tools.analysis import native_callable, native_callable_worker as worker

    model = EpiZooCancer(EpiZooCancerConfig(vocab_size=12, human_vocab_size=4, mouse_vocab_size=4,
        emb_dim=32, num_heads=2, num_layers=1, max_rank=8, use_flash_attn=False, num_cancer_types=2))
    mapping = {'LUAD': 0, 'BRCA': 1}
    model._agent_cancer_label_mapping = mapping
    model_path = tmp_path/'model.pth'
    saved = worker.preserve(model, tmp_path, 'model')
    model_binding = dict(adapter='model', package='epizoo', path=str(model_path), sha256=worker.sha(model_path),
                         architecture='EpiZooCancer', config=saved['config'], from_backbone=False)
    data_path = tmp_path/'fixture.h5ad'
    ad.AnnData(obs=pd.DataFrame({'tokens': ['[4, 5]', '[6, 7]'], 'tissue': ['BRCA', 'LUAD']},
                               index=['a', 'b'])).write_h5ad(data_path)
    loader = dict(adapter='cell_loader', package='epizoo', path=str(data_path), sha256=worker.sha(data_path),
        options=dict(dataset='CellDatasetCancer', sentence_key='tokens', species=0, batch_size=2,
                     cancer_column='tissue', cancer_label_mapping=mapping,
                     dataset_kwargs=dict(human_num_ccres=4, mouse_num_ccres=4)))
    output = tmp_path/'trained'
    attempt = training_progress.identity('fixture', 'training', 1, output)
    lora = dict(use_embedding=True, use_transformer=True, use_decoder=True, r=2, alpha=4, dropout=0.1)
    with training_progress.scope(attempt):
        result = native_callable.invoke('epizoo', 'train.EpiZooCancerTrainer.train',
            dict(self=dict(adapter='trainer', cancer=True, lora=lora, model=model_binding, loader=loader,
                 config=dict(mode='sr', freeze_seq_emb=False, max_steps=1, warmup_steps=0, log_steps=1, device='cpu'))),
            {}, str(output))
    assert native_callable.verify_publication(result['manifest_path'], expected_sha256=result['manifest_sha256']) == result
    progress = json.loads(training_progress._path(attempt).read_text())
    assert progress['identity'] == attempt
    expected = dict(phase='verifying_publication', completed=1, total=1, updates=1, skipped=0)
    assert expected.items() <= progress['observation'].items()
    assert len(progress['observation']['history']) == 1
    assert progress['observation']['history'][0]['loss'] is not None
