"""Transient native training observations, scoped to a single execution attempt."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

_scope = ContextVar('training_attempt', default=None)
TRAINING_FUNCTIONS = {
    'epiagent': {'train.fine_tune_epiagent_for_' + task for task in ('UFE', 'SCA', 'RDI', 'OSP')},
    'epizoo': {'train.EpiZooFinetuneTrainer.train', 'train.EpiZooAnnotationTrainer.train','train.EpiZooXPostTrainer.train',
               'train.EpiZooSeqTrainer.train', 'train.EpiZooCancerTrainer.train'},
}
_PHASES = {'preparing_data', 'loading_model', 'preparing_ot', 'training', 'iterations_complete',
           'saving_checkpoint', 'evaluating_reference', 'verifying_publication'}


def target(tool, args):
    if tool == 'invoke_native_function':
        return args.get('function_name') in TRAINING_FUNCTIONS.get(args.get('package'), ())
    return tool in ('posttrain_epizoo_model','fine_tune_foundation_model', 'train_cell_type_classifier', 'train_imputation_model',
                    'integrate_reference_data', 'train_osp_model', 'train_pt_model', 'train_regulatory_sequence_model')


def identity(run, step, attempt, root):
    return dict(run=run, step=step, attempt=attempt, root=str(root))


@contextmanager
def scope(value):
    token = _scope.set(value)
    try:
        yield
    finally:
        _scope.reset(token)


def current():
    return _scope.get()


def _path(value):
    key = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return Path(value['root']).parent / ('.training-' + key + '.json')


def _write(value, observation):
    from agent.tools.analysis.native_matrix_worker import write_json
    path = _path(value)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, dict(identity=value, observation=observation))
    except OSError:
        # An unavailable transient display must not interrupt scientific execution.
        pass


def _set_phase(value, name):
    if value is None:
        return
    try:
        obs = json.loads(_path(value).read_text())['observation']
    except (OSError, ValueError, KeyError):
        obs = {}
    _write(value, dict(obs, phase=name))


def phase(name):
    _set_phase(current(), name)


def observe_trainer(owner):
    value = current()
    if value is None:
        return
    last = 0.

    def iteration(done, total, updates):
        nonlocal last
        now = time.monotonic()
        if done not in (0, 1, total) and now - last < 1.5:
            return
        observation = dict(phase='iterations_complete' if done == total else 'training',
                           completed=done, total=total)
        if updates is not None:
            observation.update(updates=updates, skipped=done - updates)
        _write(value, observation)
        last = now

    owner._iteration_observer = iteration
    owner._checkpoint_observer = lambda: _set_phase(value, 'saving_checkpoint')


def view(run, step):
    args = step.resolved_arguments or {}
    if run.lifecycle_status.value != 'RUNNING' or step.status.value != 'RUNNING' or not target(step.tool_name, args):
        return None
    if not args.get('output_dir') or not step.started_at:
        return None
    value = identity(run.run_id, step.step_id, step.attempt_count, args['output_dir'])
    try:
        row = json.loads(_path(value).read_text())
        if row['identity'] != value:
            return None
        obs = row['observation']
        if obs['phase'] not in _PHASES:
            return None
        elapsed = datetime.now(timezone.utc) - datetime.fromisoformat(step.started_at)
        result = dict(phase=obs['phase'], elapsed_seconds=max(0, int(elapsed.total_seconds())))
        done, total = obs.get('completed'), obs.get('total')
        if type(done) is int and type(total) is int and total > 0 and 0 <= done <= total:
            result.update(completed=done, total=total)
            updates, skipped = obs.get('updates'), obs.get('skipped')
            if type(updates) is int and type(skipped) is int and 0 <= updates <= done and updates + skipped == done:
                result.update(updates=updates, skipped=skipped)
        return result
    except (OSError, KeyError, TypeError, ValueError):
        return None
