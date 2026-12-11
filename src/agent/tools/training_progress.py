"""Transient scientific execution observations, scoped to a single attempt."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

_scope = ContextVar('scientific_progress_attempt', default=None)
TRAINING_FUNCTIONS = {
    'epiagent': {'train.fine_tune_epiagent_for_' + task for task in ('UFE', 'SCA', 'RDI', 'OSP')},
    'epizoo': {'train.EpiZooFinetuneTrainer.train', 'train.EpiZooAnnotationTrainer.train','train.EpiZooXPostTrainer.train',
               'train.EpiZooSeqTrainer.train', 'train.EpiZooCancerTrainer.train'},
}
_INFERENCE_PHASES = {'inference', 'embedding_inference', 'classification_inference', 'signal_reconstruction'}
_PHASES = _INFERENCE_PHASES | {'preparing_data', 'loading_model', 'preparing_ot', 'training', 'iterations_complete',
                              'saving_checkpoint', 'evaluating_reference', 'verifying_publication', 'saving_result'}
_EMBEDDING = 'extract_cell_embeddings'
_INFERENCE = frozenset((_EMBEDDING, 'predict_cell_types', 'impute_accessibility'))


def target(tool, args):
    if tool == 'invoke_native_function':
        return args.get('function_name') in TRAINING_FUNCTIONS.get(args.get('package'), ())
    return tool in _INFERENCE or tool in ('posttrain_epizoo_model','fine_tune_foundation_model', 'train_cell_type_classifier', 'train_imputation_model',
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


def _due(done, total, now, last):
    return done in (0, 1, total) or now - last >= 1.5


def observe_trainer(owner):
    value = current()
    if value is None:
        return
    last = 0.

    def iteration(done, total, updates):
        nonlocal last
        now = time.monotonic()
        if not _due(done, total, now, last):
            return
        observation = dict(phase='iterations_complete' if done == total else 'training',
                           completed=done, total=total)
        if updates is not None:
            observation.update(updates=updates, skipped=done - updates)
        _write(value, observation)
        last = now

    owner._iteration_observer = iteration
    owner._checkpoint_observer = lambda: _set_phase(value, 'saving_checkpoint')


def observe_inference(loader, *, cell_count=len, phase='inference'):
    """Observe an ordered native loop that finishes each batch before advancing."""
    value = current()
    if value is None:
        return loader
    return _InferenceBatches(loader, len(loader.dataset), cell_count, value, phase)


def observe_batch_writes(batches, *, total, cell_count, phase='inference'):
    """Count a batch only after its consumer finishes writing it."""
    value = current()
    return batches if value is None else _InferenceBatches(batches, total, cell_count, value, phase)


class _InferenceBatches:
    def __init__(self, batches, total, cell_count, identity, phase):
        self.batches = batches
        self.total = total
        self.cell_count = cell_count
        self.identity = identity
        self.phase = phase

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        from agent.tools._cancellation import cancellation_checkpoint

        total = self.total
        start = last = time.monotonic()
        completed = 0
        _write(self.identity, dict(phase=self.phase, completed=0, total=total,
                                   inference_started=start, inference_seconds=0.0))
        cancellation_checkpoint()
        for batch in self.batches:
            count = self.cell_count(batch)
            yield batch
            # An exception or break never resumes here.
            completed += count
            now = time.monotonic()
            if completed == count or _due(completed, total, now, last):
                _write(self.identity, dict(phase=self.phase, completed=completed, total=total,
                                           inference_started=start, inference_seconds=now - start))
                last = now
            cancellation_checkpoint()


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
        inference = step.tool_name in _INFERENCE
        result = dict(phase=obs['phase'], elapsed_seconds=max(0, int(elapsed.total_seconds())))
        done, total = obs.get('completed'), obs.get('total')
        if type(done) is int and type(total) is int and total > 0 and 0 <= done <= total:
            result.update(completed=done, total=total)
            updates, skipped = obs.get('updates'), obs.get('skipped')
            if type(updates) is int and type(skipped) is int and 0 <= updates <= done and updates + skipped == done:
                result.update(updates=updates, skipped=skipped)
            seconds = obs.get('inference_seconds')
            if inference and type(seconds) in (int, float) and 0 <= seconds < float('inf'):
                started = obs.get('inference_started')
                live = time.monotonic()
                inference_elapsed = (max(seconds, live - started)
                    if obs['phase'] in _INFERENCE_PHASES and type(started) in (int, float) and 0 <= started <= live
                    else seconds)
                result['inference_elapsed_seconds'] = int(inference_elapsed)
                if seconds > 0 and done:
                    result['cells_per_second'] = round(done / seconds, 1)
        return result
    except (OSError, KeyError, TypeError, ValueError):
        return None


def step_fields(run, step):
    progress = view(run, step)
    if progress is None:
        return {}
    key = 'inference_progress' if step.tool_name in _INFERENCE else 'training_progress'
    return {key: progress}
