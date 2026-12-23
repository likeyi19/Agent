"""Transient scientific execution observations, scoped to a single attempt."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

_evidence = ContextVar('scientific_attempt_evidence', default=None)
_scope = ContextVar('scientific_progress_attempt', default=None)
TRAINING_FUNCTIONS = {
    'epiagent': {'train.fine_tune_epiagent_for_' + task for task in ('UFE', 'SCA', 'RDI', 'OSP')},
    'epizoo': {'train.EpiZooFinetuneTrainer.train', 'train.EpiZooAnnotationTrainer.train','train.EpiZooXPostTrainer.train',
               'train.EpiZooSeqTrainer.train', 'train.EpiZooCancerTrainer.train'},
}
_INFERENCE_PHASES = {'inference', 'embedding_inference', 'classification_inference', 'signal_reconstruction',
                     'resting_embeddings', 'conditional_response', 'stimulated_embeddings',
                     'pretrained_embeddings', 'integrated_embeddings'}
_PHASES = _INFERENCE_PHASES | {'preparing_data', 'loading_model', 'preparing_ot', 'training', 'validation', 'iterations_complete',
                              'saving_checkpoint', 'joint_states', 'response_metrics',
                              'prediction_summary', 'verifying_publication', 'saving_result'}
_EMBEDDING = 'extract_cell_embeddings'
_INFERENCE = frozenset((_EMBEDDING, 'predict_cell_types', 'impute_accessibility', 'infer_reference_embeddings', 'map_query_data'))


def native_ot(package, function):
    return package == 'epiagent' and function in ('utils.generate_adata_for_OSP', 'utils.generate_adata_for_RDI')


def target(tool, args):
    if tool == 'invoke_native_function':
        return (args.get('function_name') in TRAINING_FUNCTIONS.get(args.get('package'), ())
                or native_ot(args.get('package'), args.get('function_name')))
    if tool == 'evaluate_cell_predictions':
        return args.get('evaluation') == 'perturbation_response'
    return tool in _INFERENCE or tool in ('posttrain_epizoo_model','fine_tune_foundation_model', 'train_cell_type_classifier', 'train_imputation_model',
                    'integrate_reference_data', 'train_rdi_model', 'train_osp_model', 'predict_osp_response', 'predict_pt_response',
                    'build_cell_state_reference', 'evaluate_ccre_knockout', 'train_pt_model', 'train_regulatory_sequence_model')


def identity(run, step, attempt, root):
    return dict(run=run, step=step, attempt=attempt, root=str(root))


@contextmanager
def scope(value, record=None):
    token = _scope.set(value)
    evidence = _evidence.set({})
    try:
        yield
    finally:
        _scope.reset(token)
        _evidence.reset(evidence)
        if value and record:
            try:
                row = json.loads(_path(value).read_text())
            except (OSError, ValueError):
                row = {}
            if row.get('identity') == value and row.get('evidence'):
                record(row['evidence'])


def stage_completed(stage, pin):
    evidence = _evidence.get()
    if evidence is not None:
        evidence.setdefault('stages', {})[stage] = pin
        phase('preparing_ot' if stage == 'preparation' else 'training')


def observe_ot(row, total):
    evidence = _evidence.get()
    if evidence is None:
        return
    groups = evidence.setdefault('ot_groups', [])
    if row['status'] == 'running':
        groups.append(row.copy())
    else:
        groups[-1] = row.copy()
    if current():
        _write(current(), dict(phase='preparing_ot', completed=sum(g['success'] for g in groups),
                               total=total))


def current():
    return _scope.get()


def _path(value):
    key = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    return Path(value['root']).parent / ('.training-' + key + '.json')


def _finish_path(value):
    return _path(value).with_suffix('.finish')


def _write(value, observation):
    from agent.tools.analysis.native_matrix_worker import write_json
    path = _path(value)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, dict(identity=value, observation=observation, evidence=_evidence.get()))
    except OSError:
        # An unavailable transient display must not interrupt scientific execution.
        pass


def _set_phase(value, name):
    if value is None:
        return
    try:
        previous = json.loads(_path(value).read_text())
        obs = previous['observation']
        evidence = _evidence.get()
        if evidence is not None and previous.get('identity') == value:
            for key, item in (previous.get('evidence') or {}).items():
                evidence.setdefault(key, item)
    except (OSError, ValueError, KeyError):
        obs = {}
    if name in ('preparing_ot', 'training', 'response_metrics') or obs.get('phase') in (
            'pretrained_embeddings', 'integrated_embeddings', 'resting_embeddings', 'conditional_response'):
        obs = {}
    _write(value, dict(obs, phase=name))


def phase(name):
    _set_phase(current(), name)


def _due(done, total, now, last):
    return done in (0, 1, total) or now - last >= 1.5


def observe_trainer(owner, root=None, *, record=True, history=None):
    from .training_history import TrainingHistory
    value = current()
    if root is not None or value is not None:
        history = history or TrainingHistory(root, value)
        if record:
            owner._history_observer = history
    if value is None:
        return
    owner._training_completion = history.completion
    last = 0.
    displayed = False
    marker = _finish_path(value)

    def finish_requested(done):
        # Check every completed iteration, independently of display sampling.
        if history.step_offset + done < history.requested_iterations and marker.exists():
            history.completion['completion_reason'] = 'user_requested'
            return True
        return False

    def validation():
        nonlocal last
        last = 0.
        _set_phase(value, 'validation')

    def iteration(done, total, updates):
        nonlocal last, displayed
        now = time.monotonic()
        final = done == total or bool(history.completion)
        if history.requested_iterations is None:
            history.requested_iterations = total
        elif not final and not _due(done, total, now, last) and (displayed or not history.curves):
            return
        observation = dict(phase='iterations_complete' if final else 'training',
                           completed=done, total=total)
        if updates is not None:
            observation.update(updates=updates, skipped=done - updates)
        if history.curves:
            observation['history'] = history.live()
            observation['history_sampled'] = any(c.stride > 1 for c in history.curves.values())
            displayed = True
        _write(value, observation)
        last = now

    owner._finish_requested = finish_requested
    owner._validation_observer = validation
    owner._iteration_observer = iteration
    owner._checkpoint_observer = lambda: _set_phase(value, 'saving_checkpoint')
    return history


def trainer_observations(trainer):
    return dict(executed_iterations=trainer.global_step, optimizer_updates=trainer.optimizer_updates,
                amp_skipped_updates=trainer.global_step - trainer.optimizer_updates,
                **getattr(trainer, '_training_completion', {}))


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
        inference = step.tool_name in _INFERENCE or obs['phase'] in _INFERENCE_PHASES
        result = dict(phase=obs['phase'], elapsed_seconds=max(0, int(elapsed.total_seconds())))
        if obs.get('history'):
            result['history'] = obs['history']
            result['history_sampled'] = obs.get('history_sampled', False)
        done, total = obs.get('completed'), obs.get('total')
        if type(done) is int and type(total) is int and total > 0 and 0 <= done <= total:
            result.update(completed=done, total=total)
            if obs['phase'] == 'training' and done < total:
                marker = _finish_path(value)
                result.update(finish_token=marker.stem, finishing=marker.exists())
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


def request_finish(run, token):
    """Resolve the attempt from the running step, never from a client-supplied path."""
    for step in run.steps:
        progress = view(run, step)
        if progress and token and progress.get('finish_token') == token:
            value = identity(run.run_id, step.step_id, step.attempt_count, step.resolved_arguments['output_dir'])
            _finish_path(value).touch()
            return True
    return False


def ot_summary(run, step):
    """Bounded display of trusted attempt evidence, excluding paths and raw diagnostics."""
    budget = (step.resolved_arguments or {}).get('ot_max_iterations')
    if budget is None:
        return None
    summary = dict(ot_max_iterations=budget)
    for event in reversed(run.trace):
        if event.step_id != step.step_id or event.attempt != step.attempt_count:
            continue
        details = event.details
        if 'ot_groups' not in details and 'stages' not in details:
            continue
        for name, pin in details.get('stages', {}).items():
            summary[name] = 'reused' if pin['reused'] else 'completed'
        for group in details.get('ot_groups', ()):
            if not group['success']:
                summary['incomplete'] = {k: group[k] for k in ('group', 'source_cells', 'target_cells')}
                break
        break
    return summary


def step_fields(run, step):
    progress = view(run, step)
    if progress is None:
        return {}
    key = 'inference_progress' if step.tool_name in _INFERENCE else 'training_progress'
    return {key: progress}
