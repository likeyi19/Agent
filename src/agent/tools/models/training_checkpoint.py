"""Attempt-owned EpiAgent state. Only RunStore-derived roots can supply parents."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile

from agent.tools._file_identity import file_sha256, pins

VERSION = 1


def digest(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def directory(attempt):
    root = Path(attempt['root'])
    return root.parent / ('.epiagent-' + digest(attempt))


def public_pointer(pointer):
    if pointer is not None:
        return {**{k:pointer[k] for k in ('checkpoint', 'step') if k in pointer},
                'attempt': {k:v for k,v in pointer['attempt'].items() if k != 'root'}}


def _safe(path):
    if path != path.resolve() or not path.is_file() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise ValueError('Unsafe training state member')
    return path


def _read(path, attempt):
    if _safe(path).stat().st_size > 65536:
        raise ValueError('Invalid checkpoint receipt')
    record = json.loads(path.read_bytes())
    key = digest(record)
    if (not isinstance(record, dict) or record['version'] != VERSION
            or record['attempt'] != {k:v for k,v in attempt.items() if k != 'root'}
            or path.parent.stat().st_uid != os.getuid() or path.parent.stat().st_mode & 0o077
            or type(record['step']) is not int or not 1 <= record['step'] <= record['horizon']
            or type(record['split']) is not bool or not isinstance(record['files'], dict)
            or ('model' in record['files']) != record['split'] or
            path.name != f"{record['step']:012}-{key}.json" or
            path.parent != directory(attempt)
            or set(record['files']) not in ({'state'}, {'state','model'}, {'state','model','classifier'})):
        raise ValueError('Checkpoint receipt mismatch')
    # The download or restore owner checks the safety and digest of each member it opens.
    for pin in record['files'].values():
        if not re.fullmatch('[0-9a-f]{64}', pin):
            raise ValueError('Invalid checkpoint member digest')
    return record


def member_path(attempt, record, member):
    if member == 'state':
        if record['split']:
            return Path(attempt['root'])/'optimizer.pt'
        return directory(attempt) / f"{record['step']:012}.pt"
    return Path(attempt['root']) / (member + '.pth')


def available(attempts, selector, step=None):
    """Newest Session attempt first, then last committed step. Ignore orphan writes."""
    if selector != 'latest' and not (isinstance(selector, str) and re.fullmatch('[0-9a-f]{64}', selector)):
        raise ValueError('Select latest or an exact training checkpoint digest')
    for attempt in attempts:
        folder = directory(attempt)
        if folder.is_symlink() or not folder.is_dir() or folder.stat().st_mode & 0o077:
            continue
        pattern = '*.json' if step is None else f'{step:012}-*.json'
        for path in sorted(folder.glob(pattern), reverse=True):
            if selector != 'latest' and not path.stem.endswith('-'+selector):
                continue
            try:
                record = _read(path, attempt)
            except (ValueError, OSError, KeyError, TypeError):
                continue
            yield dict(attempt=attempt, checkpoint=digest(record), step=record['step']), record


def discover(attempts, selector):
    for pointer, _ in available(attempts, selector):
        return pointer
    raise ValueError('No valid matching checkpoint in this Session')


def parent(tool, values, function=None, inputs=None):
    if type(values.get('warm_start',False)) is not bool or (values.get('extra_steps') is not None
            and (type(values['extra_steps']) is not int or values['extra_steps'] < 1)):
        raise ValueError('Use a boolean warm start and a positive extra iteration count')
    selector = values.get('resume_checkpoint')
    if selector is None:
        if values.get('extra_steps') is not None or (values.get('warm_start') and not (
                values.get('weights_path') or values.get('trained_model_path') or function and inputs.get('model'))):
            raise ValueError('Select a parent checkpoint')
        return None
    from agent.orchestration.prior_outputs import training_attempts
    for attempt, previous, result in training_attempts(tool, function, with_arguments=True):
        for pointer, record in available([attempt], selector):
            if function:
                from agent.tools.analysis.native_callable import same_training_inputs
                # The selected Session checkpoint supplies its own constructor and
                # auxiliary model, even when the original upload is no longer present.
                models = record.get('models') or {k:v for k,v in previous['inputs'].items()
                                                  if k in ('model','classifier_model')}
                prior = {**previous['inputs'], **models}
                if inputs.get('model', {}).get('classes', models['model'].get('classes')) != models['model'].get('classes'):
                    raise ValueError('Checkpoint ordered classifier labels differ')
                if not same_training_inputs(prior, {**models, **inputs}):
                    if values.get('warm_start'):
                        pointer['inputs'] = prior
                    elif selector == 'latest':
                        break
                    else:
                        raise ValueError('Checkpoint native inputs or batch stream changed')
                pointer['models'] = models
            elif 'continuation' not in record:
                # Earlier receipts combined science and runtime in an indivisible
                # signature. Carry only the RunStore evidence needed by the worker.
                pointer.update(arguments=previous, source_sha256=record.get('source_sha256'),
                               manifest_sha256=result.get('manifest_sha256'))
            return pointer
    raise ValueError('No valid matching checkpoint in this Session')


def atomic(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _random_state(loader):
    import torch
    import numpy as np
    engine, values, index, gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(engine, values.tolist(), index, gauss, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                generators={k:g.get_state() for k,g in _generators(loader).items()})


def _generators(loader):
    return {k:obj.generator for k,obj in [('loader',loader),('sampler',loader.sampler)]
            if getattr(obj, 'generator', None) is not None}


def _restore_rng(loader, saved):
    import torch
    import numpy as np
    random.setstate(saved['python'])
    np.random.set_state(saved['numpy'])
    torch.set_rng_state(saved['torch'])
    torch.cuda.set_rng_state_all(saved['cuda'][:torch.cuda.device_count()])
    for key, generator in _generators(loader).items():
        generator.set_state(saved['generators'][key])


class TrainingState:
    def __init__(self, attempt, contract, parent=None, *, warm_start=False, extra_steps=None, split=True, source_sha256=None, axes=None):
        self.axes = axes
        self.supervision = None
        self.source_sha256 = source_sha256
        self.attempt, self.contract, self.parent = attempt, contract, parent
        self.warm_start, self.extra, self.split = warm_start, extra_steps, split
        self.folder = directory(attempt)
        self.step = 0
        self.saved = None
        self.restored = set()
        self.data = None
        if parent:
            folder = directory(parent['attempt'])
            self.record = _read(folder / f"{parent['step']:012}-{parent['checkpoint']}.json", parent['attempt'])

    def load(self, key):
        import torch
        path = member_path(self.parent['attempt'], self.record, key)
        if file_sha256(_safe(path)) != self.record['files'][key]:
            raise ValueError('Checkpoint integrity failure')
        return torch.load(path, map_location='cpu', weights_only=True, mmap=True)

    def parameters(self, key='model'):
        """Assign model tensors before the native optimizer takes ownership."""
        if self.record['split']:
            weights = self.load(key)
        else:
            if self.data is None:
                self.data = self.load('state')
            weights = self.data['parts'].pop(key)
        self.restored.add(key)
        return weights

    def begin(self, loader, steps, cadence, parts, settings):
        import torch
        from torch.utils.data import RandomSampler, SequentialSampler, BatchSampler
        if (type(steps) is not int or steps < 1 or type(cadence) is not int or cadence < 1 or not len(loader) or loader.persistent_workers
                or loader.worker_init_fn or not getattr(loader,'in_order',True)
                or type(loader.sampler) not in (RandomSampler, SequentialSampler)
                or type(loader.batch_sampler) is not BatchSampler or getattr(loader.sampler,'replacement',False)):
            raise ValueError('Exact continuation needs an ordered, restartable native DataLoader and positive cadence')
        self.loader, self.steps, self.cadence, self.parts = loader, steps, cadence, parts
        from agent.tools.models.epiagent_stages import _native_sources
        # Runtime details describe the producing run. Only the training contract
        # and batch stream determine whether the saved position can be resumed.
        self.provenance = dict(native=_native_sources('train','model','dataset','tokenization'),
            torch=str(torch.__version__), cuda=torch.version.cuda, device=settings.get('device'),
            devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            deterministic=torch.are_deterministic_algorithms_enabled())
        self.continuation = digest(dict(contract=self.contract,
            settings={k:v for k,v in settings.items() if k not in ('device','optimizer_fused')},
            components={k:type(v).__qualname__ for k,v in parts.items() if k not in ('model','classifier')},
            dataset=type(loader.dataset).__qualname__, count=len(loader.dataset), batch=loader.batch_size,
            workers=loader.num_workers, drop_last=loader.drop_last, sampler=type(loader.sampler).__name__,
            generators=sorted(_generators(loader))))
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        if not self.parent:
            return {}
        pointer = self.parent
        record = self.record
        if self.warm_start:
            expected = record.get('axes') or pointer.get('axes')
            if expected is not None and expected != self.axes:
                if 'axis' in pointer:
                    raise ValueError(f"Checkpoint ordered {pointer['axis']} differ")
                raise ValueError('Checkpoint output labels or feature order changed')
            if record.get('supervision') != self.supervision and 'supervision' in record:
                raise ValueError('Checkpoint PT graph or supervision differs')
            if self.extra is not None:
                raise ValueError('Warm starts use a new total horizon')
        else:
            if self.source_sha256 is not None and record.get('source_sha256', self.source_sha256) != self.source_sha256:
                raise ValueError('Checkpoint source changed')
            if 'continuation' in record:
                if record['continuation'] != self.continuation:
                    raise ValueError('Incompatible checkpoint training configuration')
            else:
                epoch, offset = divmod(record['step'] - 1, len(loader))
                if (record['epoch'], record['position']) != (epoch, offset + 1):
                    raise ValueError('Checkpoint batch position differs from the current data loader')
            if (steps < record['horizon'] or steps <= record['step']
                    or self.extra is not None and steps != record['step'] + self.extra):
                raise ValueError('Keep the original schedule and specify total steps equal to completed plus extra steps')

        for key in ('model', 'classifier'):
            if key in parts and key not in self.restored:
                parts[key].load_state_dict(self.parameters(key))
        data, self.data = self.data, None
        if self.warm_start:
            return {}
        if data is None:
            data = self.load('state')
        for key, part in parts.items():
            if key not in self.restored:
                part.load_state_dict(data['parts'][key])
        history = getattr(parts['model'], '_history_observer', None)
        if history is not None:
            history.restore(pointer['attempt'], data.get('history'))
        self.step = record['step']
        self.saved = {k:data[k] for k in ('rng', 'epoch_rng', 'position')}
        return data['counters']

    def batches(self):
        # Recreate the epoch iterator and worker seeds, then consume exactly the
        # delivered prefix. A prefetched sampler cursor is not a delivered cursor.
        saved, self.saved = self.saved, None
        if saved:
            _restore_rng(self.loader, saved['epoch_rng'])
        self.epoch_rng = _random_state(self.loader)
        iterator = iter(self.loader)
        if saved:
            for _ in range(saved['position']):
                next(iterator)
            _restore_rng(self.loader, saved['rng'])
        yield from iterator

    def complete(self, step, counters):
        import torch
        completion = getattr(self.parts['model'], '_training_completion', {})
        final = step == self.steps or bool(completion)
        if not final and step % self.cadence:
            return
        split = self.split and final
        epoch, offset = divmod(step-1, len(self.loader))
        counters = dict(counters, optimizer_updates=step-counters['skips'])
        if 'classifier_skips' in counters:
            counters['classifier_optimizer_updates'] = step-counters['classifier_skips']
        record = dict(version=VERSION, attempt={k:v for k,v in self.attempt.items() if k != 'root'},
            source_sha256=self.source_sha256, parent=public_pointer(self.parent), warm_start=self.warm_start, save_steps=self.cadence,
            step=step, horizon=self.steps, epoch=epoch, position=offset+1, split=split,
            continuation=self.continuation, axes=self.axes, provenance=self.provenance, files={},
            counters={k:v for k,v in counters.items() if k not in ('losses', 'window')})
        config = getattr(self.parts['model'], 'config', None)
        record['encoder'] = {k:getattr(config, k) for k in ('num_attention_heads','use_flash_attn') if hasattr(config,k)}
        if hasattr(self, 'models'):
            record['models'] = self.models
        if self.supervision:
            record['supervision'] = self.supervision
        if hasattr(self, 'classes'):
            record['classes'] = self.classes
        if completion:
            record['completion_reason'] = completion['completion_reason']
        data = dict(counters=counters, parts={}, rng=_random_state(self.loader), epoch_rng=self.epoch_rng,
                    position=offset+1)
        history = getattr(self.parts['model'], '_history_observer', None)
        if history is not None:
            data['history'] = history.checkpoint()
        def publish(key, value):
            path = member_path(self.attempt, record, key)
            atomic(path, lambda f: torch.save(value, f))
            record['files'][key] = pins([path])[0]['sha256']
        for key, part in self.parts.items():
            if split and key in ('model','classifier'):
                publish(key, part.state_dict())
            else:
                data['parts'][key] = part.state_dict()
        publish('state', data)
        record['saved_at'] = datetime.now().astimezone().isoformat(' ', timespec='minutes')
        key = digest(record)
        receipt = json.dumps(record, sort_keys=True).encode()
        atomic(self.folder/f'{step:012}-{key}.json', lambda f:f.write(receipt))
        if split:
            summary = json.dumps(dict(record, checkpoint=key), sort_keys=True).encode()
            atomic(Path(self.attempt['root'])/'resume.json', lambda f:f.write(summary))
        if final:
            del self.parts, self.loader
        # Keep the two latest complete boundaries of this attempt only.
        for old in sorted(self.folder.glob('*.json'), reverse=True)[2:]:
            old.unlink()
            (self.folder/(old.name.split('-')[0]+'.pt')).unlink(missing_ok=True)


def attach(model, options, *, axes=None, **dependencies):
    state = options.get('_checkpoint')
    if state:
        # Strict loading checks dimensions but cannot detect reordered classes or genes.
        state.axes = digest(axes) if axes is not None else None
        if 'supervised' in dependencies:
            state.supervision = digest([dependencies['graph'], dependencies['supervised']])
        if isinstance(axes, list) and not dependencies:
            state.classes = axes
        state.contract = digest([state.contract, state.axes, dependencies])
        model._agent_resume = state


def session_checkpoints(app, session_id, selector='latest'):
    """Only attempts linked by the Session can provide a receipt or a member."""
    from agent.orchestration.prior_outputs import prior_output_store, session_runs, training_attempts
    state = app.sessions.load(session_id)
    with prior_output_store(app.run_store), session_runs(t.run_id for t in state.turns if t.run_id):
        attempts = tuple(training_attempts())
    return available(attempts, selector)


class CheckpointDownload:
    """Open an immutable local member before retention can unlink its name."""
    content_type = 'application/octet-stream'

    def __init__(self, pointer, record, member):
        if member not in record['files']:
            raise ValueError('Unavailable checkpoint member')
        path = member_path(pointer['attempt'], record, member)
        self.sha256 = self.source_sha256 = record['files'][member]
        self.filename = f"{pointer['checkpoint']}-{member}{path.suffix}"
        self.stream = _safe(path).open('rb')
        try:
            self.size_bytes = os.fstat(self.stream.fileno()).st_size
            if not os.path.samestat(path.stat(), os.fstat(self.stream.fileno())):
                raise ValueError('Checkpoint changed')
            if hashlib.file_digest(self.stream, 'sha256').hexdigest() != self.sha256:
                raise ValueError('Checkpoint integrity failure')
            self.stream.seek(0)
        except BaseException:
            self.close()
            raise

    def iter_chunks(self):
        yield from iter(lambda: self.stream.read(1024 * 1024), b'')

    def close(self):
        self.stream.close()


def prepare_parent(tool, arguments, context, *, vocab=None):
    """Resolve a typed continuation via the existing preparation question."""
    from agent.orchestration.prior_outputs import training_attempts
    from agent.schemas.orchestration import _serialize
    from agent.orchestration.scientific_inputs import (
        ScientificDiagnostic, ScientificInputRequired, ScientificInputRequirement)

    def invalid(reason):
        raise ScientificDiagnostic('SCIENTIFIC_INPUT_PROPERTY_REQUIRED', reason)

    args = dict(arguments)
    mode = args.get('checkpoint_selection')
    requested = args.get('checkpoint_step')
    selector = args.get('resume_checkpoint')
    if selector == 'latest':
        mode, selector = 'latest', None
        args.pop('resume_checkpoint')
    if requested is not None and (type(requested) is not int or requested < 1):
        invalid('Select a positive saved iteration.')
    if mode == 'latest' and requested is not None and not selector:
        invalid('Choose either the latest save or a specific saved iteration.')
    if mode == 'warm_start':
        if args.get('warm_start') is False:
            invalid('Conflicting restore and warm start settings.')
        args['warm_start'] = True
    warm = args.get('warm_start', False)
    if not (selector or mode or requested or warm or args.get('extra_steps')):
        return args
    if warm and args.get('extra_steps') is not None:
        invalid('A weights-only restart needs a new total target.')
    from agent.tools.analysis.cell_representation import (
        PT_TRAIN, DIRECT_TRAINERS, MODEL_ARGUMENTS, CHECKPOINT_CONTROLS, training_review)
    if args.get('weights_path') or args.get('trained_model_path'):
        if warm and not selector and not requested and mode in (None, 'warm_start'):
            return args
        if tool in DIRECT_TRAINERS or not selector:
            invalid('Select either starting weights or a saved training checkpoint for continuation.')
    source = context.existing(args.get('input_path'))
    if source is None:
        invalid('Select the original training input to choose a checkpoint.')
    if selector and not re.fullmatch('[a-f0-9]{64}', selector):
        invalid('Select a saved checkpoint in this session.')
    inherit = context.tool.selected_scientific_contract(args).selection['inherited_parameters']
    inherit = set(inherit) - MODEL_ARGUMENTS - CHECKPOINT_CONTROLS
    fixed = set() if warm else inherit - {'log_steps', 'save_steps', 'device', 'training_genes'}
    # PT supervision is an unordered selection. Model and decoder axes are ordered.
    selected = None
    candidates = {}
    for attempt, previous, _ in training_attempts(tool, with_arguments=True):
        if (previous.get('method') != 'epiagent' or (not warm and str(source.path) != previous.get('input_path'))
                or any(k in args and previous.get(k) != args[k] for k in
                       ('method', 'species', 'assembly', 'model_resource_id') if args.get(k) is not None)):
            continue
        if any(_serialize(args[k]) != previous[k] for k in fixed & args.keys() & previous.keys()
               if previous[k] is not None):
            continue
        if (tool == PT_TRAIN and args.get('training_genes') is not None and previous.get('training_genes') is not None
                and _serialize(args['training_genes']) != previous['training_genes']):
            from agent.tools.analysis.perturbation_panel import supervision_genes
            try:
                if selected is None:
                    selected = supervision_genes(args['training_genes'], vocab)
                if supervision_genes(previous['training_genes'], vocab) != selected:
                    continue
            except ValueError as exc:
                invalid(str(exc))
        for pointer, record in available([attempt], selector or 'latest', requested):
            if (str(source.path) == previous.get('input_path') and
                    record.get('source_sha256', None if tool == PT_TRAIN else source.sha256) != source.sha256):
                continue
            candidates[pointer['checkpoint']] = (record, previous)
            if mode == 'latest':
                break
    if not candidates:
        invalid('No valid checkpoint matches this task, source and selection.')
    if not selector and requested is not None and len(candidates) == 1:
        selector = args['resume_checkpoint'] = next(iter(candidates))
    if not selector:
        # Browser uploads keep the original filename in the registered label.
        filename = Path(source.path).name
        if re.fullmatch(r'[0-9a-f]{64}\.h5ad', filename):
            view = context.admitted.get('scientific_context')
            names = {m['label'] for m in view.members if m.get('label') and
                     m['source_path'] == str(source.path) and m.get('source_sha256') == source.sha256} if view else set()
            filename = names.pop() if len(names) == 1 else ''
        if not filename.isprintable() or '/' in filename or '\\' in filename:
            filename = ''
        labels = {}
        for key, (record, previous) in candidates.items():
            parent_id = record['attempt']
            labels[key] = dict(run=parent_id['run'], operation=parent_id['step'], attempt=parent_id['attempt'],
                               saved=record['step'], target=record['horizon'],
                               filename=filename if previous.get('input_path') == str(source.path) else '',
                               saved_at=record.get('saved_at'))
        raise ScientificInputRequired(ScientificInputRequirement('resume_checkpoint', 'resume_checkpoint', 'scalar',
            choices=tuple(labels), applicability=dict(checkpoint_choices=labels, warm_start=warm,
                latest=mode == 'latest', observed_selection=True)), bindings=args)

    record, previous = candidates[selector]
    if tool not in DIRECT_TRAINERS:
        # Recover the initial model only for intrinsic matching. These source
        # bindings stay with the new attempt for any subsequent continuation.
        for key in MODEL_ARGUMENTS & (previous.keys() | args.keys()):
            if args.setdefault(key, previous.get(key)) != previous.get(key):
                invalid('Matching requires the original model and its ordered axes.')
    if warm:
        # Start a fresh loop, retaining the selected runtime and scientific context.
        inherit -= training_review(context.tool, dict(previous, warm_start=True)).keys() - {'device'}
    for key in inherit & previous.keys():
        args.setdefault(key, previous[key])
    if tool == PT_TRAIN:
        # Keep the original representation in the signed training contract.
        if previous.get('training_genes') is None:
            args.pop('training_genes', None)
            args['supervision'] = 'all'
        else:
            args['training_genes'] = previous['training_genes']
    completed, horizon = record['step'], record['horizon']
    args['checkpoint_step'] = completed
    if not warm:
        extra = args.get('extra_steps')
        if extra is not None:
            if args.setdefault('steps', completed + extra) != completed + extra:
                invalid('The target must equal the saved step plus the additional iterations.')
        elif completed < horizon:
            args.setdefault('steps', horizon)
        if 'steps' in args and (args['steps'] <= completed or args['steps'] < horizon):
            invalid('Keep the planned schedule and choose a target beyond the saved step.')
    if 'steps' not in args:
        raise ScientificInputRequired(ScientificInputRequirement('steps', 'steps', 'scalar',
            applicability=dict(saved_step=completed, warm_start=warm)), bindings=args)
    return args
